/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mlworkloadlib/workload.hpp"

#ifdef ML_WORKLOAD_LIB_ENABLE_VGF_SUPPORT

#    include "internal/utils.hpp"
#    include "internal/workload_builder.hpp"

#    include "mlworkloadlib/status.hpp"

#    include "vgf-utils/memory_map.hpp"
#    include "vgf/decoder.hpp"

#    include <algorithm>
#    include <cstddef>
#    include <cstdint>
#    include <cstring>
#    include <filesystem>
#    include <limits>
#    include <memory>
#    include <optional>
#    include <stdexcept>
#    include <string>
#    include <system_error>
#    include <type_traits>
#    include <utility>
#    include <vector>

#else

#    include <stdexcept>

#endif // ML_WORKLOAD_LIB_ENABLE_VGF_SUPPORT

namespace mlsdk::workloadlib {

#ifdef ML_WORKLOAD_LIB_ENABLE_VGF_SUPPORT

namespace vgflib = mlsdk::vgflib;

using Resource = detail::Resource;
using WorkloadBuilder = detail::WorkloadBuilder;

namespace {

// Adapts the shared utility's lifetime to WorkloadBuilder's source owner.
class VgfFileStorage final : public detail::WorkloadSourceStorage {
  public:
    MemoryMap mapping;
};

/*******************************************************************************
 * VGF decoding helpers
 *******************************************************************************/

// Owns decoder objects, but borrows the encoded bytes. The source must outlive
// these objects and any views obtained from them.
struct VgfDecoders {
    std::unique_ptr<vgflib::HeaderDecoder> header;
    std::unique_ptr<vgflib::ModuleTableDecoder> modules;
    std::unique_ptr<vgflib::ModelSequenceTableDecoder> sequences;
    std::unique_ptr<vgflib::ModelResourceTableDecoder> resources;
    std::unique_ptr<vgflib::ConstantDecoder> constants;
};

// Decode and verify the header and individual tables. Cross-table references and
// WL-specific metadata are validated when building the workload. On failure,
// leave output unchanged. Allocation exhaustion follows the Status policy.
Status decodeVgfTables(ArrayView<const std::byte> bytes, VgfDecoders &output) {
    if (bytes.data() == nullptr) {
        return Status::InvalidArgument;
    }

    VgfDecoders decoded;
    decoded.header = vgflib::CreateHeaderDecoder(bytes.data(), vgflib::HeaderSize(), bytes.size());
    if (!decoded.header) {
        return Status::InvalidWorkload;
    }

    // Header verification checks the section ranges against the source size.
    const auto &header = *decoded.header;
    decoded.modules =
        vgflib::CreateModuleTableDecoder(bytes.data() + header.GetModuleTableOffset(), header.GetModuleTableSize());
    decoded.sequences = vgflib::CreateModelSequenceTableDecoder(bytes.data() + header.GetModelSequenceTableOffset(),
                                                                header.GetModelSequenceTableSize());
    decoded.resources = vgflib::CreateModelResourceTableDecoder(bytes.data() + header.GetModelResourceTableOffset(),
                                                                header.GetModelResourceTableSize());
    decoded.constants =
        vgflib::CreateConstantDecoder(bytes.data() + header.GetConstantsOffset(), header.GetConstantsSize());
    if (!decoded.modules || !decoded.sequences || !decoded.resources || !decoded.constants) {
        // A null decoder does not distinguish malformed data from an unsupported
        // format version, so do not infer IncompatibleVersion here.
        return Status::InvalidWorkload;
    }

    output = std::move(decoded);
    return Status::Success;
}

template <typename Size, typename T> Size checkedDataViewByteSize(vgflib::DataView<T> view) {
    const auto elementCount = view.size();
    if (elementCount == 0) {
        return 0;
    }
    if (view.data() == nullptr) {
        throw std::runtime_error("VGF data view has null data");
    }
    if (elementCount > std::numeric_limits<Size>::max() / sizeof(T)) {
        throw std::runtime_error("VGF data view size is too large");
    }
    return static_cast<Size>(elementCount) * static_cast<Size>(sizeof(T));
}

template <typename T> std::vector<T> toVector(vgflib::DataView<T> view) {
    static_assert(std::is_trivially_copyable_v<T>, "VGF DataView copy requires trivially copyable elements");

    const auto size = checkedDataViewByteSize<std::size_t>(view);
    if (size == 0) {
        return {};
    }

    // Serialized VGF data need not meet the native alignment of T.
    std::vector<T> result(view.size());
    // Erase the element type to treat the vector as a byte array for copying.
    std::memcpy(static_cast<void *>(result.data()), static_cast<const void *>(view.data()), size);
    return result;
}

template <typename T> std::uint64_t byteSize(vgflib::DataView<T> view) {
    return checkedDataViewByteSize<std::uint64_t>(view);
}

ExecutableKind executableKind(vgflib::ModuleType type) {
    switch (type) {
    case vgflib::ModuleType::GRAPH:
        return ExecutableKind::Graph;
    case vgflib::ModuleType::COMPUTE:
        return ExecutableKind::Compute;
    default:
        throw std::runtime_error("Unsupported VGF module type");
    }
}

Resource::Role roleForResource(vgflib::ResourceCategory category) {
    switch (category) {
    case vgflib::ResourceCategory::INPUT:
        return Resource::Role::Input;
    case vgflib::ResourceCategory::OUTPUT:
        return Resource::Role::Output;
    case vgflib::ResourceCategory::INTERMEDIATE:
        return Resource::Role::Intermediate;
    case vgflib::ResourceCategory::CONSTANT:
        return Resource::Role::Constant;
    default:
        throw std::runtime_error("Unsupported VGF resource category");
    }
}

std::optional<vk::DescriptorType> descriptorTypeForResource(const vgflib::ModelResourceTableDecoder &decoder,
                                                            uint32_t resourceIndex) {
    if (const auto descriptorType = decoder.getDescriptorType(resourceIndex)) {
        return vk::DescriptorType(*descriptorType);
    }
    return std::nullopt;
}

ResourceKind kindForResource(std::optional<vk::DescriptorType> descriptorType, Resource::Role role) {
    if (!descriptorType.has_value()) {
        if (role == Resource::Role::Constant) {
            return ResourceKind::Tensor;
        }
        throw std::runtime_error("VGF non-constant resource is missing descriptor type");
    }

    const auto kind = detail::resourceKind(*descriptorType);
    if (kind == ResourceKind::Unknown) {
        throw std::runtime_error("Unsupported VGF resource descriptor type");
    }
    return kind;
}

std::optional<Resource::ImageMetadata::SamplerConfig>
samplerConfigFromVgfResource(const vgflib::ModelResourceTableDecoder &decoder, uint32_t resourceIndex) {
    const auto *const samplerConfigHandle = decoder.getSamplerConfigHandle(resourceIndex);
    if (samplerConfigHandle == nullptr) {
        return std::nullopt;
    }

    return Resource::ImageMetadata::SamplerConfig{
        vk::Filter(decoder.getSamplerConfigMinFilter(samplerConfigHandle)),
        vk::Filter(decoder.getSamplerConfigMagFilter(samplerConfigHandle)),
        vk::SamplerMipmapMode::eNearest,
        vk::SamplerAddressMode(decoder.getSamplerConfigAddressModeU(samplerConfigHandle)),
        vk::SamplerAddressMode(decoder.getSamplerConfigAddressModeV(samplerConfigHandle)),
        vk::SamplerAddressMode::eClampToEdge,
        vk::BorderColor(decoder.getSamplerConfigBorderColor(samplerConfigHandle))};
}

/*******************************************************************************
 * VGF workload metadata
 *******************************************************************************/

uint32_t addDecodedResource(WorkloadBuilder &builder, const vgflib::ModelResourceTableDecoder &decoder,
                            uint32_t resourceIndex) {
    const auto role = roleForResource(decoder.getCategory(resourceIndex));
    const auto descriptorType = descriptorTypeForResource(decoder, resourceIndex);
    const auto kind = kindForResource(descriptorType, role);
    const auto format = vk::Format(decoder.getVkFormat(resourceIndex));
    auto shape = toVector(decoder.getTensorShape(resourceIndex));
    auto stride = toVector(decoder.getTensorStride(resourceIndex));
    // Vulkan tensor objects represent VGF scalars as one-element tensors.
    // Inline graph constants retain their original rank instead.
    if (kind == ResourceKind::Tensor && role != Resource::Role::Constant && shape.empty()) {
        shape.push_back(1);
    }
    vk::DeviceSize elementCount = 0;
    if (detail::elementCount(shape, elementCount) != Status::Success) {
        throw std::runtime_error("VGF resource element count overflow");
    }
    const auto aliasGroupId = decoder.getAliasGroupId(resourceIndex);
    const bool requiresBoundMemoryInfo = aliasGroupId.has_value();

    std::optional<ScaledTensorConfig> scaledTensorConfig;
    if (const auto *const scaled = decoder.getScaledTensorConfigHandle(resourceIndex)) {
        if (kind != ResourceKind::Tensor) {
            throw std::runtime_error("Unsupported scaled VGF resource");
        }
        switch (decoder.getScaledTensorConfigScaleFormat(scaled)) {
        case vgflib::ScaleFormat::E8M0:
            scaledTensorConfig =
                ScaledTensorConfig{toVector(decoder.getScaledTensorConfigBlockShape(scaled)), TensorScaleFormat::E8M0};
            break;
        default:
            throw std::runtime_error("Unsupported VGF scale format");
        }
    }

    switch (kind) {
    case ResourceKind::Tensor:
        // Constants retain tensor metadata without adding a descriptor binding.
        // Other tensors derive their usage from the segments that bind them.
        return builder.addTensorResource({}, role, descriptorType, format, std::move(shape), std::move(stride),
                                         elementCount, aliasGroupId, requiresBoundMemoryInfo,
                                         role == Resource::Role::Constant ? vk::TensorUsageFlagBitsARM::eDataGraph
                                                                          : vk::TensorUsageFlagsARM{},
                                         std::move(scaledTensorConfig));
    case ResourceKind::StorageBuffer:
        return builder.addBufferResource({}, role, *descriptorType, format, std::move(shape), std::move(stride),
                                         elementCount, aliasGroupId, requiresBoundMemoryInfo, 0,
                                         vk::BufferUsageFlagBits::eStorageBuffer);
    case ResourceKind::Image:
        return builder.addImageResource(
            {}, role, *descriptorType, format, std::move(shape), std::move(stride), elementCount, aliasGroupId,
            requiresBoundMemoryInfo, {}, detail::imageUsage(*descriptorType, false),
            detail::imageLayout(*descriptorType), {}, samplerConfigFromVgfResource(decoder, resourceIndex));
    case ResourceKind::Unknown:
        throw std::runtime_error("Unsupported VGF resource descriptor type");
    }
    throw std::runtime_error("Unsupported VGF resource kind " + std::string(detail::resourceKindName(kind)));
}

uint32_t addDecodedModule(WorkloadBuilder &builder, const vgflib::ModuleTableDecoder &decoder, uint32_t moduleIndex) {
    auto name = std::string(decoder.getModuleName(moduleIndex));
    auto entryPoint = std::string(decoder.getModuleEntryPoint(moduleIndex));
    ModuleImplementation implementation;
    if (decoder.hasSPIRVCode(moduleIndex)) {
        implementation.codeKind = ModuleCodeKind::Spirv;
        implementation.spirv = toVector(decoder.getSPIRVModuleCode(moduleIndex));
    } else if (decoder.hasGLSLCode(moduleIndex)) {
        implementation.codeKind = ModuleCodeKind::Glsl;
        implementation.source = std::string(decoder.getGLSLModuleCode(moduleIndex));
    } else if (decoder.hasHLSLCode(moduleIndex)) {
        implementation.codeKind = ModuleCodeKind::Hlsl;
        implementation.source = std::string(decoder.getHLSLModuleCode(moduleIndex));
    } else if (decoder.isExternalDataGraphBinary(moduleIndex)) {
        implementation.codeKind = ModuleCodeKind::ExternalDataGraphBinary;
    }
    return builder.addModule(std::move(implementation), std::move(name), std::move(entryPoint));
}

uint32_t addDecodedConstant(WorkloadBuilder &builder, const vgflib::ConstantDecoder &decoder, uint32_t constantIndex) {
    const auto sparsityDimension = decoder.getConstantSparsityDimension(constantIndex);
    if (sparsityDimension < detail::Constant::unspecifiedSparsityDimension) {
        throw std::runtime_error("VGF constant has invalid sparsity dimension");
    }
    const auto constantData = decoder.getConstant(constantIndex);
    return builder.addConstant(decoder.getConstantMrtIndex(constantIndex), constantData.data(), byteSize(constantData),
                               sparsityDimension);
}

bool bindingSlotMatches(const vgflib::ModelSequenceTableDecoder &decoder, uint32_t executableIndex,
                        uint32_t resourceIndex, uint32_t binding, bool input) {
    const auto *handle = input ? decoder.getSegmentInputBindingSlotsHandle(executableIndex)
                               : decoder.getSegmentOutputBindingSlotsHandle(executableIndex);
    if (handle == nullptr) {
        return false;
    }
    for (uint32_t slot = 0; slot < decoder.getBindingsSize(handle); ++slot) {
        if (decoder.getBindingSlotMrtIndex(handle, slot) == resourceIndex &&
            decoder.getBindingSlotBinding(handle, slot) == binding) {
            return true;
        }
    }
    return false;
}

ResourceAccess bindingAccess(const vgflib::ModelSequenceTableDecoder &decoder, uint32_t executableIndex,
                             uint32_t resourceIndex, uint32_t binding, Resource::Role role) {
    const bool input = bindingSlotMatches(decoder, executableIndex, resourceIndex, binding, true);
    const bool output = bindingSlotMatches(decoder, executableIndex, resourceIndex, binding, false);
    if (input && output) {
        return ResourceAccess::ReadWrite;
    }
    if (input) {
        return ResourceAccess::Read;
    }
    if (output) {
        return ResourceAccess::Write;
    }
    return Resource::accessForRole(role);
}

void addDecodedPushConstantRanges(const vgflib::ModelSequenceTableDecoder &decoder, WorkloadBuilder &builder,
                                  uint32_t executableIndex) {
    const auto *handle = decoder.getSegmentPushConstRange(executableIndex);
    if (handle == nullptr) {
        throw std::runtime_error("VGF segment push constant ranges are missing");
    }

    for (uint32_t rangeIndex = 0; rangeIndex < decoder.getPushConstRangesSize(handle); ++rangeIndex) {
        const auto stageFlags = vk::ShaderStageFlags(decoder.getPushConstRangeStageFlags(handle, rangeIndex));
        const auto offset = decoder.getPushConstRangeOffset(handle, rangeIndex);
        const auto size = decoder.getPushConstRangeSize(handle, rangeIndex);
        builder.addPushConstantRange(executableIndex, stageFlags, offset, size);
    }
}

void addDecodedDescriptorBinding(const vgflib::ModelSequenceTableDecoder &sequenceDecoder, WorkloadBuilder &builder,
                                 uint32_t executableIndex, uint32_t set, uint32_t resourceIndex, uint32_t binding) {
    const auto &resource = builder.resource(resourceIndex);
    if (!resource.descriptorType.has_value()) {
        throw std::runtime_error("Descriptor binding references a VGF resource without descriptor type");
    }
    builder.addDescriptorBinding(
        executableIndex, resourceIndex, set, binding,
        bindingAccess(sequenceDecoder, executableIndex, resourceIndex, binding, resource.role));
}

void populateVgfWorkload(WorkloadBuilder &builder, const void *data, std::size_t size) {
    VgfDecoders decoded;
    if (const auto status = decodeVgfTables({static_cast<const std::byte *>(data), size}, decoded);
        status != Status::Success) {
        // Preserve the current public error mechanism until the factory API migrates.
        throw std::runtime_error("Failed to decode VGF: " + std::string(statusMessage(status)));
    }
    const auto &moduleTable = decoded.modules;
    const auto &modelSequenceTable = decoded.sequences;
    const auto &modelResourceTable = decoded.resources;
    const auto &constantDecoder = decoded.constants;

    // Resources
    builder.reserveResources(modelResourceTable->size());
    for (uint32_t resourceIndex = 0; resourceIndex < modelResourceTable->size(); ++resourceIndex) {
        if (addDecodedResource(builder, *modelResourceTable, resourceIndex) != resourceIndex) {
            throw std::logic_error("VGF resource index does not match builder insertion order");
        }
    }

    // Modules
    builder.reserveModules(moduleTable->size());
    for (uint32_t moduleIndex = 0; moduleIndex < moduleTable->size(); ++moduleIndex) {
        if (addDecodedModule(builder, *moduleTable, moduleIndex) != moduleIndex) {
            throw std::logic_error("VGF module index does not match builder insertion order");
        }
    }

    // Constants
    builder.reserveConstants(constantDecoder->size());
    for (uint32_t constantIndex = 0; constantIndex < constantDecoder->size(); ++constantIndex) {
        const uint32_t resourceIndex = constantDecoder->getConstantMrtIndex(constantIndex);
        if (builder.resource(resourceIndex).role != Resource::Role::Constant) {
            throw std::runtime_error("VGF constant references a non-constant resource");
        }
        if (addDecodedConstant(builder, *constantDecoder, constantIndex) != constantIndex) {
            throw std::logic_error("VGF constant index does not match builder insertion order");
        }
    }

    // Executables and descriptor bindings
    // Model-sequence entries (segments) become workload executables in sequence order.
    builder.reserveExecutables(modelSequenceTable->modelSequenceTableSize());
    for (uint32_t executableIndex = 0; executableIndex < modelSequenceTable->modelSequenceTableSize();
         ++executableIndex) {
        const uint32_t moduleIndex = modelSequenceTable->getSegmentModuleIndex(executableIndex);
        const auto addedExecutableIndex =
            builder.addExecutable(std::string(modelSequenceTable->getSegmentName(executableIndex)),
                                  executableKind(modelSequenceTable->getSegmentType(executableIndex)), moduleIndex);
        if (addedExecutableIndex != executableIndex) {
            throw std::logic_error("VGF executable index does not match builder insertion order");
        }
        auto &executable = builder.executable(executableIndex);

        const auto dispatchShape = modelSequenceTable->getSegmentDispatchShape(executableIndex);
        if (dispatchShape.size() > executable.dispatchShape.size()) {
            throw std::runtime_error("VGF executable dispatch shape has more than three dimensions");
        }
        std::copy(dispatchShape.begin(), dispatchShape.end(), executable.dispatchShape.begin());
        addDecodedPushConstantRanges(*modelSequenceTable, builder, executableIndex);

        const auto *const constantBindings = modelSequenceTable->getSegmentConstantBindingsHandle(executableIndex);
        for (uint32_t bindingIndex = 0;
             bindingIndex < modelSequenceTable->getGraphConstantBindingsSize(constantBindings); ++bindingIndex) {
            const auto binding = modelSequenceTable->getGraphConstantBinding(constantBindings, bindingIndex);
            executable.constantBindings.push_back({binding.graphConstantId, binding.constantIndex});
        }

        for (uint32_t descIdx = 0; descIdx < modelSequenceTable->getSegmentDescriptorSetInfosSize(executableIndex);
             ++descIdx) {
            const uint32_t set = modelSequenceTable->getSegmentDescriptorSetIndex(executableIndex, descIdx);
            const auto *handle = modelSequenceTable->getDescriptorBindingSlotsHandle(executableIndex, descIdx);
            if (handle == nullptr) {
                continue;
            }
            for (uint32_t slot = 0; slot < modelSequenceTable->getBindingsSize(handle); ++slot) {
                const uint32_t resourceIndex = modelSequenceTable->getBindingSlotMrtIndex(handle, slot);
                const uint32_t binding = modelSequenceTable->getBindingSlotBinding(handle, slot);
                addDecodedDescriptorBinding(*modelSequenceTable, builder, executableIndex, set, resourceIndex, binding);
            }
        }
    }

    // Public resource names
    auto addNames = [&](vgflib::BindingSlotArrayHandle bindings, vgflib::NameArrayHandle names) {
        if (bindings == nullptr || names == nullptr) {
            return;
        }
        const auto count =
            std::min(modelSequenceTable->getBindingsSize(bindings), modelSequenceTable->getNamesSize(names));
        for (uint32_t slot = 0; slot < count; ++slot) {
            builder.setPublicResourceName(modelSequenceTable->getBindingSlotMrtIndex(bindings, slot),
                                          std::string(modelSequenceTable->getName(names, slot)));
        }
    };
    addNames(modelSequenceTable->getModelSequenceInputBindingSlotsHandle(),
             modelSequenceTable->getModelSequenceInputNamesHandle());
    addNames(modelSequenceTable->getModelSequenceOutputBindingSlotsHandle(),
             modelSequenceTable->getModelSequenceOutputNamesHandle());
}

Workload decodeVgfMemory(std::unique_ptr<VgfFileStorage> sourceStorage) {
    if (sourceStorage == nullptr) {
        throw std::logic_error("File-backed VGF decode requires a memory map");
    }

    const auto *data = sourceStorage->mapping.data();
    const auto size = sourceStorage->mapping.size();

    WorkloadBuilder builder(std::move(sourceStorage));
    populateVgfWorkload(builder, data, size);
    return builder.finish();
}

Workload decodeVgfMemory(ArrayView<const std::byte> bytes) {
    WorkloadBuilder builder;
    populateVgfWorkload(builder, bytes.data(), bytes.size());
    return builder.finish();
}

} // namespace

/*******************************************************************************
 * VGF workload
 *******************************************************************************/

Workload Workload::fromVGF(const std::filesystem::path &path) {
    auto storage = std::make_unique<VgfFileStorage>();
    if (const auto error = MemoryMap::open(path, storage->mapping)) {
        throw std::system_error(error, "Could not map VGF file " + path.string());
    }
    return decodeVgfMemory(std::move(storage));
}

Workload Workload::fromVGF(ArrayView<const std::byte> bytes) { return decodeVgfMemory(bytes); }

#else

namespace {

[[noreturn]] void throwVgfSupportUnavailable() {
    throw std::runtime_error("VGF workload support is not available in this build");
}

} // namespace

Workload Workload::fromVGF(const std::filesystem::path &) { throwVgfSupportUnavailable(); }

Workload Workload::fromVGF(ArrayView<const std::byte>) { throwVgfSupportUnavailable(); }

#endif // ML_WORKLOAD_LIB_ENABLE_VGF_SUPPORT

} // namespace mlsdk::workloadlib
