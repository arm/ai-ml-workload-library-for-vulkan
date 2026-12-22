/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "utils.hpp"
#include "workload_impl.hpp"

#include <vulkan/vulkan_beta.h>
#include <vulkan/vulkan_format_traits.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace mlsdk::workloadlib::detail {

Status vulkanStatus(vk::Result result) noexcept {
    switch (result) {
    case vk::Result::eSuccess:
        return Status::Success;
    case vk::Result::ePipelineCompileRequired:
        return Status::CompilationRequired;
    case vk::Result::eErrorOutOfHostMemory:
        return Status::OutOfHostMemory;
    case vk::Result::eErrorOutOfDeviceMemory:
        return Status::OutOfDeviceMemory;
    case vk::Result::eErrorDeviceLost:
        return Status::DeviceLost;
    default:
        return Status::VulkanError;
    }
}

namespace {

Status checkedDeviceSizeAdd(vk::DeviceSize lhs, vk::DeviceSize rhs, vk::DeviceSize &output) noexcept {
    if (rhs > std::numeric_limits<vk::DeviceSize>::max() - lhs) {
        return Status::InvalidArgument;
    }
    output = lhs + rhs;
    return Status::Success;
}

Status checkedDeviceSizeMultiply(vk::DeviceSize lhs, vk::DeviceSize rhs, vk::DeviceSize &output) noexcept {
    if (lhs != 0 && rhs > std::numeric_limits<vk::DeviceSize>::max() / lhs) {
        return Status::InvalidArgument;
    }
    output = lhs * rhs;
    return Status::Success;
}

} // namespace

/*******************************************************************************
 * Workload metadata
 *******************************************************************************/

ResourceKind resourceKind(vk::DescriptorType descriptorType) noexcept {
    switch (descriptorType) {
    case vk::DescriptorType::eTensorARM:
        return ResourceKind::Tensor;
    case vk::DescriptorType::eStorageBuffer:
        return ResourceKind::StorageBuffer;
    case vk::DescriptorType::eCombinedImageSampler:
    case vk::DescriptorType::eStorageImage:
        return ResourceKind::Image;
    default:
        return ResourceKind::Unknown;
    }
}

std::string_view resourceKindName(ResourceKind kind) noexcept {
    switch (kind) {
    case ResourceKind::Tensor:
        return "tensor";
    case ResourceKind::StorageBuffer:
        return "storage buffer";
    case ResourceKind::Image:
        return "image";
    case ResourceKind::Unknown:
        return "unknown";
    }
    return "unknown";
}

Status elementCount(const std::vector<int64_t> &shape, vk::DeviceSize &output) noexcept {
    if (shape.empty()) {
        output = 0;
        return Status::Success;
    }

    vk::DeviceSize count = 1;
    for (const auto dimension : shape) {
        if (dimension <= 0) {
            output = 0;
            return Status::Success;
        }
        if (const auto status = checkedDeviceSizeMultiply(count, static_cast<vk::DeviceSize>(dimension), count);
            status != Status::Success) {
            return status;
        }
    }
    output = count;
    return Status::Success;
}

bool isKnownFormat(vk::Format format) { return vk::componentCount(format) != 0; }

Status byteSizeFromShapeAndStride(const std::vector<int64_t> &shape, const std::vector<int64_t> &stride,
                                  vk::DeviceSize elementSize, vk::DeviceSize &output) noexcept {
    if (stride.empty()) {
        vk::DeviceSize count = 0;
        if (const auto status = elementCount(shape, count); status != Status::Success) {
            return status;
        }
        return checkedDeviceSizeMultiply(count, elementSize, output);
    }
    if (stride.size() != shape.size()) {
        return Status::InvalidArgument;
    }

    vk::DeviceSize size = elementSize;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] <= 0 || stride[i] < 0) {
            return Status::InvalidArgument;
        }
        vk::DeviceSize dimensionSpan = 0;
        if (const auto status = checkedDeviceSizeMultiply(static_cast<vk::DeviceSize>(shape[i] - 1),
                                                          static_cast<vk::DeviceSize>(stride[i]), dimensionSpan);
            status != Status::Success) {
            return status;
        }
        if (const auto status = checkedDeviceSizeAdd(size, dimensionSpan, size); status != Status::Success) {
            return status;
        }
    }
    output = size;
    return Status::Success;
}

Status storageBufferByteSize(vk::DeviceSize explicitByteSize, vk::Format format, const std::vector<int64_t> &shape,
                             const std::vector<int64_t> &stride, vk::DeviceSize fallbackElementCount,
                             vk::DeviceSize &output) noexcept {
    if (explicitByteSize != 0) {
        output = explicitByteSize;
        return Status::Success;
    }
    if (!stride.empty() && stride.size() != shape.size()) {
        return Status::InvalidArgument;
    }

    vk::DeviceSize formatSize = 0;
    if (const auto status = formatByteSize(format, formatSize); status != Status::Success) {
        return status;
    }

    // Match Scenario Runner's element sizes for VGF buffers.
    vk::DeviceSize elementSize = 1;
    while (elementSize < formatSize) {
        if (const auto status = checkedDeviceSizeMultiply(elementSize, 2, elementSize); status != Status::Success) {
            return status;
        }
    }

    vk::DeviceSize size = 0;
    const auto status = shape.empty() ? checkedDeviceSizeMultiply(fallbackElementCount, elementSize, size)
                                      : byteSizeFromShapeAndStride(shape, stride, elementSize, size);
    if (status != Status::Success) {
        return status;
    }
    if (size == 0) {
        return Status::InvalidArgument;
    }
    output = size;
    return Status::Success;
}

bool hasKnownFormatByteSize(vk::Format format) {
    return isKnownFormat(format) && vk::planeCount(format) == 1 && !vk::isCompressed(format) &&
           vk::blockExtent(format) == std::array<uint8_t, 3>{1, 1, 1};
}

Status formatByteSize(vk::Format format, vk::DeviceSize &output) noexcept {
    if (!hasKnownFormatByteSize(format)) {
        return Status::Unsupported;
    }
    output = vk::blockSize(format);
    return Status::Success;
}

vk::DeviceSize resourceByteSize(const Resource &resource) {
    vk::DeviceSize size = 0;
    if (const auto *buffer = std::get_if<Resource::BufferMetadata>(&resource.metadata)) {
        if (storageBufferByteSize(buffer->byteSize, resource.format, resource.shape, resource.stride,
                                  resource.elementCount, size) != Status::Success) {
            throw std::runtime_error("Storage buffer byte size cannot be determined");
        }
        return size;
    }

    vk::DeviceSize elementSize = 0;
    if (formatByteSize(resource.format, elementSize) != Status::Success) {
        throw std::runtime_error("Unsupported resource format for byte size");
    }
    if (std::holds_alternative<Resource::ImageMetadata>(resource.metadata)) {
        const auto extent = resource.imageExtent();
        if (extent.width == 0 || extent.height == 0 || extent.depth == 0) {
            throw std::runtime_error("Image dimensions must be positive");
        }
        if (checkedDeviceSizeMultiply(extent.width, extent.height, size) != Status::Success ||
            checkedDeviceSizeMultiply(size, extent.depth, size) != Status::Success ||
            checkedDeviceSizeMultiply(size, elementSize, size) != Status::Success) {
            throw std::runtime_error("Image byte size overflow");
        }
        return size;
    }

    if (byteSizeFromShapeAndStride(resource.shape, resource.stride, elementSize, size) != Status::Success ||
        size == 0) {
        throw std::runtime_error("Workload resource byte size cannot be determined");
    }
    return size;
}

void validateTensorMetadata(vk::Format format, const std::vector<int64_t> &shape, const std::vector<int64_t> &stride,
                            bool allowPackedBlocks) {
    const auto blockExtent = vk::blockExtent(format);
    const bool packed = allowPackedBlocks && blockExtent[0] > 1;
    if (packed && (vk::planeCount(format) != 1 || vk::isCompressed(format) || blockExtent[1] != 1 ||
                   blockExtent[2] != 1 || vk::blockSize(format) == 0)) {
        throw std::runtime_error("Tensor format has unsupported packed blocks");
    }
    vk::DeviceSize elementSize = packed ? vk::blockSize(format) : 0;
    if (!packed && formatByteSize(format, elementSize) != Status::Success) {
        throw std::runtime_error("Unsupported tensor format for byte size");
    }
    if (vk::componentCount(format) != 1) {
        throw std::runtime_error("Tensor format must be a single-component format");
    }
    vk::DeviceSize count = 0;
    if (elementCount(shape, count) != Status::Success || count == 0) {
        throw std::runtime_error("Tensor dimensions must be positive and non-empty");
    }
    auto storageShape = shape;
    if (packed) {
        if (storageShape.back() % blockExtent[0] != 0) {
            throw std::runtime_error("Tensor innermost dimension must contain whole format blocks");
        }
        storageShape.back() /= blockExtent[0];
    }
    if (!stride.empty()) {
        if (stride.size() != shape.size() || stride.back() != static_cast<int64_t>(elementSize)) {
            throw std::runtime_error("Tensor strides must match the shape rank and innermost element size");
        }
        for (std::size_t index = 0; index < stride.size(); ++index) {
            if (stride[index] <= 0 || static_cast<vk::DeviceSize>(stride[index]) % elementSize != 0) {
                throw std::runtime_error("Tensor strides must be positive multiples of the element size");
            }
            if (index != 0) {
                vk::DeviceSize span = 0;
                if (checkedDeviceSizeMultiply(static_cast<vk::DeviceSize>(stride[index]),
                                              static_cast<vk::DeviceSize>(storageShape[index]),
                                              span) != Status::Success) {
                    throw std::runtime_error("Tensor stride span overflow");
                }
                if (static_cast<vk::DeviceSize>(stride[index - 1]) < span) {
                    throw std::runtime_error("Tensor strides must not overlap elements");
                }
            }
        }
        vk::DeviceSize storageSize = 0;
        if (checkedDeviceSizeMultiply(static_cast<vk::DeviceSize>(stride.front()),
                                      static_cast<vk::DeviceSize>(storageShape.front()),
                                      storageSize) != Status::Success) {
            throw std::runtime_error("Tensor storage size overflow");
        }
    }
    vk::DeviceSize size = 0;
    if (byteSizeFromShapeAndStride(storageShape, stride, elementSize, size) != Status::Success) {
        throw std::runtime_error("Workload byte size has invalid shape/strides or size overflow");
    }
}

std::vector<int64_t> deriveScalePlaneStrides(const std::vector<int64_t> &valueStrides, int64_t valueBlockBytes) {
    if (valueBlockBytes <= 0) {
        throw std::runtime_error("Value block size must be positive");
    }
    if (valueStrides.empty()) {
        return {};
    }

    std::vector<int64_t> scaleStrides(valueStrides.size(), 1);
    for (size_t i = 0; i + 1 < valueStrides.size(); ++i) {
        if (valueStrides[i] % valueBlockBytes != 0) {
            throw std::runtime_error("Value strides must align to whole scaling blocks");
        }
        scaleStrides[i] = valueStrides[i] / valueBlockBytes;
    }
    return scaleStrides;
}

vk::ImageAspectFlags imageAspectMask(vk::Format format) {
    if (!isKnownFormat(format)) {
        throw std::runtime_error("Unknown image format");
    }
    switch (format) {
    case vk::Format::eD16Unorm:
    case vk::Format::eX8D24UnormPack32:
    case vk::Format::eD32Sfloat:
        return vk::ImageAspectFlagBits::eDepth;
    case vk::Format::eS8Uint:
        return vk::ImageAspectFlagBits::eStencil;
    case vk::Format::eD16UnormS8Uint:
    case vk::Format::eD24UnormS8Uint:
    case vk::Format::eD32SfloatS8Uint:
        return vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil;
    default:
        return vk::ImageAspectFlagBits::eColor;
    }
}

Status validateImageSubresourceAspects(vk::Format format, vk::DescriptorType descriptorType,
                                       vk::ImageAspectFlags aspects) {
    const auto formatAspects = imageAspectMask(format);
    const auto planeCount = vk::planeCount(format);
    const auto isValidPlaneAspect = (planeCount > 1 && (aspects == vk::ImageAspectFlagBits::ePlane0 ||
                                                        aspects == vk::ImageAspectFlagBits::ePlane1)) ||
                                    (planeCount > 2 && aspects == vk::ImageAspectFlagBits::ePlane2);
    // Vulkan-Hpp complements only known flags. Check the raw mask to reject unknown bits too.
    const auto unsupportedAspects = static_cast<uint32_t>(aspects) & ~static_cast<uint32_t>(formatAspects);
    if (unsupportedAspects != 0 && !isValidPlaneAspect) {
        return Status::InvalidArgument;
    }
    if (descriptorType == vk::DescriptorType::eCombinedImageSampler &&
        aspects == (vk::ImageAspectFlagBits::eDepth | vk::ImageAspectFlagBits::eStencil)) {
        return Status::InvalidArgument;
    }
    return Status::Success;
}

vk::ImageViewType imageViewType(vk::ImageType imageType) {
    switch (imageType) {
    case vk::ImageType::e1D:
        return vk::ImageViewType::e1D;
    case vk::ImageType::e2D:
        return vk::ImageViewType::e2D;
    case vk::ImageType::e3D:
        return vk::ImageViewType::e3D;
    default:
        throw std::runtime_error("Unsupported image type");
    }
}

void validateSpecializationInfo(const SpecializationInfo &specializationInfo, std::string_view description) {
    const auto context = std::string(description) + " specialization info";
    if (specializationInfo.mapEntries.empty()) {
        if (!specializationInfo.data.empty()) {
            throw std::runtime_error(context + " has data without map entries");
        }
        return;
    }
    if (specializationInfo.data.empty()) {
        throw std::runtime_error(context + " data must not be empty");
    }

    std::vector<uint32_t> constantIds;
    constantIds.reserve(specializationInfo.mapEntries.size());
    for (const auto &mapEntry : specializationInfo.mapEntries) {
        if (mapEntry.size == 0) {
            throw std::runtime_error(context + " map entry size must not be zero");
        }
        const auto offset = static_cast<std::size_t>(mapEntry.offset);
        if (offset > specializationInfo.data.size() || mapEntry.size > specializationInfo.data.size() - offset) {
            throw std::runtime_error(context + " map entry exceeds data size");
        }
        if (std::find(constantIds.begin(), constantIds.end(), mapEntry.constantID) != constantIds.end()) {
            throw std::runtime_error(context + " constant ids must be unique");
        }
        constantIds.push_back(mapEntry.constantID);
    }
}

/*******************************************************************************
 * Instance creation
 *******************************************************************************/

vk::raii::Instance createVulkanInstance(vk::raii::Context &context, std::string_view applicationName) {
    const std::string applicationNameStorage(applicationName);
    const vk::ApplicationInfo applicationInfo(applicationNameStorage.c_str(), 1, nullptr, 0, VK_API_VERSION_1_3);
    std::vector<const char *> instanceExtensions;
    vk::InstanceCreateFlags instanceFlags;
    const auto availableInstanceExtensions = context.enumerateInstanceExtensionProperties();
    if (hasExtension(availableInstanceExtensions, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        instanceExtensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        instanceFlags = vk::InstanceCreateFlagBits::eEnumeratePortabilityKHR;
    }
    return {context,
            vk::InstanceCreateInfo(instanceFlags, &applicationInfo, {}, {},
                                   static_cast<uint32_t>(instanceExtensions.size()), instanceExtensions.data())};
}

/*******************************************************************************
 * Extension and capability support
 *******************************************************************************/

namespace {

constexpr uint32_t toUnderlying(RuntimeDeviceCapability capability) noexcept {
    return static_cast<uint32_t>(capability);
}

} // namespace

bool hasCapabilities(RuntimeDeviceCapability selected, RuntimeDeviceCapability required) noexcept {
    return (toUnderlying(selected) & toUnderlying(required)) == toUnderlying(required);
}

bool hasExtension(const std::vector<vk::ExtensionProperties> &extensions, std::string_view name) {
    return std::any_of(extensions.begin(), extensions.end(), [name](const auto &extension) {
        return std::string_view(extension.extensionName.data()) == name;
    });
}

bool hasExtension(const std::vector<const char *> &extensions, std::string_view name) {
    return std::any_of(extensions.begin(), extensions.end(), [name](const auto *extension) {
        return extension != nullptr && std::string_view(extension) == name;
    });
}

bool hasExtensions(const std::vector<vk::ExtensionProperties> &availableExtensions,
                   const std::vector<const char *> &requiredExtensions) {
    return std::all_of(requiredExtensions.begin(), requiredExtensions.end(), [&availableExtensions](const auto *name) {
        return name != nullptr && hasExtension(availableExtensions, name);
    });
}

void appendExtension(std::vector<const char *> &extensions, const char *name) {
    if (name == nullptr) {
        throw std::runtime_error("Vulkan extension name must not be null");
    }
    if (!hasExtension(extensions, name)) {
        extensions.push_back(name);
    }
}

std::vector<const char *> requiredWorkloadDeviceExtensions(const RuntimeContextDeviceRequirements &requirements) {
    std::vector<const char *> extensions;
    if (hasCapabilities(requirements.capabilities, RuntimeDeviceCapability::DataGraph)) {
        extensions = {VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME, VK_KHR_MAINTENANCE_5_EXTENSION_NAME,
                      VK_ARM_DATA_GRAPH_EXTENSION_NAME};
    }
    if (hasCapabilities(requirements.capabilities, RuntimeDeviceCapability::Tensors)) {
        extensions.push_back(VK_ARM_TENSORS_EXTENSION_NAME);
    }
    for (const auto *extension : requirements.requiredDeviceExtensions) {
        appendExtension(extensions, extension);
    }
    return extensions;
}

vk::QueueFlags requiredWorkloadQueueFlags(const RuntimeContextDeviceRequirements &requirements) {
    const auto selected = requirements.capabilities;
    constexpr auto known = RuntimeDeviceCapability::Compute | RuntimeDeviceCapability::DataGraphShaderModules |
                           RuntimeDeviceCapability::Tensors;
    const uint32_t shaderModuleBit = toUnderlying(RuntimeDeviceCapability::DataGraphShaderModules) &
                                     ~toUnderlying(RuntimeDeviceCapability::DataGraph);
    if ((toUnderlying(selected) & ~toUnderlying(known)) != 0) {
        throw std::runtime_error("Unknown runtime device capability");
    }
    if ((toUnderlying(selected) & shaderModuleBit) != 0 &&
        !hasCapabilities(selected, RuntimeDeviceCapability::DataGraph)) {
        throw std::runtime_error("Data graph shader modules require data graph support");
    }
    if (!hasCapabilities(selected, RuntimeDeviceCapability::Compute) &&
        !hasCapabilities(selected, RuntimeDeviceCapability::DataGraph)) {
        throw std::runtime_error("A runtime-owned context requires compute or data graph support");
    }

    vk::QueueFlags flags;
    if (hasCapabilities(selected, RuntimeDeviceCapability::Compute)) {
        flags |= vk::QueueFlagBits::eCompute;
    }
    if (hasCapabilities(selected, RuntimeDeviceCapability::DataGraph)) {
        flags |= vk::QueueFlagBits::eDataGraphARM;
    }
    return flags;
}

/*******************************************************************************
 * Device configuration
 *******************************************************************************/

RuntimeDeviceFeatures queryRuntimeDeviceFeatures(const vk::raii::PhysicalDevice &physicalDevice,
                                                 const std::vector<vk::ExtensionProperties> &availableExtensions) {
    vk::PhysicalDeviceDataGraphOpticalFlowFeaturesARM opticalFlow;
    vk::PhysicalDeviceVulkan13Features vulkan13;
    if (hasExtension(availableExtensions, VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME)) {
        insertPNextAfter(vulkan13, opticalFlow);
    }
    vk::PhysicalDeviceFeatures2 features({}, &vulkan13);
    (*physicalDevice).getFeatures2(&features, *physicalDevice.getDispatcher());
    return {vulkan13.pipelineCreationCacheControl, opticalFlow.dataGraphOpticalFlow};
}

RuntimeDeviceConfiguration::RuntimeDeviceConfiguration(const std::vector<vk::ExtensionProperties> &availableExtensions,
                                                       std::vector<const char *> deviceExtensions,
                                                       const RuntimeContextDeviceRequirements &requirements,
                                                       RuntimeDeviceFeatures supportedFeatures)
    : deviceExtensions_(std::move(deviceExtensions)), featureChain_(&vulkan13Features_) {
    const auto capabilities = requirements.capabilities;
    vulkan12Features_.pNext = requirements.deviceFeaturePNext;

    vulkan13Features_.pipelineCreationCacheControl = supportedFeatures.pipelineCreationCacheControl;
    vulkan13Features_.synchronization2 = true;
    vulkan13Features_.pNext = &vulkan12Features_;

    if (hasCapabilities(capabilities, RuntimeDeviceCapability::Compute) ||
        hasCapabilities(capabilities, RuntimeDeviceCapability::DataGraphShaderModules)) {
        deviceFeatures_.shaderInt16 = true;
        deviceFeatures_.shaderInt64 = true;
        vulkan12Features_.storageBuffer8BitAccess = true;
        vulkan12Features_.shaderInt8 = true;
        vulkan12Features_.shaderFloat16 = true;
        vulkan12Features_.vulkanMemoryModel = true;
    }

    if (hasCapabilities(capabilities, RuntimeDeviceCapability::DataGraph)) {
        maintenance5Features_.maintenance5 = true;
        prependPNext(featureChain_, maintenance5Features_);
    }

    if (hasCapabilities(capabilities, RuntimeDeviceCapability::Tensors)) {
        tensorFeatures_.tensors = true;
        tensorFeatures_.shaderTensorAccess = true;
        tensorFeatures_.tensorNonPacked = true;
        prependPNext(featureChain_, tensorFeatures_);
    }

    if (hasCapabilities(capabilities, RuntimeDeviceCapability::DataGraph)) {
        dataGraphFeatures_.dataGraph = true;
        if (hasCapabilities(capabilities, RuntimeDeviceCapability::DataGraphShaderModules)) {
            dataGraphFeatures_.dataGraphShaderModule = true;
            dataGraphFeatures_.dataGraphSpecializationConstants = true;
        }
        prependPNext(featureChain_, dataGraphFeatures_);
    }

    if (hasCapabilities(capabilities, RuntimeDeviceCapability::DataGraph) &&
        hasExtension(availableExtensions, VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME)) {
        appendExtension(deviceExtensions_, VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME);
        if (supportedFeatures.dataGraphOpticalFlow) {
            opticalFlowFeatures_.dataGraphOpticalFlow = true;
            prependPNext(featureChain_, opticalFlowFeatures_);
        }
    }

    if ((hasCapabilities(capabilities, RuntimeDeviceCapability::Compute) ||
         hasCapabilities(capabilities, RuntimeDeviceCapability::DataGraphShaderModules)) &&
        hasExtension(availableExtensions, VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME)) {
        replicatedCompositesFeatures_.shaderReplicatedComposites = true;
        prependPNext(featureChain_, replicatedCompositesFeatures_);
        appendExtension(deviceExtensions_, VK_EXT_SHADER_REPLICATED_COMPOSITES_EXTENSION_NAME);
    }
    // Enable extension if available, as it is required for some platforms (e.g. MoltenVK on Darwin).
    if (hasExtension(availableExtensions, VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME)) {
        appendExtension(deviceExtensions_, VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME);
    }
}

const std::vector<const char *> &RuntimeDeviceConfiguration::extensions() const noexcept { return deviceExtensions_; }

const vk::PhysicalDeviceFeatures &RuntimeDeviceConfiguration::features() const noexcept { return deviceFeatures_; }

const void *RuntimeDeviceConfiguration::featureChain() const noexcept { return featureChain_; }

/*******************************************************************************
 * Device resources
 *******************************************************************************/

std::optional<uint32_t> findQueueFamilyIndex(const std::vector<vk::QueueFamilyProperties> &queueFamilies,
                                             vk::QueueFlags requiredFlags) {
    for (uint32_t i = 0; i < static_cast<uint32_t>(queueFamilies.size()); ++i) {
        if (queueFamilies[i].queueCount > 0 && (queueFamilies[i].queueFlags & requiredFlags) == requiredFlags) {
            return i;
        }
    }
    return std::nullopt;
}

uint32_t findMemoryType(const vk::raii::PhysicalDevice &physicalDevice, uint32_t memoryTypeBits,
                        vk::MemoryPropertyFlags requiredFlags) {
    const auto memoryProperties = physicalDevice.getMemoryProperties();
    for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i) {
        const bool supportsType = (memoryTypeBits & (uint32_t{1} << i)) != 0;
        const bool hasFlags = (memoryProperties.memoryTypes[i].propertyFlags & requiredFlags) == requiredFlags;
        if (supportsType && hasFlags) {
            return i;
        }
    }
    throw std::runtime_error("Cannot find a compatible memory type");
}

/*******************************************************************************
 * Resource creation validation
 *******************************************************************************/

void validateTensorTiling(vk::TensorTilingARM tiling, vk::TensorUsageFlagsARM usage, const std::vector<int64_t> &shape,
                          bool hasExplicitStrides) {
    if (tiling != vk::TensorTilingARM::eLinear && tiling != vk::TensorTilingARM::eOptimal) {
        throw std::runtime_error("Unsupported tensor tiling");
    }
    if (tiling == vk::TensorTilingARM::eOptimal && hasExplicitStrides) {
        throw std::runtime_error("Optimal tensor tiling must not specify strides");
    }
    if (tiling == vk::TensorTilingARM::eLinear && (usage & vk::TensorUsageFlagBitsARM::eImageAliasing)) {
        throw std::runtime_error("Linear tensors cannot use image aliasing");
    }
    if (tiling == vk::TensorTilingARM::eOptimal && (usage & vk::TensorUsageFlagBitsARM::eImageAliasing) &&
        (shape.empty() || shape.back() > 4)) {
        throw std::runtime_error("Optimal image-aliasing tensors require an innermost dimension of at most 4");
    }
}

void validateImageTiling(vk::ImageTiling tiling, vk::ImageUsageFlags usage) {
    if (tiling != vk::ImageTiling::eLinear && tiling != vk::ImageTiling::eOptimal) {
        throw std::runtime_error("Unsupported image tiling");
    }
    if (tiling == vk::ImageTiling::eLinear && (usage & vk::ImageUsageFlagBits::eTensorAliasingARM)) {
        throw std::runtime_error("Linear images cannot use tensor aliasing");
    }
}

/*******************************************************************************
 * Executable synchronization
 *******************************************************************************/

vk::PipelineBindPoint pipelineBindPoint(ExecutableKind executableKind) {
    switch (executableKind) {
    case ExecutableKind::Graph:
        return vk::PipelineBindPoint::eDataGraphARM;
    case ExecutableKind::Compute:
        return vk::PipelineBindPoint::eCompute;
    }
    throw std::runtime_error("Unsupported executable kind for pipeline bind point");
}

vk::PipelineStageFlags2 pipelineStage(ExecutableKind executableKind) {
    switch (executableKind) {
    case ExecutableKind::Graph:
        return vk::PipelineStageFlagBits2::eDataGraphARM;
    case ExecutableKind::Compute:
        return vk::PipelineStageFlagBits2::eComputeShader;
    }
    throw std::runtime_error("Unsupported executable kind for pipeline stage");
}

vk::AccessFlags2 readAccess(ExecutableKind executableKind) {
    switch (executableKind) {
    case ExecutableKind::Graph:
        return vk::AccessFlagBits2::eDataGraphReadARM;
    case ExecutableKind::Compute:
        return vk::AccessFlagBits2::eShaderRead;
    }
    throw std::runtime_error("Unsupported executable kind for read access");
}

vk::AccessFlags2 writeAccess(ExecutableKind executableKind) {
    switch (executableKind) {
    case ExecutableKind::Graph:
        return vk::AccessFlagBits2::eDataGraphWriteARM;
    case ExecutableKind::Compute:
        return vk::AccessFlagBits2::eShaderWrite;
    }
    throw std::runtime_error("Unsupported executable kind for write access");
}

/*******************************************************************************
 * Image metadata
 *******************************************************************************/

vk::ImageLayout imageLayout(vk::DescriptorType descriptorType) {
    switch (descriptorType) {
    case vk::DescriptorType::eCombinedImageSampler:
        return vk::ImageLayout::eShaderReadOnlyOptimal;
    case vk::DescriptorType::eStorageImage:
        return vk::ImageLayout::eGeneral;
    default:
        throw std::runtime_error("Descriptor type does not have an image layout");
    }
}

vk::ImageUsageFlags imageUsage(vk::DescriptorType descriptorType, bool aliased) {
    vk::ImageUsageFlags usage;
    switch (descriptorType) {
    case vk::DescriptorType::eCombinedImageSampler:
        usage |= vk::ImageUsageFlagBits::eSampled;
        break;
    case vk::DescriptorType::eStorageImage:
        usage |= vk::ImageUsageFlagBits::eStorage;
        break;
    default:
        throw std::runtime_error("Descriptor type does not have image usage flags");
    }
    return imageUsageForTiling(usage, aliased, vk::ImageTiling::eOptimal);
}

vk::ImageUsageFlags imageUsageForTiling(vk::ImageUsageFlags usage, bool aliased, vk::ImageTiling tiling) {
    if (!aliased) {
        return usage;
    }
    // Alias peers may use either sampled or storage image descriptors.
    usage |= vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage;
    usage &= ~vk::ImageUsageFlags(vk::ImageUsageFlagBits::eTensorAliasingARM);
    if (tiling == vk::ImageTiling::eOptimal) {
        usage |= vk::ImageUsageFlagBits::eTensorAliasingARM;
    }
    return usage;
}

vk::AccessFlags2 imageAccess(ExecutableKind executableKind, vk::DescriptorType descriptorType) {
    if (descriptorType == vk::DescriptorType::eCombinedImageSampler) {
        return readAccess(executableKind);
    }
    if (descriptorType == vk::DescriptorType::eStorageImage) {
        return readAccess(executableKind) | writeAccess(executableKind);
    }
    throw std::runtime_error("Descriptor type does not have image access flags");
}

/*******************************************************************************
 * Descriptor sets
 *******************************************************************************/

std::vector<std::vector<DescriptorBinding>> splitBindingsBySet(const std::vector<DescriptorBinding> &descBindings,
                                                               uint32_t maxDescriptorSets) {
    std::vector<std::vector<DescriptorBinding>> sets;
    for (const auto &descBinding : descBindings) {
        if (descBinding.set >= maxDescriptorSets) {
            throw std::runtime_error("Workload descriptor set " + std::to_string(descBinding.set) +
                                     " exceeds device maxBoundDescriptorSets " + std::to_string(maxDescriptorSets));
        }
        while (sets.size() <= descBinding.set) {
            sets.emplace_back();
        }
        sets[descBinding.set].push_back(descBinding);
    }
    return sets;
}

std::vector<vk::DescriptorSetLayout>
rawDescriptorSetLayouts(const std::vector<vk::raii::DescriptorSetLayout> &descriptorSetLayouts) {
    std::vector<vk::DescriptorSetLayout> layouts;
    layouts.reserve(descriptorSetLayouts.size());
    for (const auto &layout : descriptorSetLayouts) {
        layouts.push_back(*layout);
    }
    return layouts;
}

} // namespace mlsdk::workloadlib::detail
