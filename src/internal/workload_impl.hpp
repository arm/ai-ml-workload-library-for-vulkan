/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "mlworkloadlib/workload.hpp"

#include <vulkan/vulkan.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace mlsdk::workloadlib::detail {

class WorkloadSourceStorage {
  public:
    virtual ~WorkloadSourceStorage() = default;

    WorkloadSourceStorage(const WorkloadSourceStorage &) = delete;
    WorkloadSourceStorage &operator=(const WorkloadSourceStorage &) = delete;
    WorkloadSourceStorage(WorkloadSourceStorage &&) = delete;
    WorkloadSourceStorage &operator=(WorkloadSourceStorage &&) = delete;

  protected:
    WorkloadSourceStorage() = default;
};

/*******************************************************************************
 * Internal workload representation
 *******************************************************************************/

struct DescriptorBinding {
    uint32_t resourceIndex = 0;
    uint32_t set = 0;
    uint32_t binding = 0;
    ResourceAccess access = ResourceAccess::ReadWrite;
};

struct Resource {
    enum class Role {
        Input,
        Output,
        Intermediate,
        Constant,
    };

    struct TensorMetadata {
        vk::TensorUsageFlagsARM usage;
        std::optional<ScaledTensorConfig> scaledTensorConfig;
        std::vector<int64_t> scaleShape;
    };

    struct BufferMetadata {
        vk::DeviceSize byteSize = 0;
        vk::BufferUsageFlags usage;
    };

    struct ImageMetadata {
        struct SamplerConfig {
            vk::Filter minFilter = vk::Filter::eNearest;
            vk::Filter magFilter = vk::Filter::eNearest;
            vk::SamplerMipmapMode mipmapMode = vk::SamplerMipmapMode::eNearest;
            vk::SamplerAddressMode addressModeU = vk::SamplerAddressMode::eClampToEdge;
            vk::SamplerAddressMode addressModeV = vk::SamplerAddressMode::eClampToEdge;
            vk::SamplerAddressMode addressModeW = vk::SamplerAddressMode::eClampToEdge;
            vk::BorderColor borderColor = vk::BorderColor::eFloatTransparentBlack;
        };

        vk::Extent3D extent;
        vk::ImageUsageFlags usage;
        vk::ImageLayout layout = vk::ImageLayout::eUndefined;
        vk::ImageSubresourceRange subresourceRange;
        std::optional<SamplerConfig> samplerConfig;
        vk::ImageType imageType = vk::ImageType::e2D;
        std::optional<OpticalFlowRole> opticalFlowRole = std::nullopt;
    };

    std::string name;
    Role role = Role::Input;
    std::optional<vk::DescriptorType> descriptorType;
    vk::Format format = vk::Format::eUndefined;
    std::vector<int64_t> shape;
    std::vector<int64_t> stride;
    vk::DeviceSize elementCount = 0;
    std::optional<uint32_t> aliasGroupId;
    std::variant<std::monostate, TensorMetadata, BufferMetadata, ImageMetadata> metadata;
    bool requiresBoundMemoryInfo = false;

    // Role conversion
    static Role publicRoleForAccess(ResourceAccess access);
    static ResourceAccess accessForRole(Role role);

    vk::DeviceSize byteSize() const;

    // Image resource queries
    std::optional<vk::Extent3D> imageExtentIfKnown() const;
    vk::Extent3D imageExtent() const;
    vk::ImageLayout requiredImageLayout() const;
    vk::ImageSubresourceRange requiredImageSubresourceRange() const;
};

inline const Resource::TensorMetadata &tensorMetadata(const Resource &resource) {
    return std::get<Resource::TensorMetadata>(resource.metadata);
}

inline const Resource::BufferMetadata &bufferMetadata(const Resource &resource) {
    return std::get<Resource::BufferMetadata>(resource.metadata);
}

inline const Resource::ImageMetadata &imageMetadata(const Resource &resource) {
    return std::get<Resource::ImageMetadata>(resource.metadata);
}

struct Module {
    std::string name;
    std::string entryPoint;
    ModuleCodeKind codeKind = ModuleCodeKind::Spirv;
    std::vector<uint32_t> code;
    std::string source;
    std::string buildOptions;
    std::vector<std::filesystem::path> includeDirs;
};

struct Constant {
    static constexpr int64_t unspecifiedSparsityDimension = -1;

    uint32_t resourceIndex = 0;
    ArrayView<const uint8_t> payloadView;
    int64_t sparsityDimension = unspecifiedSparsityDimension;

    bool hasSparsity() const noexcept { return sparsityDimension >= 0; }
};

struct GraphConstantBinding {
    uint32_t graphConstantId = 0;
    uint32_t constantIndex = 0;
};

struct Executable {
    std::string name;
    ExecutableKind type = ExecutableKind::Graph;
    std::optional<uint32_t> moduleIndex;
    std::optional<vk::DataGraphPipelineOpticalFlowCreateInfoARM> opticalFlow;
    std::vector<DescriptorBinding> bindings;
    std::array<uint32_t, 3> dispatchShape = {};
    std::vector<GraphConstantBinding> constantBindings;
    std::string dataGraphPipelineIdentifier;
    vk::PipelineCreateFlags2 dataGraphPipelineFlags;
    SpecializationInfo specializationInfo;
    std::vector<vk::PushConstantRange> pushConstantRanges;
    uint32_t pushConstantSize = 0;
    bool implicitBarrier = true;
};

} // namespace mlsdk::workloadlib::detail

namespace mlsdk::workloadlib {

/*******************************************************************************
 * Implementation state
 *******************************************************************************/

struct Workload::Impl {
    using Constant = detail::Constant;
    using DescriptorBinding = detail::DescriptorBinding;
    using Executable = detail::Executable;
    using Module = detail::Module;
    using Resource = detail::Resource;

    /***************************************************************************
     * Metadata queries
     **************************************************************************/

    uint32_t publicResourceIndex(OpticalFlowRole role) const;
    ResourceAccess resourceAccess(uint32_t resourceIndex) const;
    vk::DescriptorType descriptorTypeForBinding(const DescriptorBinding &descBinding) const;

    /***************************************************************************
     * Stored metadata
     **************************************************************************/

    std::unique_ptr<detail::WorkloadSourceStorage> sourceStorage;

    std::vector<Resource> resources;
    std::vector<uint32_t> publicResourceIndices;

    std::vector<Module> modules;

    std::vector<uint32_t> placeholderModuleIndices;

    std::vector<Constant> constants;
    std::vector<Executable> executables;
};

} // namespace mlsdk::workloadlib
