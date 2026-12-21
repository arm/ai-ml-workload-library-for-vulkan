/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "mlworkloadlib/context.hpp"
#include "mlworkloadlib/status.hpp"
#include "mlworkloadlib/workload_types.hpp"

#include <vulkan/vulkan_raii.hpp>

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace mlsdk::workloadlib::detail {

struct DescriptorBinding;
struct Resource;

Status vulkanStatus(vk::Result result) noexcept;

/*******************************************************************************
 * Workload metadata
 *******************************************************************************/

ResourceKind resourceKind(vk::DescriptorType descriptorType) noexcept;
std::string_view resourceKindName(ResourceKind kind) noexcept;

// Empty or unresolved shapes produce a zero element count.
Status elementCount(const std::vector<int64_t> &shape, vk::DeviceSize &output) noexcept;
bool isKnownFormat(vk::Format format);
bool hasKnownFormatByteSize(vk::Format format);
Status byteSizeFromShapeAndStride(const std::vector<int64_t> &shape, const std::vector<int64_t> &stride,
                                  vk::DeviceSize elementSize, vk::DeviceSize &output) noexcept;
Status storageBufferByteSize(vk::DeviceSize explicitByteSize, vk::Format format, const std::vector<int64_t> &shape,
                             const std::vector<int64_t> &stride, vk::DeviceSize fallbackElementCount,
                             vk::DeviceSize &output) noexcept;
Status formatByteSize(vk::Format format, vk::DeviceSize &output) noexcept;
vk::DeviceSize resourceByteSize(const Resource &resource);

void validateSpecializationInfo(const SpecializationInfo &specializationInfo, std::string_view description);

/*******************************************************************************
 * Instance creation
 *******************************************************************************/

vk::raii::Instance createVulkanInstance(vk::raii::Context &context, std::string_view applicationName);

/*******************************************************************************
 * Extension and capability support
 *******************************************************************************/

bool hasCapabilities(RuntimeDeviceCapability selected, RuntimeDeviceCapability required) noexcept;
bool hasExtension(const std::vector<vk::ExtensionProperties> &extensions, std::string_view name);
bool hasExtension(const std::vector<const char *> &extensions, std::string_view name);
bool hasExtensions(const std::vector<vk::ExtensionProperties> &availableExtensions,
                   const std::vector<const char *> &requiredExtensions);
void appendExtension(std::vector<const char *> &extensions, const char *name);
std::vector<const char *> requiredWorkloadDeviceExtensions(const RuntimeContextDeviceRequirements &requirements);
vk::QueueFlags requiredWorkloadQueueFlags(const RuntimeContextDeviceRequirements &requirements);

/*******************************************************************************
 * Vulkan structure chains
 *******************************************************************************/

template <typename Current, typename Next> void insertPNextAfter(Current &current, Next &next) noexcept {
    next.pNext = current.pNext;
    current.pNext = &next;
}

template <typename Next> void prependPNext(void *&head, Next &next) noexcept {
    next.pNext = head;
    head = &next;
}

/*******************************************************************************
 * Device configuration
 *******************************************************************************/

struct RuntimeDeviceFeatures {
    vk::Bool32 pipelineCreationCacheControl = false;
    vk::Bool32 dataGraphOpticalFlow = false;
};

RuntimeDeviceFeatures queryRuntimeDeviceFeatures(const vk::raii::PhysicalDevice &physicalDevice,
                                                 const std::vector<vk::ExtensionProperties> &availableExtensions);

class RuntimeDeviceConfiguration {
  public:
    RuntimeDeviceConfiguration(const std::vector<vk::ExtensionProperties> &availableExtensions,
                               std::vector<const char *> deviceExtensions,
                               const RuntimeContextDeviceRequirements &requirements,
                               RuntimeDeviceFeatures supportedFeatures = {});
    RuntimeDeviceConfiguration(const RuntimeDeviceConfiguration &) = delete;
    RuntimeDeviceConfiguration &operator=(const RuntimeDeviceConfiguration &) = delete;
    RuntimeDeviceConfiguration(RuntimeDeviceConfiguration &&) = delete;
    RuntimeDeviceConfiguration &operator=(RuntimeDeviceConfiguration &&) = delete;
    ~RuntimeDeviceConfiguration() = default;

    const std::vector<const char *> &extensions() const noexcept;
    const vk::PhysicalDeviceFeatures &features() const noexcept;
    const void *featureChain() const noexcept;

  private:
    vk::PhysicalDeviceFeatures deviceFeatures_;
    vk::PhysicalDeviceVulkan12Features vulkan12Features_;
    vk::PhysicalDeviceVulkan13Features vulkan13Features_;
    vk::PhysicalDeviceMaintenance5FeaturesKHR maintenance5Features_;
    vk::PhysicalDeviceTensorFeaturesARM tensorFeatures_;
    vk::PhysicalDeviceDataGraphFeaturesARM dataGraphFeatures_;
    vk::PhysicalDeviceDataGraphOpticalFlowFeaturesARM opticalFlowFeatures_;
    vk::PhysicalDeviceShaderReplicatedCompositesFeaturesEXT replicatedCompositesFeatures_;
    std::vector<const char *> deviceExtensions_;
    void *featureChain_;
};

/*******************************************************************************
 * Device resources
 *******************************************************************************/

std::optional<uint32_t> findQueueFamilyIndex(const std::vector<vk::QueueFamilyProperties> &queueFamilies,
                                             vk::QueueFlags requiredFlags);
uint32_t findMemoryType(const vk::raii::PhysicalDevice &physicalDevice, uint32_t memoryTypeBits,
                        vk::MemoryPropertyFlags requiredFlags);

/*******************************************************************************
 * Resource creation validation
 *******************************************************************************/

void validateTensorTiling(vk::TensorTilingARM tiling, vk::TensorUsageFlagsARM usage, const std::vector<int64_t> &shape,
                          bool hasExplicitStrides);
// Packed formats require block scaling metadata, which the caller validates before opting in.
void validateTensorMetadata(vk::Format format, const std::vector<int64_t> &shape, const std::vector<int64_t> &stride,
                            bool allowPackedBlocks = false);
std::vector<int64_t> deriveScalePlaneStrides(const std::vector<int64_t> &valueStrides, int64_t valueBlockBytes);
vk::ImageAspectFlags imageAspectMask(vk::Format format);
Status validateImageSubresourceAspects(vk::Format format, vk::DescriptorType descriptorType,
                                       vk::ImageAspectFlags aspects);
vk::ImageViewType imageViewType(vk::ImageType imageType);
void validateImageTiling(vk::ImageTiling tiling, vk::ImageUsageFlags usage);

/*******************************************************************************
 * Executable synchronization
 *******************************************************************************/

vk::PipelineBindPoint pipelineBindPoint(ExecutableKind executableKind);
vk::PipelineStageFlags2 pipelineStage(ExecutableKind executableKind);
vk::AccessFlags2 readAccess(ExecutableKind executableKind);
vk::AccessFlags2 writeAccess(ExecutableKind executableKind);

/*******************************************************************************
 * Image metadata
 *******************************************************************************/

vk::ImageLayout imageLayout(vk::DescriptorType descriptorType);
vk::ImageUsageFlags imageUsage(vk::DescriptorType descriptorType, bool aliased);
vk::ImageUsageFlags imageUsageForTiling(vk::ImageUsageFlags usage, bool aliased, vk::ImageTiling tiling);
vk::AccessFlags2 imageAccess(ExecutableKind executableKind, vk::DescriptorType descriptorType);

/*******************************************************************************
 * Descriptor sets
 *******************************************************************************/

std::vector<std::vector<DescriptorBinding>> splitBindingsBySet(const std::vector<DescriptorBinding> &descBindings,
                                                               uint32_t maxDescriptorSets);

std::vector<vk::DescriptorSetLayout>
rawDescriptorSetLayouts(const std::vector<vk::raii::DescriptorSetLayout> &descriptorSetLayouts);

} // namespace mlsdk::workloadlib::detail
