/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "internal/session_tiling.hpp"
#include "internal/utils.hpp"
#include "internal/workload_builder.hpp"
#include "internal/workload_impl.hpp"
#include "test_resource_requirements.hpp"

#include <gtest/gtest.h>
#include <vulkan/vulkan.hpp>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace mlsdk::workloadlib;
using namespace mlsdk::workloadlib::detail;

Resource makeStridedBufferResource(std::vector<int64_t> shape, std::vector<int64_t> stride) {
    Resource resource;
    resource.descriptorType = vk::DescriptorType::eStorageBuffer;
    resource.format = vk::Format::eR32Sint;
    resource.shape = std::move(shape);
    resource.stride = std::move(stride);
    resource.metadata = Resource::BufferMetadata{0, vk::BufferUsageFlagBits::eStorageBuffer};
    return resource;
}

TEST(InternalUtils, RejectsElementCountOverflow) {
    const std::vector<int64_t> shape = {std::numeric_limits<int64_t>::max(), 3};

    vk::DeviceSize count = 17;
    EXPECT_EQ(elementCount(shape, count), Status::InvalidArgument);
    EXPECT_EQ(count, 17u);
}

TEST(InternalUtils, ModuleImplementationSelectsEntryPoint) {
    ModuleImplementation implementation;
    implementation.codeKind = ModuleCodeKind::Spirv;
    implementation.spirv = {0x07230203};
    Module module;
    ASSERT_EQ(moduleFromImplementation(implementation, "module", "original", module), Status::Success);
    EXPECT_EQ(module.entryPoint, "original");
    implementation.entryPoint = "replacement";
    ASSERT_EQ(moduleFromImplementation(implementation, "module", "original", module), Status::Success);
    EXPECT_EQ(module.entryPoint, "replacement");
    implementation.entryPoint = "";
    EXPECT_EQ(moduleFromImplementation(implementation, "module", "original", module), Status::InvalidArgument);
    EXPECT_EQ(module.entryPoint, "replacement");
}

TEST(InternalUtils, ComputesStridedResourceByteSizeWithCheckedArithmetic) {
    const auto resource = makeStridedBufferResource({4}, {static_cast<int64_t>(sizeof(int32_t))});

    vk::DeviceSize size = 0;
    EXPECT_EQ(storageBufferByteSize(0, resource.format, resource.shape, resource.stride, 0, size), Status::Success);
    EXPECT_EQ(size, 4 * sizeof(int32_t));
}

TEST(InternalUtils, RejectsInvalidStridedResourceShape) {
    const auto resource = makeStridedBufferResource({0}, {static_cast<int64_t>(sizeof(int32_t))});

    vk::DeviceSize size = 17;
    EXPECT_EQ(storageBufferByteSize(0, resource.format, resource.shape, resource.stride, 0, size),
              Status::InvalidArgument);
    EXPECT_EQ(size, 17u);
}

TEST(InternalUtils, RejectsNegativeResourceStride) {
    const auto resource = makeStridedBufferResource({4}, {-1});

    vk::DeviceSize size = 17;
    EXPECT_EQ(storageBufferByteSize(0, resource.format, resource.shape, resource.stride, 0, size),
              Status::InvalidArgument);
    EXPECT_EQ(size, 17u);
}

TEST(InternalUtils, RejectsResourceByteSizeOverflow) {
    const auto resource = makeStridedBufferResource({std::numeric_limits<int64_t>::max()}, {3});

    vk::DeviceSize size = 17;
    EXPECT_EQ(storageBufferByteSize(0, resource.format, resource.shape, resource.stride, 0, size),
              Status::InvalidArgument);
    EXPECT_EQ(size, 17u);
}

TEST(InternalUtils, SplitsDescriptorBindingsWithinDeviceLimit) {
    const std::vector<DescriptorBinding> bindings = {{0, 1, 0, ResourceAccess::Read}};

    const auto sets = splitBindingsBySet(bindings, 2);

    ASSERT_EQ(sets.size(), 2);
    ASSERT_EQ(sets[0].size(), 0);
    ASSERT_EQ(sets[1].size(), 1);
    EXPECT_EQ(sets[1][0].set, 1);
}

TEST(InternalUtils, RejectsDescriptorSetBeyondDeviceLimit) {
    const std::vector<DescriptorBinding> bindings = {{0, 2, 0, ResourceAccess::Read}};

    EXPECT_THROW((void)splitBindingsBySet(bindings, 2), std::runtime_error);
}

template <typename Feature> const Feature *findFeature(const RuntimeDeviceConfiguration &configuration) {
    auto *feature = static_cast<const vk::BaseInStructure *>(configuration.featureChain());
    for (; feature; feature = feature->pNext) {
        if (feature->sType == Feature::structureType) {
            return reinterpret_cast<const Feature *>(feature);
        }
    }
    return nullptr;
}

constexpr VkExtensionProperties opticalFlowExtension{VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME,
                                                     VK_ARM_DATA_GRAPH_OPTICAL_FLOW_SPEC_VERSION};

TEST(InternalUtils, PreservesDefaultRuntimeDeviceRequirements) {
    const RuntimeContextDeviceRequirements requirements;
    const auto extensions = requiredWorkloadDeviceExtensions(requirements);
    EXPECT_TRUE(hasExtension(extensions, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME));
    EXPECT_TRUE(hasExtension(extensions, VK_KHR_MAINTENANCE_5_EXTENSION_NAME));
    EXPECT_TRUE(hasExtension(extensions, VK_ARM_DATA_GRAPH_EXTENSION_NAME));
    EXPECT_TRUE(hasExtension(extensions, VK_ARM_TENSORS_EXTENSION_NAME));
    EXPECT_EQ(requiredWorkloadQueueFlags(requirements), vk::QueueFlagBits::eCompute | vk::QueueFlagBits::eDataGraphARM);

    const RuntimeDeviceConfiguration configuration({}, extensions, requirements);
    EXPECT_FALSE(hasExtension(configuration.extensions(), VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME));
    EXPECT_EQ(findFeature<vk::PhysicalDeviceDataGraphOpticalFlowFeaturesARM>(configuration), nullptr);
    EXPECT_TRUE(configuration.features().shaderInt16);
    EXPECT_TRUE(configuration.features().shaderInt64);
    const auto *graphFeatures = findFeature<vk::PhysicalDeviceDataGraphFeaturesARM>(configuration);
    ASSERT_NE(graphFeatures, nullptr);
    EXPECT_TRUE(graphFeatures->dataGraph);
    EXPECT_TRUE(graphFeatures->dataGraphShaderModule);
    EXPECT_TRUE(graphFeatures->dataGraphSpecializationConstants);
    const auto *tensorFeatures = findFeature<vk::PhysicalDeviceTensorFeaturesARM>(configuration);
    ASSERT_NE(tensorFeatures, nullptr);
    EXPECT_TRUE(tensorFeatures->tensors);
}

TEST(InternalUtils, SelectsComputeOnlyRuntimeDeviceCapability) {
    RuntimeContextDeviceRequirements requirements;
    requirements.capabilities = RuntimeDeviceCapability::Compute;

    const auto extensions = requiredWorkloadDeviceExtensions(requirements);
    EXPECT_FALSE(hasExtension(extensions, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME));
    EXPECT_FALSE(hasExtension(extensions, VK_KHR_MAINTENANCE_5_EXTENSION_NAME));
    EXPECT_FALSE(hasExtension(extensions, VK_ARM_DATA_GRAPH_EXTENSION_NAME));
    EXPECT_FALSE(hasExtension(extensions, VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME));
    EXPECT_FALSE(hasExtension(extensions, VK_ARM_TENSORS_EXTENSION_NAME));
    EXPECT_EQ(requiredWorkloadQueueFlags(requirements), vk::QueueFlagBits::eCompute);

    const RuntimeDeviceConfiguration configuration({opticalFlowExtension}, extensions, requirements);
    EXPECT_FALSE(hasExtension(configuration.extensions(), VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME));
    EXPECT_TRUE(configuration.features().shaderInt16);
    const auto *vulkan13Features =
        static_cast<const vk::PhysicalDeviceVulkan13Features *>(configuration.featureChain());
    EXPECT_EQ(vulkan13Features->sType, vk::StructureType::ePhysicalDeviceVulkan13Features);
    EXPECT_TRUE(vulkan13Features->synchronization2);
}

TEST(InternalUtils, SelectsDataGraphOnlyRuntimeDeviceCapability) {
    RuntimeContextDeviceRequirements requirements;
    requirements.capabilities = RuntimeDeviceCapability::DataGraph;

    const auto extensions = requiredWorkloadDeviceExtensions(requirements);
    EXPECT_TRUE(hasExtension(extensions, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME));
    EXPECT_TRUE(hasExtension(extensions, VK_KHR_MAINTENANCE_5_EXTENSION_NAME));
    EXPECT_TRUE(hasExtension(extensions, VK_ARM_DATA_GRAPH_EXTENSION_NAME));
    EXPECT_FALSE(hasExtension(extensions, VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME));
    EXPECT_FALSE(hasExtension(extensions, VK_ARM_TENSORS_EXTENSION_NAME));
    EXPECT_EQ(requiredWorkloadQueueFlags(requirements), vk::QueueFlagBits::eDataGraphARM);

    RuntimeDeviceFeatures supportedFeatures;
    supportedFeatures.dataGraphOpticalFlow = true;
    const RuntimeDeviceConfiguration configuration({opticalFlowExtension}, extensions, requirements, supportedFeatures);
    EXPECT_TRUE(hasExtension(configuration.extensions(), VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME));
    const auto *graphFeatures = findFeature<vk::PhysicalDeviceDataGraphFeaturesARM>(configuration);
    const auto *opticalFlow = findFeature<vk::PhysicalDeviceDataGraphOpticalFlowFeaturesARM>(configuration);
    ASSERT_NE(opticalFlow, nullptr);
    EXPECT_TRUE(opticalFlow->dataGraphOpticalFlow);
    ASSERT_NE(graphFeatures, nullptr);
    EXPECT_TRUE(graphFeatures->dataGraph);
    EXPECT_FALSE(graphFeatures->dataGraphShaderModule);
    EXPECT_FALSE(graphFeatures->dataGraphSpecializationConstants);
    EXPECT_FALSE(configuration.features().shaderInt16);
}

TEST(InternalUtils, KeepsDataGraphEnabledWhenOpticalFlowFeatureIsUnsupported) {
    RuntimeContextDeviceRequirements requirements;
    requirements.capabilities = RuntimeDeviceCapability::DataGraph;
    const RuntimeDeviceConfiguration configuration({opticalFlowExtension},
                                                   requiredWorkloadDeviceExtensions(requirements), requirements);
    EXPECT_TRUE(hasExtension(configuration.extensions(), VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME));
    EXPECT_EQ(findFeature<vk::PhysicalDeviceDataGraphOpticalFlowFeaturesARM>(configuration), nullptr);
    const auto *graphFeatures = findFeature<vk::PhysicalDeviceDataGraphFeaturesARM>(configuration);
    ASSERT_NE(graphFeatures, nullptr);
    EXPECT_TRUE(graphFeatures->dataGraph);
}

TEST(InternalUtils, ShaderModulesIncludeDataGraphCapability) {
    RuntimeContextDeviceRequirements requirements;
    requirements.capabilities = RuntimeDeviceCapability::DataGraphShaderModules;
    const auto extensions = requiredWorkloadDeviceExtensions(requirements);
    EXPECT_TRUE(hasExtension(extensions, VK_ARM_DATA_GRAPH_EXTENSION_NAME));
    EXPECT_EQ(requiredWorkloadQueueFlags(requirements), vk::QueueFlagBits::eDataGraphARM);

    const RuntimeDeviceConfiguration configuration({}, extensions, requirements);
    const auto *graphFeatures = findFeature<vk::PhysicalDeviceDataGraphFeaturesARM>(configuration);
    ASSERT_NE(graphFeatures, nullptr);
    EXPECT_TRUE(graphFeatures->dataGraph);
    EXPECT_TRUE(graphFeatures->dataGraphShaderModule);
    EXPECT_TRUE(configuration.features().shaderInt16);
}

TEST(InternalUtils, RejectsInvalidRuntimeDeviceCapabilities) {
    RuntimeContextDeviceRequirements requirements;
    requirements.capabilities = RuntimeDeviceCapability{};
    EXPECT_THROW((void)requiredWorkloadQueueFlags(requirements), std::runtime_error);

    requirements.capabilities = static_cast<RuntimeDeviceCapability>(0x09);
    EXPECT_THROW((void)requiredWorkloadQueueFlags(requirements), std::runtime_error);

    requirements.capabilities = static_cast<RuntimeDeviceCapability>(0x10);
    EXPECT_THROW((void)requiredWorkloadQueueFlags(requirements), std::runtime_error);
}

} // namespace
