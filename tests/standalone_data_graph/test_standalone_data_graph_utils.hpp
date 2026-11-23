/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "test_resource_requirements.hpp"
#include "test_spirv_utils.hpp"

#include "mlworkloadlib/workload.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mlsdk::workloadlib::test {

inline std::vector<uint32_t> assembleScaledPassthroughSpirv() {
    return assembleSpirv(R"(
               OpCapability VulkanMemoryModel
               OpCapability Shader
               OpCapability TensorsARM
               OpCapability GraphARM
               OpCapability Float8EXT
               OpCapability Float8UnsignedE8M0EXT
               OpCapability TensorsBlockScaledARM
               OpExtension "SPV_ARM_tensors"
               OpExtension "SPV_ARM_graph"
               OpExtension "SPV_EXT_float8"
               OpExtension "SPV_EXT_ocp_microscaling_types"
               OpExtension "SPV_ARM_tensors_block_scaled"
               OpExtension "SPV_KHR_vulkan_memory_model"
               OpMemoryModel Logical Vulkan
               OpDecorate %input Binding 0
               OpDecorate %input DescriptorSet 0
               OpDecorate %output Binding 1
               OpDecorate %output DescriptorSet 0
       %fp8 = OpTypeFloat 8 Float8E4M3EXT
     %e8m0 = OpTypeFloat 8 Float8UnsignedE8M0EXT
      %uint = OpTypeInt 32 0
        %u0 = OpConstant %uint 0
        %u1 = OpConstant %uint 1
       %u32 = OpConstant %uint 32
       %u64 = OpConstant %uint 64
     %array1 = OpTypeArray %uint %u1
      %shape = OpConstantComposite %array1 %u64
%block_shape = OpConstantComposite %array1 %u32
     %scaled = OpTypeTensorScaledBlockARM %fp8 %e8m0 %block_shape
     %tensor = OpTypeTensorARM %scaled %u1 %shape
        %ptr = OpTypePointer UniformConstant %tensor
      %input = OpVariable %ptr UniformConstant
     %output = OpVariable %ptr UniformConstant
 %graph_type = OpTypeGraphARM 1 %tensor %tensor
               OpGraphEntryPointARM %graph "main" %input %output
      %graph = OpGraphARM %graph_type
         %in = OpGraphInputARM %tensor %u0
               OpGraphSetOutputARM %in %u0
               OpGraphEndARM
)");
}

inline DataGraphDescription
makeScaledPassthroughDescription(vk::TensorUsageFlagsARM usage = vk::TensorUsageFlagBitsARM::eDataGraph) {
    DataGraphDescription description;
    description.module.codeKind = ModuleCodeKind::Spirv;
    description.module.spirv = assembleScaledPassthroughSpirv();
    description.entryPoint = "main";
    auto requirements = tensorRequirements(vk::Format::eR8SfloatFpencodingFloat8E4M3ARM, {64});
    requirements.tensor.usage = usage;
    requirements.tensor.scaledTensorConfig = ScaledTensorConfig{{32}, TensorScaleFormat::E8M0};
    description.resources = {{"input", 0, 0, ResourceAccess::Read, requirements},
                             {"output", 0, 1, ResourceAccess::Write, requirements}};
    return description;
}

inline DataGraphDescription makeMaxpoolDescription() {
    DataGraphDescription description;
    description.module.codeKind = ModuleCodeKind::Spirv;
    description.module.spirv = assembleMaxpool16x16To8x8Spirv("standalone_maxpool", {0, 0, 1, 1});
    description.entryPoint = "main";
    description.resources = {
        {"input", 0, 0, ResourceAccess::Read, tensorRequirements(vk::Format::eR8Sint, {1, 16, 16, 16})},
        {"output", 1, 1, ResourceAccess::Write, tensorRequirements(vk::Format::eR8Sint, {1, 8, 8, 16})},
    };
    return description;
}

inline std::vector<std::byte> makeBoolSpecializationConstantData(bool value) {
    const uint32_t encodedValue = value ? 1U : 0U;
    return {static_cast<std::byte>(encodedValue & 0xFFU), static_cast<std::byte>((encodedValue >> 8U) & 0xFFU),
            static_cast<std::byte>((encodedValue >> 16U) & 0xFFU),
            static_cast<std::byte>((encodedValue >> 24U) & 0xFFU)};
}

inline DataGraphDescription makeArshiftSpecBoolDescription(bool round) {
    DataGraphDescription description;
    description.module.codeKind = ModuleCodeKind::Spirv;
    description.module.spirv = assembleArshiftSpecBoolSpirv();
    description.entryPoint = "spec_arshift";
    description.resources = {
        {"input", 0, 0, ResourceAccess::Read, tensorRequirements(vk::Format::eR16Uint, {4})},
        {"shift", 0, 1, ResourceAccess::Read, tensorRequirements(vk::Format::eR16Uint, {4})},
        {"output", 0, 2, ResourceAccess::Write, tensorRequirements(vk::Format::eR16Uint, {4})},
    };
    description.pipeline.specializationInfo.mapEntries = {vk::SpecializationMapEntry(0, 0, sizeof(uint32_t))};
    description.pipeline.specializationInfo.data = makeBoolSpecializationConstantData(round);
    return description;
}

inline DataGraphDescription makeAddF32ConstantDescription(const std::vector<float> &constant) {
    DataGraphDescription description;
    description.module.codeKind = ModuleCodeKind::Spirv;
    description.module.spirv = assembleAddF32ConstantSpirv("standalone_add_f32_constant", {0, 0, 1, 1});
    description.entryPoint = "main";
    description.resources = {
        {"input", 0, 0, ResourceAccess::Read, tensorRequirements(vk::Format::eR32Sfloat, {1, 3, 2, 1})},
        {"output", 1, 1, ResourceAccess::Write, tensorRequirements(vk::Format::eR32Sfloat, {1, 3, 2, 1})},
    };
    description.constants = {{"constant", tensorRequirements(vk::Format::eR32Sfloat, {1, 3, 2, 1}), constant.data(),
                              constant.size() * sizeof(float)}};
    return description;
}

inline DataGraphDescription makeConv2dRescaleConstantDescription(const std::vector<int8_t> &weights) {
    DataGraphDescription description;
    description.module.codeKind = ModuleCodeKind::Spirv;
    description.module.spirv = assembleConv2dRescaleConstantSpirv("standalone_conv2d_rescale_constant", {0, 0, 1, 1});
    description.entryPoint = "main";
    description.resources = {
        {"input", 0, 0, ResourceAccess::Read, tensorRequirements(vk::Format::eR8Sint, {1, 16, 16, 16})},
        {"output", 1, 1, ResourceAccess::Write, tensorRequirements(vk::Format::eR8Sint, {1, 8, 8, 16})},
    };
    description.constants = {{"weights", tensorRequirements(vk::Format::eR8Sint, {16, 2, 2, 16}), weights.data(),
                              weights.size() * sizeof(int8_t)}};
    return description;
}

} // namespace mlsdk::workloadlib::test
