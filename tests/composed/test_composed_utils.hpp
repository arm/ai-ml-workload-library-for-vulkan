/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "test_resource_requirements.hpp"
#include "test_spirv_utils.hpp"

#include "mlworkloadlib/workload.hpp"

#ifdef ML_WORKLOAD_LIB_ENABLE_VGF_SUPPORT
#    include "vgf/test_vgf_utils.hpp"
#endif

#include <vulkan/vulkan_core.h>

#include <cstdint>
#include <vector>

namespace mlsdk::workloadlib::test {

inline DispatchShape dispatchForNhwcTensor(const std::vector<int64_t> &shape) {
    return {static_cast<uint32_t>(shape.at(1)), static_cast<uint32_t>(shape.at(2)), static_cast<uint32_t>(shape.at(3))};
}

inline std::vector<uint32_t> tensorArithmeticSpirv(bool subtract) {
    auto assembly = readSpvasmFile(ML_WORKLOAD_LIB_TENSOR_ADD_SPVASM);
    if (subtract) {
        replace(assembly, "%firstInput Binding 0", "%firstInput Binding 1");
        replace(assembly, "%secondInput Binding 2", "%secondInput Binding 4");
        replace(assembly, "%outputData Binding 3", "%outputData Binding 5");
        replace(assembly, "OpIAdd", "OpISub");
    }
    return assembleSpirv(assembly);
}

inline ComputeShaderDescription makeTensorAddDescription(std::vector<int64_t> shape) {
    ComputeShaderDescription description;
    description.module.codeKind = ModuleCodeKind::Spirv;
    description.module.spirv = tensorArithmeticSpirv(false);
    description.entryPoint = "main";
    description.dispatch = dispatchForNhwcTensor(shape);
    auto requirements = tensorRequirements(vk::Format::eR8Sint, std::move(shape));
    requirements.tensor.usage = vk::TensorUsageFlagBitsARM::eShader;
    description.resources = {
        {"first_input", 0, 0, ResourceAccess::Read, requirements},
        {"second_input", 0, 2, ResourceAccess::Read, requirements},
        {"output", 0, 3, ResourceAccess::Write, requirements},
    };
    return description;
}

inline ComputeShaderDescription makeTensorSubtractDescription(std::vector<int64_t> shape) {
    ComputeShaderDescription description;
    description.module.codeKind = ModuleCodeKind::Spirv;
    description.module.spirv = tensorArithmeticSpirv(true);
    description.entryPoint = "main";
    description.dispatch = dispatchForNhwcTensor(shape);
    auto requirements = tensorRequirements(vk::Format::eR8Sint, std::move(shape));
    requirements.tensor.usage = vk::TensorUsageFlagBitsARM::eShader;
    description.resources = {
        {"first_input", 0, 1, ResourceAccess::Read, requirements},
        {"second_input", 0, 4, ResourceAccess::Read, requirements},
        {"output", 0, 5, ResourceAccess::Write, requirements},
    };
    return description;
}

inline DataGraphDescription makeMaxpool8x8To4x4Description() {
    DataGraphDescription description;
    description.module.codeKind = ModuleCodeKind::Spirv;
    description.module.spirv = assembleMaxpool8x8To4x4Spirv("standalone_maxpool_8x8_to_4x4", {0, 0, 1, 1});
    description.entryPoint = "main";
    description.resources = {
        {"input", 0, 0, ResourceAccess::Read, tensorRequirements(vk::Format::eR8Sint, {1, 8, 8, 16})},
        {"output", 1, 1, ResourceAccess::Write, tensorRequirements(vk::Format::eR8Sint, {1, 4, 4, 16})},
    };
    return description;
}

} // namespace mlsdk::workloadlib::test
