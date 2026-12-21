/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "add_buffers_spirv.hpp"
#include "mlworkloadlib/session.hpp"
#include "mlworkloadlib/status.hpp"
#include "mlworkloadlib/workload.hpp"
#include "mlworkloadlib_utils/mapped_device_memory.hpp"
#include "mlworkloadlib_utils/workload_metadata.hpp"

#include <vulkan/vulkan_raii.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace mlsdk::workloadlib::samples {

inline void checkBinding(Status status) {
    if (status != Status::Success) {
        throw std::runtime_error("Binding update failed: " + std::string(statusMessage(status)));
    }
}

inline void configureSession(Session &session) {
    std::string diagnostic;
    if (session.configure(&diagnostic) != Status::Success) {
        throw std::runtime_error(diagnostic);
    }
}

// [compute-description-begin]
inline ComputeShaderDescription addBuffersDescription(std::size_t elementCount) {
    ComputeShaderDescription description;
    description.module.codeKind = ModuleCodeKind::Spirv;
    description.module.spirv.assign(addBuffersSpirv.begin(), addBuffersSpirv.end());
    description.dispatch = {static_cast<uint32_t>(elementCount), 1, 1};

    const auto byteSize = static_cast<vk::DeviceSize>(elementCount * sizeof(int32_t));
    description.resources = {
        {"lhs", 0, 0, ResourceAccess::Read, utils::bufferRequirements(byteSize)},
        {"rhs", 0, 1, ResourceAccess::Read, utils::bufferRequirements(byteSize)},
        {"output", 0, 2, ResourceAccess::Write, utils::bufferRequirements(byteSize)},
    };
    return description;
}
// [compute-description-end]

} // namespace mlsdk::workloadlib::samples
