/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mlworkloadlib/status.hpp"

namespace mlsdk::workloadlib {

std::string_view statusMessage(Status status) noexcept {
    switch (status) {
    case Status::Success:
        return "Success";
    case Status::InvalidArgument:
        return "Invalid argument";
    case Status::InvalidState:
        return "Invalid state";
    case Status::OutOfRange:
        return "Out of range";
    case Status::NotFound:
        return "Not found";
    case Status::Unsupported:
        return "Unsupported operation or capability";
    case Status::IncompatibleVersion:
        return "Incompatible version";
    case Status::IoError:
        return "I/O error";
    case Status::InvalidWorkload:
        return "Invalid workload";
    case Status::MissingBinding:
        return "Missing binding";
    case Status::MissingImplementation:
        return "Missing implementation";
    case Status::NoCompatibleDevice:
        return "No compatible device";
    case Status::CompilationFailed:
        return "Compilation failed";
    case Status::CompilationRequired:
        return "Compilation required";
    case Status::Timeout:
        return "Timeout";
    case Status::OutOfHostMemory:
        return "Out of host memory";
    case Status::OutOfDeviceMemory:
        return "Out of device memory";
    case Status::DeviceLost:
        return "Device lost";
    case Status::VulkanError:
        return "Vulkan error";
    case Status::CallbackFailed:
        return "Callback failed";
    case Status::InternalError:
        return "Internal error";
    }
    return "Unknown status";
}

} // namespace mlsdk::workloadlib
