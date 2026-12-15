/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <string_view>

namespace mlsdk::workloadlib {

/**
 * @brief Result categories for recoverable workload-library failures.
 *
 * Native interfaces that report allocation failure can return OutOfHostMemory
 * or OutOfDeviceMemory. Recovery from allocation exhaustion in standard
 * containers, strings, or dependencies without recoverable reporting is outside
 * this contract.
 */
enum class [[nodiscard]] Status : std::uint32_t {
    Success = 0,
    InvalidArgument,
    InvalidState,
    OutOfRange,
    NotFound,
    Unsupported,
    IncompatibleVersion,
    IoError,
    InvalidWorkload,
    MissingBinding,
    MissingImplementation,
    NoCompatibleDevice,
    CompilationFailed,
    CompilationRequired,
    Timeout,
    OutOfHostMemory,
    OutOfDeviceMemory,
    DeviceLost,
    VulkanError,
    CallbackFailed,
    InternalError,
};

/**
 * @brief Returns a static description of a status category without allocating.
 *
 * Unknown values return "Unknown status". The returned view has static lifetime;
 * use its length when consuming it. Text is diagnostic and may change: branch
 * on Status values rather than parsing messages.
 */
std::string_view statusMessage(Status status) noexcept;

} // namespace mlsdk::workloadlib
