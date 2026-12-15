/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "mlworkloadlib/array_view.hpp"
#include "mlworkloadlib/status.hpp"
#include "mlworkloadlib/workload_types.hpp"

#include <string_view>

namespace mlsdk::workloadlib {

/** @brief Borrowed compilation inputs, valid only during the callback. */
struct SourceCompileRequest {
    ModuleCodeKind codeKind;
    std::string_view source;
    std::string_view entryPoint;
    std::string_view name;
    std::string_view buildOptions;
    ArrayView<const std::filesystem::path> includeDirs;
};

/** @brief Owned compiler output; diagnostics may contain warnings on success. */
struct SourceCompileOutput {
    std::vector<uint32_t> spirv;
    std::string diagnostics;
};

/**
 * @brief Synchronous compiler callback. Must not propagate exceptions.
 *
 * Output is initially empty. The provider is responsible for returning valid
 * SPIR-V™ on Success; the library does not validate the returned words. Output
 * words are discarded on failure. Standard-container allocation exhaustion is outside the
 * recoverable error contract. Diagnostics are supplementary, unstructured text.
 */
using SourceCompileCallback = Status (*)(void *userData, const SourceCompileRequest &request,
                                         SourceCompileOutput &output) noexcept;

/**
 * @brief Borrowed compiler and context, copied into session options.
 *
 * Keep the callback and context alive while sessions can compile. Separate
 * sessions may call the same callback concurrently; synchronize shared state.
 * Dispatch using request.codeKind and return Unsupported for unsupported languages.
 * A null callback selects the built-in backend, if available.
 */
struct SourceCompiler {
    SourceCompileCallback compile = nullptr;
    void *userData = nullptr;
};

} // namespace mlsdk::workloadlib
