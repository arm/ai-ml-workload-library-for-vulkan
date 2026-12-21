/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "module_compiler.hpp"
#include "workload_impl.hpp"

#include <utility>

namespace mlsdk::workloadlib::detail {
Status compileSourceModule(const Module &module, ExecutableKind kind, SourceCompiler compiler,
                           SourceCompileOutput &output) {
    if (module.source.empty() || module.entryPoint.empty()) {
        return Status::InvalidArgument;
    }
    if (kind != ExecutableKind::Compute || compiler.compile == nullptr) {
        return Status::Unsupported;
    }
    const SourceCompileRequest request{module.codeKind,     module.source,
                                       module.entryPoint,   module.name,
                                       module.buildOptions, {module.includeDirs.data(), module.includeDirs.size()}};
    SourceCompileOutput result;
    const auto status = compiler.compile(compiler.userData, request, result);
    if (status != Status::Success) {
        result.spirv.clear();
    }
    output = std::move(result);
    return status;
}

} // namespace mlsdk::workloadlib::detail
