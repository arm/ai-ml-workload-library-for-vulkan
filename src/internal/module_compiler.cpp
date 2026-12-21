/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "module_compiler.hpp"
#include "workload_impl.hpp"

namespace mlsdk::workloadlib::detail {
Status compileSourceModule(const Module &module, ExecutableKind kind, SourceCompiler compiler,
                           SourceCompileOutput &output) {
    output = {};
    if (module.source.empty() || module.entryPoint.empty()) {
        return Status::InvalidArgument;
    }
    if (kind != ExecutableKind::Compute) {
        return Status::Unsupported;
    }
    if (compiler.compile == nullptr) {
        output.diagnostics = "No source compiler callback supplied in SessionOptions::sourceCompiler";
        return Status::Unsupported;
    }
    const SourceCompileRequest request{module.codeKind,     module.source,
                                       module.entryPoint,   module.name,
                                       module.buildOptions, {module.includeDirs.data(), module.includeDirs.size()}};
    const auto status = compiler.compile(compiler.userData, request, output);
    if (status != Status::Success) {
        output.spirv.clear();
    }
    return status;
}

} // namespace mlsdk::workloadlib::detail
