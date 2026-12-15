/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "mlworkloadlib/compiled_execution.hpp"
#include "test_spirv_utils.hpp"

namespace mlsdk::workloadlib::test {
// Known compiler output for exercising WL's source-module plumbing.
inline std::vector<uint32_t> sourceCompilerSpirv(std::string_view entry = "main", bool push = false,
                                                 bool specialization = false, int extra = 0) {
    auto assembly = readSpvasmFile(ML_WORKLOAD_LIB_ADD_INT32_BUFFERS_SPVASM);
    replace(assembly, "\"main\"", "\"" + std::string(entry) + "\"");
    if (push) {
        replace(assembly, "\" %gl_GlobalInvocationID %_ %__0 %__1", "\" %gl_GlobalInvocationID %_ %__0 %__1 %push");
        replace(assembly, "OpDecorate %gl_WorkGroupSize",
                "OpDecorate %Push Block\nOpMemberDecorate %Push 0 Offset 0\nOpDecorate %gl_WorkGroupSize");
        replace(assembly, "%main = OpFunction",
                "%Push = OpTypeStruct %int\n%pushPtr = OpTypePointer PushConstant %Push\n%pushIntPtr = OpTypePointer "
                "PushConstant %int\n%push = OpVariable %pushPtr PushConstant\n%main = OpFunction");
        replace(assembly, "OpStore %39 %38",
                "%pushAddress = OpAccessChain %pushIntPtr %push %int_0\n%pushValue = OpLoad %int "
                "%pushAddress\n%withPush = OpIAdd %int %38 %pushValue\nOpStore %39 %withPush");
    }
    if (specialization) {
        replace(assembly, "OpDecorate %gl_WorkGroupSize", "OpDecorate %spec SpecId 0\nOpDecorate %gl_WorkGroupSize");
        replace(assembly, "%int = OpTypeInt 32 1",
                "%int = OpTypeInt 32 1\n%spec = OpSpecConstant %int 0\n%extra = OpConstant %int " +
                    std::to_string(extra));
        replace(assembly, "OpStore %39 %withPush",
                "%withSpec = OpIAdd %int %withPush %spec\n%result = OpIAdd %int %withSpec %extra\nOpStore %39 %result");
    }
    return assembleSpirv(assembly);
}

inline SessionOptions sourceCompilerOptions(std::vector<uint32_t> &words) {
    SessionOptions options;
    SourceCompiler compiler{[](void *context, const SourceCompileRequest &, SourceCompileOutput &output) noexcept {
                                output.spirv = *static_cast<std::vector<uint32_t> *>(context);
                                return Status::Success;
                            },
                            &words};
    options.sourceCompiler = compiler;
    return options;
}
} // namespace mlsdk::workloadlib::test
