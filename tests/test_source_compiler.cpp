/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "internal/module_compiler.hpp"
#include "internal/workload_impl.hpp"
#include "mlworkloadlib/compiled_execution.hpp"

#include <gtest/gtest.h>

namespace mlsdk::workloadlib {
namespace {
using detail::Module;

struct CompilerState {
    ModuleCodeKind kind = ModuleCodeKind::Hlsl;
    Status status = Status::Success;
    std::vector<uint32_t> words{0x07230203, 0x00010000, 0, 1, 0};
    unsigned calls = 0;
};

Status compile(void *context, const SourceCompileRequest &request, SourceCompileOutput &output) noexcept {
    auto &state = *static_cast<CompilerState *>(context);
    ++state.calls;
    EXPECT_EQ(request.codeKind, state.kind);
    EXPECT_EQ(request.source, "source");
    EXPECT_EQ(request.entryPoint, "entry");
    EXPECT_EQ(request.name, "shader.source");
    EXPECT_EQ(request.buildOptions, "-DVALUE=1");
    EXPECT_EQ(request.includeDirs.size(), 1u);
    EXPECT_EQ(request.includeDirs[0], "includes");
    output.spirv = state.words;
    output.diagnostics = "compiler diagnostic";
    return state.status;
}

Module module(ModuleCodeKind kind) {
    Module value;
    value.codeKind = kind;
    value.source = "source";
    value.entryPoint = "entry";
    value.name = "shader.source";
    value.buildOptions = "-DVALUE=1";
    value.includeDirs = {"includes"};
    return value;
}

class SourceCompilerTest : public testing::TestWithParam<ModuleCodeKind> {};

TEST_P(SourceCompilerTest, ForwardsInputsAndReturnsOwnedOutput) {
    CompilerState state;
    state.kind = GetParam();
    SourceCompileOutput output;
    EXPECT_EQ(detail::compileSourceModule(module(GetParam()), ExecutableKind::Compute, {compile, &state}, output),
              Status::Success);
    EXPECT_EQ(state.calls, 1u);
    EXPECT_EQ(output.spirv, state.words);
    EXPECT_EQ(output.diagnostics, "compiler diagnostic");
}

TEST_P(SourceCompilerTest, PreservesFailureStatusAndDiagnosticsButDiscardsWords) {
    CompilerState state;
    state.kind = GetParam();
    state.status = Status::CompilationFailed;
    SourceCompileOutput output;
    EXPECT_EQ(detail::compileSourceModule(module(GetParam()), ExecutableKind::Compute, {compile, &state}, output),
              Status::CompilationFailed);
    EXPECT_TRUE(output.spirv.empty());
    EXPECT_EQ(output.diagnostics, "compiler diagnostic");
    state.status = Status::Unsupported;
    EXPECT_EQ(detail::compileSourceModule(module(GetParam()), ExecutableKind::Compute, {compile, &state}, output),
              Status::Unsupported);
    state.status = Status::CallbackFailed;
    EXPECT_EQ(detail::compileSourceModule(module(GetParam()), ExecutableKind::Compute, {compile, &state}, output),
              Status::CallbackFailed);
}

TEST_P(SourceCompilerTest, RejectsInvalidRequestsBeforeCallingProvider) {
    CompilerState state;
    state.kind = GetParam();
    SourceCompileOutput output;
    auto input = module(GetParam());
    EXPECT_EQ(detail::compileSourceModule(input, ExecutableKind::Compute, {}, output), Status::Unsupported);
    EXPECT_EQ(detail::compileSourceModule(input, ExecutableKind::Graph, {compile, &state}, output),
              Status::Unsupported);
    input.source.clear();
    EXPECT_EQ(detail::compileSourceModule(input, ExecutableKind::Compute, {compile, &state}, output),
              Status::InvalidArgument);
    input = module(GetParam());
    input.entryPoint.clear();
    EXPECT_EQ(detail::compileSourceModule(input, ExecutableKind::Compute, {compile, &state}, output),
              Status::InvalidArgument);
    EXPECT_EQ(state.calls, 0u);
}

INSTANTIATE_TEST_SUITE_P(SourceLanguages, SourceCompilerTest,
                         testing::Values(ModuleCodeKind::Hlsl, ModuleCodeKind::Glsl));

} // namespace
} // namespace mlsdk::workloadlib
