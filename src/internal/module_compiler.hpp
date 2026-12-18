/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "mlworkloadlib/source_compiler.hpp"
#include "mlworkloadlib/workload.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace mlsdk::workloadlib::detail {

struct Module;

using SourceModuleCompiler = std::vector<uint32_t> (*)(const Module &module);

bool SourceModuleCompilerRegistration(ModuleCodeKind codeKind, SourceModuleCompiler compiler);

bool supportsGlslModules();
bool supportsHlslModules();
std::vector<std::string> moduleIncludeDirectoryStrings(const Module &module);

Status compileSourceModule(const Module &module, ExecutableKind kind, SourceCompiler compiler,
                           SourceCompileOutput &output);

void compileModuleToSpirv(Module &module, ExecutableKind executableKind);

} // namespace mlsdk::workloadlib::detail
