/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "mlworkloadlib/source_compiler.hpp"
#include "mlworkloadlib/workload.hpp"

namespace mlsdk::workloadlib::detail {

struct Module;

Status compileSourceModule(const Module &module, ExecutableKind kind, SourceCompiler compiler,
                           SourceCompileOutput &output);

} // namespace mlsdk::workloadlib::detail
