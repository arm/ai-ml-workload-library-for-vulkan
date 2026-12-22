/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "mlworkloadlib/session.hpp"
#include "mlworkloadlib/workload.hpp"

#include <cstdint>
#include <utility>

namespace mlsdk::workloadlib::test {

// Use these helpers for setup. Exercise the public API directly when testing failures.
inline ResourceView getResource(const Workload &workload, uint32_t index) { return workload.resource(index); }

inline ResourceView getResource(const Workload &workload, OpticalFlowRole role) { return workload.resource(role); }

inline Workload createComputeWorkload(ComputeShaderDescription description) {
    return Workload::fromComputeShader(std::move(description));
}

inline Session createSession(Context &context, const Workload &workload, SessionOptions options = {}) {
    return Session(context, workload, options);
}

inline Session createSession(Context &context, const Workload &workload, CompiledExecution &compiled) {
    return Session(context, workload, compiled);
}

inline BindingSet createBindingSet(Session &session) { return session.createBindingSet(); }

} // namespace mlsdk::workloadlib::test
