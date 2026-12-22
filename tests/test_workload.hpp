/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "mlworkloadlib/workload.hpp"

#include <cstdint>

namespace mlsdk::workloadlib::test {

// Use these helpers for setup. Exercise the public API directly when testing failures.
inline ResourceView getResource(const Workload &workload, uint32_t index) { return workload.resource(index); }

inline ResourceView getResource(const Workload &workload, OpticalFlowRole role) { return workload.resource(role); }

} // namespace mlsdk::workloadlib::test
