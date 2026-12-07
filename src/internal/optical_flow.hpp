/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "mlworkloadlib/context.hpp"
#include "mlworkloadlib/workload_types.hpp"

namespace mlsdk::workloadlib::detail {

struct OpticalFlowRoleInfo {
    const char *name;
    vk::DataGraphPipelineNodeConnectionTypeARM connection;
    vk::DataGraphOpticalFlowImageUsageFlagBitsARM usage;
    ResourceAccess access;
};

OpticalFlowRoleInfo opticalFlowRoleInfo(OpticalFlowRole role);
void validateOpticalFlowImageCreation(const ContextView &context, const OpticalFlowRoleInfo &role,
                                      const vk::ImageCreateInfo &image);
void validateOpticalFlowConfiguration(const ContextView &context,
                                      const vk::DataGraphPipelineOpticalFlowCreateInfoARM &info);

} // namespace mlsdk::workloadlib::detail
