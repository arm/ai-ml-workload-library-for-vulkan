/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mlworkloadlib/workload.hpp"
#include "test_workload.hpp"

#include <gtest/gtest.h>

#include <limits>

namespace {
using namespace mlsdk::workloadlib;
using test::getResource;
using Role = OpticalFlowRole;

OpticalFlowDescription makeDescription() {
    OpticalFlowDescription desc;
    desc.inputExtent = vk::Extent2D{129, 65};
    desc.imageFormat = vk::Format::eR8G8B8A8Unorm;
    desc.flowVectorFormat = vk::Format::eR16G16Sfloat;
    desc.gridSize = vk::DataGraphOpticalFlowGridSizeFlagBitsARM::e4X4;
    return desc;
}

TEST(OpticalFlowWorkload, ExposesRequiredImageRoles) {
    auto desc = makeDescription();
    desc.imageFormat = vk::Format::eR10X6G10X6B10X6A10X6Unorm4Pack16;
    auto workload = Workload::fromOpticalFlow(desc);
    ASSERT_EQ(workload.executableCount(), 1u);
    EXPECT_EQ(workload.executable(0).type(), ExecutableKind::Graph);
    EXPECT_FALSE(workload.executable(0).hasModule());

    ASSERT_EQ(workload.resourceCount(), 3u);
    EXPECT_EQ(getResource(workload, Role::TemplateImage).name(), "templateImage");
    EXPECT_EQ(getResource(workload, Role::TemplateImage).requirements().format(), desc.imageFormat);
    EXPECT_EQ(getResource(workload, Role::SearchImage).name(), "searchImage");
    EXPECT_EQ(getResource(workload, Role::OutputFlow).access(), ResourceAccess::Write);
    EXPECT_THROW(workload.resource(Role::HintMotionVectors), std::runtime_error);
    EXPECT_THROW(workload.resource(Role::OutputCost), std::runtime_error);
}

TEST(OpticalFlowWorkload, ExposesCostWithoutRequiringHints) {
    auto desc = makeDescription();
    desc.costFormat = vk::Format::eR16Uint;
    auto workload = Workload::fromOpticalFlow(desc);
    ASSERT_EQ(workload.resourceCount(), 4u);
    EXPECT_EQ(getResource(workload, Role::OutputCost).requirements().format(), *desc.costFormat);
    EXPECT_THROW(workload.resource(Role::HintMotionVectors), std::runtime_error);
}

TEST(OpticalFlowWorkload, RoundsUpFlowAndHintExtentsWithoutOverflow) {
    auto desc = makeDescription();
    desc.inputExtent.width = std::numeric_limits<uint32_t>::max();
    desc.enableHints = true;
    auto workload = Workload::fromOpticalFlow(desc);
    const vk::Extent3D expected{1u << 30, 17, 1};
    EXPECT_EQ(getResource(workload, Role::OutputFlow).requirements().asImage().extent(), expected);
    EXPECT_EQ(getResource(workload, Role::HintMotionVectors).requirements().asImage().extent(), expected);
}

} // namespace
