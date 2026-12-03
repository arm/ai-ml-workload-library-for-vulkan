/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "mlworkloadlib/workload.hpp"

#include "internal/optical_flow.hpp"
#include "internal/utils.hpp"
#include "internal/workload_builder.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>

namespace mlsdk::workloadlib {

using WorkloadBuilder = detail::WorkloadBuilder;

/*******************************************************************************
 * Standalone data graph workload
 *******************************************************************************/

Workload Workload::fromDataGraph(DataGraphDescription description) {
    WorkloadBuilder builder;

    // Module and executable
    const auto moduleIndex = builder.addModule(std::move(description.module), "data_graph", description.entryPoint);
    const auto executableIndex = builder.addExecutable("data_graph", ExecutableKind::Graph, moduleIndex);
    auto &executable = builder.executable(executableIndex);

    // Pipeline metadata
    detail::validateSpecializationInfo(description.pipeline.specializationInfo, "Standalone data graph pipeline");
    builder.setSpecializationInfo(executableIndex, std::move(description.pipeline.specializationInfo));
    executable.dataGraphPipelineIdentifier = std::move(description.pipeline.identifier);
    executable.dataGraphPipelineFlags = description.pipeline.flags;
    builder.setImplicitBarrier(executableIndex, description.implicitBarrier);

    // Public resources and descriptor bindings
    executable.bindings.reserve(description.resources.size());
    for (auto &resourceDescription : description.resources) {
        builder.addPublicResourceBinding(executableIndex, std::move(resourceDescription.name),
                                         resourceDescription.resource, resourceDescription.set,
                                         resourceDescription.binding, resourceDescription.access);
    }

    // Graph constants
    executable.constantBindings.reserve(description.constants.size());
    for (auto &constantDescription : description.constants) {
        const auto sparsityDimension = constantDescription.sparse2To4.has_value()
                                           ? constantDescription.sparse2To4->dimension
                                           : detail::Constant::unspecifiedSparsityDimension;
        if (constantDescription.sparse2To4.has_value() && sparsityDimension < 0) {
            throw std::runtime_error("Sparse standalone data graph constants must specify a sparsity dimension");
        }

        const auto resourceIndex =
            builder.addConstantResource(std::move(constantDescription.name), constantDescription.resource);
        const auto constantIndex =
            builder.addConstant(resourceIndex, constantDescription.data, constantDescription.size, sparsityDimension);
        executable.constantBindings.push_back({constantIndex, constantIndex});
    }

    return builder.finish();
}

namespace {

uint32_t gridSide(vk::DataGraphOpticalFlowGridSizeFlagBitsARM grid) {
    using Grid = vk::DataGraphOpticalFlowGridSizeFlagBitsARM;
    switch (grid) {
    case Grid::e1X1:
        return 1;
    case Grid::e2X2:
        return 2;
    case Grid::e4X4:
        return 4;
    case Grid::e8X8:
        return 8;
    default:
        throw std::runtime_error("Invalid optical-flow grid size");
    }
}

void addOpticalFlowImage(WorkloadBuilder &builder, uint32_t executableIndex, OpticalFlowRole role, vk::Format format,
                         vk::Extent2D extent) {
    const auto info = detail::opticalFlowRoleInfo(role);
    ResourceRequirements requirements;
    requirements.format = format;
    requirements.image.extent = vk::Extent3D{extent, 1};
    requirements.image.requiredLayout = vk::ImageLayout::eGeneral;
    if (info.access == ResourceAccess::Read) {
        requirements.descriptorType = vk::DescriptorType::eCombinedImageSampler;
        requirements.image.runtimeSampler.emplace();
        requirements.image.usage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst;
    } else {
        requirements.descriptorType = vk::DescriptorType::eStorageImage;
        requirements.image.usage = vk::ImageUsageFlagBits::eStorage | vk::ImageUsageFlagBits::eTransferSrc;
    }

    const auto index = builder.addResource(info.name, requirements, detail::Resource::publicRoleForAccess(info.access));
    std::get<detail::Resource::ImageMetadata>(builder.resource(index).metadata).opticalFlowRole = role;
    const auto binding = static_cast<uint32_t>(builder.executable(executableIndex).bindings.size());
    builder.addDescriptorBinding(executableIndex, index, 0, binding, info.access);
}

} // namespace

Workload Workload::fromOpticalFlow(OpticalFlowDescription description) {
    const auto input = description.inputExtent;
    if (input.width == 0 || input.height == 0) {
        throw std::runtime_error("Optical-flow input extent must be nonzero");
    }
    const auto side = gridSide(description.gridSize);
    const vk::Extent2D output{1 + ((input.width - 1) / side), 1 + ((input.height - 1) / side)};
    using Performance = vk::DataGraphOpticalFlowPerformanceLevelARM;
    if (description.performanceLevel != Performance::eUnknown && description.performanceLevel != Performance::eSlow &&
        description.performanceLevel != Performance::eMedium && description.performanceLevel != Performance::eFast) {
        throw std::runtime_error("Invalid optical-flow performance level");
    }

    WorkloadBuilder builder;
    const auto index = builder.addExecutable("optical_flow", ExecutableKind::Graph, std::nullopt);
    builder.setImplicitBarrier(index, description.implicitBarrier);
    auto &info = builder.executable(index).opticalFlow.emplace();
    info.width = input.width;
    info.height = input.height;
    info.outputGridSize = description.gridSize;
    info.performanceLevel = description.performanceLevel;
    info.imageFormat = description.imageFormat;
    info.flowVectorFormat = description.flowVectorFormat;

    using Role = OpticalFlowRole;
    addOpticalFlowImage(builder, index, Role::TemplateImage, info.imageFormat, input);
    addOpticalFlowImage(builder, index, Role::SearchImage, info.imageFormat, input);
    addOpticalFlowImage(builder, index, Role::OutputFlow, info.flowVectorFormat, output);
    if (description.enableHints) {
        info.hintGridSize = description.gridSize;
        info.flags |= vk::DataGraphOpticalFlowCreateFlagBitsARM::eEnableHint;
        addOpticalFlowImage(builder, index, Role::HintMotionVectors, info.flowVectorFormat, output);
    }
    if (description.costFormat) {
        info.costFormat = *description.costFormat;
        info.flags |= vk::DataGraphOpticalFlowCreateFlagBitsARM::eEnableCost;
        addOpticalFlowImage(builder, index, Role::OutputCost, info.costFormat, output);
    }
    return builder.finish();
}

} // namespace mlsdk::workloadlib
