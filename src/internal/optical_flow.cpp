/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "optical_flow.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace mlsdk::workloadlib::detail {

namespace {

vk::QueueFamilyDataGraphPropertiesARM requireOpticalFlowOperation(const ContextView &context) {
    const auto &device = context.physicalDevice.get();
    if (device.getDispatcher()->vkGetPhysicalDeviceQueueFamilyDataGraphPropertiesARM) {
        const auto operations = device.getQueueFamilyDataGraphPropertiesARM(context.queueFamilyIndex);
        for (const auto &properties : operations) {
            if (properties.engine.type == vk::PhysicalDeviceDataGraphProcessingEngineTypeARM::eDefault &&
                properties.operation.operationType == vk::PhysicalDeviceDataGraphOperationTypeARM::eOpticalFlow) {
                return properties;
            }
        }
    }
    throw std::runtime_error("Queue family does not support optical flow on the default engine");
}

void requireOpticalFlowFormat(const ContextView &context, const vk::QueueFamilyDataGraphPropertiesARM &operation,
                              vk::DataGraphOpticalFlowImageUsageFlagBitsARM usage, vk::Format format,
                              const char *role) {
    const auto &device = context.physicalDevice.get();
    const auto supported = device.getQueueFamilyDataGraphOpticalFlowImageFormatsARM(
        context.queueFamilyIndex, operation, vk::DataGraphOpticalFlowImageFormatInfoARM(usage));
    if (std::none_of(supported.begin(), supported.end(),
                     [format](const auto &entry) { return entry.format == format; })) {
        throw std::runtime_error("Unsupported optical-flow " + std::string(role) + " format");
    }
}

} // namespace

OpticalFlowRoleInfo opticalFlowRoleInfo(OpticalFlowRole role) {
    using Connection = vk::DataGraphPipelineNodeConnectionTypeARM;
    using Usage = vk::DataGraphOpticalFlowImageUsageFlagBitsARM;
    switch (role) {
    case OpticalFlowRole::TemplateImage:
        return {"templateImage", Connection::eOpticalFlowInput, Usage::eInput, ResourceAccess::Read};
    case OpticalFlowRole::SearchImage:
        return {"searchImage", Connection::eOpticalFlowReference, Usage::eInput, ResourceAccess::Read};
    case OpticalFlowRole::OutputFlow:
        return {"outputFlow", Connection::eOpticalFlowFlowVector, Usage::eOutput, ResourceAccess::Write};
    case OpticalFlowRole::HintMotionVectors:
        return {"hintMotionVectors", Connection::eOpticalFlowHint, Usage::eHint, ResourceAccess::Read};
    case OpticalFlowRole::OutputCost:
        return {"outputCost", Connection::eOpticalFlowCost, Usage::eCost, ResourceAccess::Write};
    }
    throw std::runtime_error("Unknown optical-flow role");
}

void validateOpticalFlowImageCreation(const ContextView &context, const OpticalFlowRoleInfo &role,
                                      const vk::ImageCreateInfo &image) {
    const auto operation = requireOpticalFlowOperation(context);
    requireOpticalFlowFormat(context, operation, role.usage, image.format, role.name);

    const auto &device = context.physicalDevice.get();
    const auto properties = device.getFormatProperties2(image.format).formatProperties;
    const auto features =
        image.tiling == vk::ImageTiling::eLinear ? properties.linearTilingFeatures : properties.optimalTilingFeatures;
    using Feature = vk::FormatFeatureFlagBits;
    const auto required = role.access == ResourceAccess::Read ? Feature::eSampledImage | Feature::eTransferDst
                                                              : Feature::eStorageImage | Feature::eTransferSrc;
    if ((features & required) != required) {
        throw std::runtime_error("Unsupported optical-flow image format features for " + std::string(role.name));
    }

    // Carry the optical usage from image creation into the query for this exact format and tiling.
    const vk::PhysicalDeviceImageFormatInfo2 query(image.format, image.imageType, image.tiling, image.usage,
                                                   image.flags, image.pNext);
    vk::ImageFormatProperties limits;
    try {
        limits = device.getImageFormatProperties2(query).imageFormatProperties;
    } catch (const vk::FormatNotSupportedError &) {
        throw std::runtime_error("Unsupported optical-flow image creation parameters for " + std::string(role.name));
    }
    if (image.extent.width > limits.maxExtent.width || image.extent.height > limits.maxExtent.height ||
        image.extent.depth > limits.maxExtent.depth || image.mipLevels > limits.maxMipLevels ||
        image.arrayLayers > limits.maxArrayLayers || !(limits.sampleCounts & image.samples)) {
        throw std::runtime_error("Optical-flow image exceeds format limits for " + std::string(role.name));
    }
}

void validateOpticalFlowConfiguration(const ContextView &context,
                                      const vk::DataGraphPipelineOpticalFlowCreateInfoARM &info) {
    const auto &device = context.physicalDevice.get();
    const auto operation = requireOpticalFlowOperation(context);
    const auto *dispatcher = device.getDispatcher();
    vk::QueueFamilyDataGraphOpticalFlowPropertiesARM props;
    const auto result = (*device).getQueueFamilyDataGraphEngineOperationPropertiesARM(
        context.queueFamilyIndex, &operation, reinterpret_cast<vk::BaseOutStructure *>(&props), *dispatcher);
    vk::detail::resultCheck(result, "Query optical-flow engine properties");

    if (info.width < props.minWidth || info.width > props.maxWidth || info.height < props.minHeight ||
        info.height > props.maxHeight) {
        throw std::runtime_error("Unsupported optical-flow input width or height");
    }
    if (!(props.supportedOutputGridSizes & info.outputGridSize)) {
        throw std::runtime_error("Unsupported optical-flow output grid size");
    }

    using Usage = vk::DataGraphOpticalFlowImageUsageFlagBitsARM;
    requireOpticalFlowFormat(context, operation, Usage::eInput, info.imageFormat, "input");
    requireOpticalFlowFormat(context, operation, Usage::eOutput, info.flowVectorFormat, "flow vector");
    if (info.flags & vk::DataGraphOpticalFlowCreateFlagBitsARM::eEnableHint) {
        if (!props.hintSupported || !(props.supportedHintGridSizes & info.hintGridSize)) {
            throw std::runtime_error("Unsupported optical-flow hint or hint grid size");
        }
        requireOpticalFlowFormat(context, operation, Usage::eHint, info.flowVectorFormat, "hint");
    }
    if (info.flags & vk::DataGraphOpticalFlowCreateFlagBitsARM::eEnableCost) {
        if (!props.costSupported) {
            throw std::runtime_error("Optical-flow cost is unsupported");
        }
        requireOpticalFlowFormat(context, operation, Usage::eCost, info.costFormat, "cost");
    }
}

} // namespace mlsdk::workloadlib::detail
