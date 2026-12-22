/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "internal/utils.hpp"
#include "test_status.hpp"
#include "test_vulkan_fixture.hpp"
#include "test_workload.hpp"

#include "mlworkloadlib/session.hpp"
#include "mlworkloadlib_utils/mapped_device_memory.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <vector>

namespace {
using namespace mlsdk::workloadlib;
using namespace mlsdk::workloadlib::test;

constexpr uint32_t inputSide = 128;
constexpr uint32_t outputSide = inputSide / 4;
constexpr uint32_t inputPixels = inputSide * inputSide, outputPixels = outputSide * outputSide;

std::vector<uint32_t> makeFramePair() {
    std::array<uint8_t, outputPixels> texture{};
    std::mt19937 random(0);
    for (auto &gray : texture) {
        gray = static_cast<uint8_t>(random());
    }
    // The two regions hold the template and search. The staging buffer is reused for readback.
    std::vector<uint32_t> data(2 * inputPixels, 0);
    for (uint32_t y = 0; y < inputSide; ++y) {
        for (uint32_t x = 0; x < inputSide; ++x) {
            const uint32_t rgba = 0xff000000u | (0x00010101u * texture[(y / 4) * outputSide + x / 4]);
            data[y * inputSide + x] = rgba;
            const auto searchX = (x + 8) % inputSide;
            data[inputPixels + y * inputSide + searchX] = rgba;
        }
    }
    return data;
}

class OpticalFlowSession : public RuntimeSessionExecutionTest {
    void SetUp() override {
#if defined(GTEST_OS_MAC)
        GTEST_SKIP() << "Optical-flow session test is disabled on Darwin";
#endif
        RuntimeContextDeviceRequirements requirements;
        requirements.capabilities = RuntimeDeviceCapability::DataGraph | RuntimeDeviceCapability::Compute;
        requirements.requiredDeviceExtensions.push_back(VK_ARM_DATA_GRAPH_OPTICAL_FLOW_EXTENSION_NAME);
        if (!initialize(requirements)) {
            GTEST_SKIP() << "Optical-flow and compute queue support required";
        }
        const auto features =
            physicalDevice
                .getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceDataGraphOpticalFlowFeaturesARM>();
        if (!features.get<vk::PhysicalDeviceDataGraphOpticalFlowFeaturesARM>().dataGraphOpticalFlow) {
            GTEST_SKIP() << "Optical-flow feature required";
        }
        const auto operations = physicalDevice.getQueueFamilyDataGraphPropertiesARM(queueFamilyIndex);
        const auto op = std::find_if(operations.begin(), operations.end(), [](const auto &entry) {
            return entry.engine.type == vk::PhysicalDeviceDataGraphProcessingEngineTypeARM::eDefault &&
                   entry.operation.operationType == vk::PhysicalDeviceDataGraphOperationTypeARM::eOpticalFlow;
        });
        if (op == operations.end()) {
            GTEST_SKIP() << "Selected queue does not support optical flow";
        }

        vk::QueueFamilyDataGraphOpticalFlowPropertiesARM limits;
        ASSERT_EQ((*physicalDevice)
                      .getQueueFamilyDataGraphEngineOperationPropertiesARM(
                          queueFamilyIndex, &*op, reinterpret_cast<vk::BaseOutStructure *>(&limits),
                          *physicalDevice.getDispatcher()),
                  vk::Result::eSuccess);
        if (inputSide < limits.minWidth || inputSide > limits.maxWidth || inputSide < limits.minHeight ||
            inputSide > limits.maxHeight ||
            !(limits.supportedOutputGridSizes & vk::DataGraphOpticalFlowGridSizeFlagBitsARM::e4X4)) {
            GTEST_SKIP() << "Selected queue does not support the frame dimensions and grid";
        }
        using Usage = vk::DataGraphOpticalFlowImageUsageFlagBitsARM;
        const auto supportsFormat = [&](Usage usage, vk::Format format) {
            const auto formats = physicalDevice.getQueueFamilyDataGraphOpticalFlowImageFormatsARM(
                queueFamilyIndex, *op, vk::DataGraphOpticalFlowImageFormatInfoARM(usage));
            return std::any_of(formats.begin(), formats.end(), [format](const auto &f) { return f.format == format; });
        };
        if (!supportsFormat(Usage::eInput, vk::Format::eR8G8B8A8Unorm) ||
            !supportsFormat(Usage::eOutput, vk::Format::eR16G16Sfloat)) {
            GTEST_SKIP() << "Selected queue does not support the frame pair's formats";
        }
    }
    void transitionForCopy(vk::CommandBuffer cmd, vk::Image image, vk::ImageLayout oldLayout, vk::ImageLayout newLayout,
                           vk::AccessFlags2 toAccess) {
        const vk::ImageSubresourceRange colorRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1);
        const auto &dispatch = *device.getDispatcher();

        const vk::ImageMemoryBarrier2 barrier(vk::PipelineStageFlagBits2::eAllCommands,
                                              vk::AccessFlagBits2::eMemoryWrite, vk::PipelineStageFlagBits2::eTransfer,
                                              toAccess, oldLayout, newLayout, VK_QUEUE_FAMILY_IGNORED,
                                              VK_QUEUE_FAMILY_IGNORED, image, colorRange);
        cmd.pipelineBarrier2(vk::DependencyInfo({}, {}, {}, barrier), dispatch);
    }

  protected:
    void uploadShiftedFrames(vk::Image templateImage, vk::Image searchImage) {
        const auto pixels = makeFramePair();
        staging =
            vk::raii::Buffer(device, {{},
                                      pixels.size() * sizeof(uint32_t),
                                      vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst});
        const auto req = staging.getMemoryRequirements();
        const auto type = detail::findMemoryType(physicalDevice, req.memoryTypeBits,
                                                 vk::MemoryPropertyFlagBits::eHostVisible |
                                                     vk::MemoryPropertyFlagBits::eHostCoherent);
        memory = vk::raii::DeviceMemory(device, {req.size, type});
        staging.bindMemory(*memory, 0);
        utils::writeDeviceMemory(device, {*memory, 0, req.size}, pixels);
        const auto &dispatch = *device.getDispatcher();
        const std::array<vk::Image, 2> images{templateImage, searchImage};
        recordAndSubmitCommands(device, queue, queueFamilyIndex, [&](vk::CommandBuffer cmd) {
            for (uint32_t i = 0; i < 2; ++i) {
                const vk::BufferImageCopy region(i * inputPixels * sizeof(uint32_t), 0, 0, layer, {},
                                                 {inputSide, inputSide, 1});
                transitionForCopy(cmd, images[i], vk::ImageLayout::eUndefined, vk::ImageLayout::eTransferDstOptimal,
                                  vk::AccessFlagBits2::eTransferWrite);
                cmd.copyBufferToImage(*staging, images[i], vk::ImageLayout::eTransferDstOptimal, region, dispatch);
            }
        });
    }

    std::vector<uint16_t> readFlow(vk::Image outputImage) {
        const auto &dispatch = *device.getDispatcher();
        recordAndSubmitCommands(device, queue, queueFamilyIndex, [&](vk::CommandBuffer cmd) {
            transitionForCopy(cmd, outputImage, vk::ImageLayout::eGeneral, vk::ImageLayout::eTransferSrcOptimal,
                              vk::AccessFlagBits2::eTransferRead);
            const vk::BufferImageCopy region(0, 0, 0, layer, {}, {outputSide, outputSide, 1});
            cmd.copyImageToBuffer(outputImage, vk::ImageLayout::eTransferSrcOptimal, *staging, region, dispatch);
            const vk::MemoryBarrier2 toHost(vk::PipelineStageFlagBits2::eTransfer, vk::AccessFlagBits2::eTransferWrite,
                                            vk::PipelineStageFlagBits2::eHost, vk::AccessFlagBits2::eHostRead);
            cmd.pipelineBarrier2(vk::DependencyInfo({}, toHost), dispatch);
        });
        return utils::readDeviceMemory<uint16_t>(device, {*memory, 0, 2 * outputPixels * sizeof(uint16_t)},
                                                 2 * outputPixels);
    }

  private:
    const vk::ImageSubresourceLayers layer{vk::ImageAspectFlagBits::eColor, 0, 0, 1};
    vk::raii::DeviceMemory memory{nullptr};
    vk::raii::Buffer staging{nullptr};
};

TEST_F(OpticalFlowSession, BindsTemplateAndSearchInForwardDirection) {
    OpticalFlowDescription description;
    description.inputExtent = vk::Extent2D{inputSide, inputSide};
    description.imageFormat = vk::Format::eR8G8B8A8Unorm;
    description.flowVectorFormat = vk::Format::eR16G16Sfloat;
    description.gridSize = vk::DataGraphOpticalFlowGridSizeFlagBitsARM::e4X4;
    auto context = wrappedContext();
    auto workload = Workload::fromOpticalFlow(description);
    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());

    using Role = OpticalFlowRole;
    const auto input = getResource(workload, Role::TemplateImage);
    const auto search = getResource(workload, Role::SearchImage);
    const auto flow = getResource(workload, Role::OutputFlow);
    const auto templateImage = context.createImage(input);
    const auto searchImage = context.createImage(search);
    const auto flowImage = context.createImage(flow);
    uploadShiftedFrames(templateImage.handle(), searchImage.handle());

    auto bindings = createBindingSet(session);
    auto inputBinding = templateImage.binding();
    auto searchBinding = searchImage.binding();
    inputBinding.layout = vk::ImageLayout::eTransferDstOptimal;
    searchBinding.layout = vk::ImageLayout::eTransferDstOptimal;
    EXPECT_EQ(bindings.bindImage(input, inputBinding), Status::Success);
    EXPECT_EQ(bindings.bindImage(search, searchBinding), Status::Success);
    EXPECT_EQ(bindings.bindImage(flow, flowImage.binding()), Status::Success);
    EXPECT_EQ(bindings.setOpticalFlowDispatchInfo(
                  workload.executable(0), {vk::DataGraphOpticalFlowExecuteFlagBitsARM::eDisableTemporalHints, 0}),
              Status::Success);
    session.prepare(bindings).run();

    const auto vectors = readFlow(flowImage.handle());
    unsigned rightward = 0;
    for (uint32_t y = 8; y < outputSide - 8; ++y) {
        for (uint32_t x = 8; x < outputSide - 8; ++x) {
            const auto dx = vectors[2 * (y * outputSide + x)];
            // Positive finite binary16 values >= 1 encode in [0x3c00, 0x7c00).
            if (dx >= 0x3c00 && dx < 0x7c00) {
                ++rightward;
            }
        }
    }
    EXPECT_GT(rightward, (outputSide - 16) * (outputSide - 16) / 2);
}
} // namespace
