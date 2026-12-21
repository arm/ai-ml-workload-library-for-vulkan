/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "standalone_compute/test_standalone_compute_utils.hpp"
#include "standalone_data_graph/test_standalone_data_graph_utils.hpp"
#include "test_alias_execution.hpp"
#include "test_composed_utils.hpp"
#include "test_expected_results.hpp"
#include "test_resource_requirements.hpp"
#include "test_spirv_utils.hpp"
#include "test_status.hpp"
#include "test_vulkan_fixture.hpp"
#include "test_vulkan_resources.hpp"
#include "test_workload.hpp"

#include "internal/workload_builder.hpp"

#include "mlworkloadlib/context.hpp"
#include "mlworkloadlib/session.hpp"

#include <gtest/gtest.h>
#include <vulkan/vulkan_core.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace mlsdk::workloadlib;
using namespace mlsdk::workloadlib::test;

using mlsdk::workloadlib::detail::Resource;
using mlsdk::workloadlib::detail::WorkloadBuilder;

class ComposedSessionExecutionTest : public RuntimeSessionExecutionTest {};

ModuleImplementation makeSpirvModule(std::vector<uint32_t> spirv) {
    ModuleImplementation module;
    module.codeKind = ModuleCodeKind::Spirv;
    module.spirv = std::move(spirv);
    return module;
}

#ifdef ML_WORKLOAD_LIB_ENABLE_VGF_SUPPORT
std::vector<int8_t> makeSmallTensorInput(const std::vector<int64_t> &shape, int8_t seed) {
    std::vector<int8_t> input(Tensor::numElements(shape));
    for (size_t index = 0; index < input.size(); ++index) {
        input[index] = static_cast<int8_t>((static_cast<int32_t>(index % 17) + seed) % 31);
    }
    return input;
}

std::vector<int8_t> addTensors(const std::vector<int8_t> &lhs, const std::vector<int8_t> &rhs) {
    std::vector<int8_t> result(lhs.size());
    std::transform(lhs.begin(), lhs.end(), rhs.begin(), result.begin(),
                   [](int8_t lhsValue, int8_t rhsValue) { return static_cast<int8_t>(lhsValue + rhsValue); });
    return result;
}

std::vector<int8_t> subtractTensors(const std::vector<int8_t> &lhs, const std::vector<int8_t> &rhs) {
    std::vector<int8_t> result(lhs.size());
    std::transform(lhs.begin(), lhs.end(), rhs.begin(), result.begin(),
                   [](int8_t lhsValue, int8_t rhsValue) { return static_cast<int8_t>(lhsValue - rhsValue); });
    return result;
}
#endif

void insertAppTensorHandoffBarrier(const vk::raii::Device &device, vk::CommandBuffer commandBuffer,
                                   vk::TensorARM tensor, vk::PipelineStageFlags2 srcStage, vk::AccessFlags2 srcAccess,
                                   vk::PipelineStageFlags2 dstStage, vk::AccessFlags2 dstAccess) {
    vk::TensorMemoryBarrierARM tensorBarrier;
    tensorBarrier.srcStageMask = srcStage;
    tensorBarrier.srcAccessMask = srcAccess;
    tensorBarrier.dstStageMask = dstStage;
    tensorBarrier.dstAccessMask = dstAccess;
    tensorBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    tensorBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    tensorBarrier.tensor = tensor;

    const vk::TensorDependencyInfoARM tensorDependencyInfo(1, &tensorBarrier);
    vk::DependencyInfo dependencyInfo;
    dependencyInfo.pNext = &tensorDependencyInfo;

    const auto *const dispatcher = device.getDispatcher();
    ASSERT_NE(dispatcher->vkCmdPipelineBarrier2, nullptr);
    commandBuffer.pipelineBarrier2(dependencyInfo, *dispatcher);
}

void insertAppBufferHandoffBarrier(const vk::raii::Device &device, vk::CommandBuffer commandBuffer, vk::Buffer buffer,
                                   vk::PipelineStageFlags2 srcStage, vk::AccessFlags2 srcAccess,
                                   vk::PipelineStageFlags2 dstStage, vk::AccessFlags2 dstAccess) {
    vk::BufferMemoryBarrier2 bufferBarrier;
    bufferBarrier.srcStageMask = srcStage;
    bufferBarrier.srcAccessMask = srcAccess;
    bufferBarrier.dstStageMask = dstStage;
    bufferBarrier.dstAccessMask = dstAccess;
    bufferBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bufferBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bufferBarrier.buffer = buffer;
    bufferBarrier.offset = 0;
    bufferBarrier.size = VK_WHOLE_SIZE;

    vk::DependencyInfo dependencyInfo;
    dependencyInfo.bufferMemoryBarrierCount = 1;
    dependencyInfo.pBufferMemoryBarriers = &bufferBarrier;

    const auto *const dispatcher = device.getDispatcher();
    ASSERT_NE(dispatcher->vkCmdPipelineBarrier2, nullptr);
    commandBuffer.pipelineBarrier2(dependencyInfo, *dispatcher);
}

Workload makeOutputAliasedToIntermediateBufferWorkload() {
    constexpr uint32_t aliasGroup = 11;
    constexpr size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);

    WorkloadBuilder builder;
    const auto lhs = builder.addResource("lhs", makeBufferRequirements(bufferSize),
                                         Resource::publicRoleForAccess(ResourceAccess::Read));
    const auto rhs = builder.addResource("rhs", makeBufferRequirements(bufferSize),
                                         Resource::publicRoleForAccess(ResourceAccess::Read));
    const auto zero = builder.addResource("zero", makeBufferRequirements(bufferSize),
                                          Resource::publicRoleForAccess(ResourceAccess::Read));
    const auto finalOutput = builder.addResource("final_output", makeBufferRequirements(bufferSize),
                                                 Resource::publicRoleForAccess(ResourceAccess::Write));
    const auto aliasedOutput = builder.addResource("aliased_output", makeBufferRequirements(bufferSize),
                                                   Resource::publicRoleForAccess(ResourceAccess::Write), aliasGroup);
    const auto intermediate = builder.addResource("intermediate", makeBufferRequirements(bufferSize),
                                                  Resource::Role::Intermediate, aliasGroup);
    const auto module = builder.addModule(makeSpirvModule(assembleAddInt32BuffersSpirv()), "add_int32_buffers", "main");

    const auto first = builder.addExecutable("write_intermediate_alias", ExecutableKind::Compute, module);
    builder.setDispatchShape(first, DispatchShape{10, 1, 1});
    builder.addDescriptorBinding(first, lhs, 0, 0, ResourceAccess::Read);
    builder.addDescriptorBinding(first, rhs, 0, 1, ResourceAccess::Read);
    builder.addDescriptorBinding(first, intermediate, 1, 2, ResourceAccess::Write);

    const auto second = builder.addExecutable("read_output_alias", ExecutableKind::Compute, module);
    builder.setDispatchShape(second, DispatchShape{10, 1, 1});
    builder.addDescriptorBinding(second, aliasedOutput, 0, 0, ResourceAccess::Read);
    builder.addDescriptorBinding(second, zero, 0, 1, ResourceAccess::Read);
    builder.addDescriptorBinding(second, finalOutput, 1, 2, ResourceAccess::Write);

    return builder.finish();
}

Workload makeOutputBufferAliasedToIntermediateTensorWorkload() {
    constexpr uint32_t aliasGroup = 17;
    constexpr vk::DeviceSize aliasedBufferSize = 64 * sizeof(int32_t);
    constexpr vk::DeviceSize outputBufferSize = 10 * sizeof(int32_t);

    WorkloadBuilder builder;
    const auto tensorInput = builder.addResource("tensor_input", tensorRequirements(vk::Format::eR8Sint, {1, 8, 8, 16}),
                                                 Resource::publicRoleForAccess(ResourceAccess::Read));
    const auto aliasedOutput = builder.addResource("aliased_output", makeBufferRequirements(aliasedBufferSize),
                                                   Resource::publicRoleForAccess(ResourceAccess::Write), aliasGroup);
    const auto zeroInput = builder.addResource("zero", makeBufferRequirements(outputBufferSize),
                                               Resource::publicRoleForAccess(ResourceAccess::Read));
    const auto finalOutput = builder.addResource("final_output", makeBufferRequirements(outputBufferSize),
                                                 Resource::publicRoleForAccess(ResourceAccess::Write));
    const auto intermediate =
        builder.addResource("intermediate_tensor", tensorRequirements(vk::Format::eR8Sint, {1, 4, 4, 16}),
                            Resource::Role::Intermediate, aliasGroup);

    const auto graphModule =
        builder.addModule(makeSpirvModule(assembleMaxpool8x8To4x4Spirv("composed_mixed_alias_graph", {0, 0, 0, 1})),
                          "maxpool_8x8_to_4x4", "main");
    const auto computeModule =
        builder.addModule(makeSpirvModule(assembleAddInt32BuffersSpirv()), "add_int32_buffers", "main");

    const auto graph = builder.addExecutable("write_intermediate_tensor_alias", ExecutableKind::Graph, graphModule);
    builder.addDescriptorBinding(graph, tensorInput, 0, 0, ResourceAccess::Read);
    builder.addDescriptorBinding(graph, intermediate, 0, 1, ResourceAccess::Write);

    const auto compute =
        builder.addExecutable("read_bound_output_buffer_alias", ExecutableKind::Compute, computeModule);
    builder.setDispatchShape(compute, DispatchShape{10, 1, 1});
    builder.addDescriptorBinding(compute, aliasedOutput, 0, 0, ResourceAccess::Read);
    builder.addDescriptorBinding(compute, zeroInput, 0, 1, ResourceAccess::Read);
    builder.addDescriptorBinding(compute, finalOutput, 1, 2, ResourceAccess::Write);

    return builder.finish();
}

Workload makeOutputTensorAliasedToIntermediateBufferWorkload() {
    constexpr uint32_t aliasGroup = 23;
    constexpr size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);

    WorkloadBuilder builder;
    const auto lhs = builder.addResource("lhs", makeBufferRequirements(bufferSize),
                                         Resource::publicRoleForAccess(ResourceAccess::Read));
    const auto rhs = builder.addResource("rhs", makeBufferRequirements(bufferSize),
                                         Resource::publicRoleForAccess(ResourceAccess::Read));
    const auto aliasedOutput = builder.addResource(
        "aliased_output_tensor", tensorRequirements(vk::Format::eR8Sint, {static_cast<int64_t>(bufferSize)}),
        Resource::publicRoleForAccess(ResourceAccess::Write), aliasGroup);
    const auto intermediate = builder.addResource("intermediate_buffer", makeBufferRequirements(bufferSize),
                                                  Resource::Role::Intermediate, aliasGroup);
    const auto module = builder.addModule(makeSpirvModule(assembleAddInt32BuffersSpirv()), "add_int32_buffers", "main");

    const auto executable =
        builder.addExecutable("write_buffer_alias_of_output_tensor", ExecutableKind::Compute, module);
    builder.setDispatchShape(executable, DispatchShape{10, 1, 1});
    builder.addDescriptorBinding(executable, lhs, 0, 0, ResourceAccess::Read);
    builder.addDescriptorBinding(executable, rhs, 0, 1, ResourceAccess::Read);
    builder.addDescriptorBinding(executable, intermediate, 1, 2, ResourceAccess::Write);
    (void)aliasedOutput;

    return builder.finish();
}

Workload makeOutputTensorAliasedToIntermediateTensorWorkload() {
    constexpr uint32_t aliasGroup = 31;

    WorkloadBuilder builder;
    const auto input = builder.addResource("tensor_input", tensorRequirements(vk::Format::eR8Sint, {1, 8, 8, 16}),
                                           Resource::publicRoleForAccess(ResourceAccess::Read));
    const auto aliasedOutput =
        builder.addResource("aliased_output_tensor", tensorRequirements(vk::Format::eR8Sint, {1, 4, 4, 16}),
                            Resource::publicRoleForAccess(ResourceAccess::Write), aliasGroup);
    const auto intermediate =
        builder.addResource("intermediate_tensor", tensorRequirements(vk::Format::eR8Sint, {1, 4, 4, 16}),
                            Resource::Role::Intermediate, aliasGroup);
    const auto module =
        builder.addModule(makeSpirvModule(assembleMaxpool8x8To4x4Spirv("composed_tensor_alias", {0, 0, 0, 1})),
                          "maxpool_8x8_to_4x4", "main");

    const auto executable = builder.addExecutable("write_tensor_alias_of_output_tensor", ExecutableKind::Graph, module);
    builder.addDescriptorBinding(executable, input, 0, 0, ResourceAccess::Read);
    builder.addDescriptorBinding(executable, intermediate, 0, 1, ResourceAccess::Write);
    (void)aliasedOutput;

    return builder.finish();
}

Workload makeOutputImageAliasedToIntermediateImageWorkload() {
    constexpr uint32_t aliasGroup = 37;
    constexpr size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);

    WorkloadBuilder builder;
    const auto lhs = builder.addResource("lhs", makeBufferRequirements(bufferSize),
                                         Resource::publicRoleForAccess(ResourceAccess::Read));
    const auto rhs = builder.addResource("rhs", makeBufferRequirements(bufferSize),
                                         Resource::publicRoleForAccess(ResourceAccess::Read));
    const auto output = builder.addResource("output", makeBufferRequirements(bufferSize),
                                            Resource::publicRoleForAccess(ResourceAccess::Write));
    const auto aliasedOutput = builder.addResource("aliased_output_image", makeStorageImageRequirements(),
                                                   Resource::publicRoleForAccess(ResourceAccess::Write), aliasGroup);
    const auto intermediate = builder.addResource("intermediate_image", makeStorageImageRequirements(),
                                                  Resource::Role::Intermediate, aliasGroup);
    const auto module = builder.addModule(makeSpirvModule(assembleAddInt32BuffersSpirv()), "add_int32_buffers", "main");

    const auto executable = builder.addExecutable("write_image_alias_metadata", ExecutableKind::Compute, module);
    builder.setDispatchShape(executable, DispatchShape{10, 1, 1});
    builder.addDescriptorBinding(executable, lhs, 0, 0, ResourceAccess::Read);
    builder.addDescriptorBinding(executable, rhs, 0, 1, ResourceAccess::Read);
    builder.addDescriptorBinding(executable, output, 1, 2, ResourceAccess::Write);
    builder.addDescriptorBinding(executable, intermediate, 1, 3, ResourceAccess::Write);
    (void)aliasedOutput;

    return builder.finish();
}

Workload makeImageTensorRoundTripWorkload() {
    WorkloadBuilder builder;
    auto sourceImageRequirements = makeStorageImageRequirements();
    sourceImageRequirements.image.extent = vk::Extent3D{8, 8, 1};
    sourceImageRequirements.elementCount = vk::DeviceSize{8} * 8 * 4;
    auto destinationImageRequirements = makeStorageImageRequirements();
    destinationImageRequirements.image.extent = vk::Extent3D{4, 4, 1};
    destinationImageRequirements.elementCount = vk::DeviceSize{4} * 4 * 4;
    const auto input =
        builder.addResource("input", makeBufferRequirements(sizeof(int32_t) * 8 * 8 * 4), Resource::Role::Input);
    const auto sourceTensor = builder.addResource(
        "source_tensor", tensorRequirements(vk::Format::eR8Sint, {1, 8, 8, 4}), Resource::Role::Intermediate, 53);
    const auto destinationTensor = builder.addResource(
        "destination_tensor", tensorRequirements(vk::Format::eR8Sint, {4, 4, 4}), Resource::Role::Intermediate, 59);
    const auto sourceImage =
        builder.addResource("source_image", sourceImageRequirements, Resource::Role::Intermediate, 53);
    const auto destinationImage =
        builder.addResource("destination_image", destinationImageRequirements, Resource::Role::Intermediate, 59);
    const auto outputRequirements = makeBufferRequirements(sizeof(int32_t) * 4 * 4 * 4);
    const auto firstOutput = builder.addResource("first_output", outputRequirements, Resource::Role::Output);
    const auto secondOutput = builder.addResource("second_output", outputRequirements, Resource::Role::Output);
    const auto graphModule = builder.addModule(
        makeSpirvModule(assembleSpirv(readSpvasmFile(ML_WORKLOAD_LIB_MAXPOOL_IMAGE_ALIAS_SPVASM))), "pool", "main");
    const auto imageReader = builder.addModule(makeSpirvModule(assembleReadStorageImageSpirv()), "read_image", "main");
    const auto imageWriter =
        builder.addModule(makeSpirvModule(assembleBufferToStorageImageSpirv()), "write_image", "main");
    const auto writer = builder.addExecutable("write_source_image", ExecutableKind::Compute, imageWriter);
    builder.setDispatchShape(writer, DispatchShape{8, 8, 1});
    builder.addDescriptorBinding(writer, sourceImage, 0, 0, ResourceAccess::Write);
    builder.addDescriptorBinding(writer, input, 0, 1, ResourceAccess::Read);
    const auto addRoundTrip = [&](const char *graphName, const char *computeName, uint32_t output) {
        const auto graph = builder.addExecutable(graphName, ExecutableKind::Graph, graphModule);
        builder.addDescriptorBinding(graph, sourceTensor, 0, 0, ResourceAccess::Read);
        builder.addDescriptorBinding(graph, destinationTensor, 0, 1, ResourceAccess::Write);
        const auto compute = builder.addExecutable(computeName, ExecutableKind::Compute, imageReader);
        builder.setDispatchShape(compute, DispatchShape{4, 4, 4});
        builder.addDescriptorBinding(compute, destinationImage, 0, 0, ResourceAccess::Read);
        builder.addDescriptorBinding(compute, output, 0, 1, ResourceAccess::Write);
    };
    addRoundTrip("first_graph", "first_image_read", firstOutput);
    addRoundTrip("second_graph", "second_image_read", secondOutput);
    return builder.finish();
}

Workload makeAliasWorkload(AliasScenario scenario) {
    switch (scenario) {
    case AliasScenario::OutputBufferAliasedToIntermediateBuffer:
        return makeOutputAliasedToIntermediateBufferWorkload();
    case AliasScenario::OutputBufferAliasedToIntermediateTensor:
        return makeOutputBufferAliasedToIntermediateTensorWorkload();
    case AliasScenario::OutputTensorAliasedToIntermediateBuffer:
        return makeOutputTensorAliasedToIntermediateBufferWorkload();
    case AliasScenario::OutputTensorAliasedToIntermediateTensor:
        return makeOutputTensorAliasedToIntermediateTensorWorkload();
    case AliasScenario::OutputImageAliasedToIntermediateImage:
        return makeOutputImageAliasedToIntermediateImageWorkload();
    }
    throw std::logic_error("Unhandled alias scenario");
}

} // namespace

class ComposedAliasExecutionTest : public AliasExecutionTestBase, public testing::WithParamInterface<AliasCase> {};

TEST_P(ComposedAliasExecutionTest, Run) {
    auto workload = makeAliasWorkload(GetParam().scenario);
    runAliasCase(workload, GetParam(), true);
}

TEST_P(ComposedAliasExecutionTest, PrepareRequiresBoundMemoryInfo) {
    auto workload = makeAliasWorkload(GetParam().scenario);
    runAliasCase(workload, GetParam(), false);
}

TEST_P(ComposedAliasExecutionTest, PrepareRejectsUndersizedAliasMemory) {
    auto workload = makeAliasWorkload(GetParam().scenario);
    expectInvalidAliasMemory(workload, GetParam(), AliasMemoryFailure::Undersized);
}

TEST_P(ComposedAliasExecutionTest, PrepareRejectsMisalignedAliasMemory) {
    auto workload = makeAliasWorkload(GetParam().scenario);
    expectInvalidAliasMemory(workload, GetParam(), AliasMemoryFailure::Misaligned);
}

TEST_P(ComposedAliasExecutionTest, PrepareRejectsOverflowingAliasMemory) {
    auto workload = makeAliasWorkload(GetParam().scenario);
    expectInvalidAliasMemory(workload, GetParam(), AliasMemoryFailure::Overflowing);
}

INSTANTIATE_TEST_SUITE_P(AliasCases, ComposedAliasExecutionTest, testing::ValuesIn(aliasCases), aliasCaseName);

TEST_F(ComposedSessionExecutionTest, AliasMemoryHooksExcludeDispatchUntilTeardownCompletes) {
    const auto original = device.getDispatcher()->vkGetBufferMemoryRequirements;
    const vk::raii::Buffer buffer(device, {{}, 64, vk::BufferUsageFlagBits::eStorageBuffer});
    const auto requirements = buffer.getMemoryRequirements();
    std::promise<bool> accessAttempt;
    auto attempted = accessAttempt.get_future();
    std::future<vk::MemoryRequirements> callback;
    std::weak_ptr<AliasMemoryValidationMock> mockLifetime;

    {
        const AliasMemoryValidationHooks hooks{AliasMemoryValidationHooks::DeviceAccess(device)};
        mockLifetime = hooks.mock();
        EXPECT_CALL(*hooks.mock(), GetBufferMemoryRequirements).Times(0);
        callback = std::async(std::launch::async, [&] {
            AliasMemoryValidationHooks::DeviceAccess access(device, std::defer_lock);
            const bool acquired = access.tryLock();
            accessAttempt.set_value(acquired);
            if (!acquired) {
                access.lock();
            }
            return buffer.getMemoryRequirements();
        });
        if (attempted.wait_for(std::chrono::seconds(5)) == std::future_status::ready) {
            EXPECT_FALSE(attempted.get());
        } else {
            ADD_FAILURE() << "The worker did not attempt guarded device access";
        }
    }

    EXPECT_EQ(callback.get(), requirements);
    EXPECT_TRUE(mockLifetime.expired());
    EXPECT_EQ(device.getDispatcher()->vkGetBufferMemoryRequirements, original);
}

TEST_F(ComposedSessionExecutionTest, RejectsIncompatibleBufferAndImageAliasingRequirements) {
    auto context = wrappedContext();
    constexpr uint32_t aliasGroup = 47;
    auto tensor = tensorRequirements(vk::Format::eR8Sint, {1, 2, 2, 4});
    tensor.tensor.usage |= vk::TensorUsageFlagBitsARM::eImageAliasing;
    WorkloadBuilder builder;
    (void)builder.addResource("tensor", tensor, Resource::Role::Output, aliasGroup);
    (void)builder.addResource("buffer", makeBufferRequirements(16), Resource::Role::Intermediate, aliasGroup);
    auto workload = builder.finish();

    EXPECT_THROW((void)Session(context, workload), std::runtime_error);
}

TEST_F(ComposedSessionExecutionTest, RecordRepeatedImageTensorRoundTrips) {
    auto workload = makeImageTensorRoundTripWorkload();
    auto context = wrappedContext();
    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    const std::vector<int64_t> inputShape{1, 8, 8, 4};
    const Buffer inputBuffer(physicalDevice, device, Tensor::numElements(inputShape) * sizeof(int32_t));
    constexpr size_t elements = size_t{4} * 4 * 4;
    const Buffer firstOutput(physicalDevice, device, elements * sizeof(int32_t));
    const Buffer secondOutput(physicalDevice, device, elements * sizeof(int32_t));
    auto bindings = createBindingSet(session);
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 0), {*inputBuffer.buffer}));
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 1), {*firstOutput.buffer}));
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 2), {*secondOutput.buffer}));
    auto execution = session.prepare(bindings);
    for (const uint32_t seed : {7U, 23U}) {
        const auto input = makeMaxpoolInput(inputShape, seed);
        const auto pooled = expectedMaxpool(input, inputShape);
        const std::vector<int32_t> expected(pooled.begin(), pooled.end());
        inputBuffer.write(std::vector<int32_t>(input.begin(), input.end()));
        firstOutput.write(std::vector<int32_t>(elements, -1));
        secondOutput.write(std::vector<int32_t>(elements, -1));
        // Both rounds and all image/tensor handoffs are library-owned.
        recordAndSubmitCommands(device, queue, queueFamilyIndex,
                                [&](vk::CommandBuffer commandBuffer) { execution.record(commandBuffer); });
        EXPECT_EQ(firstOutput.read(elements), expected);
        EXPECT_EQ(secondOutput.read(elements), expected);
    }
}

TEST_F(ComposedSessionExecutionTest, RecordTwoSagWorkloadsWithAppTensorHandoff) {
    /***************************************************************************
     * Workloads and context
     **************************************************************************/

    auto firstSag = Workload::fromDataGraph(makeMaxpoolDescription());
    auto secondSag = Workload::fromDataGraph(makeMaxpool8x8To4x4Description());
    auto context = wrappedContext();

    /***************************************************************************
     * Application-owned resources
     **************************************************************************/

    const Tensor inputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 16, 16, 16});
    const Tensor intermediateTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 8, 8, 16});
    const Tensor outputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 4, 4, 16});

    const auto input = makeMaxpoolInput(inputTensor.shape, 7);
    inputTensor.write(input);
    intermediateTensor.fill(0, intermediateTensor.numElements());
    outputTensor.fill(0, outputTensor.numElements());

    /***************************************************************************
     * Per-workload sessions and bindings
     **************************************************************************/

    auto firstSession = createSession(context, firstSag);
    auto secondSession = createSession(context, secondSag);
    ASSERT_SUCCESS(firstSession.configure());
    ASSERT_SUCCESS(secondSession.configure());

    auto firstBindings = createBindingSet(firstSession);
    ASSERT_SUCCESS(firstBindings.bindTensor(getResource(firstSag, 0), TensorBindingInfo{*inputTensor.tensor}));
    ASSERT_SUCCESS(firstBindings.bindTensor(getResource(firstSag, 1), TensorBindingInfo{*intermediateTensor.tensor}));

    auto secondBindings = createBindingSet(secondSession);
    ASSERT_SUCCESS(secondBindings.bindTensor(getResource(secondSag, 0), TensorBindingInfo{*intermediateTensor.tensor}));
    ASSERT_SUCCESS(secondBindings.bindTensor(getResource(secondSag, 1), TensorBindingInfo{*outputTensor.tensor}));

    auto firstExecution = firstSession.prepare(firstBindings);
    auto secondExecution = secondSession.prepare(secondBindings);

    /***************************************************************************
     * Application-side sequencing
     **************************************************************************/

    recordAndSubmitCommands(device, queue, queueFamilyIndex, [&](vk::CommandBuffer commandBuffer) {
        firstExecution.record(commandBuffer);
        insertAppTensorHandoffBarrier(
            device, commandBuffer, *intermediateTensor.tensor, vk::PipelineStageFlagBits2::eDataGraphARM,
            vk::AccessFlagBits2::eDataGraphWriteARM, vk::PipelineStageFlagBits2::eDataGraphARM,
            vk::AccessFlagBits2::eDataGraphReadARM | vk::AccessFlagBits2::eDataGraphWriteARM);
        secondExecution.record(commandBuffer);
    });

    /***************************************************************************
     * Verification
     **************************************************************************/

    const auto firstExpected = expectedMaxpool(input, inputTensor.shape);
    EXPECT_EQ(outputTensor.read(outputTensor.numElements()), expectedMaxpool(firstExpected, {1, 8, 8, 16}));
}

TEST_F(ComposedSessionExecutionTest, RecordTwoSagWorkloadsRepeatedDifferentInput) {
    /***************************************************************************
     * Workloads, context, and reusable execution state
     **************************************************************************/

    auto firstSag = Workload::fromDataGraph(makeMaxpoolDescription());
    auto secondSag = Workload::fromDataGraph(makeMaxpool8x8To4x4Description());
    auto context = wrappedContext();

    const Tensor inputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 16, 16, 16});
    const Tensor intermediateTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 8, 8, 16});
    const Tensor outputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 4, 4, 16});

    auto firstSession = createSession(context, firstSag);
    auto secondSession = createSession(context, secondSag);
    ASSERT_SUCCESS(firstSession.configure());
    ASSERT_SUCCESS(secondSession.configure());

    auto firstBindings = createBindingSet(firstSession);
    ASSERT_SUCCESS(firstBindings.bindTensor(getResource(firstSag, 0), TensorBindingInfo{*inputTensor.tensor}));
    ASSERT_SUCCESS(firstBindings.bindTensor(getResource(firstSag, 1), TensorBindingInfo{*intermediateTensor.tensor}));

    auto secondBindings = createBindingSet(secondSession);
    ASSERT_SUCCESS(secondBindings.bindTensor(getResource(secondSag, 0), TensorBindingInfo{*intermediateTensor.tensor}));
    ASSERT_SUCCESS(secondBindings.bindTensor(getResource(secondSag, 1), TensorBindingInfo{*outputTensor.tensor}));

    auto firstExecution = firstSession.prepare(firstBindings);
    auto secondExecution = secondSession.prepare(secondBindings);

    for (const auto seed : {7U, 23U, 47U}) {
        /***************************************************************************
         * Per-iteration data
         **************************************************************************/

        const auto input = makeMaxpoolInput(inputTensor.shape, seed);
        inputTensor.write(input);
        intermediateTensor.fill(0, intermediateTensor.numElements());
        outputTensor.fill(0, outputTensor.numElements());

        recordAndSubmitCommands(device, queue, queueFamilyIndex, [&](vk::CommandBuffer commandBuffer) {
            firstExecution.record(commandBuffer);
            insertAppTensorHandoffBarrier(
                device, commandBuffer, *intermediateTensor.tensor, vk::PipelineStageFlagBits2::eDataGraphARM,
                vk::AccessFlagBits2::eDataGraphWriteARM, vk::PipelineStageFlagBits2::eDataGraphARM,
                vk::AccessFlagBits2::eDataGraphReadARM | vk::AccessFlagBits2::eDataGraphWriteARM);
            secondExecution.record(commandBuffer);
        });

        const auto firstExpected = expectedMaxpool(input, inputTensor.shape);
        EXPECT_EQ(outputTensor.read(outputTensor.numElements()), expectedMaxpool(firstExpected, {1, 8, 8, 16}));
    }
}

TEST_F(ComposedSessionExecutionTest, RecordTwoSacWorkloadsWithAppBufferHandoff) {
    constexpr size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);

    /***************************************************************************
     * Workloads and context
     **************************************************************************/

    auto firstSac = createComputeWorkload(makeAddInt32BuffersDescription());
    auto secondSac = createComputeWorkload(makeAddInt32BuffersDescription());
    auto context = wrappedContext();

    /***************************************************************************
     * Application-owned resources
     **************************************************************************/

    const Buffer lhsBuffer(physicalDevice, device, bufferSize);
    const Buffer rhsBuffer(physicalDevice, device, bufferSize);
    const Buffer zeroBuffer(physicalDevice, device, bufferSize);
    const Buffer intermediateBuffer(physicalDevice, device, bufferSize);
    const Buffer outputBuffer(physicalDevice, device, bufferSize);

    const std::vector<int32_t> lhs = {3, 5, 8, 13, 21, 34, 55, 89, 144, 233};
    const std::vector<int32_t> rhs = {1, -1, 2, -2, 3, -3, 4, -4, 5, -5};
    const std::vector<int32_t> zeros(elements, 0);
    lhsBuffer.write(lhs);
    rhsBuffer.write(rhs);
    zeroBuffer.write(zeros);
    intermediateBuffer.write(zeros);
    outputBuffer.write(zeros);

    /***************************************************************************
     * Per-workload sessions and bindings
     **************************************************************************/

    auto firstSession = createSession(context, firstSac);
    auto secondSession = createSession(context, secondSac);
    ASSERT_SUCCESS(firstSession.configure());
    ASSERT_SUCCESS(secondSession.configure());

    auto firstBindings = createBindingSet(firstSession);
    ASSERT_SUCCESS(firstBindings.bindBuffer(getResource(firstSac, 0), BufferBindingInfo{*lhsBuffer.buffer}));
    ASSERT_SUCCESS(firstBindings.bindBuffer(getResource(firstSac, 1), BufferBindingInfo{*rhsBuffer.buffer}));
    ASSERT_SUCCESS(firstBindings.bindBuffer(getResource(firstSac, 2), BufferBindingInfo{*intermediateBuffer.buffer}));

    auto secondBindings = createBindingSet(secondSession);
    ASSERT_SUCCESS(secondBindings.bindBuffer(getResource(secondSac, 0), BufferBindingInfo{*intermediateBuffer.buffer}));
    ASSERT_SUCCESS(secondBindings.bindBuffer(getResource(secondSac, 1), BufferBindingInfo{*zeroBuffer.buffer}));
    ASSERT_SUCCESS(secondBindings.bindBuffer(getResource(secondSac, 2), BufferBindingInfo{*outputBuffer.buffer}));

    auto firstExecution = firstSession.prepare(firstBindings);
    auto secondExecution = secondSession.prepare(secondBindings);

    /***************************************************************************
     * Application-side sequencing
     **************************************************************************/

    recordAndSubmitCommands(device, queue, queueFamilyIndex, [&](vk::CommandBuffer commandBuffer) {
        firstExecution.record(commandBuffer);
        insertAppBufferHandoffBarrier(device, commandBuffer, *intermediateBuffer.buffer,
                                      vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
                                      vk::PipelineStageFlagBits2::eComputeShader,
                                      vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
        secondExecution.record(commandBuffer);
    });

    EXPECT_EQ(outputBuffer.read(elements), addVectors(lhs, rhs));
}

TEST_F(ComposedSessionExecutionTest, RunSacFanOutDagFromOneSacOutputToTwoSacReaders) {
    constexpr size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);

    /***************************************************************************
     * Workloads and context
     **************************************************************************/

    auto sourceSac = createComputeWorkload(makeAddInt32BuffersDescription());
    auto firstReaderSac = createComputeWorkload(makeAddInt32BuffersDescription());
    auto secondReaderSac = createComputeWorkload(makeAddInt32BuffersDescription());
    auto context = wrappedContext();

    /***************************************************************************
     * Application-owned resources
     **************************************************************************/

    const Buffer sourceSacLhsBuffer(physicalDevice, device, bufferSize);
    const Buffer sourceSacRhsBuffer(physicalDevice, device, bufferSize);
    const Buffer sourceSacOutputBuffer(physicalDevice, device, bufferSize);
    const Buffer firstReaderSacRhsBuffer(physicalDevice, device, bufferSize);
    const Buffer firstOutputBuffer(physicalDevice, device, bufferSize);
    const Buffer secondReaderSacRhsBuffer(physicalDevice, device, bufferSize);
    const Buffer secondOutputBuffer(physicalDevice, device, bufferSize);

    const std::vector<int32_t> sourceSacLhs = {3, 5, 8, 13, 21, 34, 55, 89, 144, 233};
    const std::vector<int32_t> sourceSacRhs = {1, -1, 2, -2, 3, -3, 4, -4, 5, -5};
    const std::vector<int32_t> firstReaderSacRhs = {7, 11, 13, 17, 19, 23, 29, 31, 37, 41};
    const std::vector<int32_t> secondReaderSacRhs = {-7, -11, -13, -17, -19, -23, -29, -31, -37, -41};
    const std::vector<int32_t> zeros(elements, 0);
    sourceSacLhsBuffer.write(sourceSacLhs);
    sourceSacRhsBuffer.write(sourceSacRhs);
    sourceSacOutputBuffer.write(zeros);
    firstReaderSacRhsBuffer.write(firstReaderSacRhs);
    firstOutputBuffer.write(zeros);
    secondReaderSacRhsBuffer.write(secondReaderSacRhs);
    secondOutputBuffer.write(zeros);

    /***************************************************************************
     * Per-workload sessions and bindings
     **************************************************************************/

    auto sourceSession = createSession(context, sourceSac);
    auto firstReaderSession = createSession(context, firstReaderSac);
    auto secondReaderSession = createSession(context, secondReaderSac);
    ASSERT_SUCCESS(sourceSession.configure());
    ASSERT_SUCCESS(firstReaderSession.configure());
    ASSERT_SUCCESS(secondReaderSession.configure());

    auto sourceBindings = createBindingSet(sourceSession);
    ASSERT_SUCCESS(sourceBindings.bindBuffer(getResource(sourceSac, 0), BufferBindingInfo{*sourceSacLhsBuffer.buffer}));
    ASSERT_SUCCESS(sourceBindings.bindBuffer(getResource(sourceSac, 1), BufferBindingInfo{*sourceSacRhsBuffer.buffer}));
    ASSERT_SUCCESS(
        sourceBindings.bindBuffer(getResource(sourceSac, 2), BufferBindingInfo{*sourceSacOutputBuffer.buffer}));

    auto firstReaderBindings = createBindingSet(firstReaderSession);
    ASSERT_SUCCESS(firstReaderBindings.bindBuffer(getResource(firstReaderSac, 0),
                                                  BufferBindingInfo{*sourceSacOutputBuffer.buffer}));
    ASSERT_SUCCESS(firstReaderBindings.bindBuffer(getResource(firstReaderSac, 1),
                                                  BufferBindingInfo{*firstReaderSacRhsBuffer.buffer}));
    ASSERT_SUCCESS(
        firstReaderBindings.bindBuffer(getResource(firstReaderSac, 2), BufferBindingInfo{*firstOutputBuffer.buffer}));

    auto secondReaderBindings = createBindingSet(secondReaderSession);
    ASSERT_SUCCESS(secondReaderBindings.bindBuffer(getResource(secondReaderSac, 0),
                                                   BufferBindingInfo{*sourceSacOutputBuffer.buffer}));
    ASSERT_SUCCESS(secondReaderBindings.bindBuffer(getResource(secondReaderSac, 1),
                                                   BufferBindingInfo{*secondReaderSacRhsBuffer.buffer}));
    ASSERT_SUCCESS(secondReaderBindings.bindBuffer(getResource(secondReaderSac, 2),
                                                   BufferBindingInfo{*secondOutputBuffer.buffer}));

    auto sourceExecution = sourceSession.prepare(sourceBindings);
    auto firstReaderExecution = firstReaderSession.prepare(firstReaderBindings);
    auto secondReaderExecution = secondReaderSession.prepare(secondReaderBindings);

    /***************************************************************************
     * Application-side DAG sequencing
     **************************************************************************/

    recordAndSubmitCommands(device, queue, queueFamilyIndex, [&](vk::CommandBuffer commandBuffer) {
        sourceExecution.record(commandBuffer);
        insertAppBufferHandoffBarrier(device, commandBuffer, *sourceSacOutputBuffer.buffer,
                                      vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
                                      vk::PipelineStageFlagBits2::eComputeShader,
                                      vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
        firstReaderExecution.record(commandBuffer);
        secondReaderExecution.record(commandBuffer);
    });

    const auto sourceSacOutput = addVectors(sourceSacLhs, sourceSacRhs);
    EXPECT_EQ(firstOutputBuffer.read(elements), addVectors(sourceSacOutput, firstReaderSacRhs));
    EXPECT_EQ(secondOutputBuffer.read(elements), addVectors(sourceSacOutput, secondReaderSacRhs));
}

TEST_F(ComposedSessionExecutionTest, RunSacFanInDagFromTwoSacOutputsToOneSacReader) {
    constexpr size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);

    /***************************************************************************
     * Workloads and context
     **************************************************************************/

    auto firstSourceSac = createComputeWorkload(makeAddInt32BuffersDescription());
    auto secondSourceSac = createComputeWorkload(makeAddInt32BuffersDescription());
    auto readerSac = createComputeWorkload(makeAddInt32BuffersDescription());
    auto context = wrappedContext();

    /***************************************************************************
     * Application-owned resources
     **************************************************************************/

    const Buffer firstSourceSacLhsBuffer(physicalDevice, device, bufferSize);
    const Buffer firstSourceSacRhsBuffer(physicalDevice, device, bufferSize);
    const Buffer firstSourceSacOutputBuffer(physicalDevice, device, bufferSize);
    const Buffer secondSourceSacLhsBuffer(physicalDevice, device, bufferSize);
    const Buffer secondSourceSacRhsBuffer(physicalDevice, device, bufferSize);
    const Buffer secondSourceSacOutputBuffer(physicalDevice, device, bufferSize);
    const Buffer outputBuffer(physicalDevice, device, bufferSize);

    const std::vector<int32_t> firstSourceSacLhs = {3, 5, 8, 13, 21, 34, 55, 89, 144, 233};
    const std::vector<int32_t> firstSourceSacRhs = {1, -1, 2, -2, 3, -3, 4, -4, 5, -5};
    const std::vector<int32_t> secondSourceSacLhs = {7, 11, 13, 17, 19, 23, 29, 31, 37, 41};
    const std::vector<int32_t> secondSourceSacRhs = {-7, -11, -13, -17, -19, -23, -29, -31, -37, -41};
    firstSourceSacLhsBuffer.write(firstSourceSacLhs);
    firstSourceSacRhsBuffer.write(firstSourceSacRhs);
    firstSourceSacOutputBuffer.write(std::vector<int32_t>(elements, 0));
    secondSourceSacLhsBuffer.write(secondSourceSacLhs);
    secondSourceSacRhsBuffer.write(secondSourceSacRhs);
    secondSourceSacOutputBuffer.write(std::vector<int32_t>(elements, 0));
    outputBuffer.write(std::vector<int32_t>(elements, 0));

    /***************************************************************************
     * Per-workload sessions and bindings
     **************************************************************************/

    auto firstSourceSession = createSession(context, firstSourceSac);
    auto secondSourceSession = createSession(context, secondSourceSac);
    auto readerSession = createSession(context, readerSac);
    ASSERT_SUCCESS(firstSourceSession.configure());
    ASSERT_SUCCESS(secondSourceSession.configure());
    ASSERT_SUCCESS(readerSession.configure());

    auto firstSourceBindings = createBindingSet(firstSourceSession);
    ASSERT_SUCCESS(firstSourceBindings.bindBuffer(getResource(firstSourceSac, 0),
                                                  BufferBindingInfo{*firstSourceSacLhsBuffer.buffer}));
    ASSERT_SUCCESS(firstSourceBindings.bindBuffer(getResource(firstSourceSac, 1),
                                                  BufferBindingInfo{*firstSourceSacRhsBuffer.buffer}));
    ASSERT_SUCCESS(firstSourceBindings.bindBuffer(getResource(firstSourceSac, 2),
                                                  BufferBindingInfo{*firstSourceSacOutputBuffer.buffer}));

    auto secondSourceBindings = createBindingSet(secondSourceSession);
    ASSERT_SUCCESS(secondSourceBindings.bindBuffer(getResource(secondSourceSac, 0),
                                                   BufferBindingInfo{*secondSourceSacLhsBuffer.buffer}));
    ASSERT_SUCCESS(secondSourceBindings.bindBuffer(getResource(secondSourceSac, 1),
                                                   BufferBindingInfo{*secondSourceSacRhsBuffer.buffer}));
    ASSERT_SUCCESS(secondSourceBindings.bindBuffer(getResource(secondSourceSac, 2),
                                                   BufferBindingInfo{*secondSourceSacOutputBuffer.buffer}));

    auto readerBindings = createBindingSet(readerSession);
    ASSERT_SUCCESS(
        readerBindings.bindBuffer(getResource(readerSac, 0), BufferBindingInfo{*firstSourceSacOutputBuffer.buffer}));
    ASSERT_SUCCESS(
        readerBindings.bindBuffer(getResource(readerSac, 1), BufferBindingInfo{*secondSourceSacOutputBuffer.buffer}));
    ASSERT_SUCCESS(readerBindings.bindBuffer(getResource(readerSac, 2), BufferBindingInfo{*outputBuffer.buffer}));

    auto firstSourceExecution = firstSourceSession.prepare(firstSourceBindings);
    auto secondSourceExecution = secondSourceSession.prepare(secondSourceBindings);
    auto readerExecution = readerSession.prepare(readerBindings);

    /***************************************************************************
     * Application-side DAG sequencing
     **************************************************************************/

    recordAndSubmitCommands(device, queue, queueFamilyIndex, [&](vk::CommandBuffer commandBuffer) {
        firstSourceExecution.record(commandBuffer);
        secondSourceExecution.record(commandBuffer);
        insertAppBufferHandoffBarrier(device, commandBuffer, *firstSourceSacOutputBuffer.buffer,
                                      vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
                                      vk::PipelineStageFlagBits2::eComputeShader,
                                      vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
        insertAppBufferHandoffBarrier(device, commandBuffer, *secondSourceSacOutputBuffer.buffer,
                                      vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
                                      vk::PipelineStageFlagBits2::eComputeShader,
                                      vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
        readerExecution.record(commandBuffer);
    });

    const auto firstSourceSacOutput = addVectors(firstSourceSacLhs, firstSourceSacRhs);
    const auto secondSourceSacOutput = addVectors(secondSourceSacLhs, secondSourceSacRhs);
    EXPECT_EQ(outputBuffer.read(elements), addVectors(firstSourceSacOutput, secondSourceSacOutput));
}

#ifdef ML_WORKLOAD_LIB_ENABLE_VGF_SUPPORT
TEST_F(ComposedSessionExecutionTest, RecordSacVgfSacSequenceWithoutLibraryComposition) {
    /***************************************************************************
     * Workloads and context
     **************************************************************************/

    auto sacAdd = createComputeWorkload(makeTensorAddDescription({1, 16, 16, 16}));
    const auto vgfBytes = makeMaxpool16x16To8x8Vgf();
    auto vgfMaxpool = Workload::fromVGF(asVgfBytes(vgfBytes));
    auto sacSubtract = createComputeWorkload(makeTensorSubtractDescription({1, 8, 8, 16}));
    auto context = wrappedContext();

    /***************************************************************************
     * Application-owned resources
     **************************************************************************/

    const Tensor firstInputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 16, 16, 16},
                                  vk::TensorTilingARM::eLinear, vk::TensorUsageFlagBitsARM::eShader);
    const Tensor secondInputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 16, 16, 16},
                                   vk::TensorTilingARM::eLinear, vk::TensorUsageFlagBitsARM::eShader);
    const Tensor addOutputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 16, 16, 16},
                                 vk::TensorTilingARM::eLinear,
                                 vk::TensorUsageFlagBitsARM::eShader | vk::TensorUsageFlagBitsARM::eDataGraph);
    const Tensor graphOutputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 8, 8, 16},
                                   vk::TensorTilingARM::eLinear,
                                   vk::TensorUsageFlagBitsARM::eShader | vk::TensorUsageFlagBitsARM::eDataGraph);
    const Tensor subtractInputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 8, 8, 16},
                                     vk::TensorTilingARM::eLinear, vk::TensorUsageFlagBitsARM::eShader);
    const Tensor outputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 8, 8, 16}, vk::TensorTilingARM::eLinear,
                              vk::TensorUsageFlagBitsARM::eShader);

    const auto firstInput = makeSmallTensorInput(firstInputTensor.shape, 5);
    const auto secondInput = makeSmallTensorInput(secondInputTensor.shape, 13);
    const auto subtractInput = makeSmallTensorInput(subtractInputTensor.shape, 17);
    firstInputTensor.write(firstInput);
    secondInputTensor.write(secondInput);
    addOutputTensor.fill(0, addOutputTensor.numElements());
    graphOutputTensor.fill(0, graphOutputTensor.numElements());
    subtractInputTensor.write(subtractInput);
    outputTensor.fill(0, outputTensor.numElements());

    /***************************************************************************
     * Per-workload sessions and bindings
     **************************************************************************/

    auto addSession = createSession(context, sacAdd);
    auto graphSession = createSession(context, vgfMaxpool);
    auto subtractSession = createSession(context, sacSubtract);
    ASSERT_SUCCESS(addSession.configure());
    ASSERT_SUCCESS(graphSession.configure());
    ASSERT_SUCCESS(subtractSession.configure());

    auto addBindings = createBindingSet(addSession);
    ASSERT_SUCCESS(addBindings.bindTensor(getResource(sacAdd, 0), TensorBindingInfo{*firstInputTensor.tensor}));
    ASSERT_SUCCESS(addBindings.bindTensor(getResource(sacAdd, 1), TensorBindingInfo{*secondInputTensor.tensor}));
    ASSERT_SUCCESS(addBindings.bindTensor(getResource(sacAdd, 2), TensorBindingInfo{*addOutputTensor.tensor}));

    auto graphBindings = createBindingSet(graphSession);
    ASSERT_SUCCESS(graphBindings.bindTensor(getResource(vgfMaxpool, 0), TensorBindingInfo{*addOutputTensor.tensor}));
    ASSERT_SUCCESS(graphBindings.bindTensor(getResource(vgfMaxpool, 1), TensorBindingInfo{*graphOutputTensor.tensor}));

    auto subtractBindings = createBindingSet(subtractSession);
    ASSERT_SUCCESS(
        subtractBindings.bindTensor(getResource(sacSubtract, 0), TensorBindingInfo{*graphOutputTensor.tensor}));
    ASSERT_SUCCESS(
        subtractBindings.bindTensor(getResource(sacSubtract, 1), TensorBindingInfo{*subtractInputTensor.tensor}));
    ASSERT_SUCCESS(subtractBindings.bindTensor(getResource(sacSubtract, 2), TensorBindingInfo{*outputTensor.tensor}));

    auto addExecution = addSession.prepare(addBindings);
    auto graphExecution = graphSession.prepare(graphBindings);
    auto subtractExecution = subtractSession.prepare(subtractBindings);

    /***************************************************************************
     * Application-side sequencing
     **************************************************************************/

    recordAndSubmitCommands(device, queue, queueFamilyIndex, [&](vk::CommandBuffer commandBuffer) {
        addExecution.record(commandBuffer);
        insertAppTensorHandoffBarrier(device, commandBuffer, *addOutputTensor.tensor,
                                      vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
                                      vk::PipelineStageFlagBits2::eDataGraphARM,
                                      vk::AccessFlagBits2::eDataGraphReadARM | vk::AccessFlagBits2::eDataGraphWriteARM);
        graphExecution.record(commandBuffer);
        insertAppTensorHandoffBarrier(
            device, commandBuffer, *graphOutputTensor.tensor, vk::PipelineStageFlagBits2::eDataGraphARM,
            vk::AccessFlagBits2::eDataGraphWriteARM, vk::PipelineStageFlagBits2::eComputeShader,
            vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
        subtractExecution.record(commandBuffer);
    });

    const auto addedInput = addTensors(firstInput, secondInput);
    const auto graphOutput = expectedMaxpool(addedInput, firstInputTensor.shape);
    EXPECT_EQ(outputTensor.read(outputTensor.numElements()), subtractTensors(graphOutput, subtractInput));
}

TEST_F(ComposedSessionExecutionTest, RecordSacMultiSegmentVgfSacSequenceWithoutLibraryComposition) {
    /***************************************************************************
     * Workloads and context
     **************************************************************************/

    auto sacAdd = createComputeWorkload(makeTensorAddDescription({1, 16, 16, 16}));
    const auto vgfBytes = makeTwoSegmentMaxpoolVgf();
    auto vgfMaxpool = Workload::fromVGF(asVgfBytes(vgfBytes));
    auto sacSubtract = createComputeWorkload(makeTensorSubtractDescription({1, 4, 4, 16}));
    auto context = wrappedContext();

    /***************************************************************************
     * Application-owned resources
     **************************************************************************/

    const Tensor firstInputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 16, 16, 16},
                                  vk::TensorTilingARM::eLinear, vk::TensorUsageFlagBitsARM::eShader);
    const Tensor secondInputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 16, 16, 16},
                                   vk::TensorTilingARM::eLinear, vk::TensorUsageFlagBitsARM::eShader);
    const Tensor addOutputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 16, 16, 16},
                                 vk::TensorTilingARM::eLinear,
                                 vk::TensorUsageFlagBitsARM::eShader | vk::TensorUsageFlagBitsARM::eDataGraph);
    const Tensor graphOutputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 4, 4, 16},
                                   vk::TensorTilingARM::eLinear,
                                   vk::TensorUsageFlagBitsARM::eShader | vk::TensorUsageFlagBitsARM::eDataGraph);
    const Tensor subtractInputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 4, 4, 16},
                                     vk::TensorTilingARM::eLinear, vk::TensorUsageFlagBitsARM::eShader);
    const Tensor outputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 4, 4, 16}, vk::TensorTilingARM::eLinear,
                              vk::TensorUsageFlagBitsARM::eShader);

    const auto firstInput = makeSmallTensorInput(firstInputTensor.shape, 19);
    const auto secondInput = makeSmallTensorInput(secondInputTensor.shape, 23);
    const auto subtractInput = makeSmallTensorInput(subtractInputTensor.shape, 29);
    firstInputTensor.write(firstInput);
    secondInputTensor.write(secondInput);
    addOutputTensor.fill(0, addOutputTensor.numElements());
    graphOutputTensor.fill(0, graphOutputTensor.numElements());
    subtractInputTensor.write(subtractInput);
    outputTensor.fill(0, outputTensor.numElements());

    /***************************************************************************
     * Per-workload sessions and bindings
     **************************************************************************/

    auto addSession = createSession(context, sacAdd);
    auto graphSession = createSession(context, vgfMaxpool);
    auto subtractSession = createSession(context, sacSubtract);
    ASSERT_SUCCESS(addSession.configure());
    ASSERT_SUCCESS(graphSession.configure());
    ASSERT_SUCCESS(subtractSession.configure());

    auto addBindings = createBindingSet(addSession);
    ASSERT_SUCCESS(addBindings.bindTensor(getResource(sacAdd, 0), TensorBindingInfo{*firstInputTensor.tensor}));
    ASSERT_SUCCESS(addBindings.bindTensor(getResource(sacAdd, 1), TensorBindingInfo{*secondInputTensor.tensor}));
    ASSERT_SUCCESS(addBindings.bindTensor(getResource(sacAdd, 2), TensorBindingInfo{*addOutputTensor.tensor}));

    auto graphBindings = createBindingSet(graphSession);
    ASSERT_SUCCESS(graphBindings.bindTensor(getResource(vgfMaxpool, 0), TensorBindingInfo{*addOutputTensor.tensor}));
    ASSERT_SUCCESS(graphBindings.bindTensor(getResource(vgfMaxpool, 1), TensorBindingInfo{*graphOutputTensor.tensor}));

    auto subtractBindings = createBindingSet(subtractSession);
    ASSERT_SUCCESS(
        subtractBindings.bindTensor(getResource(sacSubtract, 0), TensorBindingInfo{*graphOutputTensor.tensor}));
    ASSERT_SUCCESS(
        subtractBindings.bindTensor(getResource(sacSubtract, 1), TensorBindingInfo{*subtractInputTensor.tensor}));
    ASSERT_SUCCESS(subtractBindings.bindTensor(getResource(sacSubtract, 2), TensorBindingInfo{*outputTensor.tensor}));

    auto addExecution = addSession.prepare(addBindings);
    auto graphExecution = graphSession.prepare(graphBindings);
    auto subtractExecution = subtractSession.prepare(subtractBindings);

    /***************************************************************************
     * Application-side sequencing
     **************************************************************************/

    recordAndSubmitCommands(device, queue, queueFamilyIndex, [&](vk::CommandBuffer commandBuffer) {
        addExecution.record(commandBuffer);
        insertAppTensorHandoffBarrier(device, commandBuffer, *addOutputTensor.tensor,
                                      vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
                                      vk::PipelineStageFlagBits2::eDataGraphARM,
                                      vk::AccessFlagBits2::eDataGraphReadARM | vk::AccessFlagBits2::eDataGraphWriteARM);
        graphExecution.record(commandBuffer);
        insertAppTensorHandoffBarrier(
            device, commandBuffer, *graphOutputTensor.tensor, vk::PipelineStageFlagBits2::eDataGraphARM,
            vk::AccessFlagBits2::eDataGraphWriteARM, vk::PipelineStageFlagBits2::eComputeShader,
            vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
        subtractExecution.record(commandBuffer);
    });

    const auto addedInput = addTensors(firstInput, secondInput);
    const auto firstGraphOutput = expectedMaxpool(addedInput, firstInputTensor.shape);
    const auto secondGraphOutput = expectedMaxpool(firstGraphOutput, {1, 8, 8, 16});
    EXPECT_EQ(outputTensor.read(outputTensor.numElements()), subtractTensors(secondGraphOutput, subtractInput));
}

TEST_F(ComposedSessionExecutionTest, RecordSacVgfSagSacSequenceWithoutLibraryComposition) {
    /***************************************************************************
     * Workloads and context
     **************************************************************************/

    auto sacAdd = createComputeWorkload(makeTensorAddDescription({1, 16, 16, 16}));
    const auto vgfBytes = makeMaxpool16x16To8x8Vgf();
    auto vgfMaxpool = Workload::fromVGF(asVgfBytes(vgfBytes));
    auto sagMaxpool = Workload::fromDataGraph(makeMaxpool8x8To4x4Description());
    auto sacSubtract = createComputeWorkload(makeTensorSubtractDescription({1, 4, 4, 16}));
    auto context = wrappedContext();

    /***************************************************************************
     * Application-owned resources
     **************************************************************************/

    const Tensor firstInputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 16, 16, 16},
                                  vk::TensorTilingARM::eLinear, vk::TensorUsageFlagBitsARM::eShader);
    const Tensor secondInputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 16, 16, 16},
                                   vk::TensorTilingARM::eLinear, vk::TensorUsageFlagBitsARM::eShader);
    const Tensor sacAddOutputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 16, 16, 16},
                                    vk::TensorTilingARM::eLinear,
                                    vk::TensorUsageFlagBitsARM::eShader | vk::TensorUsageFlagBitsARM::eDataGraph);
    const Tensor vgfOutputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 8, 8, 16});
    const Tensor sagOutputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 4, 4, 16},
                                 vk::TensorTilingARM::eLinear,
                                 vk::TensorUsageFlagBitsARM::eShader | vk::TensorUsageFlagBitsARM::eDataGraph);
    const Tensor subtractInputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 4, 4, 16},
                                     vk::TensorTilingARM::eLinear, vk::TensorUsageFlagBitsARM::eShader);
    const Tensor outputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 4, 4, 16}, vk::TensorTilingARM::eLinear,
                              vk::TensorUsageFlagBitsARM::eShader);

    const auto firstInput = makeSmallTensorInput(firstInputTensor.shape, 31);
    const auto secondInput = makeSmallTensorInput(secondInputTensor.shape, 37);
    const auto subtractInput = makeSmallTensorInput(subtractInputTensor.shape, 41);
    firstInputTensor.write(firstInput);
    secondInputTensor.write(secondInput);
    sacAddOutputTensor.fill(0, sacAddOutputTensor.numElements());
    vgfOutputTensor.fill(0, vgfOutputTensor.numElements());
    sagOutputTensor.fill(0, sagOutputTensor.numElements());
    subtractInputTensor.write(subtractInput);
    outputTensor.fill(0, outputTensor.numElements());

    /***************************************************************************
     * Per-workload sessions and bindings
     **************************************************************************/

    auto addSession = createSession(context, sacAdd);
    auto vgfSession = createSession(context, vgfMaxpool);
    auto sagSession = createSession(context, sagMaxpool);
    auto subtractSession = createSession(context, sacSubtract);
    ASSERT_SUCCESS(addSession.configure());
    ASSERT_SUCCESS(vgfSession.configure());
    ASSERT_SUCCESS(sagSession.configure());
    ASSERT_SUCCESS(subtractSession.configure());

    auto addBindings = createBindingSet(addSession);
    ASSERT_SUCCESS(addBindings.bindTensor(getResource(sacAdd, 0), TensorBindingInfo{*firstInputTensor.tensor}));
    ASSERT_SUCCESS(addBindings.bindTensor(getResource(sacAdd, 1), TensorBindingInfo{*secondInputTensor.tensor}));
    ASSERT_SUCCESS(addBindings.bindTensor(getResource(sacAdd, 2), TensorBindingInfo{*sacAddOutputTensor.tensor}));

    auto vgfBindings = createBindingSet(vgfSession);
    ASSERT_SUCCESS(vgfBindings.bindTensor(getResource(vgfMaxpool, 0), TensorBindingInfo{*sacAddOutputTensor.tensor}));
    ASSERT_SUCCESS(vgfBindings.bindTensor(getResource(vgfMaxpool, 1), TensorBindingInfo{*vgfOutputTensor.tensor}));

    auto sagBindings = createBindingSet(sagSession);
    ASSERT_SUCCESS(sagBindings.bindTensor(getResource(sagMaxpool, 0), TensorBindingInfo{*vgfOutputTensor.tensor}));
    ASSERT_SUCCESS(sagBindings.bindTensor(getResource(sagMaxpool, 1), TensorBindingInfo{*sagOutputTensor.tensor}));

    auto subtractBindings = createBindingSet(subtractSession);
    ASSERT_SUCCESS(
        subtractBindings.bindTensor(getResource(sacSubtract, 0), TensorBindingInfo{*sagOutputTensor.tensor}));
    ASSERT_SUCCESS(
        subtractBindings.bindTensor(getResource(sacSubtract, 1), TensorBindingInfo{*subtractInputTensor.tensor}));
    ASSERT_SUCCESS(subtractBindings.bindTensor(getResource(sacSubtract, 2), TensorBindingInfo{*outputTensor.tensor}));

    auto addExecution = addSession.prepare(addBindings);
    auto vgfExecution = vgfSession.prepare(vgfBindings);
    auto sagExecution = sagSession.prepare(sagBindings);
    auto subtractExecution = subtractSession.prepare(subtractBindings);

    /***************************************************************************
     * Application-side sequencing
     **************************************************************************/

    recordAndSubmitCommands(device, queue, queueFamilyIndex, [&](vk::CommandBuffer commandBuffer) {
        addExecution.record(commandBuffer);
        insertAppTensorHandoffBarrier(device, commandBuffer, *sacAddOutputTensor.tensor,
                                      vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
                                      vk::PipelineStageFlagBits2::eDataGraphARM,
                                      vk::AccessFlagBits2::eDataGraphReadARM | vk::AccessFlagBits2::eDataGraphWriteARM);
        vgfExecution.record(commandBuffer);
        insertAppTensorHandoffBarrier(
            device, commandBuffer, *vgfOutputTensor.tensor, vk::PipelineStageFlagBits2::eDataGraphARM,
            vk::AccessFlagBits2::eDataGraphWriteARM, vk::PipelineStageFlagBits2::eDataGraphARM,
            vk::AccessFlagBits2::eDataGraphReadARM | vk::AccessFlagBits2::eDataGraphWriteARM);
        sagExecution.record(commandBuffer);
        insertAppTensorHandoffBarrier(
            device, commandBuffer, *sagOutputTensor.tensor, vk::PipelineStageFlagBits2::eDataGraphARM,
            vk::AccessFlagBits2::eDataGraphWriteARM, vk::PipelineStageFlagBits2::eComputeShader,
            vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
        subtractExecution.record(commandBuffer);
    });

    const auto addedInput = addTensors(firstInput, secondInput);
    const auto vgfOutput = expectedMaxpool(addedInput, firstInputTensor.shape);
    const auto sagOutput = expectedMaxpool(vgfOutput, {1, 8, 8, 16});
    EXPECT_EQ(outputTensor.read(outputTensor.numElements()), subtractTensors(sagOutput, subtractInput));
}

TEST_F(ComposedSessionExecutionTest, RecordSagVgfSequenceWithoutLibraryComposition) {
    /***************************************************************************
     * Workloads and context
     **************************************************************************/

    auto sagMaxpool = Workload::fromDataGraph(makeMaxpoolDescription());
    const auto vgfBytes = makeMaxpool8x8To4x4Vgf();
    auto vgfMaxpool = Workload::fromVGF(asVgfBytes(vgfBytes));
    auto context = wrappedContext();

    /***************************************************************************
     * Application-owned resources
     **************************************************************************/

    const Tensor inputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 16, 16, 16});
    const Tensor intermediateTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 8, 8, 16});
    const Tensor outputTensor(physicalDevice, device, vk::Format::eR8Sint, {1, 4, 4, 16});

    const auto input = makeMaxpoolInput(inputTensor.shape, 31);
    inputTensor.write(input);
    intermediateTensor.fill(0, intermediateTensor.numElements());
    outputTensor.fill(0, outputTensor.numElements());

    /***************************************************************************
     * Per-workload sessions and bindings
     **************************************************************************/

    auto sagSession = createSession(context, sagMaxpool);
    auto vgfSession = createSession(context, vgfMaxpool);
    ASSERT_SUCCESS(sagSession.configure());
    ASSERT_SUCCESS(vgfSession.configure());

    auto sagBindings = createBindingSet(sagSession);
    ASSERT_SUCCESS(sagBindings.bindTensor(getResource(sagMaxpool, 0), TensorBindingInfo{*inputTensor.tensor}));
    ASSERT_SUCCESS(sagBindings.bindTensor(getResource(sagMaxpool, 1), TensorBindingInfo{*intermediateTensor.tensor}));

    auto vgfBindings = createBindingSet(vgfSession);
    ASSERT_SUCCESS(vgfBindings.bindTensor(getResource(vgfMaxpool, 0), TensorBindingInfo{*intermediateTensor.tensor}));
    ASSERT_SUCCESS(vgfBindings.bindTensor(getResource(vgfMaxpool, 1), TensorBindingInfo{*outputTensor.tensor}));

    auto sagExecution = sagSession.prepare(sagBindings);
    auto vgfExecution = vgfSession.prepare(vgfBindings);

    /***************************************************************************
     * Application-side sequencing
     **************************************************************************/

    recordAndSubmitCommands(device, queue, queueFamilyIndex, [&](vk::CommandBuffer commandBuffer) {
        sagExecution.record(commandBuffer);
        insertAppTensorHandoffBarrier(
            device, commandBuffer, *intermediateTensor.tensor, vk::PipelineStageFlagBits2::eDataGraphARM,
            vk::AccessFlagBits2::eDataGraphWriteARM, vk::PipelineStageFlagBits2::eDataGraphARM,
            vk::AccessFlagBits2::eDataGraphReadARM | vk::AccessFlagBits2::eDataGraphWriteARM);
        vgfExecution.record(commandBuffer);
    });

    const auto firstExpected = expectedMaxpool(input, inputTensor.shape);
    EXPECT_EQ(outputTensor.read(outputTensor.numElements()), expectedMaxpool(firstExpected, {1, 8, 8, 16}));
}

TEST_F(ComposedSessionExecutionTest, RecordSacVgfSacBufferSequenceWithoutLibraryComposition) {
    constexpr size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);

    /***************************************************************************
     * Workloads and context
     **************************************************************************/

    auto firstSac = createComputeWorkload(makeAddInt32BuffersDescription());
    const auto vgfBytes = makeAddInt32BuffersVgf();
    auto vgfAdd = Workload::fromVGF(asVgfBytes(vgfBytes));
    auto secondSac = createComputeWorkload(makeAddInt32BuffersDescription());
    auto context = wrappedContext();

    /***************************************************************************
     * Application-owned resources
     **************************************************************************/

    const Buffer firstInputBuffer(physicalDevice, device, bufferSize);
    const Buffer secondInputBuffer(physicalDevice, device, bufferSize);
    const Buffer firstSacOutputBuffer(physicalDevice, device, bufferSize);
    const Buffer vgfSecondInputBuffer(physicalDevice, device, bufferSize);
    const Buffer vgfOutputBuffer(physicalDevice, device, bufferSize);
    const Buffer secondSacSecondInputBuffer(physicalDevice, device, bufferSize);
    const Buffer outputBuffer(physicalDevice, device, bufferSize);

    const std::vector<int32_t> firstInput = {3, 5, 8, 13, 21, 34, 55, 89, 144, 233};
    const std::vector<int32_t> secondInput = {1, -1, 2, -2, 3, -3, 4, -4, 5, -5};
    const std::vector<int32_t> vgfSecondInput = {-2, -3, -5, -7, -11, -13, -17, -19, -23, -29};
    const std::vector<int32_t> secondSacSecondInput = {30, 29, 28, 27, 26, 25, 24, 23, 22, 21};
    firstInputBuffer.write(firstInput);
    secondInputBuffer.write(secondInput);
    firstSacOutputBuffer.write(std::vector<int32_t>(elements, 0));
    vgfSecondInputBuffer.write(vgfSecondInput);
    vgfOutputBuffer.write(std::vector<int32_t>(elements, 0));
    secondSacSecondInputBuffer.write(secondSacSecondInput);
    outputBuffer.write(std::vector<int32_t>(elements, 0));

    /***************************************************************************
     * Per-workload sessions and bindings
     **************************************************************************/

    auto firstSacSession = createSession(context, firstSac);
    auto vgfSession = createSession(context, vgfAdd);
    auto secondSacSession = createSession(context, secondSac);
    ASSERT_SUCCESS(firstSacSession.configure());
    ASSERT_SUCCESS(vgfSession.configure());
    ASSERT_SUCCESS(secondSacSession.configure());

    auto firstSacBindings = createBindingSet(firstSacSession);
    ASSERT_SUCCESS(firstSacBindings.bindBuffer(getResource(firstSac, 0), BufferBindingInfo{*firstInputBuffer.buffer}));
    ASSERT_SUCCESS(firstSacBindings.bindBuffer(getResource(firstSac, 1), BufferBindingInfo{*secondInputBuffer.buffer}));
    ASSERT_SUCCESS(
        firstSacBindings.bindBuffer(getResource(firstSac, 2), BufferBindingInfo{*firstSacOutputBuffer.buffer}));

    auto vgfBindings = createBindingSet(vgfSession);
    ASSERT_SUCCESS(vgfBindings.bindBuffer(getResource(vgfAdd, 0), BufferBindingInfo{*firstSacOutputBuffer.buffer}));
    ASSERT_SUCCESS(vgfBindings.bindBuffer(getResource(vgfAdd, 1), BufferBindingInfo{*vgfSecondInputBuffer.buffer}));
    ASSERT_SUCCESS(vgfBindings.bindBuffer(getResource(vgfAdd, 2), BufferBindingInfo{*vgfOutputBuffer.buffer}));

    auto secondSacBindings = createBindingSet(secondSacSession);
    ASSERT_SUCCESS(secondSacBindings.bindBuffer(getResource(secondSac, 0), BufferBindingInfo{*vgfOutputBuffer.buffer}));
    ASSERT_SUCCESS(
        secondSacBindings.bindBuffer(getResource(secondSac, 1), BufferBindingInfo{*secondSacSecondInputBuffer.buffer}));
    ASSERT_SUCCESS(secondSacBindings.bindBuffer(getResource(secondSac, 2), BufferBindingInfo{*outputBuffer.buffer}));

    auto firstSacExecution = firstSacSession.prepare(firstSacBindings);
    auto vgfExecution = vgfSession.prepare(vgfBindings);
    auto secondSacExecution = secondSacSession.prepare(secondSacBindings);

    /***************************************************************************
     * Application-side sequencing
     **************************************************************************/

    recordAndSubmitCommands(device, queue, queueFamilyIndex, [&](vk::CommandBuffer commandBuffer) {
        firstSacExecution.record(commandBuffer);
        insertAppBufferHandoffBarrier(device, commandBuffer, *firstSacOutputBuffer.buffer,
                                      vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
                                      vk::PipelineStageFlagBits2::eComputeShader,
                                      vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
        vgfExecution.record(commandBuffer);
        insertAppBufferHandoffBarrier(device, commandBuffer, *vgfOutputBuffer.buffer,
                                      vk::PipelineStageFlagBits2::eComputeShader, vk::AccessFlagBits2::eShaderWrite,
                                      vk::PipelineStageFlagBits2::eComputeShader,
                                      vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite);
        secondSacExecution.record(commandBuffer);
    });

    const auto firstOutput = addVectors(firstInput, secondInput);
    const auto vgfOutput = addVectors(firstOutput, vgfSecondInput);
    EXPECT_EQ(outputBuffer.read(elements), addVectors(vgfOutput, secondSacSecondInput));
}
#endif
