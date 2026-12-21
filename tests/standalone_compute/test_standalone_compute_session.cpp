/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "test_expected_results.hpp"
#include "test_source_compiler.hpp"
#include "test_standalone_compute_utils.hpp"
#include "test_status.hpp"
#include "test_vulkan_fixture.hpp"
#include "test_vulkan_resources.hpp"
#include "test_workload.hpp"

#include "mlworkloadlib/context.hpp"
#include "mlworkloadlib/session.hpp"
#include "mlworkloadlib_utils/mapped_device_memory.hpp"

#include <gtest/gtest.h>
#include <vulkan/vulkan_core.h>
#include <vulkan/vulkan_raii.hpp>

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace mlsdk::workloadlib;
using namespace mlsdk::workloadlib::test;

class StandaloneComputeSessionExecutionTest : public RuntimeSessionExecutionTest {};

ComputeShaderDescription makeAddInt32BuffersWithSampledImagesDescription() {
    auto description = makeAddInt32BuffersDescription();
    description.resources.push_back(
        {"runtime_sampler_image", 0, 3, ResourceAccess::Read, makeSampledImageRequirements(true)});
    description.resources.push_back(
        {"caller_sampler_image", 0, 4, ResourceAccess::Read, makeSampledImageRequirements(false)});
    return description;
}

vk::raii::Sampler makeNearestSampler(const vk::raii::Device &device) {
    const vk::SamplerCreateInfo samplerCreateInfo({}, vk::Filter::eNearest, vk::Filter::eNearest,
                                                  vk::SamplerMipmapMode::eNearest, vk::SamplerAddressMode::eClampToEdge,
                                                  vk::SamplerAddressMode::eClampToEdge,
                                                  vk::SamplerAddressMode::eClampToEdge);
    return {device, samplerCreateInfo};
}

} // namespace

/*******************************************************************************
 * Positive coverage
 *******************************************************************************/

TEST_F(StandaloneComputeSessionExecutionTest, RunsWithoutDescriptorSets) {
    ComputeShaderDescription description;
    description.module.codeKind = ModuleCodeKind::Spirv;
    description.module.spirv = assembleSpirv(readSpvasmFile(ML_WORKLOAD_LIB_NO_DESCRIPTORS_SPVASM));
    auto workload = createComputeWorkload(std::move(description));
    auto context = wrappedContext();
    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    ScopedDispatcherHook<PFN_vkCreateDescriptorPool> pool(
        device, &vk::raii::detail::DeviceDispatcher::vkCreateDescriptorPool,
        +[](VkDevice, const VkDescriptorPoolCreateInfo *, const VkAllocationCallbacks *, VkDescriptorPool *) {
            ADD_FAILURE() << "Descriptor-free execution must not create a descriptor pool";
            return VK_ERROR_INITIALIZATION_FAILED;
        });
    ScopedDispatcherHook<PFN_vkAllocateDescriptorSets> allocation(
        device, &vk::raii::detail::DeviceDispatcher::vkAllocateDescriptorSets,
        +[](VkDevice, const VkDescriptorSetAllocateInfo *, VkDescriptorSet *) {
            ADD_FAILURE() << "Descriptor-free execution must not allocate descriptor sets";
            return VK_ERROR_INITIALIZATION_FAILED;
        });
    auto execution = session.prepare(createBindingSet(session));
    execution.run();
}

TEST_F(StandaloneComputeSessionExecutionTest, RunComputeShaderWorkload) {
    constexpr size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);

    auto workload = createComputeWorkload(makeAddInt32BuffersDescription());
    auto context = wrappedContext();

    const Buffer firstInputBuffer(physicalDevice, device, bufferSize);
    const Buffer secondInputBuffer(physicalDevice, device, bufferSize);
    const Buffer outputBuffer(physicalDevice, device, bufferSize);

    const std::vector<int32_t> firstInput = {1, 2, 3, 4, 5, -6, -7, 8, 9, 10};
    const std::vector<int32_t> secondInput = {10, 9, 8, 7, 6, 5, 4, -3, -2, -1};
    const auto expected = addVectors(firstInput, secondInput);

    firstInputBuffer.write(firstInput);
    secondInputBuffer.write(secondInput);
    outputBuffer.write(std::vector<int32_t>(elements, 0));

    const vk::raii::PipelineCache pipelineCache(device, vk::PipelineCacheCreateInfo{});
    SessionOptions options;
    options.pipelineCache = &pipelineCache;
    auto session = createSession(context, workload, options);
    EXPECT_EQ(&session.workload(), &workload);
    ASSERT_SUCCESS(session.configure());
    EXPECT_EQ(&session.workload(), &workload);
    auto bindings = createBindingSet(session);
    EXPECT_EQ(&bindings.workload(), &workload);
    ASSERT_EQ(workload.resourceCount(), 3);
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 0), BufferBindingInfo{*firstInputBuffer.buffer}));
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 1), BufferBindingInfo{*secondInputBuffer.buffer}));
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 2), BufferBindingInfo{*outputBuffer.buffer}));

    auto execution = session.prepare(bindings);
    execution.run();

    EXPECT_EQ(outputBuffer.read(elements), expected);
}

TEST_F(StandaloneComputeSessionExecutionTest, ImageBindingRangesAreValidated) {
    auto workload = createComputeWorkload(makeAddInt32BuffersWithSampledImagesDescription());
    auto context = wrappedContext();
    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    auto bindings = createBindingSet(session);
    const auto imageResource = getResource(workload, 3);
    const auto defaultRange = imageResource.requirements().asImage().requiredSubresourceRange();
    const Image image(physicalDevice, device);
    ImageBindingInfo input{*image.image, {}, *image.imageView, {}, std::nullopt, defaultRange};
    EXPECT_EQ(bindings.bindImage(imageResource, input), Status::Success);
    constexpr vk::ImageAspectFlags unknownAspect{1u << 31};
    for (const auto invalid : {
             vk::ImageSubresourceRange({}, 0, 1, 0, 1),
             vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor | unknownAspect, 0, 1, 0, 1),
             vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eDepth, 0, 1, 0, 1),
             vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 0, 0, 1),
             vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, 0),
             vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, VK_REMAINING_MIP_LEVELS, 0, 1),
             vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS),
             vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, UINT32_MAX, 2, 0, 1),
             vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 0, 1, UINT32_MAX, 2),
         }) {
        input.subresourceRange = invalid;
        EXPECT_EQ(bindings.bindImage(imageResource, input), Status::InvalidArgument);
    }
    input.subresourceRange = defaultRange;
    EXPECT_EQ(bindings.bindImage(imageResource, input), Status::Success);
    EXPECT_EQ(imageResource.requirements().asImage().requiredSubresourceRange(), defaultRange);
}

TEST_F(StandaloneComputeSessionExecutionTest, PrepareRejectsOverlappingImageBindingRanges) {
    auto workload = createComputeWorkload(makeAddInt32BuffersWithSampledImagesDescription());
    auto context = wrappedContext();
    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    auto bindings = createBindingSet(session);
    const Buffer buffer(physicalDevice, device, 10 * sizeof(int32_t));
    for (uint32_t index = 0; index < 3; ++index) {
        EXPECT_EQ(bindings.bindBuffer(getResource(workload, index), {*buffer.buffer}), Status::Success);
    }
    const Image image(physicalDevice, device, vk::ImageUsageFlagBits::eSampled, {4, 4, 1}, vk::Format::eR8G8B8A8Snorm,
                      3);
    const vk::ImageSubresourceRange firstRange(vk::ImageAspectFlagBits::eColor, 0, 2, 0, 1);
    const vk::raii::ImageView firstView(
        device, {{}, *image.image, vk::ImageViewType::e2D, vk::Format::eR8G8B8A8Snorm, {}, firstRange});
    EXPECT_EQ(bindings.bindImage(getResource(workload, 3),
                                 {*image.image, {}, *firstView, {}, vk::ImageLayout::eGeneral, firstRange}),
              Status::Success);
    const auto sampler = makeNearestSampler(device);
    for (const auto range : {firstRange, vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 1, 2, 0, 1),
                             vk::ImageSubresourceRange(vk::ImageAspectFlagBits::eColor, 2, 1, 0, 1)}) {
        SCOPED_TRACE(range.baseMipLevel);
        const vk::raii::ImageView view(
            device, {{}, *image.image, vk::ImageViewType::e2D, vk::Format::eR8G8B8A8Snorm, {}, range});
        EXPECT_EQ(bindings.bindImage(getResource(workload, 4),
                                     {*image.image, {}, *view, *sampler, vk::ImageLayout::eGeneral, range}),
                  Status::Success);
        if (range.baseMipLevel == 1) {
            EXPECT_THROW((void)session.prepare(bindings), std::runtime_error);
        } else {
            EXPECT_NO_THROW((void)session.prepare(bindings));
        }
    }
}

TEST_F(StandaloneComputeSessionExecutionTest, ExecutableModuleReplacementRunsReplacementCode) {
    auto workload = createComputeWorkload(makeAddInt32BuffersDescription());
    auto context = wrappedContext();
    auto session = createSession(context, workload);
    auto assembly = readSpvasmFile(ML_WORKLOAD_LIB_ADD_INT32_BUFFERS_SPVASM);
    replace(assembly, "OpIAdd", "OpISub");
    ModuleImplementation implementation;
    implementation.codeKind = ModuleCodeKind::Spirv;
    implementation.spirv = assembleSpirv(assembly);
    ASSERT_SUCCESS(session.bindModule(workload.executable(0), std::move(implementation)));
    ASSERT_SUCCESS(session.configure());
    constexpr size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);
    const Buffer lhs(physicalDevice, device, bufferSize);
    const Buffer rhs(physicalDevice, device, bufferSize);
    const Buffer output(physicalDevice, device, bufferSize);
    lhs.write(std::vector<int32_t>(elements, 9));
    rhs.write(std::vector<int32_t>(elements, 4));
    output.write(std::vector<int32_t>(elements, 0));
    auto bindings = createBindingSet(session);
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 0), BufferBindingInfo{*lhs.buffer}));
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 1), BufferBindingInfo{*rhs.buffer}));
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 2), BufferBindingInfo{*output.buffer}));
    session.prepare(bindings).run();
    EXPECT_EQ(output.read(elements), std::vector<int32_t>(elements, 5));
    EXPECT_EQ(workload.executable(0).module().codeKind(), ModuleCodeKind::Spirv);
}

TEST_F(StandaloneComputeSessionExecutionTest, SourceModuleReplacementSelectsEntryPoint) {
    for (const auto kind : {ModuleCodeKind::Glsl, ModuleCodeKind::Hlsl}) {
        SCOPED_TRACE(kind == ModuleCodeKind::Glsl ? "GLSL" : "HLSL");
        auto workload = createComputeWorkload(makeAddInt32BuffersDescription());
        auto context = wrappedContext();
        struct CompilerState {
            ModuleCodeKind kind;
            std::vector<uint32_t> words;
            unsigned calls = 0;
        } state{kind, test::sourceCompilerSpirv("replacement")};
        SessionOptions options;
        options.sourceCompiler = {
            [](void *context, const SourceCompileRequest &request, SourceCompileOutput &output) noexcept {
                auto &state = *static_cast<CompilerState *>(context);
                ++state.calls;
                EXPECT_EQ(request.codeKind, state.kind);
                EXPECT_EQ(request.entryPoint, "replacement");
                output.spirv = state.words;
                return Status::Success;
            },
            &state};
        auto session = createSession(context, workload, options);
        auto implementation = kind == ModuleCodeKind::Glsl ? makeGlslAddInt32BuffersDescription().module
                                                           : makeHlslAddInt32BuffersDescription().module;
        if (kind == ModuleCodeKind::Hlsl) {
            replace(implementation.source, "void main(", "void replacement(");
        }
        implementation.entryPoint = "replacement";
        ASSERT_SUCCESS(session.bindModule(workload.executable(0), std::move(implementation)));
        ASSERT_SUCCESS(session.configure());
        EXPECT_EQ(state.calls, 1u);
        EXPECT_EQ(workload.executable(0).module().entryPoint(), "main");

        constexpr size_t elements = 10;
        constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);
        const Buffer lhs(physicalDevice, device, bufferSize);
        const Buffer rhs(physicalDevice, device, bufferSize);
        const Buffer output(physicalDevice, device, bufferSize);
        lhs.write(std::vector<int32_t>(elements, 9));
        rhs.write(std::vector<int32_t>(elements, 4));
        output.write(std::vector<int32_t>(elements, 0));
        auto bindings = createBindingSet(session);
        ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 0), {*lhs.buffer}));
        ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 1), {*rhs.buffer}));
        ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 2), {*output.buffer}));
        session.prepare(bindings).run();
        EXPECT_EQ(output.read(elements), std::vector<int32_t>(elements, 13));
    }
}

TEST_F(StandaloneComputeSessionExecutionTest, WrapUsesCallerOwnedVulkanObjects) {
    auto context = Context::wrap({instance, physicalDevice, device, queueFamilyIndex, queue});
    const auto contextView = context.contextView();

    EXPECT_EQ(&contextView.instance.get(), &instance);
    EXPECT_EQ(&contextView.physicalDevice.get(), &physicalDevice);
    EXPECT_EQ(&contextView.device.get(), &device);
    EXPECT_EQ(&contextView.queue.get(), &queue);
    EXPECT_EQ(contextView.queueFamilyIndex, queueFamilyIndex);
}

TEST_F(StandaloneComputeSessionExecutionTest, SourceModulesRequireCompilerCallbacks) {
    for (const auto kind : {ModuleCodeKind::Glsl, ModuleCodeKind::Hlsl}) {
        auto description = makeGlslAddInt32BuffersDescription();
        description.module.codeKind = kind;
        auto workload = createComputeWorkload(std::move(description));
        auto context = wrappedContext();
        auto session = createSession(context, workload);
        std::string diagnostic;
        EXPECT_EQ(session.configure(&diagnostic), Status::Unsupported);
        EXPECT_NE(diagnostic.find("SessionOptions::sourceCompiler"), std::string::npos) << diagnostic;
    }
}

TEST_F(StandaloneComputeSessionExecutionTest, RejectsEmptyCompilerOutput) {
    auto workload = createComputeWorkload(makeGlslAddInt32BuffersDescription());
    auto context = wrappedContext();
    SessionOptions options;
    options.sourceCompiler.compile = [](void *, const SourceCompileRequest &, SourceCompileOutput &) noexcept {
        return Status::Success;
    };
    auto session = createSession(context, workload, options);
    EXPECT_EQ(session.configure(), Status::CompilationFailed);
}

TEST_F(StandaloneComputeSessionExecutionTest, HlslCallbackFailureIncludesDiagnostics) {
    auto workload = createComputeWorkload(makeHlslAddInt32BuffersDescription());
    auto context = wrappedContext();
    SessionOptions options;
    options.sourceCompiler.compile = [](void *, const SourceCompileRequest &, SourceCompileOutput &output) noexcept {
        output.diagnostics = "specific compiler failure";
        return Status::CompilationFailed;
    };
    auto session = createSession(context, workload, options);
    std::string diagnostic;
    EXPECT_EQ(session.configure(&diagnostic), Status::CompilationFailed);
    EXPECT_NE(diagnostic.find("specific compiler failure"), std::string::npos);
}

class SourceComputeSessionExecutionTest : public StandaloneComputeSessionExecutionTest,
                                          public testing::WithParamInterface<ModuleCodeKind> {};

TEST_P(SourceComputeSessionExecutionTest, RunsCompilerOutput) {
    constexpr size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);

    auto description = GetParam() == ModuleCodeKind::Glsl ? makeGlslAddInt32BuffersDescription()
                                                          : makeHlslAddInt32BuffersDescription();
    auto workload = createComputeWorkload(std::move(description));
    auto context = wrappedContext();

    const Buffer firstInputBuffer(physicalDevice, device, bufferSize);
    const Buffer secondInputBuffer(physicalDevice, device, bufferSize);
    const Buffer outputBuffer(physicalDevice, device, bufferSize);

    const std::vector<int32_t> firstInput = {2, -4, 6, -8, 10, -12, 14, -16, 18, -20};
    const std::vector<int32_t> secondInput = {1, 3, -5, -7, 9, 11, -13, -15, 17, 19};
    const auto expected = addVectors(firstInput, secondInput);

    firstInputBuffer.write(firstInput);
    secondInputBuffer.write(secondInput);
    outputBuffer.write(std::vector<int32_t>(elements, 0));

    struct State {
        ModuleCodeKind kind;
        std::vector<uint32_t> spirv;
        unsigned calls = 0;
    } state{GetParam(), assembleAddInt32BuffersSpirv()};
    SessionOptions options;
    options.sourceCompiler = {
        [](void *context, const SourceCompileRequest &request, SourceCompileOutput &output) noexcept {
            auto &state = *static_cast<State *>(context);
            ++state.calls;
            EXPECT_EQ(request.codeKind, state.kind);
            output.spirv = state.spirv;
            return Status::Success;
        },
        &state};
    auto session = createSession(context, workload, options);
    ASSERT_SUCCESS(session.configure());
    EXPECT_EQ(state.calls, 1u);
    auto bindings = createBindingSet(session);
    ASSERT_EQ(workload.resourceCount(), 3);
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 0), BufferBindingInfo{*firstInputBuffer.buffer}));
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 1), BufferBindingInfo{*secondInputBuffer.buffer}));
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 2), BufferBindingInfo{*outputBuffer.buffer}));

    auto execution = session.prepare(bindings);
    execution.run();

    EXPECT_EQ(outputBuffer.read(elements), expected);
}

INSTANTIATE_TEST_SUITE_P(SourceLanguages, SourceComputeSessionExecutionTest,
                         testing::Values(ModuleCodeKind::Glsl, ModuleCodeKind::Hlsl));

TEST_F(StandaloneComputeSessionExecutionTest, CanRetryAfterSourceCompilerFailure) {
    auto workload = createComputeWorkload(makeGlslAddInt32BuffersDescription());
    auto context = wrappedContext();
    struct CompilerState {
        std::vector<uint32_t> spirv;
        bool fail = true;
    } state{assembleAddInt32BuffersSpirv()};
    SessionOptions options;
    options.sourceCompiler = {[](void *userData, const SourceCompileRequest &, SourceCompileOutput &output) noexcept {
                                  const auto &compiler = *static_cast<CompilerState *>(userData);
                                  if (compiler.fail) {
                                      output.diagnostics = "specific compiler failure";
                                      return Status::CallbackFailed;
                                  }
                                  output.spirv = compiler.spirv;
                                  return Status::Success;
                              },
                              &state};
    auto session = createSession(context, workload, options);
    std::string diagnostic;
    EXPECT_EQ(session.configure(&diagnostic), Status::CallbackFailed);
    EXPECT_NE(diagnostic.find("specific compiler failure"), std::string::npos);

    state.fail = false;
    ASSERT_SUCCESS(session.configure(&diagnostic));
    EXPECT_TRUE(diagnostic.empty());
}

TEST_F(StandaloneComputeSessionExecutionTest, RunComputeShaderWorkloadWithRuntimeCreatedBuffers) {
    constexpr size_t elements = 10;

    auto workload = createComputeWorkload(makeAddInt32BuffersDescription());
    auto context = Context::wrap({instance, physicalDevice, device, queueFamilyIndex, queue});

    auto firstInputBuffer = context.createBuffer(getResource(workload, 0));
    auto secondInputBuffer = context.createBuffer(getResource(workload, 1));
    auto outputBuffer = context.createBuffer(getResource(workload, 2));

    const std::vector<int32_t> firstInput = {1, 2, 3, 4, 5, -6, -7, 8, 9, 10};
    const std::vector<int32_t> secondInput = {10, 9, 8, 7, 6, 5, 4, -3, -2, -1};
    const auto expected = addVectors(firstInput, secondInput);

    utils::writeDeviceMemory(device, firstInputBuffer.memory(), firstInput);
    utils::writeDeviceMemory(device, secondInputBuffer.memory(), secondInput);
    utils::writeDeviceMemory(device, outputBuffer.memory(), std::vector<int32_t>(elements, 0));

    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    auto bindings = createBindingSet(session);
    ASSERT_EQ(workload.resourceCount(), 3);
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 0),
                                       BufferBindingInfo{firstInputBuffer.handle(), firstInputBuffer.memory()}));
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 1),
                                       BufferBindingInfo{secondInputBuffer.handle(), secondInputBuffer.memory()}));
    ASSERT_SUCCESS(
        bindings.bindBuffer(getResource(workload, 2), BufferBindingInfo{outputBuffer.handle(), outputBuffer.memory()}));

    auto execution = session.prepare(bindings);
    execution.run();

    EXPECT_EQ(utils::readDeviceMemory<int32_t>(device, outputBuffer.memory(), elements), expected);
}

TEST_F(StandaloneComputeSessionExecutionTest, MovesRuntimeOwnedBufferAndImageAllocations) {
    auto workload = createComputeWorkload(makeAddInt32BuffersWithSampledImagesDescription());
    auto context = wrappedContext();
    const auto session = createSession(context, workload);

    auto buffer = context.createBuffer(getResource(workload, 0));
    auto movedBuffer(std::move(buffer));
    auto assignedBuffer = context.createBuffer(getResource(workload, 1));
    EXPECT_NE(assignedBuffer.handle(), nullptr);
    assignedBuffer = std::move(movedBuffer);

    EXPECT_NE(assignedBuffer.handle(), nullptr);
    EXPECT_NE(assignedBuffer.memory().memory, nullptr);

    auto image = context.createImage(getResource(workload, 3), session.imageTiling(getResource(workload, 3)));
    auto movedImage(std::move(image));
    auto assignedImage = context.createImage(getResource(workload, 4), session.imageTiling(getResource(workload, 4)));
    EXPECT_NE(assignedImage.handle(), nullptr);
    assignedImage = std::move(movedImage);

    EXPECT_NE(assignedImage.handle(), nullptr);
    EXPECT_NE(assignedImage.memory().memory, nullptr);

    const auto imageBinding = assignedImage.binding();
    EXPECT_NE(imageBinding.image, nullptr);
    EXPECT_NE(imageBinding.imageView, nullptr);
    EXPECT_NE(imageBinding.memory.memory, nullptr);
    ASSERT_TRUE(imageBinding.layout.has_value());
    EXPECT_EQ(*imageBinding.layout, vk::ImageLayout::eUndefined);
}

TEST_F(StandaloneComputeSessionExecutionTest, RunGlslComputeShaderWithPushAndSpecializationConstants) {
    for (const std::string_view mode : {"original", "override", "empty"}) {
        SCOPED_TRACE(mode);
        constexpr size_t elements = 10;
        constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);
        constexpr int32_t pushAdd = 7;
        constexpr int32_t specializationAdd = 11;
        const int32_t overrideAdd = mode == "override" ? 42 : 0;
        const int32_t effectiveAdd = mode == "original" ? specializationAdd : overrideAdd;
        constexpr int32_t buildOptionAdd = 3;
        constexpr int32_t includeAdd = 5;

        auto workload = createComputeWorkload(makeAddInt32BuffersGlslDescription(specializationAdd));
        auto context = Context::wrap({instance, physicalDevice, device, queueFamilyIndex, queue});

        const Buffer firstInputBuffer(physicalDevice, device, bufferSize);
        const Buffer secondInputBuffer(physicalDevice, device, bufferSize);
        const Buffer outputBuffer(physicalDevice, device, bufferSize);

        const std::vector<int32_t> firstInput = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29};
        const std::vector<int32_t> secondInput = {-1, -2, 3, 4, -5, 6, 7, -8, 9, 10};
        auto expected = addVectors(firstInput, secondInput);
        for (auto &value : expected) {
            value += pushAdd + effectiveAdd + buildOptionAdd + includeAdd;
        }

        firstInputBuffer.write(firstInput);
        secondInputBuffer.write(secondInput);
        outputBuffer.write(std::vector<int32_t>(elements, 0));

        auto compilerOutput = test::sourceCompilerSpirv("main", true, true, buildOptionAdd + includeAdd);
        auto session = createSession(context, workload, test::sourceCompilerOptions(compilerOutput));
        if (mode != "original") {
            SpecializationInfo specialization;
            if (mode == "override") {
                specialization = {{vk::SpecializationMapEntry(0, 0, sizeof(int32_t))}, bytesOf(effectiveAdd)};
            }
            session.setSpecializationInfo(workload.executable(0), std::move(specialization));
        }
        ASSERT_SUCCESS(session.configure());
        auto bindings = createBindingSet(session);
        ASSERT_EQ(workload.resourceCount(), 3);
        ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 0), BufferBindingInfo{*firstInputBuffer.buffer}));
        ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 1), BufferBindingInfo{*secondInputBuffer.buffer}));
        ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 2), BufferBindingInfo{*outputBuffer.buffer}));
        EXPECT_EQ(bindings.bindPushConstants(workload.executable(0),
                                             {reinterpret_cast<const std::byte *>(&pushAdd), sizeof(pushAdd)}),
                  Status::Success);

        auto execution = session.prepare(bindings);
        execution.run();

        EXPECT_EQ(outputBuffer.read(elements), expected);
    }
}

TEST_F(StandaloneComputeSessionExecutionTest, SpecializationOverridesReplaceMapsAndPreserveOriginals) {
    auto description = makeAddInt32BuffersDescription();
    const SpecializationInfo original{{vk::SpecializationMapEntry(0, 0, 4)}, bytesOf(int32_t{11})};
    description.specializationInfo = original;
    auto workload = createComputeWorkload(std::move(description));
    auto context = wrappedContext();
    auto session = createSession(context, workload);
    const auto step = workload.executable(0);
    EXPECT_EQ(session.specializationInfo(step).data, original.data);
    const SpecializationInfo replacement{{vk::SpecializationMapEntry(1, 0, 4)}, bytesOf(int32_t{42})};
    session.setSpecializationInfo(step, replacement);
    EXPECT_EQ(session.specializationInfo(step).mapEntries, replacement.mapEntries);
    auto copy = session.specializationInfo(step);
    copy.data.clear();
    copy.mapEntries.clear();
    EXPECT_EQ(session.specializationInfo(step).data, replacement.data);
    EXPECT_EQ(step.specializationInfo().data, original.data);
    EXPECT_EQ(step.specializationInfo().mapEntries, original.mapEntries);
    const std::vector<SpecializationInfo> invalid = {
        {{}, bytesOf(int32_t{1})},
        {{vk::SpecializationMapEntry(0, 0, 4)}, {}},
        {{vk::SpecializationMapEntry(0, 0, 0)}, bytesOf(int32_t{1})},
        {{vk::SpecializationMapEntry(0, 5, 4)}, bytesOf(int32_t{1})},
        {{vk::SpecializationMapEntry(0, 1, 4)}, bytesOf(int32_t{1})},
        {{vk::SpecializationMapEntry(0, 0, 4), vk::SpecializationMapEntry(0, 0, 4)}, bytesOf(int32_t{1})},
    };
    for (const auto &specialization : invalid) {
        EXPECT_THROW(session.setSpecializationInfo(step, specialization), std::runtime_error);
        EXPECT_EQ(session.specializationInfo(step).data, replacement.data);
    }
    session.setSpecializationInfo(step, {});
    EXPECT_TRUE(session.specializationInfo(step).empty());
    EXPECT_EQ(step.specializationInfo().data, original.data);
}

TEST_F(StandaloneComputeSessionExecutionTest, PushConstantSizeOverridesReplaceLayoutAndPreserveOriginal) {
    auto workload = createComputeWorkload(makePushConstantOutputDescription());
    auto context = wrappedContext();
    auto session = createSession(context, workload);
    const auto step = workload.executable(0);
    EXPECT_EQ(session.pushConstantSize(step), 4u);

    const auto limit = physicalDevice.getProperties().limits.maxPushConstantsSize;
    session.setPushConstantSize(step, limit);
    EXPECT_EQ(session.pushConstantSize(step), limit);
    session.setPushConstantSize(step, 8);
    EXPECT_EQ(session.pushConstantSize(step), 8u);
    for (const auto size : {6u, limit + 4}) {
        EXPECT_THROW(session.setPushConstantSize(step, size), std::runtime_error);
        EXPECT_EQ(session.pushConstantSize(step), 8u);
    }

    ASSERT_SUCCESS(session.configure());
    EXPECT_EQ(session.pushConstantSize(step), 8u);
    EXPECT_EQ(step.pushConstantSize(), 4u);

    const Buffer output(physicalDevice, device, sizeof(int32_t));
    auto bindings = createBindingSet(session);
    EXPECT_EQ(bindings.bindBuffer(getResource(workload, 0), {*output.buffer}), Status::Success);
    const std::array<int32_t, 2> payload = {23, 99};
    const auto oversizedPayload = bytesOf(std::array<int32_t, 3>{});
    EXPECT_EQ(bindings.bindPushConstants(step, {oversizedPayload.data(), oversizedPayload.size()}),
              Status::InvalidArgument);

    const auto payloadBytes = bytesOf(payload);
    EXPECT_EQ(bindings.bindPushConstants(step, {payloadBytes.data(), payloadBytes.size()}), Status::Success);
    session.prepare(bindings).run();
    EXPECT_EQ(output.read(1), std::vector<int32_t>{23});
}

TEST_F(StandaloneComputeSessionExecutionTest, RejectsForeignExecutableViews) {
    auto workload = createComputeWorkload(makePushConstantOutputDescription());
    auto foreign = createComputeWorkload(makePushConstantOutputDescription());
    auto context = wrappedContext();
    auto session = createSession(context, workload);
    const auto executable = foreign.executable(0);

    EXPECT_THROW(session.pipelineCreationReport(executable), std::runtime_error);
    EXPECT_THROW(session.setExecutableOptions(executable, {}), std::runtime_error);
    EXPECT_THROW(session.setSpecializationInfo(executable, {}), std::runtime_error);
    EXPECT_THROW(session.specializationInfo(executable), std::runtime_error);
    EXPECT_THROW(session.setPushConstantSize(executable, 4), std::runtime_error);
    EXPECT_THROW(session.pushConstantSize(executable), std::runtime_error);
}

TEST_F(StandaloneComputeSessionExecutionTest, CopiesPushConstantsOnBindAndInspection) {
    auto workload = createComputeWorkload(makePushConstantOutputDescription());
    auto context = wrappedContext();
    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    auto bindings = createBindingSet(session);
    const auto executable = workload.executable(0);
    EXPECT_TRUE(bindings.pushConstants(executable).empty());

    const auto original = bytesOf(int32_t{23});
    auto payload = original;
    EXPECT_EQ(bindings.bindPushConstants(executable, {payload.data(), payload.size()}), Status::Success);
    payload[0] ^= std::byte{0xff};
    EXPECT_EQ(bindings.pushConstants(executable), original);

    auto inspected = bindings.pushConstants(executable);
    inspected[0] ^= std::byte{0xff};
    EXPECT_EQ(bindings.pushConstants(executable), original);
    EXPECT_EQ(bindings.bindPushConstants(executable, {inspected.data(), inspected.size()}), Status::Success);
    EXPECT_EQ(bindings.pushConstants(executable), inspected);
}

TEST_F(StandaloneComputeSessionExecutionTest, RejectsInvalidPushConstants) {
    auto workload = createComputeWorkload(makePushConstantOutputDescription());
    auto foreignWorkload = createComputeWorkload(makePushConstantOutputDescription());
    auto context = wrappedContext();
    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    auto bindings = createBindingSet(session);
    const auto executable = workload.executable(0);
    const auto payload = bytesOf(int32_t{23});
    EXPECT_EQ(bindings.bindPushConstants(executable, {payload.data(), payload.size()}), Status::Success);

    EXPECT_EQ(bindings.bindPushConstants(executable, {nullptr, payload.size()}), Status::InvalidArgument);
    EXPECT_EQ(bindings.bindPushConstants(executable, {payload.data(), payload.size() - 1}), Status::InvalidArgument);
    const std::array<std::byte, 8> oversizedPayload{};
    EXPECT_EQ(bindings.bindPushConstants(executable, {oversizedPayload.data(), oversizedPayload.size()}),
              Status::InvalidArgument);
    EXPECT_EQ(bindings.bindPushConstants(foreignWorkload.executable(0), {payload.data(), payload.size()}),
              Status::InvalidArgument);
    EXPECT_THROW(bindings.pushConstants(foreignWorkload.executable(0)), std::runtime_error);
    // Iterators carry an unchecked index; binding APIs must reject a past-the-end view.
    const auto invalid = *workload.executables().end();
    EXPECT_EQ(bindings.bindPushConstants(invalid, {payload.data(), payload.size()}), Status::OutOfRange);
    EXPECT_THROW(bindings.pushConstants(invalid), std::runtime_error);
    EXPECT_EQ(bindings.pushConstants(executable), payload);

    auto movedBindings = std::move(bindings);
    EXPECT_EQ(movedBindings.pushConstants(executable), payload);
    // This accessor explicitly supports detecting a moved-from binding set.
    // NOLINTNEXTLINE(bugprone-use-after-move)
    EXPECT_EQ(bindings.bindPushConstants(executable, {}), Status::InvalidState);
    EXPECT_EQ(&movedBindings.workload(), &workload);
    // This accessor explicitly supports detecting a moved-from binding set.
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move)
    EXPECT_THROW((void)bindings.workload(), std::runtime_error);
}

TEST_F(StandaloneComputeSessionExecutionTest, RequiresPushConstantsAtPrepare) {
    auto workload = createComputeWorkload(makePushConstantOutputDescription());
    auto context = wrappedContext();
    const Buffer output(physicalDevice, device, sizeof(int32_t));
    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    auto bindings = createBindingSet(session);
    EXPECT_EQ(bindings.bindBuffer(getResource(workload, 0), BufferBindingInfo{*output.buffer}), Status::Success);
    EXPECT_THROW(session.prepare(bindings), std::runtime_error);

    const auto payload = bytesOf(int32_t{23});
    EXPECT_EQ(bindings.bindPushConstants(workload.executable(0), {payload.data(), payload.size()}), Status::Success);
    auto execution = session.prepare(bindings);
    execution.run();
    EXPECT_EQ(output.read(1), std::vector<int32_t>{23});
}

TEST_F(StandaloneComputeSessionExecutionTest, PartialPushConstantsCopyAndSnapshotShortPayloads) {
    auto description = makePushConstantOutputDescription();
    description.pushConstantSize = 36;
    auto workload = createComputeWorkload(std::move(description));
    auto context = wrappedContext();
    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    const auto executable = workload.executable(0);
    const Buffer output(physicalDevice, device, sizeof(int32_t));
    auto bindings = createBindingSet(session);
    EXPECT_EQ(bindings.bindBuffer(getResource(workload, 0), BufferBindingInfo{*output.buffer}), Status::Success);
    std::vector<std::byte> payload(28);
    const int32_t first = 23;
    std::memcpy(payload.data(), &first, sizeof(first));
    EXPECT_EQ(bindings.bindPushConstants(executable, {payload.data(), payload.size()}), Status::Success);
    const auto original = payload;
    const int32_t second = 47;
    std::memcpy(payload.data(), &second, sizeof(second));
    EXPECT_EQ(bindings.pushConstants(executable), original);
    auto firstExecution = session.prepare(bindings);
    EXPECT_EQ(bindings.bindPushConstants(executable, {payload.data(), payload.size()}), Status::Success);
    auto secondExecution = session.prepare(bindings);
    secondExecution.run();
    EXPECT_EQ(output.read(1), std::vector<int32_t>{47});
    firstExecution.run();
    EXPECT_EQ(output.read(1), std::vector<int32_t>{23});
}

TEST_F(StandaloneComputeSessionExecutionTest, PartialPushConstantsAndEmptyUpdatesPreserveCompatibleCallerState) {
    auto description = makePushConstantOutputDescription();
    description.module.spirv = assembleWritePushConstantSpirv(4);
    description.pushConstantSize = 8;
    auto workload = createComputeWorkload(std::move(description));
    auto context = wrappedContext();
    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    const Buffer output(physicalDevice, device, sizeof(int32_t));
    const vk::PushConstantRange range(vk::ShaderStageFlagBits::eCompute, 0, 8);
    const vk::raii::PipelineLayout compatibleLayout(device, vk::PipelineLayoutCreateInfo({}, {}, range));
    auto bindings = createBindingSet(session);
    EXPECT_EQ(bindings.bindBuffer(getResource(workload, 0), BufferBindingInfo{*output.buffer}), Status::Success);
    const auto payload = bytesOf(int32_t{41});
    for (const bool empty : {false, true}) {
        SCOPED_TRACE(empty);
        EXPECT_EQ(bindings.bindPushConstants(workload.executable(0),
                                             empty ? ArrayView<const std::byte>{}
                                                   : ArrayView<const std::byte>{payload.data(), payload.size()}),
                  Status::Success);
        auto execution = session.prepare(bindings);
        // The shader reads the second word. A partial update of the first word,
        // or no update, must preserve that caller-established second word.
        const std::array<int32_t, 2> seed{11, empty ? 71 : 99};
        for (int repeat = 0; repeat < 2; ++repeat) {
            recordAndSubmitCommands(device, queue, queueFamilyIndex, [&](vk::CommandBuffer commandBuffer) {
                commandBuffer.pushConstants(*compatibleLayout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(seed),
                                            seed.data(), *device.getDispatcher());
                execution.record(commandBuffer);
            });
            EXPECT_EQ(output.read(1), std::vector<int32_t>{seed[1]});
        }
    }
}

TEST_F(StandaloneComputeSessionExecutionTest, AcceptsEmptyPushConstantsWithoutRanges) {
    for (const bool zeroOverride : {false, true}) {
        SCOPED_TRACE(zeroOverride);
        auto description = makeAddInt32BuffersDescription();
        description.pushConstantSize = zeroOverride ? 4 : 0;
        auto workload = createComputeWorkload(std::move(description));
        auto context = wrappedContext();
        auto session = createSession(context, workload);
        const auto executable = workload.executable(0);
        if (zeroOverride) {
            session.setPushConstantSize(executable, 8);
            session.setPushConstantSize(executable, 0);
        }
        EXPECT_EQ(session.pushConstantSize(executable), 0u);
        ASSERT_SUCCESS(session.configure());
        EXPECT_EQ(session.pushConstantSize(executable), 0u);
        EXPECT_EQ(executable.pushConstantSize(), zeroOverride ? 4u : 0u);
        auto bindings = createBindingSet(session);
        const auto payload = bytesOf(int32_t{23});
        EXPECT_EQ(bindings.bindPushConstants(executable, {nullptr, 0}), Status::Success);
        EXPECT_EQ(bindings.bindPushConstants(executable, {payload.data(), 0}), Status::Success);
        EXPECT_EQ(bindings.bindPushConstants(executable, {payload.data(), payload.size()}), Status::InvalidArgument);
        EXPECT_TRUE(bindings.pushConstants(executable).empty());

        const std::vector<int32_t> firstInput(10, 2);
        const std::vector<int32_t> secondInput(10, 3);
        const Buffer firstInputBuffer(physicalDevice, device, 10 * sizeof(int32_t));
        const Buffer secondInputBuffer(physicalDevice, device, 10 * sizeof(int32_t));
        const Buffer outputBuffer(physicalDevice, device, 10 * sizeof(int32_t));
        firstInputBuffer.write(firstInput);
        secondInputBuffer.write(secondInput);
        EXPECT_EQ(bindings.bindBuffer(getResource(workload, 0), {*firstInputBuffer.buffer}), Status::Success);
        EXPECT_EQ(bindings.bindBuffer(getResource(workload, 1), {*secondInputBuffer.buffer}), Status::Success);
        EXPECT_EQ(bindings.bindBuffer(getResource(workload, 2), {*outputBuffer.buffer}), Status::Success);
        session.prepare(bindings).run();
        EXPECT_EQ(outputBuffer.read(10), addVectors(firstInput, secondInput));
    }
}

TEST_F(StandaloneComputeSessionExecutionTest, RunComputeShaderRepeatedDifferentInput) {
    constexpr size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);

    auto workload = createComputeWorkload(makeAddInt32BuffersDescription());
    auto context = wrappedContext();

    const Buffer firstInputBuffer(physicalDevice, device, bufferSize);
    const Buffer secondInputBuffer(physicalDevice, device, bufferSize);
    const Buffer outputBuffer(physicalDevice, device, bufferSize);

    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    auto bindings = createBindingSet(session);
    ASSERT_EQ(workload.resourceCount(), 3);
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 0), BufferBindingInfo{*firstInputBuffer.buffer}));
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 1), BufferBindingInfo{*secondInputBuffer.buffer}));
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 2), BufferBindingInfo{*outputBuffer.buffer}));

    auto execution = session.prepare(bindings);
    for (int32_t run = 0; run < 5; ++run) {
        std::vector<int32_t> firstInput(elements);
        std::vector<int32_t> secondInput(elements);
        for (size_t element = 0; element < elements; ++element) {
            firstInput[element] = (run + 1) * static_cast<int32_t>(element + 1);
            secondInput[element] = (run * 3) - static_cast<int32_t>(element);
        }

        firstInputBuffer.write(firstInput);
        secondInputBuffer.write(secondInput);
        outputBuffer.write(std::vector<int32_t>(elements, 0));
        execution.run();
        EXPECT_EQ(outputBuffer.read(elements), addVectors(firstInput, secondInput));
    }
}

TEST_F(StandaloneComputeSessionExecutionTest, RunComputeShaderWorkloadWithRepeatedExternalImageBinding) {
    constexpr size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);

    auto description = makeAddInt32BuffersDescription();
    description.resources.push_back({"image", 0, 3, ResourceAccess::Read, makeSampledImageRequirements(false)});
    description.resources.push_back(
        {"repeated_image", 1, 4, ResourceAccess::Read, makeSampledImageRequirements(false)});
    auto workload = createComputeWorkload(std::move(description));
    auto context = wrappedContext();

    const Buffer firstInputBuffer(physicalDevice, device, bufferSize);
    const Buffer secondInputBuffer(physicalDevice, device, bufferSize);
    const Buffer outputBuffer(physicalDevice, device, bufferSize);
    const Image imageInput(physicalDevice, device);

    const std::vector<int32_t> firstInput = {1, 2, 3, 4, 5, -6, -7, 8, 9, 10};
    const std::vector<int32_t> secondInput = {10, 9, 8, 7, 6, 5, 4, -3, -2, -1};
    const auto expected = addVectors(firstInput, secondInput);

    firstInputBuffer.write(firstInput);
    secondInputBuffer.write(secondInput);
    outputBuffer.write(std::vector<int32_t>(elements, 0));

    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    auto bindings = createBindingSet(session);
    ASSERT_EQ(workload.resourceCount(), 5);
    EXPECT_EQ(bindings.bindBuffer(getResource(workload, 0), BufferBindingInfo{*firstInputBuffer.buffer}),
              Status::Success);
    EXPECT_EQ(bindings.bindBuffer(getResource(workload, 1), BufferBindingInfo{*secondInputBuffer.buffer}),
              Status::Success);
    EXPECT_EQ(bindings.bindBuffer(getResource(workload, 2), BufferBindingInfo{*outputBuffer.buffer}), Status::Success);

    const vk::SamplerCreateInfo samplerCreateInfo({}, vk::Filter::eNearest, vk::Filter::eNearest,
                                                  vk::SamplerMipmapMode::eNearest, vk::SamplerAddressMode::eClampToEdge,
                                                  vk::SamplerAddressMode::eClampToEdge,
                                                  vk::SamplerAddressMode::eClampToEdge);
    const vk::raii::Sampler sampler(device, samplerCreateInfo);
    const auto imageRequirements = getResource(workload, 3).requirements().asImage();
    ImageBindingInfo imageBindingInfo;
    imageBindingInfo.image = *imageInput.image;
    imageBindingInfo.imageView = *imageInput.imageView;
    imageBindingInfo.sampler = *sampler;
    imageBindingInfo.subresourceRange = imageRequirements.requiredSubresourceRange();
    imageBindingInfo.layout = vk::ImageLayout::eUndefined;
    EXPECT_EQ(bindings.bindImage(getResource(workload, 3), imageBindingInfo), Status::Success);
    EXPECT_EQ(bindings.bindImage(getResource(workload, 4), imageBindingInfo), Status::Success);

    auto execution = session.prepare(bindings);
    execution.run();

    EXPECT_EQ(outputBuffer.read(elements), expected);

    imageBindingInfo.layout = vk::ImageLayout::eGeneral;
    EXPECT_EQ(bindings.bindImage(getResource(workload, 4), imageBindingInfo), Status::Success);
    EXPECT_THROW(session.prepare(bindings), std::runtime_error);
}

TEST_F(StandaloneComputeSessionExecutionTest, RecordComputeShaderWorkload) {
    constexpr size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);

    auto workload = createComputeWorkload(makeAddInt32BuffersDescription());
    auto context = wrappedContext();

    const Buffer firstInputBuffer(physicalDevice, device, bufferSize);
    const Buffer secondInputBuffer(physicalDevice, device, bufferSize);
    const Buffer outputBuffer(physicalDevice, device, bufferSize);

    const std::vector<int32_t> firstInput = {2, 4, 6, 8, 10, -12, -14, 16, 18, 20};
    const std::vector<int32_t> secondInput = {3, -3, 5, -5, 7, -7, 11, -11, 13, -13};
    const auto expected = addVectors(firstInput, secondInput);

    firstInputBuffer.write(firstInput);
    secondInputBuffer.write(secondInput);
    outputBuffer.write(std::vector<int32_t>(elements, 0));

    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    auto bindings = createBindingSet(session);
    ASSERT_EQ(workload.resourceCount(), 3);
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 0), BufferBindingInfo{*firstInputBuffer.buffer}));
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 1), BufferBindingInfo{*secondInputBuffer.buffer}));
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 2), BufferBindingInfo{*outputBuffer.buffer}));

    auto execution = session.prepare(bindings);
    recordAndSubmitCommands(device, queue, queueFamilyIndex,
                            [&execution](vk::CommandBuffer commandBuffer) { execution.record(commandBuffer); });

    EXPECT_EQ(outputBuffer.read(elements), expected);
}

TEST_F(StandaloneComputeSessionExecutionTest, RunComputeShaderWithMovedBindingSetAndPreparedExecution) {
    constexpr std::size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);

    auto workload = createComputeWorkload(makeAddInt32BuffersDescription());
    auto context = wrappedContext();

    const Buffer firstInputBuffer(physicalDevice, device, bufferSize);
    const Buffer secondInputBuffer(physicalDevice, device, bufferSize);
    const Buffer outputBuffer(physicalDevice, device, bufferSize);

    const std::vector<int32_t> firstInput = {5, 8, 13, 21, 34, -55, -89, 144, 233, 377};
    const std::vector<int32_t> secondInput = {1, -2, 3, -4, 5, -6, 7, -8, 9, -10};
    const auto expected = addVectors(firstInput, secondInput);

    firstInputBuffer.write(firstInput);
    secondInputBuffer.write(secondInput);
    outputBuffer.write(std::vector<int32_t>(elements, 0));

    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    auto bindings = createBindingSet(session);
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 0), BufferBindingInfo{*firstInputBuffer.buffer}));
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 1), BufferBindingInfo{*secondInputBuffer.buffer}));
    ASSERT_SUCCESS(bindings.bindBuffer(getResource(workload, 2), BufferBindingInfo{*outputBuffer.buffer}));

    auto movedBindings(std::move(bindings));
    auto assignedBindings = std::move(movedBindings);

    auto execution = session.prepare(assignedBindings);
    auto movedExecution(std::move(execution));
    auto assignedExecution = std::move(movedExecution);
    assignedExecution.run();

    EXPECT_EQ(outputBuffer.read(elements), expected);
}

TEST_F(StandaloneComputeSessionExecutionTest, RunTwoSessionsWithSharedCompiledExecution) {
    constexpr size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);

    auto workload = createComputeWorkload(makeAddInt32BuffersDescription());
    auto context = Context::wrap({instance, physicalDevice, device, queueFamilyIndex, queue});
    auto compiledExecution = std::make_unique<CompiledExecution>(context, workload);

    const Buffer firstLhsBuffer(physicalDevice, device, bufferSize);
    const Buffer firstRhsBuffer(physicalDevice, device, bufferSize);
    const Buffer firstOutputBuffer(physicalDevice, device, bufferSize);
    const Buffer secondLhsBuffer(physicalDevice, device, bufferSize);
    const Buffer secondRhsBuffer(physicalDevice, device, bufferSize);
    const Buffer secondOutputBuffer(physicalDevice, device, bufferSize);

    const std::vector<int32_t> firstLhs = {1, 2, 3, 4, 5, -6, -7, 8, 9, 10};
    const std::vector<int32_t> firstRhs = {10, 9, 8, 7, 6, 5, 4, -3, -2, -1};
    const std::vector<int32_t> secondLhs = {3, 5, 8, 13, 21, 34, 55, 89, 144, 233};
    const std::vector<int32_t> secondRhs = {1, -1, 2, -2, 3, -3, 4, -4, 5, -5};
    firstLhsBuffer.write(firstLhs);
    firstRhsBuffer.write(firstRhs);
    firstOutputBuffer.write(std::vector<int32_t>(elements, 0));
    secondLhsBuffer.write(secondLhs);
    secondRhsBuffer.write(secondRhs);
    secondOutputBuffer.write(std::vector<int32_t>(elements, 0));

    auto firstSession = createSession(context, workload, *compiledExecution);
    auto secondSession = createSession(context, workload, *compiledExecution);
    compiledExecution.reset();

    ASSERT_SUCCESS(firstSession.configure());
    auto firstBindings = createBindingSet(firstSession);
    ASSERT_SUCCESS(firstBindings.bindBuffer(getResource(workload, 0), BufferBindingInfo{*firstLhsBuffer.buffer}));
    ASSERT_SUCCESS(firstBindings.bindBuffer(getResource(workload, 1), BufferBindingInfo{*firstRhsBuffer.buffer}));
    ASSERT_SUCCESS(firstBindings.bindBuffer(getResource(workload, 2), BufferBindingInfo{*firstOutputBuffer.buffer}));
    auto firstExecution = firstSession.prepare(firstBindings);

    ASSERT_SUCCESS(secondSession.configure());
    auto secondBindings = createBindingSet(secondSession);
    ASSERT_SUCCESS(secondBindings.bindBuffer(getResource(workload, 0), BufferBindingInfo{*secondLhsBuffer.buffer}));
    ASSERT_SUCCESS(secondBindings.bindBuffer(getResource(workload, 1), BufferBindingInfo{*secondRhsBuffer.buffer}));
    ASSERT_SUCCESS(secondBindings.bindBuffer(getResource(workload, 2), BufferBindingInfo{*secondOutputBuffer.buffer}));
    auto secondExecution = secondSession.prepare(secondBindings);

    firstExecution.run();
    secondExecution.run();

    EXPECT_EQ(firstOutputBuffer.read(elements), addVectors(firstLhs, firstRhs));
    EXPECT_EQ(secondOutputBuffer.read(elements), addVectors(secondLhs, secondRhs));
}

TEST_F(StandaloneComputeSessionExecutionTest, ConfiguresSessionWithMovedCompiledExecution) {
    auto workload = createComputeWorkload(makeAddInt32BuffersDescription());
    auto context = wrappedContext();

    CompiledExecution compiledExecution(context, workload);
    auto movedCompiledExecution(std::move(compiledExecution));
    // Intentionally verify that the moved-from facade is rejected.
    EXPECT_THROW(static_cast<void>(Session(context, workload,
                                           compiledExecution)), // NOLINT(bugprone-use-after-move)
                 std::runtime_error);

    CompiledExecution assignedCompiledExecution(context, workload);
    assignedCompiledExecution = std::move(movedCompiledExecution);

    auto session = createSession(context, workload, assignedCompiledExecution);
    ASSERT_SUCCESS(session.configure());
}

/*******************************************************************************
 * Validation coverage
 *******************************************************************************/

TEST_F(StandaloneComputeSessionExecutionTest, RejectsRuntimeAllocationForWrongResourceKind) {
    auto workload = createComputeWorkload(makeAddInt32BuffersWithSampledImagesDescription());
    auto context = wrappedContext();

    EXPECT_THROW((void)context.createTensor(getResource(workload, 0), vk::TensorTilingARM::eLinear),
                 std::runtime_error);
    EXPECT_THROW((void)context.createBuffer(getResource(workload, 3)), std::runtime_error);
    EXPECT_THROW((void)context.createImage(getResource(workload, 0), vk::ImageTiling::eOptimal), std::runtime_error);
}

TEST_F(StandaloneComputeSessionExecutionTest, ConfigureRejectsDuplicateDescriptorBindings) {
    auto description = makeAddInt32BuffersDescription();
    description.resources[1].set = description.resources[0].set;
    description.resources[1].binding = description.resources[0].binding;
    auto workload = createComputeWorkload(std::move(description));
    auto context = wrappedContext();

    auto session = createSession(context, workload);

    EXPECT_EQ(session.configure(), Status::InvalidWorkload);
}

TEST_F(StandaloneComputeSessionExecutionTest, RejectsMismatchedBindingResourceKinds) {
    auto workload = createComputeWorkload(makeAddInt32BuffersWithSampledImagesDescription());
    auto context = wrappedContext();
    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    auto bindings = createBindingSet(session);

    EXPECT_EQ(bindings.bindTensor(getResource(workload, 0), TensorBindingInfo{nullptr}), Status::InvalidArgument);
    EXPECT_EQ(bindings.bindBuffer(getResource(workload, 3), BufferBindingInfo{nullptr}), Status::InvalidArgument);
    EXPECT_EQ(bindings.bindImage(getResource(workload, 0), {}), Status::InvalidArgument);
}

TEST_F(StandaloneComputeSessionExecutionTest, RejectsNullBufferAndImageHandles) {
    auto workload = createComputeWorkload(makeAddInt32BuffersWithSampledImagesDescription());
    auto context = wrappedContext();
    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    auto bindings = createBindingSet(session);
    EXPECT_EQ(bindings.bindBuffer(getResource(workload, 0), {}), Status::InvalidArgument);

    const auto resource = getResource(workload, 3);
    auto image = context.createImage(resource, session.imageTiling(resource));
    auto input = image.binding();
    ASSERT_SUCCESS(bindings.bindImage(resource, input));
    input.image = nullptr;
    EXPECT_EQ(bindings.bindImage(resource, input), Status::InvalidArgument);
}

TEST_F(StandaloneComputeSessionExecutionTest, PrepareRejectsMissingBindings) {
    constexpr std::size_t elements = 10;
    constexpr vk::DeviceSize bufferSize = elements * sizeof(int32_t);

    auto workload = createComputeWorkload(makeAddInt32BuffersDescription());
    auto context = wrappedContext();

    const Buffer firstInputBuffer(physicalDevice, device, bufferSize);
    const Buffer secondInputBuffer(physicalDevice, device, bufferSize);

    auto session = createSession(context, workload);
    ASSERT_SUCCESS(session.configure());
    auto bindings = createBindingSet(session);
    EXPECT_EQ(bindings.bindBuffer(getResource(workload, 0), BufferBindingInfo{*firstInputBuffer.buffer}),
              Status::Success);
    EXPECT_EQ(bindings.bindBuffer(getResource(workload, 1), BufferBindingInfo{*secondInputBuffer.buffer}),
              Status::Success);

    EXPECT_THROW((void)session.prepare(bindings), std::runtime_error);
}

TEST_F(StandaloneComputeSessionExecutionTest, RejectsImageSamplerPolicyViolations) {
    auto workload = createComputeWorkload(makeAddInt32BuffersWithSampledImagesDescription());
    auto context = wrappedContext();
    auto session = createSession(context, workload);

    auto runtimeSamplerImage =
        context.createImage(getResource(workload, 3), session.imageTiling(getResource(workload, 3)));
    auto callerSamplerImage =
        context.createImage(getResource(workload, 4), session.imageTiling(getResource(workload, 4)));
    auto sampler = makeNearestSampler(device);

    ASSERT_SUCCESS(session.configure());
    auto bindings = createBindingSet(session);

    auto runtimeSamplerBinding = runtimeSamplerImage.binding();
    runtimeSamplerBinding.sampler = *sampler;
    EXPECT_EQ(bindings.bindImage(getResource(workload, 3), runtimeSamplerBinding), Status::InvalidArgument);

    auto callerSamplerBinding = callerSamplerImage.binding();
    EXPECT_EQ(bindings.bindImage(getResource(workload, 4), callerSamplerBinding), Status::InvalidArgument);
}
