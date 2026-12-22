/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */
#include "internal/graph_constants.hpp"
#include "internal/workload_impl.hpp"
#include "mlworkloadlib/workload.hpp"
#include "test_spirv_utils.hpp"
#include "test_vgf_utils.hpp"
#include "test_workload.hpp"

#include "vgf-utils/model_interface.hpp"
#include "vgf-utils/temp_folder.hpp"
#include "vgf/decoder.hpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <vulkan/vulkan_core.h>
#include <vulkan/vulkan_format_traits.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace mlsdk::vgflib;
using namespace mlsdk::workloadlib;
using namespace mlsdk::workloadlib::test;

} // namespace

TEST(VgfWorkload, RejectsMalformedHeaderOrTables) {
    const auto data = writeVgf([](Encoder &) {});
    const auto header = CreateHeaderDecoder(data.data(), HeaderSize(), data.size());
    ASSERT_NE(header, nullptr);

    EXPECT_THROW((void)Workload::fromVGF(ArrayView<const std::byte>{}), std::runtime_error);
    const ArrayView<const std::byte> truncated{asVgfBytes(data).data(), HeaderSize() - 1};
    EXPECT_THROW((void)Workload::fromVGF(truncated), std::runtime_error);

    const std::array<uint64_t, 5> offsets = {0, header->GetModuleTableOffset(), header->GetModelSequenceTableOffset(),
                                             header->GetModelResourceTableOffset(), header->GetConstantsOffset()};
    for (const auto offset : offsets) {
        SCOPED_TRACE(offset);
        auto malformed = data;
        ASSERT_LE(offset + sizeof(uint32_t), malformed.size());
        std::fill_n(malformed.data() + static_cast<std::size_t>(offset), sizeof(uint32_t), '\xff');
        EXPECT_THROW((void)Workload::fromVGF(asVgfBytes(malformed)), std::runtime_error);
    }
}

/*******************************************************************************
 * Positive coverage
 *******************************************************************************/

TEST(VgfWorkload, ImportsMetadataFromFourByteAlignedStorage) {
    const auto data = writeVgf([](Encoder &encoder) {
        const auto input = encoder.AddInputResource(VK_DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R32_SINT, {4}, {4});
        const auto slot = encoder.AddBindingSlot(0, input);
        encoder.AddModelSequenceInputsOutputs({slot}, {"input"});
    });
    // VGF tables can be four-byte aligned even when they contain int64 metadata.
    // Exercise both possible placements relative to an eight-byte boundary.
    for (const size_t offset : {size_t{0}, size_t{4}}) {
        SCOPED_TRACE(offset);
        std::vector<uint64_t> storage((data.size() + offset + 7) / 8);
        auto *bytes = reinterpret_cast<std::byte *>(storage.data()) + offset;
        std::memcpy(bytes, data.data(), data.size());
        const auto workload = Workload::fromVGF({bytes, data.size()});
        const auto requirements = getResource(workload, 0).requirements().asTensor();
        ASSERT_EQ(requirements.shape().size(), 1u);
        EXPECT_EQ(requirements.shape()[0], 4);
        ASSERT_EQ(requirements.stride().size(), 1u);
        EXPECT_EQ(requirements.stride()[0], 4);
    }
}

TEST(VgfWorkload, ImportsScalarTensorResourcesAsOneElementTensors) {
    const auto data = writeVgf([](Encoder &encoder) {
        encoder.AddInputResource(VK_DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R32_SINT, {}, {});
        encoder.AddOutputResource(VK_DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R32_SINT, {}, {});
        encoder.AddIntermediateResource(VK_DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R32_SINT, {}, {});
    });
    const auto workload = Workload::fromVGF(asVgfBytes(data));
    for (const auto resource : workload.resources()) {
        const auto requirements = resource.requirements().asTensor();
        ASSERT_EQ(requirements.shape().size(), 1u);
        EXPECT_EQ(requirements.shape()[0], 1);
    }
}

TEST(VgfWorkload, PreservesScalarGraphConstantDimensions) {
    const int32_t value = 7;
    const auto data = writeVgf([&](Encoder &encoder) {
        const auto module = encoder.AddModule(ModuleType::GRAPH, "graph", "main");
        const auto resource = encoder.AddConstantResource(VK_FORMAT_R32_SINT, {}, {});
        const auto constant = encoder.AddConstant(resource, &value, sizeof(value));
        encoder.AddSegmentInfo(module, "graph", {}, {}, {}, std::vector<GraphConstantBindingRef>{{5, constant}});
    });
    const auto workload = Workload::fromVGF(asVgfBytes(data));
    const auto &state = workloadImpl(workload);
    mlsdk::workloadlib::detail::DataGraphPipelineCreateStorage storage;
    mlsdk::workloadlib::detail::populateDataGraphConstants(storage, state.executables[0], workload);
    ASSERT_EQ(storage.constantTensorDescriptions.size(), 1u);
    EXPECT_EQ(storage.constantTensorDescriptions[0].dimensionCount, 0u);
    ASSERT_EQ(storage.constants.size(), 1u);
    int32_t actual = 0;
    std::memcpy(&actual, storage.constants[0].pConstantData, sizeof(actual));
    EXPECT_EQ(actual, value);
}

TEST(VgfWorkload, DerivesTensorUsageFromSegmentAccesses) {
    const std::vector<std::pair<std::vector<ModuleType>, vk::TensorUsageFlagsARM>> cases{
        {{ModuleType::COMPUTE}, vk::TensorUsageFlagBitsARM::eShader},
        {{ModuleType::GRAPH}, vk::TensorUsageFlagBitsARM::eDataGraph},
        {{ModuleType::COMPUTE, ModuleType::GRAPH},
         vk::TensorUsageFlagBitsARM::eShader | vk::TensorUsageFlagBitsARM::eDataGraph}};
    for (const auto &[types, expected] : cases) {
        const auto data = writeVgf([&moduleTypes = types](Encoder &encoder) {
            const auto tensor =
                encoder.AddInputResource(VK_DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R32_SINT, {4}, {}, 17);
            encoder.AddIntermediateResource(VK_DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R32_SINT, {4}, {}, 17);
            const auto slot = encoder.AddBindingSlot(0, tensor);
            encoder.AddModelSequenceInputsOutputs({slot}, {"input"});
            for (size_t i = 0; i < moduleTypes.size(); ++i) {
                const auto name = std::to_string(i);
                const auto module = encoder.AddModule(moduleTypes[i], name, "main");
                encoder.AddSegmentInfo(module, name, {encoder.AddDescriptorSetInfo({slot})}, {slot}, {},
                                       noGraphConstants);
            }
        });
        const auto workload = Workload::fromVGF(asVgfBytes(data));
        const auto resource = getResource(workload, 0);
        EXPECT_EQ(resource.requirements().asTensor().usage(), expected);
        // An unused peer must not add an otherwise unnecessary extension requirement.
        ASSERT_EQ(resource.aliasPeerCount(), 1u);
        EXPECT_EQ(resource.aliasPeer(0).requirements().asTensor().usage(), vk::TensorUsageFlagBitsARM::eTransferSrc);
    }
}

TEST(VgfWorkload, PreservesSegmentLocalGraphConstantIds) {
    const std::array<float, 2> values{2.0f, 3.0f};
    const auto data = writeVgf([&](Encoder &encoder) {
        const auto module = encoder.AddModule(ModuleType::GRAPH, "graph", "main");
        const auto resource0 = encoder.AddConstantResource(VK_FORMAT_R32_SFLOAT, {1}, {});
        const auto resource1 = encoder.AddConstantResource(VK_FORMAT_R32_SFLOAT, {1}, {});
        const auto constant0 = encoder.AddConstant(resource0, values.data(), sizeof(float), -1);
        const auto constant1 = encoder.AddConstant(resource1, &values[1], sizeof(float), -1);
        encoder.AddSegmentInfo(module, "nonidentity", {}, {}, {},
                               std::vector<GraphConstantBindingRef>{{10000, constant1}});
        encoder.AddSegmentInfo(module, "local_zero_a", {}, {}, {},
                               std::vector<GraphConstantBindingRef>{{0, constant0}});
        encoder.AddSegmentInfo(module, "local_zero_b", {}, {}, {},
                               std::vector<GraphConstantBindingRef>{{0, constant1}});
        encoder.AddSegmentInfo(module, "identity", {}, {}, {}, std::vector<GraphConstantBindingRef>{{1, constant1}});
    });
    const auto workload = Workload::fromVGF(asVgfBytes(data));
    const auto &state = workloadImpl(workload);
    ASSERT_EQ(state.executables.size(), 4u);
    const std::array<uint32_t, 4> expectedIds{10000, 0, 0, 1};
    const std::array<uint32_t, 4> expectedConstants{1, 0, 1, 1};
    for (size_t i = 0; i < state.executables.size(); ++i) {
        const auto &bindings = state.executables[i].constantBindings;
        ASSERT_EQ(bindings.size(), 1u);
        EXPECT_EQ(bindings[0].graphConstantId, expectedIds[i]);
        EXPECT_EQ(bindings[0].constantIndex, expectedConstants[i]);
        mlsdk::workloadlib::detail::DataGraphPipelineCreateStorage storage;
        mlsdk::workloadlib::detail::populateDataGraphConstants(storage, state.executables[i], workload);
        ASSERT_EQ(storage.constants.size(), 1u);
        EXPECT_EQ(storage.constants[0].id, expectedIds[i]);
        EXPECT_FLOAT_EQ(*static_cast<const float *>(storage.constants[0].pConstantData), values[expectedConstants[i]]);
    }
}

TEST(VgfWorkload, DecodesPublicExecutablesBindingsResourcesAndDispatch) {
    const auto &code = assembleMaxpool16x16To8x8Spirv("maxpool_set0", {0, 0, 0, 1});
    const auto data = writeVgf([&](Encoder &encoder) {
        const auto module = encoder.AddModule(ModuleType::COMPUTE, "shader", "main", code);
        const auto intermediate =
            encoder.AddIntermediateResource(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R32_SINT, {8}, {});
        const auto input = encoder.AddInputResource(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R32_SFLOAT, {4}, {4});
        const auto output = encoder.AddOutputResource(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R32_SINT, {8}, {});
        const auto inputBinding = encoder.AddBindingSlot(3, input);
        const auto outputBinding = encoder.AddBindingSlot(5, output);
        const auto intermediateBinding = encoder.AddBindingSlot(7, intermediate);
        const auto descriptorSet = encoder.AddDescriptorSetInfo({inputBinding, outputBinding, intermediateBinding}, 2);
        encoder.AddSegmentInfo(module, "executable", {descriptorSet}, {inputBinding}, {outputBinding}, noGraphConstants,
                               {1, 2, 3});
    });

    auto workload = Workload::fromVGF(asVgfBytes(data));

    ASSERT_EQ(workload.executableCount(), 1);
    ASSERT_EQ(workload.resourceCount(), 2);
    ASSERT_EQ(workload.placeholderModuleCount(), 0);

    std::vector<ResourceAccess> resourceAccesses;
    for (const auto resource : workload.resources()) {
        resourceAccesses.push_back(resource.access());
    }
    EXPECT_EQ(resourceAccesses, (std::vector<ResourceAccess>{ResourceAccess::Read, ResourceAccess::Write}));

    uint32_t rangedExecutableCount = 0;
    for (const auto rangedExecutable : workload.executables()) {
        EXPECT_EQ(rangedExecutable.index(), rangedExecutableCount);
        ++rangedExecutableCount;
    }
    EXPECT_EQ(rangedExecutableCount, workload.executableCount());

    const auto executable = workload.executable(0);
    EXPECT_EQ(executable.index(), 0);
    EXPECT_EQ(executable.name(), "executable");
    EXPECT_EQ(executable.type(), ExecutableKind::Compute);
    const auto module = executable.module();
    EXPECT_EQ(module.index(), 0);
    EXPECT_EQ(module.name(), "shader");
    EXPECT_EQ(module.entryPoint(), "main");

    ASSERT_EQ(executable.interfaceDescriptorBindingCount(), 2);
    const auto inputBinding = executable.interfaceDescriptorBinding(0);
    EXPECT_EQ(inputBinding.set, 2);
    EXPECT_EQ(inputBinding.binding, 3);
    EXPECT_EQ(inputBinding.resourceIndex, 0);
    EXPECT_EQ(inputBinding.access, ResourceAccess::Read);
    EXPECT_EQ(inputBinding.kind, ResourceKind::StorageBuffer);
    EXPECT_EQ(inputBinding.descriptorType, vk::DescriptorType::eStorageBuffer);

    const auto outputBinding = executable.interfaceDescriptorBinding(1);
    EXPECT_EQ(outputBinding.binding, 5);
    EXPECT_EQ(outputBinding.resourceIndex, 1);
    EXPECT_EQ(outputBinding.access, ResourceAccess::Write);

    const auto input = getResource(workload, 0);
    EXPECT_EQ(input.access(), ResourceAccess::Read);
    EXPECT_EQ(input.requirements().kind(), ResourceKind::StorageBuffer);
    EXPECT_EQ(input.requirements().descriptorType(), vk::DescriptorType::eStorageBuffer);
    EXPECT_EQ(input.requirements().format(), vk::Format::eR32Sfloat);
    EXPECT_EQ(input.requirements().byteSize(), 16);
    EXPECT_FALSE(input.requirements().participatesInAliasing());

    const auto output = getResource(workload, 1);
    EXPECT_EQ(output.access(), ResourceAccess::Write);
    EXPECT_EQ(output.requirements().kind(), ResourceKind::StorageBuffer);
    EXPECT_EQ(output.requirements().format(), vk::Format::eR32Sint);
    EXPECT_EQ(output.requirements().elementCount(), 8);
}

TEST(VgfWorkload, VgfInterfaceResourceOrderMatchesPublicResources) {
    const auto data = writeVgf([](Encoder &encoder) {
        encoder.AddIntermediateResource(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R32_SINT, {4}, {});
        const auto input = encoder.AddInputResource(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R32_SINT, {4}, {});
        const auto output = encoder.AddOutputResource(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R32_SINT, {16}, {});
        const auto unused = encoder.AddInputResource(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R32_SINT, {8}, {});
        const auto unusedInputSlot = encoder.AddBindingSlot(99, unused);
        const auto firstInputSlot = encoder.AddBindingSlot(17, input);
        const auto secondInputSlot = encoder.AddBindingSlot(18, input);
        const auto outputSlot = encoder.AddBindingSlot(17, output);
        encoder.AddModelSequenceInputsOutputs({unusedInputSlot, firstInputSlot, secondInputSlot},
                                              {"unused", "first", "second"}, {outputSlot}, {"result"});
    });

    const auto header = CreateHeaderDecoder(data.data(), HeaderSize(), data.size());
    ASSERT_NE(header, nullptr);
    const auto sequence = CreateModelSequenceTableDecoder(data.data() + header->GetModelSequenceTableOffset(),
                                                          header->GetModelSequenceTableSize());
    const auto resources = CreateModelResourceTableDecoder(data.data() + header->GetModelResourceTableOffset(),
                                                           header->GetModelResourceTableSize());
    ASSERT_NE(sequence, nullptr);
    ASSERT_NE(resources, nullptr);
    const auto modelInterface = mlsdk::vgfutils::parseModelInterface(*sequence, *resources);
    auto workload = Workload::fromVGF(asVgfBytes(data));

    ASSERT_EQ(workload.resourceCount(), 3);
    ASSERT_EQ(modelInterface.inputs.size(), 3);
    ASSERT_EQ(modelInterface.outputs.size(), 1);
    const auto unusedInputIndex = modelInterface.inputs[0].inputOutputIndex;
    const auto inputIndex = modelInterface.inputs[1].inputOutputIndex;
    const auto outputIndex = modelInterface.outputs[0].inputOutputIndex;
    EXPECT_EQ(modelInterface.inputs[0].bindingSlot.mBinding, 99);
    EXPECT_EQ(unusedInputIndex, 2);
    EXPECT_EQ(getResource(workload, unusedInputIndex).requirements().elementCount(), 8);
    EXPECT_EQ(modelInterface.inputs[1].bindingSlot.mBinding, 17);
    EXPECT_EQ(inputIndex, 0);
    EXPECT_EQ(getResource(workload, inputIndex).requirements().elementCount(), 4);
    EXPECT_EQ(modelInterface.inputs[2].bindingSlot.mBinding, 18);
    EXPECT_EQ(modelInterface.inputs[2].inputOutputIndex, inputIndex);
    EXPECT_EQ(modelInterface.outputs[0].bindingSlot.mBinding, 17);
    EXPECT_EQ(outputIndex, 1);
    EXPECT_EQ(getResource(workload, outputIndex).requirements().elementCount(), 16);

    const TempFolder tempFolder("mlworkloadlib_vgf_model_interface");
    const auto path = tempFolder.relative("mapping.vgf");
    {
        std::ofstream file(path, std::ios::binary);
        file.write(data.data(), static_cast<std::streamsize>(data.size()));
    }
    auto fileWorkload = Workload::fromVGF(path);
    EXPECT_EQ(getResource(fileWorkload, outputIndex).requirements().elementCount(), 16);
}

TEST(VgfWorkload, ExposesOriginalPushConstantRangeEndsPerExecutable) {
    const auto data = makeTwoSegmentPushConstantVgf();
    auto workload = Workload::fromVGF(asVgfBytes(data));

    ASSERT_EQ(workload.executableCount(), 2);
    // Ranges start at offset 4 and have sizes 4 and 8, respectively.
    EXPECT_EQ(workload.executable(0).pushConstantSize(), 8);
    EXPECT_EQ(workload.executable(1).pushConstantSize(), 12);
}

TEST(VgfWorkload, DecodesExternalDataGraphBinaryModule) {
    const auto data = writeVgf([](Encoder &encoder) {
        const auto module = encoder.DeclareExternalDataGraphBinaryModule("binary_graph");
        encoder.AddSegmentInfo(module, "binary_segment", {}, {}, {}, noGraphConstants);
    });

    const auto workload = Workload::fromVGF(asVgfBytes(data));
    ASSERT_EQ(workload.executableCount(), 1);
    EXPECT_EQ(workload.executable(0).type(), ExecutableKind::Graph);
    EXPECT_EQ(workload.executable(0).module().codeKind(), ModuleCodeKind::ExternalDataGraphBinary);
    EXPECT_FALSE(workload.executable(0).module().requiresImplementation());
    EXPECT_EQ(workload.placeholderModuleCount(), 0);
}

TEST(VgfWorkload, DecodesFileBackedImageSamplerAndHidesConstants) {
    const auto &code = assembleMaxpool16x16To8x8Spirv("maxpool_set0", {0, 0, 1, 1});
    const std::array<int32_t, 4> constantData = {1, 2, 3, 4};
    const auto data = writeVgf([&](Encoder &encoder) {
        const auto module = encoder.AddModule(ModuleType::GRAPH, "graph", "main", code);
        const auto image = encoder.AddInputResource(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_FORMAT_R8G8B8A8_UNORM,
                                                    {1, 3, 5, 4}, {});
        encoder.AddSamplerConfig(image, VK_FILTER_LINEAR, VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                                 VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK);
        const auto constantResource = encoder.AddConstantResource(VK_FORMAT_R32_SINT, {4}, {});
        const auto constant =
            encoder.AddConstant(constantResource, constantData.data(), constantData.size() * sizeof(int32_t), 1);
        const auto imageBinding = encoder.AddBindingSlot(0, image);
        const auto descriptorSet = encoder.AddDescriptorSetInfo({imageBinding}, 0);
        const std::vector<GraphConstantBindingRef> constantBindings = {
            {constant.reference, constant},
        };
        encoder.AddSegmentInfo(module, "graph_segment", {descriptorSet}, {imageBinding}, {}, constantBindings);
    });

    const TempFolder tempFolder("mlworkloadlib_vgf_workload");
    const auto path = tempFolder.relative("file_test.vgf");
    {
        std::ofstream file(path, std::ios::binary);
        file.write(data.data(), static_cast<std::streamsize>(data.size()));
    }

    auto workload = Workload::fromVGF(path);

    ASSERT_EQ(workload.executableCount(), 1);
    ASSERT_EQ(workload.resourceCount(), 1);
    const auto executable = workload.executable(0);
    EXPECT_EQ(executable.type(), ExecutableKind::Graph);
    EXPECT_EQ(executable.module().name(), "graph");

    ASSERT_EQ(executable.interfaceDescriptorBindingCount(), 1);
    const auto imageBinding = executable.interfaceDescriptorBinding(0);
    EXPECT_EQ(imageBinding.set, 0);
    EXPECT_EQ(imageBinding.binding, 0);
    EXPECT_EQ(imageBinding.kind, ResourceKind::Image);
    EXPECT_EQ(imageBinding.descriptorType, vk::DescriptorType::eCombinedImageSampler);

    const auto image = getResource(workload, 0);
    EXPECT_EQ(image.requirements().kind(), ResourceKind::Image);
    EXPECT_EQ(image.requirements().format(), vk::Format::eR8G8B8A8Unorm);
    EXPECT_EQ(image.requirements().byteSize(), 60);
    EXPECT_EQ(image.requirements().asImage().imageType(), vk::ImageType::e2D);
    EXPECT_EQ(image.requirements().asImage().extent(), vk::Extent3D(5, 3, 1));
    EXPECT_TRUE(image.requirements().asImage().isSampled());
    EXPECT_FALSE(image.requirements().asImage().isStorage());
    EXPECT_TRUE(image.requirements().asImage().hasRuntimeSampler());
    EXPECT_FALSE(image.requirements().asImage().requiresSamplerBinding());
}

TEST(VgfWorkload, DecodesHwcImageExtent) {
    const auto &code = assembleMaxpool16x16To8x8Spirv("maxpool_set0", {0, 0, 0, 1});
    const auto data = writeVgf([&](Encoder &encoder) {
        const auto module = encoder.AddModule(ModuleType::COMPUTE, "shader", "main", code);
        const auto image = encoder.AddInputResource(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_FORMAT_R8G8B8A8_UNORM,
                                                    {3, 5, 4}, {128, 16, 1});
        const auto imageBinding = encoder.AddBindingSlot(0, image);
        const auto descriptorSet = encoder.AddDescriptorSetInfo({imageBinding}, 0);
        encoder.AddSegmentInfo(module, "executable", {descriptorSet}, {imageBinding}, {}, noGraphConstants, {1, 1, 1});
    });

    const auto workload = Workload::fromVGF(asVgfBytes(data));

    EXPECT_EQ(getResource(workload, 0).requirements().byteSize(), 60);
    EXPECT_EQ(getResource(workload, 0).requirements().asImage().extent(), vk::Extent3D(5, 3, 1));
}

TEST(VgfWorkload, ReportsAliasedImageUsageForSelectedTiling) {
    const auto &code = assembleMaxpool16x16To8x8Spirv("maxpool_set0", {0, 0, 0, 1});
    const auto data = writeVgf([&](Encoder &encoder) {
        const auto module = encoder.AddModule(ModuleType::GRAPH, "graph", "main", code);
        const auto image =
            encoder.AddInputResource(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_FORMAT_R8G8B8A8_SNORM, {1, 4, 4, 4}, {}, 17);
        const auto tensor =
            encoder.AddIntermediateResource(VK_DESCRIPTOR_TYPE_TENSOR_ARM, VK_FORMAT_R8_SINT, {1, 4, 4, 4}, {}, 17);
        const auto imageBinding = encoder.AddBindingSlot(0, image);
        const auto tensorBinding = encoder.AddBindingSlot(1, tensor);
        const auto descriptorSet = encoder.AddDescriptorSetInfo({imageBinding, tensorBinding}, 0);
        encoder.AddSegmentInfo(module, "alias", {descriptorSet}, {imageBinding}, {tensorBinding}, noGraphConstants);
    });

    const auto workload = Workload::fromVGF(asVgfBytes(data));
    const auto requirements = getResource(workload, 0).requirements().asImage();
    const auto aliasedUsage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage;
    EXPECT_EQ(requirements.usage(vk::ImageTiling::eLinear), aliasedUsage);
    EXPECT_EQ(requirements.usage(vk::ImageTiling::eOptimal), aliasedUsage | vk::ImageUsageFlagBits::eTensorAliasingARM);
}

TEST(VgfWorkload, DecodesImageWithoutSamplerConfigRequiresSamplerBinding) {
    const auto &code = assembleMaxpool16x16To8x8Spirv("maxpool_set0", {0, 0, 0, 1});
    const auto data = writeVgf([&](Encoder &encoder) {
        const auto module = encoder.AddModule(ModuleType::COMPUTE, "shader", "main", code);
        const auto image = encoder.AddInputResource(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_FORMAT_R8G8B8A8_SNORM,
                                                    {1, 2, 2, 4}, {});
        const auto imageBinding = encoder.AddBindingSlot(3, image);
        const auto descriptorSet = encoder.AddDescriptorSetInfo({imageBinding}, 0);
        encoder.AddSegmentInfo(module, "executable", {descriptorSet}, {imageBinding}, {}, noGraphConstants, {1, 1, 1});
    });

    auto workload = Workload::fromVGF(asVgfBytes(data));

    ASSERT_EQ(workload.resourceCount(), 1);
    const auto image = getResource(workload, 0);
    EXPECT_TRUE(image.requirements().asImage().isSampled());
    EXPECT_FALSE(image.requirements().asImage().hasRuntimeSampler());
    EXPECT_TRUE(image.requirements().asImage().requiresSamplerBinding());
}

TEST(VgfWorkload, DecodesImagesWithUnresolvedDimensions) {
    const std::vector<std::vector<int64_t>> shapes = {
        {3, -1, 4},
        {-1, 3, 5, -1},
    };
    const auto &code = assembleMaxpool16x16To8x8Spirv("maxpool_set0", {0, 0, 0, 1});
    for (const auto &shape : shapes) {
        SCOPED_TRACE(testing::PrintToString(shape));
        const auto data = writeVgf([&](Encoder &encoder) {
            const auto module = encoder.AddModule(ModuleType::COMPUTE, "shader", "main", code);
            const auto image = encoder.AddInputResource(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                        VK_FORMAT_R8G8B8A8_SNORM, shape, {});
            const auto imageBinding = encoder.AddBindingSlot(3, image);
            const auto descriptorSet = encoder.AddDescriptorSetInfo({imageBinding}, 0);
            encoder.AddSegmentInfo(module, "executable", {descriptorSet}, {imageBinding}, {}, noGraphConstants,
                                   {1, 1, 1});
        });

        const auto workload = Workload::fromVGF(asVgfBytes(data));
        const auto requirements = getResource(workload, 0).requirements();
        EXPECT_EQ(requirements.elementCount(), 0);
        EXPECT_EQ(requirements.byteSize(), 0);
        EXPECT_THROW((void)requirements.asImage().extent(), std::runtime_error);
    }
}

TEST(VgfWorkload, DecodesPublicResourceAliasRequirements) {
    const auto &code = assembleMaxpool16x16To8x8Spirv("maxpool_set0", {0, 0, 0, 1});
    const auto data = writeVgf([&](Encoder &encoder) {
        constexpr uint32_t aliasGroup = 17;
        const auto module = encoder.AddModule(ModuleType::COMPUTE, "shader", "main", code);
        const auto input = encoder.AddInputResource(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R32_SFLOAT, {4}, {4});
        const auto output =
            encoder.AddOutputResource(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FORMAT_R32_SFLOAT, {4}, {4}, aliasGroup);
        const auto inputBinding = encoder.AddBindingSlot(0, input);
        const auto outputBinding = encoder.AddBindingSlot(1, output);
        const auto descriptorSet = encoder.AddDescriptorSetInfo({inputBinding, outputBinding}, 0);
        encoder.AddSegmentInfo(module, "executable", {descriptorSet}, {inputBinding}, {outputBinding}, noGraphConstants,
                               {1, 1, 1});
    });

    auto workload = Workload::fromVGF(asVgfBytes(data));

    ASSERT_EQ(workload.resourceCount(), 2);
    EXPECT_FALSE(getResource(workload, 0).requirements().participatesInAliasing());
    EXPECT_FALSE(getResource(workload, 0).requirements().requiresBoundMemoryInfo());
    EXPECT_TRUE(getResource(workload, 1).requirements().participatesInAliasing());
    EXPECT_TRUE(getResource(workload, 1).requirements().requiresBoundMemoryInfo());
}

/*******************************************************************************
 * Validation coverage
 *******************************************************************************/

TEST(VgfWorkload, RejectsNegativeResourceStridesDuringImport) {
    for (const auto descriptorType : {VK_DESCRIPTOR_TYPE_TENSOR_ARM, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}) {
        for (const int64_t stride : {-16, -4, -1}) {
            SCOPED_TRACE(testing::PrintToString(descriptorType));
            SCOPED_TRACE(stride);
            const auto data = writeVgf(
                [&](Encoder &encoder) { encoder.AddInputResource(descriptorType, VK_FORMAT_R32_SINT, {4}, {stride}); });

            EXPECT_THROW((void)Workload::fromVGF(asVgfBytes(data)), std::runtime_error);
        }
    }
}

TEST(VgfWorkload, RejectsResourceByteSizeOverflowDuringImport) {
    constexpr auto max = std::numeric_limits<int64_t>::max();
    struct Layout {
        std::vector<int64_t> shape;
        std::vector<int64_t> stride;
    };
    const std::vector<Layout> layouts = {
        {{max}, {}},                // Contiguous element count fits, but byte size does not.
        {{4}, {max}},               // A single dimension span overflows.
        {{3}, {max}},               // The span fits, but adding the element size overflows.
        {{2, 2, 2}, {max, max, 4}}, // Individual spans fit, but their sum overflows.
    };
    for (const auto descriptorType : {VK_DESCRIPTOR_TYPE_TENSOR_ARM, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}) {
        for (const auto &layout : layouts) {
            SCOPED_TRACE(testing::PrintToString(descriptorType));
            SCOPED_TRACE(testing::PrintToString(layout.shape));
            SCOPED_TRACE(testing::PrintToString(layout.stride));
            const auto data = writeVgf([&](Encoder &encoder) {
                encoder.AddInputResource(descriptorType, VK_FORMAT_R32_SINT, layout.shape, layout.stride);
            });

            EXPECT_THROW((void)Workload::fromVGF(asVgfBytes(data)), std::runtime_error);
        }
    }
}

TEST(VgfWorkload, AcceptsResourceByteSizeNearDeviceSizeLimit) {
    constexpr auto max = std::numeric_limits<int64_t>::max();
    for (const auto descriptorType : {VK_DESCRIPTOR_TYPE_TENSOR_ARM, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER}) {
        const auto data = writeVgf(
            [&](Encoder &encoder) { encoder.AddInputResource(descriptorType, VK_FORMAT_R32_SINT, {2}, {max}); });

        const auto workload = Workload::fromVGF(asVgfBytes(data));
        EXPECT_EQ(getResource(workload, 0).requirements().byteSize(), static_cast<vk::DeviceSize>(max) + 4);
    }
}

TEST(VgfWorkload, RejectsInvalidImageMetadata) {
    const std::vector<std::vector<int64_t>> invalidShapes = {
        {3, 5},                                                                    // Invalid rank.
        {3, 0, 4},                                                                 // Zero HWC width.
        {3, 5, 3},                                                                 // Invalid HWC channel count.
        {3, -2, 4},                                                                // Negative HWC width.
        {3, static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1, 4},    // HWC width overflow.
        {2, 3, 5, 4},                                                              // Non-unit NHWC batch.
        {1, 3, 5, 3},                                                              // Invalid channel count.
        {1, 0, 5, 4},                                                              // Zero dimension.
        {1, 3, -2, 4},                                                             // Invalid negative dimension.
        {1, 3, static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1, 4}, // Dimension overflow.
    };

    for (const auto &shape : invalidShapes) {
        SCOPED_TRACE(testing::PrintToString(shape));
        const auto &code = assembleMaxpool16x16To8x8Spirv("maxpool_set0", {0, 0, 0, 1});
        const auto data = writeVgf([&](Encoder &encoder) {
            const auto module = encoder.AddModule(ModuleType::COMPUTE, "shader", "main", code);
            const auto image = encoder.AddInputResource(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                        VK_FORMAT_R8G8B8A8_SNORM, shape, {});
            const auto imageBinding = encoder.AddBindingSlot(3, image);
            const auto descriptorSet = encoder.AddDescriptorSetInfo({imageBinding}, 0);
            encoder.AddSegmentInfo(module, "executable", {descriptorSet}, {imageBinding}, {}, noGraphConstants,
                                   {1, 1, 1});
        });

        EXPECT_THROW((void)Workload::fromVGF(asVgfBytes(data)), std::runtime_error);
    }
}

TEST(VgfWorkload, ReportsScaledTensorAndConstantRequirements) {
    for (const uint32_t block : {16u, 32u}) {
        const std::array<uint8_t, 128> values{};
        const auto data = writeVgf([&](Encoder &encoder) {
            const auto module = encoder.AddModule(ModuleType::GRAPH, "graph", "main", {});
            const auto input = encoder.AddInputResource(VK_DESCRIPTOR_TYPE_TENSOR_ARM,
                                                        VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, {2, 64}, {});
            encoder.AddScaledTensorConfig(input, {block}, ScaleFormat::E8M0);
            const auto constantResource =
                encoder.AddConstantResource(VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, {2, 64}, {});
            encoder.AddScaledTensorConfig(constantResource, {block}, ScaleFormat::E8M0);
            const auto constant = encoder.AddConstant(constantResource, values.data(), values.size());
            const auto binding = encoder.AddBindingSlot(0, input);
            const auto set = encoder.AddDescriptorSetInfo({binding}, 0);
            encoder.AddSegmentInfo(module, "graph", {set}, {binding}, {}, {{constant.reference, constant}});
        });
        auto workload = Workload::fromVGF(asVgfBytes(data));
        ASSERT_EQ(workload.resourceCount(), 1u);
        EXPECT_EQ(workload.executable(0).interfaceDescriptorBindingCount(), 1u);
        const auto requirements = getResource(workload, 0).requirements();
        EXPECT_EQ(requirements.format(), vk::Format::eR8SfloatFpencodingFloat8E4M3ARM);
        const auto tensor = requirements.asTensor();
        ASSERT_EQ(tensor.blockShape().size(), 1u);
        EXPECT_EQ(tensor.blockShape()[0], block);
        EXPECT_EQ(tensor.scaleFormat(), TensorScaleFormat::E8M0);
        ASSERT_EQ(tensor.scaleShape().size(), 2u);
        EXPECT_EQ(tensor.scaleShape()[0], 2);
        EXPECT_EQ(tensor.scaleShape()[1], 64 / block);
        const auto &state = workloadImpl(workload);
        ASSERT_EQ(state.constants.size(), 1u);
        const auto &constant = state.resources.at(state.constants[0].resourceIndex);
        EXPECT_EQ(constant.format, requirements.format());
        const auto &metadata = mlsdk::workloadlib::detail::tensorMetadata(constant);
        ASSERT_TRUE(metadata.scaledTensorConfig);
        EXPECT_EQ(metadata.scaledTensorConfig->blockShape, (std::vector<uint32_t>{block}));
        EXPECT_EQ(metadata.scaledTensorConfig->scaleFormat, TensorScaleFormat::E8M0);
        EXPECT_EQ(metadata.scaleShape, (std::vector<int64_t>{2, 64 / block}));
    }
}

TEST(VgfWorkload, PreservesUnresolvedScaledTensorDimensions) {
    for (const size_t unresolvedAxis : {0u, 1u}) {
        std::vector<int64_t> shape{2, 64};
        std::vector<int64_t> expectedScaleShape{2, 4};
        shape[unresolvedAxis] = -1;
        expectedScaleShape[unresolvedAxis] = -1;
        const auto data = writeVgf([&](Encoder &encoder) {
            const auto module = encoder.AddModule(ModuleType::GRAPH, "graph", "main", {});
            const auto input = encoder.AddInputResource(VK_DESCRIPTOR_TYPE_TENSOR_ARM,
                                                        VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, shape, {});
            encoder.AddScaledTensorConfig(input, {16}, ScaleFormat::E8M0);
            const auto binding = encoder.AddBindingSlot(0, input);
            const auto set = encoder.AddDescriptorSetInfo({binding}, 0);
            encoder.AddSegmentInfo(module, "graph", {set}, {binding}, {}, noGraphConstants);
        });
        const auto workload = Workload::fromVGF(asVgfBytes(data));
        const auto requirements = getResource(workload, 0).requirements();
        EXPECT_EQ(requirements.elementCount(), 0u);
        EXPECT_EQ(requirements.byteSize(), 0u);
        const auto scaleShape = requirements.asTensor().scaleShape();
        EXPECT_EQ(std::vector<int64_t>(scaleShape.begin(), scaleShape.end()), expectedScaleShape);
    }
}

#ifdef VK_ARM_tensors2
TEST(VgfWorkload, RejectsNon32ScaledGraphConstantBlock) {
    const std::array<uint8_t, 128> values{};
    const auto data = writeVgf([&](Encoder &encoder) {
        const auto module = encoder.AddModule(ModuleType::GRAPH, "graph", "main", {});
        const auto resource = encoder.AddConstantResource(VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM, {2, 64}, {});
        encoder.AddScaledTensorConfig(resource, {16}, ScaleFormat::E8M0);
        const auto constant = encoder.AddConstant(resource, values.data(), values.size());
        encoder.AddSegmentInfo(module, "graph", {}, {}, {}, std::vector<GraphConstantBindingRef>{{10000, constant}});
    });
    const auto workload = Workload::fromVGF(asVgfBytes(data));
    const auto &state = workloadImpl(workload);
    ASSERT_EQ(state.executables[0].constantBindings[0].graphConstantId, 10000u);
    ASSERT_EQ(state.executables[0].constantBindings[0].constantIndex, 0u);
    mlsdk::workloadlib::detail::DataGraphPipelineCreateStorage storage;
    EXPECT_THROW(mlsdk::workloadlib::detail::populateDataGraphConstants(storage, state.executables[0], workload),
                 std::runtime_error);
    EXPECT_TRUE(storage.constants.empty());
}

TEST(VgfWorkload, SubmitsAllScaledGraphConstantFormats) {
    const std::array<VkFormat, 6> formats{{
        VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E4M3_ARM,
        VK_FORMAT_R8_SFLOAT_FPENCODING_FLOAT8E5M2_ARM,
        VK_FORMAT_R8_SFLOAT_FPENCODING_MXINT8_ARM,
        VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT4E2M1_ARM,
        VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E2M3_ARM,
        VK_FORMAT_OCPMXFP_32_SFLOAT_BLOCK_FPENCODING_FLOAT6E3M2_ARM,
    }};
    for (const auto format : formats) {
        SCOPED_TRACE(format);
        const auto valueBytes =
            static_cast<size_t>(64U * vk::blockSize(vk::Format(format)) / vk::blockExtent(vk::Format(format))[0]);
        const std::vector<uint8_t> payload(valueBytes + 2);
        const auto data = writeVgf([&](Encoder &encoder) {
            const auto module = encoder.AddModule(ModuleType::GRAPH, "graph", "main", {});
            const auto resource = encoder.AddConstantResource(format, {2, 32}, {});
            encoder.AddScaledTensorConfig(resource, {32}, ScaleFormat::E8M0);
            const auto constant = encoder.AddConstant(resource, payload.data(), payload.size());
            encoder.AddSegmentInfo(module, "graph", {}, {}, {}, std::vector<GraphConstantBindingRef>{{0, constant}});
        });
        const auto workload = Workload::fromVGF(asVgfBytes(data));
        const auto &state = workloadImpl(workload);
        mlsdk::workloadlib::detail::DataGraphPipelineCreateStorage storage;
        ASSERT_NO_THROW(
            mlsdk::workloadlib::detail::populateDataGraphConstants(storage, state.executables[0], workload));
        ASSERT_EQ(storage.constants.size(), 1u);
        const auto *scaled = static_cast<const VkBlockScaledTensorDescriptionARM *>(storage.constants[0].pNext);
        ASSERT_NE(scaled, nullptr);
        ASSERT_EQ(scaled->planeCount, 2u);
        EXPECT_EQ(scaled->pPlaneDescriptions[0].format, format);
        EXPECT_EQ(scaled->pPlaneDescriptions[1].format, VK_FORMAT_R8_UFLOAT_FPENCODING_FLOAT8UNSIGNEDE8M0_ARM);
    }
}
#endif
