/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "binding_set_impl.hpp"
#include "session_impl.hpp"

#include "mlworkloadlib/prepared_execution.hpp"

#include <optional>
#include <vector>

namespace mlsdk::workloadlib {

/*******************************************************************************
 * Implementation state
 *******************************************************************************/

struct PreparedExecution::Impl {
    using DescriptorBinding = detail::DescriptorBinding;

    /***************************************************************************
     * Bound resource records
     **************************************************************************/

    struct BoundTensor;
    struct BoundBuffer;
    struct BoundImage;

    struct DescriptorSetState;
    struct ResourceUse;
    struct SynchronizationState;
    struct BarrierBatch;

    /***************************************************************************
     * Runtime resource storage
     **************************************************************************/

    struct RuntimeResourceStorage {
        // Adopt memory shared by an alias group.
        BoundMemoryInfo adoptMemory(vk::raii::DeviceMemory memory, vk::DeviceSize size);

        // Adopt resources backed by existing memory information.
        TensorBindingInfo adoptTensor(vk::raii::TensorARM tensor, BoundMemoryInfo memory = {});
        BufferBindingInfo adoptBuffer(vk::raii::Buffer buffer, BoundMemoryInfo memory = {});
        ImageBindingInfo adoptImage(vk::raii::Image image, BoundMemoryInfo memory = {});

        // Adopt resources together with private memory owned by this storage.
        TensorBindingInfo adoptTensor(vk::raii::TensorARM tensor, vk::raii::DeviceMemory memory, vk::DeviceSize size,
                                      BoundMemoryInfo bindingMemory = {});
        BufferBindingInfo adoptBuffer(vk::raii::Buffer buffer, vk::raii::DeviceMemory memory, vk::DeviceSize size,
                                      BoundMemoryInfo bindingMemory = {});
        ImageBindingInfo adoptImage(vk::raii::Image image, vk::raii::DeviceMemory memory, vk::DeviceSize size,
                                    BoundMemoryInfo bindingMemory = {});

      private:
        std::vector<vk::raii::DeviceMemory> memory_;
        std::vector<vk::raii::TensorARM> tensors_;
        std::vector<vk::raii::Buffer> buffers_;
        std::vector<vk::raii::Image> images_;
    };

    struct ExistingAliasGroupBindings;
    struct PendingAliasGroupAllocation;

    /***************************************************************************
     * Lifetime
     **************************************************************************/

    Impl(Session &sessionIn, const BindingSet &bindingsIn);

    /***************************************************************************
     * Binding setup
     **************************************************************************/

    void addBindingSetResources(const BindingSet::Impl &bindingState);
    void validateCallerOwnedTensor(uint32_t resourceIndex, vk::TensorARM tensor) const;
    void addBoundTensor(TensorBindingInfo tensorBindingInfo, DescriptorBinding descBinding);
    void addBoundBuffer(BufferBindingInfo bufferBindingInfo, DescriptorBinding descBinding);
    void addBoundImage(ImageBindingInfo imageBindingInfo, DescriptorBinding descBinding);
    void addBoundPushConstants(const BindingSet::Impl &bindingState);

    /***************************************************************************
     * Runtime resource allocation
     **************************************************************************/

    void resolveUnaliasedIntermediateAllocations(const std::vector<DescriptorBinding> &descBindings);
    void resolveAliasGroups(const std::map<uint32_t, std::vector<DescriptorBinding>> &aliasGroups,
                            const std::map<uint32_t, vk::DeviceSize> &aliasPeerOffsets);

    // Resolve unaliased intermediates.
    void resolveUnaliasedIntermediateTensor(const DescriptorBinding &descBinding);
    void resolveUnaliasedIntermediateBuffer(const DescriptorBinding &descBinding);
    void resolveUnaliasedIntermediateImage(const DescriptorBinding &descBinding);

    // Resolve alias groups.
    ExistingAliasGroupBindings findExistingAliasGroupBindings(uint32_t aliasGroupId, bool createsPeers) const;
    void resolveAliasGroupBinding(const DescriptorBinding &descBinding,
                                  const ExistingAliasGroupBindings &existingBindings,
                                  PendingAliasGroupAllocation &pendingAllocation,
                                  const std::map<uint32_t, vk::DeviceSize> &aliasPeerOffsets);
    void addExistingAliasBinding(const DescriptorBinding &descBinding, vk::DescriptorType descriptorType,
                                 const ExistingAliasGroupBindings &existingBindings);
    vk::raii::DeviceMemory allocateAliasGroupMemory(const PendingAliasGroupAllocation &pendingAllocation) const;
    void bindAliasGroupMemory(PendingAliasGroupAllocation &pendingAllocation, BoundMemoryInfo aliasMemory) const;
    void adoptAliasGroupResources(PendingAliasGroupAllocation &pendingAllocation, BoundMemoryInfo aliasMemory);

    /***************************************************************************
     * Descriptor setup
     **************************************************************************/

    void createDescriptorSets();
    void writeDescriptors() const;

    /***************************************************************************
     * Barrier recording
     **************************************************************************/

    void buildExecutionBarriers();
    SynchronizationState buildSynchronizationState() const;

    /***************************************************************************
     * Recording and submission
     **************************************************************************/

    void record(vk::CommandBuffer commandBuffer, const RecordOptions &options = {});
    void run();

    /***************************************************************************
     * Stored state
     **************************************************************************/

    Session::Impl &sessionImpl;
    std::map<uint32_t, OpticalFlowDispatchInfo> opticalFlowDispatchByExecutableIndex;
    std::map<uint32_t, std::vector<std::byte>> pushConstantsByExecutableIndex;
    RuntimeResourceStorage runtimeResources;

    std::vector<BoundTensor> boundTensors;
    std::vector<BoundBuffer> boundBuffers;
    std::vector<BoundImage> boundImages;

    std::vector<DescriptorSetState> descriptorSetStates;

    std::vector<BarrierBatch> executableBarriers;
};

} // namespace mlsdk::workloadlib
