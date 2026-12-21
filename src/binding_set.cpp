/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "internal/binding_set_impl.hpp"
#include "internal/session_impl.hpp"
#include "internal/utils.hpp"

#include "mlworkloadlib/binding_set.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace mlsdk::workloadlib {

/*******************************************************************************
 * Lifetime
 *******************************************************************************/

BindingSet::BindingSet(Session &session) : impl_(std::make_unique<Impl>(session, session.sessionImpl().workload)) {}

BindingSet::~BindingSet() = default;

BindingSet::BindingSet(BindingSet &&) noexcept = default;

BindingSet &BindingSet::operator=(BindingSet &&) noexcept = default;

/*******************************************************************************
 * State access
 *******************************************************************************/

BindingSet::Impl *BindingSet::bindingSetImpl() noexcept { return impl_.get(); }

const BindingSet::Impl *BindingSet::bindingSetImpl() const noexcept { return impl_.get(); }

const Session &BindingSet::session() const noexcept { return impl_->session; }

const Workload &BindingSet::workload() const {
    if (!impl_) {
        throw std::runtime_error("Cannot access the Workload of an invalid BindingSet");
    }
    return impl_->workload;
}

/*******************************************************************************
 * Binding validation
 *******************************************************************************/

Status BindingSet::validateViewOwner(const Workload *owner) const {
    const auto *bindingSetState = bindingSetImpl();
    if (bindingSetState == nullptr) {
        return Status::InvalidState;
    }
    return owner == &bindingSetState->workload ? Status::Success : Status::InvalidArgument;
}

Status BindingSet::validateResourceIndex(const Workload *owner, uint32_t index) const {
    if (const auto status = validateViewOwner(owner); status != Status::Success) {
        return status;
    }
    return index < workloadImpl(bindingSetImpl()->workload).resources.size() ? Status::Success : Status::OutOfRange;
}

Status BindingSet::validateBindingResource(ResourceView resource, ResourceKind expectedKind) const {
    if (const auto status = validateResourceIndex(resource.workload_, resource.resourceIndex_);
        status != Status::Success) {
        return status;
    }
    const auto descriptorType =
        workloadImpl(bindingSetImpl()->workload).resources[resource.resourceIndex_].descriptorType;
    if (!descriptorType || detail::resourceKind(*descriptorType) != expectedKind) {
        return Status::InvalidArgument;
    }
    return Status::Success;
}

Status BindingSet::validateExecutable(ExecutableView executable) const {
    if (const auto status = validateViewOwner(executable.workload_); status != Status::Success) {
        return status;
    }
    const auto &states = bindingSetImpl()->session.sessionImpl().executableStates;
    return executable.index_ < states.size() ? Status::Success : Status::OutOfRange;
}

/*******************************************************************************
 * Resource binding
 *******************************************************************************/

Status BindingSet::bindTensor(ResourceView resource, TensorBindingInfo bindingInfo) {
    if (const auto status = validateBindingResource(resource, ResourceKind::Tensor); status != Status::Success) {
        return status;
    }
    if (bindingInfo.tensor == nullptr) {
        return Status::InvalidArgument;
    }
    bindingSetImpl()->tensorBindingsByResourceIndex[resource.resourceIndex_] = bindingInfo;
    return Status::Success;
}

Status BindingSet::bindBuffer(ResourceView resource, BufferBindingInfo bindingInfo) {
    if (const auto status = validateBindingResource(resource, ResourceKind::StorageBuffer); status != Status::Success) {
        return status;
    }
    if (bindingInfo.buffer == nullptr) {
        return Status::InvalidArgument;
    }
    bindingSetImpl()->bufferBindingsByResourceIndex[resource.resourceIndex_] = bindingInfo;
    return Status::Success;
}

Status BindingSet::bindImage(ResourceView resource, ImageBindingInfo bindingInfo) {
    if (const auto status = validateBindingResource(resource, ResourceKind::Image); status != Status::Success) {
        return status;
    }

    if (bindingInfo.image == nullptr || bindingInfo.imageView == nullptr) {
        return Status::InvalidArgument;
    }

    // Descriptor requirements
    const auto &reqsView = resource.requirements();
    const auto requirements = reqsView.asImage();
    if (requirements.requiresSamplerBinding() && bindingInfo.sampler == nullptr) {
        return Status::InvalidArgument;
    }
    if (!requirements.requiresSamplerBinding() && bindingInfo.sampler != nullptr) {
        return Status::InvalidArgument;
    }
    const auto range = bindingInfo.subresourceRange;
    constexpr auto maxUint32Value = std::numeric_limits<uint32_t>::max();
    if (!range.aspectMask || range.levelCount == 0 || range.layerCount == 0 ||
        range.levelCount == VK_REMAINING_MIP_LEVELS || range.layerCount == VK_REMAINING_ARRAY_LAYERS ||
        range.baseMipLevel > (maxUint32Value - range.levelCount) ||
        range.baseArrayLayer > (maxUint32Value - range.layerCount)) {
        return Status::InvalidArgument;
    }
    if (const auto status =
            detail::validateImageSubresourceAspects(reqsView.format(), reqsView.descriptorType(), range.aspectMask);
        status != Status::Success) {
        return status;
    }

    auto &bindingSetState = *bindingSetImpl();
    const auto &metadata =
        detail::imageMetadata(workloadImpl(bindingSetState.workload).resources.at(resource.resourceIndex_));
    if (metadata.opticalFlowRole && (range.levelCount != 1 || range.layerCount != 1)) {
        return Status::InvalidArgument;
    }

    bindingSetState.imageBindingsByResourceIndex[resource.resourceIndex_] = bindingInfo;
    return Status::Success;
}

Status BindingSet::setAliasPeerOffset(AliasPeerView peer, vk::DeviceSize byteOffset) {
    if (const auto status = validateResourceIndex(peer.workload_, peer.resourceIndex_); status != Status::Success) {
        return status;
    }
    auto &bindingSetState = *bindingSetImpl();
    const auto &resource = workloadImpl(bindingSetState.workload).resources[peer.resourceIndex_];
    if (resource.role != detail::Resource::Role::Intermediate || !resource.aliasGroupId.has_value()) {
        return Status::InvalidArgument;
    }
    bindingSetState.aliasPeerOffsetsByResourceIndex.insert_or_assign(peer.resourceIndex_, byteOffset);
    return Status::Success;
}

/*******************************************************************************
 * Executable binding
 *******************************************************************************/

Status BindingSet::setOpticalFlowDispatchInfo(ExecutableView executable, OpticalFlowDispatchInfo info) {
    if (const auto status = validateExecutable(executable); status != Status::Success) {
        return status;
    }
    auto &bindingSetState = *bindingSetImpl();
    const auto &flow = workloadImpl(bindingSetState.workload).executables.at(executable.index_).opticalFlow;
    if (!flow) {
        return Status::InvalidArgument;
    }
    constexpr auto knownBits =
        static_cast<uint32_t>(vk::FlagTraits<vk::DataGraphOpticalFlowExecuteFlagBitsARM>::allFlags);
    if ((static_cast<uint32_t>(info.flags) & ~knownBits) != 0) {
        return Status::InvalidArgument;
    }
    if (info.meanFlowL1NormHint > std::max(flow->width, flow->height)) {
        return Status::InvalidArgument;
    }
    bindingSetState.opticalFlowDispatchByExecutableIndex.insert_or_assign(executable.index_, info);
    return Status::Success;
}

Status BindingSet::bindPushConstants(ExecutableView executable, ArrayView<const std::byte> data) {
    if (const auto status = validateExecutable(executable); status != Status::Success) {
        return status;
    }
    auto &bindingSetState = *bindingSetImpl();
    if (!data.empty() && data.data() == nullptr) {
        return Status::InvalidArgument;
    }

    const auto &compiledExecutable =
        bindingSetState.session.sessionImpl().executableStates[executable.index_].compiledExecutable.get();
    const auto requiredSize = compiledExecutable.requiredPushConstantSize();
    if (data.size() > requiredSize || data.size() % 4 != 0) {
        return Status::InvalidArgument;
    }

    if (data.empty()) {
        // Keep an explicit empty entry: absence remains an error at prepare().
        bindingSetState.pushConstantsByExecutableIndex[executable.index_].clear();
        return Status::Success;
    }

    bindingSetState.pushConstantsByExecutableIndex[executable.index_].assign(data.begin(), data.end());
    return Status::Success;
}

std::vector<std::byte> BindingSet::pushConstants(ExecutableView executable) const {
    if (const auto status = validateExecutable(executable); status != Status::Success) {
        throw std::runtime_error(std::string(statusMessage(status)));
    }
    const auto &payloads = bindingSetImpl()->pushConstantsByExecutableIndex;
    const auto payload = payloads.find(executable.index_);
    return payload == payloads.end() ? std::vector<std::byte>{} : payload->second;
}

} // namespace mlsdk::workloadlib
