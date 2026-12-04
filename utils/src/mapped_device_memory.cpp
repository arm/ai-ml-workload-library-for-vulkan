/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mlworkloadlib_utils/mapped_device_memory.hpp"

#include <stdexcept>

namespace mlsdk::workloadlib::utils {

MappedDeviceMemory::MappedDeviceMemory(const vk::raii::Device &device, BoundMemoryInfo memory)
    : device_(device), memory_(memory) {
    if (memory_.memory == nullptr) {
        throw std::runtime_error("Cannot map a null memory allocation");
    }
    const auto result =
        (*device_).mapMemory(memory_.memory, memory_.offset, memory_.size, {}, &data_, *device_.getDispatcher());
    if (result != vk::Result::eSuccess) {
        throw std::runtime_error("vkMapMemory failed");
    }
}

MappedDeviceMemory::~MappedDeviceMemory() { (*device_).unmapMemory(memory_.memory, *device_.getDispatcher()); }

} // namespace mlsdk::workloadlib::utils
