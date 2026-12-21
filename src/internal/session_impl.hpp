/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "compiled_execution_impl.hpp"
#include "context_impl.hpp"
#include "workload_impl.hpp"

#include "mlworkloadlib/array_view.hpp"
#include "mlworkloadlib/session.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <vector>

namespace mlsdk::workloadlib::detail {

struct DataGraphBinaryInput {
    ArrayView<const std::byte> bytes;
    DataGraphBinaryStorageMode storageMode = DataGraphBinaryStorageMode::ImplementationManaged;
    std::vector<uint8_t> identifier;
};

} // namespace mlsdk::workloadlib::detail

namespace mlsdk::workloadlib {

/*******************************************************************************
 * Implementation state
 *******************************************************************************/

struct Session::Impl {
    using DataGraphBinaryInput = detail::DataGraphBinaryInput;
    using Module = detail::Module;

    /***************************************************************************
     * Executable state
     **************************************************************************/

    struct ExecutableState {
        explicit ExecutableState(const detail::CompiledExecutable &compiledExecutableIn)
            : compiledExecutable(compiledExecutableIn) {}

        std::reference_wrapper<const detail::CompiledExecutable> compiledExecutable;

        // Members are destroyed in reverse declaration order. Keep sessionMemory before
        // graphSession so a graph session is destroyed before its bound memory.
        std::vector<vk::raii::DeviceMemory> sessionMemory;
        vk::raii::DataGraphPipelineSessionARM graphSession{nullptr};
        std::vector<DataGraphSessionMemoryInfo> sessionMemoryInfo;
    };

    /***************************************************************************
     * Lifetime
     **************************************************************************/

    Impl(Context &contextIn, const Workload &workloadIn, SessionOptions optionsIn);
    Impl(Context &contextIn, const Workload &workloadIn, CompiledExecution &compiledExecutionIn);

  private:
    /***************************************************************************
     * Configuration
     **************************************************************************/

    Status createPipeline(detail::CompiledExecutable &compiledExecutable, uint32_t executableIndex,
                          std::string *diagnostic) const;
    ExecutableState configureExecutableState(const detail::CompiledExecutable &compiledExecutable,
                                             uint32_t executableIndex) const;
    const ExecutableState &graphExecutableState(uint32_t executableIndex) const;
    Status compileOrReuseExecutables(std::optional<detail::CompiledState> &newState, std::string *diagnostic) const;

  public:
    bool compilationInputsMutable() const;
    void validateCompilationInputsMutable() const;
    void validatePendingCompilationInputs() const;
    const SpecializationInfo &specializationForCompilation(uint32_t executableIndex) const;
    std::vector<vk::PushConstantRange> pushConstantRangesForCompilation(uint32_t executableIndex) const;
    void selectTiling(uint32_t resourceIndex, detail::ResourceTiling tiling);
    Status configure(std::string *diagnostic);
    std::vector<vk::DataGraphPipelinePropertyARM> dataGraphPipelineProperties(uint32_t executableIndex) const;
    DataGraphPipelinePropertyData dataGraphPipelineProperty(uint32_t executableIndex,
                                                            vk::DataGraphPipelinePropertyARM property) const;
    uint32_t dataGraphSessionMemoryCount(uint32_t executableIndex) const;
    DataGraphSessionMemoryInfo dataGraphSessionMemory(uint32_t executableIndex, uint32_t memoryIndex) const;
    const std::vector<int64_t> &tensorStrides(uint32_t resourceIndex) const;

    /***************************************************************************
     * Stored state
     **************************************************************************/

    const Workload &workload;
    ContextView contextView;

    // Keep compiled pipelines alive until after executableStates are destroyed.
    std::shared_ptr<CompiledExecution::Impl> compiledExecutionState;
    std::vector<detail::ResourceTiling> resourceTilings;

    std::map<uint32_t, Module> moduleImplementations;
    std::map<uint32_t, Module> executableModuleImplementations;
    std::map<uint32_t, ExecutableOptions> executableOptions;
    std::map<uint32_t, SpecializationInfo> specializationOverrides;
    std::map<uint32_t, uint32_t> pushConstantSizeOverrides;
    std::map<uint32_t, DataGraphBinaryInput> dataGraphBinaryInputs;
    std::map<uint32_t, std::vector<int64_t>> tensorStrideOverrides;

    std::vector<ExecutableState> executableStates;

    vk::raii::CommandPool commandPool{nullptr};
    vk::raii::CommandBuffer commandBuffer{nullptr};
    vk::raii::Fence fence{nullptr};

    bool configured = false;
};

} // namespace mlsdk::workloadlib
