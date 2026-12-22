/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "mlworkloadlib/array_view.hpp"
#include "mlworkloadlib/binding_set.hpp"
#include "mlworkloadlib/compiled_execution.hpp"
#include "mlworkloadlib/prepared_execution.hpp"
#include "mlworkloadlib/status.hpp"
#include "mlworkloadlib/workload.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace mlsdk::workloadlib {

/** @brief Device requirements for one intermediate alias peer, excluding its placement offset. */
struct AliasPeerMemoryRequirements {
    vk::MemoryRequirements memory;
    bool prefersDedicatedAllocation = false;
    bool requiresDedicatedAllocation = false;
};

/** @brief Non-owning information about one graph-session memory allocation. */
struct DataGraphSessionMemoryInfo {
    vk::DeviceMemory memory = nullptr;
    vk::DeviceSize size = 0;
    vk::DataGraphPipelineSessionBindPointARM bindPoint{};
    uint32_t objectIndex = 0;
    vk::MemoryPropertyFlags memoryProperties;
    bool neuralStatistics = false;
};

/** @brief Raw data returned for one graph-pipeline property. */
struct DataGraphPipelinePropertyData {
    vk::DataGraphPipelinePropertyARM property{};
    bool isText = false;
    std::vector<uint8_t> data;
};

/** @brief Per-executable pipeline creation options. */
struct ExecutableOptions {
    /** @brief Borrowed cache; nullptr explicitly disables the application cache. */
    const vk::raii::PipelineCache *pipelineCache = nullptr;
};

/** @brief Original creation feedback; check validity independently for pipeline and stages. */
struct PipelineCreationReport {
    vk::PipelineCreationFeedback pipelineFeedback;
    std::vector<vk::PipelineCreationFeedback> stageFeedbacks;
};

/*******************************************************************************
 * Data graph binary storage
 *******************************************************************************/

/** @brief Storage used after pipeline creation; bytes are caller-supplied in both modes. */
enum class DataGraphBinaryStorageMode {
    ImplementationManaged,
    ApplicationBacked,
};

/*******************************************************************************
 * Session
 *******************************************************************************/

/**
 * @brief Configured runtime state for a Workload on a Context.
 *
 * Context and Workload are borrowed and must outlive the Session.
 */
class Session final {
  public:
    /***************************************************************************
     * Creation and lifetime
     **************************************************************************/

    /** @brief Creates an unconfigured Session with its own compiled state. */
    Session(Context &context, const Workload &workload, SessionOptions options = {});

    /** @brief Creates an unconfigured Session sharing state with @p compiledExecution. */
    Session(Context &context, const Workload &workload, CompiledExecution &compiledExecution);

    /** @brief Releases session-specific objects and its reference to compiled state. */
    ~Session();

    Session(const Session &) = delete;
    Session &operator=(const Session &) = delete;
    Session(Session &&) = delete;
    Session &operator=(Session &&) = delete;

    /** @brief Returns the borrowed original Workload. */
    const Workload &workload() const;

    /***************************************************************************
     * Configuration
     **************************************************************************/

    /**
     * @brief Supplies or replaces code and an optional entry point before the first successful configuration.
     *
     * Both bindModule overloads and bindDataGraphBinary leave prior bindings unchanged on failure.
     * They return InvalidState once this Session or another Session sharing its CompiledExecution
     * has successfully configured. They return OutOfRange for invalid indices and InvalidArgument
     * for incompatible targets, conflicting inputs or malformed data.
     * Both bindModule overloads return Unsupported for source code without a compiler.
     */
    Status bindModule(ExecutableView executable, ModuleImplementation implementation);

    /** @brief Binds placeholder code and an optional entry point before the first successful configuration. */
    Status bindModule(PlaceholderModuleView placeholderModule, ModuleImplementation implementation);

    /**
     * @brief Replaces one executable's options before the first successful configuration.
     *
     * Without an override, SessionOptions::pipelineCache applies. A null override disables the application cache.
     * The cache object must remain at a stable address and its Vulkan cache must remain valid
     * until configuration finishes using it.
     */
    void setExecutableOptions(ExecutableView executable, ExecutableOptions options);

    /** @brief Copies the shared creation report, or returns nullopt before publication or when disabled. */
    std::optional<PipelineCreationReport> pipelineCreationReport(ExecutableView executable) const;

    /** @brief Replaces one executable's specialization map before the first successful configuration. */
    void setSpecializationInfo(ExecutableView executable, SpecializationInfo specialization);

    /** @brief Returns a copy of the pending or compiled specialization map, excluding shader defaults. */
    SpecializationInfo specializationInfo(ExecutableView executable) const;

    /** @brief Replaces a compute executable's push-constant layout before the first successful configuration. */
    void setPushConstantSize(ExecutableView executable, uint32_t size);

    /** @brief Returns the pending or compiled largest push-constant range end, or zero for no ranges. */
    uint32_t pushConstantSize(ExecutableView executable) const;

    /**
     * @brief Binds borrowed graph binary bytes before the first successful configuration.
     * Returns Unsupported when built without data graph binary support.
     */
    Status
    bindDataGraphBinary(ArrayView<const std::byte> binary,
                        DataGraphBinaryStorageMode storageMode = DataGraphBinaryStorageMode::ImplementationManaged,
                        ArrayView<const uint8_t> pipelineIdentifier = {}, uint32_t executableIndex = 0);

    /** @brief Chooses this Session's public tensor tiling before configure(). */
    void setTensorTiling(ResourceView resource, vk::TensorTilingARM tiling);

    /** @brief Chooses this Session's public image tiling before configure(). */
    void setImageTiling(ResourceView resource, vk::ImageTiling tiling);

    /** @brief Returns the tiling selected for a public tensor resource. */
    vk::TensorTilingARM tensorTiling(ResourceView resource) const;

    /** @brief Returns the tiling selected for a public image resource. */
    vk::ImageTiling imageTiling(ResourceView resource) const;

    /**
     * @brief Copies byte strides for a linear alias tensor peer before configure().
     *
     * Without an override, workload strides apply.
     */
    void setTensorStrides(AliasPeerView peer, std::vector<int64_t> strides);

    /**
     * @brief Configures this session and returns the result of the attempt.
     *
     * An optional diagnostic string is cleared on entry and may contain details
     * on failure. A failed attempt leaves the session unconfigured and retains
     * pending inputs for retry. Pipeline caches and caller callbacks may have
     * side effects. A second call after success returns InvalidState.
     */
    Status configure(std::string *diagnostic = nullptr);

    /**
     * @brief Queries a peer's memory and dedicated-allocation requirements after configure().
     *
     * Query every peer before allocating shared backing memory.
     */
    AliasPeerMemoryRequirements aliasPeerMemoryRequirements(AliasPeerView peer) const;

    /***************************************************************************
     * Graph diagnostics
     **************************************************************************/

    /** @brief Returns the properties advertised by one configured graph pipeline. */
    std::vector<vk::DataGraphPipelinePropertyARM> dataGraphPipelineProperties(uint32_t executableIndex) const;

    /** @brief Retrieves raw data for one advertised graph-pipeline property. */
    DataGraphPipelinePropertyData dataGraphPipelineProperty(uint32_t executableIndex,
                                                            vk::DataGraphPipelinePropertyARM property) const;

    /** @brief Returns the number of owned memory allocations for one graph session. */
    uint32_t dataGraphSessionMemoryCount(uint32_t executableIndex) const;

    /** @brief Returns a non-owning view of one graph-session memory allocation. */
    DataGraphSessionMemoryInfo dataGraphSessionMemory(uint32_t executableIndex, uint32_t memoryIndex) const;

    /***************************************************************************
     * Factories
     **************************************************************************/

    /** @brief Creates an empty BindingSet associated with this Session. */
    BindingSet createBindingSet();

    /** @brief Validates and snapshots bindings for execution. */
    PreparedExecution prepare(const BindingSet &bindings);

  private:
    // Implementation type
    struct Impl;

    // Friends
    friend class BindingSet;
    friend class PreparedExecution;

    // Implementation access
    Impl &sessionImpl() noexcept;
    const Impl &sessionImpl() const noexcept;
    Status validateExecutable(ExecutableView executable) const;
    uint32_t validatedExecutableIndex(ExecutableView executable) const;
    static void validateResourceAccess(const Impl &sessionState, const ResourceView &resource);
    static void validateResourceAccessForSet(const Impl &sessionState, const ResourceView &resource);

    // Stored state
    std::unique_ptr<Impl> impl_;
};

} // namespace mlsdk::workloadlib
