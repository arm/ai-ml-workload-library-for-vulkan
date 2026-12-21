/*
 * SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "mlworkloadlib/context.hpp"
#include "mlworkloadlib/source_compiler.hpp"
#include "mlworkloadlib/workload.hpp"

#include <vulkan/vulkan_raii.hpp>

#include <memory>
#include <optional>

namespace mlsdk::workloadlib {

/** @brief Typed robustness state chained into compute pipeline creation. */
struct PipelineRobustnessOptions {
    using BufferBehavior = vk::PipelineRobustnessBufferBehavior;
    using ImageBehavior = vk::PipelineRobustnessImageBehavior;

    BufferBehavior storageBuffers = BufferBehavior::eDeviceDefault;
    BufferBehavior uniformBuffers = BufferBehavior::eDeviceDefault;
    BufferBehavior vertexInputs = BufferBehavior::eDeviceDefault;
    ImageBehavior images = ImageBehavior::eDeviceDefault;
};

/** @brief Neural-statistics state used for graph pipeline and session creation. */
struct NeuralStatisticsOptions {
    vk::NeuralAcceleratorStatisticsModeARM mode = vk::NeuralAcceleratorStatisticsModeARM::eStatistics1;
};

/*******************************************************************************
 * Session options
 *******************************************************************************/

/** @brief Pipeline compilation and graph-session configuration options. */
struct SessionOptions {
    /** @brief Borrowed pipeline cache; keep valid through the first successful Session::configure(). */
    const vk::raii::PipelineCache *pipelineCache = nullptr;

    /** @brief Optional compute-pipeline robustness state. */
    std::optional<PipelineRobustnessOptions> pipelineRobustness;

    /** @brief Enables graph-pipeline neural statistics using the selected session mode. */
    std::optional<NeuralStatisticsOptions> neuralStatistics;

    /**
     * @brief Required properties for all graph-session memory allocations.
     *
     * When unset, regular allocations require device-local memory and neural
     * statistics allocations require host-visible, host-coherent memory.
     */
    std::optional<vk::MemoryPropertyFlags> requiredSessionMemoryProperties;

    /** @brief Prevents pipeline compilation; requires pipelineCreationCacheControl support and enablement. */
    bool failOnCompileRequired = false;

    /** @brief Collects shared reports for the original pipeline creations. */
    bool collectPipelineCreationFeedback = false;

    /** @brief Optional compiler for source modules; inspect request.codeKind to select the language. */
    SourceCompiler sourceCompiler;

    /** @brief Requires host-visible, host-coherent graph-session memory. */
    void requireHostVisibleSessionMemory() noexcept {
        requiredSessionMemoryProperties =
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
    }
};

/*******************************************************************************
 * Compiled execution
 *******************************************************************************/

class Session;

/**
 * @brief Compiled state shared by Sessions for one Context and Workload.
 *
 * A Session builds it during configure(); later Sessions reuse it. Context and
 * Workload must outlive this object and Sessions using its state. Sessions keep
 * the compiled state alive if this object is moved or destroyed. The first
 * successful Session::configure() publishes the shared pipelines and fixes
 * their inputs. Later Sessions reuse the pipelines without rebinding those inputs.
 * Creating or configuring Sessions and changing their tiling selections while
 * sharing this state must be serialized. Graph tensor tiling and the tiling of
 * its alias peers are fixed at publication. Other tiling choices remain
 * local to each Session. Graph tensor strides must also match the compiled values.
 */
class CompiledExecution final {
  public:
    /***************************************************************************
     * Creation and lifetime
     **************************************************************************/

    /** @brief Creates empty compiled state for a Workload on one Context. */
    CompiledExecution(Context &context, const Workload &workload, SessionOptions options = {});

    /** @brief Releases this object's reference to compiled state. */
    ~CompiledExecution();

    CompiledExecution(const CompiledExecution &) = delete;
    CompiledExecution &operator=(const CompiledExecution &) = delete;

    /** @brief Moves a compiled-state handle from another object. */
    CompiledExecution(CompiledExecution &&) noexcept;

    /** @brief Replaces this object's compiled-state handle. */
    CompiledExecution &operator=(CompiledExecution &&) noexcept;

  private:
    // Implementation type
    struct Impl;

    // Friends
    friend class Session;

    // Implementation access
    std::shared_ptr<Impl> compiledExecutionImpl() const;

    // Stored state
    std::shared_ptr<Impl> impl_;
};

} // namespace mlsdk::workloadlib
