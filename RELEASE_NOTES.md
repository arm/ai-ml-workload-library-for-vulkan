# ML Workload Library for Vulkan® — Release Notes

---

## Unreleased

### Bug Fixes

- Fixed VGF graph constant bindings to preserve graph constant IDs separately
  from constant-table indices when creating Vulkan® data-graph pipelines.
- Infer VGF tensor usage from segment accesses so compute-only workloads do not
  unnecessarily require the data-graph extension.
- Accept unaligned VGF metadata and scalar tensor resources while preserving
  scalar graph constant dimensions.
- Stop GLSL compilation when compiler process initialization fails and finalize
  the process only after successful initialization.

### Breaking API Changes

- Changed memory-based `Workload::fromVGF()` to take
  `ArrayView<const std::byte>` instead of a pointer and byte count.
- Replaced workload-wide `BindingSet::bindPushConstants(data, size)` with
  `bindPushConstants(executable, ArrayView<const std::byte>)`.
- Changed rank-3 VGF image shapes from width/height/depth to HWC.
- Changed `SpecializationInfo::data` and
  `DataGraphPipelineMetadataView::specializationData()` to use `std::byte`.

### Build, Packaging & Dependencies

- Prefer dependency Vulkan® headers over installed headers on AppleClang so
  draft tensor support is compiled into Darwin builds. Follow the existing
  SPIR-V™ Tools pattern for include ordering while retaining system-header
  warning suppression, including when a dependency already created the target.
- **Breaking build change.** Source builds now require CMake 3.31 or later
  and Ninja 1.11 or later. Standalone documentation builds also require
  CMake 3.31 or later.
- Adopted the checked VGF `MemoryMap` API for file-backed imports while retaining
  the existing public workload factory and error behavior.
- Aligned HLSL builds with the SPIR-V™ Tools checkout selected by `SPIRV_TOOLS_PATH`.
- Aligned CMake Python discovery with the interpreter running `scripts/build.py`
  to prevent build and test Python version mismatches.
- Locked development tooling with `uv.lock` in place of the tooling
  requirements file.
- Added GCC code coverage reporting for native Linux unit-test builds.
- Added explicit source and staged wheel modes so release wheels reuse validated
  native install trees without rebuilding them or modifying package sources.
- Fixed HLSL backend linking on Darwin by omitting unsupported GNU archive group
  linker options.
- Raised the minimum supported Python version from 3.10 to 3.11.

### Resource Binding and Execution

- Added optical flow dispatch support though `VK_ARM_data_graph_optical_flow`.
- Added experimental support for inspecting block shape, symbolic E8M0 scale
  format, and derived scale shape in standalone and VGF tensor requirements, including
  graph constants. Each scaled tensor retains one logical binding.
- Added experimental submission of MXFP/E8M0 graph constants with 32-value
  blocks through `VK_ARM_tensors2`.
- Added runtime-owned allocation of value and scale planes for block-scaled
  tensors, including unaliased intermediates. `TensorAllocation::planeMemory()`
  exposes each plane's memory, while `memory()` rejects scaled tensors. Scaled
  alias groups are rejected.
- Added experimental support for preparing caller-owned block-scaled tensors
  whose value and scale planes are already bound.
- Added session-wide compilation policy and shared per-executable pipeline creation reports.
- Added executable pipeline cache overrides through `Session::setExecutableOptions()`,
  including explicit disabling of the session default cache.
- Fixed preparation of repeated bindings to the same external image and
  subresource range without requiring an alias group, while retaining checks
  for conflicting layouts and alias groups.
- Fixed preparation of executables that require no descriptor sets.
- Added compute executable push-constant layout overrides through
  `Session::setPushConstantSize()` and effective size inspection through
  `Session::pushConstantSize()`, including layouts absent from a VGF.
- Added executable-specific specialization overrides and effective inspection
  through `Session::setSpecializationInfo()` and `Session::specializationInfo()`.
- Added `Session::bindModule(ExecutableView, ModuleImplementation)` to supply or
  replace code independently for each executable.
- Added optional replacement entry points through `ModuleImplementation::entryPoint`
  for executable and placeholder module bindings.
- Added original workload access through `Session::workload()` and
  `BindingSet::workload()`, and original specialization and push-constant size
  inspection through `ExecutableView`.
- Push-constant payloads are copied per executable, allowing different sizes and
  values within a workload. `BindingSet::pushConstants(executable)` returns a
  copy, and `prepare()` captures all payloads for that execution.
  `BindingSet::bindPushConstants()` accepts partial payloads and explicit empty
  updates, preserving untouched compatible state in caller-owned Vulkan® command
  buffers.
- Added optional `CompiledExecution` for sharing compiled pipelines and layouts
  across sessions for the same context and workload, while retaining separate
  per-session state.
- Added execution instrumentation and graph diagnostics for caller-owned
  per-executable profiling, pipeline robustness, neural statistics, graph
  properties, and session-memory inspection.
- Placeholder modules can be rebound before shared pipelines are compiled, but
  cannot be bound after compilation.
- Runtime-owned contexts can select compute, data-graph shader-module, and
  tensor requirements while retaining the existing defaults.
- Added per-session tensor and image tiling selection, with validation and
  alias-group-aware defaults for library- and caller-owned resources.
- Allowed compatible external image view ranges to be selected at binding time.
- Added experimental standalone data-graph binary pipeline creation from
  caller-provided bytes, with both storage modes and an optional opaque
  pipeline selector.
- Added experimental per-segment use of external data-graph binaries in VGF
  workloads, including an optional `ExternalDataGraphBinary` graph-module
  marker; other graph and compute executables keep their modules.
- Support session-selected tensor strides and per-binding offsets for alias peers
  sharing external memory, with range, alignment, and memory-requirement checks
  before binding.
- Expanded supported formats with corresponding resource metadata size calculations
- Reject negative resource strides and tensor or storage-buffer byte-size
  overflow during VGF workload import.

## Version 0.11.0 – *Initial Public Release*

## Purpose

The ML Workload Library for Vulkan® provides an embeddable C++17 API for
constructing, inspecting, and executing Vulkan® ML workloads. Applications can
retain ownership of their Vulkan® objects and bound resources, or use
library-owned Vulkan® contexts and resource allocations, while the library
manages the workload's execution state.

## Features

### Workloads and Modules

- Load VGF workloads from files or caller-owned memory, including composed
  compute and Vulkan® data-graph execution sequences.
- Construct standalone compute-shader and Vulkan® data-graph workloads.
- Use embedded SPIR-V™ modules, optionally compile GLSL or HLSL source modules,
  and supply implementations for placeholder modules before configuration.
- Inspect workload resources, executables, modules, bindings, dispatches, and
  data-graph metadata through non-owning C++ views.

### Resource Binding and Execution

- Wrap caller-owned Vulkan® RAII instance, physical device, device, queue, and
  queue-family state in a non-owning context, or create a runtime-owned context
  with additional device extension and feature requirements.
- Allocate workload-compatible tensors, storage buffers, images, and backing
  memory as runtime-owned RAII objects.
- Configure reusable sessions and bind caller-owned or runtime-owned tensors,
  storage buffers, images, and their memory where required.
- Optionally provide an image's current layout when binding it so prepared
  execution can transition it to the layout required by the workload.
- Prepare immutable binding snapshots, then either run them with library-managed
  command state or record them into a caller-owned command buffer.
- Validate configuration order, workload compatibility, required bindings,
  module code, resource metadata, and dispatch dimensions.

### Build and Integration

- Add package options for installed-binary and source-tree TGZ or ZIP archives,
  and for a Python wheel and source distribution containing the native install
  tree.
- Optionally build the ML Workload Library for Vulkan® as a shared library with
  `ML_WORKLOAD_LIB_BUILD_SHARED` for ABI and API compatibility analysis.
- Build C++ samples for inspecting and running VGF workloads, constructing a
  standalone data-graph workload, running a standalone GLSL compute workload,
  binding placeholder modules, and wrapping application-owned Vulkan® context
  objects.

## Supported Platforms

The following platform combinations are supported:

- Linux - AArch64 and x86-64
- Windows® - x86-64
- Darwin - AArch64 (experimental)
- Android™ - AArch64 (experimental)
