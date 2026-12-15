<!--
SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
SPDX-License-Identifier: Apache-2.0
-->

# Workload Library samples

Build the samples with the library, then run the executables without arguments:

- `mlworkloadlib_inspect_workload_metadata_sample`: inspect workload metadata.
- `mlworkloadlib_compute_sample`: execute a standalone compute workload.
- `mlworkloadlib_run_vgf_with_placeholder_module_sample`: bind a module to a VGF
  placeholder and execute it. Requires VGF support.
- `mlworkloadlib_record_compute_with_wrapped_context_sample`: wrap application-owned
  Vulkan® objects and record execution into an application command buffer.
- `mlworkloadlib_create_standalone_data_graph_sample`: construct data-graph metadata.

The execution samples share embedded SPIR-V™ in `add_buffers_spirv.hpp`. Its source
is `shaders/add_buffers.comp`; running or building the samples requires no shader
compiler.

To regenerate the shader words after editing the GLSL source, run from the
repository root:

```sh
glslangValidator -V --target-env vulkan1.1 -Os --vn addBuffersSpirv \
    -o /tmp/add_buffers_spirv.hpp samples/shaders/add_buffers.comp
```

Copy the generated initializer into `samples/add_buffers_spirv.hpp`, updating the
`std::array` size to match the word count. Preserve the header's licence notice
and namespace.
