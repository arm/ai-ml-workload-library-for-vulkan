# ML Workload Library for Vulkan®

The Workload Library provides an **experimental** C++ API for constructing executable
ML workloads for Vulkan® and running them through a common resource-binding
and execution model.

## Public API

Include the installed public headers that your application requires:

```cpp
#include <mlworkloadlib/workload.hpp>
#include <mlworkloadlib/context.hpp>
#include <mlworkloadlib/session.hpp>
```

The API exposes:

- `mlsdk::workloadlib::Workload`
- `mlsdk::workloadlib::Context`
- `mlsdk::workloadlib::Session`
- `mlsdk::workloadlib::BindingSet`
- `mlsdk::workloadlib::PreparedExecution`

You can create the following workloads:

- VGF-backed workloads with `Workload::fromVGF(...)`
- Standalone compute shader workloads with `Workload::fromComputeShader(...)`
- Standalone Vulkan® data graph workloads with `Workload::fromDataGraph(...)`

Use `Context::wrap(...)` to provide application-owned Vulkan® objects, or
use `Context::create()` to create a runtime-owned Vulkan® context.

## Building the ML Workload Library for Vulkan® from source

The build system must have:

- C/C++ 17 compiler: GCC or Clang on Linux, Clang on Darwin, or MSVC on
  Windows®.
- CMake 3.31 or later.
- Ninja 1.11 or later.
- Python 3.11 or later and `uv` 0.13.4. Python tooling dependencies are
  declared in `pyproject.toml` and locked in `uv.lock`.
- Doxygen 1.9.1 or later. (When building documentation)

To create an archive containing the build artifacts, pass the `--package-type`
option with an archive type such as `zip` or `tgz`. Use `--package-dir` to
choose where the archive is written; by default, packages are written to the
build directory.

For more command line options, see the help output:

```bash
python3 scripts/build.py --help
```

## Unit test dependencies

Building unit tests (`ML_WORKLOAD_LIB_BUILD_TESTS=ON`) requires both GoogleTest
and GoogleMock. Set `GTEST_PATH` to the googletest source tree with
`BUILD_GMOCK=ON`, or install both libraries for discovery through
`find_package(GTest)`.

## Build-tree usage

Enable the library when configuring the standalone project:

```sh
cmake -S . -B build
```

Link one of the build-tree targets:

```cmake
target_link_libraries(my_target PRIVATE mlworkloadlib)
```

Alternatively, link a namespaced target in the same build:

```cmake
target_link_libraries(my_target PRIVATE MLWorkloadLibraryForVulkan::mlworkloadlib)
```

## Installed package usage

When the ML Workload Library for Vulkan® is installed, the package exports `mlworkloadlib` through the
`MLWorkloadLibraryForVulkan` package. Downstream consumers must use
`MLWorkloadLibraryForVulkan::mlworkloadlib`.

```cmake
find_package(MLWorkloadLibraryForVulkan CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE MLWorkloadLibraryForVulkan::mlworkloadlib)
```

The package target requires the `VGF` and `VulkanHeaders` packages to be
discoverable at configure time.

## Optional VGF support

VGF workload support is enabled by default. Disable it when the library is only
needed for programmatically constructed workloads:

```sh
python3 scripts/build.py --disable-vgf-support
```

For direct CMake configuration, set `ML_WORKLOAD_LIB_ENABLE_VGF_SUPPORT=OFF`.
Such builds do not locate or link VGF Lib. Calls to `Workload::fromVGF(...)`
throw an exception indicating that VGF support is unavailable.

## Optional source module support

The base library supports SPIR-V™ modules. You can choose to enable GLSL and
HLSL source compilation when you build the library:

```sh
python3 scripts/build.py --enable-glsl-support
python3 scripts/build.py --enable-hlsl-support
```

Use `--glslang-path` or `--dxc-path` when the dependency is not in the default
location. For direct CMake configuration, use
`ML_WORKLOAD_LIB_ENABLE_GLSL_SUPPORT` with `GLSLANG_PATH`, or
`ML_WORKLOAD_LIB_ENABLE_HLSL_SUPPORT` with `DXC_PATH`.

Applications can supply a compiler through `SessionOptions::sourceCompiler`
using `<mlworkloadlib/source_compiler.hpp>`. The callback receives borrowed source,
language (`codeKind`), entry point, name, build options and include directories,
and returns `Status` with owned SPIR-V™ words and optional diagnostics. It runs
synchronously during session configuration. One callback can dispatch requests
to GLSL and HLSL compilers within the same session, returning `Unsupported` for
languages it cannot handle.

Keep the callback and its context alive while sessions can compile, and
synchronize context shared between sessions. Callbacks must not propagate
exceptions. Failed compilation diagnostics are included in the configuration
exception; successful diagnostics are reserved for future logging. Sessions
reusing compiled pipelines do not invoke the compiler again.

## Documentation

To build only the documentation without configuring or compiling Workload Library,
use a separate CMake build directory. This requires CMake 3.31 or later,
Ninja, Doxygen 1.9.1 or later, and the locked Python tooling. Documentation
uses committed SVG diagrams.

Run these commands from the component root:

```sh
uv sync --locked --no-install-project --no-default-groups --group tooling
uv run --no-sync cmake -S docs -B build-docs -G Ninja
cmake --build build-docs
```

The generated documentation is available at `build-docs/docs/out/index.html`.
Choose another documentation build directory with `-B` and use the same directory
in the build command. Documentation inputs are staged under that directory's
`docs/in`, `docs/generated`, and `docs/sources`; Doxygen XML is written to
`docs/doxygen/xml`.

Use separate build directories for native and standalone documentation projects;
their CMake caches cannot be shared. The native build wrapper no longer builds
documentation; `mlworkloadlib_doc` remains a target in the standalone project.

## Code coverage

Sync the locked Python tooling dependencies, then run the unit tests on Linux
with GCC coverage instrumentation:

```sh
uv sync --locked --no-install-project --no-default-groups --group test --group tooling
uv run --no-sync python scripts/build.py --coverage --build-dir build-coverage
```

The coverage command writes a detailed HTML report to
`build-coverage/coverage/index.html` and a machine-readable JSON summary to
`build-coverage/coverage/summary.json`. Coverage is collected for the library
sources and public headers; tests and bundled dependencies are excluded from
the report.

## Consumption model

- `mlworkloadlib` is install-tree consumable today via `find_package(MLWorkloadLibraryForVulkan)`.
- `mlworkloadlib` depends on external packages (`VGF`, `VulkanHeaders`), and those
  dependencies are resolved via the standalone package config.

## License

The ML Workload Library for Vulkan® is distributed under the software licenses in
the `LICENSES` directory.

## Trademark notice

Arm® is a registered trademark of Arm Limited (or its subsidiaries) in the US
and/or elsewhere.

Khronos® and Vulkan® are registered trademarks, and SPIR-V™ is a trademark of
[The Khronos Group Inc.](https://www.khronos.org/legal/trademarks/).
