# Contributor Guide

The ML Workload Library for Vulkan® project is open for external contributors
and welcomes contributions. The ML Workload Library for Vulkan® is licensed under
the Apache-2.0 and all accepted contributions must have the same license.

## Developer Certificate of Origin (DCO)

Before the ML Workload Library for Vulkan® project accepts your contribution,
you need to certify its origin and give us your permission. To manage this
process we use Developer Certificate of Origin (DCO) V1.1
(<https://developercertificate.org/>).

To indicate that you agree to the the terms of the DCO, you "sign off" your
contribution by adding a line with your name and e-mail address to every git
commit message:

Signed-off-by: John Doe <john.doe@example.org>

You must use your real name, no pseudonyms or anonymous contributions are
accepted.

## C++ Coding Style

Changes to the ML Workload Library for Vulkan® should follow the
[CppCoreGuidelines](https://github.com/isocpp/CppCoreGuidelines/blob/master/CppCoreGuidelines.md)

Use clang-format and cppcheck to check your changes. They can be installed by
running:

```bash
apt-get install -y clang-format cppcheck
```

Configuration files for clang-format, clang-tidy, and cmakelint are present in
the root folder of the project.

Tests use a focused check set in `tests/.clang-tidy`, inheriting the shared
warning policy and check options.

Use member functions from the C++ bindings for Vulkan®. Prefer `vk::raii` members
for owned objects; for borrowed `vk::` handles, pass the owning object's
dispatcher explicitly. Preserve function-availability checks where required.
Use the pointer/output-parameter overloads when explicit result handling or
adopting returned handles before checking errors is necessary. Direct access
to dispatcher function pointers is appropriate for availability checks and
test hooks; document any other exception.

Use `Result<T>` for factories and queries that can report recoverable errors.
Use `Status` for fallible operations that return no value. Return values
directly for operations that cannot fail.

## Python Coding Style

[Black](https://github.com/psf/black) is the code style to use for Python code.

## Run pre-commit tests

Pre-commit tests can be run using the `pre-commit` hooks.

You can install the precommit hooks using the following command:

```bash
pre-commit install
```

The pre-commit tests will be run on each commit. You can run them manually as
follows:

```bash
pre-commit run --all-files --hook-stage commit
pre-commit run --all-files --hook-stage push
```

or run specific pre-commit hook as follow

```bash
pre-commit run <hook_id>
```

## Diagram authoring

Documentation uses committed SVG assets. For Mermaid diagrams, keep the `.mmd`
source beside the matching `.svg` file in `docs/source/assets/diagrams/`.
Edit the Mermaid source and regenerate its SVG manually with external rendering
tools, then commit both files together. Review the result at the documentation's
reading width and preserve useful captions, alternative text and prose in the
RST page. SVG diagrams can also be edited directly.

Set each SVG figure to its intrinsic width, unless an existing intentional width
is needed, so clicking the figure opens the full-size asset.

Documentation builds and CI consume the SVGs without generating or checking
rendered diagrams; they need no Mermaid, Node/npm or browser installation.
