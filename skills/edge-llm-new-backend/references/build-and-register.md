<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Building and adding a backend

## CMake

In `cpp/backends/CMakeLists.txt`, next to the template's option:

```cmake
option(EDGELLM_BACKEND_<NAME> "Build the <name> backend" OFF)
if(EDGELLM_BACKEND_<NAME>)
  add_subdirectory(<name>)
endif()
```

In `cpp/backends/<name>/CMakeLists.txt`:

```cmake
edgellm_add_backend(<name> <name>Backend.cpp)
find_package(<platform> REQUIRED CONFIG)
edgellm_backend_link_libraries(<name> <platform>::<target>)
```

`edgellm_add_backend` compiles your sources without TensorRT on the include
path and folds them into `edgellmCore`. `edgellm_backend_link_libraries`
links the platform into every executable; its include directories reach
only your sources. Pass the platform's location on the configure line
(`-D<platform>_DIR=...`), not by editing other CMake files.

## Table entry

In `cpp/backends/builtinBackends.cpp`:

```cpp
#if EDGELLM_BACKEND_<NAME>
#include "backends/<name>/<name>Backend.h"
#endif
...
    static std::map<std::string, Backend> table{
        ...
#if EDGELLM_BACKEND_<NAME>
        {<name>_backend::kName, {&<name>_backend::create}},
#endif
    };
```

`kName` is the string `backend.json` names. Name the namespace
`backends::<name>_backend`, since the platform often owns `<name>`, and fix
the copied `#include "backends/template/..."` lines.

## Build

```bash
cmake -S . -B build -DTRT_PACKAGE_DIR="$TRT_PACKAGE_DIR" -DEDGELLM_BACKEND_<NAME>=ON [-D<platform>_DIR=...]
cmake --build build --target llm_inference -j
```

The rest of EdgeLLM still needs TensorRT to build. If the link fails with an
undefined `__fatbinwrap_...`, the CUDA device link is stale: delete
`build/CMakeFiles/edgellmApplicationSupport.dir/cmake_device_link.o` and
build again.
