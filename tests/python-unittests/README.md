<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Python unit tests

Place tests under the component they exercise. For tests focused on one source
file, mirror its repository path and prefix its filename with `test_`. For
behavior spanning multiple source files, group tests under the common component
and name the test file after the behavior.

Examples:

| Source or behavior | Test location |
| --- | --- |
| `tensorrt_edgellm/checkpoint/loader.py` | `tensorrt_edgellm/checkpoint/test_loader.py` |
| Context reuse across the model-test harness | `tests/defs/test_context_reuse.py` |
| Native TensorRT plugin execution | `cpp/plugins/` |
| Native Python binding behavior | `python/nanobind/` |
| Interactive frontend | `experimental/frontend/` |

Paths in the second column are relative to this directory. Keep shared helpers
beside their users and import them with relative imports. Keep fixtures scoped
to the component that needs them.

## Run tests

Run the full suite from the repository root after building the native Python
bindings and plugins:

```bash
LLM_SDK_DIR="$PWD" python3 -m pytest tests/python-unittests/ --strict-plugin-tests
```

Set `TRT_PACKAGE_DIR` when TensorRT is installed outside its standard location.
The suite includes GPU and native-library tests; directory placement identifies
the tested component, not its hardware requirements.

`tests/pytest.ini` uses pytest's `importlib` mode so repeated test filenames do
not collide and mirrored directories do not shadow production packages. Preserve
`--import-mode=importlib` when overriding pytest's default options for a selection
that uses relative imports or repeated filenames.

L0 builds the native bindings before discovering this whole directory. Device
plugin jobs and CPU prechecks select narrower sets of tests. Update those paths
when moving a selected test. Checkpoint-converter tests remain in
`experimental/checkpoint_converters/tests/` and run separately.
