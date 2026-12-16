# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Locate the Edge-LLM plugin library of a source build."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List, Optional


def plugin_library_name() -> str:
    """The plugin library's file name on this platform."""
    if sys.platform == "win32":
        return "NvInfer_edgellm_plugin.dll"
    return "libNvInfer_edgellm_plugin.so"


def plugin_library_candidates(root: "str | os.PathLike[str]") -> List[Path]:
    """Paths a source build may place the plugin library, in search order.

    ``BUILD_DIR`` comes first when set. On Windows, CMake writes the DLL to
    the build's ``bin`` directory rather than ``lib``.
    """
    windows = sys.platform == "win32"
    directories = []
    build_dir = os.environ.get("BUILD_DIR")
    if build_dir:
        directories.append(Path(build_dir) / "lib")
        if windows:
            directories.append(Path(build_dir) / "bin")
    build = Path(root) / "build"
    directories.extend([build / "core", build / "lib"])
    if windows:
        directories.append(build / "bin")
    return [directory / plugin_library_name() for directory in directories]


def find_plugin_library(root: "str | os.PathLike[str]") -> Optional[Path]:
    """The first existing plugin library among the candidates, if any."""
    return next(
        (path for path in plugin_library_candidates(root) if path.is_file()),
        None)
