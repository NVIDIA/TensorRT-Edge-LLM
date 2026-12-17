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
"""Tests for NVRTC library selection in ``cmake/FindNVRTC.cmake``."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ENABLED = re.compile(r"Plugin NVRTC JIT ENABLED \(dynamic\): (\S+)")


def _make_toolkit(root: Path, lib_subdirs) -> Path:
    """Create a CUDA toolkit stub with nvrtc.h and nvrtc.lib under each subdir."""
    (root / "include").mkdir(parents=True)
    (root / "include" / "nvrtc.h").write_text("", encoding="utf-8")
    for subdir in lib_subdirs:
        (root / subdir).mkdir(parents=True)
        (root / subdir / "nvrtc.lib").write_text("", encoding="utf-8")
    return root


def _find_windows_nvrtc(tmp_path: Path, processor: str, toolkit: Path):
    """Run FindNVRTC.cmake as a Windows configure for ``processor``."""
    script = tmp_path / "find_nvrtc.cmake"
    script.write_text(f"""set(WIN32 1)
set(CMAKE_SYSTEM_PROCESSOR "{processor}")
set(CMAKE_FIND_LIBRARY_PREFIXES "")
set(CMAKE_FIND_LIBRARY_SUFFIXES ".lib")
set(NVRTC_ROOT_DIR "{toolkit.as_posix()}")
include("{(_REPO_ROOT / 'cmake/FindNVRTC.cmake').as_posix()}")
""",
                      encoding="utf-8")
    return subprocess.run(["cmake", "-P", str(script)],
                          capture_output=True,
                          text=True)


@pytest.mark.parametrize("processor", ["ARM64", "arm64", "aarch64"])
@pytest.mark.parametrize(
    "lib_subdirs",
    [("lib/arm64", ), ("lib/arm64", "lib/x64")],
    ids=["arm64-only", "arm64-and-x64"],
)
def test_windows_arm64_selects_arm64_nvrtc(tmp_path, processor, lib_subdirs):
    """Windows ARM64 links lib/arm64 NVRTC even when lib/x64 holds x64 libs."""
    if not shutil.which("cmake"):
        pytest.skip("CMake is required")
    toolkit = _make_toolkit(tmp_path / "cuda", lib_subdirs)

    result = _find_windows_nvrtc(tmp_path, processor, toolkit)

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    selected = _ENABLED.search(output)
    assert selected is not None, output
    assert selected.group(1) == (toolkit / "lib/arm64/nvrtc.lib").as_posix()


def test_windows_x64_selects_x64_nvrtc(tmp_path):
    """Windows x64 keeps linking the lib/x64 NVRTC import library."""
    if not shutil.which("cmake"):
        pytest.skip("CMake is required")
    toolkit = _make_toolkit(tmp_path / "cuda", ("lib/x64", "lib/arm64"))

    result = _find_windows_nvrtc(tmp_path, "AMD64", toolkit)

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    selected = _ENABLED.search(output)
    assert selected is not None, output
    assert selected.group(1) == (toolkit / "lib/x64/nvrtc.lib").as_posix()
