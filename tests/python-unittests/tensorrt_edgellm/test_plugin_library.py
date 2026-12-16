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
"""The builder and server find the source build's plugin library per platform."""

import sys

import pytest

from tensorrt_edgellm._native import plugin_library

_DLL = "NvInfer_edgellm_plugin.dll"
_SO = "libNvInfer_edgellm_plugin.so"


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


@pytest.mark.parametrize(("platform", "name"),
                         (("win32", _DLL), ("linux", _SO)))
def test_plugin_library_name_follows_the_platform(monkeypatch, platform, name):
    """Windows builds a DLL without the lib prefix; Linux a shared object."""
    monkeypatch.setattr(sys, "platform", platform)
    assert plugin_library.plugin_library_name() == name


@pytest.mark.parametrize(
    ("platform", "expected"),
    (("win32",
      ("out/lib/" + _DLL, "out/bin/" + _DLL, "root/build/core/" + _DLL,
       "root/build/lib/" + _DLL, "root/build/bin/" + _DLL)),
     ("linux",
      ("out/lib/" + _SO, "root/build/core/" + _SO, "root/build/lib/" + _SO))))
def test_candidates_search_build_dir_first_and_bin_on_windows(
        monkeypatch, tmp_path, platform, expected):
    """BUILD_DIR comes first; Windows also searches bin, where CMake puts DLLs."""
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setenv("BUILD_DIR", str(tmp_path / "out"))
    candidates = plugin_library.plugin_library_candidates(tmp_path / "root")
    assert [p.relative_to(tmp_path).as_posix()
            for p in candidates] == list(expected)


def test_find_plugin_library_returns_the_first_existing(monkeypatch, tmp_path):
    """A Windows build in build/bin is found when build/lib has no library."""
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("BUILD_DIR", raising=False)
    assert plugin_library.find_plugin_library(tmp_path) is None
    dll = _touch(tmp_path / "build" / "bin" / _DLL)
    assert plugin_library.find_plugin_library(tmp_path) == dll


def test_builder_loads_the_windows_dll_by_default(monkeypatch, tmp_path):
    """Without --plugin-path, the builder loads the DLL of the source build."""
    try:
        from tensorrt_edgellm.builder.core import builder
    except (ImportError, OSError):
        pytest.skip("TensorRT Python bindings are not available")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delenv("BUILD_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    dll = _touch(tmp_path / "build" / "bin" / _DLL)
    loaded = []
    monkeypatch.setattr(builder.ctypes, "CDLL",
                        lambda path, **kwargs: loaded.append(path) or "handle")
    assert builder.load_plugin_library(None) == "handle"
    assert loaded == [str(dll)]


def test_server_finds_the_windows_dll_in_build_dir(monkeypatch, tmp_path):
    """trtedge serve sets EDGELLM_PLUGIN_PATH to the DLL under BUILD_DIR/bin."""
    from tensorrt_edgellm.server.runtime import engine

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("BUILD_DIR", str(tmp_path))
    monkeypatch.delenv("EDGELLM_PLUGIN_PATH", raising=False)
    dll = _touch(tmp_path / "bin" / _DLL)
    engine._ensure_plugin_path()
    assert engine.os.environ["EDGELLM_PLUGIN_PATH"] == str(dll)
