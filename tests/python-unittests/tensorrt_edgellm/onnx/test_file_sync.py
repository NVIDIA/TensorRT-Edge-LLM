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
"""Exported ONNX files are flushed through a writable descriptor."""

import os

import pytest

from tensorrt_edgellm.onnx import file_sync


def test_fsync_file_flushes_a_real_file(tmp_path):
    """fsync succeeds on every OS; Windows raises EBADF for a read-only one."""
    path = tmp_path / "model.onnx"
    path.write_bytes(b"onnx")
    file_sync.fsync_file(path)
    assert path.read_bytes() == b"onnx"


def test_fsync_file_uses_a_writable_descriptor(tmp_path, monkeypatch):
    """The descriptor passed to os.fsync is open for writing."""
    fcntl = pytest.importorskip("fcntl")
    path = tmp_path / "model.onnx"
    path.write_bytes(b"onnx")
    modes = []
    monkeypatch.setattr(
        file_sync.os, "fsync",
        lambda fd: modes.append(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE))
    file_sync.fsync_file(path)
    assert modes == [os.O_RDWR]
