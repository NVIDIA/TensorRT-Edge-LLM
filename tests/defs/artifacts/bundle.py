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
"""Inspect local artifact files before copying or installing bundles."""

import pathlib
import typing

from tests.defs.artifacts import store as artifact_store


def validate_tree(root: pathlib.Path) -> None:
    """Require a directory containing only regular files and directories."""
    if root.is_symlink() or not root.is_dir():
        raise artifact_store.InvalidInventoryError(
            "engine bundle component is missing or unsafe: {}".format(root))
    for candidate in root.rglob("*"):
        if candidate.is_symlink() or (not candidate.is_dir()
                                      and not candidate.is_file()):
            raise artifact_store.InvalidInventoryError(
                "engine bundle contains an unsafe entry: {}".format(candidate))


def tree_size(root: pathlib.Path) -> typing.Tuple[int, int]:
    """Count files and bytes, rejecting symlinks and special entries."""
    files = 0
    size = 0
    for candidate in root.rglob("*"):
        if candidate.is_symlink():
            raise artifact_store.CacheError(
                "symlinked engine cache entry is not allowed")
        if candidate.is_file():
            files += 1
            size += candidate.stat().st_size
        elif not candidate.is_dir():
            raise artifact_store.CacheError(
                "special engine cache entry is not allowed")
    return files, size
