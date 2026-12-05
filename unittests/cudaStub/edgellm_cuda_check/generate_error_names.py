#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Generate status names from the selected public headers, not a toolkit snapshot."""
import pathlib
import re
import sys

include, output = map(pathlib.Path, sys.argv[1:])
entries = []
for header, prefix, domain in [("driver_types.h", "cudaError", "Runtime"),
                               ("cuda.h", "CUDA_ERROR_", "Driver")]:
    source = (include / header).read_text()
    source = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
    names = sorted(
        set(re.findall(r"\b(" + prefix + r"\w+)\s*=\s*[0-9]+\b", source)))
    if not names:
        raise SystemExit(
            f"No CUDA error enum names found in {include / header}")
    entries += [
        f'{{"{name}", static_cast<int>({name}), Domain::{domain}}},'
        for name in names
    ]
output.write_text("// Generated from public CUDA headers.\n" +
                  "\n".join(entries) + "\n")
