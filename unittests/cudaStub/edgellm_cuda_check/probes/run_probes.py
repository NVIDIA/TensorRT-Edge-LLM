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
"""Run isolated library-contract probes, including expected tool aborts."""
import argparse
import os
import re
import resource
import signal
import subprocess
from collections import Counter
from pathlib import Path


def check(condition, *details):
    """Fail even under ``python -O``, which strips ``assert`` statements."""
    if not condition:
        raise RuntimeError(repr(details))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    base = {
        key: value
        for key, value in os.environ.items() if not key.startswith("CUD_ERR_")
        and key != "EDGELLM_CUDA_CHECK_GENERATION"
    }
    base.update(LD_PRELOAD=str(args.library.resolve()), CUD_ERR_MOCK="0")
    scenarios = [("basic", [], {}, 0, "PROBE_RESULT failures=0"),
                 ("abort", ["abort"], {}, -signal.SIGABRT,
                  "[EDGELLM_CUDA_CHECK] ABORT api=cudaGetDevice")]
    for key, value in [("CUD_ERR_FUNC", "cudaDoesNotExist"),
                       ("CUD_ERR_VAL", "cudaErrorTypo"), ("CUD_ERR_VAL", "0"),
                       ("CUD_ERR_NUM", "-3"), ("CUD_ERR_NUM", "bad"),
                       ("CUD_ERR_MOCK", "1")]:
        config = dict(CUD_ERR_FUNC="cudaGetDeviceCount",
                      CUD_ERR_VAL="cudaErrorInvalidValue",
                      CUD_ERR_NUM="1")
        config[key] = value
        scenarios.append(
            (f"invalid-{key}-{value}", ["invalid"], config, -signal.SIGABRT,
             "[EDGELLM_CUDA_CHECK] CONFIG_ERROR"))
    for name, options, config, code, marker in scenarios:
        directory = args.reports.resolve() / name
        directory.mkdir(parents=True, exist_ok=True)
        summary = directory / "libcuda_call_summary.html"
        summary.unlink(missing_ok=True)
        result = subprocess.run([str(args.probe.resolve()), *options],
                                env={
                                    **base,
                                    **config, "CUD_ERR_DIR": str(directory)
                                },
                                capture_output=True,
                                text=True,
                                timeout=30)
        output = result.stdout + result.stderr
        (directory / "probe.log").write_text(output)
        check(result.returncode == code, name, result.returncode, code, output)
        check(marker in output, name, "missing marker", marker, output)
        check("PROBE_FAIL" not in output, name, output)
        check("RESOLVE_ERROR" not in output, name, output)
        check("INTERNAL_ERROR" not in output, name, output)
        check("REPORT_ERROR" not in output, name, output)
        if name == "basic":
            check(summary.is_file(), "normal probe must write HTML")
            hits = Counter(
                re.findall(r"^\[EDGELLM_CUDA_CHECK\] INJECT api=(\w+) ",
                           output, re.M))
            check(
                hits == {
                    "cudaGetDeviceCount": 11,
                    "cuInit": 1,
                    "cuModuleGetGlobal_v2": 1,
                    "cudaGetLastError": 1,
                    "cuGetErrorName": 1
                }, hits)
        print(f"PASS {name}")
    print(f"PASS {len(scenarios)} library-contract probe scenarios")


if __name__ == "__main__":
    main()
