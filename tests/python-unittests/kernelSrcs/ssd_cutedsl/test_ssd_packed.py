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
"""Shared five-kernel packed SSD against the existing independent recurrence.

Every D64/80/128 and N64/128 specialization runs in both softplus modes.
"""

import importlib.util
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_ssd_sm12x import (check_result, cp, cuda, make_inputs, reference,
                            runtime)

sys.path.insert(
    0, str(pathlib.Path(__file__).resolve().parents[4] / "kernelSrcs"))


@pytest.fixture(scope="module",
                params=[(dim, state) for dim in (64, 80, 128)
                        for state in (64, 128)],
                ids=lambda shape: f"d{shape[0]}_n{shape[1]}")
def kernel(request):
    """Load isolated JIT modules so compile-time dimensions cannot leak between variants."""
    dim, state = request.param
    directory = pathlib.Path(
        __file__).resolve().parents[4] / "kernelSrcs" / "ssd_cutedsl"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SSD_DIM", str(dim))
        patch.setenv("SSD_DSTATE", str(state))
        modules = []
        for name in ("ssd_prefill", "ssd_prefill_packed"):
            spec = importlib.util.spec_from_file_location(
                f"{name}_test_d{dim}_n{state}", directory / f"{name}.py")
            module = importlib.util.module_from_spec(spec)
            patch.setitem(sys.modules, spec.name, module)
            patch.setitem(sys.modules, name, module)
            spec.loader.exec_module(module)
            modules.append(module)
        yield dim, state, *modules


class Invocation:

    def __init__(self, kernel, data, softplus=True):
        ssd_prefill, ssd_prefill_packed = kernel[2:]
        self.stream = cp.cuda.Stream(non_blocking=True)
        tokens, heads, dim = data["x"].shape
        groups, dstate = data["b"].shape[1:]
        chunks = tokens // 128 + len(data["indices"])
        with self.stream:
            self.gpu = {
                name: cp.asarray(array)
                for name, array in data.items()
            }
            self.output = cp.full(data["x"].shape, np.nan, dtype=cp.float16)
            prefix = cp.empty((1, heads, chunks, 128), dtype=cp.float32)
            delta = cp.empty_like(prefix)
            states = cp.empty((1, chunks, heads, dim, dstate),
                              dtype=cp.float32)
            previous = cp.empty_like(states)
            cb = cp.empty((1, chunks, groups, 128, 128), dtype=cp.float32)
        self.stream.synchronize()
        self.buffers = [prefix, delta, states, previous, cb]
        arrays = [
            self.gpu[key] for key in ("x", "dt", "a", "b", "c", "d", "bias",
                                      "cu", "indices", "state")
        ]
        arrays += [self.output, *self.buffers]
        self.args = []
        for index, array in enumerate(arrays):
            rank = array.ndim
            divisibility = array.shape[-1] if index in (0, 3, 4, 9, 10) else 1
            descriptor = runtime.from_dlpack(array, assumed_align=16)
            descriptor = descriptor.mark_layout_dynamic(leading_dim=rank - 1)
            descriptor = descriptor.mark_compact_shape_dynamic(
                rank - 1,
                stride_order=tuple(range(rank)),
                divisibility=divisibility)
            self.args.append(descriptor)
        self.args.append(cuda.CUstream(self.stream.ptr))
        self.compiled = ssd_prefill.cute.compile(
            ssd_prefill_packed.create_packed_pipeline(softplus), *self.args)

    def run(self):
        self.compiled(*self.args)
        self.stream.synchronize()
        return cp.asnumpy(self.output), cp.asnumpy(self.gpu["state"])


def _make_inputs(kernel, lengths, softplus):
    data = make_inputs(lengths, kernel[0], kernel[1])
    if not softplus:
        data["dt"] *= np.float16(0.04)
        data["bias"] *= np.float16(0.00025)
    return data


@pytest.mark.parametrize("softplus", [True, False], ids=["softplus", "raw_dt"])
@pytest.mark.parametrize("lengths",
                         [[0, 1, 127, 128, 129, 257], [3, 511, 513]])
def test_packed_recurrence(kernel, lengths, softplus):
    """Packed tails and reordered asymmetric states match recurrence and preserve inactive slots."""
    data = _make_inputs(kernel, lengths, softplus)
    check_result(data,
                 Invocation(kernel, data, softplus).run(),
                 reference(data, softplus))


@pytest.mark.parametrize("softplus", [True, False], ids=["softplus", "raw_dt"])
def test_continuation(kernel, softplus):
    """Splitting unequal sequences at unaligned boundaries preserves output and final state."""
    full = _make_inputs(kernel, [259, 134], softplus)
    split = [71, 3]
    state = full["state"].copy()
    combined = np.empty_like(full["x"])
    for second in (False, True):
        positions, lengths = [], []
        for seq, first in enumerate(split):
            lo, hi = full["cu"][seq:seq + 2]
            begin, end = (lo + first, hi) if second else (lo, lo + first)
            positions.extend(range(begin, end))
            lengths.append(end - begin)
        part = {key: value.copy() for key, value in full.items()}
        for key in ("x", "dt", "b", "c"):
            part[key] = full[key][positions].copy()
        part["cu"] = np.asarray([0] + list(np.cumsum(lengths)), dtype=np.int32)
        part["state"] = state.copy()
        actual = Invocation(kernel, part, softplus).run()
        check_result(part, actual, reference(part, softplus))
        output, state = actual
        combined[positions] = output
    check_result(full, (combined, state), reference(full, softplus))


@pytest.mark.parametrize("softplus", [True, False], ids=["softplus", "raw_dt"])
def test_zero_dt(kernel, softplus):
    """Zero dt and bias follow the selected softplus mode for output and state."""
    data = _make_inputs(kernel, [1], softplus)
    for name in ("x", "b", "c"):
        data[name].fill(1)
    for name in ("dt", "bias", "d", "state"):
        data[name].fill(0)
    data["a"].fill(-1)
    check_result(data,
                 Invocation(kernel, data, softplus).run(),
                 reference(data, softplus))
