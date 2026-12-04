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
"""Packed entry point for the shared SM80+ five-kernel SSD pipeline."""

import pathlib

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutedsl_utils import aot_placeholders

import ssd_prefill


@cute.jit
def batch_view(tensor: cute.Tensor):
    return cute.make_tensor(
        tensor.iterator,
        cute.make_layout((1, *tensor.shape), stride=(0, *tensor.stride)))


def create_packed_pipeline(dt_softplus=True):
    combined = ssd_prefill._create_combined_jit(packed=True)

    @cute.jit
    def packed(x: cute.Tensor, dt: cute.Tensor, a: cute.Tensor, b: cute.Tensor,
               c: cute.Tensor, d: cute.Tensor, bias: cute.Tensor,
               cu: cute.Tensor, indices: cute.Tensor, state: cute.Tensor,
               output: cute.Tensor, prefix: cute.Tensor, delta: cute.Tensor,
               states: cute.Tensor, previous: cute.Tensor, cb: cute.Tensor,
               stream: cuda.CUstream):
        combined(batch_view(x), batch_view(dt), a,
                 batch_view(b), batch_view(c), d, bias, batch_view(x),
                 batch_view(output), state, state, prefix,
                 delta, states, previous, cb, cu, prefix.shape[2],
                 cutlass.Int32(1), x.shape[1], x.shape[1] // b.shape[1],
                 b.shape[1], dt_softplus, True, False, stream, indices)

    return packed


def export_packed_ssd(dim, dstate, output_dir, file_name, function_prefix,
                      gpu_arch, dt_softplus=True):
    """Export contiguous packed inputs, pooled states, and logical-chunk scratch."""

    def tensor(dtype, shape, divisibility=1):
        value = aot_placeholders.make_compact_tensor(dtype,
                                                     shape,
                                                     assumed_align=16)
        return value.mark_layout_dynamic(leading_dim=len(shape) -
                                         1).mark_compact_shape_dynamic(
                                             len(shape) - 1,
                                             divisibility=divisibility)

    half, fp32, i32 = cutlass.Float16, cutlass.Float32, cutlass.Int32
    args = [
        tensor(half, (128, 8, dim), dim),
        tensor(half, (128, 8)),
        tensor(fp32, (8, )),
        tensor(half, (128, 1, dstate), dstate),
        tensor(half, (128, 1, dstate), dstate),
        tensor(half, (8, )),
        tensor(half, (8, )),
        tensor(i32, (2, )),
        tensor(i32, (1, )),
        tensor(half, (1, 8, dim, dstate), dstate),
        tensor(half, (128, 8, dim), dim),
        tensor(fp32, (1, 8, 2, 128)),
        tensor(fp32, (1, 8, 2, 128)),
        tensor(fp32, (1, 2, 8, dim, dstate)),
        tensor(fp32, (1, 2, 8, dim, dstate)),
        tensor(fp32, (1, 2, 1, 128, 128)),
        aot_placeholders.make_stream()
    ]
    compiled = cute.compile(create_packed_pipeline(dt_softplus),
                            *args,
                            options=aot_placeholders.compile_options(
                                f"--gpu-arch={gpu_arch}" if gpu_arch else ""))
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)
    compiled.export_to_c(file_path=output_dir,
                         file_name=file_name,
                         function_prefix=function_prefix)
