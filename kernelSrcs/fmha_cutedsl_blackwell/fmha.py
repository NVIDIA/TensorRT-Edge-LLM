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

# Portions derived from the CUTLASS CuTe DSL FMHA example retain this notice:
# Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import argparse
import math
import os
import sys
import time
from typing import Type, Tuple, Union, Optional

import cuda.bindings.driver as cuda
import cupy as cp
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.cute.testing as testing
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import numpy as np
from cutlass import cutlass_dsl
from cutlass.base_dsl import arch
from cutlass.cute.runtime import from_dlpack
from cutlass.cute.typing import Float32, Int8, Int32, Int64

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(current_dir, ".."))

import fmha_helpers as fmha_utils  # isort: skip
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cutedsl_utils import aot_placeholders  # isort: skip

"""
A fused multi-head attention (FMHA) example for the NVIDIA Blackwell SM100 architecture using CUTE DSL

This example demonstrates an implementation of fused multi-head attention using a TMA + Blackwell SM100
TensorCore warp-specialized persistent kernel. The implementation integrates the Q*K^T matrix multiplication,
softmax normalization, and softmax(Q*K^T)*V into a single kernel, avoiding intermediate data movement between
global memory and shared memory, thus improving computational efficiency.

The kernel implements key optimizations including:
- Warp specialization for different computation phases (load, MMA, softmax, correction, epilogue)
- Pipeline stages between different warps for overlapping computation and memory access
- Support for different precision data types
- Optional causal masking for autoregressive models

To run this example:

.. code-block:: bash

    python examples/blackwell/fmha.py                                     \
      --qk_acc_dtype Float32 --pv_acc_dtype Float32                       \
      --mma_tiler_mn 128,128                                              \
      --q_shape 4,1024,8,64 --k_shape 4,1024,8,64                         \
      --is_persistent

The above example runs FMHA with batch size 4, sequence length 1024, 8 attention heads, and head
dimension 64. The Blackwell tcgen05 MMA tile shape is (128, 128), and the kernel uses fp16 for input/output
with fp32 for accumulation.

To collect performance with NCU profiler:

.. code-block:: bash

    ncu python examples/blackwell/fmha.py                                 \
      --qk_acc_dtype Float32 --pv_acc_dtype Float32                       \
      --mma_tiler_mn 128,128                                              \
      --q_shape 4,1024,8,64 --k_shape 4,1024,8,64                         \
      --is_persistent --warmup_iterations 10                              \
      --iterations 10 --skip_ref_check

Constraints for this example:
* Supported head dimensions: 32, 64, and 128
* Number of heads in Q must be divisible by number of heads in K
* mma_tiler_mn must be 128,128
* Batch size must be the same for Q, K, and V tensors
* For causal masking, use --is_causal (note: specify without =True/False)
* For persistent scheduling, use --is_persistent (note: specify without =True/False)
"""


def make_thread_cooperative_group(size: int):
    return pipeline.CooperativeGroup(pipeline.Agent.Thread, size)


def _get_target_sm() -> Optional[int]:
    """Read the explicit AOT target using the FMHA decode convention."""
    if "--target_sm" in sys.argv:
        return int(sys.argv[sys.argv.index("--target_sm") + 1])
    return None


def _exp2_emulation_count(head_dim: int) -> int:
    """Split count for the compile-time ex2 variants, per (head_dim, target SM).

    Measured optima (counts {2..32} x S {1k..32k} x B {1,2,4}, A/B against the
    dense variant on the same idle pinned-clock GPU):

                       sm_100 (B200)          sm_101/110 (Thor)
        head_dim 64    28 (1.067~1.091x,      2  (all counts lose; 2 is the
                           S>=12k)                least-harm value)
        head_dim 128   8  (~1.00x; variant    2  (1.031~1.045x in its one
                           not recommended)       winning window: B=1, S>=28k)

    """
    sm = _get_target_sm()
    if sm in (101, 110):
        return 2
    return 28 if head_dim <= 64 else 8


@cute.jit
def sink_output_scale(
    scale: Float32,
    row_sum: Float32,
    row_max: Float32,
    scale_softmax: Float32,
    prescale_log2: cutlass.Constexpr,
    sink: Float32,
):
    """Merge one zero-value sink into the completed online softmax reduction."""
    max_log2 = row_max * scale_softmax * Float32(1.4426950408889634)
    sink_log2 = sink * Float32(1.4426950408889634)
    pivot = cute.arch.fmax(max_log2, sink_log2)
    correction = cute.math.exp2(max_log2 - pivot, fastmath=True)
    denominator = row_sum * correction + cute.math.exp2(
        sink_log2 - pivot + prescale_log2, fastmath=True
    )
    return scale * (row_sum * correction / denominator)


class BlackwellFusedMultiHeadAttentionForward:
    WINDOW_NO_LIMIT = 1 << 30
    ROWSUM_N = 8

    def __init__(
        self,
        qk_acc_dtype: Type[cutlass.Numeric],
        pv_acc_dtype: Type[cutlass.Numeric],
        mma_tiler: Tuple[int, int, int],
        is_persistent: bool,
        mask_type: fmha_utils.MaskEnum,
        is_causal: bool = False,
        use_sliding_window: bool = False,
        actual_head_dim: Optional[int] = None,
        enable_skip_correction: bool = True,
        skip_softmax_threshold: Optional[float] = None,
        kv_stage: Optional[int] = None,
        q_stage: Optional[int] = None,
        enable_ex2_emulation: bool = False,
    ):
        """Initializes the configuration for a Blackwell Fused Multi-Head Attention (FMHA) kernel.

        This configuration includes several key aspects:

        1.  Data Type Settings:
            - qk_acc_dtype: Data type for Q*K^T matrix multiplication accumulator
            - pv_acc_dtype: Data type for P*V matrix multiplication accumulator

        2.  MMA Instruction Settings:
            - mma_tiler: The (M, N, K) shape of the MMA instruction unit
            - qk_mma_tiler: MMA shape for Q*K^T computation
            - pv_mma_tiler: MMA shape for P*V computation

        3.  Kernel Execution Mode:
            - is_persistent: Boolean indicating whether to use persistent kernel mode
            - mask_type: Specifies the type of mask to use (no mask, residual mask, or causal mask)
            - is_causal: Whether to apply causal masking (window_size_right = 0)
            - use_sliding_window: Whether to compile with sliding window support

        :param qk_acc_dtype: Data type for Q*K^T matrix multiplication accumulator
        :type qk_acc_dtype: Type[cutlass.Numeric]
        :param pv_acc_dtype: Data type for P*V matrix multiplication accumulator
        :type pv_acc_dtype: Type[cutlass.Numeric]
        :param mma_tiler: The (M, N, K) shape of the MMA instruction
        :type mma_tiler: Tuple[int, int, int]
        :param is_persistent: Whether to use persistent kernel mode
        :type is_persistent: bool
        :param mask_type: Type of mask to use
        :type mask_type: fmha_utils.MaskEnum
        :param is_causal: Whether to apply causal masking. When True, window_size_right
            is set to Int32(0) as a compile-time constant so tokens cannot attend
            to future positions. When False, window_size_right is None (bidirectional).
        :type is_causal: bool
        :param use_sliding_window: If True, compile with sliding window masking code.
            If False, window_size_left is treated as None at compile time,
            eliminating left-side window masking code for better performance.
        :type use_sliding_window: bool
        """

        self.qk_acc_dtype = qk_acc_dtype
        self.pv_acc_dtype = pv_acc_dtype
        # head_dim = actual tensor dimension (e.g. 72).
        # MMA/SMEM/CTA tilers below use mma_tiler[2] (padded, e.g. 80).
        # TMA ZFILL bridges the gap on loads; OOB drop on stores.
        self.head_dim = actual_head_dim if actual_head_dim is not None else mma_tiler[2]
        self.log2_e = math.log2(math.e)
        # Compile-time flag: a runtime switch would add the emulation's live
        # registers to the dense path too (measured 2.3-2.7x dense slowdown).
        self.enable_ex2_emulation = enable_ex2_emulation
        self.exp2_emulation_count = (
            _exp2_emulation_count(self.head_dim) if enable_ex2_emulation else 0)
        self.cta_tiler = (
            2 * mma_tiler[0],  # 2 Q tile per CTA
            mma_tiler[1],
            mma_tiler[2],
        )
        self.qk_mma_tiler = mma_tiler
        self.pv_mma_tiler = (
            mma_tiler[0],
            mma_tiler[2],
            mma_tiler[1],
        )
        self.rowsum_mma_tiler = (
            self.qk_mma_tiler[0],
            self.ROWSUM_N,
            self.qk_mma_tiler[1],
        )
        self.cluster_shape_mn = (1, 1)
        self.is_persistent = is_persistent
        self.mask_type = mask_type
        self.is_causal = is_causal
        self.use_sliding_window = use_sliding_window
        self.enable_skip_correction = enable_skip_correction
        # apply_mask(assume_fragment_single_row=...) promise for every masked
        # S load in this kernel: they all use Ld32x32b(Repetition(32)) tmem
        # atoms, which place one S-matrix row per thread. Re-audit this flag
        # if any softmax S-load atom changes.
        self.is_fragment_single_row = True
        # BLASST skip-softmax: None -> disabled (bit-identical dense base kernel).
        # Non-None only compiles the skip path in; the runtime lambda comes from
        # __call__'s skip_softmax_scale_table argument.
        self.skip_softmax_threshold = skip_softmax_threshold
        self._kv_stage_override = kv_stage
        self._q_stage_override = q_stage
        self._use_tmem_stat = False
        self._use_mma_rowsum = False
        # ViT sector alignment. When the compact head pitch is not a 32 B multiple
        # (head_dim 72 fp16: 144 B rows), the heads whose rows start 16 B into an L2
        # sector get their Q/K/V TMA boxes issued from D coordinate -shift: the negative
        # columns are out of bounds for the descriptor (zero-filled by TMA, never
        # fetched) and every 32 B box row lands on a sector boundary; the correction
        # epilogue reads O from TMEM column `shift` for those heads. Buffer layout,
        # descriptors and kernel ABI are unchanged; a no-op for other pitches. The
        # shift and the pitch are resolved in __call_vit__ once the dtype is known and
        # applied per work unit in the load and correction warps.
        self.vit_sector_shift = 0
        self.vit_ld_bytes = 0

        self.softmax0_warp_ids = (0, 1, 2, 3)
        self.softmax1_warp_ids = (4, 5, 6, 7)
        self.correction_warp_ids = (8, 9, 10, 11)
        self.mma_warp_id = 12
        self.load_warp_id = 13
        self.epilogue_warp_id = 14
        self.empty_warp_id = 15
        self.tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols("sm_100")

        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * len(
            (
                *self.softmax0_warp_ids,
                *self.softmax1_warp_ids,
                *self.correction_warp_ids,
                self.mma_warp_id,
                self.load_warp_id,
                self.epilogue_warp_id,
                self.empty_warp_id,
            )
        )

        self.cta_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1,
            num_threads=self.threads_per_cta,
        )
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=self.threads_per_warp,
        )

        self.tmem_s0_offset = 0
        self.tmem_s1_offset = 128
        self.tmem_o0_offset = 256
        self.tmem_o1_offset = 384
        self.tmem_p0_offset = 32
        self.tmem_p1_offset = 160

        # vec buffer for row_max & row_sum
        self.tmem_vec0_offset = 0
        self.tmem_vec1_offset = 128

        # skip-softmax (BLASST) flag slots: in the vec buffer region, offset past
        # the 2-float row_max/row_sum data so they collide with neither vec nor P
        # (P0@32, P1@160). stage0 flag @8, stage1 @136.
        self.tmem_skip_softmax0_offset = 8
        self.tmem_skip_softmax1_offset = 136

        self.num_regs_softmax = 192
        self.num_regs_correction = 96
        self.num_regs_other = 32

        self.buffer_align_bytes = 1024

        num_warps_per_warpgroup = 4
        self.softmax_warpgroup_count = (
            len((*self.softmax0_warp_ids, *self.softmax1_warp_ids))
            // num_warps_per_warpgroup
        )

    def _setup_attributes(self, attention_sinks: Optional[cute.Tensor] = None):
        """Set up configurations and parameters for the FMHA kernel operation.

        This method initializes and configures various attributes required for the
        execution of the fused multi-head attention kernel, mainly about the pipeline stages:

        - Sets up staging parameters for Q, K, V inputs and accumulator data
        - Configures pipeline stages for softmax, correction, and epilogue operations

        :param attention_sinks: Per-head learned sink logits compiled into the kernel, if any
        :type attention_sinks: cute.Tensor | None
        """

        self._use_tmem_stat = (
            _get_target_sm() in (101, 110)
            and self.head_dim == 64
            and self.q_dtype == cutlass.Float8E4M3FN
            and not self.use_sliding_window
        )
        # MMA row sum: a P x ones MMA sums the rows of P instead of FADD reductions in the softmax
        # warps. It sums P rounded to the PV input dtype, while learned sinks need the FADD row sum
        # of the unrounded FP32 probabilities for their attention mass, so a kernel compiled with
        # sinks keeps the FADD row sum.
        self._use_mma_rowsum = (
            self._use_tmem_stat
            and self.skip_softmax_threshold is None
            and attention_sinks is None
            and self.pv_mma_tiler[1] + self.rowsum_mma_tiler[1] <= min(
                self.tmem_o1_offset - self.tmem_o0_offset,
                self.tmem_alloc_cols - self.tmem_o1_offset,
            )
        )
        self._rowsum0_offset = self.tmem_o0_offset + self.pv_mma_tiler[1] + self.vit_sector_shift
        self._rowsum1_offset = self.tmem_o1_offset + self.pv_mma_tiler[1] + self.vit_sector_shift
        self.q_stage = self._q_stage_override if self._q_stage_override is not None else 2
        _kv_default = 4 if self.q_dtype.width == 8 else 3
        self.kv_stage = self._kv_stage_override if self._kv_stage_override is not None else _kv_default
        self.acc_stage = 1
        self.softmax_corr_stage = 1
        self.mma_corr_stage = 2
        self.mma_softmax_stage = 1
        self.epi_stage = 2

        # Pre-scale softmax output by 2^FP8_E4M3_PRESCALE_LOG2=256 for FP8 to maximize
        # E4M3 dynamic range.
        # P ∈ [0,1] → P*256 ∈ [0,256], utilizing more of the [0,448] FP8 range.
        # Fused into exp2: exp2(x + 8) = exp2(x) * 256, zero extra per-element ops.
        FP8_E4M3_PRESCALE_LOG2 = 8.0  # log2(256) — tuned for FP8 E4M3 range [0, 448]
        self.softmax_prescale_log2 = FP8_E4M3_PRESCALE_LOG2 if self.q_dtype.width == 8 else 0.0
        self.softmax_prescale_ln = self.softmax_prescale_log2 * 0.6931471805599453

        # skip-correction: skip the per-tile O/row_sum rescale when the row-max grew
        # by <= rescale_threshold (in log2 units). Keeping the old max makes the
        # rescale an identity (acc_scale = exp2(0) = 1). P can then reach
        # 2^(threshold + softmax_prescale_log2), which must fit the dtype P is
        # cast to before the PV matmul (self.q_dtype). FP16 has no prescale and
        # uses 15.0. FP8 E4M3 has max 448 and already uses an 8-bit prescale, so
        # only log2(448) - 8 bits of additional headroom remain.
        if self.enable_skip_correction:
            fp8_rescale_threshold = math.log2(448.0) - self.softmax_prescale_log2
            self.rescale_threshold = (
                15.0 if self.q_dtype.width == 16 else fp8_rescale_threshold
            )
        else:
            self.rescale_threshold = 0.0

    def _make_rowsum_setup(self):
        if not self._use_mma_rowsum:
            return None, None

        rowsum_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype, tcgen05.OperandMajorMode.K, tcgen05.OperandMajorMode.K,
            Float32, tcgen05.CtaGroup.ONE, self.rowsum_mma_tiler[:2], tcgen05.OperandSource.TMEM,
        )
        ones_smem_layout_staged = sm100_utils.make_smem_layout_b(
            rowsum_tiled_mma, self.rowsum_mma_tiler, self.q_dtype, 1,
        )
        return rowsum_tiled_mma, ones_smem_layout_staged

    @cute.jit
    def __call__(
        self,
        q_tensor: cute.Tensor,  # (B, S_q, H_q, D) — B,S_q,H_q dynamic; D static
        kv_cache: cute.Tensor,  # (B, 2, H_kv, S_k, D) — B,H_kv,S_k dynamic; D static
        o_tensor: cute.Tensor,  # (B, S_q, H_q, D) — same layout as Q
        cum_seqlen_k: cute.Tensor,  # (B+1,) Int32 — cumulative KV sequence lengths
        window_size_left: Int32,
        attention_scale: Float32,
        scale_q: Float32,
        scale_k: Float32,
        scale_v: Float32,
        inv_scale_o: Float32,
        sm_count: Int32,
        stream: cuda.CUstream,
        skip_softmax_count: Optional[cute.Tensor] = None,   # Int32[1]; verify builds only
        total_softmax_count: Optional[cute.Tensor] = None,  # (perf builds pass None ->
                                                            #  const_expr removes atomics)
        skip_softmax_scale_table: Optional[cute.Tensor] = None,  # Int32[2N] (bin, S) pairs; kernel derives per-seq lambda
        skip_softmax_cum_seqlen_k: Optional[cute.Tensor] = None,  # (B+1,) Int32 ACTUAL cumulative KV lengths for
                                                                  # the lookup (cum_seqlen_k may be padded)
    ):
        """Execute the Fused Multi-Head Attention operation on the provided tensors.

        This method prepares the input tensors for processing, validates their shapes and types,
        configures the computation parameters, and launches the CUDA kernel.

        The method handles:
        1. Tensor layout transformations for specific memory access patterns
        2. Validation of tensor shapes and data types
        3. Initialization of hardware-specific parameters and memory layouts
        4. Configuration of TMA (Tensor Memory Access) operations
        5. Grid and work scheduling computation
        6. Kernel launch with appropriate parameters

        The softmax scale is computed as:
            scale_softmax = attention_scale * scale_q * scale_k
        For FP16, pass unit dequant scales. For FP8, pass Q/K dequant scales
        separately so only quantization factors are folded into attention_scale.

        :param q_tensor: The query tensor (B, S_q, H_q, D) with dynamic B, S_q, H_q
        :type q_tensor: cute.Tensor
        :param kv_cache: The KV cache tensor (B, 2, H_kv, S_k, D) with dynamic B, H_kv, S_k
        :type kv_cache: cute.Tensor
        :param o_tensor: The output tensor (B, S_q, H_q, D)
        :type o_tensor: cute.Tensor
        :param window_size_left: Left-side sliding window size for attention masking.
        :type window_size_left: Int32
        :param attention_scale: Absolute multiplier applied to QK^T before softmax.
        :type attention_scale: Float32
        :param scale_q: Dequantization scale for Q (quant→orig). 1.0 for FP16.
        :type scale_q: Float32
        :param scale_k: Dequantization scale for K (quant→orig). 1.0 for FP16.
        :type scale_k: Float32
        :param scale_v: Dequantization scale for V (quant→orig). 1.0 for FP16.
        :type scale_v: Float32
        :param inv_scale_o: Inverse output quantization scale. 1.0 for FP16 output.
        :type inv_scale_o: Float32
        :param stream: The CUDA stream to execute the kernel on
        :type stream: cuda.CUstream
        :raises TypeError: If tensor data types don't match or aren't supported
        :raises RuntimeError: If tensor layouts aren't in supported formats
        """
        # Softmax warps gate on this arg, the MMA warp on the ctor flag —
        # disagreement would compile inconsistent pipelines.
        assert (skip_softmax_scale_table is not None) == (
            self.skip_softmax_threshold is not None
        ), "pass skip_softmax_scale_table iff the class was built with skip enabled"
        assert (skip_softmax_cum_seqlen_k is not None) == (
            skip_softmax_scale_table is not None
        ), "skip_softmax_cum_seqlen_k accompanies skip_softmax_scale_table"
        scale_softmax = scale_q * scale_k
        if attention_scale != 1.0:
            scale_softmax *= attention_scale
        scale_softmax_log2 = scale_softmax * self.log2_e
        scale_output = scale_v * inv_scale_o
        b = q_tensor.layout.shape[0]
        s_q = q_tensor.layout.shape[1]
        h_q = q_tensor.layout.shape[2]
        h_k = kv_cache.layout.shape[2]
        cap = kv_cache.layout.shape[3]
        s_lse = s_q
        d = self.head_dim

        q_iter = q_tensor.iterator
        # KV cache shape[3] = cap (physical capacity, for stride computation).
        # Per-batch actual KV lengths come from cum_seqlen_k at runtime.
        kv_base = kv_cache.iterator
        stride_kv_head = cap * d
        stride_kv_select = h_k * stride_kv_head
        k_iter = kv_base
        v_iter = kv_base + stride_kv_select
        o_iter = o_tensor.iterator

        cum_seqlen_q = None
        lse_iter = None
        h_r = h_q // h_k
        # Always use batch-strided layout (not packed varlen).
        # cum_seqlen_k is only used inside the kernel for per-batch seqlen_k override.
        qo_offset = 0
        kv_offset = 0
        b_qo = b
        b_kv = b
        stride_b_qo = h_r * h_k * s_q * d
        stride_b_kv = 2 * stride_kv_select
        b_lse = b
        stride_b_lse = h_r * h_k * s_lse

        # (s, d, ((h_r, h_k), b))
        q_layout = cute.make_layout(
            (s_q, d, ((h_r, h_k), b_qo)),
            stride=(d * h_r * h_k, 1, ((d, d * h_r), stride_b_qo)),
        )
        q = cute.make_tensor(q_iter + qo_offset, q_layout)
        # (s, d, ((h_r, h_k), b)), 0-stride for h_r to broadcast
        k_layout = cute.make_layout(
            (cap, d, ((h_r, h_k), b_kv)),
            stride=(d, 1, ((0, stride_kv_head), stride_b_kv)),
        )
        k = cute.make_tensor(k_iter + kv_offset, k_layout)
        # (d, s, ((h_r, h_k), b)), 0-stride for h_r to broadcast
        v_layout = cute.make_layout(
            (d, cap, ((h_r, h_k), b_kv)),
            stride=(1, d, ((0, stride_kv_head), stride_b_kv)),
        )
        v = cute.make_tensor(v_iter + kv_offset, v_layout)
        # (s, d, ((h_r, h_k), b))
        o_layout = cute.make_layout(
            (s_q, d, ((h_r, h_k), b_qo)),
            stride=(d * h_r * h_k, 1, ((d, d * h_r), stride_b_qo)),
        )
        o = cute.make_tensor(o_iter + qo_offset, o_layout)
        if cutlass.const_expr(lse_iter is not None):
            # (s, ((h_r, h_k), b))
            lse_layout = cute.make_layout(
                (s_lse, ((h_r, h_k), b_lse)),
                stride=(1, ((s_lse, h_r * s_lse), stride_b_lse)),
            )
            lse = cute.make_tensor(lse_iter, lse_layout)
        else:
            lse = None

        # setup static attributes before smem/grid/tma computation
        self.q_dtype = q.element_type
        self.k_dtype = k.element_type
        self.v_dtype = v.element_type
        self.o_dtype = o.element_type

        self.tile_sched_params, grid = fmha_utils.compute_grid(
            cute.shape((s_q, d, ((h_r, h_k), b))),
            self.cta_tiler,
            self.is_persistent,
            sm_count,
            # Causal query tiles have different KV lengths. Distribute each
            # query tile across heads before assigning the next query tile.
            head_first=(self.is_persistent and self.is_causal
                        and self.head_dim == 128
                        and not self.use_sliding_window
                        and self.skip_softmax_threshold is None
                        and self.q_dtype == cutlass.Float16
                        and self.k_dtype == cutlass.Float16
                        and self.v_dtype == cutlass.Float16
                        and self.o_dtype == cutlass.Float16
                        and cutlass_dsl.CuTeDSL._get_dsl().get_arch_enum()
                        in (arch.Arch.sm_110, arch.Arch.sm_110a,
                            arch.Arch.sm_110f)),
        )

        self.q_major_mode = utils.LayoutEnum.from_tensor(q).mma_major_mode()
        self.k_major_mode = utils.LayoutEnum.from_tensor(k).mma_major_mode()
        self.v_major_mode = utils.LayoutEnum.from_tensor(v).mma_major_mode()
        self.o_layout = utils.LayoutEnum.from_tensor(o)

        if cutlass.const_expr(self.q_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of q is not supported")
        if cutlass.const_expr(self.k_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of k is not supported")
        if cutlass.const_expr(self.v_major_mode != tcgen05.OperandMajorMode.MN):
            raise RuntimeError("The layout of v is not supported")

        # check type consistency
        if cutlass.const_expr(self.q_dtype != self.k_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.k_dtype}")
        if cutlass.const_expr(self.q_dtype != self.v_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.v_dtype}")
        self._setup_attributes()

        cta_group = tcgen05.CtaGroup.ONE
        # the intermediate tensor p is from tmem & k-major
        p_source = tcgen05.OperandSource.TMEM
        p_major_mode = tcgen05.OperandMajorMode.K
        qk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            self.q_major_mode,
            self.k_major_mode,
            self.qk_acc_dtype,
            cta_group,
            self.qk_mma_tiler[:2],
        )
        pv_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.v_dtype,
            p_major_mode,
            self.v_major_mode,
            self.pv_acc_dtype,
            cta_group,
            self.pv_mma_tiler[:2],
            p_source,
        )

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (qk_tiled_mma.thr_id.shape,),
        )

        self.epi_tile = self.pv_mma_tiler[:2]

        q_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma,
            self.qk_mma_tiler,
            self.q_dtype,
            self.q_stage,
        )
        k_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma,
            self.qk_mma_tiler,
            self.k_dtype,
            self.kv_stage,
        )
        p_tmem_layout_staged = sm100_utils.make_smem_layout_a(
            pv_tiled_mma,
            self.pv_mma_tiler,
            self.q_dtype,
            self.acc_stage,
        )
        v_smem_layout_staged = sm100_utils.make_smem_layout_b(
            pv_tiled_mma,
            self.pv_mma_tiler,
            self.v_dtype,
            self.kv_stage,
        )
        o_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.o_dtype,
            self.o_layout,
            self.epi_tile,
            self.epi_stage,
        )

        # TMA load for Q
        tma_load_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(cta_group)
        tma_store_op = cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp()

        q_smem_layout = cute.select(q_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_q, tma_tensor_q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            q,
            q_smem_layout,
            self.qk_mma_tiler,
            qk_tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        # TMA load for K
        k_smem_layout = cute.select(k_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_k, tma_tensor_k = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op,
            k,
            k_smem_layout,
            self.qk_mma_tiler,
            qk_tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        # TMA load for V
        v_smem_layout = cute.select(v_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_v, tma_tensor_v = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op,
            v,
            v_smem_layout,
            self.pv_mma_tiler,
            pv_tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        o_smem_layout = cute.select(o_smem_layout_staged, mode=[0, 1])

        tma_atom_o, tma_tensor_o = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_store_op,
            o,
            o_smem_layout,
            self.epi_tile,
        )

        q_copy_size = cute.size_in_bytes(self.q_dtype, q_smem_layout)
        k_copy_size = cute.size_in_bytes(self.k_dtype, k_smem_layout)
        self.tma_copy_q_bytes = q_copy_size
        self.tma_copy_kv_bytes = k_copy_size

        rowsum_tiled_mma, ones_smem_layout_staged = self._make_rowsum_setup()

        @cute.struct
        class SharedStorage:
            # Pipeline barriers
            load_q_mbar_ptr: cute.struct.MemRange[Int64, self.q_stage * 2]
            load_kv_mbar_ptr: cute.struct.MemRange[Int64, self.kv_stage * 2]
            mma_s0_mbar_ptr: cute.struct.MemRange[Int64, self.mma_softmax_stage * 2]
            mma_s1_mbar_ptr: cute.struct.MemRange[Int64, self.mma_softmax_stage * 2]
            s0_corr_mbar_ptr: cute.struct.MemRange[Int64, self.softmax_corr_stage * 2]
            s1_corr_mbar_ptr: cute.struct.MemRange[Int64, self.softmax_corr_stage * 2]
            s0_s1_sequence_mbar_ptr: cute.struct.MemRange[
                Int64, self.softmax_warpgroup_count
            ]
            corr_epi_mbar_ptr: cute.struct.MemRange[Int64, self.epi_stage * 2]
            mma_corr_mbar_ptr: cute.struct.MemRange[Int64, self.mma_corr_stage * 2]
            tmem_dealloc_mbar_ptr: cute.struct.MemRange[Int64, 1]
            # Tmem holding buffer
            tmem_holding_buf: Int32
            # skip-softmax (BLASST): per-warp skip votes exchanged across the 4
            # warps of each softmax warpgroup (Int8 per warp).
            s0_warp_wants_skip_softmax_exchange: cute.struct.MemRange[Int8, 4]
            s1_warp_wants_skip_softmax_exchange: cute.struct.MemRange[Int8, 4]
            # Smem tensors
            sO: cute.struct.Align[
                cute.struct.MemRange[self.o_dtype, cute.cosize(o_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sQ: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, cute.cosize(q_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sK: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, cute.cosize(k_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

            ones: cute.struct.Align[
                cute.struct.MemRange[
                    self.q_dtype,
                    cute.cosize(ones_smem_layout_staged.outer) if self._use_mma_rowsum else 1,
                ], self.buffer_align_bytes]

        self.shared_storage = SharedStorage

        # Compile-time dispatch: when use_sliding_window is False, pass None for
        # window_size_left to eliminate left-side window masking code in the kernel.
        if cutlass.const_expr(self.use_sliding_window):
            _wsl = window_size_left
        else:
            _wsl = None

        _wsr = Int32(0) if cutlass.const_expr(self.is_causal) else None

        # Launch the kernel synchronously
        self.kernel(
            qk_tiled_mma,
            pv_tiled_mma,
            tma_atom_q,
            tma_tensor_q,
            tma_atom_k,
            tma_tensor_k,
            tma_atom_v,
            tma_tensor_v,
            tma_atom_o,
            tma_tensor_o,
            o,
            cum_seqlen_q,
            cum_seqlen_k,
            lse,
            None,
            scale_softmax_log2,
            scale_softmax,
            scale_output,
            _wsl,
            _wsr,
            q_smem_layout_staged,
            k_smem_layout_staged,
            p_tmem_layout_staged,
            v_smem_layout_staged,
            o_smem_layout_staged,
            self.tile_sched_params,
            skip_softmax_count,
            total_softmax_count,
            skip_softmax_scale_table,
            skip_softmax_cum_seqlen_k,
            rowsum_tiled_mma=rowsum_tiled_mma,
            ones_smem_layout_staged=ones_smem_layout_staged,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def __call_vit__(
        self,
        q_tensor: cute.Tensor,   # (total_S, H_q, D) — packed varlen
        k_tensor: cute.Tensor,   # (total_S, H_kv, D) — packed varlen
        v_tensor: cute.Tensor,   # (total_S, H_kv, D) — packed varlen
        o_tensor: cute.Tensor,   # (total_S, H_q, D)
        cu_seqlens: cute.Tensor,  # (B+1,) Int32
        max_seqlen: Int32,
        scale_softmax_log2: Float32,
        scale_softmax: Float32,
        scale_output: Float32,
        sm_count: Int32,
        stream: cuda.CUstream,
    ):
        """ViT FMHA: packed varlen, separate Q/K/V, bidirectional (no causal mask).

        All sequences are packed into flat [total_S, H, D] tensors with boundaries
        defined by cu_seqlens.  Each sequence attends to all tokens in that sequence
        (PADDING / RESIDUAL_MASK — no causal ordering).

        max_seqlen is the longest individual sequence length (not total_S).
        It controls the grid size and per-sequence tile math. TMA descriptors
        stay bounded by the compact total_S tensor extent.
        """
        assert self.skip_softmax_threshold is None, (
            "skip-softmax is not supported on the ViT entry")
        total_s = q_tensor.layout.shape[0]
        s_q = max_seqlen
        h_q = q_tensor.layout.shape[1]
        h_k = k_tensor.layout.shape[1]
        d = self.head_dim
        # Sector-alignment shift (elements) for the heads whose compact rows start 16 B
        # into an L2 sector (head pitch d * elem_bytes not a 32 B multiple, e.g. 144 B
        # for d72 fp16); 0 when the pitch is a 32 B multiple. The shifted box must
        # still fit the padded K tile: d + shift <= mma_tiler K.
        self.vit_ld_bytes = d * q_tensor.element_type.width // 8
        self.vit_sector_shift = 0
        if cutlass.const_expr(self.vit_ld_bytes % 32 != 0):
            self.vit_sector_shift = (32 - self.vit_ld_bytes % 32) * 8 // q_tensor.element_type.width
            if cutlass.const_expr(d + self.vit_sector_shift > self.qk_mma_tiler[2]):
                raise ValueError(
                    f"ViT sector alignment: head_dim {d} + shift {self.vit_sector_shift} exceeds the "
                    f"padded K tile {self.qk_mma_tiler[2]}")
            # The correction epilogue reads O from TMEM column `shift` of each O tile,
            # i.e. `shift` columns past the padded accumulator: the over-read must stay
            # inside the gap before the next O slot and inside the allocation.
            if cutlass.const_expr(
                self.tmem_o0_offset + self.pv_mma_tiler[1] + self.vit_sector_shift > self.tmem_o1_offset
                or self.tmem_o1_offset + self.pv_mma_tiler[1] + self.vit_sector_shift > self.tmem_alloc_cols
            ):
                raise ValueError(
                    "ViT sector alignment: the shifted O epilogue read would leave its TMEM slot")
            print(f"[vit sector alignment] head_dim={d} head_pitch_bytes={self.vit_ld_bytes} "
                  f"shift_elems={self.vit_sector_shift} K_tile={self.qk_mma_tiler[2]}")

        b = cu_seqlens.layout.shape[0] - 1
        h_r = h_q // h_k

        q_iter = q_tensor.iterator
        k_iter = k_tensor.iterator
        v_iter = v_tensor.iterator
        o_iter = o_tensor.iterator

        cum_seqlen_q = cu_seqlens
        cum_seqlen_k = cu_seqlens

        # Compact packed-varlen descriptor tensors. Per-batch tile offsets are
        # applied in the device kernel with cu_seqlens; descriptor OOB is based
        # on total_s, not on the synthetic max_seqlen * batch envelope.
        q_layout = cute.make_layout(
            (total_s, d, (h_r, h_k)),
            stride=(d * h_r * h_k, 1, (d, d * h_r)),
        )
        q = cute.make_tensor(q_iter, q_layout)
        k_layout = cute.make_layout(
            (total_s, d, (h_r, h_k)),
            stride=(d * h_k, 1, (0, d)),
        )
        k = cute.make_tensor(k_iter, k_layout)
        v_layout = cute.make_layout(
            (d, total_s, (h_r, h_k)),
            stride=(1, d * h_k, (0, d)),
        )
        v = cute.make_tensor(v_iter, v_layout)
        o_layout = cute.make_layout(
            (total_s, d, (h_r, h_k)),
            stride=(d * h_r * h_k, 1, (d, d * h_r)),
        )
        o = cute.make_tensor(o_iter, o_layout)
        lse = None

        self.q_dtype = q.element_type
        self.k_dtype = k.element_type
        self.v_dtype = v.element_type
        self.o_dtype = o.element_type

        self.tile_sched_params, grid = fmha_utils.compute_grid(
            cute.shape((s_q, d, ((h_r, h_k), b))),
            self.cta_tiler,
            self.is_persistent,
            sm_count,
        )

        self.q_major_mode = utils.LayoutEnum.from_tensor(q).mma_major_mode()
        self.k_major_mode = utils.LayoutEnum.from_tensor(k).mma_major_mode()
        self.v_major_mode = utils.LayoutEnum.from_tensor(v).mma_major_mode()
        self.o_layout = utils.LayoutEnum.from_tensor(o)

        if cutlass.const_expr(self.q_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of q is not supported")
        if cutlass.const_expr(self.k_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of k is not supported")
        if cutlass.const_expr(self.v_major_mode != tcgen05.OperandMajorMode.MN):
            raise RuntimeError("The layout of v is not supported")

        if cutlass.const_expr(self.q_dtype != self.k_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.k_dtype}")
        if cutlass.const_expr(self.q_dtype != self.v_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.v_dtype}")
        self._setup_attributes()

        cta_group = tcgen05.CtaGroup.ONE
        p_source = tcgen05.OperandSource.TMEM
        p_major_mode = tcgen05.OperandMajorMode.K
        qk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype, self.q_major_mode, self.k_major_mode,
            self.qk_acc_dtype, cta_group, self.qk_mma_tiler[:2],
        )
        pv_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.v_dtype, p_major_mode, self.v_major_mode,
            self.pv_acc_dtype, cta_group, self.pv_mma_tiler[:2], p_source,
        )

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (qk_tiled_mma.thr_id.shape,),
        )
        self.epi_tile = self.pv_mma_tiler[:2]

        q_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma, self.qk_mma_tiler, self.q_dtype, self.q_stage)
        k_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma, self.qk_mma_tiler, self.k_dtype, self.kv_stage)
        p_tmem_layout_staged = sm100_utils.make_smem_layout_a(
            pv_tiled_mma, self.pv_mma_tiler, self.q_dtype, self.acc_stage)
        v_smem_layout_staged = sm100_utils.make_smem_layout_b(
            pv_tiled_mma, self.pv_mma_tiler, self.v_dtype, self.kv_stage)
        o_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.o_dtype, self.o_layout, self.epi_tile, self.epi_stage)

        tma_load_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(cta_group)
        tma_store_op = cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp()

        q_smem_layout = cute.select(q_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_q, tma_tensor_q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op, q, q_smem_layout, self.qk_mma_tiler,
            qk_tiled_mma, self.cluster_layout_vmnk.shape)

        k_smem_layout = cute.select(k_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_k, tma_tensor_k = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, k, k_smem_layout, self.qk_mma_tiler,
            qk_tiled_mma, self.cluster_layout_vmnk.shape)

        v_smem_layout = cute.select(v_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_v, tma_tensor_v = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, v, v_smem_layout, self.pv_mma_tiler,
            pv_tiled_mma, self.cluster_layout_vmnk.shape)

        o_smem_layout = cute.select(o_smem_layout_staged, mode=[0, 1])
        tma_atom_o, tma_tensor_o = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_store_op, o, o_smem_layout, self.epi_tile)

        q_copy_size = cute.size_in_bytes(self.q_dtype, q_smem_layout)
        k_copy_size = cute.size_in_bytes(self.k_dtype, k_smem_layout)
        self.tma_copy_q_bytes = q_copy_size
        self.tma_copy_kv_bytes = k_copy_size

        rowsum_tiled_mma, ones_smem_layout_staged = self._make_rowsum_setup()

        @cute.struct
        class SharedStorage:
            load_q_mbar_ptr: cute.struct.MemRange[Int64, self.q_stage * 2]
            load_kv_mbar_ptr: cute.struct.MemRange[Int64, self.kv_stage * 2]
            mma_s0_mbar_ptr: cute.struct.MemRange[Int64, self.mma_softmax_stage * 2]
            mma_s1_mbar_ptr: cute.struct.MemRange[Int64, self.mma_softmax_stage * 2]
            s0_corr_mbar_ptr: cute.struct.MemRange[Int64, self.softmax_corr_stage * 2]
            s1_corr_mbar_ptr: cute.struct.MemRange[Int64, self.softmax_corr_stage * 2]
            s0_s1_sequence_mbar_ptr: cute.struct.MemRange[
                Int64, self.softmax_warpgroup_count]
            corr_epi_mbar_ptr: cute.struct.MemRange[Int64, self.epi_stage * 2]
            mma_corr_mbar_ptr: cute.struct.MemRange[Int64, self.mma_corr_stage * 2]
            tmem_dealloc_mbar_ptr: cute.struct.MemRange[Int64, 1]
            tmem_holding_buf: Int32
            sO: cute.struct.Align[
                cute.struct.MemRange[self.o_dtype, cute.cosize(o_smem_layout_staged)],
                self.buffer_align_bytes]
            sQ: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, cute.cosize(q_smem_layout_staged)],
                self.buffer_align_bytes]
            sK: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, cute.cosize(k_smem_layout_staged)],
                self.buffer_align_bytes]

            ones: cute.struct.Align[
                cute.struct.MemRange[
                    self.q_dtype,
                    cute.cosize(ones_smem_layout_staged.outer) if self._use_mma_rowsum else 1,
                ], self.buffer_align_bytes]

        self.shared_storage = SharedStorage

        # ViT: bidirectional — no sliding window, no causal masking.
        # Both window sizes are None (is_causal=False) so apply_mask only
        # applies RESIDUAL_MASK for out-of-bounds elements on partial tiles.
        _wsl = None
        _wsr = Int32(0) if cutlass.const_expr(self.is_causal) else None

        self.kernel(
            qk_tiled_mma, pv_tiled_mma,
            tma_atom_q, tma_tensor_q,
            tma_atom_k, tma_tensor_k,
            tma_atom_v, tma_tensor_v,
            tma_atom_o, tma_tensor_o, o,
            cum_seqlen_q, cum_seqlen_k, lse,
            None,
            scale_softmax_log2, scale_softmax, scale_output,
            _wsl, _wsr,
            q_smem_layout_staged, k_smem_layout_staged,
            p_tmem_layout_staged, v_smem_layout_staged,
            o_smem_layout_staged, self.tile_sched_params,
            None, None, None, None,
            rowsum_tiled_mma=rowsum_tiled_mma,
            ones_smem_layout_staged=ones_smem_layout_staged,
        ).launch(
            grid=grid, block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk, stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def __call_paged_ragged__(
        self,
        q_tensor: cute.Tensor,
        kv_cache_pool: cute.Tensor,
        kv_cache_page_list: cute.Tensor,
        o_tensor: cute.Tensor,
        cum_seqlen_k: cute.Tensor,
        window_size_left: Int32,
        attention_scale: Float32,
        scale_q: Float32,
        scale_k: Float32,
        scale_v: Float32,
        inv_scale_o: Float32,
        sm_count: Int32,
        stream: cuda.CUstream,
        cum_seqlen_q: cute.Tensor,
        max_seqlen_q: Int32,
        attention_sinks: cute.Tensor,
        has_attention_sinks: Int32,
    ):
        """LLM FMHA over packed Q/O and a native paged KV cache."""
        self.__call_paged__(
            q_tensor,
            kv_cache_pool,
            kv_cache_page_list,
            o_tensor,
            cum_seqlen_k,
            window_size_left,
            attention_scale,
            scale_q,
            scale_k,
            scale_v,
            inv_scale_o,
            sm_count,
            stream,
            cum_seqlen_q=cum_seqlen_q,
            max_seqlen_q=max_seqlen_q,
            attention_sinks=attention_sinks,
            has_attention_sinks=has_attention_sinks,
        )

    @cute.jit
    def __call_paged__(
        self,
        q_tensor: cute.Tensor,  # (B, S_q, H_q, D) — B,S_q,H_q dynamic; D static
        kv_cache_pool: cute.Tensor,  # logical (num_pages, H_kv, tokens_per_page, D)
        kv_cache_page_list: cute.Tensor,  # (B, 2, max_pages_per_seq) Int32
        o_tensor: cute.Tensor,  # (B, S_q, H_q, D) — same layout as Q
        cum_seqlen_k: cute.Tensor,  # (B+1,) Int32 — cumulative KV sequence lengths
        window_size_left: Int32,
        attention_scale: Float32,
        scale_q: Float32,
        scale_k: Float32,
        scale_v: Float32,
        inv_scale_o: Float32,
        sm_count: Int32,
        stream: cuda.CUstream,
        skip_softmax_count: Optional[cute.Tensor] = None,   # Int32[1]; verify builds only
        total_softmax_count: Optional[cute.Tensor] = None,  # (perf builds pass None ->
                                                            #  const_expr removes atomics)
        skip_softmax_scale_table: Optional[cute.Tensor] = None,  # Int32[2N] (bin, S) pairs; kernel derives per-seq lambda
        skip_softmax_cum_seqlen_k: Optional[cute.Tensor] = None,  # (B+1,) Int32 ACTUAL cumulative KV lengths for
                                                                  # the lookup (cum_seqlen_k may be padded)
        cum_seqlen_q: Optional[cute.Tensor] = None,  # (B+1,) Int32 for packed Q/O
        max_seqlen_q: Optional[Int32] = None,
        attention_sinks: Optional[cute.Tensor] = None,
        has_attention_sinks: Optional[Int32] = None,
    ):
        """LLM FMHA over paged KV cache.

        High-performance paged mode maps one logical K/V tile to one physical
        KV page and keeps the existing TMA load pipeline. Therefore
        tokens_per_page must match the K tile width (128 for these variants).
        The logical pool shape is (P,H,T,D); dynamic strides select the physical
        pool layout, either (P,H,T,D) or (P,T,H,D).

        attention_scale is the absolute model-defined QK^T multiplier.
        """
        assert (skip_softmax_scale_table is not None) == (
            self.skip_softmax_threshold is not None
        ), "pass skip_softmax_scale_table iff the class was built with skip enabled"
        assert (skip_softmax_cum_seqlen_k is not None) == (
            skip_softmax_scale_table is not None
        ), "skip_softmax_cum_seqlen_k accompanies skip_softmax_scale_table"
        assert (cum_seqlen_q is None) == (max_seqlen_q is None), (
            "packed paged FMHA requires cum_seqlen_q and max_seqlen_q together"
        )
        scale_softmax = scale_q * scale_k
        if attention_scale != 1.0:
            scale_softmax *= attention_scale
        scale_softmax_log2 = scale_softmax * self.log2_e
        scale_output = scale_v * inv_scale_o
        is_packed_qkv = cum_seqlen_q is not None
        if cutlass.const_expr(is_packed_qkv):
            total_s_q = q_tensor.layout.shape[0]
            b = cum_seqlen_q.layout.shape[0] - 1
            s_q = max_seqlen_q
            h_q = q_tensor.layout.shape[1]
        else:
            b = q_tensor.layout.shape[0]
            s_q = q_tensor.layout.shape[1]
            h_q = q_tensor.layout.shape[2]
        num_pages = kv_cache_pool.layout.shape[0]
        h_k = kv_cache_pool.layout.shape[1]
        tokens_per_page = kv_cache_pool.layout.shape[2]
        d = self.head_dim

        q_iter = q_tensor.iterator
        kv_pool_iter = kv_cache_pool.iterator
        o_iter = o_tensor.iterator

        h_r = h_q // h_k
        stride_kv_page = kv_cache_pool.layout.stride[0]
        stride_kv_head = kv_cache_pool.layout.stride[1]
        stride_kv_token = kv_cache_pool.layout.stride[2]

        if cutlass.const_expr(is_packed_qkv):
            q_layout = cute.make_layout(
                (total_s_q, d, (h_r, h_k)),
                stride=(d * h_r * h_k, 1, (d, d * h_r)),
            )
            q = cute.make_tensor(q_iter, q_layout)
        else:
            stride_b_qo = h_r * h_k * s_q * d
            q_layout = cute.make_layout(
                (s_q, d, ((h_r, h_k), b)),
                stride=(d * h_r * h_k, 1, ((d, d * h_r), stride_b_qo)),
            )
            q = cute.make_tensor(q_iter, q_layout)
        # Pool K: (tokens_per_page, d, ((h_r, h_k), page)), 0-stride h_r broadcast.
        k_layout = cute.make_layout(
            (tokens_per_page, d, ((h_r, h_k), num_pages)),
            stride=(stride_kv_token, 1, ((0, stride_kv_head), stride_kv_page)),
        )
        k = cute.make_tensor(kv_pool_iter, k_layout)
        # Pool V: (d, tokens_per_page, ((h_r, h_k), page)), 0-stride h_r broadcast.
        v_layout = cute.make_layout(
            (d, tokens_per_page, ((h_r, h_k), num_pages)),
            stride=(1, stride_kv_token, ((0, stride_kv_head), stride_kv_page)),
        )
        v = cute.make_tensor(kv_pool_iter, v_layout)
        if cutlass.const_expr(is_packed_qkv):
            o_layout = cute.make_layout(
                (total_s_q, d, (h_r, h_k)),
                stride=(d * h_r * h_k, 1, (d, d * h_r)),
            )
            o = cute.make_tensor(o_iter, o_layout)
        else:
            o_layout = cute.make_layout(
                (s_q, d, ((h_r, h_k), b)),
                stride=(d * h_r * h_k, 1, ((d, d * h_r), stride_b_qo)),
            )
            o = cute.make_tensor(o_iter, o_layout)
        lse = None
        self.is_packed_qkv = is_packed_qkv

        self.q_dtype = q.element_type
        self.k_dtype = k.element_type
        self.v_dtype = v.element_type
        self.o_dtype = o.element_type

        self.tile_sched_params, grid = fmha_utils.compute_grid(
            cute.shape((s_q, d, ((h_r, h_k), b))),
            self.cta_tiler,
            self.is_persistent,
            sm_count,
        )

        self.q_major_mode = utils.LayoutEnum.from_tensor(q).mma_major_mode()
        self.k_major_mode = utils.LayoutEnum.from_tensor(k).mma_major_mode()
        self.v_major_mode = utils.LayoutEnum.from_tensor(v).mma_major_mode()
        self.o_layout = utils.LayoutEnum.from_tensor(o)

        if cutlass.const_expr(self.q_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of q is not supported")
        if cutlass.const_expr(self.k_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of k is not supported")
        if cutlass.const_expr(self.v_major_mode != tcgen05.OperandMajorMode.MN):
            raise RuntimeError("The layout of v is not supported")
        if cutlass.const_expr(self.q_dtype != self.k_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.k_dtype}")
        if cutlass.const_expr(self.q_dtype != self.v_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.v_dtype}")
        self._setup_attributes(attention_sinks)

        cta_group = tcgen05.CtaGroup.ONE
        p_source = tcgen05.OperandSource.TMEM
        p_major_mode = tcgen05.OperandMajorMode.K
        qk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype, self.q_major_mode, self.k_major_mode,
            self.qk_acc_dtype, cta_group, self.qk_mma_tiler[:2])
        pv_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.v_dtype, p_major_mode, self.v_major_mode,
            self.pv_acc_dtype, cta_group, self.pv_mma_tiler[:2], p_source)

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (qk_tiled_mma.thr_id.shape,),
        )
        self.epi_tile = self.pv_mma_tiler[:2]

        q_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma, self.qk_mma_tiler, self.q_dtype, self.q_stage)
        k_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma, self.qk_mma_tiler, self.k_dtype, self.kv_stage)
        p_tmem_layout_staged = sm100_utils.make_smem_layout_a(
            pv_tiled_mma, self.pv_mma_tiler, self.q_dtype, self.acc_stage)
        v_smem_layout_staged = sm100_utils.make_smem_layout_b(
            pv_tiled_mma, self.pv_mma_tiler, self.v_dtype, self.kv_stage)
        o_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.o_dtype, self.o_layout, self.epi_tile, self.epi_stage)

        tma_load_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(cta_group)
        tma_store_op = cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp()

        q_smem_layout = cute.select(q_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_q, tma_tensor_q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op, q, q_smem_layout, self.qk_mma_tiler,
            qk_tiled_mma, self.cluster_layout_vmnk.shape)

        k_smem_layout = cute.select(k_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_k, tma_tensor_k = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, k, k_smem_layout, self.qk_mma_tiler,
            qk_tiled_mma, self.cluster_layout_vmnk.shape)

        v_smem_layout = cute.select(v_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_v, tma_tensor_v = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, v, v_smem_layout, self.pv_mma_tiler,
            pv_tiled_mma, self.cluster_layout_vmnk.shape)

        o_smem_layout = cute.select(o_smem_layout_staged, mode=[0, 1])
        tma_atom_o, tma_tensor_o = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_store_op, o, o_smem_layout, self.epi_tile)

        q_copy_size = cute.size_in_bytes(self.q_dtype, q_smem_layout)
        k_copy_size = cute.size_in_bytes(self.k_dtype, k_smem_layout)
        self.tma_copy_q_bytes = q_copy_size
        self.tma_copy_kv_bytes = k_copy_size

        rowsum_tiled_mma, ones_smem_layout_staged = self._make_rowsum_setup()

        @cute.struct
        class SharedStorage:
            load_q_mbar_ptr: cute.struct.MemRange[Int64, self.q_stage * 2]
            load_kv_mbar_ptr: cute.struct.MemRange[Int64, self.kv_stage * 2]
            mma_s0_mbar_ptr: cute.struct.MemRange[Int64, self.mma_softmax_stage * 2]
            mma_s1_mbar_ptr: cute.struct.MemRange[Int64, self.mma_softmax_stage * 2]
            s0_corr_mbar_ptr: cute.struct.MemRange[Int64, self.softmax_corr_stage * 2]
            s1_corr_mbar_ptr: cute.struct.MemRange[Int64, self.softmax_corr_stage * 2]
            s0_s1_sequence_mbar_ptr: cute.struct.MemRange[
                Int64, self.softmax_warpgroup_count]
            corr_epi_mbar_ptr: cute.struct.MemRange[Int64, self.epi_stage * 2]
            mma_corr_mbar_ptr: cute.struct.MemRange[Int64, self.mma_corr_stage * 2]
            tmem_dealloc_mbar_ptr: cute.struct.MemRange[Int64, 1]
            tmem_holding_buf: Int32
            # skip-softmax (BLASST): per-warp skip votes exchanged across the 4
            # warps of each softmax warpgroup (Int8 per warp).
            s0_warp_wants_skip_softmax_exchange: cute.struct.MemRange[Int8, 4]
            s1_warp_wants_skip_softmax_exchange: cute.struct.MemRange[Int8, 4]
            sO: cute.struct.Align[
                cute.struct.MemRange[self.o_dtype, cute.cosize(o_smem_layout_staged)],
                self.buffer_align_bytes]
            sQ: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, cute.cosize(q_smem_layout_staged)],
                self.buffer_align_bytes]
            sK: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, cute.cosize(k_smem_layout_staged)],
                self.buffer_align_bytes]

            ones: cute.struct.Align[
                cute.struct.MemRange[
                    self.q_dtype,
                    cute.cosize(ones_smem_layout_staged.outer) if self._use_mma_rowsum else 1,
                ], self.buffer_align_bytes]

        self.shared_storage = SharedStorage

        _wsl = window_size_left if cutlass.const_expr(self.use_sliding_window) else None
        _wsr = Int32(0) if cutlass.const_expr(self.is_causal) else None

        self.kernel(
            qk_tiled_mma, pv_tiled_mma,
            tma_atom_q, tma_tensor_q,
            tma_atom_k, tma_tensor_k,
            tma_atom_v, tma_tensor_v,
            tma_atom_o, tma_tensor_o, o,
            cum_seqlen_q, cum_seqlen_k, lse, kv_cache_page_list,
            scale_softmax_log2, scale_softmax, scale_output,
            _wsl, _wsr,
            q_smem_layout_staged, k_smem_layout_staged,
            p_tmem_layout_staged, v_smem_layout_staged,
            o_smem_layout_staged, self.tile_sched_params,
            skip_softmax_count, total_softmax_count, skip_softmax_scale_table,
            skip_softmax_cum_seqlen_k,
            attention_sinks, has_attention_sinks,
            rowsum_tiled_mma=rowsum_tiled_mma,
            ones_smem_layout_staged=ones_smem_layout_staged,
        ).launch(
            grid=grid, block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk, stream=stream,
            min_blocks_per_mp=1,
        )

    #  GPU device kernel
    @cute.kernel
    def kernel(
        self,
        qk_tiled_mma: cute.TiledMma,
        pv_tiled_mma: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        mQ_qdl: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        mK_kdl: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        mV_dkl: cute.Tensor,
        tma_atom_o: cute.CopyAtom,
        mO_qdl: cute.Tensor,
        mO_gmem: cute.Tensor,
        cum_seqlen_q: Optional[cute.Tensor],
        cum_seqlen_k: Optional[cute.Tensor],
        mLSE: Optional[cute.Tensor],
        kv_cache_page_list: Optional[cute.Tensor],
        scale_softmax_log2: Float32,
        scale_softmax: Float32,
        scale_output: Float32,
        window_size_left: Optional[Int32],
        window_size_right: Optional[Int32],
        q_smem_layout_staged: cute.ComposedLayout,
        k_smem_layout_staged: cute.ComposedLayout,
        p_tmem_layout_staged: cute.ComposedLayout,
        v_smem_layout_staged: cute.ComposedLayout,
        o_smem_layout_staged: cute.ComposedLayout,
        tile_sched_params: fmha_utils.FmhaStaticTileSchedulerParams,
        skip_softmax_count: Optional[cute.Tensor],
        total_softmax_count: Optional[cute.Tensor],
        skip_softmax_scale_table: Optional[cute.Tensor],
        skip_softmax_cum_seqlen_k: Optional[cute.Tensor],
        attention_sinks: Optional[cute.Tensor] = None,
        has_attention_sinks: Optional[Int32] = None,
        rowsum_tiled_mma: Optional[cute.TiledMma] = None,
        ones_smem_layout_staged: Optional[cute.ComposedLayout] = None,
    ):
        """The device kernel implementation of the Fused Multi-Head Attention.

        This kernel coordinates multiple specialized warps to perform different phases of the FMHA computation:
        1. Load warp: Loads Q, K, V data from global memory to shared memory using TMA
        2. MMA warp: Performs matrix multiplications (Q*K^T and P*V)
        3. Softmax warps: Compute softmax normalization on attention scores
        4. Correction warps: Apply adjustments to intermediate results
        5. Epilogue warp: Handles final output transformation and storage

        The kernel implements a complex pipeline with overlapping computation and memory operations,
        using tensor memory access (TMA) for efficient data loading, warp specialization for different
        computation phases, and optional attention masking.

        :param qk_tiled_mma: Tiled MMA for Q*K^T
        :type qk_tiled_mma: cute.TiledMma
        :param pv_tiled_mma: Tiled MMA for P*V
        :type pv_tiled_mma: cute.TiledMma
        :param tma_atom_q: TMA copy atom for query tensor
        :type tma_atom_q: cute.CopyAtom
        :param mQ_qdl: Partitioned query tensor
        :type mQ_qdl: cute.Tensor
        :param tma_atom_k: TMA copy atom for key tensor
        :type tma_atom_k: cute.CopyAtom
        :param mK_kdl: Partitioned key tensor
        :type mK_kdl: cute.Tensor
        :param tma_atom_v: TMA copy atom for value tensor
        :type tma_atom_v: cute.CopyAtom
        :param mV_dkl: Partitioned value tensor
        :type mV_dkl: cute.Tensor
        :param tma_atom_o: TMA copy atom for output tensor
        :type tma_atom_o: cute.CopyAtom
        :param mO_qdl: Partitioned output tensor
        :type mO_qdl: cute.Tensor
        :param scale_softmax_log2: The log2 scale factor for softmax
        :type scale_softmax_log2: Float32
        :param scale_softmax: The scale factor for softmax
        :type scale_softmax: Float32
        :param scale_output: The scale factor for the output
        :type scale_output: Float32
        :param window_size_left: Left-side sliding window size for attention masking.
        :type window_size_left: Optional[Int32]
        :param window_size_right: Right-side sliding window size for attention masking.
        :type window_size_right: Optional[Int32]
        :param q_smem_layout_staged: Shared memory layout for query tensor
        :type q_smem_layout_staged: cute.ComposedLayout
        :param k_smem_layout_staged: Shared memory layout for key tensor
        :type k_smem_layout_staged: cute.ComposedLayout
        :param p_tmem_layout_staged: Tensor memory layout for probability matrix
        :type p_tmem_layout_staged: cute.ComposedLayout
        :param v_smem_layout_staged: Shared memory layout for value tensor
        :type v_smem_layout_staged: cute.ComposedLayout
        :param o_smem_layout_staged: Shared memory layout for output tensor
        :type o_smem_layout_staged: cute.ComposedLayout
        :param tile_sched_params: Scheduling parameters for work distribution
        :type tile_sched_params: fmha_utils.FmhaStaticTileSchedulerParams
        """
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        # coord inside cta
        tidx, _, _ = cute.arch.thread_idx()

        #
        # Prefetch tma desc
        #
        if warp_idx == self.load_warp_id:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_q)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_k)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_v)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_o)

        # Alloc
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        # skip-softmax (BLASST): per-warp skip-vote exchange buffers in SMEM.
        # With threshold=None the whole skip path is compile-time eliminated,
        # keeping the disabled path bit-identical to base.
        s0_warp_wants_skip_softmax_exchange = None
        s1_warp_wants_skip_softmax_exchange = None
        if cutlass.const_expr(self.skip_softmax_threshold is not None):
            s0_warp_wants_skip_softmax_exchange = (
                storage.s0_warp_wants_skip_softmax_exchange.get_tensor(
                    cute.make_layout((4,))
                )
            )
            s1_warp_wants_skip_softmax_exchange = (
                storage.s1_warp_wants_skip_softmax_exchange.get_tensor(
                    cute.make_layout((4,))
                )
            )

        load_q_producer, load_q_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.q_stage,
            producer_group=make_thread_cooperative_group(len([self.load_warp_id])),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            tx_count=self.tma_copy_q_bytes,
            barrier_storage=storage.load_q_mbar_ptr.data_ptr(),
        ).make_participants()
        load_kv_producer, load_kv_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.kv_stage,
            producer_group=make_thread_cooperative_group(len([self.load_warp_id])),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            tx_count=self.tma_copy_kv_bytes,
            barrier_storage=storage.load_kv_mbar_ptr.data_ptr(),
        ).make_participants()
        mma_s0_producer, mma_s0_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.mma_softmax_stage,
            producer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.softmax0_warp_ids)
            ),
            barrier_storage=storage.mma_s0_mbar_ptr.data_ptr(),
        ).make_participants()
        mma_s1_producer, mma_s1_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.mma_softmax_stage,
            producer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.softmax1_warp_ids)
            ),
            barrier_storage=storage.mma_s1_mbar_ptr.data_ptr(),
        ).make_participants()
        s0_corr_producer, s0_corr_consumer = pipeline.PipelineAsync.create(
            num_stages=self.softmax_corr_stage,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.softmax0_warp_ids)
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            barrier_storage=storage.s0_corr_mbar_ptr.data_ptr(),
        ).make_participants()
        s1_corr_producer, s1_corr_consumer = pipeline.PipelineAsync.create(
            num_stages=self.softmax_corr_stage,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.softmax1_warp_ids)
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            barrier_storage=storage.s1_corr_mbar_ptr.data_ptr(),
        ).make_participants()
        corr_epi_producer, corr_epi_consumer = pipeline.PipelineAsync.create(
            num_stages=self.epi_stage,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len([self.epilogue_warp_id])
            ),
            barrier_storage=storage.corr_epi_mbar_ptr.data_ptr(),
        ).make_participants()
        mma_corr_producer, mma_corr_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.mma_corr_stage,
            producer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            barrier_storage=storage.mma_corr_mbar_ptr.data_ptr(),
        ).make_participants()
        s0_s1_sequence_producer, s0_s1_sequence_consumer = (
            pipeline.PipelineAsync.create(
                num_stages=1,
                producer_group=make_thread_cooperative_group(
                    self.threads_per_warp * len(self.softmax0_warp_ids)
                ),
                consumer_group=make_thread_cooperative_group(
                    self.threads_per_warp * len(self.softmax1_warp_ids)
                ),
                barrier_storage=storage.s0_s1_sequence_mbar_ptr.data_ptr(),
            ).make_participants()
        )
        tmem_dealloc_mbar_ptr = storage.tmem_dealloc_mbar_ptr.data_ptr()

        #  Correction & Epilogue & tmem barrier init
        if warp_idx == self.empty_warp_id:
            cute.arch.mbarrier_init(
                tmem_dealloc_mbar_ptr,
                self.threads_per_warp
                * len(
                    (
                        *self.softmax0_warp_ids,
                        *self.softmax1_warp_ids,
                        *self.correction_warp_ids,
                    )
                ),
            )
        cute.arch.mbarrier_init_fence()

        #  Generate smem tensor Q/K/V/O
        # (MMA, MMA_Q, MMA_D, PIPE)
        sQ = storage.sQ.get_tensor(
            q_smem_layout_staged.outer, swizzle=q_smem_layout_staged.inner
        )
        # (MMA, MMA_K, MMA_D, PIPE)
        sK = storage.sK.get_tensor(
            k_smem_layout_staged.outer, swizzle=k_smem_layout_staged.inner
        )
        # (MMA, MMA_K, MMA_D, PIPE)
        # Strip swizzle info to reuse smem
        sV_ptr = cute.recast_ptr(sK.iterator, v_smem_layout_staged.inner)
        sV = cute.make_tensor(sV_ptr, v_smem_layout_staged.outer)
        sO = storage.sO.get_tensor(
            o_smem_layout_staged.outer, swizzle=o_smem_layout_staged.inner
        )
        qk_thr_mma = qk_tiled_mma.get_slice(0)  # default 1sm
        pv_thr_mma = pv_tiled_mma.get_slice(0)  # default 1sm
        tSrQ = qk_thr_mma.make_fragment_A(sQ)
        tSrK = qk_thr_mma.make_fragment_B(sK)
        tOrV = pv_thr_mma.make_fragment_B(sV)
        qk_acc_shape = qk_thr_mma.partition_shape_C(
            (self.qk_mma_tiler[0], self.qk_mma_tiler[1])
        )
        tStS = qk_thr_mma.make_fragment_C(qk_acc_shape)
        pv_acc_shape = pv_thr_mma.partition_shape_C(
            (self.pv_mma_tiler[0], self.pv_mma_tiler[1])
        )
        tOtO = pv_thr_mma.make_fragment_C(pv_acc_shape)

        tStS0 = cute.make_tensor(tStS.iterator + self.tmem_s0_offset, tStS.layout)
        tStS1 = cute.make_tensor(tStS.iterator + self.tmem_s1_offset, tStS.layout)
        tOtO0 = cute.make_tensor(tOtO.iterator + self.tmem_o0_offset, tOtO.layout)
        tOtO1 = cute.make_tensor(tOtO.iterator + self.tmem_o1_offset, tOtO.layout)

        tP = cute.make_tensor(tStS.iterator, p_tmem_layout_staged.outer)
        tOrP = pv_thr_mma.make_fragment_A(tP)[None, None, None, 0]
        tOrP0 = cute.make_tensor(
            tOrP.iterator
            + self.qk_acc_dtype.width // self.q_dtype.width * self.tmem_p0_offset,
            tOrP.layout,
        )
        tOrP1 = cute.make_tensor(
            tOrP.iterator
            + self.qk_acc_dtype.width // self.q_dtype.width * self.tmem_p1_offset,
            tOrP.layout,
        )
        if cutlass.const_expr(self._use_mma_rowsum):
            sOnes = storage.ones.get_tensor(
                ones_smem_layout_staged.outer, swizzle=ones_smem_layout_staged.inner
            )
            sOnes_linear = storage.ones.get_tensor(
                cute.make_layout(cute.cosize(ones_smem_layout_staged.outer))
            )
            for element in cutlass.range(tidx, cute.size(sOnes_linear), self.threads_per_cta):
                sOnes_linear[element] = self.q_dtype(1.0)
            cute.arch.fence_proxy("async.shared", space="cta")
            rowsum_thr_mma = rowsum_tiled_mma.get_slice(0)
            rowsum_ones = rowsum_thr_mma.make_fragment_B(sOnes)[None, None, None, 0]
            rowsum_fragment = rowsum_thr_mma.make_fragment_C(
                rowsum_thr_mma.partition_shape_C(self.rowsum_mma_tiler[:2])
            )
            tRowSum0 = cute.make_tensor(rowsum_fragment.iterator + self._rowsum0_offset, rowsum_fragment.layout)
            tRowSum1 = cute.make_tensor(rowsum_fragment.iterator + self._rowsum1_offset, rowsum_fragment.layout)
        self.cta_sync_barrier.arrive_and_wait()
        # ///////////////////////////////////////////////////////////////////////////////
        #  EMPTY
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.empty_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)

        # ///////////////////////////////////////////////////////////////////////////////
        #  LOAD
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)

            tile_sched = fmha_utils.create_fmha_static_tile_scheduler(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            while work_tile.is_valid_tile:
                curr_block_coord = work_tile.tile_idx
                batch_coord = curr_block_coord[2][1]
                continue_cond = False
                cuseqlen_q = Int32(0)
                seqlen_q = mQ_qdl.shape[0]
                if cutlass.const_expr(cum_seqlen_q is not None):
                    cuseqlen_q = cum_seqlen_q[batch_coord]
                    seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                    continue_cond = not fmha_utils.FmhaStaticTileScheduler.check_valid_work_for_seqlen_q(
                        self.cta_tiler[0],
                        curr_block_coord[0],
                        seqlen_q,
                    )
                if not continue_cond:
                    mQ_qdl_ = mQ_qdl
                    mK_kdl_ = mK_kdl
                    mV_dkl_ = mV_dkl
                    seqlen_k = mK_kdl.shape[0]
                    curr_block_coord_q = curr_block_coord
                    curr_block_coord_kv = curr_block_coord

                    # ViT sector alignment: D-coordinate offset of this work unit's Q/K/V
                    # boxes. curr_block_coord[2][0] is the flat head index (h_r_idx +
                    # h_k_idx * h_r; ViT has h_r == 1) and the head's rows start at
                    # head * ld bytes past a 32 B-aligned token row, so the rows of the
                    # heads with an odd 16 B half-sector are shifted by -shift columns:
                    # those columns are out of bounds (zero-filled, not fetched) and the
                    # 32 B box rows land on sector boundaries.
                    d_off = 0
                    if cutlass.const_expr(self.vit_sector_shift > 0):
                        head_lin = curr_block_coord[2][0]
                        d_off = Int32(0) - (
                            ((head_lin * self.vit_ld_bytes) // 16) % 2
                        ) * self.vit_sector_shift

                    if cutlass.const_expr(cum_seqlen_q is not None):
                        logical_offset_mQ = (
                            cuseqlen_q,
                            d_off,
                            (0, 0),
                        )
                        mQ_qdl_ = cute.domain_offset(logical_offset_mQ, mQ_qdl)
                        curr_block_coord_q = (
                            curr_block_coord[0],
                            curr_block_coord[1],
                            curr_block_coord[2][0],
                        )

                    if cutlass.const_expr(cum_seqlen_k is not None):
                        cuseqlen_k = cum_seqlen_k[batch_coord]
                        seqlen_k = cum_seqlen_k[batch_coord + 1] - cuseqlen_k
                        # kv_cache_page_list is a compile-time constant: None for the
                        # non-paged __call__ and for the ViT __call_vit__ (packed Q and
                        # packed K/V share this offset math), a real tensor for
                        # __call_paged__.
                        if cutlass.const_expr(
                            cum_seqlen_q is not None
                            and kv_cache_page_list is None
                        ):
                            logical_offset_mK = (
                                cuseqlen_k,
                                d_off,
                                (0, 0),
                            )
                            logical_offset_mV = (
                                d_off,
                                cuseqlen_k,
                                (0, 0),
                            )
                            mK_kdl_ = cute.domain_offset(logical_offset_mK, mK_kdl)
                            mV_dkl_ = cute.domain_offset(logical_offset_mV, mV_dkl)
                            curr_block_coord_kv = (
                                curr_block_coord[0],
                                curr_block_coord[1],
                                curr_block_coord[2][0],
                            )

                    # Local tile partition global tensors
                    # (bM, bK, loopM, loopK, loopL)
                    gQ_qdl = cute.flat_divide(
                        mQ_qdl_, cute.select(self.qk_mma_tiler, mode=[0, 2])
                    )
                    tSgQ_qdl = qk_thr_mma.partition_A(gQ_qdl)
                    tQsQ, tQgQ_qdl = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_q,
                        0,  # no multicast
                        cute.make_layout(1),
                        cute.group_modes(sQ, 0, 3),
                        cute.group_modes(tSgQ_qdl, 0, 3),
                    )
                    tQgQ = tQgQ_qdl[None, None, 0, curr_block_coord_q[2]]

                    gK_kdl = cute.flat_divide(
                        mK_kdl_, cute.select(self.qk_mma_tiler, mode=[1, 2])
                    )
                    tSgK_kdl = qk_thr_mma.partition_B(gK_kdl)
                    tKsK, tKgK_kdl = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_k,
                        0,  # no multicast
                        cute.make_layout(1),
                        cute.group_modes(sK, 0, 3),
                        cute.group_modes(tSgK_kdl, 0, 3),
                    )
                    if cutlass.const_expr(kv_cache_page_list is None):
                        tKgK = tKgK_kdl[None, None, 0, curr_block_coord_kv[2]]

                    gV_dkl = cute.flat_divide(
                        mV_dkl_, cute.select(self.pv_mma_tiler, mode=[1, 2])
                    )
                    tSgV_dkl = pv_thr_mma.partition_B(gV_dkl)
                    tVsV, tVgV_dkl = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_v,
                        0,  # no multicast
                        cute.make_layout(1),
                        cute.group_modes(sV, 0, 3),
                        cute.group_modes(tSgV_dkl, 0, 3),
                    )
                    if cutlass.const_expr(kv_cache_page_list is None):
                        tVgV = tVgV_dkl[None, 0, None, curr_block_coord_kv[2]]

                    # Q0
                    q0_coord = 2 * curr_block_coord_q[0]
                    q0_handle = load_q_producer.acquire_and_advance()
                    cute.copy(
                        tma_atom_q,
                        tQgQ[None, q0_coord],
                        tQsQ[None, q0_handle.index],
                        tma_bar_ptr=q0_handle.barrier,
                    )
                    # K0
                    seqlen_kv_loop_start = fmha_utils.FusedMask.get_trip_start(
                        self.mask_type,
                        curr_block_coord,
                        self.cta_tiler,
                        seqlen_q,
                        seqlen_k,
                        window_size_left,
                    )
                    kv_coord = seqlen_kv_loop_start
                    k_handle = load_kv_producer.acquire_and_advance()
                    if cutlass.const_expr(kv_cache_page_list is None):
                        cute.copy(
                            tma_atom_k,
                            tKgK[None, kv_coord],
                            tKsK[None, k_handle.index],
                            tma_bar_ptr=k_handle.barrier,
                        )
                    else:
                        k_page = kv_cache_page_list[batch_coord, 0, kv_coord]
                        k_l_coord = (curr_block_coord[2][0], k_page)
                        tKgK = tKgK_kdl[None, None, 0, k_l_coord]
                        cute.copy(
                            tma_atom_k,
                            tKgK[None, 0],
                            tKsK[None, k_handle.index],
                            tma_bar_ptr=k_handle.barrier,
                        )
                    # Q1
                    q1_coord = q0_coord + 1
                    q1_handle = load_q_producer.acquire_and_advance()
                    cute.copy(
                        tma_atom_q,
                        tQgQ[None, q1_coord],
                        tQsQ[None, q1_handle.index],
                        tma_bar_ptr=q1_handle.barrier,
                    )
                    # V0
                    v_handle = load_kv_producer.acquire_and_advance()
                    if cutlass.const_expr(kv_cache_page_list is None):
                        cute.copy(
                            tma_atom_v,
                            tVgV[None, kv_coord],
                            tVsV[None, v_handle.index],
                            tma_bar_ptr=v_handle.barrier,
                        )
                    else:
                        v_page = kv_cache_page_list[batch_coord, 1, kv_coord]
                        v_l_coord = (curr_block_coord[2][0], v_page)
                        tVgV = tVgV_dkl[None, 0, None, v_l_coord]
                        cute.copy(
                            tma_atom_v,
                            tVgV[None, 0],
                            tVsV[None, v_handle.index],
                            tma_bar_ptr=v_handle.barrier,
                        )
                    kv_coord += 1

                    seqlen_kv_loop_steps = (
                        fmha_utils.FusedMask.get_trip_count(
                            self.mask_type,
                            curr_block_coord,
                            self.cta_tiler,
                            seqlen_q,
                            seqlen_k,
                            window_size_left,
                            window_size_right,
                        )
                        - 1
                    )
                    for i in cutlass.range(0, seqlen_kv_loop_steps, 1, unroll=1):
                        # Ki
                        k_handle = load_kv_producer.acquire_and_advance()
                        if cutlass.const_expr(kv_cache_page_list is None):
                            cute.copy(
                                tma_atom_k,
                                tKgK[None, kv_coord],
                                tKsK[None, k_handle.index],
                                tma_bar_ptr=k_handle.barrier,
                            )
                        else:
                            k_page = kv_cache_page_list[batch_coord, 0, kv_coord]
                            k_l_coord = (curr_block_coord[2][0], k_page)
                            tKgK = tKgK_kdl[None, None, 0, k_l_coord]
                            cute.copy(
                                tma_atom_k,
                                tKgK[None, 0],
                                tKsK[None, k_handle.index],
                                tma_bar_ptr=k_handle.barrier,
                            )
                        # Vi
                        v_handle = load_kv_producer.acquire_and_advance()
                        if cutlass.const_expr(kv_cache_page_list is None):
                            cute.copy(
                                tma_atom_v,
                                tVgV[None, kv_coord],
                                tVsV[None, v_handle.index],
                                tma_bar_ptr=v_handle.barrier,
                            )
                        else:
                            v_page = kv_cache_page_list[batch_coord, 1, kv_coord]
                            v_l_coord = (curr_block_coord[2][0], v_page)
                            tVgV = tVgV_dkl[None, 0, None, v_l_coord]
                            cute.copy(
                                tma_atom_v,
                                tVgV[None, 0],
                                tVsV[None, v_handle.index],
                                tma_bar_ptr=v_handle.barrier,
                            )
                        kv_coord += 1
                    # End of seqlen_kv loop

                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
                # End of persistent scheduler loop

        # ///////////////////////////////////////////////////////////////////////////////
        #  MMA
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)

            # Alloc tmem buffer
            tmem_alloc_cols = Int32(self.tmem_alloc_cols)
            cute.arch.alloc_tmem(tmem_alloc_cols, storage.tmem_holding_buf)
            self.tmem_alloc_barrier.arrive_and_wait()
            tile_sched = fmha_utils.create_fmha_static_tile_scheduler(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            while work_tile.is_valid_tile:
                curr_block_coord = work_tile.tile_idx
                batch_coord = curr_block_coord[2][1]
                continue_cond = False
                seqlen_q = mQ_qdl.shape[0]
                if cutlass.const_expr(cum_seqlen_q is not None):
                    cuseqlen_q = cum_seqlen_q[batch_coord]
                    seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                    continue_cond = not fmha_utils.FmhaStaticTileScheduler.check_valid_work_for_seqlen_q(
                        self.cta_tiler[0],
                        curr_block_coord[0],
                        seqlen_q,
                    )

                if not continue_cond:
                    seqlen_k = mK_kdl.shape[0]
                    if cutlass.const_expr(cum_seqlen_k is not None):
                        cuseqlen_k = cum_seqlen_k[batch_coord]
                        seqlen_k = cum_seqlen_k[batch_coord + 1] - cuseqlen_k

                    # GEMM_QK00 (Q0 * K0 -> S0)
                    # 1. wait for Q0
                    q0_handle = load_q_consumer.wait_and_advance()
                    tSrQ0 = tSrQ[None, None, None, q0_handle.index]
                    # 2. wait for K0
                    k_handle = load_kv_consumer.wait_and_advance()
                    tSrK0 = tSrK[None, None, None, k_handle.index]
                    # 3. acquire empty S0 buffer
                    s0_handle = mma_s0_producer.acquire_and_advance()
                    # 4. gemm
                    num_kphases = cute.size(tSrQ0, mode=[2])
                    for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                        kphase_coord = (None, None, kphase_idx)
                        qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                        cute.gemm(
                            qk_tiled_mma,
                            tStS0,
                            tSrQ0[kphase_coord],
                            tSrK0[kphase_coord],
                            tStS0,
                        )
                    # 5. release S0
                    s0_handle.commit()
                    # End of GEMM (Q0 * K0 -> S0)

                    # GEMM_QK10 (Q1 * K0 -> S1), K0 is ready in GEMM_QK00
                    # 1. wait for Q1
                    q1_handle = load_q_consumer.wait_and_advance()
                    tSrQ1 = tSrQ[None, None, None, q1_handle.index]
                    # 2. acquire empty S1
                    s1_handle = mma_s1_producer.acquire_and_advance()
                    # 3. gemm
                    num_kphases = cute.size(tSrQ1, mode=[2])
                    for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                        kphase_coord = (None, None, kphase_idx)
                        qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                        cute.gemm(
                            qk_tiled_mma,
                            tStS1,
                            tSrQ1[kphase_coord],
                            tSrK0[kphase_coord],
                            tStS1,
                        )
                    # 4. release S1
                    s1_handle.commit()
                    # 5. release K0
                    k_handle.release()
                    # End of GEMM (Q1 * K0 -> S1)
                    # Note: Q0 & Q1 are still needed in the seqlen_kv loop
                    # so we need to release them after the seqlen_kv loop

                    # GEMM_PV00 (P0 * V0 -> O0_partial), O0 needs to be accumulated in the seqlen_kv loop
                    # 1. wait for V0
                    v_handle = load_kv_consumer.wait_and_advance()
                    tOrVi = tOrV[None, None, None, v_handle.index]
                    # 2. acquire corrected O0_partial
                    # Note: acquire corr first to take it out of the critical
                    # path since softmax takes longer
                    o0_handle = mma_corr_producer.acquire_and_advance()
                    # 3. acquire P0
                    # this acquire returns the ownership of all of S0 to the mma warp
                    # including the P0 part (inplaced in S0)
                    s0_handle = mma_s0_producer.acquire_and_advance()
                    # 4. gemm (block 0 is never skipped — running max starts at
                    #    -inf so no valid row can vote skip; this always
                    #    initializes O0.)
                    num_kphases = cute.size(tOrP0, mode=[2])
                    skip_pv = False
                    if cutlass.const_expr(self.skip_softmax_threshold is not None):
                        if not skip_pv:
                            for kphase_idx in cutlass.range(
                                num_kphases, unroll_full=True
                            ):
                                kphase_coord = (None, None, kphase_idx)
                                pv_tiled_mma.set(
                                    tcgen05.Field.ACCUMULATE, kphase_idx != 0
                                )
                                cute.gemm(
                                    pv_tiled_mma,
                                    tOtO0,
                                    tOrP0[kphase_coord],
                                    tOrVi[kphase_coord],
                                    tOtO0,
                                )
                    else:
                        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                            kphase_coord = (None, None, kphase_idx)
                            pv_tiled_mma.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                            cute.gemm(
                                pv_tiled_mma,
                                tOtO0,
                                tOrP0[kphase_coord],
                                tOrVi[kphase_coord],
                                tOtO0,
                            )
                    # 5. release accumulated O0_partial
                    if cutlass.const_expr(self._use_mma_rowsum):
                        self._mma_probability_sum(rowsum_tiled_mma, tRowSum0, tOrP0, rowsum_ones)
                    o0_handle.commit()
                    # End of GEMM_PV00 (P0 * V0 -> O0_partial)

                    seqlen_kv_loop_steps = (
                        fmha_utils.FusedMask.get_trip_count(
                            self.mask_type,
                            curr_block_coord,
                            self.cta_tiler,
                            seqlen_q,
                            seqlen_k,
                            window_size_left,
                            window_size_right,
                        )
                        - 1
                    )

                    # O1 hasn't been accumulated yet, its first MMA calculation doesn't need to accumulate
                    pv_whether_acc = False
                    for i in cutlass.range(0, seqlen_kv_loop_steps, 1, unroll=1):
                        # GEMM_QK0i (Q0 * Ki -> S0)
                        # 1. wait for Ki
                        k_handle = load_kv_consumer.wait_and_advance()
                        tSrKi = tSrK[None, None, None, k_handle.index]
                        # 2. gemm
                        inner_num_kphases = cute.size(tSrQ0, mode=[2])
                        for kphase_idx in cutlass.range(
                            inner_num_kphases, unroll_full=True
                        ):
                            kphase_coord = (None, None, kphase_idx)
                            qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                            cute.gemm(
                                qk_tiled_mma,
                                tStS0,
                                tSrQ0[kphase_coord],
                                tSrKi[kphase_coord],
                                tStS0,
                            )
                        # 3. release S0
                        s0_handle.commit()
                        # End of GEMM_QK0i (Q0 * Ki -> S0)

                        # GEMM_PV1(i-1) (P1 * V(i-1) -> O1_partial), V(i-1) is ready in GEMM_PV0(i-1)
                        # 1. acquire corrected O1_partial
                        o1_handle = mma_corr_producer.acquire_and_advance()
                        # 2. acquire P1
                        s1_handle = mma_s1_producer.acquire_and_advance()
                        # 3. gemm
                        inner_num_kphases = cute.size(tOrP0, mode=[2])
                        skip_pv = False
                        if cutlass.const_expr(self.skip_softmax_threshold is not None):
                            skip_pv = fmha_utils.get_skip_softmax_flag(
                                s1_warp_wants_skip_softmax_exchange
                            )
                            if not skip_pv:
                                for kphase_idx in cutlass.range(
                                    inner_num_kphases, unroll_full=True
                                ):
                                    kphase_coord = (None, None, kphase_idx)
                                    pv_tiled_mma.set(
                                        tcgen05.Field.ACCUMULATE,
                                        pv_whether_acc or kphase_idx != 0,
                                    )
                                    cute.gemm(
                                        pv_tiled_mma,
                                        tOtO1,
                                        tOrP1[kphase_coord],
                                        tOrVi[kphase_coord],
                                        tOtO1,
                                    )
                            # O1 is accumulated from here on (block 0 never skips,
                            # so O1 is always initialized before any skip).
                            pv_whether_acc = True
                        else:
                            for kphase_idx in cutlass.range(
                                inner_num_kphases, unroll_full=True
                            ):
                                kphase_coord = (None, None, kphase_idx)
                                pv_tiled_mma.set(
                                    tcgen05.Field.ACCUMULATE, pv_whether_acc
                                )
                                cute.gemm(
                                    pv_tiled_mma,
                                    tOtO1,
                                    tOrP1[kphase_coord],
                                    tOrVi[kphase_coord],
                                    tOtO1,
                                )
                                pv_whether_acc = True
                        # 4. release accumulated O1_partial
                        if cutlass.const_expr(self._use_mma_rowsum):
                            self._mma_probability_sum(rowsum_tiled_mma, tRowSum1, tOrP1, rowsum_ones)
                        o1_handle.commit()
                        # 5. release V(i-1)
                        v_handle.release()
                        # End of GEMM_PV1(i-1) (P1 * V(i-1) -> O1_partial)

                        # GEMM_QK1i (Q1 * Ki -> S1), Q1 is ready in GEMM_QK10; Ki is ready in GEMM_QK0i
                        # 1. gemm
                        inner_num_kphases = cute.size(tSrQ1, mode=[2])
                        for kphase_idx in cutlass.range(
                            inner_num_kphases, unroll_full=True
                        ):
                            kphase_coord = (None, None, kphase_idx)
                            qk_tiled_mma.set(tcgen05.Field.ACCUMULATE, kphase_idx != 0)
                            cute.gemm(
                                qk_tiled_mma,
                                tStS1,
                                tSrQ1[kphase_coord],
                                tSrKi[kphase_coord],
                                tStS1,
                            )
                        s1_handle.commit()
                        # 2. release Ki
                        k_handle.release()
                        # End of GEMM_QK1i (Q1 * Ki -> S1)

                        # GEMM_PV0i (P0 * Vi -> O0_partial)
                        # 1. wait for Vi
                        v_handle = load_kv_consumer.wait_and_advance()
                        tOrVi = tOrV[None, None, None, v_handle.index]
                        # 2. acquire corrected O0_partial
                        o0_handle = mma_corr_producer.acquire_and_advance()
                        # 3. acquire P0
                        s0_handle = mma_s0_producer.acquire_and_advance()
                        # 4. gemm
                        inner_num_kphases = cute.size(tOrP0, mode=[2])
                        skip_pv = False
                        if cutlass.const_expr(self.skip_softmax_threshold is not None):
                            skip_pv = fmha_utils.get_skip_softmax_flag(
                                s0_warp_wants_skip_softmax_exchange
                            )
                            if not skip_pv:
                                for kphase_idx in cutlass.range(
                                    inner_num_kphases, unroll_full=True
                                ):
                                    kphase_coord = (None, None, kphase_idx)
                                    pv_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                    cute.gemm(
                                        pv_tiled_mma,
                                        tOtO0,
                                        tOrP0[kphase_coord],
                                        tOrVi[kphase_coord],
                                        tOtO0,
                                    )
                        else:
                            for kphase_idx in cutlass.range(
                                inner_num_kphases, unroll_full=True
                            ):
                                kphase_coord = (None, None, kphase_idx)
                                pv_tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                                cute.gemm(
                                    pv_tiled_mma,
                                    tOtO0,
                                    tOrP0[kphase_coord],
                                    tOrVi[kphase_coord],
                                    tOtO0,
                                )
                        # 5. release accumulated O0_partial
                        if cutlass.const_expr(self._use_mma_rowsum):
                            self._mma_probability_sum(rowsum_tiled_mma, tRowSum0, tOrP0, rowsum_ones)
                        o0_handle.commit()
                        # End of GEMM_PV0i (P0 * Vi -> O0_partial)
                    # End of seqlen_kv loop

                    # release Q0 & Q1
                    q0_handle.release()
                    q1_handle.release()

                    # GEMM_PV1(i_end) (P1 * Vi_end -> O1)
                    # 1. acquire corrected O1_partial
                    o1_handle = mma_corr_producer.acquire_and_advance()
                    # 2. acquire P1
                    s1_handle = mma_s1_producer.acquire_and_advance()
                    # 3. gemm
                    num_kphases = cute.size(tOrP1, mode=[2])
                    skip_pv = False
                    if cutlass.const_expr(self.skip_softmax_threshold is not None):
                        skip_pv = fmha_utils.get_skip_softmax_flag(
                            s1_warp_wants_skip_softmax_exchange
                        )
                        if not skip_pv:
                            for kphase_idx in cutlass.range(
                                num_kphases, unroll_full=True
                            ):
                                kphase_coord = (None, None, kphase_idx)
                                pv_tiled_mma.set(
                                    tcgen05.Field.ACCUMULATE,
                                    pv_whether_acc or kphase_idx != 0,
                                )
                                cute.gemm(
                                    pv_tiled_mma,
                                    tOtO1,
                                    tOrP1[kphase_coord],
                                    tOrVi[kphase_coord],
                                    tOtO1,
                                )
                        pv_whether_acc = True
                    else:
                        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                            kphase_coord = (None, None, kphase_idx)
                            pv_tiled_mma.set(tcgen05.Field.ACCUMULATE, pv_whether_acc)
                            cute.gemm(
                                pv_tiled_mma,
                                tOtO1,
                                tOrP1[kphase_coord],
                                tOrVi[kphase_coord],
                                tOtO1,
                            )
                            pv_whether_acc = True
                    # 4. commit accumulated O1
                    if cutlass.const_expr(self._use_mma_rowsum):
                        self._mma_probability_sum(rowsum_tiled_mma, tRowSum1, tOrP1, rowsum_ones)
                    o1_handle.commit()
                    # 5. release Vi_end
                    v_handle.release()
                    # End of GEMM_PV1(i_end) (P1 * Vi_end -> O1)

                    # Commit S0 and S1
                    s0_handle.commit()
                    s1_handle.commit()

                # Advance to next tile
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            # End of persistent scheduler loop

            # dealloc tmem buffer
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.mbarrier_wait(tmem_dealloc_mbar_ptr, 0)
            tmem_alloc_cols = Int32(self.tmem_alloc_cols)
            #  Retrieving tmem ptr and make acc
            tmem_ptr = cute.arch.retrieve_tmem_ptr(
                Float32,
                alignment=16,
                ptr_to_buffer_holding_addr=storage.tmem_holding_buf,
            )
            cute.arch.dealloc_tmem(tmem_ptr, tmem_alloc_cols)

        # ///////////////////////////////////////////////////////////////////////////////
        #  Epilogue
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.epilogue_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            tile_sched = fmha_utils.create_fmha_static_tile_scheduler(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            while work_tile.is_valid_tile:
                curr_block_coord = work_tile.tile_idx
                batch_coord = curr_block_coord[2][1]
                continue_cond = False
                cuseqlen_q = Int32(0)
                seqlen_q = mQ_qdl.shape[0]

                if cutlass.const_expr(cum_seqlen_q is not None):
                    cuseqlen_q = cum_seqlen_q[batch_coord]
                    seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                    continue_cond = not fmha_utils.FmhaStaticTileScheduler.check_valid_work_for_seqlen_q(
                        self.cta_tiler[0],
                        curr_block_coord[0],
                        seqlen_q,
                    )
                if not continue_cond:
                    is_last_sequence = False
                    curr_block_coord_o = curr_block_coord
                    mO_qdl_ = mO_qdl
                    mO_gmem_ = mO_gmem
                    if cutlass.const_expr(cum_seqlen_q is not None):
                        # True when this sequence ends exactly at the end of the packed
                        # O buffer -> its tail tile's overhang is past o.shape[0], so a
                        # full-tile TMA store is masked out of bounds by the descriptor.
                        is_last_sequence = cuseqlen_q + seqlen_q == mO_qdl.shape[0]
                        logical_offset_mO = (
                            cuseqlen_q,
                            0,
                            (0, 0),
                        )
                        mO_qdl_ = cute.domain_offset(logical_offset_mO, mO_qdl_)
                        mO_gmem_ = cute.domain_offset(logical_offset_mO, mO_gmem_)
                        curr_block_coord_o = (
                            curr_block_coord[0],
                            curr_block_coord[1],
                            curr_block_coord[2][0],
                        )

                    o0_coord = 2 * curr_block_coord_o[0]
                    o1_coord = o0_coord + 1
                    gO_qdl = cute.flat_divide(
                        mO_qdl_, cute.select(self.pv_mma_tiler, mode=[0, 1])
                    )
                    gO = gO_qdl[None, None, None, 0, curr_block_coord_o[2]]
                    tOsO, tOgO = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_o,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sO, 0, 2),
                        cute.group_modes(gO, 0, 2),
                    )

                    # O0 O1 using the same pipeline
                    # wait from corr, issue tma store on smem
                    # O0
                    # 1. wait for O0 final
                    o0_handle = corr_epi_consumer.wait_and_advance()
                    # 2. copy O0 to gmem
                    o0_row = o0_coord * self.epi_tile[0]
                    # Full tile (all epi_tile[0] rows valid) -> always TMA.
                    o0_use_tma = o0_row + self.epi_tile[0] <= seqlen_q
                    # Promote a PARTIAL tile to TMA only for the last sequence. The
                    # TMA store descriptor (make_tiled_tma_atom over `o`) carries the
                    # output tensor's global bounds and masks any access past them in
                    # hardware. For the last sequence seqlen_q == o.shape[0], so the
                    # tile's overhang rows (>= seqlen_q) fall outside the descriptor
                    # and are dropped -> safe to use the cheap full-tile TMA.
                    # For a non-last sequence the overhang rows are still inside `o`
                    # (they are the next sequence's rows in the packed buffer), so TMA
                    # would overwrite them -> not promoted; handled by store_o_tail below.
                    if (
                        not o0_use_tma
                        and is_last_sequence
                        and o0_row < seqlen_q
                    ):
                        o0_use_tma = True
                    if o0_use_tma:
                        cute.copy(tma_atom_o, tOsO[None, 0], tOgO[None, o0_coord])
                        cute.arch.cp_async_bulk_commit_group()
                    else:
                        self.store_o_tail(
                            sO, mO_gmem_, o0_row, seqlen_q, curr_block_coord_o[2], 0
                        )
                    # O1
                    # 1. wait for O1 final
                    o1_handle = corr_epi_consumer.wait_and_advance()
                    # 2. copy O1 to gmem
                    o1_row = o1_coord * self.epi_tile[0]
                    o1_use_tma = o1_row + self.epi_tile[0] <= seqlen_q
                    # Same partial-tile promotion as O0: last-sequence overhang is
                    # masked out of bounds by the TMA descriptor, so it's safe to TMA.
                    if (
                        not o1_use_tma
                        and is_last_sequence
                        and o1_row < seqlen_q
                    ):
                        o1_use_tma = True
                    if o1_use_tma:
                        cute.copy(tma_atom_o, tOsO[None, 1], tOgO[None, o1_coord])
                        cute.arch.cp_async_bulk_commit_group()
                    elif o1_row < seqlen_q:
                        # Partial tile: some rows valid -> predicated tail store.
                        self.store_o_tail(
                            sO, mO_gmem_, o1_row, seqlen_q, curr_block_coord_o[2], 1
                        )
                    # else: o1_row >= seqlen_q -> O1 tile is entirely OOB padding (e.g. ViT
                    # seqlen_q <= mma_tiler[0]); nothing to store. The corr->epi token was
                    # already consumed via wait_and_advance() above and o1_handle is
                    # released below, so the pipeline handshake is unchanged. This elides a
                    # no-op store_o_tail loop (epi_tile[0]*epi_tile[1] elements, every row
                    # failing global_row < seqlen_q) from the epilogue completion tail.

                    # Ensure O0 buffer is ready to be released
                    if o0_use_tma:
                        if o1_use_tma:
                            cute.arch.cp_async_bulk_wait_group(1, read=True)
                        else:
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                    o0_handle.release()
                    # Ensure O1 buffer is ready to be released
                    if o1_use_tma:
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    o1_handle.release()

                # Advance to next tile
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            # End of persistent scheduler loop

        # ///////////////////////////////////////////////////////////////////////////////
        #  Softmax0
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx < self.softmax1_warp_ids[0]:
            # increase register after decreasing
            cute.arch.setmaxregister_increase(self.num_regs_softmax)

            self.softmax(
                stage=0,
                seqlen_k=mK_kdl.shape[0],
                seqlen_q=mQ_qdl.shape[0],
                cum_seqlen_q=cum_seqlen_q,
                cum_seqlen_k=cum_seqlen_k,
                scale_softmax_log2=scale_softmax_log2,
                qk_thr_mma=qk_thr_mma,
                tStS=tStS,
                tStSi=tStS0,
                window_size_left=window_size_left,
                window_size_right=window_size_right,
                mma_si_consumer=mma_s0_consumer,
                si_corr_producer=s0_corr_producer,
                s0_s1_sequence_consumer=s0_s1_sequence_consumer,
                s0_s1_sequence_producer=s0_s1_sequence_producer,
                tile_sched_params=tile_sched_params,
                skip_softmax_scale_table=skip_softmax_scale_table,
                skip_softmax_cum_seqlen_k=skip_softmax_cum_seqlen_k,
                warp_wants_skip_softmax_exchange=s0_warp_wants_skip_softmax_exchange,
                skip_softmax_count=skip_softmax_count,
                total_softmax_count=total_softmax_count,
            )
            cute.arch.mbarrier_arrive(tmem_dealloc_mbar_ptr)

        # ///////////////////////////////////////////////////////////////////////////////
        #  Softmax1
        # ///////////////////////////////////////////////////////////////////////////////
        if (
            warp_idx < self.correction_warp_ids[0]
            and warp_idx >= self.softmax1_warp_ids[0]
        ):
            # increase register after decreasing
            cute.arch.setmaxregister_increase(self.num_regs_softmax)

            self.softmax(
                stage=1,
                seqlen_k=mK_kdl.shape[0],
                seqlen_q=mQ_qdl.shape[0],
                cum_seqlen_q=cum_seqlen_q,
                cum_seqlen_k=cum_seqlen_k,
                scale_softmax_log2=scale_softmax_log2,
                qk_thr_mma=qk_thr_mma,
                tStS=tStS,
                tStSi=tStS1,
                window_size_left=window_size_left,
                window_size_right=window_size_right,
                mma_si_consumer=mma_s1_consumer,
                si_corr_producer=s1_corr_producer,
                s0_s1_sequence_consumer=s0_s1_sequence_consumer,
                s0_s1_sequence_producer=s0_s1_sequence_producer,
                tile_sched_params=tile_sched_params,
                skip_softmax_scale_table=skip_softmax_scale_table,
                skip_softmax_cum_seqlen_k=skip_softmax_cum_seqlen_k,
                warp_wants_skip_softmax_exchange=s1_warp_wants_skip_softmax_exchange,
                skip_softmax_count=skip_softmax_count,
                total_softmax_count=total_softmax_count,
            )
            cute.arch.mbarrier_arrive(tmem_dealloc_mbar_ptr)

        # ///////////////////////////////////////////////////////////////////////////////
        #  Correction
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx >= self.correction_warp_ids[0] and warp_idx < self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_correction)

            cS = cute.make_identity_tensor((self.qk_mma_tiler[0], self.qk_mma_tiler[1]))
            tScS = qk_thr_mma.partition_C(cS)

            tStS_vec_layout = cute.composition(tStS.layout, cute.make_layout((128, 2)))

            tStS_vec0 = cute.make_tensor(
                tStS.iterator + self.tmem_vec0_offset, tStS_vec_layout
            )
            tStS_vec1 = cute.make_tensor(
                tStS.iterator + self.tmem_vec1_offset, tStS_vec_layout
            )

            tScS_vec_layout = cute.composition(tScS.layout, cute.make_layout((128, 2)))
            tScS_vec = cute.make_tensor(tScS.iterator, tScS_vec_layout)

            tmem_load_v_atom = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(2)),
                self.qk_acc_dtype,
            )

            tiled_tmem_load_vec = tcgen05.make_tmem_copy(tmem_load_v_atom, tStS_vec0)
            thread_idx = tidx % (self.threads_per_warp * len(self.correction_warp_ids))
            thr_tmem_load_vec = tiled_tmem_load_vec.get_slice(thread_idx)

            tTMEM_LOAD_VECtS0 = thr_tmem_load_vec.partition_S(tStS_vec0)
            tTMEM_LOAD_VECtS1 = thr_tmem_load_vec.partition_S(tStS_vec1)
            if cutlass.const_expr(self._use_mma_rowsum):
                tRowSum_vec0 = cute.make_tensor(tStS.iterator + self._rowsum0_offset, tStS_vec_layout)
                tRowSum_vec1 = cute.make_tensor(tStS.iterator + self._rowsum1_offset, tStS_vec_layout)
                tTMEM_ROW_SUM0 = thr_tmem_load_vec.partition_S(tRowSum_vec0)
                tTMEM_ROW_SUM1 = thr_tmem_load_vec.partition_S(tRowSum_vec1)
            tTMEM_LOAD_VECcS = thr_tmem_load_vec.partition_D(tScS_vec)

            tile_sched = fmha_utils.create_fmha_static_tile_scheduler(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            while work_tile.is_valid_tile:
                curr_block_coord = work_tile.tile_idx
                curr_block_coord_lse = curr_block_coord
                batch_coord = curr_block_coord[2][1]
                seqlen_k = mK_kdl.shape[0]
                continue_cond = False
                cuseqlen_q = Int32(0)
                seqlen_q = mQ_qdl.shape[0]

                if cutlass.const_expr(cum_seqlen_q is not None):
                    cuseqlen_q = cum_seqlen_q[batch_coord]
                    seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                    # for varlen LSE, batch == 1
                    curr_block_coord_lse = (
                        curr_block_coord[0],
                        curr_block_coord[1],
                        (curr_block_coord[2][0], 0),
                    )
                    continue_cond = not fmha_utils.FmhaStaticTileScheduler.check_valid_work_for_seqlen_q(
                        self.cta_tiler[0],
                        curr_block_coord[0],
                        seqlen_q,
                    )

                if not continue_cond:
                    row_idx = (
                        curr_block_coord[0] * self.cta_tiler[0] + tTMEM_LOAD_VECcS[0][0]
                    )
                    if cutlass.const_expr(cum_seqlen_k is not None):
                        cuseqlen_k = cum_seqlen_k[batch_coord]
                        seqlen_k = cum_seqlen_k[batch_coord + 1] - cuseqlen_k
                    # ViT sector alignment: the load warp shifted this head's V rows by
                    # `shift` columns, so the valid O columns sit at TMEM columns
                    # shift..shift+d-1. The rescale below still covers the whole tile
                    # (the zero columns stay zero); only the final epilogue read moves:
                    # it covers columns shift..shift+K-1 of the padded K-wide tile, i.e.
                    # `shift` columns past the accumulator into the gap before the next
                    # O slot (bounds checked in __call_vit__). Those columns land in smem
                    # O[d..K-1], which the TMA store drops (descriptor extent d).
                    tOtO0_epi = tOtO0
                    tOtO1_epi = tOtO1
                    if cutlass.const_expr(self.vit_sector_shift > 0):
                        head_lin = curr_block_coord[2][0]
                        o_col_shift = (
                            ((head_lin * self.vit_ld_bytes) // 16) % 2
                        ) * self.vit_sector_shift
                        tOtO0_epi = cute.make_tensor(tOtO0.iterator + o_col_shift, tOtO0.layout)
                        tOtO1_epi = cute.make_tensor(tOtO1.iterator + o_col_shift, tOtO1.layout)
                    if cutlass.const_expr(self._use_mma_rowsum):
                        running_sum0 = Float32(0.0)
                        running_sum1 = Float32(0.0)
                    # Ignore first signal from softmax as no correction is required
                    vec0_handle = s0_corr_consumer.wait_and_advance()
                    vec0_handle.release()
                    vec1_handle = s1_corr_consumer.wait_and_advance()

                    seqlen_kv_loop_steps = (
                        fmha_utils.FusedMask.get_trip_count(
                            self.mask_type,
                            curr_block_coord,
                            self.cta_tiler,
                            seqlen_q,
                            seqlen_k,
                            window_size_left,
                            window_size_right,
                        )
                        - 1
                    )
                    for i in cutlass.range(0, seqlen_kv_loop_steps, 1, unroll=1):
                        # wait for vec0 (row_wise current max & previous max)
                        vec0_handle = s0_corr_consumer.wait_and_advance()
                        tTMEM_LOAD_VECrS = cute.make_rmem_tensor(
                            tTMEM_LOAD_VECcS.shape, self.qk_acc_dtype
                        )
                        cute.copy(
                            tiled_tmem_load_vec, tTMEM_LOAD_VECtS0, tTMEM_LOAD_VECrS
                        )
                        scale_ = scale_softmax_log2 * (
                            tTMEM_LOAD_VECrS[0] - tTMEM_LOAD_VECrS[1]
                        )
                        scale = cute.math.exp2(scale_, fastmath=True)
                        # wait for o0
                        o0_handle = mma_corr_consumer.wait_and_advance()
                        if cutlass.const_expr(self._use_mma_rowsum):
                            rRowSum = cute.make_rmem_tensor(tTMEM_LOAD_VECcS.shape, Float32)
                            cute.copy(tiled_tmem_load_vec, tTMEM_ROW_SUM0, rRowSum)
                            running_sum0 = (running_sum0 + rRowSum[0]) * scale
                            cute.arch.fence_view_async_tmem_load()
                        self._correction_rescale_unless_identity(pv_thr_mma, tOtO0, scale)
                        # release vec1 & o0
                        vec1_handle.release()
                        cute.arch.fence_view_async_tmem_store()
                        o0_handle.release()

                        # wait for vec1 (row_wise current max & previous max)
                        vec1_handle = s1_corr_consumer.wait_and_advance()
                        cute.copy(
                            tiled_tmem_load_vec, tTMEM_LOAD_VECtS1, tTMEM_LOAD_VECrS
                        )
                        scale_ = scale_softmax_log2 * (
                            tTMEM_LOAD_VECrS[0] - tTMEM_LOAD_VECrS[1]
                        )
                        scale = cute.math.exp2(scale_, fastmath=True)
                        o1_handle = mma_corr_consumer.wait_and_advance()
                        if cutlass.const_expr(self._use_mma_rowsum):
                            rRowSum = cute.make_rmem_tensor(tTMEM_LOAD_VECcS.shape, Float32)
                            cute.copy(tiled_tmem_load_vec, tTMEM_ROW_SUM1, rRowSum)
                            running_sum1 = (running_sum1 + rRowSum[0]) * scale
                            cute.arch.fence_view_async_tmem_load()
                        self._correction_rescale_unless_identity(pv_thr_mma, tOtO1, scale)
                        vec0_handle.release()
                        cute.arch.fence_view_async_tmem_store()
                        o1_handle.release()
                    # End of seqlen_corr_loop_steps
                    vec1_handle.release()

                    # wait for vec0 (row_wise global sum)
                    vec0_handle = s0_corr_consumer.wait_and_advance()
                    tTMEM_LOAD_VECrS = cute.make_rmem_tensor(
                        tTMEM_LOAD_VECcS.shape, self.qk_acc_dtype
                    )
                    cute.copy(tiled_tmem_load_vec, tTMEM_LOAD_VECtS0, tTMEM_LOAD_VECrS)
                    cute.arch.fence_view_async_tmem_load()
                    vec0_handle.release()
                    # wait for o0
                    o0_handle = mma_corr_consumer.wait_and_advance()
                    if cutlass.const_expr(self._use_mma_rowsum):
                        rRowSum = cute.make_rmem_tensor(tTMEM_LOAD_VECcS.shape, Float32)
                        cute.copy(tiled_tmem_load_vec, tTMEM_ROW_SUM0, rRowSum)
                        tTMEM_LOAD_VECrS[0] = running_sum0 + rRowSum[0]
                        cute.arch.fence_view_async_tmem_load()
                    o0_final_handle = corr_epi_producer.acquire_and_advance()
                    self.correction_epilog(
                        pv_thr_mma,
                        tOtO0_epi,
                        mLSE,
                        tTMEM_LOAD_VECrS,
                        row_idx,
                        cuseqlen_q,
                        seqlen_q,
                        curr_block_coord_lse,
                        scale_softmax,
                        scale_output / tTMEM_LOAD_VECrS[0],
                        sO[None, None, 0],
                        attention_sinks=attention_sinks,
                        has_attention_sinks=has_attention_sinks,
                    )
                    o0_handle.release()
                    o0_final_handle.commit()

                    # wait for vec1 (row_wise global sum)
                    vec1_handle = s1_corr_consumer.wait_and_advance()
                    cute.copy(tiled_tmem_load_vec, tTMEM_LOAD_VECtS1, tTMEM_LOAD_VECrS)
                    cute.arch.fence_view_async_tmem_load()
                    vec1_handle.release()
                    # wait for o1
                    o1_handle = mma_corr_consumer.wait_and_advance()
                    if cutlass.const_expr(self._use_mma_rowsum):
                        rRowSum = cute.make_rmem_tensor(tTMEM_LOAD_VECcS.shape, Float32)
                        cute.copy(tiled_tmem_load_vec, tTMEM_ROW_SUM1, rRowSum)
                        tTMEM_LOAD_VECrS[0] = running_sum1 + rRowSum[0]
                        cute.arch.fence_view_async_tmem_load()
                    o1_final_handle = corr_epi_producer.acquire_and_advance()
                    row_idx += self.qk_mma_tiler[0]
                    self.correction_epilog(
                        pv_thr_mma,
                        tOtO1_epi,
                        mLSE,
                        tTMEM_LOAD_VECrS,
                        row_idx,
                        cuseqlen_q,
                        seqlen_q,
                        curr_block_coord_lse,
                        scale_softmax,
                        scale_output / tTMEM_LOAD_VECrS[0],
                        sO[None, None, 1],
                        attention_sinks=attention_sinks,
                        has_attention_sinks=has_attention_sinks,
                    )
                    o1_handle.release()
                    o1_final_handle.commit()
                # Advance to next tile
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            # End of persistent scheduler loop
            cute.arch.mbarrier_arrive(tmem_dealloc_mbar_ptr)
        return

    @cute.jit
    def store_o_tail(
        self,
        sO: cute.Tensor,
        mO_gmem: cute.Tensor,
        row_start: Int32,
        seqlen_q: Int32,
        head_coord: cute.Coord,
        stage: cutlass.Constexpr,
    ):
        """Predicated O tile store for packed-varlen sequence tails."""
        tidx, _, _ = cute.arch.thread_idx()
        lane_idx = tidx % self.threads_per_warp
        valid_rows = seqlen_q - row_start
        if valid_rows > self.epi_tile[0]:
            valid_rows = self.epi_tile[0]
        if valid_rows > 0:
            copy_bits = 128
            elems_per_copy = copy_bits // self.o_dtype.width
            copy_atom_stg = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                self.o_dtype,
                num_bits_per_copy=copy_bits,
            )
            thr_layout = cute.make_ordered_layout(
                (4, self.threads_per_warp // 4),
                order=(1, 0),
            )
            val_layout = cute.make_layout((1, elems_per_copy))
            tiled_copy = cute.make_tiled_copy_tv(copy_atom_stg, thr_layout, val_layout)
            thr_copy = tiled_copy.get_slice(lane_idx)

            sO_stage = sO[None, None, stage]
            mO_head = mO_gmem[None, None, head_coord]
            mO_tail = cute.domain_offset((row_start, 0), mO_head)
            gO_tail = cute.local_tile(mO_tail, self.epi_tile, (0, 0))

            thrS = thr_copy.partition_S(sO_stage)  # SMEM source partition
            thrC = thr_copy.partition_D(gO_tail)   # GMEM dest partition
            cO = cute.make_identity_tensor(self.epi_tile)
            tOcO = thr_copy.partition_S(cO)

            # cute.copy expects pred shape (1, rest_m, rest_k).
            # Gate on BOTH coords: rows may be partial at a varlen tail, and
            # columns may be partial because epi_tile[1] is the MMA-padded head dim
            # (e.g. 72 -> 80) while the gmem head stride is the real head_dim.
            num_rest_m = cute.size(thrC.shape[1])
            num_rest_k = cute.size(thrC.shape[2])
            frgPred = cute.make_rmem_tensor(
                cute.make_layout((1, num_rest_m, num_rest_k)),
                cutlass.Boolean,
            )
            bound = (valid_rows, self.head_dim)
            for rest_m in cutlass.range_constexpr(num_rest_m):
                for rest_k in cutlass.range_constexpr(num_rest_k):
                    frgPred[0, rest_m, rest_k] = cute.elem_less(
                        tOcO[0, rest_m, rest_k], bound
                    )

            # SMEM -> GMEM, predicated per 128-bit atom. cute.copy iterates over all remaining
            # modes (rest_m, rest_k) internally, so one call covers the tile.
            cute.copy(copy_atom_stg, thrS, thrC, pred=frgPred)

    @cute.jit
    def softmax_step(
        self,
        stage: int,
        need_apply_mask: bool,
        iter_args: tuple,
        value_args: tuple,
        pipeline_args: tuple,
        atom_args: tuple,
        tensor_args: tuple,
    ) -> Tuple[
        Float32,
        Float32,
        pipeline.PipelineProducer.ImmutableResourceHandle,
        pipeline.PipelineConsumer,
        pipeline.PipelineProducer,
        pipeline.PipelineConsumer,
        pipeline.PipelineProducer,
    ]:
        """Perform a single step of the softmax computation on a block of attention scores.

        This method processes one block of the attention matrix, computing numerically stable
        softmax by first finding the row maximum, subtracting it from all elements, applying
        exponential function, and then normalizing by the sum of exponentials. It also handles
        optional masking of attention scores.

        The method involves several key operations:
        1. Loading attention scores from tensor memory
        2. Applying optional masking based on position
        3. Computing row-wise maximum values for numerical stability
        4. Transforming scores using exp2(x*scale - max*scale)
        5. Computing row sums for normalization
        6. Coordinating pipeline synchronization between different processing stages

        :param stage: Processing stage (0 for first half, 1 for second half)
        :type stage: int
        :param need_apply_mask: Whether to apply attention masking
        :type need_apply_mask: bool
        :param iter_args: Tuple containing the counting tensor, row_max, row_sum, and vector buffer's handle for current iteration
        :type iter_args: tuple
        :param value_args: Tuple containing seqlen_k, seqlen_q, and scale_softmax_log2
        :type value_args: tuple
        :param pipeline_args: Tuple containing pipeline related arguments for MMA, correction, and sequence synchronization
        :type pipeline_args: tuple
        :param atom_args: Tuple containing mma & copy atoms
        :type atom_args: tuple
        :param tensor_args: Tuple containing softmax related tensors
        :type tensor_args: tuple
        :param fused_mask: Compute trip counts and apply masking for attention blocks
        :type fused_mask: fmha_utils.FusedMask
        :return: Updated state values (row_max, row_sum, and pipeline related arguments)
        :rtype: tuple
        """
        cS, row_max, row_max_true, row_sum, vec_i_handle = iter_args
        (
            seqlen_k,
            seqlen_q,
            scale_softmax_log2,
            window_size_left,
            window_size_right,
            skip_softmax_threshold_log2,
            thread_idx,
            logical_offset,
            row_is_oob,
        ) = value_args
        (
            mma_si_consumer,
            si_corr_producer,
            s0_s1_sequence_consumer,
            s0_s1_sequence_producer,
        ) = pipeline_args
        (
            qk_thr_mma,
            tiled_tmem_load,
            tiled_tmem_store,
            tiled_tmem_store_vec,
            thr_tmem_load,
            thr_tmem_store,
            thr_tmem_store_vec,
        ) = atom_args
        (
            tTMEM_LOADtS,
            tTMEM_STORE_VECtS,
            tTMEM_STOREtS_x4,
            tTMEM_STORE_SKIP_SOFTMAX,
            warp_wants_skip_softmax_exchange,
            skip_softmax_count,
            total_softmax_count,
        ) = tensor_args
        enable_skip_softmax = skip_softmax_threshold_log2 is not None

        # P is stored to TMEM as q_dtype (the PV-MMA A operand), not o_dtype.
        # With FP8 in / FP16 out the o_dtype-sized view was 2x too wide, costing
        # an extra tcgen05.st(Repetition(32)) and 32 registers per tile.
        # Unchanged for FP16 (q_dtype == o_dtype there).
        p_store_width = (
            self.q_dtype.width if self.q_dtype.width == 8 else self.o_dtype.width
        )
        tilePlikeFP32 = self.qk_mma_tiler[1] // Float32.width * p_store_width
        tScS = qk_thr_mma.partition_C(cS)
        tScS_vec_layout = cute.composition(tScS.layout, cute.make_layout((128, 2)))
        tScS_vec = cute.make_tensor(tScS.iterator, tScS_vec_layout)

        tScS_P_layout = cute.composition(
            tScS.layout, cute.make_layout((128, tilePlikeFP32))
        )
        tScS_P = cute.make_tensor(tScS.iterator, tScS_P_layout)
        tTMEM_LOADcS = thr_tmem_load.partition_D(tScS)
        tTMEM_STORE_VECcS = thr_tmem_store_vec.partition_S(tScS_vec)
        tTMEM_STOREcS = thr_tmem_store.partition_S(tScS_P)

        # Wait for Si
        si_handle = mma_si_consumer.wait_and_advance()
        tTMEM_LOADrS = cute.make_rmem_tensor(tTMEM_LOADcS.shape, self.qk_acc_dtype)
        if cutlass.const_expr(self._use_tmem_stat):
            partial_max = cute.make_rmem_tensor(
                ((1, 1), *tTMEM_LOADrS.shape[1:]), self.qk_acc_dtype
            )
            cute.copy(tiled_tmem_load, tTMEM_LOADtS, (tTMEM_LOADrS, partial_max))
        else:
            cute.copy(tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADrS)
        if need_apply_mask:
            fmha_utils.FusedMask.apply_mask(
                self.mask_type,
                tTMEM_LOADrS,
                tTMEM_LOADcS,
                seqlen_q,
                seqlen_k,
                window_size_left,
                window_size_right,
                assume_fragment_single_row=self.is_fragment_single_row,
            )

        old_row_max = row_max
        # Python False when skip disabled; a runtime Boolean on the enabled path.
        skip_softmax = False
        # STAT maxima for masked tiles are discarded; reduction follows register masking.
        use_tmem_stat_max = cutlass.const_expr(
            self._use_tmem_stat and not need_apply_mask
        )
        if cutlass.const_expr(not enable_skip_softmax):
            if cutlass.const_expr(use_tmem_stat_max):
                row_max = partial_max.load().reduce(cute.ReductionOp.MAX, row_max, 0)
            else:
                row_max = tTMEM_LOADrS.load().reduce(cute.ReductionOp.MAX, row_max, 0)
            row_max_true = row_max
        else:
            # The skip predicate needs the tile maximum independently of the carried maximum.
            if cutlass.const_expr(use_tmem_stat_max):
                tile_row_max = partial_max.load().reduce(
                    cute.ReductionOp.MAX, -cutlass.Float32.inf, 0
                )
            else:
                tile_row_max = tTMEM_LOADrS.load().reduce(
                    cute.ReductionOp.MAX, -cutlass.Float32.inf, 0
                )
            # The predicate must see the TRUE running max. With skip-correction on
            # (rescale_threshold > 0) the carried row_max is the lagged
            # normalization point (trails true max by up to rescale_threshold
            # log2-units) which would make lambda in (0,1) never fire — so track a
            # separate row_max_true for the predicate.
            if cutlass.const_expr(self.rescale_threshold > 0.0):
                skip_softmax, row_max_true = fmha_utils.calculate_skip_softmax_flag(
                    row_max_true,
                    tile_row_max,
                    scale_softmax_log2,
                    skip_softmax_threshold_log2,
                    thread_idx,
                    row_is_oob,
                    warp_wants_skip_softmax_exchange,
                    skip_softmax_count,
                    total_softmax_count,
                )
                # Normalization chain: same update on the carried (possibly
                # lagged) row_max, which the rescale below may rewind.
                if not skip_softmax:
                    row_max = cute.arch.fmax(row_max, tile_row_max)
            else:
                # Skip-correction off: carried row_max IS the true max.
                skip_softmax, row_max = fmha_utils.calculate_skip_softmax_flag(
                    row_max,
                    tile_row_max,
                    scale_softmax_log2,
                    skip_softmax_threshold_log2,
                    thread_idx,
                    row_is_oob,
                    warp_wants_skip_softmax_exchange,
                    skip_softmax_count,
                    total_softmax_count,
                )
                row_max_true = row_max
        row_max_safe = row_max
        if row_max == -cutlass.Float32.inf:
            row_max_safe = 0.0
        # skip-correction: if the row-max grew by <= rescale_threshold (log2 units),
        # keep the previous max as the normalization point so the O/row_sum rescale
        # becomes identity and the correction step is skipped. P is then normalized
        # to old_row_max and remains representable after the dtype-specific prescale.
        if cutlass.const_expr(self.rescale_threshold > 0.0):
            if (row_max_safe - old_row_max) * scale_softmax_log2 <= self.rescale_threshold:
                row_max_safe = old_row_max
        tTMEM_STORE_VECrS = cute.make_rmem_tensor(
            tTMEM_STORE_VECcS.shape, self.qk_acc_dtype
        )
        tTMEM_STORE_VECrS[0] = old_row_max
        tTMEM_STORE_VECrS[1] = row_max_safe
        cute.copy(tiled_tmem_store_vec, tTMEM_STORE_VECrS, tTMEM_STORE_VECtS)
        cute.arch.fence_view_async_tmem_store()
        # Notify correction wg that row_max is ready
        vec_i_handle.commit()

        tTMEM_STORErS_x4 = cute.make_rmem_tensor(tTMEM_STOREcS.shape, self.qk_acc_dtype)
        tTMEM_STORErS_x4_e = cute.make_tensor(
            cute.recast_ptr(tTMEM_STORErS_x4.iterator, dtype=self.q_dtype),
            tTMEM_LOADrS.layout,
        )

        scale = scale_softmax_log2
        minus_row_max_scale = (0.0 - row_max_safe) * scale + self.softmax_prescale_log2

        # Sequence barrier wait
        if cutlass.const_expr(stage == 0):
            sequence_producer_handle = s0_s1_sequence_producer.acquire_and_advance()
        else:
            sequence_consumer_handle = s0_s1_sequence_consumer.wait_and_advance()
        frg_cnt = 4
        frg_tile = cute.size(tTMEM_LOADrS) // frg_cnt
        tTMEM_LOADrS_frg = cute.logical_divide(tTMEM_LOADrS, cute.make_layout(frg_tile))
        tTMEM_STORErS_x4_e_frg = cute.logical_divide(
            tTMEM_STORErS_x4_e, cute.make_layout(frg_tile)
        )
        acc_scale_ = scale * (old_row_max - row_max_safe)
        acc_scale = 1.0
        if old_row_max != row_max_safe:
            acc_scale = cute.math.exp2(acc_scale_, fastmath=True)

        # ex2 emulation applies to unmasked tiles only (as in FA4 / TRT-LLM);
        # masked tiles keep the pure-SFU exp2.
        EXP2_EMULATION_COUNT = (
            self.exp2_emulation_count
            if self.enable_ex2_emulation
            and not need_apply_mask
            and frg_tile >= self.exp2_emulation_count
            and frg_tile % 2 == 0
            else 0
        )

        # Compute P unless this warp's 32 rows are skipped. Skip-specific code is
        # const_expr-guarded so the disabled path is byte-identical to base.
        if cutlass.const_expr(enable_skip_softmax):
            if skip_softmax:
                # Skipped warp: row_max unchanged => O/l rescale identity. No exp,
                # no row_sum update; zero-fill P rows so the whole-tile P*V skip
                # elides a GEMM of exact zeros.
                tTMEM_STORErS_x4.fill(0.0)
            else:
                if cutlass.const_expr(not self._use_mma_rowsum):
                    row_sum *= acc_scale
                for j in range(frg_cnt):
                    for k in cutlass.range(
                        cute.size(tTMEM_LOADrS_frg, mode=[0]), vectorize=True
                    ):
                        tTMEM_LOADrS_frg[k, j] = (
                            tTMEM_LOADrS_frg[k, j] * scale + minus_row_max_scale
                        )
                        tTMEM_LOADrS_frg[k, j] = cute.math.exp2(
                            tTMEM_LOADrS_frg[k, j], fastmath=True
                        )
                    s_vec = tTMEM_LOADrS_frg[None, j].load()
                    if cutlass.const_expr(not self._use_mma_rowsum):
                        row_sum = s_vec.reduce(cute.ReductionOp.ADD, row_sum, 0)
                    tTMEM_STORErS_x4_e_frg[None, j].store(s_vec.to(self.q_dtype))
        else:
            if cutlass.const_expr(not self._use_mma_rowsum):
                row_sum *= acc_scale
            if cutlass.const_expr(EXP2_EMULATION_COUNT == 0):
                for j in range(frg_cnt):
                    for k in cutlass.range(
                        cute.size(tTMEM_LOADrS_frg, mode=[0]), vectorize=True
                    ):
                        tTMEM_LOADrS_frg[k, j] = (
                            tTMEM_LOADrS_frg[k, j] * scale + minus_row_max_scale
                        )
                        tTMEM_LOADrS_frg[k, j] = cute.math.exp2(
                            tTMEM_LOADrS_frg[k, j], fastmath=True
                        )

                    s_vec = tTMEM_LOADrS_frg[None, j].load()
                    if cutlass.const_expr(not self._use_mma_rowsum):
                        row_sum = s_vec.reduce(cute.ReductionOp.ADD, row_sum, 0)
                    if cutlass.const_expr(self.q_dtype == cutlass.Float8E4M3FN):
                        # PRMT-free packed f32x4 -> e4m3x4 conversion
                        # (F2FP.PACK_AB_MERGE_C chains; SASS-verified on sm_100/110).
                        src_cvt = cute.logical_divide(
                            tTMEM_LOADrS_frg[None, j], cute.make_layout(4)
                        )
                        dst_cvt = cute.logical_divide(
                            tTMEM_STORErS_x4_e_frg[None, j], cute.make_layout(4)
                        )
                        for cvt_idx in cutlass.range_constexpr(
                            cute.size(src_cvt, mode=[1])
                        ):
                            fmha_utils.cvt_f32x4_to_f8x4(
                                src_cvt[None, cvt_idx], dst_cvt[None, cvt_idx]
                            )
                    else:
                        tTMEM_STORErS_x4_e_frg[None, j].store(s_vec.to(self.q_dtype))
            else:
                # Unmasked tile of an _ex2 variant: the last EXP2_EMULATION_COUNT
                # elements of the final fragment take the FFMA polynomial path.
                for j in cutlass.range_constexpr(frg_cnt):
                    if cutlass.const_expr(j < frg_cnt - 1):
                        for k in cutlass.range(
                            cute.size(tTMEM_LOADrS_frg, mode=[0]), vectorize=True
                        ):
                            tTMEM_LOADrS_frg[k, j] = (
                                tTMEM_LOADrS_frg[k, j] * scale + minus_row_max_scale
                            )
                            tTMEM_LOADrS_frg[k, j] = cute.math.exp2(
                                tTMEM_LOADrS_frg[k, j], fastmath=True
                            )
                    else:
                        for k in cutlass.range_constexpr(0, frg_tile, 2):
                            (
                                tTMEM_LOADrS_frg[k, j],
                                tTMEM_LOADrS_frg[k + 1, j],
                            ) = cute.arch.fma_packed_f32x2(
                                (tTMEM_LOADrS_frg[k, j], tTMEM_LOADrS_frg[k + 1, j]),
                                (scale, scale),
                                (minus_row_max_scale, minus_row_max_scale),
                            )
                            if cutlass.const_expr(
                                k < frg_tile - EXP2_EMULATION_COUNT
                            ):
                                tTMEM_LOADrS_frg[k, j] = cute.math.exp2(
                                    tTMEM_LOADrS_frg[k, j], fastmath=True
                                )
                                tTMEM_LOADrS_frg[k + 1, j] = cute.math.exp2(
                                    tTMEM_LOADrS_frg[k + 1, j], fastmath=True
                                )
                            else:
                                (
                                    tTMEM_LOADrS_frg[k, j],
                                    tTMEM_LOADrS_frg[k + 1, j],
                                ) = fmha_utils.ex2_emulation_packed_f32x2(
                                    tTMEM_LOADrS_frg[k, j],
                                    tTMEM_LOADrS_frg[k + 1, j],
                                )

                    s_vec = tTMEM_LOADrS_frg[None, j].load()
                    if cutlass.const_expr(not self._use_mma_rowsum):
                        row_sum = s_vec.reduce(cute.ReductionOp.ADD, row_sum, 0)
                    tTMEM_STORErS_x4_e_frg[None, j].store(s_vec.to(self.q_dtype))
        # Sequence barrier arrive
        if cutlass.const_expr(stage == 0):
            sequence_producer_handle.commit()
        else:
            sequence_consumer_handle.release()
        cute.copy(tiled_tmem_store, tTMEM_STORErS_x4, tTMEM_STOREtS_x4)
        cute.arch.fence_view_async_tmem_store()
        # Notify tensor core warp that softmax(S->P) is ready
        si_handle.release()

        vec_i_handle = si_corr_producer.acquire_and_advance()

        # With skip-correction enabled, carry the (possibly lagging) normalization
        # point row_max_safe so the next tile's correction baseline matches what O is
        # actually normalized to. With it disabled, carry the true row_max (unchanged).
        carried_row_max = (
            row_max_safe if cutlass.const_expr(self.rescale_threshold > 0.0) else row_max
        )

        return (
            carried_row_max,
            row_max_true,
            row_sum,
            vec_i_handle,
            mma_si_consumer,
            si_corr_producer,
            s0_s1_sequence_consumer,
            s0_s1_sequence_producer,
        )

    # For both softmax0 and softmax1 warp group
    @cute.jit
    def softmax(
        self,
        stage: int,
        seqlen_k: Int32,
        seqlen_q: Int32,
        cum_seqlen_q: Optional[cute.Tensor],
        cum_seqlen_k: Optional[cute.Tensor],
        scale_softmax_log2: Float32,
        qk_thr_mma: cute.ThrMma,
        tStS: cute.Tensor,
        tStSi: cute.Tensor,
        window_size_left: Optional[Int32],
        window_size_right: Optional[Int32],
        mma_si_consumer: pipeline.PipelineConsumer,
        si_corr_producer: pipeline.PipelineProducer,
        s0_s1_sequence_consumer: pipeline.PipelineConsumer,
        s0_s1_sequence_producer: pipeline.PipelineProducer,
        tile_sched_params: fmha_utils.FmhaStaticTileSchedulerParams,
        skip_softmax_scale_table: Optional[cute.Tensor] = None,
        skip_softmax_cum_seqlen_k: Optional[cute.Tensor] = None,
        warp_wants_skip_softmax_exchange: Optional[cute.Tensor] = None,
        skip_softmax_count: Optional[cute.Tensor] = None,
        total_softmax_count: Optional[cute.Tensor] = None,
    ):
        """Compute softmax on attention scores from QK matrix multiplication.

        This method handles the softmax computation for either the first or second half of the
        attention matrix, depending on the 'stage' parameter. It calculates row-wise maximum
        and sum values needed for stable softmax computation, applies optional masking, and
        transforms raw attention scores into probability distributions.

        The implementation uses specialized memory access patterns and efficient math operations
        for computing exp(x) using exp2 functions. It also coordinates pipeline
        synchronization between MMA, correction, and sequence processing stages.

        :param stage: Processing stage (0 for first half, 1 for second half of attention matrix)
        :type stage: int
        :param seqlen_k: Length of the key sequence
        :type seqlen_k: Int32
        :param seqlen_q: Length of the query sequence
        :type seqlen_q: Int32
        :param cum_seqlen_q: Cumulative sequence lengths for queries
        :type cum_seqlen_q: cute.Tensor | None
        :param cum_seqlen_k: Cumulative sequence lengths for keys
        :type cum_seqlen_k: cute.Tensor | None
        :param scale_softmax_log2: Log2 scale factor for softmax operation
        :type scale_softmax_log2: Float32
        :param qk_thr_mma: Thread MMA operation for QK matrix multiplication
        :type qk_thr_mma: cute.ThrMma
        :param tStS: Shared tensor for softmax input/output
        :type tStS: cute.Tensor
        :param tStSi: Input tensor containing attention scores
        :type tStSi: cute.Tensor
        :param window_size_left: Left-side sliding window size for attention masking.
        :type window_size_left: Optional[Int32]
        :param window_size_right: Right-side sliding window size for attention masking.
        :type window_size_right: Optional[Int32]
        :param mma_si_pipeline: Pipeline for synchronizing with MMA operations
        :type mma_si_pipeline: pipeline.PipelineAsync
        :param si_corr_pipeline: Pipeline for synchronizing with correction operations
        :type si_corr_pipeline: pipeline.PipelineAsync
        :param s0_s1_sequence_pipeline: Pipeline for synchronizing between stage 0 and 1
        :type s0_s1_sequence_pipeline: pipeline.PipelineAsync
        :param tile_sched_params: Parameters for tile scheduling
        :type tile_sched_params: fmha_utils.FmhaStaticTileSchedulerParams
        :param fused_mask: Compute trip counts and apply masking for attention blocks
        :type fused_mask: fmha_utils.FusedMask
        """
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (
            self.threads_per_warp
            * (
                len(self.softmax0_warp_ids)
                if stage == 0
                else len(self.softmax1_warp_ids)
            )
        )

        cS_base = cute.make_identity_tensor(
            (self.qk_mma_tiler[0], self.qk_mma_tiler[1])
        )
        # See the softmax-side p_store_width comment: P lives in TMEM as
        # q_dtype; keep both views consistent.
        p_store_width = (
            self.q_dtype.width if self.q_dtype.width == 8 else self.o_dtype.width
        )
        tilePlikeFP32 = self.qk_mma_tiler[1] // 32 * p_store_width
        tScS = qk_thr_mma.partition_C(cS_base)
        tStS_vec_layout = cute.composition(tStS.layout, cute.make_layout((128, 2)))
        tmem_vec_offset = self.tmem_vec0_offset if stage == 0 else self.tmem_vec1_offset
        tStS_vec = cute.make_tensor(tStS.iterator + tmem_vec_offset, tStS_vec_layout)
        tScS_vec_layout = cute.composition(tScS.layout, cute.make_layout((128, 2)))
        tScS_vec = cute.make_tensor(tScS.iterator, tScS_vec_layout)
        tStS_P_layout = cute.composition(
            tStS.layout, cute.make_layout((128, tilePlikeFP32))
        )
        tmem_p_offset = self.tmem_p0_offset if stage == 0 else self.tmem_p1_offset
        tStS_P = cute.make_tensor(tStS.iterator + tmem_p_offset, tStS_P_layout)
        # Ld32x32b maps lane <-> datapath: each thread's S fragment is one
        # matrix row. self.is_fragment_single_row (the apply_mask promise in
        # softmax_step) relies on this -- revisit that flag if the atom or
        # the partition changes.
        tmem_load_repetition = tcgen05.copy.Repetition(32)
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tmem_load_repetition),
            self.qk_acc_dtype,
        )
        tiled_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, tStSi)
        thread_idx = tidx % (
            self.threads_per_warp
            * (
                len(self.softmax0_warp_ids)
                if stage == 0
                else len(self.softmax1_warp_ids)
            )
        )
        thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
        tTMEM_LOADtS = thr_tmem_load.partition_S(tStSi)
        tiled_tmem_load_stat = None
        if cutlass.const_expr(self._use_tmem_stat):
            tmem_load_stat_atom = cute.make_copy_atom(
                tcgen05.copy.LdRed32x32bOp(tmem_load_repetition),
                self.qk_acc_dtype,
            )
            tiled_tmem_load_stat = tcgen05.make_tmem_copy(tmem_load_stat_atom, tTMEM_LOADtS)
        tmem_store_vec_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(2)),
            self.qk_acc_dtype,
        )
        tiled_tmem_store_vec = tcgen05.make_tmem_copy(tmem_store_vec_atom, tStS_vec)
        thr_tmem_store_vec = tiled_tmem_store_vec.get_slice(thread_idx)
        tTMEM_STORE_VECtS = thr_tmem_store_vec.partition_D(tStS_vec)
        tTMEM_STORE_VECcS = thr_tmem_store_vec.partition_S(tScS_vec)
        # skip-softmax flag slot (BLASST): a 2-elem view into the vec buffer
        # region, offset past row_max/row_sum.
        enable_skip_softmax = skip_softmax_scale_table is not None
        tTMEM_STORE_SKIP_SOFTMAX = None
        if cutlass.const_expr(enable_skip_softmax):
            tmem_skip_softmax_offset = (
                self.tmem_skip_softmax0_offset
                if stage == 0
                else self.tmem_skip_softmax1_offset
            )
            tStS_skip_softmax = cute.make_tensor(
                tStS.iterator + tmem_skip_softmax_offset, tStS_vec_layout
            )
            tTMEM_STORE_SKIP_SOFTMAX = thr_tmem_store_vec.partition_D(tStS_skip_softmax)
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)),
            self.qk_acc_dtype,
        )
        tiled_tmem_store = tcgen05.make_tmem_copy(tmem_store_atom, tStS_P)
        thr_tmem_store = tiled_tmem_store.get_slice(thread_idx)
        tTMEM_STOREtS_x4 = thr_tmem_store.partition_D(tStS_P)

        tile_sched = fmha_utils.create_fmha_static_tile_scheduler(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()

        while work_tile.is_valid_tile:
            curr_block_coord = work_tile.tile_idx
            batch_coord = curr_block_coord[2][1]
            seqlen_k_ = seqlen_k
            seqlen_q_ = seqlen_q
            continue_cond = False
            cuseqlen_q = Int32(0)
            seqlen_q_ = seqlen_q
            if cutlass.const_expr(cum_seqlen_q is not None):
                cuseqlen_q = cum_seqlen_q[batch_coord]
                seqlen_q_ = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                continue_cond = not fmha_utils.FmhaStaticTileScheduler.check_valid_work_for_seqlen_q(
                    self.cta_tiler[0],
                    curr_block_coord[0],
                    seqlen_q_,
                )

            if not continue_cond:
                if cutlass.const_expr(cum_seqlen_k is not None):
                    cuseqlen_k = cum_seqlen_k[batch_coord]
                    seqlen_k_ = cum_seqlen_k[batch_coord + 1] - cuseqlen_k
                skip_softmax_threshold_log2_ = None
                if cutlass.const_expr(skip_softmax_scale_table is not None):
                    # cum_seqlen_k is padded (bottom-right alignment); the calibrated
                    # lambda and the guard need this sequence's actual KV length.
                    skip_softmax_threshold_log2_ = fmha_utils.skip_softmax_threshold_log2_from_table(
                        skip_softmax_scale_table,
                        skip_softmax_cum_seqlen_k[batch_coord + 1] - skip_softmax_cum_seqlen_k[batch_coord])
                row_max = -Float32.inf
                # True running max for the skip-softmax predicate; never rewound
                # by skip-correction (unlike row_max, the normalization point).
                row_max_true = -Float32.inf
                row_sum = Float32(0.0)
                logical_offset = (
                    curr_block_coord[0] * self.cta_tiler[0]
                    + stage * self.qk_mma_tiler[0],
                    0,
                )
                # KV-tile-invariant OOB-row predicate: hoisted out of the
                # per-KV-tile skip flag calc (was recomputed every tile). Only
                # meaningful on the enabled path; guarded so the disabled path
                # stays byte-identical to base.
                row_is_oob = False
                if cutlass.const_expr(skip_softmax_scale_table is not None):
                    row_is_oob = (logical_offset[0] + thread_idx) >= seqlen_q_
                value_args = (
                    seqlen_k_,
                    seqlen_q_,
                    scale_softmax_log2,
                    window_size_left,
                    window_size_right,
                    skip_softmax_threshold_log2_,
                    thread_idx,
                    logical_offset,
                    row_is_oob,
                )
                atom_args = (
                    qk_thr_mma,
                    tiled_tmem_load_stat if cutlass.const_expr(self._use_tmem_stat) else tiled_tmem_load,
                    tiled_tmem_store,
                    tiled_tmem_store_vec,
                    thr_tmem_load,
                    thr_tmem_store,
                    thr_tmem_store_vec,
                )
                tensor_args = (
                    tTMEM_LOADtS,
                    tTMEM_STORE_VECtS,
                    tTMEM_STOREtS_x4,
                    tTMEM_STORE_SKIP_SOFTMAX,
                    warp_wants_skip_softmax_exchange,
                    skip_softmax_count,
                    total_softmax_count,
                )

                cS = cute.domain_offset(logical_offset, cS_base)
                vec_i_handle = si_corr_producer.acquire_and_advance()

                start_count = fmha_utils.FusedMask.get_trip_start(
                    self.mask_type,
                    curr_block_coord,
                    self.cta_tiler,
                    seqlen_q_,
                    seqlen_k_,
                    window_size_left,
                )

                leading_mask_count = fmha_utils.FusedMask.get_masked_leading_count(
                    self.mask_type,
                    curr_block_coord,
                    self.cta_tiler,
                    seqlen_q_,
                    seqlen_k_,
                    window_size_left,
                    window_size_right,
                )
                for i in cutlass.range(
                    start_count, start_count + leading_mask_count, 1, unroll=1
                ):
                    cS_iter = cute.domain_offset((0, i * self.qk_mma_tiler[1]), cS)
                    iter_args = (cS_iter, row_max, row_max_true, row_sum, vec_i_handle)
                    pipeline_args = (
                        mma_si_consumer,
                        si_corr_producer,
                        s0_s1_sequence_consumer,
                        s0_s1_sequence_producer,
                    )
                    (
                        row_max,
                        row_max_true,
                        row_sum,
                        vec_i_handle,
                        mma_si_consumer,
                        si_corr_producer,
                        s0_s1_sequence_consumer,
                        s0_s1_sequence_producer,
                    ) = self.softmax_step(
                        stage,
                        True,
                        iter_args,
                        value_args,
                        pipeline_args,
                        atom_args,
                        tensor_args,
                    )
                unmask_count = fmha_utils.FusedMask.get_unmasked_trip_count(
                    self.mask_type,
                    curr_block_coord,
                    self.cta_tiler,
                    seqlen_q_,
                    seqlen_k_,
                    window_size_left,
                    window_size_right,
                )
                for i in cutlass.range(
                    start_count + leading_mask_count,
                    start_count + leading_mask_count + unmask_count,
                    1,
                    unroll=1,
                ):
                    cS_iter = cute.domain_offset((0, i * self.qk_mma_tiler[1]), cS)
                    iter_args = (cS_iter, row_max, row_max_true, row_sum, vec_i_handle)
                    pipeline_args = (
                        mma_si_consumer,
                        si_corr_producer,
                        s0_s1_sequence_consumer,
                        s0_s1_sequence_producer,
                    )
                    (
                        row_max,
                        row_max_true,
                        row_sum,
                        vec_i_handle,
                        mma_si_consumer,
                        si_corr_producer,
                        s0_s1_sequence_consumer,
                        s0_s1_sequence_producer,
                    ) = self.softmax_step(
                        stage,
                        False,
                        iter_args,
                        value_args,
                        pipeline_args,
                        atom_args,
                        tensor_args,
                    )
                trailing_mask_count = fmha_utils.FusedMask.get_masked_trailing_count(
                    self.mask_type,
                    curr_block_coord,
                    self.cta_tiler,
                    seqlen_q_,
                    seqlen_k_,
                    window_size_left,
                    window_size_right,
                )

                for i in cutlass.range(
                    start_count + leading_mask_count + unmask_count,
                    start_count
                    + leading_mask_count
                    + unmask_count
                    + trailing_mask_count,
                    1,
                    unroll=1,
                ):
                    cS_iter = cute.domain_offset((0, i * self.qk_mma_tiler[1]), cS)
                    iter_args = (cS_iter, row_max, row_max_true, row_sum, vec_i_handle)
                    pipeline_args = (
                        mma_si_consumer,
                        si_corr_producer,
                        s0_s1_sequence_consumer,
                        s0_s1_sequence_producer,
                    )
                    (
                        row_max,
                        row_max_true,
                        row_sum,
                        vec_i_handle,
                        mma_si_consumer,
                        si_corr_producer,
                        s0_s1_sequence_consumer,
                        s0_s1_sequence_producer,
                    ) = self.softmax_step(
                        stage,
                        True,
                        iter_args,
                        value_args,
                        pipeline_args,
                        atom_args,
                        tensor_args,
                    )
                si_handle = mma_si_consumer.wait_and_advance()
                tTMEM_STORE_VECrS = cute.make_rmem_tensor(
                    tTMEM_STORE_VECcS.shape, self.qk_acc_dtype
                )
                tTMEM_STORE_VECrS[0] = row_sum
                tTMEM_STORE_VECrS[1] = row_max
                cute.copy(tiled_tmem_store_vec, tTMEM_STORE_VECrS, tTMEM_STORE_VECtS)
                cute.arch.fence_view_async_tmem_store()
                vec_i_handle.commit()
                si_corr_producer.acquire()
                # Empty step to sync against pipe s
                si_handle.release()

            # Advance to next tile
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        # End of persistent scheduler loop

    @cute.jit
    def _mma_probability_sum(self, tiled_mma, result, probability, ones):
        for phase in cutlass.range(cute.size(probability, mode=[2]), unroll_full=True):
            coord = (None, None, phase)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, phase != 0)
            cute.gemm(tiled_mma, result, probability[coord], ones[coord], result)

    @cute.jit
    def _correction_rescale_unless_identity(
        self, thr_mma: cute.ThrMma, tOtO: cute.Tensor, scale: Float32
    ):
        """O rescale, skipped for 16-bit inputs when every lane of the warp has scale == 1.0.

        With skip-correction on, the carried row max leaves the per-tile scale at
        exactly 1.0 on most KV tiles; multiplying by 1.0 is the identity, so skipping
        the 128-row TMEM read-modify-write is bit-exact. The vote is warp-uniform: one
        lane with scale != 1.0 makes the whole warp rescale (its 1.0 rows are unchanged).
        8-bit inputs keep the unconditional rescale: their skip-correction threshold
        (fp8_rescale_threshold) is small, so the carried max moves often, the scale is
        rarely exactly 1.0 and the vote would only add overhead. Compile-time choice,
        no caller knob.
        """
        if cutlass.const_expr(self.q_dtype.width == 16):
            if not cute.arch.vote_all_sync(scale == 1.0):
                self.correction_rescale(thr_mma, tOtO, scale)
        else:
            self.correction_rescale(thr_mma, tOtO, scale)

    @cute.jit
    def correction_rescale(
        self,
        thr_mma: cute.ThrMma,
        tOtO: cute.Tensor,
        scale: Float32,
    ):
        """Rescale intermediate attention results based on softmax normalization factor.

        This method performs a crucial correction step in the attention computation pipeline.
        When processing attention in blocks, the softmax normalization factors may change
        as new blocks are processed. This method rescales previously computed partial
        output values to account for updated normalization factors.

        The implementation uses efficient tensor memory operations to:
        1. Load existing partial attention output from tensor memory
        2. Apply the scaling factor to all elements
        3. Store the rescaled results back to tensor memory

        :param thr_mma: Thread MMA operation for the computation
        :type thr_mma: cute.ThrMma
        :param tOtO: Tensor representing partial attention output to be rescaled
        :type tOtO: cute.Tensor
        :param scale: Scaling factor to apply to the partial results
        :type scale: Float32
        """
        pv_tiled_mma_shape = (
            self.pv_mma_tiler[0],
            self.pv_mma_tiler[1],
        )
        cO = cute.make_identity_tensor(pv_tiled_mma_shape)
        tOcO = thr_mma.partition_C(cO)

        corr_tile_size = 16  # tuneable parameter
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr_tile_size)),
            self.pv_acc_dtype,
        )
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(corr_tile_size)),
            self.pv_acc_dtype,
        )

        tOtO_i_layout = cute.composition(
            tOtO.layout, cute.make_layout((128, corr_tile_size))
        )
        tOcO_i_layout = cute.composition(
            tOcO.layout, cute.make_layout((128, corr_tile_size))
        )

        tOtO_i = cute.make_tensor(tOtO.iterator, tOtO_i_layout)
        tOcO_i = cute.make_tensor(tOcO.iterator, tOcO_i_layout)

        tiled_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, tOtO_i)
        tiled_tmem_store = tcgen05.make_tmem_copy(tmem_store_atom, tOtO_i)
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.correction_warp_ids))
        thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
        thr_tmem_store = tiled_tmem_store.get_slice(thread_idx)

        tTMEM_LOADtO = thr_tmem_load.partition_S(tOtO_i)
        tTMEM_LOADcO = thr_tmem_load.partition_D(tOcO_i)

        tTMEM_STOREtO = thr_tmem_store.partition_D(tOtO_i)

        tTMrO = cute.make_rmem_tensor(
            (tTMEM_LOADcO.shape, 128 // corr_tile_size), self.pv_acc_dtype
        )
        for i in range(self.cta_tiler[2] // corr_tile_size):
            tTMrO_i_ = tTMrO[None, i]
            tTMrO_i_layout = cute.composition(
                tTMrO_i_.layout, cute.make_layout(tTMrO.shape[0])
            )
            tTMrO_i = cute.make_tensor(tTMrO_i_.iterator, tTMrO_i_layout)
            tTMEM_LOADtO_i = cute.make_tensor(
                tTMEM_LOADtO.iterator + i * corr_tile_size, tTMEM_LOADtO.layout
            )
            tTMEM_STOREtO_i = cute.make_tensor(
                tTMEM_STOREtO.iterator + i * corr_tile_size, tTMEM_STOREtO.layout
            )

            cute.copy(tiled_tmem_load, tTMEM_LOADtO_i, tTMrO_i)
            for j in cutlass.range(cute.size(tTMrO_i), vectorize=True):
                tTMrO_i[j] = tTMrO_i[j] * scale
            cute.copy(tiled_tmem_store, tTMrO_i, tTMEM_STOREtO_i)

    @cute.jit
    def correction_epilog(
        self,
        thr_mma: cute.ThrMma,
        tOtO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        tTMEM_LOAD_VECrS: cute.Tensor,
        row_idx: Int32,
        cuseqlen_q: Int32,
        seqlen_q: Int32,
        blk_coord: Int32,
        scale_softmax: Float32,
        scale: Float32,
        sO: cute.Tensor,
        attention_sinks: Optional[cute.Tensor] = None,
        has_attention_sinks: Optional[Int32] = None,
    ):
        """Apply final scaling and transformation to attention output before writing to global memory.

        This correction_epilog function handles the final processing step for attention output values.
        It applies a scaling factor to the accumulated attention results and prepares the
        data for efficient transfer back to global memory.

        The method performs:
        1. Loading of accumulated attention results from tensor memory
        2. Application of the final output scaling factor
        3. Type conversion if necessary (typically from higher precision accumulator to output precision)
        4. Reorganization of data for optimal memory access patterns
        5. Preparation for efficient TMA store operations

        :param thr_mma: Thread MMA operation for the computation
        :type thr_mma: cute.ThrMma
        :param tOtO: Tensor containing accumulated attention output
        :type tOtO: cute.Tensor
        :param mLSE: Tensor containing log-sum-exp values for LSE calculation
        :type mLSE: cute.Tensor | None
        :param tTMEM_LOAD_VECrS: Tensor containing row sum and max values for softmax calculation
        :type tTMEM_LOAD_VECrS: cute.Tensor
        :param row_idx: Index of the current row being processed
        :type row_idx: Int32
        :param cuseqlen_q: Cumulative sequence length of the current query
        :type cuseqlen_q: Int32
        :param seqlen_q: Sequence length of the current query
        :type seqlen_q: Int32
        :param blk_coord: Coordinate of the current block being processed
        :type blk_coord: Int32
        :param scale_softmax: Scaling factor for softmax calculation
        :type scale_softmax: Float32
        :param scale: Final scaling factor to apply to the output
        :type scale: Float32
        :param sO: Shared memory tensor for the final output
        :type sO: cute.Tensor
        """

        if cutlass.const_expr(attention_sinks is not None):
            if has_attention_sinks != 0:
                scale = sink_output_scale(
                    scale, tTMEM_LOAD_VECrS[0], tTMEM_LOAD_VECrS[1],
                    scale_softmax, self.softmax_prescale_log2,
                    attention_sinks[blk_coord[2][0]],
                )

        pv_tiled_mma_shape = (
            self.pv_mma_tiler[0],
            self.pv_mma_tiler[1],
        )
        cO = cute.make_identity_tensor(pv_tiled_mma_shape)

        corr_tile_size = 32 * 8 // self.o_dtype.width
        tOsO = thr_mma.partition_C(sO)
        tOcO = thr_mma.partition_C(cO)

        tOtO_i = cute.logical_divide(tOtO, cute.make_layout((128, corr_tile_size)))
        tOcO_i = cute.logical_divide(tOcO, cute.make_layout((128, corr_tile_size)))
        tOsO_i = cute.logical_divide(tOsO, cute.make_layout((128, corr_tile_size)))
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.correction_warp_ids))

        epi_subtile = (self.epi_tile[0], corr_tile_size)
        tmem_copy_atom = sm100_utils.get_tmem_load_op(
            self.pv_mma_tiler,
            self.o_layout,
            self.o_dtype,
            self.pv_acc_dtype,
            epi_subtile,
            use_2cta_instrs=False,
        )

        tiled_tmem_load = tcgen05.make_tmem_copy(
            tmem_copy_atom, tOtO_i[(None, None), 0]
        )

        thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
        smem_copy_atom = sm100_utils.get_smem_store_op(
            self.o_layout, self.o_dtype, self.pv_acc_dtype, tiled_tmem_load
        )
        tiled_smem_store = cute.make_tiled_copy_D(smem_copy_atom, tiled_tmem_load)

        tTMEM_LOADtO = thr_tmem_load.partition_S(tOtO_i[(None, None), None])
        tTMEM_LOADsO = thr_tmem_load.partition_D(tOsO_i[(None, None), None])
        tTMEM_LOADoO = thr_tmem_load.partition_D(tOcO_i[(None, None), None])

        for i in range(self.cta_tiler[2] // corr_tile_size):
            tTMEM_LOADtO_i = tTMEM_LOADtO[None, 0, 0, i]
            tTMEM_LOADsO_i = tTMEM_LOADsO[None, 0, 0, i]
            tTMrO = cute.make_rmem_tensor(
                tTMEM_LOADoO[None, 0, 0, i].shape, self.pv_acc_dtype
            )
            cute.copy(tiled_tmem_load, tTMEM_LOADtO_i, tTMrO)
            for j in range(cute.size(tTMrO), vectorize=True):
                tTMrO[j] = tTMrO[j] * scale
            tSMrO = cute.make_rmem_tensor(tTMrO.shape, self.o_dtype)
            o_vec = tTMrO.load()
            tSMrO.store(o_vec.to(self.o_dtype))
            cute.copy(tiled_smem_store, tSMrO, tTMEM_LOADsO_i)

        if cutlass.const_expr(mLSE is not None):
            scaled_tmp = scale_softmax * tTMEM_LOAD_VECrS[1]
            lse = cute.math.log(tTMEM_LOAD_VECrS[0], fastmath=True) + scaled_tmp - self.softmax_prescale_ln
            if row_idx < seqlen_q:
                mLSE[row_idx + cuseqlen_q, blk_coord[2]] = lse

        # fence view async shared
        cute.arch.fence_proxy(
            "async.shared",
            space="cta",
        )


class BlackwellFusedMultiHeadAttentionForwardHeadDimPerCta256:
    """Single-Q-instance FMHA with 256 head-dimension columns per CTA.

    The 512 TMEM columns are fully assigned to two 128-column score buffers
    and 256 columns of output accumulators. Unlike the d64/d128 kernel, S0 and
    S1 ping-pong across KV tiles for the same 128 query rows. Logical d512
    attention uses two independent CTAs per head; each duplicates QK/softmax
    and owns one 256-wide V/O half.
    """

    WINDOW_NO_LIMIT = 1 << 30

    def __init__(
        self,
        qk_acc_dtype: Type[cutlass.Numeric],
        pv_acc_dtype: Type[cutlass.Numeric],
        mma_tiler: Tuple[int, int, int],
        is_persistent: bool,
        mask_type: fmha_utils.MaskEnum,
        is_causal: bool = False,
        use_sliding_window: bool = False,
        actual_head_dim: Optional[int] = None,
        enable_skip_correction: bool = True,
        skip_softmax_threshold: Optional[float] = None,
    ):
        """Initializes the configuration for a Blackwell Fused Multi-Head Attention (FMHA) kernel.

        This configuration includes several key aspects:

        1.  Data Type Settings:
            - qk_acc_dtype: Data type for Q*K^T matrix multiplication accumulator
            - pv_acc_dtype: Data type for P*V matrix multiplication accumulator

        2.  MMA Instruction Settings:
            - mma_tiler: The (M, N, K) shape of the MMA instruction unit
            - qk_mma_tiler: MMA shape for Q*K^T computation
            - pv_mma_tiler: MMA shape for P*V computation

        3.  Kernel Execution Mode:
            - is_persistent: Boolean indicating whether to use persistent kernel mode
            - mask_type: Specifies the type of mask to use (no mask, residual mask, or causal mask)
            - is_causal: Whether to apply causal masking (window_size_right = 0)
            - use_sliding_window: Whether to compile with sliding window support

        :param qk_acc_dtype: Data type for Q*K^T matrix multiplication accumulator
        :type qk_acc_dtype: Type[cutlass.Numeric]
        :param pv_acc_dtype: Data type for P*V matrix multiplication accumulator
        :type pv_acc_dtype: Type[cutlass.Numeric]
        :param mma_tiler: The (M, N, K) shape of the MMA instruction
        :type mma_tiler: Tuple[int, int, int]
        :param is_persistent: Whether to use persistent kernel mode
        :type is_persistent: bool
        :param mask_type: Type of mask to use
        :type mask_type: fmha_utils.MaskEnum
        :param is_causal: Whether to apply causal masking. When True, window_size_right
            is set to Int32(0) as a compile-time constant so tokens cannot attend
            to future positions. When False, window_size_right is None (bidirectional).
        :type is_causal: bool
        :param use_sliding_window: If True, compile with sliding window masking code.
            If False, window_size_left is treated as None at compile time,
            eliminating left-side window masking code for better performance.
        :type use_sliding_window: bool
        """

        if mma_tiler != (128, 128, 256):
            raise ValueError("fmha_d256 requires mma_tiler=(128, 128, 256)")

        self.qk_acc_dtype = qk_acc_dtype
        self.pv_acc_dtype = pv_acc_dtype
        # mma_tiler[2] is the V/O width owned by one CTA. The logical tensor
        # head dimension may be twice as wide for the d512 grid-split kernel.
        self.head_dim = actual_head_dim if actual_head_dim is not None else mma_tiler[2]
        if self.head_dim not in (256, 512):
            raise ValueError("fmha_d256-per-CTA supports logical head dimensions 256 or 512")
        self.log2_e = math.log2(math.e)
        self.cta_tiler = mma_tiler
        self.head_dim_per_cta = mma_tiler[2]
        self.num_head_dim_ctas = self.head_dim // self.head_dim_per_cta
        self.is_packed_qkv = False
        if self.head_dim == 512:
            self.qk_mma_tiler = (mma_tiler[0], mma_tiler[1], 128)
            self.pv_mma_tiler = (mma_tiler[0], 128, mma_tiler[1])
            self.q_head_stages = 4
            self.o_head_stages = 2
        else:
            self.qk_mma_tiler = mma_tiler
            self.pv_mma_tiler = (
                mma_tiler[0],
                mma_tiler[2],
                mma_tiler[1],
            )
            self.q_head_stages = 1
            self.o_head_stages = 1
        self.cluster_shape_mn = (1, 1)
        self.is_persistent = is_persistent
        self.mask_type = mask_type
        self.is_causal = is_causal
        self.use_sliding_window = use_sliding_window
        self.enable_skip_correction = enable_skip_correction
        # apply_mask(assume_fragment_single_row=...) promise for every masked
        # S load in this kernel: they all use Ld32x32b(Repetition(32)) tmem
        # atoms, which place one S-matrix row per thread. Re-audit this flag
        # if any softmax S-load atom changes.
        self.is_fragment_single_row = True
        # BLASST skip-softmax: None -> disabled.
        self.skip_softmax_threshold = skip_softmax_threshold

        self.softmax_warp_ids = (0, 1, 2, 3)
        self.correction_warp_ids = (4, 5, 6, 7)
        self.mma_warp_id = 8
        self.load_warp_id = 9
        self.epilogue_warp_id = 10
        self.empty_warp_id = 11
        self.tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols("sm_100")

        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * len(
            (
                *self.softmax_warp_ids,
                *self.correction_warp_ids,
                self.mma_warp_id,
                self.load_warp_id,
                self.epilogue_warp_id,
                self.empty_warp_id,
            )
        )

        self.cta_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1,
            num_threads=self.threads_per_cta,
        )
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=self.threads_per_warp,
        )

        self.tmem_s0_offset = 0
        self.tmem_s1_offset = 128
        self.tmem_o_offset = 256
        self.tmem_p0_offset = 32
        self.tmem_p1_offset = 160

        # Vector buffers for row_max and row_sum alias the score buffers.
        self.tmem_vec0_offset = 0
        self.tmem_vec1_offset = 128

        self.num_regs_softmax = 192
        self.num_regs_correction = 96
        self.num_regs_other = 32

        self.buffer_align_bytes = 1024

    def _setup_attributes(self):
        """Set up configurations and parameters for the FMHA kernel operation.

        This method initializes and configures various attributes required for the
        execution of the fused multi-head attention kernel, mainly about the pipeline stages:

        - Sets up staging parameters for Q, K, V inputs and accumulator data
        - Configures pipeline stages for softmax, correction, and epilogue operations
        """

        # Q and O share one SMEM allocation. Keeping every Q stage live until
        # the epilogue finishes makes the alias safe across persistent tiles.
        self.q_stage = self.q_head_stages
        self.kv_stage = 2
        self.acc_stage = 1
        self.softmax_corr_stage = 1
        self.mma_corr_stage = 1
        self.mma_softmax_stage = 1
        # The correction/epilogue handshake has one token per work tile.  D512
        # has two output SMEM stages within that token, one for each 128-wide
        # fragment owned by the CTA.
        self.epi_stage = 1
        self.o_smem_stages = self.o_head_stages
        self.epi_mma_stage = 1

        # Pre-scale softmax output by 2^FP8_E4M3_PRESCALE_LOG2=256 for FP8 to maximize
        # E4M3 dynamic range.
        # P ∈ [0,1] → P*256 ∈ [0,256], utilizing more of the [0,448] FP8 range.
        # Fused into exp2: exp2(x + 8) = exp2(x) * 256, zero extra per-element ops.
        FP8_E4M3_PRESCALE_LOG2 = 8.0  # log2(256) — tuned for FP8 E4M3 range [0, 448]
        self.softmax_prescale_log2 = FP8_E4M3_PRESCALE_LOG2 if self.q_dtype.width == 8 else 0.0
        self.softmax_prescale_ln = self.softmax_prescale_log2 * 0.6931471805599453

        # skip-correction: skip the per-tile O/row_sum rescale when the row-max grew
        # by <= rescale_threshold (in log2 units). Keeping the old max makes the
        # rescale an identity (acc_scale = exp2(0) = 1). P can then reach
        # 2^(threshold + softmax_prescale_log2), which must fit the dtype P is
        # cast to before the PV matmul (self.q_dtype). FP16 has no prescale and
        # uses 15.0. FP8 E4M3 has max 448 and already uses an 8-bit prescale, so
        # only log2(448) - 8 bits of additional headroom remain.
        if self.enable_skip_correction:
            fp8_rescale_threshold = math.log2(448.0) - self.softmax_prescale_log2
            self.rescale_threshold = (
                15.0 if self.q_dtype.width == 16 else fp8_rescale_threshold
            )
        else:
            self.rescale_threshold = 0.0

    @cute.jit
    def _decode_work_tile(self, scheduler_coord: cute.Coord):
        """Decode a scheduler head index into the real head and V/O CTA half."""
        if cutlass.const_expr(self.num_head_dim_ctas == 1):
            return scheduler_coord, Int32(0)
        split_head_coord = scheduler_coord[2][0]
        head_dim_cta_coord = split_head_coord % self.num_head_dim_ctas
        head_coord = split_head_coord // self.num_head_dim_ctas
        logical_coord = (
            scheduler_coord[0],
            scheduler_coord[1],
            (head_coord, scheduler_coord[2][1]),
        )
        return logical_coord, head_dim_cta_coord

    @cute.jit
    def _get_kv_tile_span(
        self,
        blk_coord: cute.Coord,
        seqlen_q: Int32,
        seqlen_k: Int32,
        window_size_left: Optional[Int32],
        window_size_right: Optional[Int32],
        block_begin: Optional[cute.Tensor],
        block_end: Optional[cute.Tensor],
        cum_seqlen_q: Optional[cute.Tensor] = None,
    ):
        """Return the common KV traversal span for every warp-specialized role.

        Bidirectional metadata stores one inclusive contiguous block interval
        per query row. The base traversal already covers every KV position
        between the first and last query rows in this Q tile. Therefore only a
        block containing the first row can extend the span to the left, and only
        a block containing the last valid row can extend it to the right.
        """
        bidirectional_begin = None
        bidirectional_end = None
        if cutlass.const_expr(block_begin is not None):
            batch_coord = blk_coord[2][1]
            q_tile_begin = blk_coord[0] * self.cta_tiler[0]
            q_tile_end = cutlass.min(
                q_tile_begin + self.cta_tiler[0], seqlen_q
            ) - 1
            if cutlass.const_expr(cum_seqlen_q is not None):
                q_offset = cum_seqlen_q[batch_coord]
                bidirectional_begin = block_begin[q_offset + q_tile_begin]
                bidirectional_end = block_end[q_offset + q_tile_end]
            else:
                bidirectional_begin = block_begin[batch_coord, q_tile_begin]
                bidirectional_end = block_end[batch_coord, q_tile_end]
        return fmha_utils.FusedMask.get_trip_span(
            self.mask_type,
            blk_coord,
            self.cta_tiler,
            seqlen_q,
            seqlen_k,
            window_size_left,
            window_size_right,
            bidirectional_begin,
            bidirectional_end,
        )

    @cute.jit
    def _qk_mma_stage(
        self,
        qk_tiled_mma: cute.TiledMma,
        tStS: cute.Tensor,
        tSrQ: cute.Tensor,
        tSrK: cute.Tensor,
        accumulate: cutlass.Constexpr,
    ):
        """Accumulate one Q/K head-dimension stage."""
        num_kphases = cute.size(tSrQ, mode=[2])
        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
            kphase_coord = (None, None, kphase_idx)
            qk_tiled_mma.set(
                tcgen05.Field.ACCUMULATE,
                accumulate or kphase_idx != 0,
            )
            cute.gemm(
                qk_tiled_mma,
                tStS,
                tSrQ[kphase_coord],
                tSrK[kphase_coord],
                tStS,
            )

    @cute.jit
    def _pv_mma_stage(
        self,
        pv_tiled_mma: cute.TiledMma,
        tOtO: cute.Tensor,
        tOrP: cute.Tensor,
        tOrV: cute.Tensor,
        accumulate: cutlass.Constexpr,
    ):
        """Accumulate one V/O head-dimension stage."""
        num_kphases = cute.size(tOrP, mode=[2])
        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
            kphase_coord = (None, None, kphase_idx)
            pv_tiled_mma.set(
                tcgen05.Field.ACCUMULATE,
                accumulate or kphase_idx != 0,
            )
            cute.gemm(
                pv_tiled_mma,
                tOtO,
                tOrP[kphase_coord],
                tOrV[kphase_coord],
                tOtO,
            )

    @cute.jit
    def __call__(
        self,
        q_tensor: cute.Tensor,  # (B, S_q, H_q, D) — B,S_q,H_q dynamic; D static
        kv_cache: cute.Tensor,  # (B, 2, H_kv, S_k, D) — B,H_kv,S_k dynamic; D static
        o_tensor: cute.Tensor,  # (B, S_q, H_q, D) — same layout as Q
        cum_seqlen_k: cute.Tensor,  # (B+1,) Int32 — cumulative KV sequence lengths
        window_size_left: Int32,
        attention_scale: Float32,
        scale_q: Float32,
        scale_k: Float32,
        scale_v: Float32,
        inv_scale_o: Float32,
        sm_count: Int32,
        stream: cuda.CUstream,
        skip_softmax_count: Optional[cute.Tensor] = None,   # Int32[1]; verify builds only
        total_softmax_count: Optional[cute.Tensor] = None,  # (perf builds pass None ->
        # the counting atomics are compile-time eliminated)
        skip_softmax_scale_table: Optional[cute.Tensor] = None,  # Int32[2N] (bin, S) pairs; kernel derives per-seq lambda
        skip_softmax_cum_seqlen_k: Optional[cute.Tensor] = None,  # (B+1,) Int32 ACTUAL cumulative KV lengths for
                                                                  # the lookup (cum_seqlen_k may be padded)
    ):
        """Execute the Fused Multi-Head Attention operation on the provided tensors.

        This method prepares the input tensors for processing, validates their shapes and types,
        configures the computation parameters, and launches the CUDA kernel.

        The method handles:
        1. Tensor layout transformations for specific memory access patterns
        2. Validation of tensor shapes and data types
        3. Initialization of hardware-specific parameters and memory layouts
        4. Configuration of TMA (Tensor Memory Access) operations
        5. Grid and work scheduling computation
        6. Kernel launch with appropriate parameters

        The softmax scale is computed as:
            scale_softmax = attention_scale * scale_q * scale_k
        For FP16, pass unit dequant scales. For FP8, pass Q/K dequant scales
        separately so only quantization factors are folded into attention_scale.

        :param q_tensor: The query tensor (B, S_q, H_q, D) with dynamic B, S_q, H_q
        :type q_tensor: cute.Tensor
        :param kv_cache: The KV cache tensor (B, 2, H_kv, S_k, D) with dynamic B, H_kv, S_k
        :type kv_cache: cute.Tensor
        :param o_tensor: The output tensor (B, S_q, H_q, D)
        :type o_tensor: cute.Tensor
        :param window_size_left: Left-side sliding window size for attention masking.
        :type window_size_left: Int32
        :param attention_scale: Absolute multiplier applied to QK^T before softmax.
        :type attention_scale: Float32
        :param scale_q: Dequantization scale for Q (quant→orig). 1.0 for FP16.
        :type scale_q: Float32
        :param scale_k: Dequantization scale for K (quant→orig). 1.0 for FP16.
        :type scale_k: Float32
        :param scale_v: Dequantization scale for V (quant→orig). 1.0 for FP16.
        :type scale_v: Float32
        :param inv_scale_o: Inverse output quantization scale. 1.0 for FP16 output.
        :type inv_scale_o: Float32
        :param stream: The CUDA stream to execute the kernel on
        :type stream: cuda.CUstream
        :raises TypeError: If tensor data types don't match or aren't supported
        :raises RuntimeError: If tensor layouts aren't in supported formats
        """
        # Softmax warps gate on this arg, the MMA warp on the ctor flag —
        # disagreement would compile inconsistent pipelines.
        assert (skip_softmax_scale_table is not None) == (
            self.skip_softmax_threshold is not None
        ), "pass skip_softmax_scale_table iff the class was built with skip enabled"
        assert (skip_softmax_cum_seqlen_k is not None) == (
            skip_softmax_scale_table is not None
        ), "skip_softmax_cum_seqlen_k accompanies skip_softmax_scale_table"
        scale_softmax = scale_q * scale_k
        if attention_scale != 1.0:
            scale_softmax *= attention_scale
        scale_softmax_log2 = scale_softmax * self.log2_e
        scale_output = scale_v * inv_scale_o
        b = q_tensor.layout.shape[0]
        s_q = q_tensor.layout.shape[1]
        h_q = q_tensor.layout.shape[2]
        h_k = kv_cache.layout.shape[2]
        cap = kv_cache.layout.shape[3]
        s_lse = s_q
        d = self.head_dim

        q_iter = q_tensor.iterator
        # KV cache shape[3] = cap (physical capacity, for stride computation).
        # Per-batch actual KV lengths come from cum_seqlen_k at runtime.
        kv_base = kv_cache.iterator
        stride_kv_head = cap * d
        stride_kv_select = h_k * stride_kv_head
        k_iter = kv_base
        v_iter = kv_base + stride_kv_select
        o_iter = o_tensor.iterator

        cum_seqlen_q = None
        lse_iter = None
        h_r = h_q // h_k
        # Always use batch-strided layout (not packed varlen).
        # cum_seqlen_k is only used inside the kernel for per-batch seqlen_k override.
        qo_offset = 0
        kv_offset = 0
        b_qo = b
        b_kv = b
        stride_b_qo = h_r * h_k * s_q * d
        stride_b_kv = 2 * stride_kv_select
        b_lse = b
        stride_b_lse = h_r * h_k * s_lse

        # (s, d, ((h_r, h_k), b))
        q_layout = cute.make_layout(
            (s_q, d, ((h_r, h_k), b_qo)),
            stride=(d * h_r * h_k, 1, ((d, d * h_r), stride_b_qo)),
        )
        q = cute.make_tensor(q_iter + qo_offset, q_layout)
        # (s, d, ((h_r, h_k), b)), 0-stride for h_r to broadcast
        k_layout = cute.make_layout(
            (cap, d, ((h_r, h_k), b_kv)),
            stride=(d, 1, ((0, stride_kv_head), stride_b_kv)),
        )
        k = cute.make_tensor(k_iter + kv_offset, k_layout)
        # (d, s, ((h_r, h_k), b)), 0-stride for h_r to broadcast
        v_layout = cute.make_layout(
            (d, cap, ((h_r, h_k), b_kv)),
            stride=(1, d, ((0, stride_kv_head), stride_b_kv)),
        )
        v = cute.make_tensor(v_iter + kv_offset, v_layout)
        # (s, d, ((h_r, h_k), b))
        o_layout = cute.make_layout(
            (s_q, d, ((h_r, h_k), b_qo)),
            stride=(d * h_r * h_k, 1, ((d, d * h_r), stride_b_qo)),
        )
        o = cute.make_tensor(o_iter + qo_offset, o_layout)
        if cutlass.const_expr(lse_iter is not None):
            # (s, ((h_r, h_k), b))
            lse_layout = cute.make_layout(
                (s_lse, ((h_r, h_k), b_lse)),
                stride=(1, ((s_lse, h_r * s_lse), stride_b_lse)),
            )
            lse = cute.make_tensor(lse_iter, lse_layout)
        else:
            lse = None

        # setup static attributes before smem/grid/tma computation
        self.q_dtype = q.element_type
        self.k_dtype = k.element_type
        self.v_dtype = v.element_type
        self.o_dtype = o.element_type

        self.tile_sched_params, grid = fmha_utils.compute_grid(
            cute.shape((s_q, d, ((h_r, h_k), b))),
            self.cta_tiler,
            self.is_persistent,
            sm_count,
            head_dim_ctas=self.num_head_dim_ctas,
        )
        self.is_packed_qkv = False

        self.q_major_mode = utils.LayoutEnum.from_tensor(q).mma_major_mode()
        self.k_major_mode = utils.LayoutEnum.from_tensor(k).mma_major_mode()
        self.v_major_mode = utils.LayoutEnum.from_tensor(v).mma_major_mode()
        self.o_layout = utils.LayoutEnum.from_tensor(o)

        if cutlass.const_expr(self.q_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of q is not supported")
        if cutlass.const_expr(self.k_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of k is not supported")
        if cutlass.const_expr(self.v_major_mode != tcgen05.OperandMajorMode.MN):
            raise RuntimeError("The layout of v is not supported")

        # check type consistency
        if cutlass.const_expr(self.q_dtype != self.k_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.k_dtype}")
        if cutlass.const_expr(self.q_dtype != self.v_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.v_dtype}")
        if cutlass.const_expr(
            self.q_dtype != cutlass.Float8E4M3FN
            and self.q_dtype != cutlass.Float16
        ):
            raise TypeError("fmha_d256 supports FP8 E4M3 or FP16 Q/K/V only")
        if cutlass.const_expr(self.o_dtype != cutlass.Float16):
            raise TypeError("fmha_d256 supports FP16 output only")
        self._setup_attributes()

        cta_group = tcgen05.CtaGroup.ONE
        # the intermediate tensor p is from tmem & k-major
        p_source = tcgen05.OperandSource.TMEM
        p_major_mode = tcgen05.OperandMajorMode.K
        qk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            self.q_major_mode,
            self.k_major_mode,
            self.qk_acc_dtype,
            cta_group,
            self.qk_mma_tiler[:2],
        )
        pv_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.v_dtype,
            p_major_mode,
            self.v_major_mode,
            self.pv_acc_dtype,
            cta_group,
            self.pv_mma_tiler[:2],
            p_source,
        )

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (qk_tiled_mma.thr_id.shape,),
        )

        self.epi_tile = self.pv_mma_tiler[:2]

        q_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma,
            self.qk_mma_tiler,
            self.q_dtype,
            self.q_stage,
        )
        k_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma,
            self.qk_mma_tiler,
            self.k_dtype,
            self.kv_stage,
        )
        p_tmem_layout_staged = sm100_utils.make_smem_layout_a(
            pv_tiled_mma,
            self.pv_mma_tiler,
            self.q_dtype,
            self.acc_stage,
        )
        v_smem_layout_staged = sm100_utils.make_smem_layout_b(
            pv_tiled_mma,
            self.pv_mma_tiler,
            self.v_dtype,
            self.kv_stage,
        )
        o_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.o_dtype,
            self.o_layout,
            self.epi_tile,
            self.o_smem_stages,
        )

        # TMA load for Q
        tma_load_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(cta_group)
        tma_store_op = cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp()

        q_smem_layout = cute.select(q_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_q, tma_tensor_q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            q,
            q_smem_layout,
            self.qk_mma_tiler,
            qk_tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        # TMA load for K
        k_smem_layout = cute.select(k_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_k, tma_tensor_k = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op,
            k,
            k_smem_layout,
            self.qk_mma_tiler,
            qk_tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        # TMA load for V
        v_smem_layout = cute.select(v_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_v, tma_tensor_v = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op,
            v,
            v_smem_layout,
            self.pv_mma_tiler,
            pv_tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        o_smem_layout = cute.select(o_smem_layout_staged, mode=[0, 1])

        tma_atom_o, tma_tensor_o = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_store_op,
            o,
            o_smem_layout,
            self.epi_tile,
        )

        q_copy_size = cute.size_in_bytes(self.q_dtype, q_smem_layout)
        k_copy_size = cute.size_in_bytes(self.k_dtype, k_smem_layout)
        q_o_smem_bytes = max(
            cute.size_in_bytes(self.q_dtype, q_smem_layout_staged),
            cute.size_in_bytes(self.o_dtype, o_smem_layout_staged),
        )
        self.tma_copy_q_bytes = q_copy_size
        self.tma_copy_kv_bytes = k_copy_size

        @cute.struct
        class SharedStorage:
            # Pipeline barriers
            load_q_mbar_ptr: cute.struct.MemRange[Int64, self.q_stage * 2]
            load_kv_mbar_ptr: cute.struct.MemRange[Int64, self.kv_stage * 2]
            mma_s0_mbar_ptr: cute.struct.MemRange[Int64, self.mma_softmax_stage * 2]
            mma_s1_mbar_ptr: cute.struct.MemRange[Int64, self.mma_softmax_stage * 2]
            s0_corr_mbar_ptr: cute.struct.MemRange[Int64, self.softmax_corr_stage * 2]
            s1_corr_mbar_ptr: cute.struct.MemRange[Int64, self.softmax_corr_stage * 2]
            corr_epi_mbar_ptr: cute.struct.MemRange[Int64, self.epi_stage * 2]
            mma_corr_mbar_ptr: cute.struct.MemRange[Int64, self.mma_corr_stage * 2]
            epi_mma_mbar_ptr: cute.struct.MemRange[Int64, self.epi_mma_stage * 2]
            tmem_dealloc_mbar_ptr: cute.struct.MemRange[Int64, 1]
            # Tmem holding buffer
            tmem_holding_buf: Int32
            # skip-softmax (BLASST): per-warp skip votes exchanged across the 4
            # softmax warps, one buffer per ping-pong score buffer (Int8 per warp).
            s0_warp_wants_skip_softmax_exchange: cute.struct.MemRange[Int8, 4]
            s1_warp_wants_skip_softmax_exchange: cute.struct.MemRange[Int8, 4]
            # Smem tensors
            sQO: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, q_o_smem_bytes],
                self.buffer_align_bytes,
            ]
            sK: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, cute.cosize(k_smem_layout_staged)],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        # Compile-time dispatch: when use_sliding_window is False, pass None for
        # window_size_left to eliminate left-side window masking code in the kernel.
        if cutlass.const_expr(self.use_sliding_window):
            _wsl = window_size_left
        else:
            _wsl = None

        _wsr = Int32(0) if cutlass.const_expr(self.is_causal) else None

        # Launch the kernel synchronously
        self.kernel(
            qk_tiled_mma,
            pv_tiled_mma,
            tma_atom_q,
            tma_tensor_q,
            tma_atom_k,
            tma_tensor_k,
            tma_atom_v,
            tma_tensor_v,
            tma_atom_o,
            tma_tensor_o,
            o,
            cum_seqlen_q,
            cum_seqlen_k,
            lse,
            None,
            None,
            None,
            scale_softmax_log2,
            scale_softmax,
            scale_output,
            _wsl,
            _wsr,
            q_smem_layout_staged,
            k_smem_layout_staged,
            p_tmem_layout_staged,
            v_smem_layout_staged,
            o_smem_layout_staged,
            self.tile_sched_params,
            skip_softmax_count,
            total_softmax_count,
            skip_softmax_scale_table,
            skip_softmax_cum_seqlen_k,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def __call_vit__(
        self,
        q_tensor: cute.Tensor,   # (total_S, H_q, D) — packed varlen
        k_tensor: cute.Tensor,   # (total_S, H_kv, D) — packed varlen
        v_tensor: cute.Tensor,   # (total_S, H_kv, D) — packed varlen
        o_tensor: cute.Tensor,   # (total_S, H_q, D)
        cu_seqlens: cute.Tensor,  # (B+1,) Int32
        max_seqlen: Int32,
        scale_softmax_log2: Float32,
        scale_softmax: Float32,
        scale_output: Float32,
        sm_count: Int32,
        stream: cuda.CUstream,
    ):
        """ViT FMHA: packed varlen, separate Q/K/V, bidirectional (no causal mask).

        All sequences are packed into flat [total_S, H, D] tensors with boundaries
        defined by cu_seqlens.  Each sequence attends to all tokens in that sequence
        (PADDING / RESIDUAL_MASK — no causal ordering).

        max_seqlen is the longest individual sequence length (not total_S).
        It controls the grid size and per-sequence tile math. TMA descriptors
        stay bounded by the compact total_S tensor extent.
        """
        assert self.skip_softmax_threshold is None, (
            "skip-softmax is not supported on the ViT entry")
        total_s = q_tensor.layout.shape[0]
        s_q = max_seqlen
        h_q = q_tensor.layout.shape[1]
        h_k = k_tensor.layout.shape[1]
        d = self.head_dim

        b = cu_seqlens.layout.shape[0] - 1
        h_r = h_q // h_k

        q_iter = q_tensor.iterator
        k_iter = k_tensor.iterator
        v_iter = v_tensor.iterator
        o_iter = o_tensor.iterator

        cum_seqlen_q = cu_seqlens
        cum_seqlen_k = cu_seqlens

        # Compact packed-varlen descriptor tensors. Per-batch tile offsets are
        # applied in the device kernel with cu_seqlens; descriptor OOB is based
        # on total_s, not on the synthetic max_seqlen * batch envelope.
        q_layout = cute.make_layout(
            (total_s, d, (h_r, h_k)),
            stride=(d * h_r * h_k, 1, (d, d * h_r)),
        )
        q = cute.make_tensor(q_iter, q_layout)
        k_layout = cute.make_layout(
            (total_s, d, (h_r, h_k)),
            stride=(d * h_k, 1, (0, d)),
        )
        k = cute.make_tensor(k_iter, k_layout)
        v_layout = cute.make_layout(
            (d, total_s, (h_r, h_k)),
            stride=(1, d * h_k, (0, d)),
        )
        v = cute.make_tensor(v_iter, v_layout)
        o_layout = cute.make_layout(
            (total_s, d, (h_r, h_k)),
            stride=(d * h_r * h_k, 1, (d, d * h_r)),
        )
        o = cute.make_tensor(o_iter, o_layout)
        lse = None

        self.q_dtype = q.element_type
        self.k_dtype = k.element_type
        self.v_dtype = v.element_type
        self.o_dtype = o.element_type

        self.tile_sched_params, grid = fmha_utils.compute_grid(
            cute.shape((s_q, d, ((h_r, h_k), b))),
            self.cta_tiler,
            self.is_persistent,
            sm_count,
            head_dim_ctas=self.num_head_dim_ctas,
        )
        self.is_packed_qkv = True

        self.q_major_mode = utils.LayoutEnum.from_tensor(q).mma_major_mode()
        self.k_major_mode = utils.LayoutEnum.from_tensor(k).mma_major_mode()
        self.v_major_mode = utils.LayoutEnum.from_tensor(v).mma_major_mode()
        self.o_layout = utils.LayoutEnum.from_tensor(o)

        if cutlass.const_expr(self.q_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of q is not supported")
        if cutlass.const_expr(self.k_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of k is not supported")
        if cutlass.const_expr(self.v_major_mode != tcgen05.OperandMajorMode.MN):
            raise RuntimeError("The layout of v is not supported")

        if cutlass.const_expr(self.q_dtype != self.k_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.k_dtype}")
        if cutlass.const_expr(self.q_dtype != self.v_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.v_dtype}")
        if cutlass.const_expr(
            self.q_dtype != cutlass.Float8E4M3FN
            and self.q_dtype != cutlass.Float16
        ):
            raise TypeError("fmha_d256 supports FP8 E4M3 or FP16 Q/K/V only")
        if cutlass.const_expr(self.o_dtype != cutlass.Float16):
            raise TypeError("fmha_d256 supports FP16 output only")
        self._setup_attributes()

        cta_group = tcgen05.CtaGroup.ONE
        p_source = tcgen05.OperandSource.TMEM
        p_major_mode = tcgen05.OperandMajorMode.K
        qk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype, self.q_major_mode, self.k_major_mode,
            self.qk_acc_dtype, cta_group, self.qk_mma_tiler[:2],
        )
        pv_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.v_dtype, p_major_mode, self.v_major_mode,
            self.pv_acc_dtype, cta_group, self.pv_mma_tiler[:2], p_source,
        )

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (qk_tiled_mma.thr_id.shape,),
        )
        self.epi_tile = self.pv_mma_tiler[:2]

        q_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma, self.qk_mma_tiler, self.q_dtype, self.q_stage)
        k_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma, self.qk_mma_tiler, self.k_dtype, self.kv_stage)
        p_tmem_layout_staged = sm100_utils.make_smem_layout_a(
            pv_tiled_mma, self.pv_mma_tiler, self.q_dtype, self.acc_stage)
        v_smem_layout_staged = sm100_utils.make_smem_layout_b(
            pv_tiled_mma, self.pv_mma_tiler, self.v_dtype, self.kv_stage)
        o_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.o_dtype, self.o_layout, self.epi_tile, self.o_smem_stages)

        tma_load_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(cta_group)
        tma_store_op = cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp()

        q_smem_layout = cute.select(q_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_q, tma_tensor_q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op, q, q_smem_layout, self.qk_mma_tiler,
            qk_tiled_mma, self.cluster_layout_vmnk.shape)

        k_smem_layout = cute.select(k_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_k, tma_tensor_k = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, k, k_smem_layout, self.qk_mma_tiler,
            qk_tiled_mma, self.cluster_layout_vmnk.shape)

        v_smem_layout = cute.select(v_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_v, tma_tensor_v = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, v, v_smem_layout, self.pv_mma_tiler,
            pv_tiled_mma, self.cluster_layout_vmnk.shape)

        o_smem_layout = cute.select(o_smem_layout_staged, mode=[0, 1])
        tma_atom_o, tma_tensor_o = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_store_op, o, o_smem_layout, self.epi_tile)

        q_copy_size = cute.size_in_bytes(self.q_dtype, q_smem_layout)
        k_copy_size = cute.size_in_bytes(self.k_dtype, k_smem_layout)
        q_o_smem_bytes = max(
            cute.size_in_bytes(self.q_dtype, q_smem_layout_staged),
            cute.size_in_bytes(self.o_dtype, o_smem_layout_staged),
        )
        self.tma_copy_q_bytes = q_copy_size
        self.tma_copy_kv_bytes = k_copy_size

        @cute.struct
        class SharedStorage:
            load_q_mbar_ptr: cute.struct.MemRange[Int64, self.q_stage * 2]
            load_kv_mbar_ptr: cute.struct.MemRange[Int64, self.kv_stage * 2]
            mma_s0_mbar_ptr: cute.struct.MemRange[Int64, self.mma_softmax_stage * 2]
            mma_s1_mbar_ptr: cute.struct.MemRange[Int64, self.mma_softmax_stage * 2]
            s0_corr_mbar_ptr: cute.struct.MemRange[Int64, self.softmax_corr_stage * 2]
            s1_corr_mbar_ptr: cute.struct.MemRange[Int64, self.softmax_corr_stage * 2]
            corr_epi_mbar_ptr: cute.struct.MemRange[Int64, self.epi_stage * 2]
            mma_corr_mbar_ptr: cute.struct.MemRange[Int64, self.mma_corr_stage * 2]
            epi_mma_mbar_ptr: cute.struct.MemRange[Int64, self.epi_mma_stage * 2]
            tmem_dealloc_mbar_ptr: cute.struct.MemRange[Int64, 1]
            tmem_holding_buf: Int32
            # skip-softmax (BLASST): per-warp skip votes exchanged across the 4
            # softmax warps, one buffer per ping-pong score buffer (Int8 per warp).
            s0_warp_wants_skip_softmax_exchange: cute.struct.MemRange[Int8, 4]
            s1_warp_wants_skip_softmax_exchange: cute.struct.MemRange[Int8, 4]
            sQO: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, q_o_smem_bytes],
                self.buffer_align_bytes]
            sK: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, cute.cosize(k_smem_layout_staged)],
                self.buffer_align_bytes]

        self.shared_storage = SharedStorage

        # ViT: bidirectional — no sliding window, no causal masking.
        # Both window sizes are None (is_causal=False) so apply_mask only
        # applies RESIDUAL_MASK for out-of-bounds elements on partial tiles.
        _wsl = None
        _wsr = Int32(0) if cutlass.const_expr(self.is_causal) else None

        self.kernel(
            qk_tiled_mma, pv_tiled_mma,
            tma_atom_q, tma_tensor_q,
            tma_atom_k, tma_tensor_k,
            tma_atom_v, tma_tensor_v,
            tma_atom_o, tma_tensor_o, o,
            cum_seqlen_q, cum_seqlen_k, lse,
            None,
            None,
            None,
            scale_softmax_log2, scale_softmax, scale_output,
            _wsl, _wsr,
            q_smem_layout_staged, k_smem_layout_staged,
            p_tmem_layout_staged, v_smem_layout_staged,
            o_smem_layout_staged, self.tile_sched_params,
            None, None, None, None,
        ).launch(
            grid=grid, block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk, stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def __call_paged_ragged__(
        self,
        q_tensor: cute.Tensor,
        kv_cache_pool: cute.Tensor,
        kv_cache_page_list: cute.Tensor,
        o_tensor: cute.Tensor,
        cum_seqlen_k: cute.Tensor,
        window_size_left: Int32,
        attention_scale: Float32,
        scale_q: Float32,
        scale_k: Float32,
        scale_v: Float32,
        inv_scale_o: Float32,
        sm_count: Int32,
        stream: cuda.CUstream,
        cum_seqlen_q: cute.Tensor,
        max_seqlen_q: Int32,
        attention_sinks: cute.Tensor,
        has_attention_sinks: Int32,
        block_begin: Optional[cute.Tensor] = None,
        block_end: Optional[cute.Tensor] = None,
    ):
        """D512 LLM FMHA over packed Q/O and a native paged KV cache."""
        self.__call_paged__(
            q_tensor,
            kv_cache_pool,
            kv_cache_page_list,
            o_tensor,
            cum_seqlen_k,
            block_begin,
            block_end,
            window_size_left,
            attention_scale,
            scale_q,
            scale_k,
            scale_v,
            inv_scale_o,
            sm_count,
            stream,
            cum_seqlen_q=cum_seqlen_q,
            max_seqlen_q=max_seqlen_q,
            attention_sinks=attention_sinks,
            has_attention_sinks=has_attention_sinks,
        )

    @cute.jit
    def __call_paged__(
        self,
        q_tensor: cute.Tensor,  # (B, S_q, H_q, D) — B,S_q,H_q dynamic; D static
        kv_cache_pool: cute.Tensor,  # logical (num_pages, H_kv, tokens_per_page, D)
        kv_cache_page_list: cute.Tensor,  # (B, 2, max_pages_per_seq) Int32
        o_tensor: cute.Tensor,  # (B, S_q, H_q, D) — same layout as Q
        cum_seqlen_k: cute.Tensor,  # (B+1,) Int32 — cumulative KV sequence lengths
        # D512 BIDIRECTIONAL adds these two tensors to the paged ABI.
        block_begin: Optional[cute.Tensor],  # (B, S_q) or packed (T,) Int32, inclusive
        block_end: Optional[cute.Tensor],  # (B, S_q) or packed (T,) Int32, inclusive
        window_size_left: Int32,
        attention_scale: Float32,
        scale_q: Float32,
        scale_k: Float32,
        scale_v: Float32,
        inv_scale_o: Float32,
        sm_count: Int32,
        stream: cuda.CUstream,
        skip_softmax_count: Optional[cute.Tensor] = None,   # Int32[1]; verify builds only
        total_softmax_count: Optional[cute.Tensor] = None,  # (perf builds pass None ->
        # the counting atomics are compile-time eliminated)
        skip_softmax_scale_table: Optional[cute.Tensor] = None,  # Int32[2N] (bin, S) pairs; kernel derives per-seq lambda
        skip_softmax_cum_seqlen_k: Optional[cute.Tensor] = None,  # (B+1,) Int32 ACTUAL cumulative KV lengths for
                                                                  # the lookup (cum_seqlen_k may be padded)
        cum_seqlen_q: Optional[cute.Tensor] = None,  # (B+1,) Int32 for packed Q/O
        max_seqlen_q: Optional[Int32] = None,
        attention_sinks: Optional[cute.Tensor] = None,
        has_attention_sinks: Optional[Int32] = None,
    ):
        """LLM FMHA over paged KV cache.

        High-performance paged mode maps one logical K/V tile to one physical
        KV page and keeps the existing TMA load pipeline. Therefore
        tokens_per_page must match the K tile width (128 for these variants).
        The logical pool shape is (P,H,T,D); dynamic strides select the physical
        pool layout, either (P,H,T,D) or (P,T,H,D).

        With MaskEnum.BIDIRECTIONAL, block_begin/block_end add an inclusive KV
        interval to the base causal/sliding mask for each query row. Packed
        ranges use Q offsets for indexing and sequence-relative KV positions
        (including cached history) for their values.
        Text/padding rows contain -1/-2, and every row in each disjoint
        contiguous run repeats that run's begin/end. Both tensors must be
        present together. Other mask types require both tensors to be None.

        attention_scale is the absolute model-defined QK^T multiplier.
        """
        # Softmax warps gate on this arg, the MMA warp on the ctor flag —
        # disagreement would compile inconsistent pipelines.
        assert (skip_softmax_scale_table is not None) == (
            self.skip_softmax_threshold is not None
        ), "pass skip_softmax_scale_table iff the class was built with skip enabled"
        assert (skip_softmax_cum_seqlen_k is not None) == (
            skip_softmax_scale_table is not None
        ), "skip_softmax_cum_seqlen_k accompanies skip_softmax_scale_table"
        if cutlass.const_expr((block_begin is None) != (block_end is None)):
            raise ValueError(
                "block_begin and block_end must be both set or both None"
            )
        if cutlass.const_expr((cum_seqlen_q is None) != (max_seqlen_q is None)):
            raise ValueError(
                "packed paged FMHA requires cum_seqlen_q and max_seqlen_q together"
            )
        if cutlass.const_expr(
            self.mask_type is fmha_utils.MaskEnum.BIDIRECTIONAL
            and block_begin is None
        ):
            raise ValueError(
                "BIDIRECTIONAL requires block_begin and block_end"
            )
        if cutlass.const_expr(
            self.mask_type is not fmha_utils.MaskEnum.BIDIRECTIONAL
            and block_begin is not None
        ):
            raise ValueError(
                "block_begin and block_end require MaskEnum.BIDIRECTIONAL"
            )
        if cutlass.const_expr(block_begin is not None):
            if cutlass.const_expr(
                self.head_dim != 512
                or q_tensor.element_type != cutlass.Float16
            ):
                raise TypeError(
                    "BIDIRECTIONAL paged FMHA supports FP16 head dimension 512 only"
                )
            if cutlass.const_expr(
                block_begin.element_type != cutlass.Int32
                or block_end.element_type != cutlass.Int32
            ):
                raise TypeError(
                    "block_begin and block_end must contain Int32 values"
                )
        scale_softmax = scale_q * scale_k
        if attention_scale != 1.0:
            scale_softmax *= attention_scale
        scale_softmax_log2 = scale_softmax * self.log2_e
        scale_output = scale_v * inv_scale_o
        is_packed_qkv = cum_seqlen_q is not None
        if cutlass.const_expr(is_packed_qkv):
            total_s_q = q_tensor.layout.shape[0]
            b = cum_seqlen_q.layout.shape[0] - 1
            s_q = max_seqlen_q
            h_q = q_tensor.layout.shape[1]
        else:
            b = q_tensor.layout.shape[0]
            s_q = q_tensor.layout.shape[1]
            h_q = q_tensor.layout.shape[2]
        num_pages = kv_cache_pool.layout.shape[0]
        h_k = kv_cache_pool.layout.shape[1]
        tokens_per_page = kv_cache_pool.layout.shape[2]
        d = self.head_dim

        q_iter = q_tensor.iterator
        kv_pool_iter = kv_cache_pool.iterator
        o_iter = o_tensor.iterator

        h_r = h_q // h_k
        stride_kv_page = kv_cache_pool.layout.stride[0]
        stride_kv_head = kv_cache_pool.layout.stride[1]
        stride_kv_token = kv_cache_pool.layout.stride[2]

        if cutlass.const_expr(is_packed_qkv):
            q_layout = cute.make_layout(
                (total_s_q, d, (h_r, h_k)),
                stride=(d * h_r * h_k, 1, (d, d * h_r)),
            )
            q = cute.make_tensor(q_iter, q_layout)
        else:
            stride_b_qo = h_r * h_k * s_q * d
            q_layout = cute.make_layout(
                (s_q, d, ((h_r, h_k), b)),
                stride=(d * h_r * h_k, 1, ((d, d * h_r), stride_b_qo)),
            )
            q = cute.make_tensor(q_iter, q_layout)
        # Pool K: (tokens_per_page, d, ((h_r, h_k), page)), 0-stride h_r broadcast.
        k_layout = cute.make_layout(
            (tokens_per_page, d, ((h_r, h_k), num_pages)),
            stride=(stride_kv_token, 1, ((0, stride_kv_head), stride_kv_page)),
        )
        k = cute.make_tensor(kv_pool_iter, k_layout)
        # Pool V: (d, tokens_per_page, ((h_r, h_k), page)), 0-stride h_r broadcast.
        v_layout = cute.make_layout(
            (d, tokens_per_page, ((h_r, h_k), num_pages)),
            stride=(1, stride_kv_token, ((0, stride_kv_head), stride_kv_page)),
        )
        v = cute.make_tensor(kv_pool_iter, v_layout)
        if cutlass.const_expr(is_packed_qkv):
            o_layout = cute.make_layout(
                (total_s_q, d, (h_r, h_k)),
                stride=(d * h_r * h_k, 1, (d, d * h_r)),
            )
            o = cute.make_tensor(o_iter, o_layout)
        else:
            o_layout = cute.make_layout(
                (s_q, d, ((h_r, h_k), b)),
                stride=(d * h_r * h_k, 1, ((d, d * h_r), stride_b_qo)),
            )
            o = cute.make_tensor(o_iter, o_layout)
        lse = None
        self.is_packed_qkv = is_packed_qkv

        self.q_dtype = q.element_type
        self.k_dtype = k.element_type
        self.v_dtype = v.element_type
        self.o_dtype = o.element_type

        self.tile_sched_params, grid = fmha_utils.compute_grid(
            cute.shape((s_q, d, ((h_r, h_k), b))),
            self.cta_tiler,
            self.is_persistent,
            sm_count,
            head_dim_ctas=self.num_head_dim_ctas,
        )

        self.q_major_mode = utils.LayoutEnum.from_tensor(q).mma_major_mode()
        self.k_major_mode = utils.LayoutEnum.from_tensor(k).mma_major_mode()
        self.v_major_mode = utils.LayoutEnum.from_tensor(v).mma_major_mode()
        self.o_layout = utils.LayoutEnum.from_tensor(o)

        if cutlass.const_expr(self.q_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of q is not supported")
        if cutlass.const_expr(self.k_major_mode != tcgen05.OperandMajorMode.K):
            raise RuntimeError("The layout of k is not supported")
        if cutlass.const_expr(self.v_major_mode != tcgen05.OperandMajorMode.MN):
            raise RuntimeError("The layout of v is not supported")
        if cutlass.const_expr(self.q_dtype != self.k_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.k_dtype}")
        if cutlass.const_expr(self.q_dtype != self.v_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.v_dtype}")
        if cutlass.const_expr(
            self.q_dtype != cutlass.Float8E4M3FN
            and self.q_dtype != cutlass.Float16
        ):
            raise TypeError("fmha_d256 supports FP8 E4M3 or FP16 Q/K/V only")
        if cutlass.const_expr(self.o_dtype != cutlass.Float16):
            raise TypeError("fmha_d256 supports FP16 output only")
        self._setup_attributes()

        cta_group = tcgen05.CtaGroup.ONE
        p_source = tcgen05.OperandSource.TMEM
        p_major_mode = tcgen05.OperandMajorMode.K
        qk_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype, self.q_major_mode, self.k_major_mode,
            self.qk_acc_dtype, cta_group, self.qk_mma_tiler[:2])
        pv_tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.v_dtype, p_major_mode, self.v_major_mode,
            self.pv_acc_dtype, cta_group, self.pv_mma_tiler[:2], p_source)

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (qk_tiled_mma.thr_id.shape,),
        )
        self.epi_tile = self.pv_mma_tiler[:2]

        q_smem_layout_staged = sm100_utils.make_smem_layout_a(
            qk_tiled_mma, self.qk_mma_tiler, self.q_dtype, self.q_stage)
        k_smem_layout_staged = sm100_utils.make_smem_layout_b(
            qk_tiled_mma, self.qk_mma_tiler, self.k_dtype, self.kv_stage)
        p_tmem_layout_staged = sm100_utils.make_smem_layout_a(
            pv_tiled_mma, self.pv_mma_tiler, self.q_dtype, self.acc_stage)
        v_smem_layout_staged = sm100_utils.make_smem_layout_b(
            pv_tiled_mma, self.pv_mma_tiler, self.v_dtype, self.kv_stage)
        o_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.o_dtype, self.o_layout, self.epi_tile, self.o_smem_stages)

        tma_load_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(cta_group)
        tma_store_op = cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp()

        q_smem_layout = cute.select(q_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_q, tma_tensor_q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op, q, q_smem_layout, self.qk_mma_tiler,
            qk_tiled_mma, self.cluster_layout_vmnk.shape)

        k_smem_layout = cute.select(k_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_k, tma_tensor_k = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, k, k_smem_layout, self.qk_mma_tiler,
            qk_tiled_mma, self.cluster_layout_vmnk.shape)

        v_smem_layout = cute.select(v_smem_layout_staged, mode=[0, 1, 2])
        tma_atom_v, tma_tensor_v = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op, v, v_smem_layout, self.pv_mma_tiler,
            pv_tiled_mma, self.cluster_layout_vmnk.shape)

        o_smem_layout = cute.select(o_smem_layout_staged, mode=[0, 1])
        tma_atom_o, tma_tensor_o = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_store_op, o, o_smem_layout, self.epi_tile)

        q_copy_size = cute.size_in_bytes(self.q_dtype, q_smem_layout)
        k_copy_size = cute.size_in_bytes(self.k_dtype, k_smem_layout)
        q_o_smem_bytes = max(
            cute.size_in_bytes(self.q_dtype, q_smem_layout_staged),
            cute.size_in_bytes(self.o_dtype, o_smem_layout_staged),
        )
        self.tma_copy_q_bytes = q_copy_size
        self.tma_copy_kv_bytes = k_copy_size

        @cute.struct
        class SharedStorage:
            load_q_mbar_ptr: cute.struct.MemRange[Int64, self.q_stage * 2]
            load_kv_mbar_ptr: cute.struct.MemRange[Int64, self.kv_stage * 2]
            mma_s0_mbar_ptr: cute.struct.MemRange[Int64, self.mma_softmax_stage * 2]
            mma_s1_mbar_ptr: cute.struct.MemRange[Int64, self.mma_softmax_stage * 2]
            s0_corr_mbar_ptr: cute.struct.MemRange[Int64, self.softmax_corr_stage * 2]
            s1_corr_mbar_ptr: cute.struct.MemRange[Int64, self.softmax_corr_stage * 2]
            corr_epi_mbar_ptr: cute.struct.MemRange[Int64, self.epi_stage * 2]
            mma_corr_mbar_ptr: cute.struct.MemRange[Int64, self.mma_corr_stage * 2]
            epi_mma_mbar_ptr: cute.struct.MemRange[Int64, self.epi_mma_stage * 2]
            tmem_dealloc_mbar_ptr: cute.struct.MemRange[Int64, 1]
            tmem_holding_buf: Int32
            # skip-softmax (BLASST): per-warp skip votes exchanged across the 4
            # softmax warps, one buffer per ping-pong score buffer (Int8 per warp).
            s0_warp_wants_skip_softmax_exchange: cute.struct.MemRange[Int8, 4]
            s1_warp_wants_skip_softmax_exchange: cute.struct.MemRange[Int8, 4]
            sQO: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint8, q_o_smem_bytes],
                self.buffer_align_bytes]
            sK: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, cute.cosize(k_smem_layout_staged)],
                self.buffer_align_bytes]

        self.shared_storage = SharedStorage

        _wsl = window_size_left if cutlass.const_expr(self.use_sliding_window) else None
        _wsr = Int32(0) if cutlass.const_expr(self.is_causal) else None

        self.kernel(
            qk_tiled_mma, pv_tiled_mma,
            tma_atom_q, tma_tensor_q,
            tma_atom_k, tma_tensor_k,
            tma_atom_v, tma_tensor_v,
            tma_atom_o, tma_tensor_o, o,
            cum_seqlen_q, cum_seqlen_k, lse, kv_cache_page_list,
            block_begin, block_end,
            scale_softmax_log2, scale_softmax, scale_output,
            _wsl, _wsr,
            q_smem_layout_staged, k_smem_layout_staged,
            p_tmem_layout_staged, v_smem_layout_staged,
            o_smem_layout_staged, self.tile_sched_params,
            skip_softmax_count,
            total_softmax_count,
            skip_softmax_scale_table,
            skip_softmax_cum_seqlen_k,
            attention_sinks, has_attention_sinks,
        ).launch(
            grid=grid, block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk, stream=stream,
            min_blocks_per_mp=1,
        )

    #  GPU device kernel
    @cute.kernel
    def kernel(
        self,
        qk_tiled_mma: cute.TiledMma,
        pv_tiled_mma: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        mQ_qdl: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        mK_kdl: cute.Tensor,
        tma_atom_v: cute.CopyAtom,
        mV_dkl: cute.Tensor,
        tma_atom_o: cute.CopyAtom,
        mO_qdl: cute.Tensor,
        mO_gmem: cute.Tensor,
        cum_seqlen_q: Optional[cute.Tensor],
        cum_seqlen_k: Optional[cute.Tensor],
        mLSE: Optional[cute.Tensor],
        kv_cache_page_list: Optional[cute.Tensor],
        block_begin: Optional[cute.Tensor],
        block_end: Optional[cute.Tensor],
        scale_softmax_log2: Float32,
        scale_softmax: Float32,
        scale_output: Float32,
        window_size_left: Optional[Int32],
        window_size_right: Optional[Int32],
        q_smem_layout_staged: cute.ComposedLayout,
        k_smem_layout_staged: cute.ComposedLayout,
        p_tmem_layout_staged: cute.ComposedLayout,
        v_smem_layout_staged: cute.ComposedLayout,
        o_smem_layout_staged: cute.ComposedLayout,
        tile_sched_params: fmha_utils.FmhaStaticTileSchedulerParams,
        skip_softmax_count: Optional[cute.Tensor],
        total_softmax_count: Optional[cute.Tensor],
        skip_softmax_scale_table: Optional[cute.Tensor],
        skip_softmax_cum_seqlen_k: Optional[cute.Tensor],
        attention_sinks: Optional[cute.Tensor] = None,
        has_attention_sinks: Optional[Int32] = None,
    ):
        """The device kernel implementation of the Fused Multi-Head Attention.

        This kernel coordinates multiple specialized warps to perform different phases of the FMHA computation:
        1. Load warp: Loads Q, K, V data from global memory to shared memory using TMA
        2. MMA warp: Performs matrix multiplications (Q*K^T and P*V)
        3. Softmax warps: Compute softmax normalization on attention scores
        4. Correction warps: Apply adjustments to intermediate results
        5. Epilogue warp: Handles final output transformation and storage

        The kernel implements a complex pipeline with overlapping computation and memory operations,
        using tensor memory access (TMA) for efficient data loading, warp specialization for different
        computation phases, and optional attention masking.

        :param qk_tiled_mma: Tiled MMA for Q*K^T
        :type qk_tiled_mma: cute.TiledMma
        :param pv_tiled_mma: Tiled MMA for P*V
        :type pv_tiled_mma: cute.TiledMma
        :param tma_atom_q: TMA copy atom for query tensor
        :type tma_atom_q: cute.CopyAtom
        :param mQ_qdl: Partitioned query tensor
        :type mQ_qdl: cute.Tensor
        :param tma_atom_k: TMA copy atom for key tensor
        :type tma_atom_k: cute.CopyAtom
        :param mK_kdl: Partitioned key tensor
        :type mK_kdl: cute.Tensor
        :param tma_atom_v: TMA copy atom for value tensor
        :type tma_atom_v: cute.CopyAtom
        :param mV_dkl: Partitioned value tensor
        :type mV_dkl: cute.Tensor
        :param tma_atom_o: TMA copy atom for output tensor
        :type tma_atom_o: cute.CopyAtom
        :param mO_qdl: Partitioned output tensor
        :type mO_qdl: cute.Tensor
        :param scale_softmax_log2: The log2 scale factor for softmax
        :type scale_softmax_log2: Float32
        :param scale_softmax: The scale factor for softmax
        :type scale_softmax: Float32
        :param scale_output: The scale factor for the output
        :type scale_output: Float32
        :param window_size_left: Left-side sliding window size for attention masking.
        :type window_size_left: Optional[Int32]
        :param window_size_right: Right-side sliding window size for attention masking.
        :type window_size_right: Optional[Int32]
        :param q_smem_layout_staged: Shared memory layout for query tensor
        :type q_smem_layout_staged: cute.ComposedLayout
        :param k_smem_layout_staged: Shared memory layout for key tensor
        :type k_smem_layout_staged: cute.ComposedLayout
        :param p_tmem_layout_staged: Tensor memory layout for probability matrix
        :type p_tmem_layout_staged: cute.ComposedLayout
        :param v_smem_layout_staged: Shared memory layout for value tensor
        :type v_smem_layout_staged: cute.ComposedLayout
        :param o_smem_layout_staged: Shared memory layout for output tensor
        :type o_smem_layout_staged: cute.ComposedLayout
        :param tile_sched_params: Scheduling parameters for work distribution
        :type tile_sched_params: fmha_utils.FmhaStaticTileSchedulerParams
        """
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        # coord inside cta
        tidx, _, _ = cute.arch.thread_idx()

        #
        # Prefetch tma desc
        #
        if warp_idx == self.load_warp_id:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_q)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_k)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_v)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_o)

        # Alloc
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        # skip-softmax (BLASST): per-warp skip-vote exchange buffers in SMEM.
        # With threshold=None the whole skip path is compile-time eliminated,
        # keeping the disabled path bit-identical to base.
        s0_warp_wants_skip_softmax_exchange = None
        s1_warp_wants_skip_softmax_exchange = None
        if cutlass.const_expr(self.skip_softmax_threshold is not None):
            s0_warp_wants_skip_softmax_exchange = (
                storage.s0_warp_wants_skip_softmax_exchange.get_tensor(
                    cute.make_layout((4,))
                )
            )
            s1_warp_wants_skip_softmax_exchange = (
                storage.s1_warp_wants_skip_softmax_exchange.get_tensor(
                    cute.make_layout((4,))
                )
            )

        load_q_producer, load_q_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.q_stage,
            producer_group=make_thread_cooperative_group(len([self.load_warp_id])),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            tx_count=self.tma_copy_q_bytes,
            barrier_storage=storage.load_q_mbar_ptr.data_ptr(),
        ).make_participants()
        load_kv_producer, load_kv_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.kv_stage,
            producer_group=make_thread_cooperative_group(len([self.load_warp_id])),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            tx_count=self.tma_copy_kv_bytes,
            barrier_storage=storage.load_kv_mbar_ptr.data_ptr(),
        ).make_participants()
        mma_s0_producer, mma_s0_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.mma_softmax_stage,
            producer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.softmax_warp_ids)
            ),
            barrier_storage=storage.mma_s0_mbar_ptr.data_ptr(),
        ).make_participants()
        mma_s1_producer, mma_s1_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.mma_softmax_stage,
            producer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.softmax_warp_ids)
            ),
            barrier_storage=storage.mma_s1_mbar_ptr.data_ptr(),
        ).make_participants()
        s0_corr_producer, s0_corr_consumer = pipeline.PipelineAsync.create(
            num_stages=self.softmax_corr_stage,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.softmax_warp_ids)
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            barrier_storage=storage.s0_corr_mbar_ptr.data_ptr(),
        ).make_participants()
        s1_corr_producer, s1_corr_consumer = pipeline.PipelineAsync.create(
            num_stages=self.softmax_corr_stage,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.softmax_warp_ids)
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            barrier_storage=storage.s1_corr_mbar_ptr.data_ptr(),
        ).make_participants()
        corr_epi_producer, corr_epi_consumer = pipeline.PipelineAsync.create(
            num_stages=self.epi_stage,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len([self.epilogue_warp_id])
            ),
            barrier_storage=storage.corr_epi_mbar_ptr.data_ptr(),
        ).make_participants()
        mma_corr_producer, mma_corr_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.mma_corr_stage,
            producer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            barrier_storage=storage.mma_corr_mbar_ptr.data_ptr(),
        ).make_participants()
        epi_mma_producer, epi_mma_consumer = pipeline.PipelineAsync.create(
            num_stages=self.epi_mma_stage,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * len([self.epilogue_warp_id])
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len([self.mma_warp_id])
            ),
            barrier_storage=storage.epi_mma_mbar_ptr.data_ptr(),
        ).make_participants()
        tmem_dealloc_mbar_ptr = storage.tmem_dealloc_mbar_ptr.data_ptr()

        #  Correction & Epilogue & tmem barrier init
        if warp_idx == self.empty_warp_id:
            cute.arch.mbarrier_init(
                tmem_dealloc_mbar_ptr,
                self.threads_per_warp
                * len(
                    (
                        *self.softmax_warp_ids,
                        *self.correction_warp_ids,
                    )
                ),
            )
        cute.arch.mbarrier_init_fence()

        #  Generate smem tensor Q/K/V/O
        # (MMA, MMA_Q, MMA_D, PIPE)
        sQ = cute.make_tensor(
            cute.recast_ptr(
                storage.sQO.data_ptr(),
                swizzle_=q_smem_layout_staged.inner,
                dtype=self.q_dtype,
            ),
            q_smem_layout_staged.outer,
        )
        # (MMA, MMA_K, MMA_D, PIPE)
        sK = storage.sK.get_tensor(
            k_smem_layout_staged.outer, swizzle=k_smem_layout_staged.inner
        )
        # (MMA, MMA_K, MMA_D, PIPE)
        # Strip swizzle info to reuse smem
        sV_ptr = cute.recast_ptr(sK.iterator, v_smem_layout_staged.inner)
        sV = cute.make_tensor(sV_ptr, v_smem_layout_staged.outer)
        # O reuses Q's SMEM after the MMA warp has finished reading Q.  The MMA
        # warp retains the Q pipeline token until the epilogue signals completion.
        sO_ptr = cute.recast_ptr(
            storage.sQO.data_ptr(),
            swizzle_=o_smem_layout_staged.inner,
            dtype=self.o_dtype,
        )
        sO = cute.make_tensor(sO_ptr, o_smem_layout_staged.outer)
        qk_thr_mma = qk_tiled_mma.get_slice(0)  # default 1sm
        pv_thr_mma = pv_tiled_mma.get_slice(0)  # default 1sm
        tSrQ = qk_thr_mma.make_fragment_A(sQ)
        tSrK = qk_thr_mma.make_fragment_B(sK)
        tOrV = pv_thr_mma.make_fragment_B(sV)
        qk_acc_shape = qk_thr_mma.partition_shape_C(
            (self.qk_mma_tiler[0], self.qk_mma_tiler[1])
        )
        tStS = qk_thr_mma.make_fragment_C(qk_acc_shape)
        pv_acc_shape = pv_thr_mma.partition_shape_C(
            (self.pv_mma_tiler[0], self.pv_mma_tiler[1])
        )
        tOtO = pv_thr_mma.make_fragment_C(pv_acc_shape)

        tStS0 = cute.make_tensor(tStS.iterator + self.tmem_s0_offset, tStS.layout)
        tStS1 = cute.make_tensor(tStS.iterator + self.tmem_s1_offset, tStS.layout)
        tOtO = cute.make_tensor(tOtO.iterator + self.tmem_o_offset, tOtO.layout)
        tOtO0 = tOtO
        tOtO1 = cute.make_tensor(
            tOtO.iterator + self.pv_mma_tiler[1], tOtO.layout
        )

        tP = cute.make_tensor(tStS.iterator, p_tmem_layout_staged.outer)
        tOrP = pv_thr_mma.make_fragment_A(tP)[None, None, None, 0]
        tOrP0 = cute.make_tensor(
            tOrP.iterator
            + self.qk_acc_dtype.width // self.q_dtype.width * self.tmem_p0_offset,
            tOrP.layout,
        )
        tOrP1 = cute.make_tensor(
            tOrP.iterator
            + self.qk_acc_dtype.width // self.q_dtype.width * self.tmem_p1_offset,
            tOrP.layout,
        )
        self.cta_sync_barrier.arrive_and_wait()
        # ///////////////////////////////////////////////////////////////////////////////
        #  EMPTY
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.empty_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)

        # ///////////////////////////////////////////////////////////////////////////////
        #  LOAD
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)

            tile_sched = fmha_utils.create_fmha_static_tile_scheduler(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            while work_tile.is_valid_tile:
                curr_block_coord, head_dim_cta_coord = self._decode_work_tile(
                    work_tile.tile_idx
                )
                batch_coord = curr_block_coord[2][1]
                continue_cond = False
                cuseqlen_q = Int32(0)
                seqlen_q = mQ_qdl.shape[0]
                if cutlass.const_expr(cum_seqlen_q is not None):
                    cuseqlen_q = cum_seqlen_q[batch_coord]
                    seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                    continue_cond = not fmha_utils.FmhaStaticTileScheduler.check_valid_work_for_seqlen_q(
                        self.cta_tiler[0],
                        curr_block_coord[0],
                        seqlen_q,
                    )
                if not continue_cond:
                    mQ_qdl_ = mQ_qdl
                    mK_kdl_ = mK_kdl
                    mV_dkl_ = mV_dkl
                    seqlen_k = mK_kdl.shape[0]
                    curr_block_coord_q = curr_block_coord
                    curr_block_coord_kv = curr_block_coord

                    if cutlass.const_expr(
                        cum_seqlen_q is not None and self.is_packed_qkv
                    ):
                        logical_offset_mQ = (
                            cuseqlen_q,
                            0,
                            (0, 0),
                        )
                        mQ_qdl_ = cute.domain_offset(logical_offset_mQ, mQ_qdl)
                        curr_block_coord_q = (
                            curr_block_coord[0],
                            curr_block_coord[1],
                            curr_block_coord[2][0],
                        )

                    if cutlass.const_expr(cum_seqlen_k is not None):
                        cuseqlen_k = cum_seqlen_k[batch_coord]
                        seqlen_k = cum_seqlen_k[batch_coord + 1] - cuseqlen_k
                        # kv_cache_page_list is a compile-time constant here and is always a real
                        # tensor for every current caller of __call_paged__ (run()'s paged_kv=True
                        # branch), so this branch is unreachable in practice; it exists only to
                        # keep this const_expr consistent with the non-paged __call__'s dense
                        # packed-Q + packed-KV offset math should a future caller ever compile
                        # __call_paged__ with kv_cache_page_list=None.
                        if cutlass.const_expr(
                            cum_seqlen_q is not None
                            and self.is_packed_qkv
                            and kv_cache_page_list is None
                        ):
                            logical_offset_mK = (
                                cuseqlen_k,
                                0,
                                (0, 0),
                            )
                            logical_offset_mV = (
                                0,
                                cuseqlen_k,
                                (0, 0),
                            )
                            mK_kdl_ = cute.domain_offset(logical_offset_mK, mK_kdl)
                            mV_dkl_ = cute.domain_offset(logical_offset_mV, mV_dkl)
                            curr_block_coord_kv = (
                                curr_block_coord[0],
                                curr_block_coord[1],
                                curr_block_coord[2][0],
                            )

                    # Local tile partition global tensors
                    # (bM, bK, loopM, loopK, loopL)
                    gQ_qdl = cute.flat_divide(
                        mQ_qdl_, cute.select(self.qk_mma_tiler, mode=[0, 2])
                    )
                    tSgQ_qdl = qk_thr_mma.partition_A(gQ_qdl)
                    tQsQ, tQgQ_qdl = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_q,
                        0,  # no multicast
                        cute.make_layout(1),
                        cute.group_modes(sQ, 0, 3),
                        cute.group_modes(tSgQ_qdl, 0, 3),
                    )
                    tQgQ0 = tQgQ_qdl[None, None, 0, curr_block_coord_q[2]]
                    if cutlass.const_expr(self.q_head_stages == 4):
                        tQgQ1 = tQgQ_qdl[None, None, 1, curr_block_coord_q[2]]
                        tQgQ2 = tQgQ_qdl[None, None, 2, curr_block_coord_q[2]]
                        tQgQ3 = tQgQ_qdl[None, None, 3, curr_block_coord_q[2]]

                    gK_kdl = cute.flat_divide(
                        mK_kdl_, cute.select(self.qk_mma_tiler, mode=[1, 2])
                    )
                    tSgK_kdl = qk_thr_mma.partition_B(gK_kdl)
                    tKsK, tKgK_kdl = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_k,
                        0,  # no multicast
                        cute.make_layout(1),
                        cute.group_modes(sK, 0, 3),
                        cute.group_modes(tSgK_kdl, 0, 3),
                    )
                    if cutlass.const_expr(kv_cache_page_list is None):
                        tKgK0 = tKgK_kdl[
                            None, None, 0, curr_block_coord_kv[2]
                        ]
                        if cutlass.const_expr(self.q_head_stages == 4):
                            tKgK1 = tKgK_kdl[
                                None, None, 1, curr_block_coord_kv[2]
                            ]
                            tKgK2 = tKgK_kdl[
                                None, None, 2, curr_block_coord_kv[2]
                            ]
                            tKgK3 = tKgK_kdl[
                                None, None, 3, curr_block_coord_kv[2]
                            ]

                    gV_dkl = cute.flat_divide(
                        mV_dkl_, cute.select(self.pv_mma_tiler, mode=[1, 2])
                    )
                    tSgV_dkl = pv_thr_mma.partition_B(gV_dkl)
                    tVsV, tVgV_dkl = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_v,
                        0,  # no multicast
                        cute.make_layout(1),
                        cute.group_modes(sV, 0, 3),
                        cute.group_modes(tSgV_dkl, 0, 3),
                    )
                    if cutlass.const_expr(kv_cache_page_list is None):
                        tVgV0 = tVgV_dkl[
                            None,
                            head_dim_cta_coord * self.o_head_stages,
                            None,
                            curr_block_coord_kv[2],
                        ]
                        if cutlass.const_expr(self.o_head_stages == 2):
                            tVgV1 = tVgV_dkl[
                                None,
                                head_dim_cta_coord * self.o_head_stages + 1,
                                None,
                                curr_block_coord_kv[2],
                            ]

                    # Load the full logical Q head in 128-column stages. The MMA
                    # warp retains every consumer token until O no longer aliases
                    # this shared-memory allocation.
                    q_coord = curr_block_coord_q[0]
                    q_handle = load_q_producer.acquire_and_advance()
                    cute.copy(
                        tma_atom_q,
                        tQgQ0[None, q_coord],
                        tQsQ[None, q_handle.index],
                        tma_bar_ptr=q_handle.barrier,
                    )
                    if cutlass.const_expr(self.q_head_stages == 4):
                        q_handle = load_q_producer.acquire_and_advance()
                        cute.copy(
                            tma_atom_q,
                            tQgQ1[None, q_coord],
                            tQsQ[None, q_handle.index],
                            tma_bar_ptr=q_handle.barrier,
                        )
                        q_handle = load_q_producer.acquire_and_advance()
                        cute.copy(
                            tma_atom_q,
                            tQgQ2[None, q_coord],
                            tQsQ[None, q_handle.index],
                            tma_bar_ptr=q_handle.barrier,
                        )
                        q_handle = load_q_producer.acquire_and_advance()
                        cute.copy(
                            tma_atom_q,
                            tQgQ3[None, q_coord],
                            tQsQ[None, q_handle.index],
                            tma_bar_ptr=q_handle.barrier,
                        )

                    (
                        seqlen_kv_loop_start,
                        seqlen_kv_loop_steps,
                    ) = self._get_kv_tile_span(
                        curr_block_coord,
                        seqlen_q,
                        seqlen_k,
                        window_size_left,
                        window_size_right,
                        block_begin,
                        block_end,
                        cum_seqlen_q,
                    )
                    kv_coord = seqlen_kv_loop_start
                    for i in cutlass.range(0, seqlen_kv_loop_steps, 1, unroll=1):
                        k_handle = load_kv_producer.acquire_and_advance()
                        if cutlass.const_expr(kv_cache_page_list is None):
                            cute.copy(
                                tma_atom_k,
                                tKgK0[None, kv_coord],
                                tKsK[None, k_handle.index],
                                tma_bar_ptr=k_handle.barrier,
                            )
                        else:
                            k_page = kv_cache_page_list[batch_coord, 0, kv_coord]
                            k_l_coord = (curr_block_coord[2][0], k_page)
                            tKgK_page = tKgK_kdl[None, None, 0, k_l_coord]
                            cute.copy(
                                tma_atom_k,
                                tKgK_page[None, 0],
                                tKsK[None, k_handle.index],
                                tma_bar_ptr=k_handle.barrier,
                            )
                        if cutlass.const_expr(self.q_head_stages == 4):
                            k_handle = load_kv_producer.acquire_and_advance()
                            if cutlass.const_expr(kv_cache_page_list is None):
                                cute.copy(
                                    tma_atom_k,
                                    tKgK1[None, kv_coord],
                                    tKsK[None, k_handle.index],
                                    tma_bar_ptr=k_handle.barrier,
                                )
                            else:
                                tKgK_page = tKgK_kdl[None, None, 1, k_l_coord]
                                cute.copy(
                                    tma_atom_k,
                                    tKgK_page[None, 0],
                                    tKsK[None, k_handle.index],
                                    tma_bar_ptr=k_handle.barrier,
                                )
                            k_handle = load_kv_producer.acquire_and_advance()
                            if cutlass.const_expr(kv_cache_page_list is None):
                                cute.copy(
                                    tma_atom_k,
                                    tKgK2[None, kv_coord],
                                    tKsK[None, k_handle.index],
                                    tma_bar_ptr=k_handle.barrier,
                                )
                            else:
                                tKgK_page = tKgK_kdl[None, None, 2, k_l_coord]
                                cute.copy(
                                    tma_atom_k,
                                    tKgK_page[None, 0],
                                    tKsK[None, k_handle.index],
                                    tma_bar_ptr=k_handle.barrier,
                                )
                            k_handle = load_kv_producer.acquire_and_advance()
                            if cutlass.const_expr(kv_cache_page_list is None):
                                cute.copy(
                                    tma_atom_k,
                                    tKgK3[None, kv_coord],
                                    tKsK[None, k_handle.index],
                                    tma_bar_ptr=k_handle.barrier,
                                )
                            else:
                                tKgK_page = tKgK_kdl[None, None, 3, k_l_coord]
                                cute.copy(
                                    tma_atom_k,
                                    tKgK_page[None, 0],
                                    tKsK[None, k_handle.index],
                                    tma_bar_ptr=k_handle.barrier,
                                )
                        v_handle = load_kv_producer.acquire_and_advance()
                        if cutlass.const_expr(kv_cache_page_list is None):
                            cute.copy(
                                tma_atom_v,
                                tVgV0[None, kv_coord],
                                tVsV[None, v_handle.index],
                                tma_bar_ptr=v_handle.barrier,
                            )
                        else:
                            v_page = kv_cache_page_list[batch_coord, 1, kv_coord]
                            v_l_coord = (curr_block_coord[2][0], v_page)
                            tVgV_page = tVgV_dkl[
                                None,
                                head_dim_cta_coord * self.o_head_stages,
                                None,
                                v_l_coord,
                            ]
                            cute.copy(
                                tma_atom_v,
                                tVgV_page[None, 0],
                                tVsV[None, v_handle.index],
                                tma_bar_ptr=v_handle.barrier,
                            )
                        if cutlass.const_expr(self.o_head_stages == 2):
                            v_handle = load_kv_producer.acquire_and_advance()
                            if cutlass.const_expr(kv_cache_page_list is None):
                                cute.copy(
                                    tma_atom_v,
                                    tVgV1[None, kv_coord],
                                    tVsV[None, v_handle.index],
                                    tma_bar_ptr=v_handle.barrier,
                                )
                            else:
                                tVgV_page = tVgV_dkl[
                                    None,
                                    head_dim_cta_coord * self.o_head_stages + 1,
                                    None,
                                    v_l_coord,
                                ]
                                cute.copy(
                                    tma_atom_v,
                                    tVgV_page[None, 0],
                                    tVsV[None, v_handle.index],
                                    tma_bar_ptr=v_handle.barrier,
                                )
                        kv_coord += 1
                    # End of seqlen_kv loop

                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
                # End of persistent scheduler loop

        # ///////////////////////////////////////////////////////////////////////////////
        #  MMA
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)

            # Alloc tmem buffer
            tmem_alloc_cols = Int32(self.tmem_alloc_cols)
            cute.arch.alloc_tmem(tmem_alloc_cols, storage.tmem_holding_buf)
            self.tmem_alloc_barrier.arrive_and_wait()
            tile_sched = fmha_utils.create_fmha_static_tile_scheduler(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            while work_tile.is_valid_tile:
                curr_block_coord, _ = self._decode_work_tile(work_tile.tile_idx)
                batch_coord = curr_block_coord[2][1]
                continue_cond = False
                seqlen_q = mQ_qdl.shape[0]
                if cutlass.const_expr(cum_seqlen_q is not None):
                    cuseqlen_q = cum_seqlen_q[batch_coord]
                    seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                    continue_cond = not fmha_utils.FmhaStaticTileScheduler.check_valid_work_for_seqlen_q(
                        self.cta_tiler[0],
                        curr_block_coord[0],
                        seqlen_q,
                    )

                if not continue_cond:
                    seqlen_k = mK_kdl.shape[0]
                    if cutlass.const_expr(cum_seqlen_k is not None):
                        cuseqlen_k = cum_seqlen_k[batch_coord]
                        seqlen_k = cum_seqlen_k[batch_coord + 1] - cuseqlen_k

                    # Q occupies all pipeline stages for the duration of this
                    # work tile because O aliases the same SMEM allocation.
                    q_handle0 = load_q_consumer.wait_and_advance()
                    if cutlass.const_expr(self.q_head_stages == 4):
                        q_handle1 = load_q_consumer.wait_and_advance()
                        q_handle2 = load_q_consumer.wait_and_advance()
                        q_handle3 = load_q_consumer.wait_and_advance()
                    s0_handle = mma_s0_producer.acquire_and_advance()
                    s1_handle = mma_s1_producer.acquire_and_advance()
                    _, seqlen_kv_loop_steps = self._get_kv_tile_span(
                        curr_block_coord,
                        seqlen_q,
                        seqlen_k,
                        window_size_left,
                        window_size_right,
                        block_begin,
                        block_end,
                        cum_seqlen_q,
                    )
                    pv_whether_acc = False
                    num_pairs = seqlen_kv_loop_steps // 2
                    for pair_idx in cutlass.range(0, num_pairs, 1, unroll=1):
                        # Even KV tile: QK -> S0, softmax in place, then PV -> O.
                        for q_stage in cutlass.range_constexpr(self.q_head_stages):
                            k_handle = load_kv_consumer.wait_and_advance()
                            self._qk_mma_stage(
                                qk_tiled_mma,
                                tStS0,
                                tSrQ[None, None, None, q_stage],
                                tSrK[None, None, None, k_handle.index],
                                q_stage != 0,
                            )
                            k_handle.release()
                        s0_handle.commit()
                        s0_handle = mma_s0_producer.acquire_and_advance()
                        o_handle = mma_corr_producer.acquire_and_advance()
                        skip_pv = False
                        if cutlass.const_expr(self.skip_softmax_threshold is not None):
                            skip_pv = fmha_utils.get_skip_softmax_flag(
                                s0_warp_wants_skip_softmax_exchange
                            )
                        for o_stage in cutlass.range_constexpr(self.o_head_stages):
                            v_handle = load_kv_consumer.wait_and_advance()
                            tOtOi = cute.make_tensor(
                                tOtO.iterator + o_stage * self.pv_mma_tiler[1],
                                tOtO.layout,
                            )
                            # Skip only elides the GEMM; the V-pipeline handshake
                            # and O/correction handshake stay in lockstep.
                            if cutlass.const_expr(self.skip_softmax_threshold is not None):
                                if not skip_pv:
                                    self._pv_mma_stage(
                                        pv_tiled_mma,
                                        tOtOi,
                                        tOrP0,
                                        tOrV[None, None, None, v_handle.index],
                                        pv_whether_acc,
                                    )
                            else:
                                self._pv_mma_stage(
                                    pv_tiled_mma,
                                    tOtOi,
                                    tOrP0,
                                    tOrV[None, None, None, v_handle.index],
                                    pv_whether_acc,
                                )
                            v_handle.release()
                        # O is accumulated from here on (block 0 never skips,
                        # so O is always initialized before any skip).
                        pv_whether_acc = True
                        o_handle.commit()

                        # Odd KV tile uses the second score buffer.
                        for q_stage in cutlass.range_constexpr(self.q_head_stages):
                            k_handle = load_kv_consumer.wait_and_advance()
                            self._qk_mma_stage(
                                qk_tiled_mma,
                                tStS1,
                                tSrQ[None, None, None, q_stage],
                                tSrK[None, None, None, k_handle.index],
                                q_stage != 0,
                            )
                            k_handle.release()
                        s1_handle.commit()
                        s1_handle = mma_s1_producer.acquire_and_advance()
                        o_handle = mma_corr_producer.acquire_and_advance()
                        skip_pv = False
                        if cutlass.const_expr(self.skip_softmax_threshold is not None):
                            skip_pv = fmha_utils.get_skip_softmax_flag(
                                s1_warp_wants_skip_softmax_exchange
                            )
                        for o_stage in cutlass.range_constexpr(self.o_head_stages):
                            v_handle = load_kv_consumer.wait_and_advance()
                            tOtOi = cute.make_tensor(
                                tOtO.iterator + o_stage * self.pv_mma_tiler[1],
                                tOtO.layout,
                            )
                            if cutlass.const_expr(self.skip_softmax_threshold is not None):
                                if not skip_pv:
                                    self._pv_mma_stage(
                                        pv_tiled_mma,
                                        tOtOi,
                                        tOrP1,
                                        tOrV[None, None, None, v_handle.index],
                                        True,
                                    )
                            else:
                                self._pv_mma_stage(
                                    pv_tiled_mma,
                                    tOtOi,
                                    tOrP1,
                                    tOrV[None, None, None, v_handle.index],
                                    True,
                                )
                            v_handle.release()
                        o_handle.commit()

                    if seqlen_kv_loop_steps % 2 != 0:
                        for q_stage in cutlass.range_constexpr(self.q_head_stages):
                            k_handle = load_kv_consumer.wait_and_advance()
                            self._qk_mma_stage(
                                qk_tiled_mma,
                                tStS0,
                                tSrQ[None, None, None, q_stage],
                                tSrK[None, None, None, k_handle.index],
                                q_stage != 0,
                            )
                            k_handle.release()
                        s0_handle.commit()
                        s0_handle = mma_s0_producer.acquire_and_advance()
                        o_handle = mma_corr_producer.acquire_and_advance()
                        skip_pv = False
                        if cutlass.const_expr(self.skip_softmax_threshold is not None):
                            skip_pv = fmha_utils.get_skip_softmax_flag(
                                s0_warp_wants_skip_softmax_exchange
                            )
                        for o_stage in cutlass.range_constexpr(self.o_head_stages):
                            v_handle = load_kv_consumer.wait_and_advance()
                            tOtOi = cute.make_tensor(
                                tOtO.iterator + o_stage * self.pv_mma_tiler[1],
                                tOtO.layout,
                            )
                            if cutlass.const_expr(self.skip_softmax_threshold is not None):
                                if not skip_pv:
                                    self._pv_mma_stage(
                                        pv_tiled_mma,
                                        tOtOi,
                                        tOrP0,
                                        tOrV[None, None, None, v_handle.index],
                                        pv_whether_acc,
                                    )
                            else:
                                self._pv_mma_stage(
                                    pv_tiled_mma,
                                    tOtOi,
                                    tOrP0,
                                    tOrV[None, None, None, v_handle.index],
                                    pv_whether_acc,
                                )
                            v_handle.release()
                        o_handle.commit()

                    # Sentinel commits let softmax drain both ping-pong buffers.
                    s0_handle.commit()
                    s1_handle.commit()
                    epi_handle = epi_mma_consumer.wait_and_advance()
                    epi_handle.release()
                    q_handle0.release()
                    if cutlass.const_expr(self.q_head_stages == 4):
                        q_handle1.release()
                        q_handle2.release()
                        q_handle3.release()

                # Advance to next tile
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            # End of persistent scheduler loop

            # dealloc tmem buffer
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.mbarrier_wait(tmem_dealloc_mbar_ptr, 0)
            tmem_alloc_cols = Int32(self.tmem_alloc_cols)
            #  Retrieving tmem ptr and make acc
            tmem_ptr = cute.arch.retrieve_tmem_ptr(
                Float32,
                alignment=16,
                ptr_to_buffer_holding_addr=storage.tmem_holding_buf,
            )
            cute.arch.dealloc_tmem(tmem_ptr, tmem_alloc_cols)

        # ///////////////////////////////////////////////////////////////////////////////
        #  Epilogue
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.epilogue_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            tile_sched = fmha_utils.create_fmha_static_tile_scheduler(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            while work_tile.is_valid_tile:
                curr_block_coord, head_dim_cta_coord = self._decode_work_tile(
                    work_tile.tile_idx
                )
                batch_coord = curr_block_coord[2][1]
                continue_cond = False
                cuseqlen_q = Int32(0)
                seqlen_q = mQ_qdl.shape[0]

                if cutlass.const_expr(cum_seqlen_q is not None):
                    cuseqlen_q = cum_seqlen_q[batch_coord]
                    seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                    continue_cond = not fmha_utils.FmhaStaticTileScheduler.check_valid_work_for_seqlen_q(
                        self.cta_tiler[0],
                        curr_block_coord[0],
                        seqlen_q,
                    )
                if not continue_cond:
                    is_last_sequence = False
                    curr_block_coord_o = curr_block_coord
                    mO_qdl_ = mO_qdl
                    mO_gmem_ = mO_gmem
                    if cutlass.const_expr(
                        cum_seqlen_q is not None and self.is_packed_qkv
                    ):
                        # True when this sequence ends exactly at the end of the packed
                        # O buffer -> its tail tile's overhang is past o.shape[0], so a
                        # full-tile TMA store is masked out of bounds by the descriptor.
                        is_last_sequence = cuseqlen_q + seqlen_q == mO_qdl.shape[0]
                        logical_offset_mO = (
                            cuseqlen_q,
                            0,
                            (0, 0),
                        )
                        mO_qdl_ = cute.domain_offset(logical_offset_mO, mO_qdl_)
                        mO_gmem_ = cute.domain_offset(logical_offset_mO, mO_gmem_)
                        curr_block_coord_o = (
                            curr_block_coord[0],
                            curr_block_coord[1],
                            curr_block_coord[2][0],
                        )

                    o_coord = curr_block_coord_o[0]
                    gO_qdl = cute.flat_divide(
                        mO_qdl_, cute.select(self.pv_mma_tiler, mode=[0, 1])
                    )
                    o_handle = corr_epi_consumer.wait_and_advance()
                    o_row = o_coord * self.epi_tile[0]
                    o_use_tma = o_row + self.epi_tile[0] <= seqlen_q
                    if (
                        not o_use_tma
                        and is_last_sequence
                        and o_row < seqlen_q
                    ):
                        o_use_tma = True
                    for o_stage in cutlass.range_constexpr(self.o_head_stages):
                        global_o_stage = (
                            head_dim_cta_coord * self.o_head_stages + o_stage
                        )
                        gO = gO_qdl[
                            None,
                            None,
                            None,
                            global_o_stage,
                            curr_block_coord_o[2],
                        ]
                        tOsO, tOgO = cute.nvgpu.cpasync.tma_partition(
                            tma_atom_o,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sO, 0, 2),
                            cute.group_modes(gO, 0, 2),
                        )
                        if o_use_tma:
                            cute.copy(
                                tma_atom_o,
                                tOsO[None, o_stage],
                                tOgO[None, o_coord],
                            )
                        else:
                            self.store_o_tail(
                                sO,
                                mO_gmem_,
                                o_row,
                                seqlen_q,
                                curr_block_coord_o[2],
                                o_stage,
                                global_o_stage * self.epi_tile[1],
                            )
                    if o_use_tma:
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                    o_handle.release()
                    epi_handle = epi_mma_producer.acquire_and_advance()
                    epi_handle.commit()

                # Advance to next tile
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            # End of persistent scheduler loop

        # ///////////////////////////////////////////////////////////////////////////////
        #  Softmax
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx < self.correction_warp_ids[0]:
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            self.softmax_d256(
                seqlen_k=mK_kdl.shape[0],
                seqlen_q=mQ_qdl.shape[0],
                cum_seqlen_q=cum_seqlen_q,
                cum_seqlen_k=cum_seqlen_k,
                block_begin=block_begin,
                block_end=block_end,
                scale_softmax_log2=scale_softmax_log2,
                qk_thr_mma=qk_thr_mma,
                tStS=tStS,
                tStS0=tStS0,
                tStS1=tStS1,
                window_size_left=window_size_left,
                window_size_right=window_size_right,
                mma_s0_consumer=mma_s0_consumer,
                mma_s1_consumer=mma_s1_consumer,
                s0_corr_producer=s0_corr_producer,
                s1_corr_producer=s1_corr_producer,
                tile_sched_params=tile_sched_params,
                skip_softmax_scale_table=skip_softmax_scale_table,
                skip_softmax_cum_seqlen_k=skip_softmax_cum_seqlen_k,
                s0_warp_wants_skip_softmax_exchange=s0_warp_wants_skip_softmax_exchange,
                s1_warp_wants_skip_softmax_exchange=s1_warp_wants_skip_softmax_exchange,
                skip_softmax_count=skip_softmax_count,
                total_softmax_count=total_softmax_count,
            )
            cute.arch.mbarrier_arrive(tmem_dealloc_mbar_ptr)

        # ///////////////////////////////////////////////////////////////////////////////
        #  Correction
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx >= self.correction_warp_ids[0] and warp_idx < self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_correction)

            cS = cute.make_identity_tensor((self.qk_mma_tiler[0], self.qk_mma_tiler[1]))
            tScS = qk_thr_mma.partition_C(cS)

            tStS_vec_layout = cute.composition(
                tStS.layout, cute.make_layout((self.cta_tiler[0], 2))
            )

            tStS_vec0 = cute.make_tensor(
                tStS.iterator + self.tmem_vec0_offset, tStS_vec_layout
            )
            tStS_vec1 = cute.make_tensor(
                tStS.iterator + self.tmem_vec1_offset, tStS_vec_layout
            )

            tScS_vec_layout = cute.composition(
                tScS.layout, cute.make_layout((self.cta_tiler[0], 2))
            )
            tScS_vec = cute.make_tensor(tScS.iterator, tScS_vec_layout)

            tmem_load_v_atom = cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(2)),
                self.qk_acc_dtype,
            )

            tiled_tmem_load_vec = tcgen05.make_tmem_copy(tmem_load_v_atom, tStS_vec0)
            thread_idx = tidx % (self.threads_per_warp * len(self.correction_warp_ids))
            thr_tmem_load_vec = tiled_tmem_load_vec.get_slice(thread_idx)

            tTMEM_LOAD_VECtS0 = thr_tmem_load_vec.partition_S(tStS_vec0)
            tTMEM_LOAD_VECtS1 = thr_tmem_load_vec.partition_S(tStS_vec1)
            tTMEM_LOAD_VECcS = thr_tmem_load_vec.partition_D(tScS_vec)

            tile_sched = fmha_utils.create_fmha_static_tile_scheduler(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            while work_tile.is_valid_tile:
                curr_block_coord, _ = self._decode_work_tile(work_tile.tile_idx)
                curr_block_coord_lse = curr_block_coord
                batch_coord = curr_block_coord[2][1]
                seqlen_k = mK_kdl.shape[0]
                continue_cond = False
                cuseqlen_q = Int32(0)
                seqlen_q = mQ_qdl.shape[0]

                if cutlass.const_expr(cum_seqlen_q is not None):
                    cuseqlen_q = cum_seqlen_q[batch_coord]
                    seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                    # for varlen LSE, batch == 1
                    curr_block_coord_lse = (
                        curr_block_coord[0],
                        curr_block_coord[1],
                        (curr_block_coord[2][0], 0),
                    )
                    continue_cond = not fmha_utils.FmhaStaticTileScheduler.check_valid_work_for_seqlen_q(
                        self.cta_tiler[0],
                        curr_block_coord[0],
                        seqlen_q,
                    )

                if not continue_cond:
                    row_idx = (
                        curr_block_coord[0] * self.cta_tiler[0] + tTMEM_LOAD_VECcS[0][0]
                    )
                    if cutlass.const_expr(cum_seqlen_k is not None):
                        cuseqlen_k = cum_seqlen_k[batch_coord]
                        seqlen_k = cum_seqlen_k[batch_coord + 1] - cuseqlen_k
                    _, seqlen_kv_loop_steps = self._get_kv_tile_span(
                        curr_block_coord,
                        seqlen_q,
                        seqlen_k,
                        window_size_left,
                        window_size_right,
                        block_begin,
                        block_end,
                        cum_seqlen_q,
                    )

                    # Tile zero initializes O, so it has no preceding accumulator to
                    # rescale.  Every later tile corrects the O token from tile i - 1.
                    vec0_handle = s0_corr_consumer.wait_and_advance()
                    vec0_handle.release()
                    num_following_pairs = (seqlen_kv_loop_steps - 1) // 2
                    for i in cutlass.range(0, num_following_pairs, 1, unroll=1):
                        vec1_handle = s1_corr_consumer.wait_and_advance()
                        tTMEM_LOAD_VECrS = cute.make_rmem_tensor(
                            tTMEM_LOAD_VECcS.shape, self.qk_acc_dtype
                        )
                        cute.copy(
                            tiled_tmem_load_vec, tTMEM_LOAD_VECtS1, tTMEM_LOAD_VECrS
                        )
                        scale_ = scale_softmax_log2 * (
                            tTMEM_LOAD_VECrS[0] - tTMEM_LOAD_VECrS[1]
                        )
                        scale = cute.math.exp2(scale_, fastmath=True)
                        vec1_handle.release()
                        o_handle = mma_corr_consumer.wait_and_advance()
                        for o_stage in cutlass.range_constexpr(self.o_head_stages):
                            tOtOi = cute.make_tensor(
                                tOtO.iterator + o_stage * self.pv_mma_tiler[1],
                                tOtO.layout,
                            )
                            self.correction_rescale(pv_thr_mma, tOtOi, scale)
                        cute.arch.fence_view_async_tmem_store()
                        o_handle.release()

                        vec0_handle = s0_corr_consumer.wait_and_advance()
                        cute.copy(
                            tiled_tmem_load_vec, tTMEM_LOAD_VECtS0, tTMEM_LOAD_VECrS
                        )
                        scale_ = scale_softmax_log2 * (
                            tTMEM_LOAD_VECrS[0] - tTMEM_LOAD_VECrS[1]
                        )
                        scale = cute.math.exp2(scale_, fastmath=True)
                        vec0_handle.release()
                        o_handle = mma_corr_consumer.wait_and_advance()
                        for o_stage in cutlass.range_constexpr(self.o_head_stages):
                            tOtOi = cute.make_tensor(
                                tOtO.iterator + o_stage * self.pv_mma_tiler[1],
                                tOtO.layout,
                            )
                            self.correction_rescale(pv_thr_mma, tOtOi, scale)
                        cute.arch.fence_view_async_tmem_store()
                        o_handle.release()

                    if seqlen_kv_loop_steps % 2 == 0:
                        vec1_handle = s1_corr_consumer.wait_and_advance()
                        tTMEM_LOAD_VECrS = cute.make_rmem_tensor(
                            tTMEM_LOAD_VECcS.shape, self.qk_acc_dtype
                        )
                        cute.copy(
                            tiled_tmem_load_vec, tTMEM_LOAD_VECtS1, tTMEM_LOAD_VECrS
                        )
                        scale_ = scale_softmax_log2 * (
                            tTMEM_LOAD_VECrS[0] - tTMEM_LOAD_VECrS[1]
                        )
                        scale = cute.math.exp2(scale_, fastmath=True)
                        vec1_handle.release()
                        o_handle = mma_corr_consumer.wait_and_advance()
                        for o_stage in cutlass.range_constexpr(self.o_head_stages):
                            tOtOi = cute.make_tensor(
                                tOtO.iterator + o_stage * self.pv_mma_tiler[1],
                                tOtO.layout,
                            )
                            self.correction_rescale(pv_thr_mma, tOtOi, scale)
                        cute.arch.fence_view_async_tmem_store()
                        o_handle.release()

                    # The final S0 vector carries global row sum and row max.
                    vec0_handle = s0_corr_consumer.wait_and_advance()
                    tTMEM_LOAD_VECrS = cute.make_rmem_tensor(
                        tTMEM_LOAD_VECcS.shape, self.qk_acc_dtype
                    )
                    cute.copy(tiled_tmem_load_vec, tTMEM_LOAD_VECtS0, tTMEM_LOAD_VECrS)
                    cute.arch.fence_view_async_tmem_load()
                    vec0_handle.release()
                    o_handle = mma_corr_consumer.wait_and_advance()
                    o_final_handle = corr_epi_producer.acquire_and_advance()
                    for o_stage in cutlass.range_constexpr(self.o_head_stages):
                        tOtOi = cute.make_tensor(
                            tOtO.iterator + o_stage * self.pv_mma_tiler[1],
                            tOtO.layout,
                        )
                        self.correction_epilog(
                            pv_thr_mma,
                            tOtOi,
                            mLSE,
                            tTMEM_LOAD_VECrS,
                            row_idx,
                            cuseqlen_q,
                            seqlen_q,
                            curr_block_coord_lse,
                            scale_softmax,
                            scale_output / tTMEM_LOAD_VECrS[0],
                            sO[None, None, o_stage],
                            attention_sinks=attention_sinks,
                            has_attention_sinks=has_attention_sinks,
                        )
                    o_handle.release()
                    o_final_handle.commit()
                # Advance to next tile
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            # End of persistent scheduler loop
            cute.arch.mbarrier_arrive(tmem_dealloc_mbar_ptr)
        return

    @cute.jit
    def store_o_tail(
        self,
        sO: cute.Tensor,
        mO_gmem: cute.Tensor,
        row_start: Int32,
        seqlen_q: Int32,
        head_coord: cute.Coord,
        stage: cutlass.Constexpr,
        column_start: Int32,
    ):
        """Predicated O-stage store for a partial query-sequence tail."""
        tidx, _, _ = cute.arch.thread_idx()
        lane_idx = tidx % self.threads_per_warp
        valid_rows = seqlen_q - row_start
        if valid_rows > self.epi_tile[0]:
            valid_rows = self.epi_tile[0]
        if valid_rows > 0:
            copy_bits = 128
            elems_per_copy = copy_bits // self.o_dtype.width
            copy_atom_stg = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                self.o_dtype,
                num_bits_per_copy=copy_bits,
            )
            thr_layout = cute.make_ordered_layout(
                (4, self.threads_per_warp // 4),
                order=(1, 0),
            )
            val_layout = cute.make_layout((1, elems_per_copy))
            tiled_copy = cute.make_tiled_copy_tv(copy_atom_stg, thr_layout, val_layout)
            thr_copy = tiled_copy.get_slice(lane_idx)

            sO_stage = sO[None, None, stage]
            mO_head = mO_gmem[None, None, head_coord]
            mO_tail = cute.domain_offset((row_start, column_start), mO_head)
            gO_tail = cute.local_tile(mO_tail, self.epi_tile, (0, 0))

            thrS = thr_copy.partition_S(sO_stage)  # SMEM source partition
            thrC = thr_copy.partition_D(gO_tail)   # GMEM dest partition
            cO = cute.make_identity_tensor(self.epi_tile)
            tOcO = thr_copy.partition_S(cO)

            # cute.copy expects pred shape (1, rest_m, rest_k).
            # Gate on BOTH coords: rows may be partial at a varlen tail, and
            # columns may be partial because epi_tile[1] is the MMA-padded head dim
            # (e.g. 72 -> 80) while the gmem head stride is the real head_dim.
            num_rest_m = cute.size(thrC.shape[1])
            num_rest_k = cute.size(thrC.shape[2])
            frgPred = cute.make_rmem_tensor(
                cute.make_layout((1, num_rest_m, num_rest_k)),
                cutlass.Boolean,
            )
            bound = (valid_rows, self.epi_tile[1])
            for rest_m in cutlass.range_constexpr(num_rest_m):
                for rest_k in cutlass.range_constexpr(num_rest_k):
                    frgPred[0, rest_m, rest_k] = cute.elem_less(
                        tOcO[0, rest_m, rest_k], bound
                    )

            # SMEM -> GMEM, predicated per 128-bit atom. cute.copy iterates over all remaining
            # modes (rest_m, rest_k) internally, so one call covers the tile.
            cute.copy(copy_atom_stg, thrS, thrC, pred=frgPred)

    @cute.jit
    def softmax_step_d256(
        self,
        cS: cute.Tensor,
        row_max: Float32,
        row_max_true: Float32,
        row_sum: Float32,
        seqlen_k: Int32,
        seqlen_q: Int32,
        scale_softmax_log2: Float32,
        window_size_left: Optional[Int32],
        window_size_right: Optional[Int32],
        block_begin_q: Optional[Int32],
        block_end_q: Optional[Int32],
        mma_si_consumer: pipeline.PipelineConsumer,
        si_corr_producer: pipeline.PipelineProducer,
        atom_args: tuple,
        tensor_args: tuple,
        skip_softmax_threshold_log2: Optional[Float32],
        thread_idx: Int32,
        row_is_oob,
        warp_wants_skip_softmax_exchange: Optional[cute.Tensor],
        skip_softmax_count: Optional[cute.Tensor],
        total_softmax_count: Optional[cute.Tensor],
    ):
        """Consume one score tile and produce its in-place FP16 probability tile."""
        enable_skip_softmax = skip_softmax_threshold_log2 is not None
        (
            qk_thr_mma,
            tiled_tmem_load,
            tiled_tmem_store,
            tiled_tmem_store_vec,
            thr_tmem_load,
            thr_tmem_store,
            thr_tmem_store_vec,
        ) = atom_args
        (
            tTMEM_LOADtS,
            tTMEM_STORE_VECtS,
            tTMEM_STOREtS_x4,
        ) = tensor_args

        tile_p_like_fp32 = self.qk_mma_tiler[1] // Float32.width * self.o_dtype.width
        tScS = qk_thr_mma.partition_C(cS)
        tScS_vec_layout = cute.composition(
            tScS.layout, cute.make_layout((self.cta_tiler[0], 2))
        )
        tScS_vec = cute.make_tensor(tScS.iterator, tScS_vec_layout)
        tScS_p_layout = cute.composition(
            tScS.layout,
            cute.make_layout((self.cta_tiler[0], tile_p_like_fp32)),
        )
        tScS_p = cute.make_tensor(tScS.iterator, tScS_p_layout)
        tTMEM_LOADcS = thr_tmem_load.partition_D(tScS)
        tTMEM_STORE_VECcS = thr_tmem_store_vec.partition_S(tScS_vec)
        tTMEM_STOREcS = thr_tmem_store.partition_S(tScS_p)

        vec_handle = si_corr_producer.acquire_and_advance()
        si_handle = mma_si_consumer.wait_and_advance()
        tTMEM_LOADrS = cute.make_rmem_tensor(tTMEM_LOADcS.shape, self.qk_acc_dtype)
        cute.copy(tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADrS)
        fmha_utils.FusedMask.apply_mask(
            self.mask_type,
            tTMEM_LOADrS,
            tTMEM_LOADcS,
            seqlen_q,
            seqlen_k,
            window_size_left,
            window_size_right,
            assume_fragment_single_row=self.is_fragment_single_row,
            bidirectional_begin=block_begin_q,
            bidirectional_end=block_end_q,
        )

        old_row_max = row_max
        # Python False when skip disabled; a runtime Boolean on the enabled path.
        skip_softmax = False
        if cutlass.const_expr(not enable_skip_softmax):
            row_max = tTMEM_LOADrS.load().reduce(cute.ReductionOp.MAX, row_max, 0)
            row_max_true = row_max
        else:
            # Local (block) max, then block-level skip decision.
            tile_row_max = tTMEM_LOADrS.load().reduce(
                cute.ReductionOp.MAX, -cutlass.Float32.inf, 0
            )
            # With skip-correction on, the carried row_max lags the true max
            # (it is the normalization point, not the running max) — the skip
            # predicate would never fire off it, so track row_max_true separately.
            if cutlass.const_expr(self.rescale_threshold > 0.0):
                skip_softmax, row_max_true = fmha_utils.calculate_skip_softmax_flag(
                    row_max_true,
                    tile_row_max,
                    scale_softmax_log2,
                    skip_softmax_threshold_log2,
                    thread_idx,
                    row_is_oob,
                    warp_wants_skip_softmax_exchange,
                    skip_softmax_count,
                    total_softmax_count,
                )
                # Normalization chain: same update on the carried (possibly
                # lagged) row_max, which the rescale below may rewind.
                if not skip_softmax:
                    row_max = cute.arch.fmax(row_max, tile_row_max)
            else:
                # Skip-correction off: carried row_max IS the true max.
                skip_softmax, row_max = fmha_utils.calculate_skip_softmax_flag(
                    row_max,
                    tile_row_max,
                    scale_softmax_log2,
                    skip_softmax_threshold_log2,
                    thread_idx,
                    row_is_oob,
                    warp_wants_skip_softmax_exchange,
                    skip_softmax_count,
                    total_softmax_count,
                )
                row_max_true = row_max
        row_max_safe = row_max
        if row_max == -cutlass.Float32.inf:
            row_max_safe = 0.0
        if cutlass.const_expr(self.rescale_threshold > 0.0):
            if (
                row_max_safe - old_row_max
            ) * scale_softmax_log2 <= self.rescale_threshold:
                row_max_safe = old_row_max

        tTMEM_STORE_VECrS = cute.make_rmem_tensor(
            tTMEM_STORE_VECcS.shape, self.qk_acc_dtype
        )
        tTMEM_STORE_VECrS[0] = old_row_max
        tTMEM_STORE_VECrS[1] = row_max_safe
        cute.copy(tiled_tmem_store_vec, tTMEM_STORE_VECrS, tTMEM_STORE_VECtS)
        cute.arch.fence_view_async_tmem_store()
        vec_handle.commit()

        tTMEM_STORErS_x4 = cute.make_rmem_tensor(
            tTMEM_STOREcS.shape, self.qk_acc_dtype
        )
        tTMEM_STORErS_x4_e = cute.make_tensor(
            cute.recast_ptr(tTMEM_STORErS_x4.iterator, dtype=self.q_dtype),
            tTMEM_LOADrS.layout,
        )
        minus_row_max_scale = (
            (0.0 - row_max_safe) * scale_softmax_log2
            + self.softmax_prescale_log2
        )
        acc_scale = 1.0
        if old_row_max != row_max_safe:
            acc_scale = cute.math.exp2(
                scale_softmax_log2 * (old_row_max - row_max_safe), fastmath=True
            )

        fragment_count = 4
        fragment_tile = cute.size(tTMEM_LOADrS) // fragment_count
        tTMEM_LOADrS_frg = cute.logical_divide(
            tTMEM_LOADrS, cute.make_layout(fragment_tile)
        )
        tTMEM_STORErS_x4_e_frg = cute.logical_divide(
            tTMEM_STORErS_x4_e, cute.make_layout(fragment_tile)
        )
        # Compute P unless this warp's 32 rows are skipped. Skip-specific code is
        # const_expr-guarded so the disabled path is byte-identical to base.
        if cutlass.const_expr(enable_skip_softmax):
            if skip_softmax:
                # Skipped warp: row_max unchanged => O/l rescale identity. No exp,
                # no row_sum update; zero-fill P rows so the whole-tile P*V skip
                # elides a GEMM of exact zeros.
                tTMEM_STORErS_x4.fill(0.0)
            else:
                row_sum *= acc_scale
                for fragment_idx in range(fragment_count):
                    for value_idx in cutlass.range(
                        cute.size(tTMEM_LOADrS_frg, mode=[0]), vectorize=True
                    ):
                        value = (
                            tTMEM_LOADrS_frg[value_idx, fragment_idx]
                            * scale_softmax_log2
                            + minus_row_max_scale
                        )
                        tTMEM_LOADrS_frg[value_idx, fragment_idx] = cute.math.exp2(
                            value, fastmath=True
                        )
                    values = tTMEM_LOADrS_frg[None, fragment_idx].load()
                    row_sum = values.reduce(cute.ReductionOp.ADD, row_sum, 0)
                    tTMEM_STORErS_x4_e_frg[None, fragment_idx].store(
                        values.to(self.q_dtype)
                    )
        else:
            row_sum *= acc_scale
            for fragment_idx in range(fragment_count):
                for value_idx in cutlass.range(
                    cute.size(tTMEM_LOADrS_frg, mode=[0]), vectorize=True
                ):
                    value = (
                        tTMEM_LOADrS_frg[value_idx, fragment_idx]
                        * scale_softmax_log2
                        + minus_row_max_scale
                    )
                    tTMEM_LOADrS_frg[value_idx, fragment_idx] = cute.math.exp2(
                        value, fastmath=True
                    )
                values = tTMEM_LOADrS_frg[None, fragment_idx].load()
                row_sum = values.reduce(cute.ReductionOp.ADD, row_sum, 0)
                tTMEM_STORErS_x4_e_frg[None, fragment_idx].store(
                    values.to(self.q_dtype)
                )

        cute.copy(tiled_tmem_store, tTMEM_STORErS_x4, tTMEM_STOREtS_x4)
        cute.arch.fence_view_async_tmem_store()
        si_handle.release()
        # With skip-correction enabled, carry the normalization
        # point row_max_safe so the next tile's correction baseline matches what O is
        # actually normalized to. With it disabled, carry the true row_max.
        carried_row_max = (
            row_max_safe
            if cutlass.const_expr(self.rescale_threshold > 0.0)
            else row_max
        )
        return carried_row_max, row_max_true, row_sum, mma_si_consumer, si_corr_producer

    @cute.jit
    def softmax_d256(
        self,
        seqlen_k: Int32,
        seqlen_q: Int32,
        cum_seqlen_q: Optional[cute.Tensor],
        cum_seqlen_k: Optional[cute.Tensor],
        block_begin: Optional[cute.Tensor],
        block_end: Optional[cute.Tensor],
        scale_softmax_log2: Float32,
        qk_thr_mma: cute.ThrMma,
        tStS: cute.Tensor,
        tStS0: cute.Tensor,
        tStS1: cute.Tensor,
        window_size_left: Optional[Int32],
        window_size_right: Optional[Int32],
        mma_s0_consumer: pipeline.PipelineConsumer,
        mma_s1_consumer: pipeline.PipelineConsumer,
        s0_corr_producer: pipeline.PipelineProducer,
        s1_corr_producer: pipeline.PipelineProducer,
        tile_sched_params: fmha_utils.FmhaStaticTileSchedulerParams,
        skip_softmax_scale_table: Optional[cute.Tensor] = None,
        skip_softmax_cum_seqlen_k: Optional[cute.Tensor] = None,
        s0_warp_wants_skip_softmax_exchange: Optional[cute.Tensor] = None,
        s1_warp_wants_skip_softmax_exchange: Optional[cute.Tensor] = None,
        skip_softmax_count: Optional[cute.Tensor] = None,
        total_softmax_count: Optional[cute.Tensor] = None,
    ):
        """Run one online softmax stream across alternating S0 and S1 buffers."""
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (
            self.threads_per_warp * len(self.softmax_warp_ids)
        )
        cS_base = cute.make_identity_tensor(
            (self.qk_mma_tiler[0], self.qk_mma_tiler[1])
        )
        tile_p_like_fp32 = self.qk_mma_tiler[1] // 32 * self.o_dtype.width
        tScS = qk_thr_mma.partition_C(cS_base)
        tStS_vec_layout = cute.composition(
            tStS.layout, cute.make_layout((self.cta_tiler[0], 2))
        )
        tScS_vec_layout = cute.composition(
            tScS.layout, cute.make_layout((self.cta_tiler[0], 2))
        )
        tScS_vec = cute.make_tensor(tScS.iterator, tScS_vec_layout)
        tStS_p_layout = cute.composition(
            tStS.layout,
            cute.make_layout((self.cta_tiler[0], tile_p_like_fp32)),
        )

        tStS_vec0 = cute.make_tensor(
            tStS.iterator + self.tmem_vec0_offset, tStS_vec_layout
        )
        tStS_vec1 = cute.make_tensor(
            tStS.iterator + self.tmem_vec1_offset, tStS_vec_layout
        )
        tStS_p0 = cute.make_tensor(
            tStS.iterator + self.tmem_p0_offset, tStS_p_layout
        )
        tStS_p1 = cute.make_tensor(
            tStS.iterator + self.tmem_p1_offset, tStS_p_layout
        )

        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)),
            self.qk_acc_dtype,
        )
        tmem_store_vec_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(2)),
            self.qk_acc_dtype,
        )
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)),
            self.qk_acc_dtype,
        )

        tiled_tmem_load0 = tcgen05.make_tmem_copy(tmem_load_atom, tStS0)
        thr_tmem_load0 = tiled_tmem_load0.get_slice(thread_idx)
        tiled_tmem_store_vec0 = tcgen05.make_tmem_copy(
            tmem_store_vec_atom, tStS_vec0
        )
        thr_tmem_store_vec0 = tiled_tmem_store_vec0.get_slice(thread_idx)
        tiled_tmem_store0 = tcgen05.make_tmem_copy(tmem_store_atom, tStS_p0)
        thr_tmem_store0 = tiled_tmem_store0.get_slice(thread_idx)
        atom_args0 = (
            qk_thr_mma,
            tiled_tmem_load0,
            tiled_tmem_store0,
            tiled_tmem_store_vec0,
            thr_tmem_load0,
            thr_tmem_store0,
            thr_tmem_store_vec0,
        )
        tensor_args0 = (
            thr_tmem_load0.partition_S(tStS0),
            thr_tmem_store_vec0.partition_D(tStS_vec0),
            thr_tmem_store0.partition_D(tStS_p0),
        )
        # Ld32x32b assigns one score row to each softmax thread. Reuse that
        # row coordinate to load its bidirectional interval once per tile.
        thread_row = thr_tmem_load0.partition_D(tScS)[0][0]

        tiled_tmem_load1 = tcgen05.make_tmem_copy(tmem_load_atom, tStS1)
        thr_tmem_load1 = tiled_tmem_load1.get_slice(thread_idx)
        tiled_tmem_store_vec1 = tcgen05.make_tmem_copy(
            tmem_store_vec_atom, tStS_vec1
        )
        thr_tmem_store_vec1 = tiled_tmem_store_vec1.get_slice(thread_idx)
        tiled_tmem_store1 = tcgen05.make_tmem_copy(tmem_store_atom, tStS_p1)
        thr_tmem_store1 = tiled_tmem_store1.get_slice(thread_idx)
        atom_args1 = (
            qk_thr_mma,
            tiled_tmem_load1,
            tiled_tmem_store1,
            tiled_tmem_store_vec1,
            thr_tmem_load1,
            thr_tmem_store1,
            thr_tmem_store_vec1,
        )
        tensor_args1 = (
            thr_tmem_load1.partition_S(tStS1),
            thr_tmem_store_vec1.partition_D(tStS_vec1),
            thr_tmem_store1.partition_D(tStS_p1),
        )
        tTMEM_STORE_VECcS = thr_tmem_store_vec0.partition_S(tScS_vec)

        tile_sched = fmha_utils.create_fmha_static_tile_scheduler(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()
        while work_tile.is_valid_tile:
            curr_block_coord, _ = self._decode_work_tile(work_tile.tile_idx)
            batch_coord = curr_block_coord[2][1]
            seqlen_k_ = seqlen_k
            seqlen_q_ = seqlen_q
            continue_cond = False
            if cutlass.const_expr(cum_seqlen_q is not None):
                cuseqlen_q = cum_seqlen_q[batch_coord]
                seqlen_q_ = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                continue_cond = not fmha_utils.FmhaStaticTileScheduler.check_valid_work_for_seqlen_q(
                    self.cta_tiler[0], curr_block_coord[0], seqlen_q_
                )

            if not continue_cond:
                if cutlass.const_expr(cum_seqlen_k is not None):
                    cuseqlen_k = cum_seqlen_k[batch_coord]
                    seqlen_k_ = cum_seqlen_k[batch_coord + 1] - cuseqlen_k
                skip_softmax_threshold_log2_ = None
                if cutlass.const_expr(skip_softmax_scale_table is not None):
                    # cum_seqlen_k is padded (bottom-right alignment); the calibrated
                    # lambda and the guard need this sequence's actual KV length.
                    skip_softmax_threshold_log2_ = fmha_utils.skip_softmax_threshold_log2_from_table(
                        skip_softmax_scale_table,
                        skip_softmax_cum_seqlen_k[batch_coord + 1] - skip_softmax_cum_seqlen_k[batch_coord])
                row_max = -Float32.inf
                # True running max for the skip-softmax predicate; never rewound
                # by skip-correction (unlike row_max, the normalization point).
                row_max_true = -Float32.inf
                row_sum = 0.0
                # KV-tile-invariant OOB-row predicate: hoisted out of the
                # per-KV-tile skip flag calc. Ld32x32b places one S row per
                # thread, so this thread's query row is cta_row + thread_idx.
                row_is_oob = False
                if cutlass.const_expr(skip_softmax_scale_table is not None):
                    row_is_oob = (
                        curr_block_coord[0] * self.cta_tiler[0] + thread_idx
                    ) >= seqlen_q_
                start_count, trip_count = self._get_kv_tile_span(
                    curr_block_coord,
                    seqlen_q_,
                    seqlen_k_,
                    window_size_left,
                    window_size_right,
                    block_begin,
                    block_end,
                    cum_seqlen_q,
                )
                block_begin_q = None
                block_end_q = None
                if cutlass.const_expr(block_begin is not None):
                    query_row = (
                        curr_block_coord[0] * self.cta_tiler[0] + thread_row
                    )
                    block_begin_q = Int32(0)
                    block_end_q = Int32(-1)
                    if query_row < seqlen_q_:
                        if cutlass.const_expr(cum_seqlen_q is not None):
                            block_begin_q = block_begin[cuseqlen_q + query_row]
                            block_end_q = block_end[cuseqlen_q + query_row]
                        else:
                            block_begin_q = block_begin[batch_coord, query_row]
                            block_end_q = block_end[batch_coord, query_row]
                cS = cute.domain_offset(
                    (curr_block_coord[0] * self.cta_tiler[0], 0), cS_base
                )
                num_pairs = trip_count // 2
                for pair_idx in cutlass.range(0, num_pairs, 1, unroll=1):
                    kv_tile = start_count + pair_idx * 2
                    cS_iter = cute.domain_offset(
                        (0, kv_tile * self.qk_mma_tiler[1]), cS
                    )
                    (
                        row_max,
                        row_max_true,
                        row_sum,
                        mma_s0_consumer,
                        s0_corr_producer,
                    ) = self.softmax_step_d256(
                        cS_iter,
                        row_max,
                        row_max_true,
                        row_sum,
                        seqlen_k_,
                        seqlen_q_,
                        scale_softmax_log2,
                        window_size_left,
                        window_size_right,
                        block_begin_q,
                        block_end_q,
                        mma_s0_consumer,
                        s0_corr_producer,
                        atom_args0,
                        tensor_args0,
                        skip_softmax_threshold_log2_,
                        thread_idx,
                        row_is_oob,
                        s0_warp_wants_skip_softmax_exchange,
                        skip_softmax_count,
                        total_softmax_count,
                    )
                    cS_iter = cute.domain_offset(
                        (0, (kv_tile + 1) * self.qk_mma_tiler[1]), cS
                    )
                    (
                        row_max,
                        row_max_true,
                        row_sum,
                        mma_s1_consumer,
                        s1_corr_producer,
                    ) = self.softmax_step_d256(
                        cS_iter,
                        row_max,
                        row_max_true,
                        row_sum,
                        seqlen_k_,
                        seqlen_q_,
                        scale_softmax_log2,
                        window_size_left,
                        window_size_right,
                        block_begin_q,
                        block_end_q,
                        mma_s1_consumer,
                        s1_corr_producer,
                        atom_args1,
                        tensor_args1,
                        skip_softmax_threshold_log2_,
                        thread_idx,
                        row_is_oob,
                        s1_warp_wants_skip_softmax_exchange,
                        skip_softmax_count,
                        total_softmax_count,
                    )

                if trip_count % 2 != 0:
                    kv_tile = start_count + num_pairs * 2
                    cS_iter = cute.domain_offset(
                        (0, kv_tile * self.qk_mma_tiler[1]), cS
                    )
                    (
                        row_max,
                        row_max_true,
                        row_sum,
                        mma_s0_consumer,
                        s0_corr_producer,
                    ) = self.softmax_step_d256(
                        cS_iter,
                        row_max,
                        row_max_true,
                        row_sum,
                        seqlen_k_,
                        seqlen_q_,
                        scale_softmax_log2,
                        window_size_left,
                        window_size_right,
                        block_begin_q,
                        block_end_q,
                        mma_s0_consumer,
                        s0_corr_producer,
                        atom_args0,
                        tensor_args0,
                        skip_softmax_threshold_log2_,
                        thread_idx,
                        row_is_oob,
                        s0_warp_wants_skip_softmax_exchange,
                        skip_softmax_count,
                        total_softmax_count,
                    )

                # Drain the two producer sentinels before publishing final stats.
                s0_tail_handle = mma_s0_consumer.wait_and_advance()
                s0_tail_handle.release()
                s1_tail_handle = mma_s1_consumer.wait_and_advance()
                s1_tail_handle.release()
                final_handle = s0_corr_producer.acquire_and_advance()
                tTMEM_STORE_VECrS = cute.make_rmem_tensor(
                    tTMEM_STORE_VECcS.shape, self.qk_acc_dtype
                )
                tTMEM_STORE_VECrS[0] = row_sum
                tTMEM_STORE_VECrS[1] = row_max
                cute.copy(
                    tiled_tmem_store_vec0,
                    tTMEM_STORE_VECrS,
                    tensor_args0[1],
                )
                cute.arch.fence_view_async_tmem_store()
                final_handle.commit()

            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()

    @cute.jit
    def softmax_step(
        self,
        stage: int,
        need_apply_mask: bool,
        iter_args: tuple,
        value_args: tuple,
        pipeline_args: tuple,
        atom_args: tuple,
        tensor_args: tuple,
    ) -> Tuple[
        Float32,
        Float32,
        pipeline.PipelineProducer.ImmutableResourceHandle,
        pipeline.PipelineConsumer,
        pipeline.PipelineProducer,
        pipeline.PipelineConsumer,
        pipeline.PipelineProducer,
    ]:
        """Perform a single step of the softmax computation on a block of attention scores.

        This method processes one block of the attention matrix, computing numerically stable
        softmax by first finding the row maximum, subtracting it from all elements, applying
        exponential function, and then normalizing by the sum of exponentials. It also handles
        optional masking of attention scores.

        The method involves several key operations:
        1. Loading attention scores from tensor memory
        2. Applying optional masking based on position
        3. Computing row-wise maximum values for numerical stability
        4. Transforming scores using exp2(x*scale - max*scale)
        5. Computing row sums for normalization
        6. Coordinating pipeline synchronization between different processing stages

        :param stage: Processing stage (0 for first half, 1 for second half)
        :type stage: int
        :param need_apply_mask: Whether to apply attention masking
        :type need_apply_mask: bool
        :param iter_args: Tuple containing the counting tensor, row_max, row_sum, and vector buffer's handle for current iteration
        :type iter_args: tuple
        :param value_args: Tuple containing seqlen_k, seqlen_q, and scale_softmax_log2
        :type value_args: tuple
        :param pipeline_args: Tuple containing pipeline related arguments for MMA, correction, and sequence synchronization
        :type pipeline_args: tuple
        :param atom_args: Tuple containing mma & copy atoms
        :type atom_args: tuple
        :param tensor_args: Tuple containing softmax related tensors
        :type tensor_args: tuple
        :param fused_mask: Compute trip counts and apply masking for attention blocks
        :type fused_mask: fmha_utils.FusedMask
        :return: Updated state values (row_max, row_sum, and pipeline related arguments)
        :rtype: tuple
        """
        cS, row_max, row_sum, vec_i_handle = iter_args
        seqlen_k, seqlen_q, scale_softmax_log2, window_size_left, window_size_right = (
            value_args
        )
        (
            mma_si_consumer,
            si_corr_producer,
            s0_s1_sequence_consumer,
            s0_s1_sequence_producer,
        ) = pipeline_args
        (
            qk_thr_mma,
            tiled_tmem_load,
            tiled_tmem_store,
            tiled_tmem_store_vec,
            thr_tmem_load,
            thr_tmem_store,
            thr_tmem_store_vec,
        ) = atom_args
        (
            tTMEM_LOADtS,
            tTMEM_STORE_VECtS,
            tTMEM_STOREtS_x4,
        ) = tensor_args

        tilePlikeFP32 = self.qk_mma_tiler[1] // Float32.width * self.o_dtype.width
        tScS = qk_thr_mma.partition_C(cS)
        tScS_vec_layout = cute.composition(tScS.layout, cute.make_layout((128, 2)))
        tScS_vec = cute.make_tensor(tScS.iterator, tScS_vec_layout)

        tScS_P_layout = cute.composition(
            tScS.layout, cute.make_layout((128, tilePlikeFP32))
        )
        tScS_P = cute.make_tensor(tScS.iterator, tScS_P_layout)
        tTMEM_LOADcS = thr_tmem_load.partition_D(tScS)
        tTMEM_STORE_VECcS = thr_tmem_store_vec.partition_S(tScS_vec)
        tTMEM_STOREcS = thr_tmem_store.partition_S(tScS_P)

        # Wait for Si
        si_handle = mma_si_consumer.wait_and_advance()
        tTMEM_LOADrS = cute.make_rmem_tensor(tTMEM_LOADcS.shape, self.qk_acc_dtype)
        cute.copy(tiled_tmem_load, tTMEM_LOADtS, tTMEM_LOADrS)
        if need_apply_mask:
            fmha_utils.FusedMask.apply_mask(
                self.mask_type,
                tTMEM_LOADrS,
                tTMEM_LOADcS,
                seqlen_q,
                seqlen_k,
                window_size_left,
                window_size_right,
                assume_fragment_single_row=self.is_fragment_single_row,
            )

        old_row_max = row_max
        row_max = tTMEM_LOADrS.load().reduce(cute.ReductionOp.MAX, row_max, 0)
        row_max_safe = row_max
        if row_max == -cutlass.Float32.inf:
            row_max_safe = 0.0
        # skip-correction: if the row-max grew by <= rescale_threshold (log2 units),
        # keep the previous max as the normalization point so the O/row_sum rescale
        # becomes identity and the correction step is skipped. P is then normalized
        # to old_row_max and remains representable after the dtype-specific prescale.
        if cutlass.const_expr(self.rescale_threshold > 0.0):
            if (row_max_safe - old_row_max) * scale_softmax_log2 <= self.rescale_threshold:
                row_max_safe = old_row_max
        tTMEM_STORE_VECrS = cute.make_rmem_tensor(
            tTMEM_STORE_VECcS.shape, self.qk_acc_dtype
        )
        tTMEM_STORE_VECrS[0] = old_row_max
        tTMEM_STORE_VECrS[1] = row_max_safe
        cute.copy(tiled_tmem_store_vec, tTMEM_STORE_VECrS, tTMEM_STORE_VECtS)
        cute.arch.fence_view_async_tmem_store()
        # Notify correction wg that row_max is ready
        vec_i_handle.commit()

        tTMEM_STORErS_x4 = cute.make_rmem_tensor(tTMEM_STOREcS.shape, self.qk_acc_dtype)
        tTMEM_STORErS_x4_e = cute.make_tensor(
            cute.recast_ptr(tTMEM_STORErS_x4.iterator, dtype=self.q_dtype),
            tTMEM_LOADrS.layout,
        )

        scale = scale_softmax_log2
        minus_row_max_scale = (0.0 - row_max_safe) * scale + self.softmax_prescale_log2

        # Sequence barrier wait
        if cutlass.const_expr(stage == 0):
            sequence_producer_handle = s0_s1_sequence_producer.acquire_and_advance()
        else:
            sequence_consumer_handle = s0_s1_sequence_consumer.wait_and_advance()
        frg_cnt = 4
        frg_tile = cute.size(tTMEM_LOADrS) // frg_cnt
        tTMEM_LOADrS_frg = cute.logical_divide(tTMEM_LOADrS, cute.make_layout(frg_tile))
        tTMEM_STORErS_x4_e_frg = cute.logical_divide(
            tTMEM_STORErS_x4_e, cute.make_layout(frg_tile)
        )
        acc_scale_ = scale * (old_row_max - row_max_safe)
        acc_scale = 1.0
        if old_row_max != row_max_safe:
            acc_scale = cute.math.exp2(acc_scale_, fastmath=True)
        row_sum *= acc_scale
        for j in range(frg_cnt):
            for k in cutlass.range(
                cute.size(tTMEM_LOADrS_frg, mode=[0]), vectorize=True
            ):
                tTMEM_LOADrS_frg[k, j] = (
                    tTMEM_LOADrS_frg[k, j] * scale + minus_row_max_scale
                )
                tTMEM_LOADrS_frg[k, j] = cute.math.exp2(
                    tTMEM_LOADrS_frg[k, j], fastmath=True
                )

            s_vec = tTMEM_LOADrS_frg[None, j].load()
            row_sum = s_vec.reduce(cute.ReductionOp.ADD, row_sum, 0)
            tTMEM_STORErS_x4_e_frg[None, j].store(s_vec.to(self.q_dtype))
        # Sequence barrier arrive
        if cutlass.const_expr(stage == 0):
            sequence_producer_handle.commit()
        else:
            sequence_consumer_handle.release()
        cute.copy(tiled_tmem_store, tTMEM_STORErS_x4, tTMEM_STOREtS_x4)
        cute.arch.fence_view_async_tmem_store()
        # Notify tensor core warp that softmax(S->P) is ready
        si_handle.release()

        vec_i_handle = si_corr_producer.acquire_and_advance()

        # With skip-correction enabled, carry the (possibly lagging) normalization
        # point row_max_safe so the next tile's correction baseline matches what O is
        # actually normalized to. With it disabled, carry the true row_max (unchanged).
        carried_row_max = (
            row_max_safe if cutlass.const_expr(self.rescale_threshold > 0.0) else row_max
        )

        return (
            carried_row_max,
            row_sum,
            vec_i_handle,
            mma_si_consumer,
            si_corr_producer,
            s0_s1_sequence_consumer,
            s0_s1_sequence_producer,
        )

    # For both softmax0 and softmax1 warp group
    @cute.jit
    def softmax(
        self,
        stage: int,
        seqlen_k: Int32,
        seqlen_q: Int32,
        cum_seqlen_q: Optional[cute.Tensor],
        cum_seqlen_k: Optional[cute.Tensor],
        scale_softmax_log2: Float32,
        qk_thr_mma: cute.ThrMma,
        tStS: cute.Tensor,
        tStSi: cute.Tensor,
        window_size_left: Optional[Int32],
        window_size_right: Optional[Int32],
        mma_si_consumer: pipeline.PipelineConsumer,
        si_corr_producer: pipeline.PipelineProducer,
        s0_s1_sequence_consumer: pipeline.PipelineConsumer,
        s0_s1_sequence_producer: pipeline.PipelineProducer,
        tile_sched_params: fmha_utils.FmhaStaticTileSchedulerParams,
    ):
        """Compute softmax on attention scores from QK matrix multiplication.

        This method handles the softmax computation for either the first or second half of the
        attention matrix, depending on the 'stage' parameter. It calculates row-wise maximum
        and sum values needed for stable softmax computation, applies optional masking, and
        transforms raw attention scores into probability distributions.

        The implementation uses specialized memory access patterns and efficient math operations
        for computing exp(x) using exp2 functions. It also coordinates pipeline
        synchronization between MMA, correction, and sequence processing stages.

        :param stage: Processing stage (0 for first half, 1 for second half of attention matrix)
        :type stage: int
        :param seqlen_k: Length of the key sequence
        :type seqlen_k: Int32
        :param seqlen_q: Length of the query sequence
        :type seqlen_q: Int32
        :param cum_seqlen_q: Cumulative sequence lengths for queries
        :type cum_seqlen_q: cute.Tensor | None
        :param cum_seqlen_k: Cumulative sequence lengths for keys
        :type cum_seqlen_k: cute.Tensor | None
        :param scale_softmax_log2: Log2 scale factor for softmax operation
        :type scale_softmax_log2: Float32
        :param qk_thr_mma: Thread MMA operation for QK matrix multiplication
        :type qk_thr_mma: cute.ThrMma
        :param tStS: Shared tensor for softmax input/output
        :type tStS: cute.Tensor
        :param tStSi: Input tensor containing attention scores
        :type tStSi: cute.Tensor
        :param window_size_left: Left-side sliding window size for attention masking.
        :type window_size_left: Optional[Int32]
        :param window_size_right: Right-side sliding window size for attention masking.
        :type window_size_right: Optional[Int32]
        :param mma_si_pipeline: Pipeline for synchronizing with MMA operations
        :type mma_si_pipeline: pipeline.PipelineAsync
        :param si_corr_pipeline: Pipeline for synchronizing with correction operations
        :type si_corr_pipeline: pipeline.PipelineAsync
        :param s0_s1_sequence_pipeline: Pipeline for synchronizing between stage 0 and 1
        :type s0_s1_sequence_pipeline: pipeline.PipelineAsync
        :param tile_sched_params: Parameters for tile scheduling
        :type tile_sched_params: fmha_utils.FmhaStaticTileSchedulerParams
        :param fused_mask: Compute trip counts and apply masking for attention blocks
        :type fused_mask: fmha_utils.FusedMask
        """
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (
            self.threads_per_warp
            * (
                len(self.softmax0_warp_ids)
                if stage == 0
                else len(self.softmax1_warp_ids)
            )
        )

        cS_base = cute.make_identity_tensor(
            (self.qk_mma_tiler[0], self.qk_mma_tiler[1])
        )
        tilePlikeFP32 = self.qk_mma_tiler[1] // 32 * self.o_dtype.width
        tScS = qk_thr_mma.partition_C(cS_base)
        tStS_vec_layout = cute.composition(tStS.layout, cute.make_layout((128, 2)))
        tmem_vec_offset = self.tmem_vec0_offset if stage == 0 else self.tmem_vec1_offset
        tStS_vec = cute.make_tensor(tStS.iterator + tmem_vec_offset, tStS_vec_layout)
        tScS_vec_layout = cute.composition(tScS.layout, cute.make_layout((128, 2)))
        tScS_vec = cute.make_tensor(tScS.iterator, tScS_vec_layout)
        tStS_P_layout = cute.composition(
            tStS.layout, cute.make_layout((128, tilePlikeFP32))
        )
        tmem_p_offset = self.tmem_p0_offset if stage == 0 else self.tmem_p1_offset
        tStS_P = cute.make_tensor(tStS.iterator + tmem_p_offset, tStS_P_layout)
        # Ld32x32b maps lane <-> datapath: each thread's S fragment is one
        # matrix row. self.is_fragment_single_row (the apply_mask promise in
        # softmax_step) relies on this -- revisit that flag if the atom or
        # the partition changes.
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(32)),
            self.qk_acc_dtype,
        )
        tiled_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, tStSi)
        thread_idx = tidx % (
            self.threads_per_warp
            * (
                len(self.softmax0_warp_ids)
                if stage == 0
                else len(self.softmax1_warp_ids)
            )
        )
        thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
        tTMEM_LOADtS = thr_tmem_load.partition_S(tStSi)
        tmem_store_vec_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(2)),
            self.qk_acc_dtype,
        )
        tiled_tmem_store_vec = tcgen05.make_tmem_copy(tmem_store_vec_atom, tStS_vec)
        thr_tmem_store_vec = tiled_tmem_store_vec.get_slice(thread_idx)
        tTMEM_STORE_VECtS = thr_tmem_store_vec.partition_D(tStS_vec)
        tTMEM_STORE_VECcS = thr_tmem_store_vec.partition_S(tScS_vec)
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(32)),
            self.qk_acc_dtype,
        )
        tiled_tmem_store = tcgen05.make_tmem_copy(tmem_store_atom, tStS_P)
        thr_tmem_store = tiled_tmem_store.get_slice(thread_idx)
        tTMEM_STOREtS_x4 = thr_tmem_store.partition_D(tStS_P)

        tile_sched = fmha_utils.create_fmha_static_tile_scheduler(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()

        while work_tile.is_valid_tile:
            curr_block_coord = work_tile.tile_idx
            batch_coord = curr_block_coord[2][1]
            seqlen_k_ = seqlen_k
            seqlen_q_ = seqlen_q
            continue_cond = False
            cuseqlen_q = Int32(0)
            seqlen_q_ = seqlen_q
            if cutlass.const_expr(cum_seqlen_q is not None):
                cuseqlen_q = cum_seqlen_q[batch_coord]
                seqlen_q_ = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                continue_cond = not fmha_utils.FmhaStaticTileScheduler.check_valid_work_for_seqlen_q(
                    self.cta_tiler[0],
                    curr_block_coord[0],
                    seqlen_q_,
                )

            if not continue_cond:
                if cutlass.const_expr(cum_seqlen_k is not None):
                    cuseqlen_k = cum_seqlen_k[batch_coord]
                    seqlen_k_ = cum_seqlen_k[batch_coord + 1] - cuseqlen_k
                row_max = -Float32.inf
                row_sum = 0.0
                value_args = (
                    seqlen_k_,
                    seqlen_q_,
                    scale_softmax_log2,
                    window_size_left,
                    window_size_right,
                )
                atom_args = (
                    qk_thr_mma,
                    tiled_tmem_load,
                    tiled_tmem_store,
                    tiled_tmem_store_vec,
                    thr_tmem_load,
                    thr_tmem_store,
                    thr_tmem_store_vec,
                )
                tensor_args = (
                    tTMEM_LOADtS,
                    tTMEM_STORE_VECtS,
                    tTMEM_STOREtS_x4,
                )

                logical_offset = (
                    curr_block_coord[0] * self.cta_tiler[0]
                    + stage * self.qk_mma_tiler[0],
                    0,
                )
                cS = cute.domain_offset(logical_offset, cS_base)
                vec_i_handle = si_corr_producer.acquire_and_advance()

                start_count = fmha_utils.FusedMask.get_trip_start(
                    self.mask_type,
                    curr_block_coord,
                    self.cta_tiler,
                    seqlen_q_,
                    seqlen_k_,
                    window_size_left,
                )

                leading_mask_count = fmha_utils.FusedMask.get_masked_leading_count(
                    self.mask_type,
                    curr_block_coord,
                    self.cta_tiler,
                    seqlen_q_,
                    seqlen_k_,
                    window_size_left,
                    window_size_right,
                )
                for i in cutlass.range(
                    start_count, start_count + leading_mask_count, 1, unroll=1
                ):
                    cS_iter = cute.domain_offset((0, i * self.qk_mma_tiler[1]), cS)
                    iter_args = (cS_iter, row_max, row_sum, vec_i_handle)
                    pipeline_args = (
                        mma_si_consumer,
                        si_corr_producer,
                        s0_s1_sequence_consumer,
                        s0_s1_sequence_producer,
                    )
                    (
                        row_max,
                        row_sum,
                        vec_i_handle,
                        mma_si_consumer,
                        si_corr_producer,
                        s0_s1_sequence_consumer,
                        s0_s1_sequence_producer,
                    ) = self.softmax_step(
                        stage,
                        True,
                        iter_args,
                        value_args,
                        pipeline_args,
                        atom_args,
                        tensor_args,
                    )
                unmask_count = fmha_utils.FusedMask.get_unmasked_trip_count(
                    self.mask_type,
                    curr_block_coord,
                    self.cta_tiler,
                    seqlen_q_,
                    seqlen_k_,
                    window_size_left,
                    window_size_right,
                )
                for i in cutlass.range(
                    start_count + leading_mask_count,
                    start_count + leading_mask_count + unmask_count,
                    1,
                    unroll=1,
                ):
                    cS_iter = cute.domain_offset((0, i * self.qk_mma_tiler[1]), cS)
                    iter_args = (cS_iter, row_max, row_sum, vec_i_handle)
                    pipeline_args = (
                        mma_si_consumer,
                        si_corr_producer,
                        s0_s1_sequence_consumer,
                        s0_s1_sequence_producer,
                    )
                    (
                        row_max,
                        row_sum,
                        vec_i_handle,
                        mma_si_consumer,
                        si_corr_producer,
                        s0_s1_sequence_consumer,
                        s0_s1_sequence_producer,
                    ) = self.softmax_step(
                        stage,
                        False,
                        iter_args,
                        value_args,
                        pipeline_args,
                        atom_args,
                        tensor_args,
                    )
                trailing_mask_count = fmha_utils.FusedMask.get_masked_trailing_count(
                    self.mask_type,
                    curr_block_coord,
                    self.cta_tiler,
                    seqlen_q_,
                    seqlen_k_,
                    window_size_left,
                    window_size_right,
                )

                for i in cutlass.range(
                    start_count + leading_mask_count + unmask_count,
                    start_count
                    + leading_mask_count
                    + unmask_count
                    + trailing_mask_count,
                    1,
                    unroll=1,
                ):
                    cS_iter = cute.domain_offset((0, i * self.qk_mma_tiler[1]), cS)
                    iter_args = (cS_iter, row_max, row_sum, vec_i_handle)
                    pipeline_args = (
                        mma_si_consumer,
                        si_corr_producer,
                        s0_s1_sequence_consumer,
                        s0_s1_sequence_producer,
                    )
                    (
                        row_max,
                        row_sum,
                        vec_i_handle,
                        mma_si_consumer,
                        si_corr_producer,
                        s0_s1_sequence_consumer,
                        s0_s1_sequence_producer,
                    ) = self.softmax_step(
                        stage,
                        True,
                        iter_args,
                        value_args,
                        pipeline_args,
                        atom_args,
                        tensor_args,
                    )
                si_handle = mma_si_consumer.wait_and_advance()
                tTMEM_STORE_VECrS = cute.make_rmem_tensor(
                    tTMEM_STORE_VECcS.shape, self.qk_acc_dtype
                )
                tTMEM_STORE_VECrS[0] = row_sum
                tTMEM_STORE_VECrS[1] = row_max
                cute.copy(tiled_tmem_store_vec, tTMEM_STORE_VECrS, tTMEM_STORE_VECtS)
                cute.arch.fence_view_async_tmem_store()
                vec_i_handle.commit()
                si_corr_producer.acquire()
                # Empty step to sync against pipe s
                si_handle.release()

            # Advance to next tile
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        # End of persistent scheduler loop

    @cute.jit
    def correction_rescale(
        self,
        thr_mma: cute.ThrMma,
        tOtO: cute.Tensor,
        scale: Float32,
    ):
        """Rescale intermediate attention results based on softmax normalization factor.

        This method performs a crucial correction step in the attention computation pipeline.
        When processing attention in blocks, the softmax normalization factors may change
        as new blocks are processed. This method rescales previously computed partial
        output values to account for updated normalization factors.

        The implementation uses efficient tensor memory operations to:
        1. Load existing partial attention output from tensor memory
        2. Apply the scaling factor to all elements
        3. Store the rescaled results back to tensor memory

        :param thr_mma: Thread MMA operation for the computation
        :type thr_mma: cute.ThrMma
        :param tOtO: Tensor representing partial attention output to be rescaled
        :type tOtO: cute.Tensor
        :param scale: Scaling factor to apply to the partial results
        :type scale: Float32
        """
        pv_tiled_mma_shape = (
            self.pv_mma_tiler[0],
            self.pv_mma_tiler[1],
        )
        cO = cute.make_identity_tensor(pv_tiled_mma_shape)
        tOcO = thr_mma.partition_C(cO)

        corr_tile_size = 16  # tuneable parameter
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(corr_tile_size)),
            self.pv_acc_dtype,
        )
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(corr_tile_size)),
            self.pv_acc_dtype,
        )

        tOtO_i_layout = cute.composition(
            tOtO.layout,
            cute.make_layout((self.cta_tiler[0], corr_tile_size)),
        )
        tOcO_i_layout = cute.composition(
            tOcO.layout,
            cute.make_layout((self.cta_tiler[0], corr_tile_size)),
        )

        tOtO_i = cute.make_tensor(tOtO.iterator, tOtO_i_layout)
        tOcO_i = cute.make_tensor(tOcO.iterator, tOcO_i_layout)

        tiled_tmem_load = tcgen05.make_tmem_copy(tmem_load_atom, tOtO_i)
        tiled_tmem_store = tcgen05.make_tmem_copy(tmem_store_atom, tOtO_i)
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.correction_warp_ids))
        thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
        thr_tmem_store = tiled_tmem_store.get_slice(thread_idx)

        tTMEM_LOADtO = thr_tmem_load.partition_S(tOtO_i)
        tTMEM_LOADcO = thr_tmem_load.partition_D(tOcO_i)

        tTMEM_STOREtO = thr_tmem_store.partition_D(tOtO_i)

        tTMrO = cute.make_rmem_tensor(
            (
                tTMEM_LOADcO.shape,
                self.pv_mma_tiler[1] // corr_tile_size,
            ),
            self.pv_acc_dtype,
        )
        for i in range(self.pv_mma_tiler[1] // corr_tile_size):
            tTMrO_i_ = tTMrO[None, i]
            tTMrO_i_layout = cute.composition(
                tTMrO_i_.layout, cute.make_layout(tTMrO.shape[0])
            )
            tTMrO_i = cute.make_tensor(tTMrO_i_.iterator, tTMrO_i_layout)
            tTMEM_LOADtO_i = cute.make_tensor(
                tTMEM_LOADtO.iterator + i * corr_tile_size, tTMEM_LOADtO.layout
            )
            tTMEM_STOREtO_i = cute.make_tensor(
                tTMEM_STOREtO.iterator + i * corr_tile_size, tTMEM_STOREtO.layout
            )

            cute.copy(tiled_tmem_load, tTMEM_LOADtO_i, tTMrO_i)
            for j in cutlass.range(cute.size(tTMrO_i), vectorize=True):
                tTMrO_i[j] = tTMrO_i[j] * scale
            cute.copy(tiled_tmem_store, tTMrO_i, tTMEM_STOREtO_i)

    @cute.jit
    def correction_epilog(
        self,
        thr_mma: cute.ThrMma,
        tOtO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        tTMEM_LOAD_VECrS: cute.Tensor,
        row_idx: Int32,
        cuseqlen_q: Int32,
        seqlen_q: Int32,
        blk_coord: Int32,
        scale_softmax: Float32,
        scale: Float32,
        sO: cute.Tensor,
        attention_sinks: Optional[cute.Tensor] = None,
        has_attention_sinks: Optional[Int32] = None,
    ):
        """Apply final scaling and transformation to attention output before writing to global memory.

        This correction_epilog function handles the final processing step for attention output values.
        It applies a scaling factor to the accumulated attention results and prepares the
        data for efficient transfer back to global memory.

        The method performs:
        1. Loading of accumulated attention results from tensor memory
        2. Application of the final output scaling factor
        3. Type conversion if necessary (typically from higher precision accumulator to output precision)
        4. Reorganization of data for optimal memory access patterns
        5. Preparation for efficient TMA store operations

        :param thr_mma: Thread MMA operation for the computation
        :type thr_mma: cute.ThrMma
        :param tOtO: Tensor containing accumulated attention output
        :type tOtO: cute.Tensor
        :param mLSE: Tensor containing log-sum-exp values for LSE calculation
        :type mLSE: cute.Tensor | None
        :param tTMEM_LOAD_VECrS: Tensor containing row sum and max values for softmax calculation
        :type tTMEM_LOAD_VECrS: cute.Tensor
        :param row_idx: Index of the current row being processed
        :type row_idx: Int32
        :param cuseqlen_q: Cumulative sequence length of the current query
        :type cuseqlen_q: Int32
        :param seqlen_q: Sequence length of the current query
        :type seqlen_q: Int32
        :param blk_coord: Coordinate of the current block being processed
        :type blk_coord: Int32
        :param scale_softmax: Scaling factor for softmax calculation
        :type scale_softmax: Float32
        :param scale: Final scaling factor to apply to the output
        :type scale: Float32
        :param sO: Shared memory tensor for the final output
        :type sO: cute.Tensor
        """

        if cutlass.const_expr(attention_sinks is not None):
            if has_attention_sinks != 0:
                scale = sink_output_scale(
                    scale, tTMEM_LOAD_VECrS[0], tTMEM_LOAD_VECrS[1],
                    scale_softmax, self.softmax_prescale_log2,
                    attention_sinks[blk_coord[2][0]],
                )

        pv_tiled_mma_shape = (
            self.pv_mma_tiler[0],
            self.pv_mma_tiler[1],
        )
        cO = cute.make_identity_tensor(pv_tiled_mma_shape)

        corr_tile_size = 32 * 8 // self.o_dtype.width
        tOsO = thr_mma.partition_C(sO)
        tOcO = thr_mma.partition_C(cO)

        corr_layout = cute.make_layout((self.cta_tiler[0], corr_tile_size))
        tOtO_i = cute.logical_divide(tOtO, corr_layout)
        tOcO_i = cute.logical_divide(tOcO, corr_layout)
        tOsO_i = cute.logical_divide(tOsO, corr_layout)
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.correction_warp_ids))

        epi_subtile = (self.epi_tile[0], corr_tile_size)
        tmem_copy_atom = sm100_utils.get_tmem_load_op(
            self.pv_mma_tiler,
            self.o_layout,
            self.o_dtype,
            self.pv_acc_dtype,
            epi_subtile,
            use_2cta_instrs=False,
        )

        tiled_tmem_load = tcgen05.make_tmem_copy(
            tmem_copy_atom, tOtO_i[(None, None), 0]
        )

        thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
        smem_copy_atom = sm100_utils.get_smem_store_op(
            self.o_layout, self.o_dtype, self.pv_acc_dtype, tiled_tmem_load
        )
        tiled_smem_store = cute.make_tiled_copy_D(smem_copy_atom, tiled_tmem_load)

        tTMEM_LOADtO = thr_tmem_load.partition_S(tOtO_i[(None, None), None])
        tTMEM_LOADsO = thr_tmem_load.partition_D(tOsO_i[(None, None), None])
        tTMEM_LOADoO = thr_tmem_load.partition_D(tOcO_i[(None, None), None])

        for i in range(self.pv_mma_tiler[1] // corr_tile_size):
            tTMEM_LOADtO_i = tTMEM_LOADtO[None, 0, 0, i]
            tTMEM_LOADsO_i = tTMEM_LOADsO[None, 0, 0, i]
            tTMrO = cute.make_rmem_tensor(
                tTMEM_LOADoO[None, 0, 0, i].shape, self.pv_acc_dtype
            )
            cute.copy(tiled_tmem_load, tTMEM_LOADtO_i, tTMrO)
            for j in range(cute.size(tTMrO), vectorize=True):
                tTMrO[j] = tTMrO[j] * scale
            tSMrO = cute.make_rmem_tensor(tTMrO.shape, self.o_dtype)
            o_vec = tTMrO.load()
            tSMrO.store(o_vec.to(self.o_dtype))
            cute.copy(tiled_smem_store, tSMrO, tTMEM_LOADsO_i)

        if cutlass.const_expr(mLSE is not None):
            scaled_tmp = scale_softmax * tTMEM_LOAD_VECrS[1]
            lse = cute.math.log(tTMEM_LOAD_VECrS[0], fastmath=True) + scaled_tmp - self.softmax_prescale_ln
            if row_idx < seqlen_q:
                mLSE[row_idx + cuseqlen_q, blk_coord[2]] = lse

        # fence view async shared
        cute.arch.fence_proxy(
            "async.shared",
            space="cta",
        )


# Dense + skip-softmax share one exported module and one host entry: a scale
# table with fewer than two entries (no (seqlen_bin, S) pair) launches the
# kernel compiled without the skip path, anything else the skip kernel. The two
# kernels are separate gpu.func's, so ptxas allocates their registers
# independently -- an in-kernel switch would charge the dense path the union
# (measured 2.3-2.7x on the ex2-emulation experiment).
def make_dual_llm_entry(fmha_dense, fmha_skip):
    @cute.jit
    def entry(
        q_tensor: cute.Tensor,
        kv_cache: cute.Tensor,
        o_tensor: cute.Tensor,
        cum_seqlen_k: cute.Tensor,
        window_size_left: Int32,
        attention_scale: Float32,
        scale_q: Float32,
        scale_k: Float32,
        scale_v: Float32,
        inv_scale_o: Float32,
        sm_count: Int32,
        stream: cuda.CUstream,
        skip_softmax_scale_table: cute.Tensor,
        skip_softmax_cum_seqlen_k: cute.Tensor,
    ):
        if skip_softmax_scale_table.shape[0] < 2:
            fmha_dense(
                q_tensor, kv_cache, o_tensor, cum_seqlen_k, window_size_left,
                attention_scale, scale_q, scale_k, scale_v, inv_scale_o,
                sm_count, stream,
            )
        else:
            fmha_skip(
                q_tensor, kv_cache, o_tensor, cum_seqlen_k, window_size_left,
                attention_scale, scale_q, scale_k, scale_v, inv_scale_o,
                sm_count, stream, None, None,
                skip_softmax_scale_table, skip_softmax_cum_seqlen_k,
            )

    return entry


def make_dual_paged_entry(fmha_dense, fmha_skip):
    per_cta_256 = isinstance(
        fmha_dense, BlackwellFusedMultiHeadAttentionForwardHeadDimPerCta256)

    @cute.jit
    def entry(
        q_tensor: cute.Tensor,
        kv_cache_pool: cute.Tensor,
        kv_cache_page_list: cute.Tensor,
        o_tensor: cute.Tensor,
        cum_seqlen_k: cute.Tensor,
        window_size_left: Int32,
        attention_scale: Float32,
        scale_q: Float32,
        scale_k: Float32,
        scale_v: Float32,
        inv_scale_o: Float32,
        sm_count: Int32,
        stream: cuda.CUstream,
        skip_softmax_scale_table: cute.Tensor,
        skip_softmax_cum_seqlen_k: cute.Tensor,
    ):
        # The D256-per-CTA class carries the D512 bidirectional block_begin/
        # block_end slots after cum_seqlen_k; causal launches pass None.
        if cutlass.const_expr(per_cta_256):
            if skip_softmax_scale_table.shape[0] < 2:
                fmha_dense.__call_paged__(
                    q_tensor, kv_cache_pool, kv_cache_page_list, o_tensor,
                    cum_seqlen_k, None, None, window_size_left,
                    attention_scale, scale_q, scale_k, scale_v, inv_scale_o,
                    sm_count, stream,
                )
            else:
                fmha_skip.__call_paged__(
                    q_tensor, kv_cache_pool, kv_cache_page_list, o_tensor,
                    cum_seqlen_k, None, None, window_size_left,
                    attention_scale, scale_q, scale_k, scale_v, inv_scale_o,
                    sm_count, stream, None, None,
                    skip_softmax_scale_table, skip_softmax_cum_seqlen_k,
                )
        else:
            if skip_softmax_scale_table.shape[0] < 2:
                fmha_dense.__call_paged__(
                    q_tensor, kv_cache_pool, kv_cache_page_list, o_tensor,
                    cum_seqlen_k, window_size_left,
                    attention_scale, scale_q, scale_k, scale_v, inv_scale_o,
                    sm_count, stream,
                )
            else:
                fmha_skip.__call_paged__(
                    q_tensor, kv_cache_pool, kv_cache_page_list, o_tensor,
                    cum_seqlen_k, window_size_left,
                    attention_scale, scale_q, scale_k, scale_v, inv_scale_o,
                    sm_count, stream, None, None,
                    skip_softmax_scale_table, skip_softmax_cum_seqlen_k,
                )

    return entry


def run(
    q_shape: Union[Tuple[int, int, int, int], Tuple[int, Tuple[int, ...], int, int]],
    k_shape: Union[Tuple[int, int, int, int], Tuple[int, Tuple[int, ...], int, int]],
    in_dtype: Type[cutlass.Numeric],
    out_dtype: Type[cutlass.Numeric],
    qk_acc_dtype: Type[cutlass.Numeric],
    pv_acc_dtype: Type[cutlass.Numeric],
    mma_tiler_mn: Tuple[int, int],
    is_persistent: bool,
    is_causal: bool,
    bottom_right_align: bool,
    lse_calculation: bool,
    window_size: Tuple[int, int],
    scale_q: float,
    scale_k: float,
    scale_v: float,
    inv_scale_o: float,
    scale_softmax: float,
    tolerance: float,
    warmup_iterations: int,
    iterations: int,
    skip_ref_check: bool,
    use_cold_l2: bool = False,
    output_dir: str = "./fmha_aot_artifacts",
    export_only: bool = False,
    file_name: str = "fmha",
    function_prefix: str = "fmha",
    vit_mode: bool = False,
    enable_skip_correction: bool = True,
    enable_ex2_emulation: bool = False,
    paged_kv: bool = False,
    packed_q: bool = False,
    packed_q_seqlens: Optional[Tuple[int, ...]] = None,
    packed_kv_seqlens: Optional[Tuple[int, ...]] = None,
    bidirectional: bool = False,
    skip_softmax_threshold: Optional[float] = None,
    load_qkv: Optional[str] = None,
    prefill_test_rounds: int = 3,
    kv_stage: Optional[int] = None,
    q_stage: Optional[int] = None,
    report_skip_stats: bool = False,
    skip_softmax_dense_dispatch: bool = False,
    vit_ramp_k: bool = False,
    **kwargs,
):
    """Execute Fused Multi-Head Attention (FMHA) on Blackwell architecture and validate results.

    This function creates random input tensors for query, key, and value, then performs the
    complete FMHA computation pipeline. It supports configurable data types, tiling parameters,
    and various attention masking options. Results can be validated against a PyTorch reference
    implementation or run multiple times for performance measurement.

    The implementation leverages specialized tensor memory operations and efficient math
    operations optimized for Blackwell architecture, including pipelined computation stages
    for maximum throughput.

    :param q_shape: Query tensor shape (B, S_q, H, D) where B=batch size, S_q=query sequence length,
                    H=number of heads, D=head dimension.
                    If S_q is a tuple, it is the variable sequence length.
    :type q_shape: Union[Tuple[int, int, int, int], Tuple[int, Tuple[int, ...], int, int]]
    :param k_shape: Key tensor shape (B, S_k, H_k, D) where B=batch size, S_k=key sequence length,
                    H_k=number of key heads (H must be divisible by H_k), D=head dimension.
                    If S_k is a tuple, it is the variable sequence length.
    :type k_shape: Union[Tuple[int, int, int, int], Tuple[int, Tuple[int, ...], int, int]]
    :param in_dtype: Input data type for query, key and value tensors
    :type in_dtype: Type[cutlass.Numeric]
    :param out_dtype: Output data type for attention output
    :type out_dtype: Type[cutlass.Numeric]
    :param qk_acc_dtype: Accumulator data type for query-key matrix multiplication
    :type qk_acc_dtype: Type[cutlass.Numeric]
    :param pv_acc_dtype: Accumulator data type for probability-value matrix multiplication
    :type pv_acc_dtype: Type[cutlass.Numeric]
    :param mma_tiler_mn: Matrix multiply accumulate tile shape (M, N)
    :type mma_tiler_mn: Tuple[int, int]
    :param is_persistent: Whether to use persistent kernel optimization
    :type is_persistent: bool
    :param is_causal: Whether to apply causal masking
    :type is_causal: bool
    :param lse_calculation: Whether to calculate lse
    :type lse_calculation: bool
    :param window_size: Sliding window size (left, right) for attention masking. Controls which positions each query can attend to.
    :type window_size: Tuple[int, int]
    :param scale_q: Scaling factor for query tensor
    :type scale_q: float
    :param scale_k: Scaling factor for key tensor
    :type scale_k: float
    :param scale_v: Scaling factor for value tensor
    :type scale_v: float
    :param inv_scale_o: Inverse scaling factor for output tensor
    :type inv_scale_o: float
    :param scale_softmax: Attention score scaling factor (defaults to 1/sqrt(D) if set to 0)
    :type scale_softmax: float
    :param tolerance: Maximum acceptable error for validation
    :type tolerance: float
    :param warmup_iterations: Number of warmup iterations
    :type warmup_iterations: int
    :param iterations: Number of iterations to run for performance testing
    :type iterations: int
    :param skip_ref_check: Skip validation against reference implementation
    :type skip_ref_check: bool
    :param use_cold_l2: Whether to use circular buffer strategy to ensure cold L2 cache
    :type use_cold_l2: bool
    :param bidirectional: Whether to union the causal/sliding mask with the
        per-row inclusive block interval.
    :type bidirectional: bool

    :raises ValueError: If input shapes are incompatible or head dimension is unsupported
    :raises RuntimeError: If GPU is unavailable for computation
    :return: Execution time of the FMHA kernel in microseconds
    :rtype: float
    """

    # Use file_name as tag so parallel process output is identifiable
    _tag = f"[{file_name}]"

    if export_only:
        print(
            f"{_tag} Compiling: head_dim={q_shape[-1]}, in_dtype={in_dtype}, "
            f"causal={is_causal}, window={window_size}, "
            f"mma_tiler_mn={mma_tiler_mn}, persistent={is_persistent}, "
            f"bottom_right_align={bottom_right_align}, "
            f"sliding_window={window_size[0] != -1}, "
            f"paged_kv={paged_kv}, packed_q={packed_q}, bidirectional={bidirectional}")
    else:
        print(f"{_tag} Running Blackwell FMHA test with:")
        print(f"{_tag}   q_shape={q_shape}, k_shape={k_shape}")
        print(f"{_tag}   in_dtype={in_dtype}, out_dtype={out_dtype}")
        print(
            f"{_tag}   qk_acc_dtype={qk_acc_dtype}, pv_acc_dtype={pv_acc_dtype}"
        )
        print(
            f"{_tag}   mma_tiler_mn={mma_tiler_mn}, is_persistent={is_persistent}"
        )
        print(f"{_tag}   is_causal={is_causal}, window_size={window_size}")
        print(
            f"{_tag}   tolerance={tolerance}, warmup={warmup_iterations}, iterations={iterations}"
        )

    # ---- CuPy/NumPy helpers (replacing cutlass.torch) ----
    def _cutlass_to_cupy_dtype(cutlass_dtype):
        if cutlass_dtype == cutlass.Float16:
            return cp.float16
        elif cutlass_dtype in (cutlass.Float32, Float32):
            return cp.float32
        elif (cutlass_dtype.is_float
              and cutlass_dtype.width <= 8) or (cutlass_dtype.is_integer
                                                and cutlass_dtype.width == 4):
            return cp.uint8  # FP8/Int4 stored as bytes
        else:
            raise ValueError(f"Unsupported dtype for CuPy: {cutlass_dtype}")

    def _get_leading_dim(cp_array):
        for i, s in enumerate(cp_array.strides):
            if s == cp_array.itemsize:
                return i
        return len(cp_array.shape) - 1

    # Unpack parameters
    b, s_q, h_q, d = q_shape
    b_, s_k, h_k, d_ = k_shape
    window_size_left, window_size_right = window_size
    if window_size_left == -1:
        window_size_left = None
    if window_size_right == -1:
        window_size_right = None
    if is_causal:
        window_size_right = 0
    use_sliding_window = window_size_left is not None

    if b != b_:
        raise ValueError("q & k must have the same batch size")

    if d != d_:
        raise ValueError("q & k must have the same head dimension")

    # if d not in {32, 64, 128}:
    #     raise ValueError("head dimension must be 32, 64, or 128")

    if h_q % h_k != 0:
        raise ValueError("h_q must be divisible by h_k")

    if isinstance(s_q, tuple) and len(s_q) != b:
        raise ValueError("variable_seqlen s_q must have the length of batch size")
    if isinstance(s_k, tuple) and len(s_k) != b:
        raise ValueError("variable_seqlen s_k must have the length of batch size")
    if isinstance(s_q, tuple) or isinstance(s_k, tuple):
        raise NotImplementedError(
            "Variable-length sequences (nested tensors) require PyTorch. "
            "Use fmha_runtimeargs_kvcache.py for variable-length support.")

    q_sequence_lengths = packed_q_seqlens or (s_q,) * b
    kv_sequence_lengths = packed_kv_seqlens or (s_k,) * b
    if len(q_sequence_lengths) != b or len(kv_sequence_lengths) != b:
        raise ValueError("packed sequence-length lists must have one entry per batch element")
    if any(length <= 0 for length in q_sequence_lengths + kv_sequence_lengths):
        raise ValueError("packed sequence lengths must be positive")
    q_capacity = max(s_q) if isinstance(s_q, tuple) else s_q
    kv_capacity = max(s_k) if isinstance(s_k, tuple) else s_k
    if max(q_sequence_lengths) > q_capacity or max(kv_sequence_lengths) > kv_capacity:
        raise ValueError("packed sequence lengths must not exceed q_shape or k_shape capacity")

    if in_dtype not in {cutlass.Float8E4M3FN, cutlass.Float16}:
        raise ValueError("in_dtype must be Float8E4M3FN or Float16")

    if out_dtype not in {cutlass.Float8E4M3FN, cutlass.Float16}:
        raise ValueError("out_dtype must be Float8E4M3FN or Float16")

    if d == 512:
        if out_dtype != cutlass.Float16:
            raise ValueError("head dimension 512 requires FP16 output")
        if not is_persistent:
            raise ValueError("head dimension 512 requires persistent attention")
        if is_causal and not bottom_right_align:
            raise ValueError("head dimension 512 causal attention requires bottom-right alignment")
        if not is_causal and bottom_right_align:
            raise ValueError("head dimension 512 non-causal attention does not use bottom-right alignment")
        if not is_causal and (window_size_left is not None or window_size_right is not None):
            raise ValueError("head dimension 512 non-causal attention does not support sliding/window masks")
        if not paged_kv:
            raise ValueError("head dimension 512 requires paged KV")
        if vit_mode or lse_calculation:
            raise ValueError("head dimension 512 supports LLM prefill only")
        if mma_tiler_mn != (128, 128):
            raise ValueError("head dimension 512 requires mma_tiler_mn=(128, 128)")
    if bidirectional:
        if d != 512 or not paged_kv:
            raise ValueError(
                "bidirectional requires head dimension 512 with paged KV"
            )
        if in_dtype != cutlass.Float16 or out_dtype != cutlass.Float16:
            raise ValueError("bidirectional supports FP16 input/output only")
        if not is_causal or not bottom_right_align:
            raise ValueError(
                "bidirectional requires bottom-right-aligned causal attention"
            )

    if qk_acc_dtype not in {Float32}:
        raise ValueError("qk_acc_dtype must be Float32")

    if pv_acc_dtype not in {Float32}:
        raise ValueError("pv_acc_dtype must be Float32")

    if iterations < 1:
        raise ValueError("iterations must be at least 1")

    h_r = h_q // h_k

    # Prepare GPU tensors: Q, KV cache, O
    if not export_only and cp.cuda.runtime.getDeviceCount() == 0:
        raise RuntimeError("GPU is required to run this example!")

    if not export_only:
        cp.random.seed(1111)
    np.random.seed(1111)

    def create_and_pad_tensor(shape, padding, dtype, is_dynamic_layout=True):
        shape_ = tuple(map(lambda x, y: x + y, shape, padding))

        if export_only:
            # Default stride order: C-contiguous, matching the cupy buffers.
            cute_tensor = aot_placeholders.make_compact_tensor(
                dtype, shape, assumed_align=16,
            )
            return (None, cute_tensor, None, None, None)

        min_val = -2 if dtype.is_float or dtype.signed else 0
        f32_gpu_full = cp.random.randint(min_val, 2, shape_).astype(cp.float32)

        # Create dtype GPU buffer and initialize
        cp_dtype = _cutlass_to_cupy_dtype(dtype)
        is_narrow = (dtype.is_float
                     and dtype.width <= 8) or (dtype.is_integer
                                               and dtype.width == 4)
        dtype_gpu_full = cp.empty(shape_, dtype=cp_dtype)

        if is_narrow:
            # FP8/Int4: use cute.testing.convert
            f32_cute = from_dlpack(f32_gpu_full)
            if is_dynamic_layout:
                f32_cute = f32_cute.mark_layout_dynamic(
                    leading_dim=_get_leading_dim(f32_gpu_full))
            dtype_cute_full = from_dlpack(dtype_gpu_full, assumed_align=16)
            dtype_cute_full.element_type = dtype
            if is_dynamic_layout:
                dtype_cute_full = dtype_cute_full.mark_layout_dynamic(
                    leading_dim=_get_leading_dim(dtype_gpu_full))
            cute.testing.convert(f32_cute, dtype_cute_full)
        else:
            dtype_gpu_full[:] = f32_gpu_full.astype(cp_dtype)

        # Offset the tensor (slice into padded region)
        slices = tuple(slice(s, e) for s, e in zip(padding, shape_))
        dtype_gpu = dtype_gpu_full[slices]
        f32_gpu = f32_gpu_full[slices]

        # Create cute tensor from sliced GPU buffer
        cute_tensor = from_dlpack(dtype_gpu, assumed_align=16)
        cute_tensor.element_type = dtype

        # f32 reference on CPU (numpy) for comparison
        f32_ref = f32_gpu.get()

        # Return full buffers too to prevent GC
        return (f32_ref, cute_tensor, dtype_gpu, dtype_gpu_full, f32_gpu_full)

    qo_shape = (b, s_q, h_r * h_k, d)
    kvcache_shape = (b, 2, h_k, s_k, d)
    lse_shape = (b, h_r * h_k, s_q)
    qo_padding = (0, 0, 0, 0, 0)
    kvcache_padding = (0, 0, 0, 0, 0, 0)
    lse_padding = (0, 0, 0, 0)

    if packed_q:
        q_ref = q_tensor = q_cp = None
        o_tensor = o_cp = None
    else:
        q_ref, q_tensor, q_cp, *_q_keep = create_and_pad_tensor(
            qo_shape,
            qo_padding,
            in_dtype,
            is_dynamic_layout=True,
        )
        _, o_tensor, o_cp, *_o_keep = create_and_pad_tensor(
            qo_shape,
            qo_padding,
            out_dtype,
            is_dynamic_layout=True,
        )
    kvcache_ref, kvcache_tensor, kvcache_cp, *_kv_keep = create_and_pad_tensor(
        kvcache_shape,
        kvcache_padding,
        in_dtype,
        is_dynamic_layout=True,
    )
    if lse_calculation:
        _, lse_tensor, lse_cp, *_lse_keep = create_and_pad_tensor(
            lse_shape,
            lse_padding,
            cutlass.Float32,
            is_dynamic_layout=True,
        )
    else:
        lse_cp = None

    # Replay captured real activations instead of the synthetic randint
    # data: npz with q (B,Hq,S,D),
    # k/v (B,Hkv,S,D), fp16. Random data never triggers threshold-driven
    # skip-softmax (tile max ~ running max everywhere), so perf/sparsity
    # measurements require real Q/K distributions.
    if load_qkv is not None and not export_only:
        assert in_dtype == cutlass.Float16, "--load_qkv supports fp16 only"
        _cap = np.load(load_qkv)
        _q = _cap["q"].astype(np.float32)[:, :, :s_q]  # (B, Hq, S, D)
        _k = _cap["k"].astype(np.float32)[:, :, :s_k]  # (B, Hkv, S, D)
        _v = _cap["v"].astype(np.float32)[:, :, :s_k]
        assert _q.shape == (b, h_r * h_k, s_q, d), \
            f"--load_qkv q shape {_q.shape} != expected {(b, h_r * h_k, s_q, d)}"
        assert _k.shape == (b, h_k, s_k, d), \
            f"--load_qkv k shape {_k.shape} != expected {(b, h_k, s_k, d)}"
        _q_bshd = np.ascontiguousarray(np.transpose(_q, (0, 2, 1, 3)))
        q_cp[:] = cp.asarray(_q_bshd.astype(np.float16))
        q_ref = _q_bshd
        kvcache_cp[:, 0] = cp.asarray(_k.astype(np.float16))
        kvcache_cp[:, 1] = cp.asarray(_v.astype(np.float16))
        kvcache_ref = np.stack([_k, _v], axis=1)
        print(f"[fmha] loaded real Q/K/V from {load_qkv}")
        # Captures may carry the model's actual attention scale (e.g. gemma
        # query_pre_attn_scalar); honor it unless the caller overrode
        # --scale_softmax explicitly.
        if "scale" in _cap and scale_softmax == 0.0:
            scale_softmax = float(_cap["scale"])
            print(f"[fmha] using captured attention scale {scale_softmax}")

    # SM100 tcgen05.mma atom K = 256 bits / element_bits: 16 elems for fp16,
    # 32 elems for fp8.  The MMA tiler K must be a multiple of this atom.
    # Non-aligned dims are padded up (fp16 72 -> 80; fp8 80 -> 96); TMA
    # ZFILL/OOB-drop bridge the gap at zero cost. The TMA gmem row stride
    # must stay 16B-aligned, so fp8 d=72 cannot be loaded directly.
    _MMA_K_ATOM = 256 // in_dtype.width
    if (d * in_dtype.width) % 128 != 0:
        raise ValueError(
            f"head_dim {d} x {in_dtype.width}-bit rows are not 16B-aligned "
            f"for TMA; pad the tensors to the next 16B multiple first")
    padded_d = ((d + _MMA_K_ATOM - 1) // _MMA_K_ATOM) * _MMA_K_ATOM
    actual_head_dim = d if padded_d != d else None
    if actual_head_dim is not None:
        print(f"[fmha] head_dim {d} not MMA-aligned; "
              f"tiler K padded to {padded_d}, tensors stay at {d}")

    mma_tiler = (*mma_tiler_mn, padded_d)

    mask_type = fmha_utils.MaskEnum.RESIDUAL_MASK
    if is_causal and bottom_right_align:
        mask_type = fmha_utils.MaskEnum.WINDOW_MASK_INFERENCE
    elif is_causal:
        mask_type = fmha_utils.MaskEnum.WINDOW_MASK
    if bidirectional:
        mask_type = fmha_utils.MaskEnum.BIDIRECTIONAL

    s_q_list = s_q if isinstance(s_q, tuple) else [s_q] * b
    s_k_list = s_k if isinstance(s_k, tuple) else [s_k] * b

    # To avoid mask out the whole row which results in NaN in softmax
    def check_seqlen_valid(s_q, s_k, window_size_left, window_size_right,
                           bottom_right_align):
        for i in range(s_q):
            offset = 0 if not bottom_right_align else s_k - s_q

            s_q_start = 0 if window_size_left is None else i + offset - window_size_left
            s_q_end = (
                s_q if window_size_right is None else i + offset + window_size_right
            )
            s_q_min = max(s_q_start, 0)
            s_q_max = min(s_q_end, s_k)

            if s_q_max - s_q_min == 0 and (i != 0 and i != s_q - 1):
                return False
        return True

    need_check_seqlen_valid = (
        window_size_left is not None or window_size_right is not None
    )
    for i in range(b):
        if need_check_seqlen_valid and not check_seqlen_valid(
            s_q_list[i],
            s_k_list[i],
            window_size_left,
            window_size_right,
            bottom_right_align,
        ):
            raise ValueError("sliding window doesn't support current setting")

    if vit_mode:
        mask_type = fmha_utils.MaskEnum.RESIDUAL_MASK
    if paged_kv and vit_mode:
        raise ValueError("paged_kv is only supported for LLM FMHA variants")
    if packed_q and not paged_kv:
        raise ValueError("packed_q requires paged_kv")
    if packed_q and not is_causal:
        raise ValueError("packed_q requires causal or sliding-causal base masking")
    if packed_q and skip_softmax_threshold is not None:
        raise ValueError("packed_q does not support skip-softmax variants")
    if packed_q and load_qkv is not None:
        raise ValueError("packed_q runtime testing does not support --load_qkv")
    if (packed_q_seqlens is not None or packed_kv_seqlens is not None) and not packed_q:
        raise ValueError("packed sequence-length lists require --packed_q")
    if packed_q and out_dtype != cutlass.Float16:
        raise ValueError("packed_q requires Float16 output")
    if d == 256 and vit_mode:
        raise ValueError("head dimension 256 is not supported in ViT mode")
    if vit_ramp_k and not vit_mode:
        raise ValueError("--vit_ramp_k needs --vit_mode")
    if vit_ramp_k and in_dtype.width != 16:
        # The ramp is written through the cupy view of the K buffer; the FP8 test
        # buffers are uint8 views, so the cast would store integer bytes, not FP8.
        raise ValueError("--vit_ramp_k needs a 16-bit input dtype")
    # skip-softmax (BLASST) is a single switch: setting the threshold activates
    # the whole gated feature (skip predicate + vote + P*V skip) and forces
    # skip-correction OFF (mutually exclusive with the skip predicate:
    # correction carries a lagged row max). threshold=None
    # compiles all of it out -- bit-identical to the dense kernel.
    if skip_softmax_threshold is not None and enable_ex2_emulation:
        raise ValueError(
            "skip-softmax and ex2-emulation are separate kernel variants; "
            "build one at a time")
    if skip_softmax_threshold is not None and (
            vit_mode or bidirectional or use_sliding_window or in_dtype.width <= 8):
        raise ValueError(
            "skip-softmax is FP16 causal non-sliding only (no ViT, bidirectional, "
            "sliding-window or FP8 variants)")
    if enable_ex2_emulation and (d in (256, 512) or in_dtype.width <= 8):
        raise ValueError("ex2-emulation variants exist for FP16 d64/d128 only")
    # d64/d128 use the base class; d256/d512 route to the d256-per-CTA class,
    # which carries the same gated skip path.
    def build_fmha(threshold):
        skip_correction = (
            False if threshold is not None else enable_skip_correction)
        if d == 512:
            return BlackwellFusedMultiHeadAttentionForwardHeadDimPerCta256(
                qk_acc_dtype,
                pv_acc_dtype,
                (128, 128, 256),
                is_persistent,
                mask_type,
                is_causal=is_causal,
                use_sliding_window=use_sliding_window,
                actual_head_dim=512,
                enable_skip_correction=skip_correction,
                skip_softmax_threshold=threshold,
            )
        if d == 256:
            return BlackwellFusedMultiHeadAttentionForwardHeadDimPerCta256(
                qk_acc_dtype,
                pv_acc_dtype,
                mma_tiler,
                is_persistent,
                mask_type,
                is_causal=(is_causal and not vit_mode),
                use_sliding_window=(use_sliding_window and not vit_mode),
                actual_head_dim=actual_head_dim,
                enable_skip_correction=skip_correction,
                skip_softmax_threshold=threshold,
            )
        return BlackwellFusedMultiHeadAttentionForward(
            qk_acc_dtype,
            pv_acc_dtype,
            mma_tiler,
            is_persistent,
            mask_type,
            is_causal=(is_causal and not vit_mode),
            use_sliding_window=(use_sliding_window and not vit_mode),
            actual_head_dim=actual_head_dim,
            enable_skip_correction=skip_correction,
            skip_softmax_threshold=threshold,
            kv_stage=kv_stage,
            q_stage=q_stage,
            enable_ex2_emulation=enable_ex2_emulation,
        )

    fmha = build_fmha(skip_softmax_threshold)
    # A skip build exports one module holding both kernels (see
    # make_dual_llm_entry); the dense kernel is constructed exactly as the
    # threshold-less build constructs it.
    fmha_dense = build_fmha(None) if skip_softmax_threshold is not None else None

    # Initialize Stream
    current_stream = (
        aot_placeholders.make_stream()
        if export_only
        else cuda.CUstream(cp.cuda.get_current_stream().ptr)
    )
    # Runtime persistent-grid size (sm_count kernel argument): AOT callers pass
    # the deployment GPU's multiprocessor count at launch; here we seed the
    # trace/run with the local device's count (pure driver attribute — no
    # helper-kernel probe, so it is safe under cross/foreign-arch compiles).
    _sm_count = (
        aot_placeholders.runtime_int32()
        if export_only
        else Int32(utils.HardwareInfo().get_device_multiprocessor_count())
    )
    # Trailing optional args of the LLM __call__ ABI.
    _trailing = ()

    # Compute folded scales for numpy reference and ViT path.
    # The LLM __call__ computes these internally from the raw per-tensor scales.
    if scale_softmax == 0.0:  # default to 1/sqrt(d)
        scale_softmax = 1.0 / math.sqrt(d)
    if not math.isfinite(scale_softmax) or scale_softmax <= 0.0:
        raise ValueError("scale_softmax must be finite and greater than zero")
    log2_e = math.log2(math.exp(1.0))

    ref_scale_softmax = scale_q * scale_k * scale_softmax
    ref_scale_softmax_log2 = ref_scale_softmax * log2_e
    ref_scale_output = scale_v * inv_scale_o

    def mark_bshd_dynamic(tensor):
        so = (0, 1, 2, 3)  # outermost-to-innermost for contiguous BSHD
        return (tensor.mark_layout_dynamic(
            leading_dim=3).mark_compact_shape_dynamic(
                mode=0, stride_order=so).mark_compact_shape_dynamic(
                    mode=1, stride_order=so).mark_compact_shape_dynamic(
                        mode=2, stride_order=so))

    def mark_shd_dynamic(tensor):
        so = (0, 1, 2)  # outermost-to-innermost for packed (total_S, H, D)
        return (tensor.mark_layout_dynamic(
            leading_dim=2).mark_compact_shape_dynamic(
                mode=0, stride_order=so).mark_compact_shape_dynamic(
                    mode=1, stride_order=so))

    def mark_kv_cache_dynamic(tensor):
        so = (0, 1, 2, 3, 4
              )  # outermost-to-innermost for contiguous (B,2,H,S,D)
        return (tensor.mark_layout_dynamic(
            leading_dim=4).mark_compact_shape_dynamic(mode=0,
                                                      stride_order=so)  # B
                .mark_compact_shape_dynamic(mode=2, stride_order=so)  # H_kv
                .mark_compact_shape_dynamic(mode=3, stride_order=so)  # S
                )

    def mark_kv_pool_dynamic(tensor):
        so = (0, 1, 2, 3)  # outermost-to-innermost for logical paged (P,H,T,D)
        return (tensor.mark_layout_dynamic(
            leading_dim=3).mark_compact_shape_dynamic(mode=0,
                                                      stride_order=so)  # pages
                .mark_compact_shape_dynamic(mode=1, stride_order=so)  # H_kv
                .mark_compact_shape_dynamic(mode=2, stride_order=so)  # tokens/page
                )

    def mark_1d_dynamic(tensor):
        return tensor.mark_layout_dynamic(
            leading_dim=0).mark_compact_shape_dynamic(
                mode=0, stride_order=(0,))

    def mark_bs_dynamic(tensor):
        so = (0, 1)
        return (tensor.mark_compact_shape_dynamic(
            mode=0, stride_order=so).mark_compact_shape_dynamic(
                mode=1, stride_order=so))

    if vit_mode:
        # ViT: packed [total_S, H, D] with cu_seqlens for ragged batching.
        # For the reference test, total_S = b * s_q, uniform lengths.
        _s = s_q if not isinstance(s_q, tuple) else max(s_q)
        total_S = b * _s
        cu_seqlens_np = np.arange(b + 1, dtype=np.int32) * _s

        # Reshape Q, K, V from (B, S, H, D) → (total_S, H, D)
        q_vit_shape = (total_S, h_r * h_k, d)
        k_vit_shape = (total_S, h_k, d)

        q_vit_ref, q_vit_tensor, q_vit_cp, *_qv = create_and_pad_tensor(
            q_vit_shape, (0, 0, 0, 0), in_dtype, is_dynamic_layout=True)
        k_vit_ref, k_vit_tensor, k_vit_cp, *_kv = create_and_pad_tensor(
            k_vit_shape, (0, 0, 0, 0), in_dtype, is_dynamic_layout=True)
        if vit_ramp_k and not export_only:
            # Adversarial test data: keys grow along the sequence so the running
            # row max moves on most KV tiles and the O rescale is a real multiply
            # (random data leaves acc_scale at 1.0 and cannot exercise it).
            k_f32_full = _kv[-1]
            k_f32_full += cp.arange(total_S, dtype=cp.float32)[:, None, None] * (6.0 / total_S)
            k_vit_cp[:] = k_f32_full.astype(k_vit_cp.dtype)
            k_vit_ref = k_f32_full.get()
        v_vit_ref, v_vit_tensor, v_vit_cp, *_vv = create_and_pad_tensor(
            k_vit_shape, (0, 0, 0, 0), in_dtype, is_dynamic_layout=True)
        _, o_vit_tensor, o_vit_cp, *_ov = create_and_pad_tensor(
            q_vit_shape, (0, 0, 0, 0), out_dtype, is_dynamic_layout=True)

        if export_only:
            cu_seqlens = aot_placeholders.make_compact_tensor(
                cutlass.Int32, (b + 1,), stride_order=(0,), assumed_align=16
            )
        else:
            cu_seqlens_cp = cp.asarray(cu_seqlens_np)
            cu_seqlens = from_dlpack(cu_seqlens_cp, assumed_align=16)

        q_dyn = mark_shd_dynamic(q_vit_tensor)
        k_dyn = mark_shd_dynamic(k_vit_tensor)
        v_dyn = mark_shd_dynamic(v_vit_tensor)
        o_dyn = mark_shd_dynamic(o_vit_tensor)
        cu_dyn = mark_1d_dynamic(cu_seqlens)

        _max_seqlen = Int32(_s)

        start_time = time.time()
        compiled_fmha = cute.compile(
            fmha.__call_vit__,
            q_dyn, k_dyn, v_dyn, o_dyn, cu_dyn, _max_seqlen,
            ref_scale_softmax_log2, ref_scale_softmax, ref_scale_output,
            _sm_count, current_stream,
        )
    else:
        # LLM: batched Q [B,S,H,D] + combined KV cache [B,2,H,Cap,D]
        if packed_q:
            total_s_q = sum(q_sequence_lengths)
            q_packed_shape = (total_s_q, h_r * h_k, d)
            q_packed_ref, q_packed_tensor, q_packed_cp, *_qp_keep = create_and_pad_tensor(
                q_packed_shape, (0, 0, 0), in_dtype, is_dynamic_layout=True)
            _, o_packed_tensor, o_packed_cp, *_op_keep = create_and_pad_tensor(
                q_packed_shape, (0, 0, 0), out_dtype, is_dynamic_layout=True)
            q_dyn = mark_shd_dynamic(q_packed_tensor)
            o_dyn = mark_shd_dynamic(o_packed_tensor)
            cu_q_seqlens_np = np.concatenate((np.array([0], dtype=np.int32),
                                               np.cumsum(q_sequence_lengths, dtype=np.int32)))
            if export_only:
                cu_q_seqlens = aot_placeholders.make_compact_tensor(
                    cutlass.Int32, (b + 1,), stride_order=(0,), assumed_align=16
                )
            else:
                cu_q_seqlens_cp = cp.asarray(cu_q_seqlens_np)
                cu_q_seqlens = from_dlpack(cu_q_seqlens_cp, assumed_align=16)
            cu_q_seqlens = mark_1d_dynamic(cu_q_seqlens)
            _max_seqlen_q = Int32(max(q_sequence_lengths))
            if export_only:
                sink_tensor = aot_placeholders.make_compact_tensor(
                    cutlass.Float32, (h_q,), stride_order=(0,), assumed_align=4
                )
            else:
                sink_cp = cp.zeros(h_q, dtype=cp.float32)
                sink_tensor = from_dlpack(sink_cp, assumed_align=4)
            sink_dyn = mark_1d_dynamic(sink_tensor)
            has_sinks = Int32(0)
        else:
            q_dyn = mark_bshd_dynamic(q_tensor)
            o_dyn = mark_bshd_dynamic(o_tensor)

        _wsl = Int32(window_size_left) if window_size_left is not None else Int32(0)

        _s_k = max(kv_sequence_lengths)
        cu_kv_seqlens_np = np.concatenate((np.array([0], dtype=np.int32),
                                            np.cumsum(kv_sequence_lengths, dtype=np.int32)))
        if export_only:
            cu_kv_seqlens = aot_placeholders.make_compact_tensor(
                cutlass.Int32, (b + 1,), stride_order=(0,), assumed_align=16
            )
        else:
            cu_kv_seqlens_cp = cp.asarray(cu_kv_seqlens_np)
            cu_kv_seqlens = from_dlpack(cu_kv_seqlens_cp, assumed_align=16)
        cu_kv_seqlens = mark_1d_dynamic(cu_kv_seqlens)

        start_time = time.time()
        # Scale-table trailing arg for the skip-softmax variants (paged or not):
        # a one-row table [0, S] with S = lambda * L. None keeps the dense
        # compile bit-identical.
        _skip_arg = None
        _skip_cu_arg = None
        if skip_softmax_dense_dispatch and (skip_softmax_threshold is None or export_only):
            raise ValueError(
                "--skip_softmax_dense_dispatch needs --skip_softmax_threshold and a runtime run")
        if skip_softmax_threshold is not None:
            if export_only:
                _skip_arg = aot_placeholders.make_compact_tensor(
                    cutlass.Int32, (2,), stride_order=(0,), assumed_align=16)
            elif skip_softmax_dense_dispatch:
                # Length-0 table: the dual entry launches the dense kernel. A
                # strided view over a live buffer keeps the unit stride the
                # compiled signature expects (an empty cupy array has stride 0).
                _skip_buf = cp.zeros(2, dtype=cp.int32)
                _skip_arg = from_dlpack(
                    cp.ndarray((0,), dtype=cp.int32, memptr=_skip_buf.data, strides=(4,)),
                    assumed_align=16)
            else:
                _skip_arg = from_dlpack(
                    cp.asarray([0, int(skip_softmax_threshold * _s_k)], dtype=cp.int32),
                    assumed_align=16)
            _skip_arg = mark_1d_dynamic(_skip_arg)
            _skip_cu_arg = cu_kv_seqlens
        if paged_kv:
            tokens_per_page = mma_tiler_mn[1]
            if tokens_per_page != 128:
                raise ValueError("paged_kv direct TMA path requires tokens_per_page == 128")
            max_pages_per_seq = (_s_k + tokens_per_page - 1) // tokens_per_page
            num_pages = b * 2 * max_pages_per_seq
            kv_pool_shape = (num_pages, h_k, tokens_per_page, d)
            _, kv_pool_tensor, kv_pool_cp, *_kvp_keep = create_and_pad_tensor(
                kv_pool_shape, (0, 0, 0, 0), in_dtype, is_dynamic_layout=True)
            if export_only:
                page_list_tensor = aot_placeholders.make_compact_tensor(
                    cutlass.Int32,
                    (b, 2, max_pages_per_seq),
                    stride_order=(2, 1, 0),
                    assumed_align=16,
                )
            else:
                page_list_np = np.zeros((b, 2, max_pages_per_seq), dtype=np.int32)
                pages_per_kv = b * max_pages_per_seq
                for batch_idx in range(b):
                    for page_idx in range(max_pages_per_seq):
                        k_page = batch_idx * max_pages_per_seq + page_idx
                        v_page = pages_per_kv + k_page
                        page_list_np[batch_idx, 0, page_idx] = k_page
                        page_list_np[batch_idx, 1, page_idx] = v_page
                        token_begin = page_idx * tokens_per_page
                        token_end = min(token_begin + tokens_per_page, kv_sequence_lengths[batch_idx])
                        if token_begin < token_end:
                            live_tokens = token_end - token_begin
                            kv_pool_cp[k_page, :, :live_tokens] = kvcache_cp[
                                batch_idx, 0, :, token_begin:token_end]
                            kv_pool_cp[v_page, :, :live_tokens] = kvcache_cp[
                                batch_idx, 1, :, token_begin:token_end]
                page_list_cp = cp.asarray(page_list_np)
                page_list_tensor = from_dlpack(page_list_cp, assumed_align=16)
            page_list_tensor = (page_list_tensor.mark_layout_dynamic(
                leading_dim=2).mark_compact_shape_dynamic(
                    mode=0, stride_order=(0, 1, 2)).mark_compact_shape_dynamic(
                        mode=2, stride_order=(0, 1, 2)))
            kv_pool_dyn = mark_kv_pool_dynamic(kv_pool_tensor)
            block_begin_dyn = None
            block_end_dyn = None
            if bidirectional:
                block_shape = (total_s_q,) if packed_q else (b, s_q)
                mark_block_dynamic = mark_1d_dynamic if packed_q else mark_bs_dynamic
                if export_only:
                    block_begin_tensor = aot_placeholders.make_compact_tensor(
                        cutlass.Int32, block_shape,
                        stride_order=(0,) if packed_q else (1, 0), assumed_align=16)
                    block_end_tensor = aot_placeholders.make_compact_tensor(
                        cutlass.Int32, block_shape,
                        stride_order=(0,) if packed_q else (1, 0), assumed_align=16)
                else:
                    block_begin_cp = cp.full(block_shape, -1, dtype=cp.int32)
                    block_end_cp = cp.full(block_shape, -1, dtype=cp.int32)
                    block_begin_tensor = from_dlpack(block_begin_cp, assumed_align=16)
                    block_end_tensor = from_dlpack(block_end_cp, assumed_align=16)
                block_begin_dyn = mark_block_dynamic(block_begin_tensor)
                block_end_dyn = mark_block_dynamic(block_end_tensor)
            ragged_block_args = ((block_begin_dyn, block_end_dyn) if isinstance(
                fmha, BlackwellFusedMultiHeadAttentionForwardHeadDimPerCta256) else ())
            if packed_q:
                compiled_fmha = cute.compile(
                    fmha.__call_paged_ragged__,
                    q_dyn, kv_pool_dyn, page_list_tensor, o_dyn, cu_kv_seqlens,
                    _wsl, scale_softmax, scale_q, scale_k, scale_v, inv_scale_o,
                    _sm_count, current_stream, cu_q_seqlens, _max_seqlen_q,
                    sink_dyn, has_sinks, *ragged_block_args,
                )
            elif fmha_dense is not None:
                compiled_fmha = cute.compile(
                    make_dual_paged_entry(fmha_dense, fmha),
                    q_dyn, kv_pool_dyn, page_list_tensor, o_dyn, cu_kv_seqlens,
                    _wsl, scale_softmax, scale_q, scale_k, scale_v, inv_scale_o,
                    _sm_count, current_stream, _skip_arg, _skip_cu_arg,
                )
            elif isinstance(
                fmha, BlackwellFusedMultiHeadAttentionForwardHeadDimPerCta256
            ):
                compiled_fmha = cute.compile(
                    fmha.__call_paged__,
                    q_dyn, kv_pool_dyn, page_list_tensor, o_dyn, cu_kv_seqlens,
                    block_begin_dyn, block_end_dyn, _wsl, scale_softmax,
                    scale_q, scale_k, scale_v, inv_scale_o, _sm_count,
                    current_stream, None, None, _skip_arg, _skip_cu_arg,
                )
            else:
                compiled_fmha = cute.compile(
                    fmha.__call_paged__,
                    q_dyn, kv_pool_dyn, page_list_tensor, o_dyn, cu_kv_seqlens,
                    _wsl, scale_softmax, scale_q, scale_k, scale_v, inv_scale_o,
                    _sm_count, current_stream, None, None, _skip_arg, _skip_cu_arg,
                )
        elif fmha_dense is not None:
            kv_dyn = mark_kv_cache_dynamic(kvcache_tensor)
            _trailing = (_skip_arg, _skip_cu_arg)
            compiled_fmha = cute.compile(
                make_dual_llm_entry(fmha_dense, fmha),
                q_dyn, kv_dyn, o_dyn, cu_kv_seqlens, _wsl,
                scale_softmax, scale_q, scale_k, scale_v, inv_scale_o,
                _sm_count, current_stream, *_trailing,
            )
        else:
            kv_dyn = mark_kv_cache_dynamic(kvcache_tensor)
            compiled_fmha = cute.compile(
                fmha,
                q_dyn, kv_dyn, o_dyn, cu_kv_seqlens, _wsl,
                scale_softmax, scale_q, scale_k, scale_v, inv_scale_o,
                _sm_count, current_stream,
            )

    compilation_time = time.time() - start_time
    print(f"{_tag} Compilation time: {compilation_time:.4f}s")

    if export_only:
        os.makedirs(output_dir, exist_ok=True)
        compiled_fmha.export_to_c(
            file_path=output_dir,
            file_name=file_name,
            function_prefix=function_prefix,
        )
        print(f"{_tag} Exported to {output_dir}/{file_name}.h and {file_name}.o")
        return None

    # --report_skip_stats: recompile the same kernel with the Int32[1]
    # skip/total tile-vote counters wired in (the perf compile keeps them None
    # so the vote atomics stay compiled out), launch once on the accuracy-path
    # data (real activations when --load_qkv), and print the tile-level skip
    # rate. Non-paged LLM path only: run()'s paged tensors are AOT-trace
    # placeholders (zero page list), so a paged launch would count garbage.
    if report_skip_stats:
        if skip_softmax_threshold is None:
            raise ValueError(
                "--report_skip_stats requires --skip_softmax_threshold")
        if vit_mode or paged_kv:
            raise ValueError(
                "--report_skip_stats supports the non-paged LLM path only")
        _skip_cnt_cp = cp.zeros(1, dtype=cp.int32)
        _total_cnt_cp = cp.zeros(1, dtype=cp.int32)
        _stats_args = (
            q_dyn, kv_dyn, o_dyn, cu_kv_seqlens, _wsl,
            scale_softmax, scale_q, scale_k, scale_v, inv_scale_o,
            _sm_count, current_stream,
            from_dlpack(_skip_cnt_cp, assumed_align=16),
            from_dlpack(_total_cnt_cp, assumed_align=16),
            _skip_arg, _skip_cu_arg,
        )
        _stats_compiled = cute.compile(fmha, *_stats_args)
        _stats_compiled(*_stats_args)
        cp.cuda.get_current_stream().synchronize()
        _sk = int(_skip_cnt_cp.get()[0])
        _tt = int(_total_cnt_cp.get()[0])
        print(f"[skip_stats] skipped={_sk} total={_tt} "
              f"rate={(_sk / _tt) if _tt else 0.0:.4f}")

    def _numpy_softmax(x, axis=-1):
        x_max = np.max(x, axis=axis, keepdims=True)
        # Handle rows that are all -inf
        x_max = np.where(np.isfinite(x_max), x_max, 0.0)
        e_x = np.exp(x - x_max)
        s = np.sum(e_x, axis=axis, keepdims=True)
        s = np.where(s == 0, 1.0, s)
        return e_x / s

    def _numpy_logsumexp(x, axis=-1):
        x_max = np.max(x, axis=axis)
        x_max_safe = np.where(np.isfinite(x_max), x_max, 0.0)
        return np.log(
            np.sum(np.exp(x - x_max_safe[..., np.newaxis]), axis=axis)) + x_max

    def run_numpy_single_shot_reference_packed(
        q_packed,
        k_packed,
        v_packed,
        cu_seqlens_q,
        cu_seqlens_k,
        scale_softmax=1.0,
        scale_output=1.0,
        is_causal=False,
        bottom_right_align=False,
        lse_calculation=False,
        window_size_left=None,
        window_size_right=None,
    ):
        """Packed (ViT-style) numpy reference for single-shot attention.

        q_packed: [total_q, H_q, D]
        k_packed/v_packed: [total_k, H_k, D]
        cu_seqlens_q/cu_seqlens_k: cumulative offsets of length B+1.
        """
        h_q_local = q_packed.shape[1]
        h_k_local = k_packed.shape[1]
        if h_q_local % h_k_local != 0:
            raise ValueError("H_q must be divisible by H_k in packed reference")
        repeat_factor = h_q_local // h_k_local
        _wsr = 0 if is_causal else window_size_right

        ref_list = []
        lse_list = []
        batch_size = len(cu_seqlens_q) - 1
        for batch_idx in range(batch_size):
            q_start = cu_seqlens_q[batch_idx]
            q_end = cu_seqlens_q[batch_idx + 1]
            k_start = cu_seqlens_k[batch_idx]
            k_end = cu_seqlens_k[batch_idx + 1]

            q_i = q_packed[q_start:q_end].transpose(1, 0, 2)  # (H_q, S_q, D)
            k_i = k_packed[k_start:k_end].transpose(1, 0, 2)  # (H_k, S_k, D)
            v_i = v_packed[k_start:k_end].transpose(1, 0, 2)  # (H_k, S_k, D)

            if repeat_factor > 1:
                k_i = np.repeat(k_i, repeat_factor, axis=0)
                v_i = np.repeat(v_i, repeat_factor, axis=0)

            s_i = np.einsum("hqd,hkd->hqk", q_i, k_i) * scale_softmax
            s_q_local = q_i.shape[1]
            s_k_local = k_i.shape[1]

            if window_size_left is not None or _wsr is not None:
                q_coords = np.arange(s_q_local).reshape(-1, 1)
                k_coords = np.arange(s_k_local).reshape(1, -1)
                offset = 0 if not bottom_right_align else s_k_local - s_q_local
                if window_size_left is None:
                    _mask = k_coords > q_coords + offset + _wsr
                elif _wsr is None:
                    _mask = k_coords < q_coords + offset - window_size_left
                else:
                    _mask = (k_coords > q_coords + offset +
                             _wsr) | (k_coords < q_coords + offset -
                                      window_size_left)
                s_i = np.where(_mask, -np.inf, s_i)

            if lse_calculation:
                lse_i = _numpy_logsumexp(s_i, axis=-1)
            else:
                lse_i = None

            p_i = _numpy_softmax(s_i, axis=-1)
            ref_i = np.einsum("hqk,hkd->hqd", p_i, v_i)
            ref_i = ref_i.transpose(1, 0, 2) * scale_output
            ref_list.append(ref_i)
            if lse_calculation:
                # (H_q, S_q) -> (S_q, H_q) to align packed output order.
                lse_list.append(lse_i.transpose(1, 0))

        ref = np.concatenate(ref_list, axis=0)
        lse = np.concatenate(lse_list, axis=0) if lse_calculation else None
        return ref, lse

    def _maybe_quantize_ref_for_narrow_out(o_ref_np):
        if not (out_dtype.is_float and out_dtype.width <= 8):
            return o_ref_np, tolerance
        ref_narrow_cp = cp.empty(o_ref_np.shape, dtype=cp.uint8)
        ref_narrow_cute = from_dlpack(ref_narrow_cp, assumed_align=16)
        ref_narrow_cute.element_type = out_dtype
        ref_narrow_cute = ref_narrow_cute.mark_layout_dynamic(
            leading_dim=_get_leading_dim(ref_narrow_cp))

        ref_o_f32_cp = cp.asarray(o_ref_np)
        ref_o_f32_cute = from_dlpack(ref_o_f32_cp, assumed_align=16)
        ref_o_f32_cute.element_type = cutlass.Float32
        ref_o_f32_cute = ref_o_f32_cute.mark_layout_dynamic(
            leading_dim=_get_leading_dim(ref_o_f32_cp))

        cute.testing.convert(ref_o_f32_cute, ref_narrow_cute)
        cute.testing.convert(ref_narrow_cute, ref_o_f32_cute)
        return ref_o_f32_cp.get(), 0.13

    if vit_mode:
        _vit_test_tag = "[vit_single_shot_test]"
        if not skip_ref_check:
            print(f"{_vit_test_tag} Running single-shot packed accuracy test:")
            print(f"{_vit_test_tag}   b={b}, seq_len={_s}, total_s={total_S}, "
                  f"h_q={h_q}, h_k={h_k}, d={d}, is_causal=False")
            print(f"{_vit_test_tag}   layout=[total_S,H,D], ramp_k={vit_ramp_k}, "
                  f"uniform cu_seqlens, max_seqlen={_s}")
            compiled_fmha(
                q_vit_tensor, k_vit_tensor, v_vit_tensor, o_vit_tensor,
                cu_seqlens, _max_seqlen,
                ref_scale_softmax_log2, ref_scale_softmax, ref_scale_output,
                _sm_count, current_stream,
            )

            o_fp32_cp = cp.empty(o_vit_cp.shape, dtype=cp.float32)
            o_fp32_cute = from_dlpack(o_fp32_cp, assumed_align=16)
            o_fp32_cute.element_type = Float32
            o_fp32_cute = o_fp32_cute.mark_layout_dynamic(leading_dim=2)
            cute.testing.convert(o_vit_tensor, o_fp32_cute)
            o_result = o_fp32_cp.get()

            o_ref, _ = run_numpy_single_shot_reference_packed(
                q_vit_ref,
                k_vit_ref,
                v_vit_ref,
                cu_seqlens_np,
                cu_seqlens_np,
                scale_softmax=ref_scale_softmax,
                scale_output=ref_scale_output,
                is_causal=False,
                bottom_right_align=False,
                lse_calculation=False,
                window_size_left=None,
                window_size_right=None,
            )
            o_ref, tol_for_check = _maybe_quantize_ref_for_narrow_out(o_ref)
            np.testing.assert_allclose(o_result,
                                       o_ref,
                                       atol=tol_for_check,
                                       rtol=1e-05)
            print(f"{_vit_test_tag} ViT single-shot accuracy check passed.")

        def generate_vit_tensors():
            _, q_ws, *_gq = create_and_pad_tensor(
                q_vit_shape, (0, 0, 0, 0), in_dtype, is_dynamic_layout=True)
            _, k_ws, *_gk = create_and_pad_tensor(
                k_vit_shape, (0, 0, 0, 0), in_dtype, is_dynamic_layout=True)
            _, v_ws, *_gv = create_and_pad_tensor(
                k_vit_shape, (0, 0, 0, 0), in_dtype, is_dynamic_layout=True)
            _, o_ws, *_go = create_and_pad_tensor(
                q_vit_shape, (0, 0, 0, 0), out_dtype, is_dynamic_layout=True)
            return testing.JitArguments(
                mark_shd_dynamic(q_ws), mark_shd_dynamic(k_ws),
                mark_shd_dynamic(v_ws), mark_shd_dynamic(o_ws),
                cu_dyn, _max_seqlen,
                ref_scale_softmax_log2, ref_scale_softmax, ref_scale_output,
                _sm_count, current_stream,
            )

        exec_time = testing.benchmark(
            compiled_fmha,
            workspace_generator=generate_vit_tensors,
            workspace_count=1,
            stream=current_stream,
            warmup_iterations=warmup_iterations,
            iterations=iterations,
        )
        return exec_time

    if paged_kv:
        def invoke_paged(q_tensor_arg, kv_pool_tensor_arg, o_tensor_arg):
            if packed_q:
                return compiled_fmha(
                    q_tensor_arg, kv_pool_tensor_arg, page_list_tensor, o_tensor_arg, cu_kv_seqlens,
                    _wsl, scale_softmax, scale_q, scale_k, scale_v, inv_scale_o, _sm_count, current_stream,
                    cu_q_seqlens, _max_seqlen_q, sink_dyn, has_sinks, *ragged_block_args,
                )
            if fmha_dense is not None:
                return compiled_fmha(
                    q_tensor_arg, kv_pool_tensor_arg, page_list_tensor, o_tensor_arg, cu_kv_seqlens,
                    _wsl, scale_softmax, scale_q, scale_k, scale_v, inv_scale_o, _sm_count, current_stream,
                    _skip_arg, _skip_cu_arg,
                )
            if isinstance(fmha, BlackwellFusedMultiHeadAttentionForwardHeadDimPerCta256):
                return compiled_fmha(
                    q_tensor_arg, kv_pool_tensor_arg, page_list_tensor, o_tensor_arg, cu_kv_seqlens,
                    None, None, _wsl, scale_softmax, scale_q, scale_k, scale_v, inv_scale_o,
                    _sm_count, current_stream,
                )
            return compiled_fmha(
                q_tensor_arg, kv_pool_tensor_arg, page_list_tensor, o_tensor_arg, cu_kv_seqlens,
                _wsl, scale_softmax, scale_q, scale_k, scale_v, inv_scale_o, _sm_count, current_stream,
            )

        if not skip_ref_check:
            if in_dtype != cutlass.Float16:
                raise ValueError("paged_kv FP8 runtime testing requires --skip_ref_check")
            q_reference = q_packed_ref if packed_q else np.concatenate(q_ref, axis=0)
            q_tensor_arg = q_packed_tensor if packed_q else q_tensor
            o_tensor_arg = o_packed_tensor if packed_q else o_tensor
            invoke_paged(q_tensor_arg, kv_pool_tensor, o_tensor_arg)
            cp.cuda.get_current_stream().synchronize()
            k_packed_ref = np.concatenate([
                np.transpose(kvcache_ref[batch_idx, 0, :, :kv_sequence_lengths[batch_idx]], (1, 0, 2))
                for batch_idx in range(b)
            ])
            v_packed_ref = np.concatenate([
                np.transpose(kvcache_ref[batch_idx, 1, :, :kv_sequence_lengths[batch_idx]], (1, 0, 2))
                for batch_idx in range(b)
            ])
            cu_q_reference = (cu_q_seqlens_np if packed_q else
                              np.arange(b + 1, dtype=np.int32) * s_q)
            o_ref, _ = run_numpy_single_shot_reference_packed(
                q_reference,
                k_packed_ref,
                v_packed_ref,
                cu_q_reference,
                cu_kv_seqlens_np,
                scale_softmax=scale_softmax,
                scale_output=inv_scale_o,
                is_causal=is_causal,
                bottom_right_align=bottom_right_align,
                window_size_left=window_size_left,
                window_size_right=window_size_right,
            )
            o_result = o_packed_cp.get() if packed_q else o_cp.get().reshape(-1, h_q, d)
            np.testing.assert_allclose(o_result, o_ref, atol=tolerance, rtol=1e-05)
            print(f"{_tag} Paged FMHA accuracy check passed.")

        def generate_paged_tensors():
            q_workspace_shape = q_packed_shape if packed_q else qo_shape
            q_workspace_padding = (0, 0, 0) if packed_q else qo_padding
            _, q_workspace, *_q_workspace_keep = create_and_pad_tensor(
                q_workspace_shape, q_workspace_padding, in_dtype, is_dynamic_layout=True)
            _, kv_pool_workspace, *_kv_workspace_keep = create_and_pad_tensor(
                kv_pool_shape, (0, 0, 0, 0), in_dtype, is_dynamic_layout=True)
            _, o_workspace, *_o_workspace_keep = create_and_pad_tensor(
                q_workspace_shape, q_workspace_padding, out_dtype, is_dynamic_layout=True)
            q_workspace_dyn = (mark_shd_dynamic(q_workspace)
                               if packed_q else mark_bshd_dynamic(q_workspace))
            kv_pool_workspace_dyn = mark_kv_pool_dynamic(kv_pool_workspace)
            o_workspace_dyn = (mark_shd_dynamic(o_workspace)
                               if packed_q else mark_bshd_dynamic(o_workspace))
            if packed_q:
                return testing.JitArguments(
                    q_workspace_dyn, kv_pool_workspace_dyn, page_list_tensor, o_workspace_dyn, cu_kv_seqlens,
                    _wsl, scale_softmax, scale_q, scale_k, scale_v, inv_scale_o, _sm_count, current_stream,
                    cu_q_seqlens, _max_seqlen_q, sink_dyn, has_sinks, *ragged_block_args,
                )
            if fmha_dense is not None:
                return testing.JitArguments(
                    q_workspace_dyn, kv_pool_workspace_dyn, page_list_tensor, o_workspace_dyn, cu_kv_seqlens,
                    _wsl, scale_softmax, scale_q, scale_k, scale_v, inv_scale_o, _sm_count, current_stream,
                    _skip_arg, _skip_cu_arg,
                )
            if isinstance(fmha, BlackwellFusedMultiHeadAttentionForwardHeadDimPerCta256):
                return testing.JitArguments(
                    q_workspace_dyn, kv_pool_workspace_dyn, page_list_tensor, o_workspace_dyn, cu_kv_seqlens,
                    None, None, _wsl, scale_softmax, scale_q, scale_k, scale_v, inv_scale_o, _sm_count,
                    current_stream,
                )
            return testing.JitArguments(
                q_workspace_dyn, kv_pool_workspace_dyn, page_list_tensor, o_workspace_dyn, cu_kv_seqlens,
                _wsl, scale_softmax, scale_q, scale_k, scale_v, inv_scale_o, _sm_count, current_stream,
            )

        workspace_count = 1
        if use_cold_l2:
            one_workspace_bytes = (
                (q_packed_cp.size * q_packed_cp.itemsize if packed_q else q_cp.size * q_cp.itemsize)
                + kv_pool_cp.size * kv_pool_cp.itemsize
                + (o_packed_cp.size * o_packed_cp.itemsize if packed_q else o_cp.size * o_cp.itemsize))
            workspace_count = testing.get_workspace_count(one_workspace_bytes, warmup_iterations, iterations)
        return testing.benchmark(
            compiled_fmha,
            workspace_generator=generate_paged_tensors,
            workspace_count=workspace_count,
            stream=current_stream,
            warmup_iterations=warmup_iterations,
            iterations=iterations,
        )

    # LLM path only below: plugin-aligned multi-round prefill regression.
    if not skip_ref_check:
        # LLM-only regression that mirrors attention plugin unit test
        # (`test_plugin_vs_numpy_prefill`) and exercises cap != s_k stride.
        # Keep this as the only LLM correctness check.
        llm_prefill_tolerance = (
            0.13 if (out_dtype.is_float and out_dtype.width <= 8) else tolerance
        )
        if not isinstance(s_q, tuple) and not isinstance(s_k, tuple):
            # rounds=1 => single-shot prefill (past_kv=0), the SAME scenario the
            # perf benchmark measures — use it to accuracy-check the perf lambda.
            # rounds>=2 grows the KV cache (lambda should shrink per a/L).
            _num_rounds = prefill_test_rounds
            _prefill_seq = min(s_q, s_k)
            _cap = _prefill_seq * _num_rounds
            print(f"{_tag} Running LLM multi-round prefill test "
                  f"(cap={_cap}, seq_len={_prefill_seq}, "
                  f"rounds={_num_rounds}) ...")
            run_llm_multi_round_prefill_test(
                batch_size=b,
                seq_len=_prefill_seq,
                num_rounds=_num_rounds,
                h_q=h_q,
                h_k=h_k,
                d=d,
                kv_cache_capacity=_cap,
                mma_tiler_mn=mma_tiler_mn,
                is_persistent=is_persistent,
                is_causal=is_causal,
                bottom_right_align=bottom_right_align,
                use_sliding_window=use_sliding_window,
                window_size_left_val=(window_size_left
                                     if window_size_left is not None
                                     else -1),
                attention_scale=scale_softmax,
                tolerance=llm_prefill_tolerance,
                skip_softmax_threshold=skip_softmax_threshold,
                qkv_npz=load_qkv,
                enable_ex2_emulation=enable_ex2_emulation,
            )
            print(f"{_tag} LLM multi-round prefill test passed.")

    def generate_tensors():
        _, q_tensor_workspace, *_gq = create_and_pad_tensor(
            qo_shape,
            qo_padding,
            in_dtype,
            is_dynamic_layout=True,
        )
        _, kvcache_tensor_workspace, *_gkv = create_and_pad_tensor(
            kvcache_shape,
            kvcache_padding,
            in_dtype,
            is_dynamic_layout=True,
        )
        _, o_tensor_workspace, *_go = create_and_pad_tensor(
            qo_shape,
            qo_padding,
            out_dtype,
            is_dynamic_layout=True,
        )
        if lse_calculation:
            _, lse_tensor, *_gl = create_and_pad_tensor(
                lse_shape,
                lse_padding,
                cutlass.Float32,
                is_dynamic_layout=True,
            )
        else:
            pass

        # Replay the captured activations in the perf workspaces too: without
        # this, --load_qkv only reaches the accuracy path and the benchmark
        # still measures random data (which never triggers threshold skips).
        if load_qkv is not None:
            _gq[0][:] = q_cp
            _gkv[0][:] = kvcache_cp

        q_ws = mark_bshd_dynamic(q_tensor_workspace)
        kv_ws = mark_kv_cache_dynamic(kvcache_tensor_workspace)
        o_ws = mark_bshd_dynamic(o_tensor_workspace)

        args = testing.JitArguments(
            q_ws,
            kv_ws,
            o_ws,
            cu_kv_seqlens,
            _wsl,
            scale_softmax,
            scale_q,
            scale_k,
            scale_v,
            inv_scale_o,
            _sm_count, current_stream,
            *_trailing,
        )
        return args

    workspace_count = 1
    if use_cold_l2:
        one_workspace_bytes = (
            q_cp.size * q_cp.itemsize + kvcache_cp.size * kvcache_cp.itemsize +
            o_cp.size * o_cp.itemsize +
            (lse_cp.size * lse_cp.itemsize if lse_cp is not None else 0))
        workspace_count = testing.get_workspace_count(one_workspace_bytes,
                                                      warmup_iterations,
                                                      iterations)

    exec_time = testing.benchmark(
        compiled_fmha,
        workspace_generator=generate_tensors,
        workspace_count=workspace_count,
        stream=current_stream,
        warmup_iterations=warmup_iterations,
        iterations=iterations,
    )

    return exec_time  # Return execution time in microseconds


@cute.kernel
def _ex2_emulation_test_kernel(x: cute.Tensor, y: cute.Tensor):
    """Apply ex2_emulation_packed_f32x2 elementwise over consecutive pairs."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    pair = bidx * 128 + tidx
    if pair * 2 + 1 < cute.size(x):
        (
            y[pair * 2],
            y[pair * 2 + 1],
        ) = fmha_utils.ex2_emulation_packed_f32x2(x[pair * 2], x[pair * 2 + 1])


@cute.jit
def _ex2_emulation_test_launch(x: cute.Tensor, y: cute.Tensor,
                               stream: cuda.CUstream):
    n_pairs = (cute.size(x) + 1) // 2
    n_blocks = (n_pairs + 127) // 128
    _ex2_emulation_test_kernel(x, y).launch(
        grid=[n_blocks, 1, 1],
        block=[128, 1, 1],
        stream=stream,
    )


def run_ex2_emulation_unit_test():
    """Unit test for fmha_utils.ex2_emulation_packed_f32x2.

    Validates the FFMA exp2 emulation directly, outside the FMHA kernel:

    1. Sweep of [-127, 0]: relative error vs np.exp2 within the cubic
       polynomial's budget.
    2. Boundary values 0.0, -1.0: same relative-error gate.
    3. x <= -127 (including the clamp for arbitrarily negative inputs, i.e.
       masked -inf scores): the exponent-add trick underflows to EXACTLY 0.0
       (not 2^-127) — pinned here as documented behavior the kernel relies on
       for masked tiles.
    4. -127 < x < -126.5 region lands in FP32 subnormal territory: only an
       absolute-error gate (<= 2^-126) applies there.
    """
    _tag = "[ex2_emulation_test]"
    n = 4096
    rng = np.random.default_rng(2026)

    boundary = np.array([0.0, -1.0, -126.5, -127.0], dtype=np.float32)
    below_clamp = np.array([-127.0001, -127.5, -128.0, -1024.0, -3.0e38],
                           dtype=np.float32)
    sweep = np.linspace(-126.0, 0.0, 2048, dtype=np.float32)
    rand = rng.uniform(-126.0, 0.0,
                       n - boundary.size - below_clamp.size -
                       sweep.size).astype(np.float32)
    x_np = np.concatenate([boundary, below_clamp, sweep, rand])
    assert x_np.size == n and n % 2 == 0

    x_cp = cp.asarray(x_np)
    y_cp = cp.full((n, ), np.nan, dtype=cp.float32)
    x_t = from_dlpack(x_cp, assumed_align=16)
    y_t = from_dlpack(y_cp, assumed_align=16)
    stream = cuda.CUstream(cp.cuda.get_current_stream().ptr)

    compiled = cute.compile(_ex2_emulation_test_launch, x_t, y_t, stream)
    compiled(x_t, y_t, stream)
    cp.cuda.get_current_stream().synchronize()
    y_np = y_cp.get()

    ref = np.exp2(x_np.astype(np.float64))

    # Region 3: everything at or below the -127 clamp is exactly +0.0.
    at_or_below = x_np <= -127.0
    np.testing.assert_array_equal(
        y_np[at_or_below], np.zeros(int(at_or_below.sum()), dtype=np.float32),
        err_msg=f"{_tag} x <= -127 must underflow to exactly 0.0")

    # Region 4: subnormal territory — absolute gate only.
    subnormal = (~at_or_below) & (x_np < -126.0)
    assert np.all(y_np[subnormal] >= 0.0) and np.all(
        np.abs(y_np[subnormal] - ref[subnormal]) <= 2.0**-126), (
            f"{_tag} subnormal-region absolute error out of budget")

    # Regions 1+2: normalized range — relative gate. The cubic polynomial's
    # max relative error on [0, 1) is ~2e-4; gate at 5e-4 for headroom.
    normal = x_np >= -126.0
    rel = np.abs(y_np[normal] - ref[normal]) / ref[normal]
    max_rel = float(rel.max())
    assert max_rel < 5e-4, (
        f"{_tag} max relative error {max_rel:.3e} exceeds 5e-4 budget")

    print(f"{_tag} PASSED: n={n}, max_rel_err={max_rel:.3e} (gate 5e-4), "
          f"x<=-127 -> exact 0.0 ({int(at_or_below.sum())} values), "
          f"subnormal region within 2^-126 ({int(subnormal.sum())} values)")


def run_llm_multi_round_prefill_test(
    batch_size: int = 4,
    seq_len: int = 8,
    num_rounds: int = 3,
    h_q: int = 8,
    h_k: int = 8,
    d: int = 128,
    kv_cache_capacity: int = 64,
    mma_tiler_mn: Tuple[int, int] = (128, 128),
    is_persistent: bool = True,
    is_causal: bool = True,
    bottom_right_align: bool = True,
    use_sliding_window: bool = False,
    window_size_left_val: int = -1,
    attention_scale: Optional[float] = None,
    tolerance: float = 0.1,
    skip_softmax_threshold: Optional[float] = None,
    qkv_npz: Optional[str] = None,
    enable_ex2_emulation: bool = False,
):
    """LLM FMHA multi-round prefill accuracy test aligned with plugin unit test.

    Each round appends seq_len new tokens to a KV cache with physical capacity
    kv_cache_capacity >> effective_kv_len, exercising the cap vs s_k stride
    distinction.  After each round the CuTe DSL FMHA output is compared against
    a numpy reference.

    This helper is intentionally LLM-only: it validates the [B,S,H,D] query path
    with KV cache layout [B,2,H,cap,D], matching attention plugin prefill tests.

    :param batch_size: Number of batches.
    :param seq_len: Tokens per prefill round (same for Q and new K/V).
    :param num_rounds: How many rounds of prefill to run.
    :param h_q: Number of query heads.
    :param h_k: Number of KV heads.
    :param d: Head dimension (64, 128, 256, or 512).
    :param kv_cache_capacity: Physical KV cache capacity (cap).
    :param mma_tiler_mn: MMA tile shape.
    :param is_persistent: Use persistent kernel.
    :param is_causal: Enable causal masking (window_size_right = 0).
    :param bottom_right_align: bottom-right causal mask alignment.
    :param use_sliding_window: Enable sliding window masking.
    :param window_size_left_val: Left window size (-1 = disabled).
    :param attention_scale: Absolute QK^T multiplier; None selects the default 1/sqrt(d) value.
    :param tolerance: Max absolute error tolerance.
    :param enable_ex2_emulation: Build the compile-time FFMA exp2 emulation variant.
    """
    _tag = "[llm_prefill_test]"
    b = batch_size
    cap = kv_cache_capacity
    h_r = h_q // h_k
    window_size_left = window_size_left_val if use_sliding_window else None
    window_size_right = 0 if is_causal else None

    print(f"{_tag} Running multi-round prefill accuracy test:")
    print(f"{_tag}   b={b}, seq_len={seq_len}, rounds={num_rounds}, "
          f"cap={cap}, h_q={h_q}, h_k={h_k}, d={d}, is_causal={is_causal}")

    _MMA_K_ATOM = 256 // 16
    padded_d = ((d + _MMA_K_ATOM - 1) // _MMA_K_ATOM) * _MMA_K_ATOM
    actual_head_dim = d if padded_d != d else None

    if h_q % h_k != 0:
        raise ValueError("h_q must be divisible by h_k")
    if num_rounds * seq_len > cap:
        raise ValueError(
            f"total tokens ({num_rounds * seq_len}) exceeds capacity ({cap})")

    cp.random.seed(42)
    np.random.seed(42)

    # FP16 test: all per-tensor dequant scales are 1.0.
    _scale_q = 1.0
    _scale_k = 1.0
    _scale_v = 1.0
    _inv_scale_o = 1.0
    _attention_scale = 1.0 / math.sqrt(d) if attention_scale is None else attention_scale
    if not math.isfinite(_attention_scale) or _attention_scale <= 0.0:
        raise ValueError("attention_scale must be finite and greater than zero")
    ref_scale_softmax = _attention_scale

    mask_type = fmha_utils.MaskEnum.RESIDUAL_MASK
    if is_causal and bottom_right_align:
        mask_type = fmha_utils.MaskEnum.WINDOW_MASK_INFERENCE
    elif is_causal:
        mask_type = fmha_utils.MaskEnum.WINDOW_MASK

    # Real-activation replay for the accuracy test: randint data produces ~no
    # threshold skips, silently reducing the test to the dense path.
    real_q = real_k = real_v = None
    if qkv_npz is not None:
        _capd = np.load(qkv_npz)
        real_q = _capd["q"].astype(np.float32)  # (B, Hq, S, D)
        real_k = _capd["k"].astype(np.float32)  # (B, Hkv, S, D)
        real_v = _capd["v"].astype(np.float32)
        assert real_q.shape[0] == b and real_q.shape[1] == h_q \
            and real_k.shape[1] == h_k and real_q.shape[3] == d, \
            f"qkv_npz shape mismatch: q{real_q.shape} vs (b={b},h_q={h_q},d={d})"
        assert real_q.shape[2] >= num_rounds * seq_len, \
            f"qkv_npz too short: {real_q.shape[2]} < {num_rounds * seq_len}"

    # skip-softmax single switch (see run()): threshold activates the gated
    # feature and forces skip-correction semantics; None = dense bit-identical.
    if skip_softmax_threshold is not None and skip_softmax_threshold > 0:
        # NOTE: the dense tolerance is NOT relaxed for skip. Calibrate lambda
        # per lambda=a/L against it — with a growing KV cache (rounds>=2) the
        # effective L is rounds*seq_len, so use the cache-scenario lambda
        # (e.g. 0.002 passes all rounds at 0.1 on both models' real data;
        # single-shot ceilings are higher: q05b 0.03/0.01/0.003,
        # q17b 0.01/0.002/0.001 for S=512/2048/4096).
        print(f"[multi-round] skip-softmax ENABLED for accuracy test: "
              f"lambda={skip_softmax_threshold} (tolerance {tolerance})")
        if d in (256, 512):
            fmha_op = BlackwellFusedMultiHeadAttentionForwardHeadDimPerCta256(
                Float32, Float32, (128, 128, 256),
                is_persistent, mask_type, use_sliding_window=use_sliding_window,
                is_causal=is_causal,
                actual_head_dim=d,
                enable_skip_correction=False,
                skip_softmax_threshold=skip_softmax_threshold,
            )
        else:
            fmha_op = BlackwellFusedMultiHeadAttentionForward(
                Float32, Float32, (*mma_tiler_mn, padded_d),
                is_persistent, mask_type, use_sliding_window=use_sliding_window,
                is_causal=is_causal,
                actual_head_dim=actual_head_dim,
                enable_skip_correction=False,
                skip_softmax_threshold=skip_softmax_threshold,
            )
    elif d in (256, 512):
        fmha_op = BlackwellFusedMultiHeadAttentionForwardHeadDimPerCta256(
            Float32,
            Float32,
            (128, 128, 256),
            is_persistent,
            mask_type,
            is_causal=is_causal,
            use_sliding_window=use_sliding_window,
            actual_head_dim=d,
        )
    else:
        fmha_op = BlackwellFusedMultiHeadAttentionForward(
            Float32, Float32, (*mma_tiler_mn, padded_d),
            is_persistent, mask_type, use_sliding_window=use_sliding_window,
            is_causal=is_causal,
            actual_head_dim=actual_head_dim,
            enable_ex2_emulation=enable_ex2_emulation,
        )
    current_stream = cuda.CUstream(cp.cuda.get_current_stream().ptr)
    # Runtime persistent-grid size (sm_count kernel argument): AOT callers pass
    # the deployment GPU's multiprocessor count at launch; here we seed the
    # trace/run with the local device's count (pure driver attribute — no
    # helper-kernel probe, so it is safe under cross/foreign-arch compiles).
    _sm_count = Int32(utils.HardwareInfo().get_device_multiprocessor_count())
    _wsl = Int32(window_size_left_val) if use_sliding_window else Int32(0)

    # skip counters: verify-only instrumentation (perf builds pass None and the
    # kernel compiles the atomics out).
    _skip_cnt_cp = _total_cnt_cp = None
    _skip_cnt_t = _total_cnt_t = None
    _skip_arg = None
    _skip_cu_arg = None
    if skip_softmax_threshold is not None and skip_softmax_threshold > 0:
        _skip_cnt_cp = cp.zeros(1, dtype=cp.int32)
        _total_cnt_cp = cp.zeros(1, dtype=cp.int32)
        _skip_cnt_t = from_dlpack(_skip_cnt_cp, assumed_align=16)
        _total_cnt_t = from_dlpack(_total_cnt_cp, assumed_align=16)
        pass  # per-round S computed below: lambda stays constant as the KV grows

    # ---- helpers ----
    def _to_cute(arr, element_type):
        t = from_dlpack(arr, assumed_align=16)
        t.element_type = element_type
        return t

    def mark_bshd_dynamic(tensor):
        so = (0, 1, 2, 3)
        return (tensor.mark_layout_dynamic(leading_dim=3)
                .mark_compact_shape_dynamic(mode=0, stride_order=so)
                .mark_compact_shape_dynamic(mode=1, stride_order=so)
                .mark_compact_shape_dynamic(mode=2, stride_order=so))

    def mark_kv_cache_dynamic(tensor):
        so = (0, 1, 2, 3, 4)
        return (tensor.mark_layout_dynamic(leading_dim=4)
                .mark_compact_shape_dynamic(mode=0, stride_order=so)
                .mark_compact_shape_dynamic(mode=2, stride_order=so)
                .mark_compact_shape_dynamic(mode=3, stride_order=so))

    def _numpy_softmax(x, axis=-1):
        x_max = np.max(x, axis=axis, keepdims=True)
        x_max = np.where(np.isfinite(x_max), x_max, 0.0)
        e_x = np.exp(x - x_max)
        s = np.sum(e_x, axis=axis, keepdims=True)
        s = np.where(s == 0, 1.0, s)
        return e_x / s

    # ---- state: KV cache (zero-initialized, filled progressively) ----
    kv_np = np.zeros((b, 2, h_k, cap, d), dtype=np.float32)
    compiled_fmha = None

    all_pass = True
    current_pos = 0

    for round_idx in range(num_rounds):
        effective_kv_len = current_pos + seq_len
        if skip_softmax_threshold is not None and skip_softmax_threshold > 0:
            # Per-round S = lambda * L keeps the benched lambda constant as the
            # KV cache grows; the kernel divides back by its per-seq seqlen.
            _skip_arg = from_dlpack(
                cp.asarray([0, int(skip_softmax_threshold * effective_kv_len)], dtype=cp.int32),
                assumed_align=16).mark_layout_dynamic(leading_dim=0).mark_compact_shape_dynamic(
                    mode=0, stride_order=(0,))
        print(f"\n--- Round {round_idx + 1}/{num_rounds} "
              f"(pos={current_pos}, s_k={effective_kv_len}, cap={cap}) ---")

        # ---- generate new Q and K/V for this round ----
        if real_q is not None:
            lo, hi = current_pos, current_pos + seq_len
            # Round-trip through fp16 so the numpy reference sees exactly the
            # values the kernel receives.
            q_np = np.ascontiguousarray(
                np.transpose(real_q[:, :, lo:hi], (0, 2, 1, 3))
            ).astype(np.float16).astype(np.float32)
            new_k_np = np.ascontiguousarray(
                real_k[:, :, lo:hi]).astype(np.float16).astype(np.float32)
            new_v_np = np.ascontiguousarray(
                real_v[:, :, lo:hi]).astype(np.float16).astype(np.float32)
        else:
            q_np = np.random.randint(-2, 2,
                                      (b, seq_len, h_q, d)).astype(np.float32)
            new_k_np = np.random.randint(-2, 2,
                                          (b, h_k, seq_len, d)).astype(np.float32)
            new_v_np = np.random.randint(-2, 2,
                                          (b, h_k, seq_len, d)).astype(np.float32)

        # write new K/V into cache at [current_pos : current_pos + seq_len]
        kv_np[:, 0, :, current_pos:current_pos + seq_len, :] = new_k_np
        kv_np[:, 1, :, current_pos:current_pos + seq_len, :] = new_v_np

        # ---- upload to GPU (FP16) ----
        q_cp = cp.asarray(q_np.astype(np.float16))
        kv_cp = cp.asarray(kv_np.astype(np.float16))
        o_cp = cp.zeros((b, seq_len, h_q, d), dtype=cp.float16)

        q_t = mark_bshd_dynamic(_to_cute(q_cp, cutlass.Float16))
        kv_t = mark_kv_cache_dynamic(_to_cute(kv_cp, cutlass.Float16))
        o_t = mark_bshd_dynamic(_to_cute(o_cp, cutlass.Float16))

        # cum_seqlen_k: uniform effective_kv_len across batches
        cu_kv_np = (np.arange(b + 1, dtype=np.int32) * effective_kv_len)
        cu_kv_cp = cp.asarray(cu_kv_np)
        cu_kv = from_dlpack(cu_kv_cp, assumed_align=16)
        cu_kv = cu_kv.mark_layout_dynamic(
            leading_dim=0).mark_compact_shape_dynamic(
                mode=0, stride_order=(0,))
        if _skip_arg is not None:
            _skip_cu_arg = cu_kv  # no padding here: actual == padded lengths

        # ---- compile on first round ----
        if compiled_fmha is None:
            start_time = time.time()
            compiled_fmha = cute.compile(
                fmha_op, q_t, kv_t, o_t, cu_kv, _wsl,
                _attention_scale, _scale_q, _scale_k, _scale_v,
                _inv_scale_o, _sm_count, current_stream,
                _skip_cnt_t, _total_cnt_t, _skip_arg, _skip_cu_arg,
            )
            print(f"{_tag} Compilation time: "
                  f"{time.time() - start_time:.4f}s")

        # ---- run kernel ----
        compiled_fmha(
            q_t, kv_t, o_t, cu_kv, _wsl,
            _attention_scale, _scale_q, _scale_k, _scale_v,
            _inv_scale_o, _sm_count, current_stream,
            _skip_cnt_t, _total_cnt_t, _skip_arg, _skip_cu_arg,
        )

        # ---- read output ----
        o_f32_cp = cp.empty(o_cp.shape, dtype=cp.float32)
        o_f32_cute = from_dlpack(o_f32_cp, assumed_align=16)
        o_f32_cute.element_type = Float32
        o_f32_cute = o_f32_cute.mark_layout_dynamic(leading_dim=3)
        cute.testing.convert(o_t, o_f32_cute)
        o_result = o_f32_cp.get()

        # ---- numpy reference (only attend to valid tokens, not full cap) ----
        for bi in range(b):
            q_b = q_np[bi].transpose(1, 0, 2)         # (h_q, s_q, d)
            k_b = kv_np[bi, 0, :, :effective_kv_len]  # (h_k, s_k, d)
            v_b = kv_np[bi, 1, :, :effective_kv_len]  # (h_k, s_k, d)

            if h_q != h_k:
                k_b = np.repeat(k_b, h_r, axis=0)
                v_b = np.repeat(v_b, h_r, axis=0)

            scores = (np.einsum("hqd,hkd->hqk", q_b, k_b)
                      * ref_scale_softmax)

            s_k = effective_kv_len
            if window_size_left is not None or window_size_right is not None:
                q_coords = np.arange(seq_len).reshape(-1, 1)
                k_coords = np.arange(s_k).reshape(1, -1)
                offset = (s_k - seq_len) if bottom_right_align else 0
                if window_size_left is None:
                    mask = k_coords > q_coords + offset + window_size_right
                elif window_size_right is None:
                    mask = k_coords < q_coords + offset - window_size_left
                else:
                    mask = ((k_coords > q_coords + offset + window_size_right)
                            | (k_coords < q_coords + offset - window_size_left))
                scores = np.where(mask, -np.inf, scores)
            probs = _numpy_softmax(scores, axis=-1)
            o_ref = np.einsum("hqk,hkd->hqd", probs, v_b)
            o_ref = o_ref.transpose(1, 0, 2) * _scale_v * _inv_scale_o

            o_actual = o_result[bi]
            max_diff = np.max(np.abs(o_actual - o_ref))
            mean_diff = np.mean(np.abs(o_actual - o_ref))

            # NaN-safe: nan > tol is False, compare with the negated <= instead.
            if not (max_diff <= tolerance):
                print(f"  batch {bi}: FAIL  max_diff={max_diff:.6f}  "
                      f"mean_diff={mean_diff:.6f}")
                all_pass = False
            else:
                print(f"  batch {bi}: PASS  max_diff={max_diff:.6f}  "
                      f"mean_diff={mean_diff:.6f}")

        current_pos += seq_len

    if all_pass:
        if _skip_cnt_cp is not None:
            _s, _tot = int(_skip_cnt_cp.get()[0]), int(_total_cnt_cp.get()[0])
            _r = (_s / _tot) if _tot else 0.0
            print(f"{_tag} skip-softmax ratio: {_s}/{_tot} = {_r:.4f}")
        print(f"\n{_tag} All {num_rounds} rounds passed.")
    else:
        raise AssertionError(f"{_tag} Some rounds failed accuracy check!")

    return all_pass


if __name__ == "__main__":

    def parse_comma_separated_ints(s: str):
        try:
            return tuple(int(x.strip()) for x in s.split(","))
        except ValueError:
            raise argparse.ArgumentTypeError(
                "Invalid format. Expected comma-separated integers."
            )

    def parse_nested_comma_separated_ints(s: str):
        try:
            s = s.strip()
            if "(" not in s:
                return tuple(int(x.strip()) for x in s.split(","))

            start = s.find("(")
            end = s.find(")")
            if start == -1 or end == -1:
                raise ValueError("Mismatched parentheses")

            before = s[:start].strip().rstrip(",")
            middle = s[start + 1 : end].strip()
            after = s[end + 1 :].strip().lstrip(",")

            result = []
            if before:
                result.extend(int(x.strip()) for x in before.split(","))

            if middle:
                nested_tuple = tuple(int(x.strip()) for x in middle.split(","))
                result.append(nested_tuple)

            if after:
                result.extend(int(x.strip()) for x in after.split(","))

            return tuple(result)

        except ValueError as e:
            if str(e) == "Mismatched parentheses":
                raise argparse.ArgumentTypeError("Mismatched parentheses in input")
            else:
                raise argparse.ArgumentTypeError(
                    "Invalid format. Expected comma-separated integers with optional parentheses for nested tuple."
                )

    parser = argparse.ArgumentParser(description="Example of FMHA on Blackwell.")

    parser.add_argument(
        "--in_dtype",
        type=cutlass.dtype,
        default=cutlass.Float16,
        help="Input data type",
    )

    parser.add_argument(
        "--out_dtype",
        type=cutlass.dtype,
        default=cutlass.Float16,
        help="Output data type",
    )

    parser.add_argument(
        "--qk_acc_dtype",
        type=cutlass.dtype,
        default=Float32,
        help="QK accumulator data type",
    )

    parser.add_argument(
        "--pv_acc_dtype",
        type=cutlass.dtype,
        default=Float32,
        help="PV accumulator data type",
    )

    parser.add_argument(
        "--mma_tiler_mn",
        type=parse_comma_separated_ints,
        default=(128, 128),
        help="MMA tile shape (M, N)",
    )

    parser.add_argument(
        "--is_persistent",
        action="store_true",
        help="Is persistent",
    )

    parser.add_argument(
        "--is_causal",
        action="store_true",
        help="Whether to use casual mask",
    )

    parser.add_argument(
        "--bottom_right_align",
        action="store_true",
        help="Whether to use bottom right align, under this settion, the end of q is aligned with the end of k.",
    )

    parser.add_argument(
        "--lse_calculation",
        action="store_true",
        help="Whether to calculate lse",
    )

    parser.add_argument(
        "--window_size",
        type=parse_comma_separated_ints,
        default=(-1, -1),
        help="Sliding window size (left, right) for attention masking.",
    )

    parser.add_argument(
        "--q_shape",
        type=parse_nested_comma_separated_ints,
        default=(1, 256, 8, 128),
        help="Shape of Q (B, S_q, H, D)",
    )

    parser.add_argument(
        "--k_shape",
        type=parse_nested_comma_separated_ints,
        default=(1, 256, 8, 128),
        help="Shape of K (B, S_k, H_k, D)",
    )

    parser.add_argument(
        "--scale_q",
        type=float,
        default=1.0,
        help="Scaling factors to dequantize Q",
    )

    parser.add_argument(
        "--scale_k",
        type=float,
        default=1.0,
        help="Scaling factors to dequantize K",
    )

    parser.add_argument(
        "--scale_v",
        type=float,
        default=1.0,
        help="Scaling factors to dequantize V",
    )

    parser.add_argument(
        "--inv_scale_o",
        type=float,
        default=1.0,
        help="Scaling factor to quantize O",
    )

    parser.add_argument(
        "--scale_softmax",
        type=float,
        default=0.0,
        help="Scaling factor to scale S (i.e. Q*K); if zero, defaults to 1/sqrt(D)",
    )

    parser.add_argument(
        "--tolerance", type=float, default=1e-01, help="Tolerance for validation"
    )

    parser.add_argument(
        "--warmup_iterations",
        type=int,
        default=0,
        help="Number of iterations for warmup",
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=1,
        help="Number of iterations after warmup",
    )

    parser.add_argument(
        "--skip_ref_check",
        action="store_true",
        help="Skip reference check",
    )

    parser.add_argument(
        "--use_cold_l2",
        action="store_true",
        default=False,
        help="Use circular buffer tensor sets to ensure L2 cold cache",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./fmha_aot_artifacts",
        help="Output directory for AOT compiled artifacts (fmha.h and fmha.o)",
    )

    parser.add_argument(
        "--target_sm",
        type=int,
        default=None,
        help="Target SM for architecture-specific optimizations",
    )

    parser.add_argument(
        "--export_only",
        action="store_true",
        help="Compile and export only; skip reference check and benchmark",
    )

    parser.add_argument(
        "--file_name",
        type=str,
        default="fmha",
        help="Base file name for exported artifacts (e.g., fmha_d64 -> fmha_d64.h, fmha_d64.o)",
    )

    parser.add_argument(
        "--function_prefix",
        type=str,
        default="fmha",
        help="Function prefix for exported C symbols (avoids conflicts when compiling multiple variants)",
    )

    parser.add_argument(
        "--vit_mode",
        action="store_true",
        help="Compile ViT FMHA variant: packed varlen with separate Q/K/V, "
        "bidirectional (no causal mask). Produces a different ABI.",
    )

    parser.add_argument(
        "--enable_skip_correction",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable skip correction (default: on). "
        "Use --no-enable_skip_correction to disable.",
    )

    parser.add_argument(
        "--enable_ex2_emulation",
        action="store_true",
        help="Build the ex2-emulation kernel flavor: on unmasked tiles part of the "
        "softmax exp2 runs as a polynomial FFMA emulation instead of the SFU "
        "(2^x ~= ((0.077x + 0.228)x + 0.695)x + 1). FP16 d64/d128 only. Not "
        "built by default; add a build_cutedsl.py KernelVariant to ship it.",
    )

    parser.add_argument(
        "--test_ex2_emulation",
        action="store_true",
        help="Run the ex2_emulation_packed_f32x2 unit test (sweep of "
        "[-127, 0] vs np.exp2 plus the -127 underflow-to-zero boundary) "
        "and exit.",
    )

    parser.add_argument(
        "--paged_kv",
        action="store_true",
        help="Compile LLM FMHA variant that reads paged KV cache directly. "
        "Requires tokens_per_page == K tile width (128).",
    )

    parser.add_argument(
        "--packed_q",
        action="store_true",
        help="Run or export the packed-Q causal paged ABI: Q/O are [T,H,D] and "
        "the runtime provides cu_q_seqlens and max_seqlen_q.",
    )

    parser.add_argument(
        "--packed_q_seqlens",
        type=parse_comma_separated_ints,
        default=None,
        help="Comma-separated per-request Q lengths for --packed_q runtime testing.",
    )

    parser.add_argument(
        "--packed_kv_seqlens",
        type=parse_comma_separated_ints,
        default=None,
        help="Comma-separated per-request KV lengths for --packed_q runtime testing.",
    )

    parser.add_argument(
        "--bidirectional",
        action="store_true",
        help="Compile the FP16 D512 paged BIDIRECTIONAL mask ABI with "
        "per-row inclusive blockBegin/blockEnd tensors. Each interval is "
        "unioned with the base causal/sliding mask.",
    )

    parser.add_argument(
        "--load_qkv",
        type=str,
        default=None,
        help="Replay captured real Q/K/V activations from an npz "
        "(keys q: (B,Hq,S,D), k/v: (B,Hkv,S,D), fp16) instead of synthetic "
        "randint data. Required for meaningful skip-softmax sparsity/perf "
        "measurements.",
    )

    parser.add_argument(
        "--report_skip_stats",
        action="store_true",
        help="After the perf compile, build one extra variant with the "
        "skip/total tile-vote counters wired in, launch it once on the "
        "accuracy-path data (real when --load_qkv), and print "
        "'[skip_stats] skipped=N total=M rate=R'. Requires "
        "--skip_softmax_threshold; non-paged LLM path only.",
    )

    parser.add_argument(
        "--prefill_test_rounds",
        type=int,
        default=3,
        help="Rounds for the LLM multi-round prefill accuracy test. 1 = "
        "single-shot (past_kv=0, matches the perf benchmark scenario); "
        ">=2 grows the KV cache across rounds (calibrate lambda per a/L).",
    )

    parser.add_argument(
        "--skip_softmax_threshold",
        type=float,
        default=None,
        help="Enable skip-softmax (BLASST). lambda in (0,1); the kernel skips "
        "a KV block when exp(scale*(block_max - running_max)) < lambda, and "
        "the gated feature package (per-warp vote, P*V skip) activates "
        "with it. None/unset = dense only, bit-identical. Set, the LLM "
        "export holds BOTH the dense and the skip kernel behind one host "
        "entry that dispatches on the runtime scale table's length. "
        "The VALUE only drives the local self-test: the compiled/exported "
        "kernel takes log2(lambda) as a runtime argument, so deployment sets "
        "lambda per request (scale_factor / context_length).",
    )
    parser.add_argument(
        "--skip_softmax_dense_dispatch",
        action="store_true",
        help="With --skip_softmax_threshold: bind a length-0 scale table so the "
        "self-test / benchmark exercises the dual module's DENSE kernel "
        "(the runtime's guard-bin dispatch path).",
    )

    parser.add_argument(
        "--kv_stage",
        type=int,
        default=None,
        help="Override K/V pipeline depth (default: 4 for FP8, 3 for FP16). "
        "kv_stage=1 deadlocks — use 2 or higher.",
    )

    parser.add_argument(
        "--q_stage",
        type=int,
        default=None,
        help="Override Q pipeline depth (default: 2).",
    )

    parser.add_argument(
        "--vit_ramp_k",
        action="store_true",
        help="ViT test data: K grows along the sequence so the row max moves on "
        "most KV tiles and the rescale path is exercised; combine with "
        "--no-enable_skip_correction.",
    )

    args = parser.parse_args()

    if not args.export_only and cp.cuda.runtime.getDeviceCount() == 0:
        raise RuntimeError("GPU is required to run this example!")

    if args.test_ex2_emulation:
        run_ex2_emulation_unit_test()
        sys.exit(0)

    if len(args.q_shape) != 4:
        parser.error("--q_shape must contain exactly 4 values")

    if len(args.k_shape) != 4:
        parser.error("--k_shape must contain exactly 4 values")

    if len(args.mma_tiler_mn) != 2:
        parser.error("--mma_tiler_mn must contain exactly 2 values")

    if args.vit_mode:
        assert args.k_shape == args.q_shape, (
            f"vit_mode requires k_shape == q_shape; got k_shape={args.k_shape}, q_shape={args.q_shape}"
        )
        assert not args.is_causal, "vit_mode is bidirectional; --is_causal must not be set"
        assert args.window_size == (-1, -1), (
            f"vit_mode does not support sliding window; got --window_size={args.window_size}"
        )

    latency = run(
        args.q_shape,
        args.k_shape,
        args.in_dtype,
        args.out_dtype,
        args.qk_acc_dtype,
        args.pv_acc_dtype,
        args.mma_tiler_mn,
        args.is_persistent,
        args.is_causal,
        args.bottom_right_align,
        args.lse_calculation,
        args.window_size,
        args.scale_q,
        args.scale_k,
        args.scale_v,
        args.inv_scale_o,
        args.scale_softmax,
        args.tolerance,
        args.warmup_iterations,
        args.iterations,
        args.skip_ref_check,
        args.use_cold_l2,
        output_dir=args.output_dir,
        export_only=args.export_only,
        file_name=args.file_name,
        function_prefix=args.function_prefix,
        vit_mode=args.vit_mode,
        enable_skip_correction=args.enable_skip_correction,
        enable_ex2_emulation=args.enable_ex2_emulation,
        paged_kv=args.paged_kv,
        packed_q=args.packed_q,
        packed_q_seqlens=args.packed_q_seqlens,
        packed_kv_seqlens=args.packed_kv_seqlens,
        bidirectional=args.bidirectional,
        skip_softmax_threshold=args.skip_softmax_threshold,
        skip_softmax_dense_dispatch=args.skip_softmax_dense_dispatch,
        load_qkv=args.load_qkv,
        prefill_test_rounds=args.prefill_test_rounds,
        kv_stage=args.kv_stage,
        q_stage=args.q_stage,
        report_skip_stats=args.report_skip_stats,
        vit_ramp_k=args.vit_ramp_k,
    )

    if latency is not None:
        print(f"Latency: {latency:.4f} us")
