<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Blackwell NVFP4 MoE CuTe DSL kernels

This directory contains the split FC1/FC2 backend used by
[`Nvfp4MoePlugin`](../../cpp/plugins/nvfp4MoePlugin/) on SM100, SM101,
SM103, and SM110. The `sm110` symbol prefix is retained for compatibility.
The separate SM120/SM121 backend lives in
[`nvfp4_fused_moe_cutedsl`](../nvfp4_fused_moe_cutedsl/).

Pipeline produced by the AOT pack:

1. **FC1 (gather grouped GEMM + activation + FP4 requant)** — gathers routed
   tokens by expert, runs the FP4 blockscaled grouped GEMM, applies SwiGLU /
   ReLU² / GeGLU, and requantizes the intermediate activation back to NVFP4 (packed
   FP4 bytes + FP8-E4M3 scale-factor blocks).
2. **FC2 (grouped GEMM + routed partials)** — applies the expert and router
   scales and stores each FP16 contribution in its unique `[T, topK, H]` slot.
3. **Ordered reduction** — sums slots in ascending top-k order, with FP32
   accumulation and one final FP16 conversion by default. The runner also
   exposes ordered FP16 accumulation and the atomic FP16 baseline for comparison.
   Both ordered modes retain the per-route FP16 rounding from FC2.

The reduction runs on the same CUDA stream after FC2. It adds no host or
whole-device synchronization. Its scratch space adds approximately
`2 * T * topK * H` bytes. Rebuild TensorRT engines after this workspace change;
plans without the current serialized workspace-layout version are rejected.

## Kernel variants

The `nvfp4_moe` group exports five FC1 variants: ReLU² and SwiGLU with N-tiles
128 and 256, and GeGLU with N-tile 128. It exports four FC2 variants:

| Variant suffix (prefix `nvfp4_moe_sm110_fc2_`) | Output | N-tile |
|---|---|---|
| `n128_fp16` | Atomic sum `[T, H]` | 128 |
| `n256_fp16` | Atomic sum `[T, H]` | 256 |
| `n128_partials_fp16` | Unique routed slots `[T, topK, H]` | 128 |
| `n256_partials_fp16` | Unique routed slots `[T, topK, H]` | 256 |

The production runner dispatches N-tile 128. Separate symbols prevent linking
an atomic-output artifact against a routed-partial output contract.

## Tensor Contract

The runner accepts `num_experts` in `{128, 256, 512}` and `1 <= top_k <= 32`.
Hidden size and intermediate size are runtime dimensions. Input and output
activations are FP16.

- FC1 weights: `[E, N1, H / 2]` (N1 = `2 * I` for SwiGLU/GeGLU, `I` for ReLU²)
- FC1 scales:  `[E, ceil(N1 / 128), ceil((H / 16) / 4), 32, 4, 4]`
- FC2 weights: `[E, H, I / 2]`
- FC2 scales:  `[E, ceil(H / 128), ceil((I / 16) / 4), 32, 4, 4]`
- Grouped MoE metadata: tile-to-expert, tile limits, permuted-to-expanded row mapping
- Output: FP16 `[T, H]`

Alignment rules enforced by the SM110 runner: `H % 128 == 0`, `I % 64 == 0`,
`FC1_N % 128 == 0`.

## Artifact Development

If you modify this kernel or its registry entries, manually regenerate the
`nvfp4_moe` group before running CMake. Otherwise, CMake uses the matching
prebuilt tarball by default. Follow the shared
[CuTe DSL kernel development workflow](../README.md#cute-dsl-kernel-development-workflow)
for the supported Docker and local-venv commands, dependency versions,
cross-compilation, artifact layout, and CMake configuration.

CMake auto-defines `CUTE_DSL_NVFP4_MOE_ENABLED`; the plugin uses this backend
on SM100/101/103/110. CMake rejects an older artifact without routed-partial FC2.

## Standalone Kernel Compilation

To compile a single variant manually (debugging / iteration):

```bash
cd kernelSrcs

# FC1: ReLU², N-tile = 128
python nvfp4_moe_cutedsl/export_fc1_kernel.py \
  --activation relu2 --mma_tiler_n 128 \
  --dummy-experts 128 --dummy-top-k 8 \
  --output_dir ./out \
  --file_name nvfp4_moe_sm110_fc1_relu2_n128 \
  --function_prefix nvfp4_moe_sm110_fc1_relu2_n128 \
  --export_only

# FC1: SwiGLU, N-tile = 128
python nvfp4_moe_cutedsl/export_fc1_kernel.py \
  --activation swiglu --mma_tiler_n 128 \
  --dummy-experts 128 --dummy-top-k 8 \
  --output_dir ./out \
  --file_name nvfp4_moe_sm110_fc1_swiglu_n128 \
  --function_prefix nvfp4_moe_sm110_fc1_swiglu_n128 \
  --export_only

# FC2: N-tile = 128, FP16 output
python nvfp4_moe_cutedsl/export_fc2_kernel.py \
  --mma_tiler_n 128 --output_dtype fp16 \
  --dummy-experts 128 --dummy-top-k 8 \
  --output_dir ./out \
  --file_name nvfp4_moe_sm110_fc2_n128_fp16 \
  --function_prefix nvfp4_moe_sm110_fc2_n128_fp16 \
  --export_only
```

Add `--store-routed-partials` and use the corresponding `*_partials_fp16`
symbol when exporting the ordered path.

`--activation` accepts `relu2`, `swiglu`, and `geglu`; `--mma_tiler_n` accepts `128` and
`256`; FC2's `--output_dtype` accepts `bf16` and `fp16` (the AOT pack only
ships `fp16`).

## Python Kernel-Class Usage

The two AOT export scripts in
[Standalone Kernel Compilation](#standalone-kernel-compilation) wrap the
underlying CuTe DSL kernel classes. When iterating on a single variant (e.g. adding a new activation,
debugging a TMEM layout), it is often easier to instantiate the class directly
in Python instead of going through `export_fc{1,2}_kernel.py`. The snippets
below match the `Example:` blocks in the kernel module docstrings.

### FC1 — gather grouped GEMM + activation + FP4 requant

`BlockScaledContiguousGatherGroupedGemmKernel` lives in
[`blockscaled_contiguous_gather_grouped_gemm_act_fusion.py`](blockscaled_contiguous_gather_grouped_gemm_act_fusion.py).
`use_2cta_instrs` is inferred from `mma_tiler_mn[0]` (`True` when M=256, `False`
when M=128):

```python
from blockscaled_contiguous_gather_grouped_gemm_act_fusion import (
    BlockScaledContiguousGatherGroupedGemmKernel,
)

gemm = BlockScaledContiguousGatherGroupedGemmKernel(
    sf_vec_size=16,
    mma_tiler_mn=(256, 128),  # use_2cta_instrs=True since M=256
    cluster_shape_mn=(2, 1),
    vectorized_f32=True,
)
gemm(
    a=a_tensor,
    b=b_tensor,
    c=c_tensor,
    sfa=sfa_tensor,
    sfb=sfb_tensor,
    sfc_tensor=None,
    input_global_scale_tensor=input_global_scale_tensor,
    down_input_scale_tensor=None,
    tile_idx_to_expert_idx=tile_idx_to_expert_idx,
    tile_idx_to_mn_limit=tile_idx_to_mn_limit,
    token_id_mapping_tensor=token_id_mapping_tensor,
    num_non_exiting_tiles=num_non_exiting_tiles,
    alpha=alpha,
    max_active_clusters=max_active_clusters,
    enable_pdl=1,
    stream=stream,
)
```

### FC2 — grouped GEMM + router-scale finalize / scatter

`Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel` lives in
[`blockscaled_contiguous_grouped_gemm_finalize_fusion.py`](blockscaled_contiguous_grouped_gemm_finalize_fusion.py):

```python
from blockscaled_contiguous_grouped_gemm_finalize_fusion import (
    Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel,
)

gemm = Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel(
    sf_vec_size=16, mma_tiler_mn=(256, 128), cluster_shape_mn=(2, 1),
)
gemm(
    a_tensor, b_tensor, sfa_tensor, sfb_tensor, out_tensor,
    max_active_clusters, 1, stream,
)
```

Both classes enforce the constraints listed in their docstrings — MMA tiler M
∈ {128, 256}, MMA tiler N ∈ {64, 128, 192, 256}, cluster shape M/N positive
powers of two with total cluster size ≤ 16 (and ≤ 4 for scale-factor
multicasts). The SM110 AOT pack only ships `m_tile_size = 128` (1-CTA, see
[Important Notes](#important-notes)); FC1 and FC2 vary along the N tile via
`mma_tiler_mn = (128, 128)` and `(128, 256)` (see
[Kernel Variants](#kernel-variants)). The docstring examples above show
`(256, 128)` purely to illustrate the 2-CTA `use_2cta_instrs` path and are
**not** the configuration shipped by [`build_cutedsl.py`](../build_cutedsl.py)
for SM110.

## Important Notes

- **Alpha scaling.** FC1 applies per-expert `alpha = input_gsf * weight_gsf`
  inside the kernel epilogue, before the fused activation. Alpha is a `[E]`
  FP32 tensor on the plugin's input slot.
- **SwiGLU weight interleave.** SwiGLU FC1 weights must be laid out as 64-row
  interleaved `(up, gate)` chunks along the N axis (`moe_inter_size = 2 * I`).
  Plain `[up..., gate...]` concatenation produces wrong results silently.
  See `repack_nvfp4_gated_moe_experts` in
  [`tensorrt_edgellm/checkpoint/repacking.py`](../../tensorrt_edgellm/checkpoint/repacking.py).
- **PDL.** FC1 and FC2 carry matching device wait/trigger instructions and a
  runtime launch-policy argument. PDL is enabled by default on supported SM90+
  toolchains; set `EDGELLM_ENABLE_PDL=0` before starting the runtime for an
  explicit legacy-launch A/B path. The output memset runs before setup so it
  does not interrupt the direct FC1-to-FC2 dependency.
- **Tile size.** Only `m_tile_size = 128` (1-CTA) is supported.

## Validation

The SM110 NVFP4 MoE contract is validated by the
[`CuteDslNvfp4MoeSm110Test`](../../unittests/cpp/kernels/moe/nvfp4MoeCuteDslSm110Tests.cu)
smoke and accuracy tests.

## File Map

| File | Description |
|---|---|
| `blockscaled_contiguous_gather_grouped_gemm_act_fusion.py` | FC1 kernel: gather grouped GEMM + activation + FP4 requant |
| `blockscaled_contiguous_grouped_gemm_finalize_fusion.py`   | FC2 kernel: grouped GEMM + router-scale finalize / scatter |
| `export_fc1_kernel.py` | FC1 AOT export script (invoked by `build_cutedsl.py`) |
| `export_fc2_kernel.py` | FC2 AOT export script (invoked by `build_cutedsl.py`) |
| `export_common.py`     | Shared AOT export helpers (dummy pointers, SF buffer sizing) |
| `custom_pipeline.py`   | SM110 CuTe DSL pipeline helper |
| `cute_utils.py`        | CuTe DSL utility helpers (PTX helpers, grid dependency control, etc.) |
| `moe_compat.py`        | Compatibility helpers for the split SM110 path |
