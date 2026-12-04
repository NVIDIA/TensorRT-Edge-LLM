<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Thor and Blackwell GeForce W2A16 dense GEMM

This kernel/runner supports the Blackwell family (Thor SM110, B200 SM100, GB300 SM103;
CUDA 13; measured and tuned on Thor) and Blackwell GeForce/GB10 (SM120/SM121).
It computes
`Y[M,N] = A[M,K] @ dequant(W[N,K]).T` with BF16 activations/output and FP32
accumulation. Outside the small-M path below, reconstructed weights round once to BF16
before contraction.

The compute path comes from b12x commit
[`2cc7f66aaef76a9c7cbb660a1efb865cf3f26c88`](https://github.com/local-inference-lab/b12x/tree/2cc7f66aaef76a9c7cbb660a1efb865cf3f26c88).
The standalone source requires CuTeDSL 4.8.0 and CUDA 13; it does not import b12x.
The BF16 Tensor Core engine retains its BSD-3-Clause license. The other ported
helpers retain Apache-2.0 attribution, and the pair-selector table (`w2a16SelectorTable.cu`)
encodes the GGML magnitude grid, whose MIT notice is below.

## Prepare weights

[prepare.py](prepare.py) accepts contiguous uint8 raw blocks `[N,K/256,66]`
on CPU or CUDA. It returns owned, compact storage:

- Payload bytes `[N/B,K/256,B,64]`, where `B=128` when `N%128=0`, otherwise `B=8`.
- FP16 base bytes `[K/256,N,2]`, without padding.
- `make_lookup_table(device)` separately creates a 4096-byte BF16 magnitude table from the grid in
  [`cutedsl_utils/iq2_xxs.py`](../cutedsl_utils/iq2_xxs.py).

Packed weights retain exactly 66 bytes per 256 weights. Packing validates finite
FP16 bases and must finish before inference/capture. Payload/base planes and the
lookup table must remain alive and unchanged while execution uses them.

## Dispatch and runner contract

The shape contract is `1 <= M <= 65536`, positive `K%256=0` and positive `N%8=0` on every supported
device; the runner also limits `N <= 65535*64` to respect CUDA's grid.z limit. M, N, and K are
runtime arguments. Two kernel families: the Blackwell family (SM100 B200, SM103 GB300, SM110 Thor;
CUDA 13 artifacts) gets the 47 tcgen05 transposed-UMMA, cooperative, TMA, GEMV and `mma.sync`
variants and the Thor-measured dispatch; GeForce/GB10 (SM120/121) gets the 20 portable warp-MMA
variants and the portable policy. An artifact may carry one SM or several (`build_cutedsl.py
--gpu_arch sm_100,sm_110` generates a host-side dispatcher); CMake defines
`CUTE_DSL_W2A16_GEMM_BLACKWELL` and/or `CUTE_DSL_W2A16_GEMM_BLACKWELL_GEFORCE` from the artifact
metadata and the runner admits the devices of those families (the artifact must hold the running
SM's object). Four M=1 variants and the two `mma.sync` variants specialize K for the measured
primary and small-K shapes; the remaining variants retain runtime dimensions.

Dispatch is written per family (`selectBlackwell`, `selectPortable` in the runner). For the
Blackwell family every measured (N, K) projection family is an explicit list of M ranges with the
kernel of each range: the range bounds sit at powers of two and, from M=128 up, at 1.5x each power
of two (one split per octave); a range's kernel is the route with the lowest geometric-mean time
over the validated shapes of that range among the routes that stay within 5% of the previous
per-shape choice at every shape (else the route with the smallest worst case), every candidate
timed against that choice at every shape (paired CUDA-graph samples on Thor); the last range
extends to M=65536. The measured families are N/K=4096/6144 and 6144/4096 (M 1 through 65536) and
2432/1024, 2560/768, 2560/1024, 2688/1280, 2432/4096, 2560/3840 and 2560/4096.
M<=8 runs the CUDA kernel in
[w2a16SmallMGemm.cu](../../cpp/kernels/gemm/w2a16_cutedsl/w2a16SmallMGemm.cu) on every device and
shape (same packed weights, no workspace: each 32-weight sub-block is contracted on unscaled signed
magnitudes with BF16 `mma.sync` and its FP32 partial is then multiplied by the sub-block scale, so
this path does not round reconstructed weights to BF16), except where a Thor route measured faster
against it: the `mma.sync` route for M<=8 at N/K=4096/6144 and 6144/4096 (1.4 to 1.7x) and the
small-K GEMVs for M=1 at 2432/1024, 2560/768, 2560/1024 and 2688/1280 (1.2 to 1.6x). The CUDA
kernel's BF16 `mma.sync` wrapper and sign reconstruction live in
[`iq2XxsDecode.cuh`](../../cpp/kernels/common/iq2XxsDecode.cuh), shared with the
small-M MoE kernel.
Blackwell-family `N%128=0` shapes outside the measured families use the generic policy: transposed
UMMA row tiles 16/32/64 with split-K 4 (8 for deep K), a 128-row tile to M=128, then 128/192/256-row
tiles by measured tile cost and double-buffered 384/512-row tiles for M<=2048 and K>=4096.
`N%128!=0` shapes and the GeForce/GB10 family use the portable policy with the running device's SM
count: 16-row tiles with split-K 2/4/8 when the grid does not fill the device, 64-row tiles from
M=64 and 128-row tiles from M=1024 (measured on SM120 for the Bolt shared-expert shapes). Shapes
below the measured families (K<768 or N<2432) are covered by the unit tests for correctness but are
not performance-tuned.

Kernel families referenced by the dispatch:

- M=1 at N/K=2432/1024, 2560/768, 2560/1024 or 2688/1280: the
  [single-launch compact GEMV](gemv_smallk.py) with
  [vector LUT loads and record prefetch](gemv_smallk_prefetch.py) for N>=2560 or
  [paired record loads](gemv_smallk_pair.py) for N=2432.
- M 1 through 8 at N/K=4096/6144 or 6144/4096: the warp-level
  [`mma.sync` tensor-core kernel](gemv_mma.py) on the compact-GEMV record stream; the kernel takes
  the 2 KB pair-selector table, a device constant derived from the IQ2_XXS magnitude grid
  (`w2a16SelectorTable.cu`).
- M 9 through 128 on the two primary projections: [TMA-staged small tiles](umma_tma.py) with 32, 64
  or 128 rows and split-K up to 8; two shared-memory stages overlap activation loads and compact
  weight decoding. The small-K families use the transposed UMMA tiles with 16/32/64 rows and
  split-K 4 in this range.
- Larger M: the [cooperative UMMA kernel](umma_cooperative.py). Two CTAs share each UMMA operation
  and four-CTA configurations multicast activation tiles between two CTA pairs. The 18 configurations
  the dispatch names specialize tile height (64 to 512 rows), K=64/128 pipeline stages, prefetch
  slots, compact-record and selector-table layouts, warp arrivals and TMEM load geometry. 256-row
  configurations with K=64 stages pad the N grid to a complete cluster: padded CTAs read the last
  valid weight group and join every cluster barrier but do not store. On substantial M tails UMMA
  rounds its final instruction width to 16 useful rows instead of computing a full padded tile. Two
  [normal-layout](umma_normal.py) variants serve the M 513-768 and 1537-2048 ranges of N/K=6144/4096.
- Split-K selects 1, 2, 4 or 8 partitions using upstream's grid-wave cost and a minimum
  K-per-partition of 512. FP32 partials reduce to BF16 on the same stream.

Use [CuteDslW2A16GemmRunner](../../cpp/kernels/gemm/w2a16_cutedsl/cuteDslW2A16GemmRunner.h):

1. Check `canImplement` for the shape and device.
2. Allocate the caller-owned output and `getWorkspaceSize` bytes of scratch.
   Zero workspace is valid for an unsplit call. Scratch must be 256-byte aligned.
3. Call `ensureKernelModules(params, stream)` before capture for every selected
   variant. Only dimensions are needed; preload never accesses tensor pointers.
4. Call `run` with the stream of the enqueue. An unprepared variant returns
   `cudaErrorInitializationError`; `run` never loads modules.

Input pointers must be contiguous, 16-byte aligned, and resident on the current
device, and output and scratch must not overlap the inputs or each other; these,
device ownership and allocation extents are caller preconditions. The runner
rejects only null pointers and undersized scratch. Concurrent calls need separate outputs
and scratch; calls on one stream can reuse scratch without clearing it.

## Build

From the repository root, use the existing [CuTeDSL build flow](../README.md):

```bash
python kernelSrcs/build_cutedsl.py --gpu_arch sm_121 --arch aarch64 \
  --kernels w2a16_gemm --cuda-version 13 --output_dir "$ARTIFACT_DIR"
```

The metadata-driven CMake integration supplies `CUTE_DSL_W2A16_GEMM_ENABLED`
and `cutedsl_w2a16_gemm_all.h`. Place the generated target artifact under the
normal `cpp/kernels/cuteDSLArtifact/aarch64/sm_121` location and select
`-DENABLE_CUTE_DSL=w2a16_gemm -DEMBEDDED_TARGET=gb10` when configuring CMake.

For an x86-64 SM120 GPU, generate the matching artifact instead:

```bash
python kernelSrcs/build_cutedsl.py --gpu_arch sm_120 --arch x86_64 \
  --kernels w2a16_gemm --cuda-version 13 --output_dir "$ARTIFACT_DIR"
```

Use `cpp/kernels/cuteDSLArtifact/x86_64/sm_120` and configure with
`-DENABLE_CUTE_DSL=w2a16_gemm`, `-DCUTE_DSL_ARTIFACT_TAG=sm_120`, and
`-DCMAKE_CUDA_ARCHITECTURES=120a`. Variant names retain `blackwell_geforce` for the shared upstream warp-MMA
backend, including when compiled for Thor. The Tensor Core path
uses TMA, so this backend does not support SM80/86/87/89.

For Thor, generate a separate artifact and select the matching CMake target:

```bash
python kernelSrcs/build_cutedsl.py --gpu_arch sm_110 --arch aarch64 \
  --kernels w2a16_gemm --cuda-version 13 --output_dir "$ARTIFACT_DIR"
```

Stage it under `cpp/kernels/cuteDSLArtifact/aarch64/sm_110` and configure with
`-DENABLE_CUTE_DSL=w2a16_gemm -DEMBEDDED_TARGET=jetson-thor`. CMake maps the SMs in
the artifact metadata to the two family macros; a multi-SM artifact (for example
`--gpu_arch sm_100,sm_103,sm_110`) carries one object per SM behind the generated
host-side dispatcher. The Blackwell-family kernels require CUDA 13 (Thor under
CUDA 12, sm_101, is not supported by this group). The runner accepts any SM count and M<=65536. The TensorRT
plugin and model integration on Thor require separate qualification.


## Qualification status and fixtures

The native `unitTestKernelsW2A16Gemm` target checks 318 shape cases with a Blackwell-family
artifact (the GeForce/GB10 suite omits the large-M boundary rows) against
independently decoded checkpoint references, including changed-input CUDA Graph
replay and poisoned workspace reuse: powers of two plus tail rows through M=65536
on the primary projections, the boundary and small-K/small-N families down to
N=128/K=256. Further tests reject invalid shapes and host contracts and decode random
payloads against FP64 references with the published magnitude table.
The numerical gates are relative L2 <= 0.01 and cosine >=
0.999. Provision fixtures before running; missing fixture configuration skips
numerical tests, and missing or incompatible files fail them.

The [TensorRT plugin](../../cpp/plugins/w2a16GemmPlugin/README.md) supports
serialized single-layer engines. Model
export and full-model qualification remain follow-up work. Kernel and plugin
tests do not establish model accuracy or throughput.

The [fixture generator](../../unittests/resources/gen_w2a16_gemm_fixtures.py)
requires explicit projection keys and an immutable checkpoint revision:

For the native suite, select two dense projection tensors with N/K equal to
4096/6144 and 6144/4096, in that order, from the same checkpoint shard. Set
`DOWN_PROJECTION_KEY` and `UP_PROJECTION_KEY` to those exact tensor keys, and
create a new `FIXTURE_ROOT` outside the source tree:

```bash
python unittests/resources/gen_w2a16_gemm_fixtures.py \
  --checkpoint-file "$CHECKPOINT_SHARD" --revision "$CHECKPOINT_REVISION" \
  --tensor "$DOWN_PROJECTION_KEY" --tensor "$UP_PROJECTION_KEY" \
  --rows 1 2 3 4 7 8 16 32 64 65 128 129 256 257 512 513 1024 1025 2048 2049 4096 8192 16384 32767 32768 65536 \
  --output "$FIXTURE_ROOT/fixtures-primary"

python unittests/resources/gen_w2a16_gemm_fixtures.py \
  --checkpoint-file "$CHECKPOINT_SHARD" --revision "$CHECKPOINT_REVISION" \
  --tensor "$DOWN_PROJECTION_KEY" \
  --slice 8:256 --slice 136:768 --slice 128:4096 --slice 256:6144 \
  --slice 1024:6144 --slice 136:4096 --slice 520:6144 --slice 1048:6144 \
  --slice 512:6144 --slice 1536:6144 --slice 1480:6144 \
  --slice 2560:1024 --slice 2688:1280 --slice 2432:1024 --slice 2560:768 \
  --slice 2560:3840 --slice 2560:4096 --slice 2432:4096 \
  --slice 128:256 --slice 256:512 --slice 1024:512 --slice 2304:1024 \
  --rows 1 2 3 4 8 9 16 17 32 33 64 65 128 129 256 257 512 513 1024 1025 2048 2049 8192 32768 \
  --output "$FIXTURE_ROOT/fixtures-boundary-full"

# Configure with BUILD_UNIT_TESTS=ON and the CuTeDSL options above.
cmake --build "$BUILD_DIR" --target unitTestKernelsW2A16Gemm -j 8
EDGELLM_W2A16_GEMM_FIXTURES="$FIXTURE_ROOT" \
  "$BUILD_DIR/bin/unitTests/unitTestKernelsW2A16Gemm"
```

The boundary fixtures preserve exact rows and 256-weight blocks from the first
projection. The GB10 matrix reaches all 21 default-dispatch variants; the slices
are functional coverage, not additional model projections.

Repeat `--tensor` for multiple projections in the same shard. The manifest
records exact N/K, raw payload SHA-256, and per-file SHA-256. Each file starts
with four little-endian uint32 values: magic `0x57324431`, N, K, and M.
`weights.bin` uses M=0 and stores payload, bases, and the magnitude table.
Each `m<M>.bin` stores `input0, expected0, input1, expected1` in BF16, with an
independent raw-block decoder and FP32 matrix multiplication as the oracle.
The two inputs support changed-input CUDA Graph replay validation. Synthetic
codec fixtures can exercise tooling but cannot replace real checkpoint gates.

## GGML table license

MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

The family artifact routes M <= 8 of the N4096/K6144 and N6144/K4096 projections to `gemv_mma.py` (warp-level mma.sync tensor-core kernel on the compact GEMV decode; the 2 KB pair-selector table is a device constant derived from the IQ2_XXS grid (`w2a16SelectorTable.cu`); the lookup buffer must hold the BF16 [256,8] table `prepare.make_lookup_table` writes, since the Blackwell-family kernels decode with its magnitudes only). Experiment 1379 / integration 1381; measured against the CUDA small-M kernel in experiment 1484.
