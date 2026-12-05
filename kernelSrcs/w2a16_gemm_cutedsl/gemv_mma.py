# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small-M (M <= 8) IQ2_XXS GEMM for Thor SM110 built on warp-level tensor-core MMA.

Streaming skeleton of the compact GEMV (each thread streams the packed records of its own weight columns and
decodes every weight exactly once with the pair-selector decode), with the multiply-accumulate done by
mma.sync.m16n8k16 (BF16 in, FP32 accumulate) instead of per-row FFMAs, so the cost per weight is independent
of M up to 8:

* A operand (16 x 16, row-major) = decoded weights: lane (g = lane / 4, q = lane % 4) supplies columns
  n0 = tile + 16 * warp + g and n1 = n0 + 8, two BF16 pairs each per MMA, straight from the decoder.
* B operand (16 x 8, col-major) = activations: lane supplies activation row g at exactly the K positions of
  its own weight pairs (ld.shared.v4 of the staged slice). Rows beyond M are not staged; their D columns are
  discarded.
* The 16 K positions of one MMA are a permutation of natural K (each lane of a quad contributes 4 consecutive
  K of its own 32-K record group; lane q streams groups 8j + 2q and 8j + 2q + 1, one 128-bit load per column);
  A and B use the same permutation, so the dot product is exact.
* Activation chunks are stored with a 16-byte XOR swizzle (sub ^ ((group >> 1) & 3)) and a row stride of
  64 mod 128 bytes: every quarter-warp ld.shared.v4 is bank-conflict free.
* Four accumulator chains hide the dependent MMA latency without register pressure.
* The lookup operand is the 2 KB pair-selector table (256 entries x 8 bytes, the table the compact GEMV builds
  in its prologue from the BF16 magnitude grid); the host converts it once at model load.
* Split-K over `slices` CTAs: cluster_reduce=True forms a cluster of `slices` CTAs and CTA rank 0 sums the
  partial fragments through DSMEM and writes BF16 (no scratch); otherwise FP32 partials go to scratch
  ([slices][m][n]) and the compact GEMV's reduce kernel sums them.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from w2a16_gemm_cutedsl import umma_intrinsics as ops
from w2a16_gemm_cutedsl.intrinsics import get_ptr_as_int64, shared_ptr_to_u32
from w2a16_gemm_cutedsl.gemv_compact import decode_eight

MMA = ('mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 '
       '{$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};')
PALETTE = '''{ .reg .b16 dh; .reg .b32 bits,pal0,pal1; .reg .f32 s,f,p25,p43;
                      cvt.u16.u32 dh,$2; cvt.f32.f16 s,dh; shr.u32 bits,$3,28; mad.lo.u32 bits,bits,2,1;
                      cvt.rn.f32.u32 f,bits; mul.f32 s,s,f; mul.f32 p25,s,0f40480000; mul.f32 p43,s,0f40ac0000;
                      cvt.rn.bf16x2.f32 pal0,p25,s; cvt.rn.bf16x2.f32 pal1,p43,p43;
                      mov.b32 $0,pal0; mov.b32 $1,pal1; }'''


class IQ2XSMmaSmallM:
    """M <= 8 IQ2_XXS GEMM; the runner selects only the exact compiled K."""

    CHAINS = 4
    ROWS = 8
    LUT_BYTES = 2048

    def __init__(self, warps=8, slices=8, max_k=6144, cluster_reduce=False):
        assert warps in (4, 8) and slices in (1, 2, 4, 8)
        groups = max_k // 32
        assert groups % (slices * 8) == 0, 'each slice must hold a multiple of 8 record groups'
        assert not cluster_reduce or slices in (2, 4), 'cluster reduction uses cluster sizes 2 or 4'
        self.warps = warps
        self.threads = 32 * warps
        self.columns = 16 * warps
        self.slices = slices
        self.max_k = max_k
        self.cluster_reduce = cluster_reduce
        self.span = groups // slices
        self.steps = self.span // 8
        self.stride = self.span * 64 + 64
        self.activation_offset = self.LUT_BYTES
        self.reduce_offset = self.activation_offset + self.ROWS * self.stride
        self.shared_bytes = self.reduce_offset + (self.threads * 16 if cluster_reduce else 0)

    @cute.jit
    def __call__(self, x: cute.Pointer, q: cute.Pointer, base: cute.Pointer,
                 lut: cute.Pointer, y: cute.Pointer, scratch: cute.Pointer,
                 m: Int32, n_tiles: Int32, k_blocks: Int32,
                 stream: cuda.CUstream):
        n = n_tiles * 128
        kernel = self.kernel(x, cute.recast_ptr(q, dtype=Uint32),
                             cute.recast_ptr(base, dtype=cutlass.Uint16),
                             cute.recast_ptr(lut, dtype=Uint32), y, scratch, m,
                             n, self.max_k)
        if cutlass.const_expr(self.cluster_reduce):
            kernel.launch(grid=(n // self.columns, self.slices, 1), block=(self.threads, 1, 1),
                          cluster=(1, self.slices, 1), stream=stream)
        else:
            kernel.launch(grid=(n // self.columns, self.slices, 1), block=(self.threads, 1, 1), stream=stream)
            self.reduce(scratch, y, Int64(m) * n).launch(grid=((Int64(m) * n + 255) // 256, 1, 1),
                                                        block=(256, 1, 1),
                                                        stream=stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, q: cute.Pointer, base: cute.Pointer,
               lut_ptr: cute.Pointer, y: cute.Pointer, scratch: cute.Pointer,
               m: Int32, n: Int32, k: cutlass.Constexpr):
        x_tensor = cute.make_tensor(x, cute.make_layout(Int64(m) * k))
        q_tensor = cute.make_tensor(q, cute.make_layout(Int64(n) * k // 16))
        lut_tensor = cute.make_tensor(lut_ptr, cute.make_layout(self.LUT_BYTES // 4))
        tid = Int32(cute.arch.thread_idx()[0])
        bx, split, _ = cute.arch.block_idx()
        warp = tid // 32
        lane = tid % 32
        g = lane // 4
        qd = lane % 4
        n0 = Int32(bx) * self.columns + warp * 16 + g
        n1 = n0 + 8
        allocator = cutlass.utils.SmemAllocator()
        storage = allocator.allocate_tensor(Uint32,
                                            cute.make_layout((self.shared_bytes + 3) // 4),
                                            byte_alignment=16)
        shared = Uint32(shared_ptr_to_u32(storage.iterator))
        activation = shared + self.activation_offset
        # Pair-selector table: 128 x 16 bytes copied by the first 128 threads.
        if tid < 128:
            ops.ptx('cp.async.cg.shared.global [$0],[$1],16;', 'r,l',
                    (shared + tid * 16, get_ptr_as_int64(lut_tensor, Int64(tid) * 4)))
        begin = self.span * Int32(split)
        # Stage this K slice of every existing activation row, 16-byte chunks XOR-swizzled by group.
        for r in cutlass.range_constexpr(self.ROWS):
            if r < m:
                for fragment in cutlass.range(tid, self.span * 4, self.threads):
                    group = fragment // 4
                    sub = fragment % 4
                    dst = activation + r * self.stride + group * 64 + ((sub ^ ((group >> 1) & 3)) * 16)
                    ops.ptx('cp.async.cg.shared.global [$0],[$1],16;', 'r,l',
                            (dst, get_ptr_as_int64(x_tensor, Int64(r) * k + Int64(begin + group) * 32 + sub * 8)))
        ops.ptx('cp.async.commit_group; cp.async.wait_group 0;', '')
        cute.arch.sync_threads()
        acc = cute.make_rmem_tensor((self.CHAINS, 4), Float32)
        acc.fill(Float32(0))
        # Loop-invariant parts of the record / scale addressing (grp % 8 == 2*qd because begin and 8*j are multiples of 8).
        col_base0 = (n0 // 128) * (k // 256) * 2048 + (n0 % 128) * 16 + qd * 4
        blk0 = begin // 8
        swz = [Int32((s ^ qd) * 16) for s in range(4)]
        for j in cutlass.range(0, self.steps, 1, unroll=self.steps):
            rel = j * 8 + qd * 2               # this lane's first (even) group within the slice
            blk = blk0 + j                     # 256-K quantization block (same for both groups)
            off0 = col_base0 + blk * 2048
            off1 = off0 + 8 * 16               # n1 = n0 + 8 within the same 128-column tile
            rec0 = ops.ptx('ld.global.v4.u32 {$0,$1,$2,$3},[$4];', '=r,=r,=r,=r,l',
                           (get_ptr_as_int64(q_tensor, Int64(off0)), ), ('u32', ) * 4)
            rec1 = ops.ptx('ld.global.v4.u32 {$0,$1,$2,$3},[$4];', '=r,=r,=r,=r,l',
                           (get_ptr_as_int64(q_tensor, Int64(off1)), ), ('u32', ) * 4)
            scale0 = Uint32(base[Int64(blk) * n + n0])
            scale1 = Uint32(base[Int64(blk) * n + n1])
            hmma_index = 0
            for e in cutlass.range_constexpr(2):
                grids0 = rec0[2 * e]
                ctrl0 = rec0[2 * e + 1]
                grids1 = rec1[2 * e]
                ctrl1 = rec1[2 * e + 1]
                low0, high0 = ops.ptx(PALETTE, '=&r,=&r,r,r', (scale0, ctrl0), ('u32', 'u32'))
                low1, high1 = ops.ptx(PALETTE, '=&r,=&r,r,r', (scale1, ctrl1), ('u32', 'u32'))
                for sub in cutlass.range_constexpr(4):
                    w0 = decode_eight(grids0, ctrl0, low0, high0, shared, sub, True)
                    w1 = decode_eight(grids1, ctrl1, low1, high1, shared, sub, True)
                    xoff = activation + g * self.stride + (rel + e) * 64 + swz[sub]
                    xv = ops.ptx('ld.shared.v4.u32 {$0,$1,$2,$3},[$4];', '=r,=r,=r,=r,r', (xoff, ), ('u32', ) * 4)
                    for p in cutlass.range_constexpr(2):
                        chain = hmma_index % self.CHAINS
                        hmma_index += 1
                        d = ops.ptx(MMA, '=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f',
                                    (w0[2 * p], w1[2 * p], w0[2 * p + 1], w1[2 * p + 1],
                                     xv[2 * p], xv[2 * p + 1],
                                     acc[chain, 0], acc[chain, 1], acc[chain, 2], acc[chain, 3]),
                                    ('f32', ) * 4)
                        acc[chain, 0] = d[0]
                        acc[chain, 1] = d[1]
                        acc[chain, 2] = d[2]
                        acc[chain, 3] = d[3]
        # Fold the chains. D fragment: rows (g, g+8) = (n0, n1); columns (2q, 2q+1) = activation rows.
        part = cute.make_rmem_tensor((4, ), Float32)
        for c in cutlass.range_constexpr(4):
            total = acc[0, c]
            for ch in cutlass.range_constexpr(1, self.CHAINS):
                total = total + acc[ch, c]
            part[c] = total
        m0 = qd * 2
        if cutlass.const_expr(self.cluster_reduce):
            red = shared + self.reduce_offset + tid * 16
            ops.ptx('st.shared.v4.f32 [$0],{$1,$2,$3,$4};', 'r,f,f,f,f', (red, part[0], part[1], part[2], part[3]))
            ops.ptx('barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;', '')
            rank = ops.ptx('mov.u32 $0, %cluster_ctarank;', '=r', (), ('u32', ))
            if rank == 0:
                for s in cutlass.range_constexpr(1, self.slices):
                    peer = ops.ptx('mapa.shared::cluster.u32 $0, $1, $2;', '=r,r,r', (red, Uint32(s)), ('u32', ))
                    v = ops.ptx('ld.shared::cluster.v4.f32 {$0,$1,$2,$3},[$4];', '=f,=f,=f,=f,r', (peer, ), ('f32', ) * 4)
                    part[0] = part[0] + v[0]
                    part[1] = part[1] + v[1]
                    part[2] = part[2] + v[2]
                    part[3] = part[3] + v[3]
                if m0 < m:
                    y[Int64(m0) * n + n0] = cutlass.BFloat16(part[0])
                    y[Int64(m0) * n + n1] = cutlass.BFloat16(part[2])
                if m0 + 1 < m:
                    y[Int64(m0 + 1) * n + n0] = cutlass.BFloat16(part[1])
                    y[Int64(m0 + 1) * n + n1] = cutlass.BFloat16(part[3])
            # Keep every CTA's shared memory alive until rank 0 has finished reading it.
            ops.ptx('barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;', '')
        else:
            if m0 < m:
                scratch[Int64(split) * m * n + Int64(m0) * n + n0] = part[0]
                scratch[Int64(split) * m * n + Int64(m0) * n + n1] = part[2]
            if m0 + 1 < m:
                scratch[Int64(split) * m * n + Int64(m0 + 1) * n + n0] = part[1]
                scratch[Int64(split) * m * n + Int64(m0 + 1) * n + n1] = part[3]

    @cute.kernel
    def reduce(self, partials: cute.Pointer, output: cute.Pointer, size: Int64):
        offset = Int64(cute.arch.block_idx()[0]) * 256 + cute.arch.thread_idx()[0]
        if offset < size:
            value = Float32(0)
            for part in cutlass.range_constexpr(self.slices):
                value += partials[Int64(part) * size + offset]
            output[offset] = cutlass.BFloat16(value)
