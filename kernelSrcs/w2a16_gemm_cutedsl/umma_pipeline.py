# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Double-buffered SM110 IQ2_XXS GEMM with 384/512-row weight reuse."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32, Uint64
from w2a16_gemm_cutedsl.umma_kernel import DenseUmmaKernel
from w2a16_gemm_cutedsl.intrinsics import get_ptr_as_int64, shared_ptr_to_u32
from w2a16_gemm_cutedsl import umma_intrinsics as ops


class DensePipelineUmmaKernel(DenseUmmaKernel):
    """Overlap four decode warps with one UMMA warp through two shared buffers."""

    def __init__(self, tile_m):
        super().__init__(tile_m, 1)
        self.stages = 2
        self.unroll = 8
        self.stage_bytes = self.b_offset + tile_m * 128
        self.bar_offset = self.stage_bytes * self.stages
        self.tmem_offset = self.bar_offset + self.stages * 16
        self.lut_offset = (self.tmem_offset + 4 + 15) // 16 * 16
        self.shared_bytes = (self.lut_offset + 2048 + 1023) // 1024 * 1024

    @cute.jit
    def __call__(self, x: cute.Pointer, q: cute.Pointer, base: cute.Pointer,
                 lut: cute.Pointer, y: cute.Pointer, scratch: cute.Pointer,
                 m: Int32, n_tiles: Int32, k_blocks: Int32,
                 stream: cuda.CUstream):
        n = n_tiles * self.packing
        k = k_blocks * 256
        self.kernel(x, cute.recast_ptr(q, dtype=Uint32),
                    cute.recast_ptr(base, dtype=cutlass.Uint16),
                    cute.recast_ptr(lut, dtype=cutlass.Uint16), y, m, n,
                    k).launch(grid=(n // 128,
                                    (m + self.tile_m - 1) // self.tile_m,
                                    self.slices),
                              block=(160, 1, 1),
                              preferred_smem_carveout=100,
                              stream=stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, q_ptr: cute.Pointer,
               base_ptr: cute.Pointer, lut_ptr: cute.Pointer, y: cute.Pointer,
               m: Int32, n: Int32, k: Int32):
        tid = Int32(cute.arch.thread_idx()[0])
        bx, by, bz = cute.arch.block_idx()
        first = Int32(bx) * 128
        row0 = Int32(by) * self.tile_m
        mma_rows = Int32(self.tile_m)
        allocator = cutlass.utils.SmemAllocator()
        storage = allocator.allocate_tensor(Uint32,
                                            cute.make_layout(
                                                self.shared_bytes // 4),
                                            byte_alignment=1024)
        shared = Uint32(shared_ptr_to_u32(storage.iterator))
        bar = shared + self.bar_offset
        lut = shared + self.lut_offset
        if tid < 128:
            # Preserve the caller's BF16 LUT; convert its exact three values to byte selectors.
            for index in cutlass.range_constexpr(8):
                pair = tid + index * 128
                lut_a = Uint32(lut_ptr[pair * 2])
                lut_b = Uint32(lut_ptr[pair * 2 + 1])
                lo = Uint32(0x10)
                hi = Uint32(0x10)
                if lut_a == 0x41c8: lo = Uint32(0x32)
                if lut_a == 0x422c: lo = Uint32(0x54)
                if lut_b == 0x41c8: hi = Uint32(0x32)
                if lut_b == 0x422c: hi = Uint32(0x54)
                ops.ptx(
                    '{ .reg .b16 v; cvt.u16.u32 v, $1; st.shared.b16 [$0], v; }',
                    'r,r', (lut + pair * 2, lo | (hi << 8)))
        if tid < 32:
            ops.ptx(
                'tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], $1;',
                'r,r', (shared + self.tmem_offset, Int32(self.tmem_cols)))
            ops.ptx(
                'tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;',
                '')
        if tid == 0:
            # Each slot pairs 128 producer arrivals with one UMMA completion.
            for stage in cutlass.range_constexpr(self.stages):
                ops.ptx('mbarrier.init.shared::cta.b64 [$0], 128;', 'r',
                        (bar + stage * 16, ))
                ops.ptx('mbarrier.init.shared::cta.b64 [$0], 1;', 'r',
                        (bar + stage * 16 + 8, ))
        cute.arch.sync_threads()
        tmem = ops.ptx('ld.shared.u32 $0, [$1];', '=r,r',
                       (shared + self.tmem_offset, ), ('u32', ))
        q = cute.make_tensor(q_ptr, cute.make_layout(Int64(n) * k // 16))
        bases = cute.make_tensor(base_ptr,
                                 cute.make_layout(Int64(n) * k // 256))
        inp = cute.make_tensor(x, cute.make_layout(Int64(m) * k))
        out = cute.make_tensor(y, cute.make_layout(Int64(m) * n * self.slices))
        count = k // 64 // self.slices
        start = Int32(bz) * count * 64
        if tid < 128:
            current = self.records(q, bases, first, tid, start, n, k)
            for tile in cutlass.range(count, unroll=self.unroll):
                stage = tile % self.stages
                buffer = shared + Uint32(stage) * self.stage_bytes
                if tile >= self.stages:
                    ops.ptx(
                        '{ .reg .pred p; WAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra WAIT; }',
                        'r,r',
                        (bar + stage * 16 + 8, (tile // self.stages - 1) & 1))
                next_records = cute.make_rmem_tensor(current.layout, Uint32)
                if tile + 1 < count:
                    next_records.store(
                        self.records(q, bases, first, tid,
                                     start + (tile + 1) * 64, n, k).load())
                for record in cutlass.range_constexpr(
                    (self.tile_m * 8 + 127) // 128):
                    group = tid + record * 128
                    if group < mma_rows * 8:
                        row = group // 8
                        column = group % 8 * 8
                        valid = Int32(0)
                        if row0 + row < m: valid = Int32(16)
                        dest = buffer + self.b_offset + (row * 64 +
                                                         (column ^
                                                          ((row & 7) * 8))) * 2
                        addr = get_ptr_as_int64(
                            inp,
                            Int64(row0 + row) * k + start + tile * 64 + column)
                        ops.ptx(
                            'cp.async.cg.shared.global [$0], [$1], 16, $2;',
                            'r,l,r', (dest, addr, valid))
                ops.ptx('cp.async.commit_group;', '')
                for record in cutlass.range_constexpr(2):
                    values = ops.decode_record(current[record,
                                                       0], current[record, 1],
                                               current[record, 2], lut)
                    group = tid + record * 128
                    row = group // 2
                    column = group % 2 * 32
                    for part in cutlass.range_constexpr(4):
                        dest = buffer + (row * 64 + ((column + part * 8) ^
                                                     ((row & 7) * 8))) * 2
                        ops.ptx('st.shared.v4.u32 [$0], {$1,$2,$3,$4};',
                                'r,r,r,r,r',
                                (dest, *values[part * 4:part * 4 + 4]))
                ops.ptx(
                    'cp.async.wait_group 0; fence.proxy.async.shared::cta;',
                    '')
                ops.ptx('mbarrier.arrive.shared::cta.b64 _, [$0];', 'r',
                        (bar + stage * 16, ))
                if tile + 1 < count: current.store(next_records.load())
        elif tid == 128:
            for tile in cutlass.range(count, unroll=self.unroll):
                stage = tile % self.stages
                buffer = shared + Uint32(stage) * self.stage_bytes
                ops.ptx(
                    '{ .reg .pred p; WAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra WAIT; }',
                    'r,r', (bar + stage * 16, (tile // self.stages) & 1))
                ops.ptx('tcgen05.fence::after_thread_sync;', '')
                b = Uint64((buffer + self.b_offset) >> 4) | Uint64(
                    1 << 16) | Uint64(64 << 32) | Uint64(2 << 61)
                a = Uint64(buffer >> 4) | Uint64(1 << 16) | Uint64(
                    64 << 32) | Uint64(2 << 61)
                for half in cutlass.range_constexpr(
                    (self.tile_m + 255) // 256):
                    instruction = Uint32(
                        (1 << 4) | (1 << 7) | (1 << 10)
                        | ((min(256, self.tile_m - half * 256) // 8) << 17)
                        | (8 << 24))
                    for step in cutlass.range_constexpr(4):
                        accumulate = Int32(1)
                        if tile == 0 and step == 0: accumulate = Int32(0)
                        ops.ptx(
                            '{ .reg .pred p; .reg .b32 mask; mov.b32 mask, 0; setp.ne.b32 p, $4, 0; tcgen05.mma.cta_group::1.kind::f16 [$0], $1, $2, $3, {mask,mask,mask,mask}, p; }',
                            'r,l,l,r,r',
                            (tmem + half * 256, a + Uint64(step * 2),
                             b + Uint64(step * 2 + half * 2048), instruction,
                             accumulate))
                ops.ptx(
                    'tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];',
                    'r', (bar + stage * 16 + 8, ))
            stage = (count - 1) % self.stages
            ops.ptx(
                '{ .reg .pred p; WAIT: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; @!p bra WAIT; }',
                'r,r',
                (bar + stage * 16 + 8, ((count - 1) // self.stages) & 1))
        cute.arch.sync_threads()
        ops.ptx('tcgen05.fence::after_thread_sync;', '')
        if tid < 128:
            for chunk in cutlass.range(0, mma_rows, 8):
                address = tmem + ((tid // 32 * 32) << 16) + chunk
                values = ops.ptx(
                    'tcgen05.ld.sync.aligned.32x32b.x8.b32 {' +
                    ','.join('$' + str(v) for v in range(8)) + '}, [$8];',
                    ','.join(['=f'] * 8 + ['r']), (address, ), ('f32', ) * 8)
                ops.ptx('tcgen05.wait::ld.sync.aligned;', '')
                for j in cutlass.range_constexpr(8):
                    if row0 + chunk + j < m:
                        value = values[j]
                        offset = Int64(bz) * m * n + Int64(row0 + chunk +
                                                           j) * n + first + tid
                        out[offset] = out.element_type(value)
        cute.arch.sync_threads()
        if tid < 32:
            ops.ptx('tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, $1;',
                    'r,r', (tmem, Int32(self.tmem_cols)))
