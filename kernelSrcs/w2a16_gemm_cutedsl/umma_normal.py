# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM110 IQ2_XXS GEMM with a 256-by-512 output tile and TMA stores."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from w2a16_gemm_cutedsl.intrinsics import get_ptr_as_int64, shared_ptr_to_u32
from w2a16_gemm_cutedsl import umma_intrinsics as ops
from w2a16_gemm_cutedsl.umma_kernel import DenseUmmaKernel


class DenseNormalUmmaKernel(DenseUmmaKernel):
    """Keep activation rows in UMMA M and decoded weight rows in UMMA N."""

    def __init__(self, stages=3, unroll=1):
        assert stages in (3, 4) and unroll in (1, 4)
        self.stages = stages
        self.unroll = unroll
        self.ragged = False
        self.tile_m = 256
        self.tile_n = 512
        self.slices = 1
        self.packing = 128
        self.b_offset = 16384
        self.stage_bytes = self.b_offset + self.tile_n * 64
        self.bar_offset = self.stage_bytes * stages
        self.tmem_offset = self.bar_offset + stages * 32
        self.lut_offset = (self.tmem_offset + 4 + 15) // 16 * 16
        self.shared_bytes = (self.lut_offset + 2048 + 1023) // 1024 * 1024
        self.tmem_cols = self.tile_n

    @cute.jit
    def __call__(self, x: cute.Pointer, q: cute.Pointer, base: cute.Pointer,
                 lut: cute.Pointer, y: cute.Pointer, scratch: cute.Pointer,
                 m: Int32, n_tiles: Int32, k_blocks: Int32,
                 stream: cuda.CUstream):
        n = n_tiles * self.packing
        k = k_blocks * 256
        target = y
        if cutlass.const_expr(self.slices > 1):
            target = scratch
        self.activation_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0,
            cute.make_layout((64, 128), stride=(1, 64)))
        global_x = cute.make_tensor(
            x, cute.make_layout((k, m), stride=(1, cute.assume(k, divby=256))))
        tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), global_x,
            self.activation_layout, (64, 128))
        global_y = cute.make_tensor(
            y, cute.make_layout((n, m), stride=(1, cute.assume(n, divby=128))))
        store_atom, store_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), global_y,
            self.activation_layout, (64, 128))
        self.kernel(x, cute.recast_ptr(q, dtype=Uint32),
                    cute.recast_ptr(base, dtype=cutlass.Uint16),
                    cute.recast_ptr(lut, dtype=cutlass.Uint16), target, m, n,
                    k, tma_atom, tma_tensor, store_atom, store_tensor).launch(
                        grid=(n // 256, (m + self.tile_m - 1) // self.tile_m,
                              self.slices),
                        block=(160, 1, 1),
                        cluster=(2, 1, 1),
                        preferred_smem_carveout=100,
                        stream=stream)
        if cutlass.const_expr(self.slices > 1):
            self.reduce(scratch, y,
                        Int64(m) * n).launch(grid=((Int64(m) * n + 255) // 256,
                                                   1, 1),
                                             block=(256, 1, 1),
                                             stream=stream)

    @cute.jit
    def records(self, q: cute.Tensor, bases: cute.Tensor, first: Int32,
                tid: Int32, start: Int32, n: Int32, k: Int32):
        data = cute.make_rmem_tensor((4, 3), Uint32)
        for record in cutlass.range_constexpr(4):
            group = tid + record * 128
            row = first + group // 2 + (group // 256) * 128
            column = start + group % 2 * 32
            offset = Int64(
                row // self.packing
            ) * (k // 256) * self.packing * 16 + Int64(
                column // 256
            ) * self.packing * 16 + row % self.packing * 16 + column % 256 // 32 * 2
            words = ops.ptx('ld.global.v2.u32 {$0,$1}, [$2];', '=r,=r,l',
                            (get_ptr_as_int64(q, offset), ), ('u32', 'u32'))
            data[record, 0] = words[0]
            data[record, 1] = words[1]
            data[record, 2] = Uint32(bases[Int64(column // 256) * n + row])
        return data

    @cute.kernel
    def kernel(self, x: cute.Pointer, q_ptr: cute.Pointer,
               base_ptr: cute.Pointer, lut_ptr: cute.Pointer, y: cute.Pointer,
               m: Int32, n: Int32, k: Int32, tma_atom: cute.CopyAtom,
               tma_tensor: cute.Tensor, store_atom: cute.CopyAtom,
               store_tensor: cute.Tensor):
        activation_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0,
            cute.make_layout((64, 128), stride=(1, 64)))
        tid = Int32(cute.arch.thread_idx()[0])
        bx, by, bz = cute.arch.block_idx()
        rank = ops.ptx("mov.u32 $0, %cluster_ctarank;", "=r", (), ("u32", ))
        first = Int32(bx // 2) * 512 + Int32(rank) * 128
        row0 = Int32(by) * self.tile_m
        mma_rows = Int32(self.tile_m)
        if cutlass.const_expr(self.ragged):
            mma_rows = (cute.min(self.tile_m, m - row0) + 7) // 8 * 8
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
        ops.ptx(
            'barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;',
            '')
        if tid < 32:
            ops.ptx(
                'tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], $1;',
                'r,r', (shared + self.tmem_offset, Int32(self.tmem_cols)))
        if tid == 0:
            for stage in cutlass.range_constexpr(self.stages):
                ops.ptx('mbarrier.init.shared::cta.b64 [$0], 128;', 'r',
                        (bar + stage * 32, ))
                ops.ptx('mbarrier.init.shared::cta.b64 [$0], 1;', 'r',
                        (bar + stage * 32 + 8, ))
                ops.ptx('mbarrier.init.shared::cta.b64 [$0], 2;', 'r',
                        (bar + stage * 32 + 16, ))
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        ops.ptx(
            'barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;',
            '')
        if tid < 32:
            ops.ptx(
                'tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;',
                '')
        tmem = ops.ptx('ld.shared.u32 $0, [$1];', '=r,r',
                       (shared + self.tmem_offset, ), ('u32', ))
        q = cute.make_tensor(q_ptr, cute.make_layout(Int64(n) * k // 16))
        bases = cute.make_tensor(base_ptr,
                                 cute.make_layout(Int64(n) * k // 256))
        inp = cute.make_tensor(x, cute.make_layout(Int64(m) * k))
        out = cute.make_tensor(y, cute.make_layout(Int64(m) * n * self.slices))
        phase = Int32(0)
        count = k // 64 // self.slices
        start = Int32(bz) * count * 64
        if tid < 128:
            current = self.records(q, bases, first, tid, start, n, k)
            for tile in cutlass.range(count, unroll=self.unroll):
                stage = tile % self.stages
                buffer = shared + Uint32(stage) * self.stage_bytes
                if tile >= self.stages:
                    ops.ptx(
                        '{ .reg .pred p; WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1; @!p bra WAIT; }',
                        'r,r',
                        (bar + stage * 32 + 8, (tile // self.stages - 1) & 1))
                next_records = cute.make_rmem_tensor(current.layout, Uint32)
                if tile + 1 < count:
                    next_records.store(
                        self.records(q, bases, first, tid,
                                     start + (tile + 1) * 64, n, k).load())
                if tid < 32:
                    if tid == 0:
                        ops.ptx('mbarrier.expect_tx.shared::cta.b64 [$0], $1;',
                                'r,r',
                                (bar + stage * 32, Int32(self.tile_m * 64)))
                    for half in cutlass.range_constexpr(self.tile_m // 256):
                        sx = cute.make_tensor(
                            cute.recast_ptr(
                                storage.iterator +
                                (stage * self.stage_bytes + half * 16384) // 4,
                                dtype=cutlass.BFloat16), activation_layout)
                        gx = cute.local_tile(
                            tma_tensor, (64, 128),
                            (start // 64 + tile, by *
                             (self.tile_m // 128) + Int32(rank) + half * 2))
                        sx_part, gx_part = cpasync.tma_partition(
                            tma_atom, 0, cute.make_layout(1),
                            cute.group_modes(sx, 0, 2),
                            cute.group_modes(gx, 0, 2))
                        bar_ptr = cute.make_ptr(Int64,
                                                bar + stage * 32,
                                                cute.AddressSpace.smem,
                                                assumed_align=8)
                        cute.copy(tma_atom,
                                  gx_part,
                                  sx_part,
                                  tma_bar_ptr=bar_ptr)
                for record in cutlass.range_constexpr(4):
                    values = ops.decode_record(current[record,
                                                       0], current[record, 1],
                                               current[record, 2], lut)
                    group = tid + record * 128
                    row = group // 2
                    column = group % 2 * 32
                    for part in cutlass.range_constexpr(4):
                        dest = buffer + self.b_offset + (row * 64 +
                                                         ((column + part * 8) ^
                                                          ((row & 7) * 8))) * 2
                        ops.ptx('st.shared.v4.u32 [$0], {$1,$2,$3,$4};',
                                'r,r,r,r,r',
                                (dest, *values[part * 4:part * 4 + 4]))
                ops.ptx('fence.proxy.async.shared::cta;', '')
                ops.ptx('mbarrier.arrive.shared::cta.b64 _, [$0];', 'r',
                        (bar + stage * 32, ))
                if tile + 1 < count: current.store(next_records.load())
        elif tid == 128:
            for tile in cutlass.range(count, unroll=self.unroll):
                stage = tile % self.stages
                buffer = shared + Uint32(stage) * self.stage_bytes
                ops.ptx(
                    '{ .reg .pred p; WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1; @!p bra WAIT; }',
                    'r,r', (bar + stage * 32, (tile // self.stages) & 1))
                joined = ops.ptx('mapa.shared::cluster.u32 $0, $1, $2;',
                                 '=r,r,r', (bar + stage * 32 + 16, Int32(0)),
                                 ('u32', ))
                ops.ptx(
                    'mbarrier.arrive.release.cluster.shared::cluster.b64 _, [$0];',
                    'r', (joined, ))
                if rank == 0:
                    ops.ptx(
                        '{ .reg .pred p; WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1; @!p bra WAIT; }',
                        'r,r',
                        (bar + stage * 32 + 16, (tile // self.stages) & 1))
                    ops.ptx('tcgen05.fence::after_thread_sync;', '')
                    b = Uint64((buffer + self.b_offset) >> 4) | Uint64(
                        1 << 16) | Uint64(64 << 32) | Uint64(2 << 61)
                    a = Uint64(buffer >> 4) | Uint64(1 << 16) | Uint64(
                        64 << 32) | Uint64(2 << 61)
                    for half in cutlass.range_constexpr(self.tile_n // 256):
                        instruction = Uint32((1 << 4) | (1 << 7) | (1 << 10)
                                             | (32 << 17)
                                             | (16 << 24))
                        for step in cutlass.range_constexpr(4):
                            accumulate = Int32(1)
                            if tile == 0 and step == 0: accumulate = Int32(0)
                            ops.ptx(
                                '{ .reg .pred p; .reg .b32 mask; mov.b32 mask, 0; setp.ne.b32 p, $4, 0; tcgen05.mma.cta_group::2.kind::f16 [$0], $1, $2, $3, {mask,mask,mask,mask,mask,mask,mask,mask}, p; }',
                                'r,l,l,r,r',
                                (tmem + half * 256, a + Uint64(step * 2),
                                 b + Uint64(step * 2 + half * 1024),
                                 instruction, accumulate))
                    ops.ptx(
                        '{ .reg .b16 mask; mov.b16 mask, 3; tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [$0], mask; }',
                        'r', (bar + stage * 32 + 8, ))
            stage = (count - 1) % self.stages
            ops.ptx(
                '{ .reg .pred p; WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1; @!p bra WAIT; }',
                'r,r',
                (bar + stage * 32 + 8, ((count - 1) // self.stages) & 1))
        cute.arch.sync_threads()
        ops.ptx('tcgen05.fence::after_thread_sync;', '')
        if tid < 128:
            for chunk in cutlass.range(0, self.tile_n, 16):
                address = tmem + ((tid // 32 * 32) << 16) + chunk
                values = ops.ptx(
                    'tcgen05.ld.sync.aligned.32x32b.x16.b32 {' +
                    ','.join('$' + str(v) for v in range(16)) + '}, [$16];',
                    ','.join(['=f'] * 16 + ['r']), (address, ), ('f32', ) * 16)
                ops.ptx('tcgen05.wait::ld.sync.aligned;', '')
                packed = cute.make_rmem_tensor((8, ), Uint32)
                for j in cutlass.range_constexpr(8):
                    packed[j] = ops.ptx('cvt.rn.bf16x2.f32 $0, $2, $1;',
                                        '=r,f,f',
                                        (values[j * 2], values[j * 2 + 1]),
                                        ('u32', ))
                for part in cutlass.range_constexpr(2):
                    dest = shared + (chunk // 64) * 16384 + (tid * 64 + (
                        (chunk % 64 + part * 8) ^ ((tid & 7) * 8))) * 2
                    ops.ptx('st.shared.v4.u32 [$0], {$1,$2,$3,$4};',
                            'r,r,r,r,r',
                            (dest, packed[part * 4], packed[part * 4 + 1],
                             packed[part * 4 + 2], packed[part * 4 + 3]))
            ops.ptx('fence.proxy.async.shared::cta;', '')
        cute.arch.sync_threads()
        if tid < 32:
            for part in cutlass.range_constexpr(8):
                sy = cute.make_tensor(
                    cute.recast_ptr(storage.iterator + part * 4096,
                                    dtype=cutlass.BFloat16), activation_layout)
                gy = cute.local_tile(
                    store_tensor, (64, 128),
                    (Int32(bx // 2) * 8 + part, by * 2 + Int32(rank)))
                sy_part, gy_part = cpasync.tma_partition(
                    store_atom, 0, cute.make_layout(1),
                    cute.group_modes(sy, 0, 2), cute.group_modes(gy, 0, 2))
                cute.copy(store_atom, sy_part, gy_part)
            ops.ptx('cp.async.bulk.commit_group; cp.async.bulk.wait_group 0;',
                    '')
        cute.arch.sync_threads()
        ops.ptx(
            'barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;',
            '')
        if tid < 32:
            ops.ptx('tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, $1;',
                    'r,r', (tmem, Int32(self.tmem_cols)))
        ops.ptx(
            'barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;',
            '')
