# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM110 dense IQ2_XXS/BF16 GEMM with FP32 TMEM accumulation."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from w2a16_gemm_cutedsl.intrinsics import get_ptr_as_int64, shared_ptr_to_u32
from w2a16_gemm_cutedsl import umma_intrinsics as ops
from w2a16_gemm_cutedsl.umma_kernel import DenseUmmaKernel


class DenseCooperativeUmmaKernel(DenseUmmaKernel):
    """Pair CTAs for UMMA and optionally multicast activation tiles between pairs."""

    def __init__(self,
                 tile_m,
                 slices,
                 ragged=False,
                 stages=2,
                 unroll=1,
                 cluster_size=2,
                 warp_arrivals=False,
                 qcache=False,
                 replicas=1,
                 epilogue=8,
                 epilogue_16x64=False,
                 epilogue_full_tile=False,
                 prefetch_qbase=False,
                 prefetch_k=128,
                 producer_warps=4,
                 epilogue_warps=4,
                 leader_wait=False,
                 tail_granularity=0,
                 prefetch_slots=2,
                 pad_n=False,
                 record_span=256,
                 compact_lut=False,
                 qcache_swizzle=False):
        super().__init__(tile_m, slices, ragged)
        assert tile_m in (64, 128, 192, 256, 512) and slices == 1 and not ragged
        assert cluster_size in (2, 4)
        assert replicas in (1, 4, 16)
        assert epilogue in (8, 16, 32, 64)
        assert not prefetch_qbase or qcache
        assert producer_warps in (4, 8)
        assert epilogue_warps in (4, 8) and epilogue_warps <= producer_warps
        assert producer_warps == 4 or (qcache and prefetch_qbase)
        assert tail_granularity in (0, 16, 32)
        assert not tail_granularity or epilogue <= tail_granularity
        assert prefetch_slots in (1, 2)
        assert prefetch_slots == 2 or prefetch_qbase
        assert record_span in (128, 256)
        assert record_span == 256 or (prefetch_qbase and prefetch_k == 64
                                      and prefetch_slots == 2 and compact_lut)
        assert not qcache_swizzle or (prefetch_qbase and compact_lut
                                      and record_span == 256)
        assert tile_m >= 256 or (prefetch_qbase and pad_n and tail_granularity)
        self.record_span = record_span
        self.compact_lut = compact_lut
        self.qcache_swizzle = qcache_swizzle
        self.activation_rows = min(tile_m, 256) // 2
        self.q_record_bytes = record_span // 4 + (0 if qcache_swizzle else 16)
        self.prefetch_slots = prefetch_slots
        self.pad_n = pad_n
        self.tail_granularity = tail_granularity
        self.producer_warps = producer_warps
        self.producer_threads = producer_warps * 32
        self.producer_records = 8 // producer_warps
        self.epilogue_warps = epilogue_warps
        self.leader_wait = leader_wait
        self.prefetch_qbase = prefetch_qbase
        assert prefetch_k in (64, 128)
        self.k_step = prefetch_k if prefetch_qbase else 64
        self.record_steps = self.record_span // self.k_step
        self.epilogue = epilogue
        self.epilogue_16x64 = epilogue_16x64
        self.epilogue_full_tile = epilogue_full_tile
        self.cluster_size = cluster_size
        self.warp_arrivals = warp_arrivals
        self.qcache = qcache
        self.replicas = replicas
        self.stages = stages
        self.unroll = unroll
        self.ragged = ragged
        self.tile_m = tile_m
        self.slices = slices
        self.packing = 128
        self.b_offset = 16384
        self.chunk_bytes = self.b_offset + tile_m * 64
        self.stage_bytes = self.chunk_bytes * (self.k_step // 64)
        self.bar_offset = self.stage_bytes * stages
        self.tmem_offset = self.bar_offset + stages * 32
        self.q_offset = (self.tmem_offset + 4 + 15) // 16 * 16
        self.q_slot_bytes = 128 * self.q_record_bytes + 256
        q_bytes = self.prefetch_slots * self.q_slot_bytes if prefetch_qbase else 128 * 80
        self.lut_offset = self.q_offset + (q_bytes if qcache else 0)
        lut_bytes = 1024 if compact_lut else 2048
        self.shared_bytes = (self.lut_offset + lut_bytes * replicas +
                             1023) // 1024 * 1024
        assert self.shared_bytes <= 232448
        self.tmem_cols = 1 << (max(32, tile_m) - 1).bit_length()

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
            cute.make_layout((64, self.activation_rows), stride=(1, 64)))
        global_x = cute.make_tensor(
            x, cute.make_layout((k, m), stride=(1, cute.assume(k, divby=256))))
        if cutlass.const_expr(self.cluster_size == 4):
            tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SMulticastOp(),
                global_x,
                self.activation_layout, (64, self.activation_rows),
                num_multicast=2)
        else:
            tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), global_x,
                self.activation_layout, (64, self.activation_rows))
        grid_n = n // 128
        if cutlass.const_expr(self.pad_n):
            grid_n = cute.ceil_div(grid_n, self.cluster_size) * self.cluster_size
        self.kernel(x, cute.recast_ptr(q, dtype=Uint32),
                    cute.recast_ptr(base, dtype=cutlass.Uint16),
                    cute.recast_ptr(lut, dtype=cutlass.Uint16), target, m, n,
                    k, tma_atom,
                    tma_tensor).launch(grid=(grid_n, (m + self.tile_m - 1) //
                                             self.tile_m, self.slices),
                                       block=(self.producer_threads + 32, 1, 1),
                                       cluster=(self.cluster_size, 1, 1),
                                       preferred_smem_carveout=100,
                                       stream=stream)
        if cutlass.const_expr(self.slices > 1):
            self.reduce(scratch, y,
                        Int64(m) * n).launch(grid=((Int64(m) * n + 255) // 256,
                                                   1, 1),
                                             block=(256, 1, 1),
                                             stream=stream)

    @cute.jit
    def prefetch_records(self, q: cute.Tensor, bases: cute.Tensor,
                         dest: Uint32, first: Int32, tid: Int32, block: Int32,
                         n: Int32, k: Int32):
        qbase = Int64(first // 128) * (k // 256) * 2048
        if cutlass.const_expr(self.record_span == 128):
            qbase += Int64(block // 2) * 2048 + Int64(block % 2) * 8
        else:
            qbase += Int64(block) * 2048
        for part in cutlass.range_constexpr(self.record_span // 16 // self.producer_warps):
            fragment = tid + part * self.producer_threads
            chunks = self.record_span // 64
            row = fragment // chunks
            chunk = fragment % chunks
            offset = qbase + Int64(row) * 16 + chunk * 4
            if cutlass.const_expr(self.qcache_swizzle):
                chunk = chunk ^ ((row // 2) % 4)
            target = dest + row * self.q_record_bytes + chunk * 16
            ops.ptx('cp.async.cg.shared.global [$0], [$1], 16;', 'r,l',
                    (Uint32(target), get_ptr_as_int64(q, offset)))
        if tid < 16:
            ops.ptx('cp.async.cg.shared.global [$0], [$1], 16;', 'r,l',
                    (dest + 128 * self.q_record_bytes + tid * 16,
                     get_ptr_as_int64(bases,
                                      Int64(block // (256 // self.record_span)) * n + first + tid * 8)))
        ops.ptx('cp.async.commit_group;', '')

    @cute.jit
    def cached_records(self, q: Uint32, bases: cute.Tensor, first: Int32,
                       tid: Int32, start: Int32, n: Int32, k: Int32):
        data = cute.make_rmem_tensor((self.producer_records, 3), Uint32)
        for record in cutlass.range_constexpr(self.producer_records):
            group = tid + record * 128
            row = first + group // 2
            column = start + group % 2 * 32
            selector_record = column % self.record_span // 32
            if cutlass.const_expr(self.qcache_swizzle):
                offset = (q + (row - first) * self.q_record_bytes
                          + ((selector_record // 2) ^ ((row - first) // 2 % 4)) * 16
                          + selector_record % 2 * 8)
            else:
                offset = q + (row - first) * self.q_record_bytes + selector_record * 8
            words = ops.ptx('ld.shared.v2.u32 {$0,$1}, [$2];', '=r,=r,r',
                            (Uint32(offset), ), ('u32', 'u32'))
            data[record, 0] = words[0]
            data[record, 1] = words[1]
            if cutlass.const_expr(self.prefetch_qbase):
                data[record, 2] = ops.ptx(
                    '{ .reg .b16 h; ld.shared.b16 h, [$1]; cvt.u32.u16 $0, h; }',
                    '=r,r', (q + 128 * self.q_record_bytes + (row - first) * 2, ), ('u32', ))
            else:
                data[record, 2] = Uint32(bases[Int64(column // 256) * n + row])
        return data

    @cute.kernel
    def kernel(self, x: cute.Pointer, q_ptr: cute.Pointer,
               base_ptr: cute.Pointer, lut_ptr: cute.Pointer, y: cute.Pointer,
               m: Int32, n: Int32, k: Int32, tma_atom: cute.CopyAtom,
               tma_tensor: cute.Tensor):
        activation_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0,
            cute.make_layout((64, self.activation_rows), stride=(1, 64)))
        tid = Int32(cute.arch.thread_idx()[0])
        bx, by, bz = cute.arch.block_idx()
        rank = ops.ptx("mov.u32 $0, %cluster_ctarank;", "=r", (), ("u32", ))
        output_first = Int32(bx) * 128
        first = output_first
        if cutlass.const_expr(self.pad_n):
            # Padded CTAs retain valid reads and the complete cluster lifetime.
            first = cute.min(output_first, n - 128)
        row0 = Int32(by) * self.tile_m
        mma_rows = Int32(self.tile_m)
        if cutlass.const_expr(self.tail_granularity):
            mma_rows = ((cute.min(self.tile_m, m - row0) +
                         self.tail_granularity - 1) // self.tail_granularity *
                        self.tail_granularity)
        elif cutlass.const_expr(self.ragged):
            mma_rows = (cute.min(self.tile_m, m - row0) + 7) // 8 * 8
        allocator = cutlass.utils.SmemAllocator()
        storage = allocator.allocate_tensor(Uint32,
                                            cute.make_layout(
                                                self.shared_bytes // 4),
                                            byte_alignment=1024)
        shared = Uint32(shared_ptr_to_u32(storage.iterator))
        bar = shared + self.bar_offset
        lut = shared + self.lut_offset
        if cutlass.const_expr(self.compact_lut):
            if tid < 128:
                for entry in cutlass.range_constexpr(2):
                    grid = tid + entry * 128
                    packed = Uint32(0)
                    for j in cutlass.range_constexpr(8):
                        lut_value = Uint32(lut_ptr[grid * 8 + j])
                        code = Uint32(0)
                        if lut_value == 0x41c8: code = Uint32(1)
                        if lut_value == 0x422c: code = Uint32(2)
                        packed |= code << (j * 4)
                    if cutlass.const_expr(self.qcache_swizzle):
                        # The qcache is unused until after the initialization barriers.
                        ops.ptx('st.shared.u32 [$0], $1;', 'r,r',
                                (shared + self.q_offset + grid * 4, packed))
                    else:
                        for replica in cutlass.range_constexpr(self.replicas):
                            ops.ptx('st.shared.u32 [$0], $1;', 'r,r',
                                    (lut + (grid * self.replicas + replica) * 4, packed))
            if cutlass.const_expr(self.qcache_swizzle):
                cute.arch.sync_threads()
                if tid < self.producer_threads:
                    # Broadcast reads and contiguous stores initialize replicated entries.
                    for part in cutlass.range(256 * self.replicas // self.producer_threads, unroll=1):
                        index = tid + part * self.producer_threads
                        packed = ops.ptx('ld.shared.u32 $0, [$1];', '=r,r',
                                         (shared + self.q_offset + (index // self.replicas) * 4,),
                                         ('u32',))
                        ops.ptx('st.shared.u32 [$0], $1;', 'r,r',
                                (lut + index * 4, packed))
        else:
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
                    for replica in cutlass.range_constexpr(self.replicas):
                        dest = lut + (pair // 4) * (
                            8 * self.replicas) + replica * 8 + (pair % 4) * 2
                        ops.ptx(
                            '{ .reg .b16 v; cvt.u16.u32 v, $1; st.shared.b16 [$0], v; }',
                            'r,r', (dest, lo | (hi << 8)))
        # Establish peer CTA lifetime before the collective TMEM allocation.
        ops.ptx(
            'barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;',
            '')
        if tid < 32:
            ops.ptx(
                'tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [$0], $1;',
                'r,r', (shared + self.tmem_offset, Int32(self.tmem_cols)))
        if tid == 0:
            # Each stage has local decode/TMA readiness, cluster release, and pair readiness.
            for stage in cutlass.range_constexpr(self.stages):
                ops.ptx('mbarrier.init.shared::cta.b64 [$0], $1;', 'r,r',
                        (bar + stage * 32,
                         Int32(self.producer_warps if self.warp_arrivals else self.producer_threads)))
                ops.ptx('mbarrier.init.shared::cta.b64 [$0], $1;', 'r,r',
                        (bar + stage * 32 + 8, Int32(self.cluster_size // 2)))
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
        out = cute.make_tensor(y, cute.make_layout(Int64(m) * n * self.slices))
        count = k // self.k_step // self.slices
        start = Int32(bz) * count * self.k_step
        if tid < self.producer_threads:
            current = cute.make_rmem_tensor((self.producer_records, 3), Uint32)
            if cutlass.const_expr(not self.qcache):
                current.store(
                    self.records(q, bases, first, tid, start, n, k).load())
            if cutlass.const_expr(self.prefetch_qbase):
                self.prefetch_records(q, bases, shared + self.q_offset, first,
                                      tid, start // self.record_span, n, k)
                if cutlass.const_expr(self.prefetch_slots == 2) and count > self.record_steps:
                    self.prefetch_records(
                        q, bases, shared + self.q_offset + self.q_slot_bytes,
                        first, tid, start // self.record_span + 1, n, k)
            for tile in cutlass.range(count, unroll=self.unroll):
                stage = tile % self.stages
                buffer = shared + Uint32(stage) * self.stage_bytes
                if tile >= self.stages:
                    if cutlass.const_expr(self.leader_wait):
                        if tid == 0:
                            ops.ptx(
                                '{ .reg .pred p; WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1; @!p bra WAIT; }',
                                'r,r',
                                (bar + stage * 32 + 8, (tile // self.stages - 1) & 1))
                        ops.ptx(f'bar.sync 1, {self.producer_threads};', '')
                    else:
                        ops.ptx(
                            '{ .reg .pred p; WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1; @!p bra WAIT; }',
                            'r,r',
                            (bar + stage * 32 + 8, (tile // self.stages - 1) & 1))
                if cutlass.const_expr(self.qcache):
                    if cutlass.const_expr(self.prefetch_qbase):
                        if tile % self.record_steps == 0:
                            if cutlass.const_expr(self.prefetch_slots == 2) and tile + self.record_steps < count:
                                ops.ptx('cp.async.wait_group 1;', '')
                            else:
                                ops.ptx('cp.async.wait_group 0;', '')
                            ops.ptx(f'bar.sync 1, {self.producer_threads};', '')
                    else:
                        if tile % 4 == 0:
                            ops.ptx(f'bar.sync 1, {self.producer_threads};', '')
                            qbase = Int64(
                                first // 128) * (k // 256) * 2048 + Int64(
                                    (start + tile * 64) // 256) * 2048
                            for part in cutlass.range_constexpr(4):
                                fragment = tid + part * 128
                                offset = qbase + Int64(
                                    fragment // 4) * 16 + fragment % 4 * 4
                                dest = shared + self.q_offset + (
                                    fragment // 4) * 80 + fragment % 4 * 16
                                ops.ptx(
                                    'cp.async.cg.shared.global [$0], [$1], 16;',
                                    'r,l', (Uint32(dest),
                                            get_ptr_as_int64(q, offset)))
                            ops.ptx(
                                f'cp.async.commit_group; cp.async.wait_group 0; bar.sync 1, {self.producer_threads};',
                                '')
                        current.store(
                            self.cached_records(shared + self.q_offset, bases,
                                                first, tid, start + tile * 64,
                                                n, k).load())
                else:
                    next_records = cute.make_rmem_tensor(
                        current.layout, Uint32)
                    if tile + 1 < count:
                        next_records.store(
                            self.records(q, bases, first, tid,
                                         start + (tile + 1) * 64, n, k).load())
                if tid < 32:
                    if tid == 0:
                        ops.ptx('mbarrier.expect_tx.shared::cta.b64 [$0], $1;',
                                'r,r', (bar + stage * 32,
                                        Int32(self.tile_m * self.k_step)))
                    for part_k in cutlass.range_constexpr(self.k_step // 64):
                        for half in cutlass.range_constexpr((self.tile_m + 255) //
                                                            256):
                            sx = cute.make_tensor(
                                cute.recast_ptr(
                                    storage.iterator +
                                    (self.b_offset + stage * self.stage_bytes +
                                     part_k * self.chunk_bytes + half * 16384)
                                    // 4,
                                    dtype=cutlass.BFloat16), activation_layout)
                            if cutlass.const_expr(self.tail_granularity):
                                half_rows = cute.max(0, cute.min(256, mma_rows - half * 256))
                                # Each CTA supplies half of the effective MMA N extent.
                                row_origin = row0 + half * 256 + Int32(rank % 2) * (half_rows // 2)
                                shifted_tensor = cute.domain_offset((0, row_origin), tma_tensor)
                                gx = cute.local_tile(shifted_tensor, (64, self.activation_rows),
                                                     (start // 64 + tile *
                                                      (self.k_step // 64) + part_k, 0))
                            else:
                                gx = cute.local_tile(tma_tensor, (64, self.activation_rows),
                                                     (start // 64 + tile *
                                                      (self.k_step // 64) + part_k,
                                                      by * (max(256, self.tile_m) // 128) +
                                                      Int32(rank % 2) + half * 2))
                            partition_rank = Int32(0)
                            if cutlass.const_expr(self.cluster_size == 4):
                                partition_rank = Int32(rank // 2)
                            sx_part, gx_part = cpasync.tma_partition(
                                tma_atom, partition_rank,
                                cute.make_layout(self.cluster_size // 2),
                                cute.group_modes(sx, 0, 2),
                                cute.group_modes(gx, 0, 2))
                            bar_ptr = cute.make_ptr(Int64,
                                                    bar + stage * 32,
                                                    cute.AddressSpace.smem,
                                                    assumed_align=8)
                            if cutlass.const_expr(self.cluster_size == 4):
                                cute.copy(
                                    tma_atom,
                                    gx_part,
                                    sx_part,
                                    tma_bar_ptr=bar_ptr,
                                    mcast_mask=cutlass.Int16(5 << (rank % 2)))
                            else:
                                cute.copy(tma_atom,
                                          gx_part,
                                          sx_part,
                                          tma_bar_ptr=bar_ptr)
                for part_k in cutlass.range_constexpr(self.k_step // 64):
                    if cutlass.const_expr(self.prefetch_qbase):
                        current.store(
                            self.cached_records(
                                shared + self.q_offset +
                                (tile // self.record_steps % self.prefetch_slots) *
                                self.q_slot_bytes, bases, first, tid,
                                start + tile * self.k_step + part_k * 64, n,
                                k).load())
                    for record in cutlass.range_constexpr(self.producer_records):
                        values = ops.decode_record(current[record, 0],
                                                   current[record, 1],
                                                   current[record, 2],
                                                   lut,
                                                   compact_lut=self.compact_lut,
                                                   reuse_selectors=self.compact_lut,
                                                   replicas=self.replicas)
                        group = tid + record * 128
                        row = group // 2
                        column = group % 2 * 32
                        for part in cutlass.range_constexpr(4):
                            dest = buffer + part_k * self.chunk_bytes + (
                                row * 64 + ((column + part * 8) ^
                                            ((row & 7) * 8))) * 2
                            ops.ptx('st.shared.v4.u32 [$0], {$1,$2,$3,$4};',
                                    'r,r,r,r,r',
                                    (dest, *values[part * 4:part * 4 + 4]))
                ops.ptx('fence.proxy.async.shared::cta;', '')
                if cutlass.const_expr(self.warp_arrivals):
                    ops.ptx('bar.warp.sync 0xffffffff;', '')
                    if tid % 32 == 0:
                        ops.ptx('mbarrier.arrive.shared::cta.b64 _, [$0];',
                                'r', (bar + stage * 32, ))
                else:
                    ops.ptx('mbarrier.arrive.shared::cta.b64 _, [$0];', 'r',
                            (bar + stage * 32, ))
                if cutlass.const_expr(self.prefetch_qbase):
                    if (tile % self.record_steps == self.record_steps - 1
                            and tile + (self.prefetch_slots - 1) * self.record_steps + 1 < count):
                        # Every producer must finish reading a slot before it is refilled.
                        ops.ptx(f'bar.sync 1, {self.producer_threads};', '')
                        self.prefetch_records(
                            q, bases, shared + self.q_offset +
                            (tile // self.record_steps % self.prefetch_slots) *
                            self.q_slot_bytes, first, tid,
                            start // self.record_span + tile // self.record_steps + self.prefetch_slots, n, k)
                if cutlass.const_expr(not self.qcache):
                    if tile + 1 < count: current.store(next_records.load())
        elif tid == self.producer_threads:
            for tile in cutlass.range(count, unroll=self.unroll):
                stage = tile % self.stages
                buffer = shared + Uint32(stage) * self.stage_bytes
                ops.ptx(
                    '{ .reg .pred p; WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1; @!p bra WAIT; }',
                    'r,r', (bar + stage * 32, (tile // self.stages) & 1))
                joined = ops.ptx('mapa.shared::cluster.u32 $0, $1, $2;',
                                 '=r,r,r',
                                 (bar + stage * 32 + 16, Int32(rank // 2 * 2)),
                                 ('u32', ))
                ops.ptx(
                    'mbarrier.arrive.release.cluster.shared::cluster.b64 _, [$0];',
                    'r', (joined, ))
                if rank % 2 == 0:
                    ops.ptx(
                        '{ .reg .pred p; WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1; @!p bra WAIT; }',
                        'r,r',
                        (bar + stage * 32 + 16, (tile // self.stages) & 1))
                    ops.ptx('tcgen05.fence::after_thread_sync;', '')
                    for part_k in cutlass.range_constexpr(self.k_step // 64):
                        b = Uint64(
                            (buffer + part_k * self.chunk_bytes +
                             self.b_offset) >> 4) | Uint64(1 << 16) | Uint64(
                                 64 << 32) | Uint64(2 << 61)
                        a = Uint64((
                            buffer + part_k * self.chunk_bytes) >> 4) | Uint64(
                                1 << 16) | Uint64(64 << 32) | Uint64(2 << 61)
                        for half in cutlass.range_constexpr(
                            (self.tile_m + 255) // 256):
                            half_rows = min(256, self.tile_m - half * 256)
                            if cutlass.const_expr(self.tail_granularity):
                                half_rows = cute.min(256, mma_rows - half * 256)
                            if half_rows > 0:
                                instruction = Uint32(
                                    (1 << 4) | (1 << 7) | (1 << 10)
                                    | ((half_rows // 8) << 17)
                                    | (16 << 24))
                                for step in cutlass.range_constexpr(4):
                                    accumulate = Int32(1)
                                    if tile == 0 and part_k == 0 and step == 0:
                                        accumulate = Int32(0)
                                    ops.ptx(
                                        '{ .reg .pred p; .reg .b32 mask; mov.b32 mask, 0; setp.ne.b32 p, $4, 0; tcgen05.mma.cta_group::2.kind::f16 [$0], $1, $2, $3, {mask,mask,mask,mask,mask,mask,mask,mask}, p; }',
                                        'r,l,l,r,r',
                                        (tmem + half * 256, a + Uint64(step * 2),
                                         b + Uint64(step * 2 + half * 1024),
                                         instruction, accumulate))
                    ops.ptx(
                        f'{{ .reg .b16 mask; mov.b16 mask, {(1 << self.cluster_size)-1}; tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [$0], mask; }}',
                        'r', (bar + stage * 32 + 8, ))
            stage = (count - 1) % self.stages
            ops.ptx(
                '{ .reg .pred p; WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$0], $1; @!p bra WAIT; }',
                'r,r',
                (bar + stage * 32 + 8, ((count - 1) // self.stages) & 1))
        cute.arch.sync_threads()
        ops.ptx('tcgen05.fence::after_thread_sync;', '')
        if tid < self.epilogue_warps * 32 and (cutlass.const_expr(not self.pad_n) or output_first < n):
            epilogue_tid = tid
            start_chunk = Int32(0)
            if cutlass.const_expr(self.epilogue_warps == 8):
                epilogue_tid = tid % 128
                start_chunk = tid // 128 * self.epilogue
            if cutlass.const_expr(self.epilogue_16x64):
                lane = tid % 32
                for chunk in cutlass.range(
                        start_chunk, mma_rows,
                        self.epilogue * (self.epilogue_warps // 4)):
                    for half in cutlass.range_constexpr(2):
                        address = tmem + (
                            (epilogue_tid // 32 * 32 + half * 16) << 16) + chunk
                        values = ops.ptx(
                            f'tcgen05.ld.sync.aligned.16x64b.x{self.epilogue // 2}.b32 {{'
                            + ','.join('$' + str(v)
                                       for v in range(self.epilogue // 2)) +
                            f'}}, [${self.epilogue // 2}];',
                            ','.join(['=f'] * (self.epilogue // 2) + ['r']),
                            (address, ), ('f32', ) * (self.epilogue // 2))
                        ops.ptx('tcgen05.wait::ld.sync.aligned;', '')
                        for j in cutlass.range_constexpr(self.epilogue // 2):
                            nlocal = lane // 4 + 8 * (lane % 2)
                            mlocal = lane // 2 % 2 + 2 * j
                            if row0 + chunk + mlocal < m:
                                offset = Int64(bz) * m * n + Int64(
                                    row0 + chunk + mlocal
                                ) * n + output_first + epilogue_tid // 32 * 32 + half * 16 + nlocal
                                out[offset] = out.element_type(values[j])
            else:
                for chunk in cutlass.range(
                        start_chunk, mma_rows,
                        self.epilogue * (self.epilogue_warps // 4)):
                    address = tmem + ((epilogue_tid // 32 * 32) << 16) + chunk
                    values = ops.ptx(
                        f'tcgen05.ld.sync.aligned.32x32b.x{self.epilogue}.b32 {{'
                        + ','.join('$' + str(v)
                                   for v in range(self.epilogue)) +
                        f'}}, [${self.epilogue}];',
                        ','.join(['=f'] * self.epilogue + ['r']), (address, ),
                        ('f32', ) * self.epilogue)
                    ops.ptx('tcgen05.wait::ld.sync.aligned;', '')
                    for j in cutlass.range_constexpr(self.epilogue):
                        if cutlass.const_expr(self.epilogue_full_tile
                                              ) or row0 + chunk + j < m:
                            value = values[j]
                            offset = Int64(bz) * m * n + Int64(
                                row0 + chunk + j) * n + output_first + epilogue_tid
                            out[offset] = out.element_type(value)
        cute.arch.sync_threads()
        # Both CTAs finish their TMEM reads before either releases the pair.
        ops.ptx(
            'barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;',
            '')
        if tid < 32:
            ops.ptx('tcgen05.dealloc.cta_group::2.sync.aligned.b32 $0, $1;',
                    'r,r', (tmem, Int32(self.tmem_cols)))
        ops.ptx(
            'barrier.cluster.arrive.aligned; barrier.cluster.wait.aligned;',
            '')
