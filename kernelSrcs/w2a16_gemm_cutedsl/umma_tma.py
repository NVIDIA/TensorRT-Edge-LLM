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


class DenseTmaUmmaKernel(DenseUmmaKernel):
    """Overlap compact weight decoding with TMA activation loads for small M."""

    def __init__(self,
                 tile_m,
                 slices,
                 ragged=False,
                 stages=2,
                 unroll=1,
                 replicas=1):
        super().__init__(tile_m, slices, ragged)
        assert tile_m in (8, 32, 64, 128) and not ragged
        assert slices in (1, 4, 8)
        assert stages == 2 and replicas in (1, 16)
        self.replicas = replicas
        self.stages = stages
        self.unroll = unroll
        self.ragged = ragged
        self.tile_m = tile_m
        self.slices = slices
        self.packing = 128
        self.b_offset = 16384
        self.stage_bytes = self.b_offset + tile_m * 128
        self.bar_offset = self.stage_bytes * stages
        self.tmem_offset = self.bar_offset + stages * 16
        self.lut_offset = (self.tmem_offset + 4 + 15) // 16 * 16
        self.shared_bytes = (self.lut_offset + 1024 * replicas +
                             1023) // 1024 * 1024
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
            cute.make_layout((64, self.tile_m), stride=(1, 64)))
        global_x = cute.make_tensor(
            x, cute.make_layout((k, m), stride=(1, cute.assume(k, divby=256))))
        tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), global_x,
            self.activation_layout, (64, self.tile_m))
        self.kernel(x, cute.recast_ptr(q, dtype=Uint32),
                    cute.recast_ptr(base, dtype=cutlass.Uint16),
                    cute.recast_ptr(lut, dtype=cutlass.Uint16), target, m, n,
                    k, tma_atom,
                    tma_tensor).launch(grid=(n // 128, (m + self.tile_m - 1) //
                                             self.tile_m, self.slices),
                                       block=(160, 1, 1),
                                       preferred_smem_carveout=100,
                                       stream=stream)
        if cutlass.const_expr(self.slices > 1):
            self.reduce(scratch, y,
                        Int64(m) * n).launch(grid=((Int64(m) * n + 255) // 256,
                                                   1, 1),
                                             block=(256, 1, 1),
                                             stream=stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, q_ptr: cute.Pointer,
               base_ptr: cute.Pointer, lut_ptr: cute.Pointer, y: cute.Pointer,
               m: Int32, n: Int32, k: Int32, tma_atom: cute.CopyAtom,
               tma_tensor: cute.Tensor):
        activation_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3), 0,
            cute.make_layout((64, self.tile_m), stride=(1, 64)))
        tid = Int32(cute.arch.thread_idx()[0])
        bx, by, bz = cute.arch.block_idx()
        first = Int32(bx) * 128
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
            for entry in cutlass.range_constexpr(2):
                grid = tid + entry * 128
                packed = Uint32(0)
                for j in cutlass.range_constexpr(8):
                    lut_value = Uint32(lut_ptr[grid * 8 + j])
                    code = Uint32(0)
                    if lut_value == 0x41c8: code = Uint32(1)
                    if lut_value == 0x422c: code = Uint32(2)
                    packed |= code << (j * 4)
                for replica in cutlass.range_constexpr(self.replicas):
                    ops.ptx('st.shared.u32 [$0], $1;', 'r,r',
                            (lut + grid *
                             (4 * self.replicas) + replica * 4, packed))
        if tid < 32:
            ops.ptx(
                'tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], $1;',
                'r,r', (shared + self.tmem_offset, Int32(self.tmem_cols)))
            ops.ptx(
                'tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;',
                '')
        if tid == 0:
            for stage in cutlass.range_constexpr(self.stages):
                ops.ptx('mbarrier.init.shared::cta.b64 [$0], 4;', 'r',
                        (bar + stage * 16, ))
                ops.ptx('mbarrier.init.shared::cta.b64 [$0], 1;', 'r',
                        (bar + stage * 16 + 8, ))
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        tmem = ops.ptx('ld.shared.u32 $0, [$1];', '=r,r',
                       (shared + self.tmem_offset, ), ('u32', ))
        q = cute.make_tensor(q_ptr, cute.make_layout(Int64(n) * k // 16))
        bases = cute.make_tensor(base_ptr,
                                 cute.make_layout(Int64(n) * k // 256))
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
                if tid < 32:
                    if tid == 0:
                        ops.ptx('mbarrier.expect_tx.shared::cta.b64 [$0], $1;',
                                'r,r',
                                (bar + stage * 16, Int32(self.tile_m * 128)))
                    sx = cute.make_tensor(
                        cute.recast_ptr(
                            storage.iterator +
                            (self.b_offset + stage * self.stage_bytes) // 4,
                            dtype=cutlass.BFloat16), activation_layout)
                    gx = cute.local_tile(tma_tensor, (64, self.tile_m),
                                         (start // 64 + tile, by))
                    sx_part, gx_part = cpasync.tma_partition(
                        tma_atom, 0, cute.make_layout(1),
                        cute.group_modes(sx, 0, 2), cute.group_modes(gx, 0, 2))
                    print("TMA partitions", sx_part, gx_part, tma_atom)
                    bar_ptr = cute.make_ptr(Int64,
                                            bar + stage * 16,
                                            cute.AddressSpace.smem,
                                            assumed_align=8)
                    cute.copy(tma_atom, gx_part, sx_part, tma_bar_ptr=bar_ptr)
                for record in cutlass.range_constexpr(2):
                    values = ops.decode_record(current[record, 0],
                                               current[record, 1],
                                               current[record, 2],
                                               lut,
                                               compact_lut=True,
                                               replicas=self.replicas)
                    group = tid + record * 128
                    row = group // 2
                    column = group % 2 * 32
                    for part in cutlass.range_constexpr(4):
                        dest = buffer + (row * 64 + ((column + part * 8) ^
                                                     ((row & 7) * 8))) * 2
                        ops.ptx('st.shared.v4.u32 [$0], {$1,$2,$3,$4};',
                                'r,r,r,r,r',
                                (dest, *values[part * 4:part * 4 + 4]))
                ops.ptx('fence.proxy.async.shared::cta;', '')
                ops.ptx('bar.warp.sync 0xffffffff;', '')
                if tid % 32 == 0:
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
                instruction = Uint32((1 << 4) | (1 << 7) | (1 << 10)
                                     | ((mma_rows // 8) << 17) | (8 << 24))
                for step in cutlass.range_constexpr(4):
                    accumulate = Int32(1)
                    if tile == 0 and step == 0: accumulate = Int32(0)
                    ops.ptx(
                        '{ .reg .pred p; .reg .b32 mask; mov.b32 mask, 0; setp.ne.b32 p, $4, 0; tcgen05.mma.cta_group::1.kind::f16 [$0], $1, $2, $3, {mask,mask,mask,mask}, p; }',
                        'r,l,l,r,r',
                        (tmem, a + Uint64(step * 2), b + Uint64(step * 2),
                         instruction, accumulate))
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
