# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from w2a16_gemm_cutedsl.gemv_compact import decode_eight
from w2a16_gemm_cutedsl import umma_intrinsics as ops
from w2a16_gemm_cutedsl.intrinsics import get_ptr_as_int64, shared_ptr_to_u32

from w2a16_gemm_cutedsl.gemv_smallk import IQ2XSSmallKGemv


class IQ2XSPairedSmallKGemv(IQ2XSSmallKGemv):
    """Load paired IQ2 records for the qualified N2432/K1024 M1 case."""

    def __init__(self, threads=256, max_k=1024, lanes=4):
        assert threads == 256 and max_k == 1024 and lanes == 4
        super().__init__(threads, max_k, lanes)
        self.prefetch = 2

    @cute.kernel
    def kernel(self, x: cute.Pointer, q: cute.Pointer, base: cute.Pointer,
               lut_ptr: cute.Pointer, y: cute.Pointer, scratch: cute.Pointer,
               m: Int32, n: Int32, k: cutlass.Constexpr):
        x_tensor = cute.make_tensor(x, cute.make_layout(Int64(m) * k))
        q_tensor = cute.make_tensor(q, cute.make_layout(Int64(n) * k // 16))
        lut_tensor = cute.make_tensor(lut_ptr, cute.make_layout(2048))
        tid = Int32(cute.arch.thread_idx()[0])
        bx, _, _ = cute.arch.block_idx()
        row = Int32(bx) * (self.threads // self.lanes) + tid // self.lanes
        lane = tid % self.lanes
        allocator = cutlass.utils.SmemAllocator()
        storage = allocator.allocate_tensor(Uint32,
                                            cute.make_layout(
                                                (self.shared_bytes + 3) // 4),
                                            byte_alignment=16)
        shared = Uint32(shared_ptr_to_u32(storage.iterator))
        activation = shared + self.activation_offset
        groups = k // 32
        begin = Int32(0)
        end = Int32(groups)
        span = end - begin
        for fragment in cutlass.range(tid, span * 4, self.threads):
            group = fragment // 4
            part = fragment % 4
            dst = activation + group * 80 + part * 16
            ops.ptx('cp.async.cg.shared.global [$0],[$1],16;', 'r,l',
                    (dst,
                     get_ptr_as_int64(x_tensor,
                                      Int64(begin + group) * 32 + part * 8)))
        ops.ptx('cp.async.commit_group;', '')
        for entry in cutlass.range_constexpr(256 // self.threads):
            grid = tid + entry * self.threads
            raw = ops.ptx('ld.global.v4.u32 {$0,$1,$2,$3},[$4];',
                          '=r,=r,=r,=r,l',
                          (get_ptr_as_int64(lut_tensor,
                                            Int64(grid) * 8), ), ('u32', ) * 4)
            packed = Uint32(0)
            for j in cutlass.range_constexpr(8):
                v = (raw[j // 2] >> ((j % 2) * 16)) & Uint32(65535)
                code = Uint32(0)
                if v == 0x41c8: code = Uint32(1)
                if v == 0x422c: code = Uint32(2)
                packed |= code << (j * 4)
            ops.ptx('st.shared.u32 [$0],$1;', 'r,r',
                    (shared + grid * 4, packed))
        ops.ptx('cp.async.wait_group 0;', '')
        cute.arch.sync_threads()
        sums = cute.make_rmem_tensor((4, ), Float32)
        sums.fill(Float32(0))
        if row < n:
            for batch in cutlass.range_constexpr(
                (k // 32 + 2 * self.lanes * self.prefetch - 1) //
                (2 * self.lanes * self.prefetch)):
                records = cute.make_rmem_tensor((self.prefetch * 2, 3), Uint32)
                records.fill(Uint32(0))
                for pair_index in cutlass.range_constexpr(self.prefetch):
                    g = lane * 2 + (batch * self.prefetch +
                                    pair_index) * self.lanes * 2
                    if g < k // 32:
                        scale = Uint32(base[Int64(g // 8) * n + row])
                        off = (Uint32(row) // 128) * (k // 256) * 2048 + (
                            g // 8) * 2048 + (Uint32(row) % 128) * 16 + (g %
                                                                         8) * 2
                        words = ops.ptx('ld.global.v4.u32 {$0,$1,$2,$3},[$4];',
                                        '=r,=r,=r,=r,l', (get_ptr_as_int64(
                                            q_tensor, Int64(off)), ),
                                        ('u32', ) * 4)
                        for side in cutlass.range_constexpr(2):
                            records[pair_index * 2 + side, 0] = words[side * 2]
                            records[pair_index * 2 + side,
                                    1] = words[side * 2 + 1]
                            records[pair_index * 2 + side, 2] = scale
                for item in cutlass.range_constexpr(self.prefetch * 2):
                    g = lane * 2 + (batch * self.prefetch +
                                    item // 2) * self.lanes * 2 + item % 2
                    if g < k // 32:
                        scale = records[item, 2]
                        rec = (records[item, 0], records[item, 1])
                        low, high = ops.ptx(
                            '''{ .reg .b16 dh; .reg .b32 bits,pal0,pal1; .reg .f32 s,f,p25,p43;
                          cvt.u16.u32 dh,$2; cvt.f32.f16 s,dh; shr.u32 bits,$3,28; mad.lo.u32 bits,bits,2,1;
                          cvt.rn.f32.u32 f,bits; mul.f32 s,s,f; mul.f32 p25,s,0f40480000; mul.f32 p43,s,0f40ac0000;
                          cvt.rn.bf16x2.f32 pal0,p25,s; cvt.rn.bf16x2.f32 pal1,p43,p43;
                          prmt.b32 $0,pal0,pal1,0x6420; prmt.b32 $1,pal0,pal1,0x7531; }''',
                            '=&r,=&r,r,r', (scale, rec[1]), ('u32', 'u32'))
                        for sub in cutlass.range_constexpr(4):
                            weights = decode_eight(rec[0], rec[1], low, high,
                                                   shared, sub)
                            xv = ops.ptx(
                                'ld.shared.v4.u32 {$0,$1,$2,$3},[$4];',
                                '=r,=r,=r,=r,r',
                                (activation + (g - begin) * 80 + sub * 16, ),
                                ('u32', ) * 4)
                            for pair in cutlass.range_constexpr(4):
                                sums[pair] = ops.ptx(
                                    '''{ .reg .b16 w0,w1,x0,x1; mov.b32 {w0,w1},$1; mov.b32 {x0,x1},$2;
                                  fma.rn.f32.bf16 $0,w0,x0,$3; fma.rn.f32.bf16 $0,w1,x1,$0; }''',
                                    '=&f,r,r,f',
                                    (weights[pair], xv[pair], sums[pair]),
                                    ('f32', ))
        total = (sums[0] + sums[1]) + (sums[2] + sums[3])
        for bit in cutlass.range_constexpr(self.lanes.bit_length() - 1):
            other = ops.ptx('shfl.sync.bfly.b32 $0,$1,$2,$3,0xffffffff;',
                            '=f,f,r,r', (total, Int32(self.lanes // 2 >> bit),
                                         Int32((32 - self.lanes) << 8 | 31)),
                            ('f32', ))
            total += other
        if lane == 0 and row < n: y[row] = cutlass.BFloat16(total)
