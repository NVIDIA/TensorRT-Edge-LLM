# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from w2a16_gemm_cutedsl.gemv_compact import decode_eight
from w2a16_gemm_cutedsl import umma_intrinsics as ops
from w2a16_gemm_cutedsl.intrinsics import get_ptr_as_int64, shared_ptr_to_u32


class IQ2XSSmallKGemv:
    """Single-launch M=1 GEMV with warp-local FP32 reduction and fixed K."""

    def __init__(self, threads=256, max_k=1024, lanes=8):
        assert threads in (128, 256) and lanes in (4, 8)
        assert max_k in (768, 1024, 1280)
        self.threads = threads
        self.max_k = max_k
        self.lanes = lanes
        self.activation_offset = 1024
        self.shared_bytes = 1024 + (max_k // 32) * 80

    @cute.jit
    def __call__(self, x: cute.Pointer, q: cute.Pointer, base: cute.Pointer,
                 lut: cute.Pointer, y: cute.Pointer, scratch: cute.Pointer,
                 m: Int32, n_tiles: Int32, k_blocks: Int32,
                 stream: cuda.CUstream):
        n = n_tiles * 128
        self.kernel(x, cute.recast_ptr(q, dtype=Uint32),
                    cute.recast_ptr(base, dtype=cutlass.Uint16),
                    cute.recast_ptr(lut, dtype=cutlass.Uint16), y, scratch, m,
                    n, self.max_k).launch(
                        grid=((n + self.threads // self.lanes - 1) //
                              (self.threads // self.lanes), 1, 1),
                        block=(self.threads, 1, 1),
                        stream=stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, q: cute.Pointer, base: cute.Pointer,
               lut_ptr: cute.Pointer, y: cute.Pointer, scratch: cute.Pointer,
               m: Int32, n: Int32, k: cutlass.Constexpr):
        x_tensor = cute.make_tensor(x, cute.make_layout(Int64(m) * k))
        q_tensor = cute.make_tensor(q, cute.make_layout(Int64(n) * k // 16))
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
        for entry in cutlass.range_constexpr(256 // self.threads):
            grid = tid + entry * self.threads
            packed = Uint32(0)
            for j in cutlass.range_constexpr(8):
                v = Uint32(lut_ptr[grid * 8 + j])
                code = Uint32(0)
                if v == 0x41c8:
                    code = Uint32(1)
                if v == 0x422c:
                    code = Uint32(2)
                packed |= code << (j * 4)
            ops.ptx('st.shared.u32 [$0],$1;', 'r,r',
                    (shared + grid * 4, packed))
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
        ops.ptx('cp.async.commit_group; cp.async.wait_group 0;', '')
        cute.arch.sync_threads()
        sums = cute.make_rmem_tensor((4, ), Float32)
        sums.fill(Float32(0))
        if row < n:
            for index in cutlass.range_constexpr(k // 32 // self.lanes):
                g = lane + index * self.lanes
                scale = Uint32(base[Int64(g // 8) * n + row])
                off = (row // 128) * (k // 256) * 2048 + (g // 8) * 2048 + (
                    row % 128) * 16 + (g % 8) * 2
                rec = ops.ptx('ld.global.v2.u32 {$0,$1},[$2];', '=r,=r,l',
                              (get_ptr_as_int64(q_tensor, Int64(off)), ),
                              ('u32', 'u32'))
                low, high = ops.ptx(
                    '''{ .reg .b16 dh; .reg .b32 bits,pal0,pal1; .reg .f32 s,f,p25,p43;
                  cvt.u16.u32 dh,$2; cvt.f32.f16 s,dh; shr.u32 bits,$3,28; mad.lo.u32 bits,bits,2,1;
                  cvt.rn.f32.u32 f,bits; mul.f32 s,s,f; mul.f32 p25,s,0f40480000; mul.f32 p43,s,0f40ac0000;
                  cvt.rn.bf16x2.f32 pal0,p25,s; cvt.rn.bf16x2.f32 pal1,p43,p43;
                  prmt.b32 $0,pal0,pal1,0x6420; prmt.b32 $1,pal0,pal1,0x7531; }''',
                    '=&r,=&r,r,r', (scale, rec[1]), ('u32', 'u32'))
                for sub in cutlass.range_constexpr(4):
                    weights = decode_eight(rec[0], rec[1], low, high, shared,
                                           sub)
                    xv = ops.ptx('ld.shared.v4.u32 {$0,$1,$2,$3},[$4];',
                                 '=r,=r,=r,=r,r',
                                 (activation + (g - begin) * 80 + sub * 16, ),
                                 ('u32', ) * 4)
                    for pair in cutlass.range_constexpr(4):
                        sums[pair] = ops.ptx(
                            '''{ .reg .b16 w0,w1,x0,x1; mov.b32 {w0,w1},$1; mov.b32 {x0,x1},$2;
                          fma.rn.f32.bf16 $0,w0,x0,$3; fma.rn.f32.bf16 $0,w1,x1,$0; }''',
                            '=&f,r,r,f', (weights[pair], xv[pair], sums[pair]),
                            ('f32', ))
        total = (sums[0] + sums[1]) + (sums[2] + sums[3])
        for bit in cutlass.range_constexpr(self.lanes.bit_length() - 1):
            other = ops.ptx('shfl.sync.bfly.b32 $0,$1,$2,$3,0xffffffff;',
                            '=f,f,r,r', (total, Int32(self.lanes // 2 >> bit),
                                         Int32((32 - self.lanes) << 8 | 31)),
                            ('f32', ))
            total += other
        if lane == 0 and row < n: y[row] = cutlass.BFloat16(total)
