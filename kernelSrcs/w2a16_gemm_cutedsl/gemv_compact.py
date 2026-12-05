import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cutlass_dsl import dsl_user_op
from w2a16_gemm_cutedsl import umma_intrinsics as ops
from w2a16_gemm_cutedsl.intrinsics import get_ptr_as_int64, shared_ptr_to_u32


@dsl_user_op
def decode_eight(grids,
                 controls,
                 low,
                 high,
                 shared,
                 sub,
                 pair_selectors=False,
                 *,
                 loc=None,
                 ip=None):
    if pair_selectors:
        code = f"""{{ .reg .b32 grid,signs,parity,address,sel,lo,hi,bits;
          bfe.u32 grid,$4,{sub*8},8; bfe.u32 signs,$5,{sub*7},7;
          popc.b32 parity,signs; mad.lo.u32 signs,parity,128,signs;
          mad.lo.u32 address,grid,8,$8;
          ld.shared.v2.u32 {{lo,hi}},[address];"""
        for pair in range(4):
            code += f"""shr.u32 sel,{'lo' if pair < 2 else 'hi'},{(pair%2)*16};
              prmt.b32 ${pair},$6,$7,sel;
              mul.lo.u32 bits,signs,{hex(0x40008000 >> (pair*2))};
              lop3.b32 ${pair},${pair},bits,0x80008000,0x78;"""
    else:
        code = f"""{{ .reg .b32 grid,signs,parity,packed,address,sel,lo,hi,bits,sg;
          bfe.u32 grid,$4,{sub*8},8; bfe.u32 signs,$5,{sub*7},7; popc.b32 parity,signs; mad.lo.u32 signs,parity,128,signs;
          mad.lo.u32 address,grid,4,$8;"""
        code += 'ld.shared.u32 packed,[address];'
        for part in range(2):
            code += f"""shr.u32 sel,packed,{part*16}; prmt.b32 lo,$6,0,sel; prmt.b32 hi,$7,0,sel;
              bfe.u32 bits,signs,{part*4},4; mul.lo.u32 sg,bits,0x10204080; lop3.b32 hi,hi,sg,0x80808080,0x78;
              prmt.b32 ${part*2},lo,hi,0x5140; prmt.b32 ${part*2+1},lo,hi,0x7362;"""
    code += '}'
    return ops.ptx(code,
                   '=&r,=&r,=&r,=&r,r,r,r,r,r',
                   (grids, controls, low, high, shared), ('u32', ) * 4,
                   loc=loc,
                   ip=ip)


class IQ2XSCompactGemv:
    """M=1 IQ2_XXS GEMV; the runner selects only the exact compiled K.

    Packed weights remain compact. Decode rounds each weight once to BF16,
    and mixed-precision FMA accumulates into FP32 before split-K reduction.
    """

    def __init__(self, threads=128, slices=8, max_k=6144, prefetch=8, pair_selectors=False):
        assert threads in (128, 256) and slices in (4, 8, 16)
        assert prefetch in (4, 8) and max_k % (32 * slices * prefetch) == 0
        self.prefetch = prefetch
        self.threads = threads
        self.slices = slices
        self.max_k = max_k
        self.pair_selectors = pair_selectors
        self.activation_offset = 2048 if pair_selectors else 1024
        self.palette_output = ("mov.b32 $0,pal0; mov.b32 $1,pal1;" if pair_selectors
                               else "prmt.b32 $0,pal0,pal1,0x6420; prmt.b32 $1,pal0,pal1,0x7531;")
        self.shared_bytes = self.activation_offset + (max_k // 32 //
                                                      slices) * 80

    @cute.jit
    def __call__(self, x: cute.Pointer, q: cute.Pointer, base: cute.Pointer,
                 lut: cute.Pointer, y: cute.Pointer, scratch: cute.Pointer,
                 m: Int32, n_tiles: Int32, k_blocks: Int32,
                 stream: cuda.CUstream):
        n = n_tiles * 128
        self.kernel(x, cute.recast_ptr(q, dtype=Uint32),
                    cute.recast_ptr(base, dtype=cutlass.Uint16),
                    cute.recast_ptr(lut, dtype=cutlass.Uint16), y, scratch, m,
                    n, self.max_k).launch(grid=((n + self.threads - 1) //
                                                self.threads, self.slices, 1),
                                          block=(self.threads, 1, 1),
                                          stream=stream)
        self.reduce(scratch, y,
                    Int64(m) * n).launch(grid=((Int64(m) * n + 255) // 256, 1,
                                               1),
                                         block=(256, 1, 1),
                                         stream=stream)

    @cute.kernel
    def kernel(self, x: cute.Pointer, q: cute.Pointer, base: cute.Pointer,
               lut_ptr: cute.Pointer, y: cute.Pointer, scratch: cute.Pointer,
               m: Int32, n: Int32, k: cutlass.Constexpr):
        x_tensor = cute.make_tensor(x, cute.make_layout(Int64(m) * k))
        q_tensor = cute.make_tensor(q, cute.make_layout(Int64(n) * k // 16))
        tid = Int32(cute.arch.thread_idx()[0])
        bx, split, _ = cute.arch.block_idx()
        row = Int32(bx) * self.threads + tid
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
            if cutlass.const_expr(self.pair_selectors):
                ops.ptx('''{ .reg .b32 lo,hi; shr.u32 hi,$1,16;
                     prmt.b32 lo,0x00543210,0,$1;
                     prmt.b32 hi,0x00543210,0,hi;
                     st.shared.v2.u32 [$0],{lo,hi}; }''', 'r,r',
                        (shared + grid * 8, packed))
            else:
                ops.ptx('st.shared.u32 [$0],$1;', 'r,r',
                        (shared + grid * 4, packed))
        groups = k // 32
        begin = groups * Int32(split) // self.slices
        end = groups * (Int32(split) + 1) // self.slices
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
            # Each aligned chunk stays within one eight-record quantization block.
            for chunk in cutlass.range(begin, end, self.prefetch):
                records = cute.make_rmem_tensor((self.prefetch, 2), Uint32)
                # Reuse the base scale and issue 128-bit record loads before decoding.
                scale = Uint32(base[Int64(chunk // 8) * n + row])
                for pair in cutlass.range_constexpr(self.prefetch // 2):
                    g = chunk + pair * 2
                    off = (row // 128) * (k // 256) * 2048 + (
                        g // 8) * 2048 + (row % 128) * 16 + (g % 8) * 2
                    rec = ops.ptx('ld.global.v4.u32 {$0,$1,$2,$3},[$4];',
                                  '=r,=r,=r,=r,l',
                                  (get_ptr_as_int64(q_tensor, Int64(off)), ),
                                  ('u32', ) * 4)
                    records[pair * 2, 0] = rec[0]
                    records[pair * 2, 1] = rec[1]
                    records[pair * 2 + 1, 0] = rec[2]
                    records[pair * 2 + 1, 1] = rec[3]
                for prefetch in cutlass.range_constexpr(self.prefetch):
                    g = chunk + prefetch
                    rec = (records[prefetch, 0], records[prefetch, 1])
                    low, high = ops.ptx(
                        '''{ .reg .b16 dh; .reg .b32 bits,pal0,pal1; .reg .f32 s,f,p25,p43;
                      cvt.u16.u32 dh,$2; cvt.f32.f16 s,dh; shr.u32 bits,$3,28; mad.lo.u32 bits,bits,2,1;
                      cvt.rn.f32.u32 f,bits; mul.f32 s,s,f; mul.f32 p25,s,0f40480000; mul.f32 p43,s,0f40ac0000;
                      cvt.rn.bf16x2.f32 pal0,p25,s; cvt.rn.bf16x2.f32 pal1,p43,p43;
                      ''' + self.palette_output + ' }',
                        '=&r,=&r,r,r', (scale, rec[1]), ('u32', 'u32'))
                    for sub in cutlass.range_constexpr(4):
                        weights = decode_eight(rec[0], rec[1], low, high,
                                               shared, sub, self.pair_selectors)
                        xv = ops.ptx('ld.shared.v4.u32 {$0,$1,$2,$3},[$4];',
                                     '=r,=r,=r,=r,r',
                                     (activation +
                                      (g - begin) * 80 + sub * 16, ),
                                     ('u32', ) * 4)
                        for pair in cutlass.range_constexpr(4):
                            sums[pair] = ops.ptx(
                                '''{ .reg .b16 w0,w1,x0,x1; mov.b32 {w0,w1},$1; mov.b32 {x0,x1},$2;
                              fma.rn.f32.bf16 $0,w0,x0,$3; fma.rn.f32.bf16 $0,w1,x1,$0; }''',
                                '=&f,r,r,f',
                                (weights[pair], xv[pair], sums[pair]),
                                ('f32', ))
            total = (sums[0] + sums[1]) + (sums[2] + sums[3])
            scratch[Int64(split) * m * n + row] = total

    @cute.kernel
    def reduce(self, partials: cute.Pointer, output: cute.Pointer,
               size: Int64):
        offset = Int64(
            cute.arch.block_idx()[0]) * 256 + cute.arch.thread_idx()[0]
        if offset < size:
            value = Float32(0)
            for part in cutlass.range_constexpr(self.slices):
                value += partials[Int64(part) * size + offset]
            output[offset] = cutlass.BFloat16(value)
