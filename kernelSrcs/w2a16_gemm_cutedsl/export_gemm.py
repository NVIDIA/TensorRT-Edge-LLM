# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export standalone IQ2_XXS dense kernels for Thor and Blackwell GeForce."""
import argparse
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutedsl_utils import aot_placeholders
from w2a16_gemm_cutedsl.gemm_blackwell_geforce import DenseGemmKernel
from w2a16_gemm_cutedsl.gemv import IQ2XSGemv


class DenseLaunch:
    """Keep M/N/K live; specialize tile, packing, split count, and raster order."""

    def __init__(self,
                 tile_m,
                 tile_n,
                 tile_k,
                 slices,
                 packing,
                 raster_n=False):
        self.simt = tile_n == 4
        self.slices = slices
        self.packing = packing
        self.gemv = IQ2XSGemv(tile_m, packing)
        self.gemm = DenseGemmKernel(tile_m, tile_n, tile_k, slices, packing,
                                    raster_n)

    @cute.jit
    def __call__(self, x: cute.Pointer, values: cute.Pointer,
                 bases: cute.Pointer, lut: cute.Pointer, output: cute.Pointer,
                 scratch: cute.Pointer, m: cutlass.Int32,
                 n_tiles: cutlass.Int32, k_blocks: cutlass.Int32,
                 stream: cuda.CUstream):
        n = cutlass.Int64(n_tiles) * self.packing
        k = cutlass.Int64(k_blocks) * 256
        if cutlass.const_expr(self.simt):
            self.gemv(x, cute.recast_ptr(values, dtype=cutlass.Uint16), bases,
                      cute.recast_ptr(lut, dtype=cutlass.Uint16), output, m,
                      stream, n, k)
        else:
            a = cute.make_tensor(x,
                                 cute.make_layout((m, k, 1), stride=(k, 1, 0)))
            b = cute.make_tensor(
                values,
                cute.make_layout(((self.packing, n_tiles), (64, k_blocks), 1),
                                 stride=((64, self.packing * k // 4),
                                         (1, self.packing * 64), 0)))
            scales = cute.make_tensor(bases,
                                      cute.make_layout(n * k_blocks * 2))
            table = cute.make_tensor(lut, cute.make_layout(4096))
            target = output
            if cutlass.const_expr(self.slices > 1):
                target = scratch
            c = cute.make_tensor(
                target,
                cute.make_layout((m, n, self.slices),
                                 stride=(n, 1, cutlass.Int64(m) * n)))
            self.gemm(a, b, table, scales, c, 48, stream)
            if cutlass.const_expr(self.slices > 1):
                self.reduce(scratch, output,
                            cutlass.Int64(m) * n).launch(
                                grid=((cutlass.Int64(m) * n + 255) // 256, 1,
                                      1),
                                block=(256, 1, 1),
                                stream=stream)

    @cute.kernel
    def reduce(self, partials: cute.Pointer, output: cute.Pointer,
               size: cutlass.Int64):
        offset = cutlass.Int64(
            cute.arch.block_idx()[0]) * 256 + cute.arch.thread_idx()[0]
        if offset < size:
            value = cutlass.Float32(0)
            for part in cutlass.range_constexpr(self.slices):
                value += partials[cutlass.Int64(part) * size + offset]
            output[offset] = cutlass.BFloat16(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--file_name', required=True)
    parser.add_argument('--function_prefix', required=True)
    parser.add_argument('--tile_m', type=int, required=True)
    parser.add_argument('--tile_n', type=int, required=True)
    parser.add_argument('--tile_k', type=int, required=True)
    parser.add_argument('--slices',
                        type=int,
                        choices=(1, 2, 4, 8, 16),
                        required=True)
    parser.add_argument('--packing', type=int, choices=(8, 128), required=True)
    parser.add_argument('--raster_n', action='store_true')
    parser.add_argument('--umma', action='store_true')
    parser.add_argument('--ragged', action='store_true')
    parser.add_argument('--cooperative', action='store_true')
    parser.add_argument('--producer_warps', type=int, choices=(4, 8), default=4)
    parser.add_argument('--epilogue_warps', type=int, choices=(4, 8), default=4)
    parser.add_argument('--leader_wait', action='store_true')
    parser.add_argument('--tail_granularity', type=int, choices=(0, 16, 32), default=0)
    parser.add_argument('--tma', action='store_true')
    parser.add_argument('--normal', action='store_true')
    parser.add_argument('--byteplane', action='store_true')
    parser.add_argument('--compact_gemv', action='store_true')
    parser.add_argument('--pair_selectors', action='store_true')
    parser.add_argument('--smallk_gemv', action='store_true')
    parser.add_argument('--smallk_prefetch', action='store_true')
    parser.add_argument('--smallk_pair', action='store_true')
    parser.add_argument('--gemv_lanes', type=int, choices=(4, 8), default=4)
    parser.add_argument('--epilogue',
                        type=int,
                        choices=(8, 16, 32, 64),
                        default=8)
    parser.add_argument('--epilogue_16x64', action='store_true')
    parser.add_argument('--epilogue_full_tile', action='store_true')
    parser.add_argument('--stages', type=int, choices=(2, 3, 4), default=2)
    parser.add_argument('--unroll', type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument('--cluster_size', type=int, choices=(2, 4), default=2)
    parser.add_argument('--warp_arrivals', action='store_true')
    parser.add_argument('--qcache', action='store_true')
    parser.add_argument('--prefetch_qbase', action='store_true')
    parser.add_argument('--prefetch_slots', type=int, choices=(1, 2), default=2)
    parser.add_argument('--pad_n', action='store_true')
    parser.add_argument('--record_span', type=int, choices=(128, 256), default=256)
    parser.add_argument('--compact_lut', action='store_true')
    parser.add_argument('--qcache_swizzle', action='store_true')
    parser.add_argument('--lut_replicas',
                        type=int,
                        choices=(1, 4, 16),
                        default=1)
    args = parser.parse_args()
    padded_cooperative = (
        args.umma and args.cooperative and args.pad_n and args.qcache
        and args.prefetch_qbase and args.leader_wait
        and (args.tile_m, args.tile_n, args.tile_k, args.slices, args.packing)
        == (256, 128, 64, 1, 128)
        and (args.stages, args.prefetch_slots) in ((2, 2), (3, 1))
        and args.unroll == 4 and args.tail_granularity == 16
        and args.epilogue == 16 and args.epilogue_16x64
        and not args.epilogue_full_tile and not args.warp_arrivals
        and args.epilogue_warps == args.producer_warps
        and args.lut_replicas == 1)
    valid = ((args.tile_m in (1, 2) and args.tile_n == 4 and args.tile_k == 256
              and args.slices == 1)
             or (args.tile_m, args.tile_n, args.tile_k) in ((16, 64, 128),
                                                            (16, 128, 256))
             or ((args.tile_m, args.tile_n, args.tile_k, args.slices)
                 in ((64, 128, 128, 1), (128, 128, 64, 1)))
             or ((args.tile_m, args.tile_n, args.tile_k, args.slices,
                  args.packing) == (8, 64, 256, 1, 128)))
    if args.raster_n:
        valid = (args.tile_m in (64, 128)
                 and (args.tile_n, args.tile_k, args.slices, args.packing)
                 == (128, 256, 1, 128))
    if args.umma:
        valid = (not args.raster_n
                 and args.tile_m in (8, 16, 32, 64, 128, 192, 256, 384, 512)
                 and (args.tile_n, args.tile_k, args.packing) == (128, 64, 128)
                 and args.slices in (1, 4, 8))
    if args.umma and args.tile_m > 256 and (args.slices != 1 or args.ragged):
        valid = False
    if args.ragged and not args.umma:
        valid = False
    if args.cooperative:
        valid = (args.umma and not args.ragged and not args.raster_n
                 and args.tile_m in (256, 512) and args.slices == 1
                 and (args.tile_n, args.packing) == (128, 128)
                 and args.tile_k in ((64, 128) if args.prefetch_qbase else
                                     (64, )))
    if args.tma:
        valid = (args.umma and not args.cooperative and not args.ragged
                 and not args.raster_n and args.tile_m in (8, 32, 64, 128)
                 and args.slices in (1, 4, 8) and args.stages == 2
                 and args.lut_replicas in (1, 16) and
                 (args.tile_n, args.tile_k, args.packing) == (128, 64, 128))
    if args.normal:
        valid = (args.umma and not args.cooperative and not args.tma
                 and not args.ragged and not args.raster_n
                 and (args.tile_m, args.tile_n, args.tile_k, args.slices,
                      args.packing) == (256, 512, 64, 1, 128)
                 and args.stages in (3, 4) and args.unroll in (1, 4))
    if args.byteplane:
        valid = (args.umma and not args.cooperative and not args.tma
                 and not args.normal and not args.ragged and not args.raster_n
                 and (args.tile_m, args.tile_n, args.tile_k, args.slices,
                      args.packing) == (8, 128, 64, 8, 128))
    if args.slices == 16 and not args.compact_gemv:
        valid = False
    if args.compact_gemv:
        valid = (not any((args.umma, args.cooperative, args.tma, args.normal,
                          args.ragged, args.raster_n, args.byteplane))
                 and args.tile_m == 1 and args.tile_n in (128, 256)
                 and args.tile_k in (4096, 6144) and args.packing == 128
                 and args.slices in (4, 8, 16) and args.unroll in (4, 8)
                 and args.tile_k % (32 * args.slices * args.unroll) == 0)
    if args.smallk_gemv:
        valid = (not any(
            (args.umma, args.cooperative, args.tma, args.normal, args.ragged,
             args.raster_n, args.byteplane, args.compact_gemv))
                 and args.tile_m == 1 and args.tile_n == 256
                 and args.tile_k in (768, 1024, 1280) and args.packing == 128
                 and args.slices == 1)
    if args.smallk_prefetch and not args.smallk_gemv:
        valid = False
    if args.smallk_pair and not (args.smallk_gemv and not args.smallk_prefetch
                                 and args.tile_k == 1024
                                 and args.gemv_lanes == 4):
        valid = False
    if args.prefetch_qbase:
        valid = (valid and args.cooperative and args.qcache and not args.tma
                 and not args.normal
                 and (padded_cooperative or
                      (args.tile_m, args.tile_k, args.stages, args.unroll,
                       args.cluster_size) in ((512, 128, 2, 2, 2),
                                              (256, 128, 3, 4, 2),
                                              (256, 64, 2, 4, 2),
                                              (512, 128, 2, 2, 4)))
                 and (args.epilogue == 32 or
                      (args.tail_granularity and args.epilogue == 16))
                 and args.epilogue_16x64
                 and not args.epilogue_full_tile
                 and (not args.warp_arrivals or
                      (args.producer_warps == 8 and args.epilogue_warps == 8))
                 and args.lut_replicas == 1)
    elif args.unroll == 2:
        valid = False
    if args.producer_warps != 4 or args.epilogue_warps != 4 or args.leader_wait:
        valid = (valid and args.cooperative and args.prefetch_qbase
                 and args.epilogue_warps <= args.producer_warps)
    if args.tail_granularity:
        valid = (valid and args.cooperative and args.prefetch_qbase
                 and (padded_cooperative or
                      (args.tile_m == 512 and args.tile_k == 128
                       and args.cluster_size == 4 and args.producer_warps == 8
                       and args.epilogue_warps == 8 and args.leader_wait))
                 and args.epilogue <= args.tail_granularity)
    if args.pad_n or args.prefetch_slots != 2:
        valid = valid and padded_cooperative
    if ((args.cooperative and args.tile_m < 256) or args.record_span != 256
            or args.compact_lut or args.qcache_swizzle):
        valid = (args.umma and args.cooperative and args.qcache
                 and args.prefetch_qbase and args.leader_wait and args.pad_n
                 and args.epilogue_16x64 and not args.epilogue_full_tile
                 and not any((args.ragged, args.raster_n, args.normal, args.tma,
                              args.byteplane, args.compact_gemv, args.smallk_gemv,
                              args.smallk_prefetch, args.smallk_pair, args.warp_arrivals))
                 and (args.tile_n, args.tile_k, args.slices, args.packing,
                      args.stages, args.unroll, args.epilogue, args.tail_granularity)
                 == (128, 64, 1, 128, 3, 4, 16, 16)
                 and args.epilogue_warps == args.producer_warps
                 and (args.tile_m, args.producer_warps, args.cluster_size,
                      args.lut_replicas, args.record_span, args.prefetch_slots,
                      args.compact_lut, args.qcache_swizzle) in (
                          (64, 8, 2, 1, 256, 1, False, False),
                          (128, 8, 2, 1, 256, 1, False, False),
                          (128, 4, 4, 1, 256, 1, False, False),
                          (256, 4, 2, 1, 128, 2, True, False),
                          (256, 4, 4, 1, 128, 2, True, False),
                          (192, 4, 4, 16, 256, 1, True, True)))
    if args.pair_selectors:
        valid = (valid and args.compact_gemv
                 and (args.tile_m, args.tile_n, args.tile_k, args.slices,
                      args.packing, args.unroll)
                 in ((1, 128, 6144, 8, 128, 4), (1, 256, 4096, 4, 128, 4)))
    if not valid:
        parser.error('Unsupported IQ2_XXS launch configuration')
    if args.smallk_gemv:
        from w2a16_gemm_cutedsl.gemv_smallk import IQ2XSSmallKGemv
        if args.smallk_pair:
            from w2a16_gemm_cutedsl.gemv_smallk_pair import IQ2XSPairedSmallKGemv
            launch = IQ2XSPairedSmallKGemv(args.tile_n, args.tile_k,
                                           args.gemv_lanes)
        elif args.smallk_prefetch:
            from w2a16_gemm_cutedsl.gemv_smallk_prefetch import IQ2XSSmallKPrefetchGemv
            launch = IQ2XSSmallKPrefetchGemv(args.tile_n, args.tile_k,
                                             args.gemv_lanes)
        else:
            launch = IQ2XSSmallKGemv(args.tile_n, args.tile_k, args.gemv_lanes)
    elif args.compact_gemv:
        from w2a16_gemm_cutedsl.gemv_compact import IQ2XSCompactGemv
        launch = IQ2XSCompactGemv(args.tile_n,
                                  args.slices,
                                  args.tile_k,
                                  prefetch=args.unroll,
                                  pair_selectors=args.pair_selectors)
    elif args.normal:
        from w2a16_gemm_cutedsl.umma_normal import DenseNormalUmmaKernel
        launch = DenseNormalUmmaKernel(stages=args.stages, unroll=args.unroll)
    elif args.cooperative:
        from w2a16_gemm_cutedsl.umma_cooperative import DenseCooperativeUmmaKernel
        launch = DenseCooperativeUmmaKernel(
            args.tile_m,
            1,
            stages=args.stages,
            unroll=args.unroll,
            cluster_size=args.cluster_size,
            warp_arrivals=args.warp_arrivals,
            qcache=args.qcache,
            replicas=args.lut_replicas,
            epilogue=args.epilogue,
            epilogue_16x64=args.epilogue_16x64,
            epilogue_full_tile=args.epilogue_full_tile,
            prefetch_qbase=args.prefetch_qbase,
            prefetch_k=args.tile_k,
            producer_warps=args.producer_warps,
            epilogue_warps=args.epilogue_warps,
            leader_wait=args.leader_wait,
            tail_granularity=args.tail_granularity,
            prefetch_slots=args.prefetch_slots,
            pad_n=args.pad_n,
            record_span=args.record_span,
            compact_lut=args.compact_lut,
            qcache_swizzle=args.qcache_swizzle)
    elif args.tma:
        from w2a16_gemm_cutedsl.umma_tma import DenseTmaUmmaKernel
        launch = DenseTmaUmmaKernel(args.tile_m,
                                    args.slices,
                                    stages=args.stages,
                                    unroll=args.unroll,
                                    replicas=args.lut_replicas)
    elif args.umma:
        from w2a16_gemm_cutedsl.umma_kernel import DenseUmmaKernel
        if args.tile_m > 256:
            from w2a16_gemm_cutedsl.umma_pipeline import DensePipelineUmmaKernel
            launch = DensePipelineUmmaKernel(args.tile_m)
        else:
            launch = DenseUmmaKernel(args.tile_m,
                                     args.slices,
                                     args.ragged,
                                     byteplane=args.byteplane)
    else:
        launch = DenseLaunch(args.tile_m, args.tile_n, args.tile_k,
                             args.slices, args.packing, args.raster_n)
    types = (cutlass.BFloat16, cutlass.Uint8, cutlass.Uint8, cutlass.Uint8,
             cutlass.BFloat16, cutlass.Float32)
    program = cute.compile(
        launch,
        *(aot_placeholders.make_ptr(t) for t in types),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda.CUstream(0),
        options=aot_placeholders.compile_options(
            '--opt-level=2' if args.tile_n == 4 else '--opt-level=3'))
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    program.export_to_c(file_path=args.output_dir,
                        file_name=args.file_name,
                        function_prefix=args.function_prefix)


if __name__ == '__main__':
    main()
