# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AOT export of the small-M tensor-core IQ2_XXS GEMM (gemv_mma.IQ2XSMmaSmallM).

Same host conventions as export_gemm.py: --output_dir/--file_name/--function_prefix are injected by
build_cutedsl.py; the exported wrapper takes (input, values, bases, lookup, output, scratch, m, n/128, k/256,
stream) where `lookup` is the 2 KB pair-selector table prepared by the runner at model load.
"""
import argparse
import pathlib

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutedsl_utils import aot_placeholders
from w2a16_gemm_cutedsl.gemv_mma import IQ2XSMmaSmallM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--file_name', required=True)
    parser.add_argument('--function_prefix', required=True)
    parser.add_argument('--warps', type=int, choices=(4, 8), required=True)
    parser.add_argument('--slices', type=int, choices=(1, 2, 4, 8), required=True)
    parser.add_argument('--tile_k', type=int, required=True)
    parser.add_argument('--cluster_reduce', type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    valid = (args.warps, args.slices, args.tile_k, args.cluster_reduce) in ((8, 8, 6144, 0), (8, 2, 4096, 1))
    if not valid:
        raise SystemExit('unsupported small-M MMA configuration (qualified: 8/8/6144/0 and 8/2/4096/1)')
    launch = IQ2XSMmaSmallM(warps=args.warps, slices=args.slices, max_k=args.tile_k,
                            cluster_reduce=bool(args.cluster_reduce))
    types = (cutlass.BFloat16, cutlass.Uint8, cutlass.Uint8, cutlass.Uint8, cutlass.BFloat16, cutlass.Float32)
    program = cute.compile(launch, *(aot_placeholders.make_ptr(t) for t in types), cutlass.Int32(1),
                           cutlass.Int32(1), cutlass.Int32(1), cuda.CUstream(0),
                           options=aot_placeholders.compile_options('--opt-level=3'))
    pathlib.Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    program.export_to_c(file_path=args.output_dir, file_name=args.file_name, function_prefix=args.function_prefix)


if __name__ == '__main__':
    main()
