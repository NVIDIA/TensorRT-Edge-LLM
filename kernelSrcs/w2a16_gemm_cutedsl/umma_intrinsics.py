# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PTX primitives for the SM110 W2A16 UMMA kernels."""

import cutlass
from cutlass import cutlass_dsl
from cutlass._mlir.dialects import llvm


@cutlass_dsl.dsl_user_op
def ptx(code, constraints, operands=(), results=(), *, loc=None, ip=None):
    """Emit a typed PTX primitive, preserving memory and instruction ordering."""
    types = {
        'u32': (cutlass_dsl.T.i32, cutlass.Uint32),
        'u64': (cutlass_dsl.T.i64, cutlass.Uint64),
        'f32': (cutlass_dsl.T.f32, cutlass.Float32)
    }
    result_types = [types[name][0]() for name in results]
    result_type = None
    if len(results) == 1:
        result_type = result_types[0]
    elif results:
        result_type = llvm.StructType.get_literal(result_types)
    value = llvm.inline_asm(
        result_type,
        [operand.ir_value(loc=loc, ip=ip) for operand in operands],
        code,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip)
    if len(results) == 1:
        return types[results[0]][1](value)
    return tuple(types[name][1](llvm.extractvalue(
        result_types[index], value, [index], loc=loc, ip=ip))
                 for index, name in enumerate(results))


@cutlass_dsl.dsl_user_op
def decode_record(grids,
                  controls,
                  base,
                  lut,
                  compact_lut=False,
                  replicas=1,
                  reuse_selectors=False,
                  *,
                  loc=None,
                  ip=None):
    """Decode an IQ2_XXS K32 record to sixteen packed BF16 pairs."""
    code = """{
    .reg .b16 dh, unused;
    .reg .f32 scale, factor, p8, p25, p43;
    .reg .b32 palette0, palette1, grid, signs, parity, lo, hi, selector, bits;
    mov.b32 {dh, unused}, $18;
    cvt.f32.f16 scale, dh;
    shr.u32 bits, $17, 28;
    """
    if compact_lut:
        # FP16 times (2*n+1) is exact in FP32; the coefficients fold the original /8.
        code += """
    mad.lo.u32 bits, bits, 2, 1;
    cvt.rn.f32.u32 factor, bits;
    mul.f32 scale, scale, factor;
    mov.f32 p8, scale;
    mul.f32 p25, scale, 0f40480000;
    mul.f32 p43, scale, 0f40ac0000;
    """
    else:
        code += """
    cvt.rn.f32.u32 factor, bits;
    add.f32 factor, factor, 0f3f000000;
    mul.f32 scale, scale, factor;
    mul.f32 scale, scale, 0f3e800000;
    mul.f32 p8, scale, 0f41000000;
    mul.f32 p25, scale, 0f41c80000;
    mul.f32 p43, scale, 0f422c0000;
    """
    code += """
    cvt.rn.bf16x2.f32 palette0, p25, p8;
    cvt.rn.bf16x2.f32 palette1, p43, p43;
    """
    if replicas > 1:
        assert replicas in (4, 16)
        code += f".reg .b32 lane; mov.u32 lane, %laneid; and.b32 lane, lane, {replicas - 1};"
    for sub in range(4):
        code += f"""
        bfe.u32 grid, $16, {sub*8}, 8;
        bfe.u32 signs, $17, {sub*7}, 7;
        popc.b32 parity, signs;
        """
        if not compact_lut:
            code += 'and.b32 parity, parity, 1;'
        code += """
        mad.lo.u32 signs, parity, 128, signs;
        """
        if compact_lut and replicas > 1:
            code += f"""
        mad.lo.u32 bits, grid, {replicas * 4}, $19;
        mad.lo.u32 bits, lane, 4, bits;
        ld.shared.u32 lo, [bits];
        """
        elif compact_lut:
            code += """
        mad.lo.u32 bits, grid, 4, $19;
        ld.shared.u32 lo, [bits];
        """
        elif replicas > 1:
            code += f"""
        mad.lo.u32 bits, grid, {replicas * 8}, $19;
        mad.lo.u32 bits, lane, 8, bits;
        ld.shared.u32 lo, [bits];
        ld.shared.u32 hi, [bits+4];
        """
        else:
            code += """
        mad.lo.u32 bits, grid, 8, $19;
        ld.shared.u32 lo, [bits];
        ld.shared.u32 hi, [bits+4];
        """
        if compact_lut and reuse_selectors:
            code += """
        shr.u32 hi, lo, 16;
        prmt.b32 hi, 0x00543210, 0, hi;
        prmt.b32 lo, 0x00543210, 0, lo;
        """
        for pair in range(4):
            if compact_lut and not reuse_selectors:
                code += f"""
            shr.u32 selector, lo, {pair*8};
            prmt.b32 selector, 0x00543210, 0, selector;
            """
            else:
                code += f"shr.u32 selector, {'lo' if pair < 2 else 'hi'}, {(pair%2)*16};"
            code += f"""
            prmt.b32 ${sub*4+pair}, palette0, palette1, selector;
            """
            if compact_lut:
                code += f'mul.lo.u32 bits, signs, {hex(0x40008000 >> (pair*2))};'
            else:
                code += f"""
            shr.u32 bits, signs, {pair*2};
            mul.lo.u32 bits, bits, 0x40008000;
            """
            code += f"""
            lop3.b32 ${sub*4+pair}, ${sub*4+pair}, bits, 0x80008000, 0x78;
            """
    code += '}'
    return ptx(code,
               ','.join(['=&r'] * 16 + ['r'] * 4),
               (cutlass.Uint32(grids), cutlass.Uint32(controls),
                cutlass.Uint32(base), cutlass.Uint32(lut)), ('u32', ) * 16,
               loc=loc,
               ip=ip)


@cutlass_dsl.dsl_user_op
def decode_record_byteplane(grids, controls, base, lut, *, loc=None, ip=None):
    """Decode four BF16 values at a time from the compact selector table."""
    code = """{
    .reg .b16 dh, unused;
    .reg .f32 scale, factor, p8, p25, p43;
    .reg .b32 palette0, palette1, lowpal, highpal, grid, signs, parity, packed, selector, bits, low4, high4, sign4;
    mov.b32 {dh, unused}, $18;
    cvt.f32.f16 scale, dh;
    shr.u32 bits, $17, 28;
    mad.lo.u32 bits, bits, 2, 1;
    cvt.rn.f32.u32 factor, bits;
    mul.f32 scale, scale, factor;
    mov.f32 p8, scale;
    mul.f32 p25, scale, 0f40480000;
    mul.f32 p43, scale, 0f40ac0000;
    cvt.rn.bf16x2.f32 palette0, p25, p8;
    cvt.rn.bf16x2.f32 palette1, p43, p43;
    prmt.b32 lowpal, palette0, palette1, 0x6420;
    prmt.b32 highpal, palette0, palette1, 0x7531;
    """
    for sub in range(4):
        code += f"""
        bfe.u32 grid, $16, {sub*8}, 8;
        bfe.u32 signs, $17, {sub*7}, 7;
        popc.b32 parity, signs;
        mad.lo.u32 signs, parity, 128, signs;
        mad.lo.u32 bits, grid, 4, $19;
        """
        code += 'ld.shared.u32 packed, [bits];'
        for part in range(2):
            code += f"""
            shr.u32 selector, packed, {part*16};
            prmt.b32 low4, lowpal, 0, selector;
            prmt.b32 high4, highpal, 0, selector;
            bfe.u32 bits, signs, {part*4}, 4;
            mul.lo.u32 sign4, bits, 0x10204080;
            lop3.b32 high4, high4, sign4, 0x80808080, 0x78;
            prmt.b32 ${sub*4+part*2}, low4, high4, 0x5140;
            prmt.b32 ${sub*4+part*2+1}, low4, high4, 0x7362;
            """
    code += '}'
    return ptx(code,
               ','.join(['=&r'] * 16 + ['r'] * 4),
               (cutlass.Uint32(grids), cutlass.Uint32(controls),
                cutlass.Uint32(base), cutlass.Uint32(lut)), ('u32', ) * 16,
               loc=loc,
               ip=ip)
