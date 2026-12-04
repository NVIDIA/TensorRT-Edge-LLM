# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 by the b12x authors.
# SPDX-License-Identifier: Apache-2.0
# Derived from b12x 2cc7f66aaef76a9c7cbb660a1efb865cf3f26c88.
"""Prepare owned dense IQ2_XXS storage before inference or graph capture."""
import torch

from cutedsl_utils import iq2_xxs


def make_lookup_table(device):
    """Return the 4 KiB BF16 magnitude table on the requested device."""
    packed = torch.tensor(list(iq2_xxs.IQ2_XXS_GRID_2BIT), dtype=torch.uint8)
    codes = torch.stack(tuple((packed >> shift) & 3 for shift in (0, 2, 4, 6)),
                        1)
    magnitudes = torch.tensor((8, 25, 43, 0), dtype=torch.bfloat16)
    return magnitudes[codes.long()].reshape(256, 8).to(device).contiguous()


def pack_weights(blocks):
    """Retile uint8 [N,K/256,66] blocks without modifying or expanding them.

    Returns owned payload bytes [N/B,K/256,B,64] and base bytes [K/256,N,2].
    B is 128 when N is divisible by 128, otherwise 8. CPU preparation is
    supported for fixtures; CUDA preparation must complete before capture.
    """
    if (blocks.dtype != torch.uint8 or blocks.ndim != 3
            or blocks.shape[-1] != 66 or min(blocks.shape) <= 0
            or blocks.shape[0] % 8):
        raise ValueError(
            'Expected uint8 [N,K/256,66], positive dimensions and N divisible by 8'
        )
    if not blocks.is_contiguous():
        raise ValueError('IQ2_XXS blocks must be contiguous')
    if blocks.is_cuda:
        with torch.cuda.device(blocks.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    'IQ2_XXS packing must finish before capture')
    n, kb, _ = blocks.shape
    bases = blocks[..., :2].contiguous()
    if not torch.isfinite(bases.view(torch.float16)).all().item():
        raise ValueError('IQ2_XXS bases must be finite')
    packing = 128 if n % 128 == 0 else 8
    values = blocks[..., 2:].reshape(n // packing, packing, kb,
                                     64).permute(0, 2, 1, 3).contiguous()
    return values, bases.permute(1, 0, 2).contiguous()
