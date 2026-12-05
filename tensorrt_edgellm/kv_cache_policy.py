# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Storage capability and reservation geometry shared by model frontends."""


def layer_capacity(layer_type: str,
                   window: int,
                   role: str,
                   *,
                   shares_target: bool = False,
                   diffusion: bool = False,
                   kv_dtype: str = "fp16") -> int:
    """Return the bounded-capable window, or zero for a full-storage layer."""
    if kv_dtype not in ("fp16", "fp8"):
        raise ValueError(f"Unsupported KV cache dtype: {kv_dtype}")
    if shares_target and role != "draft":
        raise ValueError("Only an assistant draft can borrow target KV")
    if diffusion or window <= 0 or layer_type != "sliding_attention":
        return 0
    return 0 if role == "draft" and not shares_target else window


def bounded_pool_pages(window: int,
                       batch_size: int,
                       verify_tokens: int = 1,
                       publication_lag: int = 0,
                       page_size: int = 128) -> int:
    """Reserve two retained images with one replay-halo page and a proposal span."""
    if min(window, batch_size, verify_tokens,
           page_size) <= 0 or publication_lag < 0:
        raise ValueError(
            "Bounded SWA geometry must be positive with nonnegative lag")
    window_pages = (window + page_size - 1) // page_size
    lag_pages = (publication_lag + page_size - 1) // page_size
    proposal_pages = (verify_tokens + page_size - 1) // page_size
    private_pages = 2 * (window_pages + 2 + lag_pages) + proposal_pages
    total_pages = batch_size * private_pages
    max_int32 = 2**31 - 1
    if private_pages > max_int32 // page_size or total_pages > max_int32 // 2:
        raise ValueError("Bounded SWA geometry exceeds int32 addressability")
    return total_pages
