# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
"""Gemma4 conversion request, revision, and tokenizer contract."""

from __future__ import annotations

import importlib.metadata
import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from ...schema import (ConversionRequest, RevisionMismatch,
                       UnsupportedConversion)
from .tokenizer import validate_tokenizer_assets
from .variant import A4B_26B_IT_VARIANT, E2B_IT_VARIANT, VARIANTS

GEMMA_REVISION: Final = "0f7e7420e84c6789d96ba465608d2a008ecb443d"
GEMMA_REVISION_SHORT: Final = GEMMA_REVISION[:7]
HF_REVISIONS: Final = MappingProxyType({
    E2B_IT_VARIANT.name:
    "3e22461f65e89153144f8adb70e3b8c2cc9845a7",
    A4B_26B_IT_VARIANT.name:
    "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
})
SUPPORTED_VARIANT: Final = E2B_IT_VARIANT.name
SUPPORTED_VARIANTS: Final = tuple(VARIANTS)
SOURCE_DTYPE: Final = "float32"
TARGET_DTYPE: Final = "bfloat16"
SUPPORTED_DTYPE: Final = TARGET_DTYPE
ROUNDING_POLICY: Final = "round_to_nearest_even"


def _installed_gemma_revision() -> str | None:
    try:
        distribution = importlib.metadata.distribution("gemma")
    except importlib.metadata.PackageNotFoundError:
        return None
    direct_url = distribution.read_text("direct_url.json")
    if direct_url is None:
        return None
    try:
        metadata = json.loads(direct_url)
    except json.JSONDecodeError:
        return None
    vcs_info = metadata.get("vcs_info")
    if not isinstance(vcs_info, dict):
        return None
    commit_id = vcs_info.get("commit_id")
    return commit_id if isinstance(commit_id, str) else None


def check_installed_revision(expected_revision: str) -> None:
    """Verify the installed Gemma package source revision."""
    installed_revision = _installed_gemma_revision()
    if installed_revision != expected_revision:
        raise RevisionMismatch(
            "installed Gemma provenance does not match required revision "
            f"{expected_revision}; found {installed_revision or 'unknown'}")


@dataclass(frozen=True)
class Gemma4ConversionRequest(ConversionRequest):
    """Validated conversion request for one supported Gemma4 IT variant."""

    variant_name: str = SUPPORTED_VARIANT
    output_dtype: str = TARGET_DTYPE
    text_only: bool = True
    gemma_revision: str = GEMMA_REVISION

    def validate_family(self) -> None:
        """Validate Gemma4 tokenizer, representation, and provenance rules."""
        if self.variant_name not in SUPPORTED_VARIANTS:
            raise UnsupportedConversion(
                f"unsupported variant {self.variant_name!r}; "
                f"supported: {SUPPORTED_VARIANTS!r}")
        if self.output_dtype != TARGET_DTYPE or not self.text_only:
            raise UnsupportedConversion(
                "Gemma4 supports only canonical FP32 source to text-only BF16 target conversion"
            )
        if self.gemma_revision != GEMMA_REVISION:
            raise RevisionMismatch(
                f"Gemma revision {self.gemma_revision!r} does not match "
                f"pinned revision {GEMMA_REVISION!r}")
        check_installed_revision(GEMMA_REVISION)
        validate_tokenizer_assets(self.tokenizer_path)
