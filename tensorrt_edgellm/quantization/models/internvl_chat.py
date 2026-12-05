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
"""Quantization request restrictions for provider-original InternVL."""

from typing import Optional


def validate_quantization(*methods: Optional[str]) -> None:
    """Direct original-layout FP8 requests to the HF-native checkpoint."""
    if any(method and "fp8" in method.lower() for method in methods):
        raise ValueError(
            "FP8 is not supported for model_type='internvl_chat' "
            "(for example, OpenGVLab/InternVL3-1B). Use an HF-native "
            "'internvl' checkpoint such as OpenGVLab/InternVL3-1B-hf "
            "for FP8 quantization.")
