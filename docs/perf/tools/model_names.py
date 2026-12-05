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
"""One canonical name per model.

Release tables and benchmark outputs name the same model in different ways: with a vendor prefix, with the precision
or the text-only mode appended, or with a renamed checkpoint. The explorer filters by model name, so every importer maps
names through canonical() and the precision stays in its own field.
"""
import re

ALIASES = {
    "Nemotron-3-Nano-4B": "NVIDIA-Nemotron-3-Nano-4B",
    "NVIDIA-Nemotron-3-Nano-4B-NVFP4": "NVIDIA-Nemotron-3-Nano-4B",
    "nemotron-omni-ea": "Nemotron-3-Nano-Omni-30B-A3B-Reasoning",
    "nemotron-omni-ea-NVFP4": "Nemotron-3-Nano-Omni-30B-A3B-Reasoning",
    "Nemotron-3-Nano-Omni-30B-A3B": "Nemotron-3-Nano-Omni-30B-A3B-Reasoning",
    "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4":
    "Nemotron-3-Nano-Omni-30B-A3B-Reasoning",
    "nvidia-Gemma-4-26B-A4B": "gemma-4-26B-A4B-it",
    "nvidia-Gemma-4-31B-IT": "gemma-4-31B-it",
    "Qwen3-30B-A3B-GPTQ-Int4": "Qwen3-30B-A3B",
    "Qwen3-30B-A3B-NVFP4": "Qwen3-30B-A3B",
    "Qwen3-VL-4B-Instruct-NVFP4": "Qwen3-VL-4B-Instruct",
}


def canonical(name):
    name = name.strip()
    name = ALIASES.get(name, name)
    # "<model>-LLM" is the text-only build of a VLM checkpoint; the Kind field already says LLM
    name = re.sub(r"^(Qwen3\.5-[^-]+(?:-A3B)?)-LLM$", r"\1", name)
    # the precision belongs in the Precision field, not in the model name
    return re.sub(r"-(INT4-AWQ|NVFP4|GPTQ-Int4)$", "", name)
