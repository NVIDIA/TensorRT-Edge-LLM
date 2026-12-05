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
"""LFM3-VL language wrappers and provider-named visual parameters."""
from ..lfm3 import weights as lfm3


def resolve_candidates(name: str, *, component: str, spec_type: str,
                       spec_role: str, quant_type: str):
    if component != "llm":
        return ()
    names = (name, *lfm3.resolve_candidates(name,
                                            component=component,
                                            spec_type=spec_type,
                                            spec_role=spec_role,
                                            quant_type=quant_type))
    candidates = [
        "model.language_model." + item[len("model."):] for item in names
        if item.startswith("model.")
    ]
    if name == "lm_head.weight":
        candidates.append("model.language_model.embed_tokens.weight")
    return tuple(candidates)


def normalize_checkpoint_name(name: str) -> str:
    prefix = "model.language_model."
    return name[len(prefix):] if name.startswith(prefix) else name
