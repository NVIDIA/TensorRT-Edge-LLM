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
"""LFM3 provider aliases; attention tensor names already match the checkpoint."""


def resolve_candidates(name: str, *, component: str, spec_type: str,
                       spec_role: str, quant_type: str):
    aliases = (
        (".feed_forward.gate_proj.", ".feed_forward.w1."),
        (".feed_forward.up_proj.", ".feed_forward.w3."),
        (".feed_forward.down_proj.", ".feed_forward.w2."),
        ("model.norm.", "model.embedding_norm."),
    )
    for source, target in aliases:
        if source in name:
            return (name.replace(source, target), )
    return ()
