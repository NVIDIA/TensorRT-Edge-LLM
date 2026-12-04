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
"""LFM2 standalone convolution descriptors for the shared C++ runtime."""


def update_llm_config(out: dict, root: dict, config, args) -> None:
    out["num_attention_layers"] = config.num_attn_layers
    out["num_conv_only_layers"] = config.layer_types.count("conv")
    out["num_linear_attn_layers"] = 0
    out["use_rope"] = True
    for index, kind in enumerate(config.layer_types):
        if kind == "conv":
            out["layers"][index]["states"] = [{
                "kind":
                "conv",
                "shape":
                [config.hidden_size, config.raw_component["conv_L_cache"]],
                "dtype":
                "fp16",
            }]
    out["layer_types"] = list(config.layer_types)
    out["kv_layer_configs"] = [entry.get("kv") for entry in out["layers"]]
