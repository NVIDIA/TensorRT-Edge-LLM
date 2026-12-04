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
"""LFM3-VL component selection and FP16 build contract."""
from ...core import contracts
from ..lfm3 import configuration as lfm3


def component_config(root: dict, component: contracts.Component) -> dict:
    if component == contracts.Component.LLM:
        return root["text_config"]
    if component == contracts.Component.VISUAL:
        config = root["vision_config"]
        if (config["conv_kernel_size"] != 3
                or config["spatial_merge_size"] != 2
                or root["downsample_factor"] != 2
                or root["projector_hidden_act"] != "gelu"
                or len(config["layer_types"]) != config["num_hidden_layers"]
                or set(config["layer_types"]) - {"conv", "full_attention"}):
            raise ValueError(
                "LFM3-VL requires 3x3 spatial convolution, 2x2 merging, and GELU projection"
            )
        if root.get("quantization_config") or config.get(
                "quantization_config"):
            raise ValueError("LFM3-VL vision supports FP16 checkpoints only")
        return config
    raise ValueError(f"LFM3-VL has no {component.value} configuration")


prepare_text_config = lfm3.prepare_text_config
update_device_config = lfm3.update_device_config
validate_build = lfm3.validate_build
