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

from __future__ import annotations

import pytest


def test_resolve_video_cfg_precedence():
    """Video sizing prefers vision_config, then top level, then the default;
    export and the runtime model build share this so their T agree."""
    pytest.importorskip("torch")
    from tensorrt_edgellm.models.nemotron_omni.modeling_nemotron_omni_visual import \
        resolve_video_cfg

    # vision_config wins over a stale top-level value (official checkpoint).
    cfg = {
        "video_temporal_patch_size": 2,
        "vision_config": {
            "video_temporal_patch_size": 4
        },
    }
    assert resolve_video_cfg(cfg, "video_temporal_patch_size", None) == 4
    # top-level fallback when vision_config omits the key (older artifact).
    assert resolve_video_cfg({"video_target_num_patches": 2048},
                             "video_target_num_patches", 1024) == 2048
    # default when neither level carries it.
    assert resolve_video_cfg({}, "video_maintain_aspect_ratio", True) is True
    # vision_config present but missing the key -> top level / default.
    assert resolve_video_cfg({"vision_config": {}}, "video_target_num_patches",
                             1024) == 1024
