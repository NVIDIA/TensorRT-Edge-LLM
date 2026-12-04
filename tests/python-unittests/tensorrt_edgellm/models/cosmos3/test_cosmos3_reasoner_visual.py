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

import pytest


def test_checkpoint_patch_projection_matches_hwc_inputs():
    """Exported patch projection preserves HF/direct-builder HWC semantics."""
    torch = pytest.importorskip("torch")
    from tensorrt_edgellm.models.cosmos3_reasoner import \
        modeling_cosmos3_reasoner_visual as cosmos3_visual

    model = torch.nn.Module()
    model.visual = torch.nn.Module()
    model.visual.embeddings = torch.nn.Module()
    model.visual.embeddings.patch_embedding = torch.nn.Linear(12, 2)
    weight = torch.tensor(
        [[1., 2., 4., 8., 16., 32., 3., 6., 9., 5., 10., 15.],
         [7., 3., 1., 9., 2., 5., 4., 8., 6., 10., 12., 11.]])
    bias = torch.tensor([0.5, -1.5])
    patches = torch.tensor(
        [[1., 3., 7., 2., 5., 11., 4., 9., 13., 6., 10., 17.],
         [2., 0., 3., 5., 1., 4., 7., 6., 8., 9., 11., 10.]])
    prefix = "model.visual.embeddings.patch_embedding"
    cosmos3_visual.load_cosmos3_reasoner_visual_weights(
        model, {
            prefix + ".weight": weight.clone(),
            prefix + ".bias": bias.clone(),
        })
    expected = torch.nn.functional.linear(patches, weight, bias)
    actual = model.visual.embeddings.patch_embedding(patches)
    torch.testing.assert_close(actual, expected)
