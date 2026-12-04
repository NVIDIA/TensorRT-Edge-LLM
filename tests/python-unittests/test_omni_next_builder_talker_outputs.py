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

from types import SimpleNamespace

import pytest

from tensorrt_edgellm.builder.models.qwen3_omni_next.modeling_qwen3_omni_next_text import \
    talker_outputs

LAYERS = 4


def _outputs(mtp_base, accept_hidden_layer):
    normed = object()
    layers = [object() for _ in range(LAYERS)]
    cfg = SimpleNamespace(mtp_base=mtp_base,
                          accept_hidden_layer=accept_hidden_layer)
    return talker_outputs(cfg, normed, layers), normed, layers


def test_a_thinker_feeds_the_talker_its_accept_layer():
    """A non-speculative Thinker's hidden_states is the accept layer's pre-norm output."""
    outputs, _, layers = _outputs(mtp_base=False, accept_hidden_layer=2)

    assert outputs.keys() == {"hidden_states"}
    assert outputs["hidden_states"] is layers[1]


@pytest.mark.parametrize("accept_hidden_layer", [-1, 0, LAYERS + 1])
def test_a_thinker_without_an_accept_layer_feeds_its_final_norm(
        accept_hidden_layer):
    """With no accept layer in range, a non-speculative Thinker's hidden_states is the post-norm output."""
    outputs, normed, _ = _outputs(mtp_base=False,
                                  accept_hidden_layer=accept_hidden_layer)

    assert outputs.keys() == {"hidden_states"}
    assert outputs["hidden_states"] is normed


def test_an_mtp_base_feeds_the_talker_its_accept_layer_beside_the_draft_feed():
    """An MTP base keeps hidden_states post-norm for the draft and gives the Talker accept_hidden_states."""
    outputs, normed, layers = _outputs(mtp_base=True,
                                       accept_hidden_layer=LAYERS)

    assert outputs.keys() == {"hidden_states", "accept_hidden_states"}
    assert outputs["hidden_states"] is normed
    assert outputs["accept_hidden_states"] is layers[LAYERS - 1]


@pytest.mark.parametrize("accept_hidden_layer", [-1, 0, LAYERS + 1])
def test_an_mtp_base_without_an_accept_layer_emits_only_the_draft_feed(
        accept_hidden_layer):
    """An MTP base with no accept layer in range emits no second output that would alias the first."""
    outputs, normed, _ = _outputs(mtp_base=True,
                                  accept_hidden_layer=accept_hidden_layer)

    assert outputs.keys() == {"hidden_states"}
    assert outputs["hidden_states"] is normed
