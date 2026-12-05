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

import json

import pytest

from tensorrt_edgellm.onnx import cli as export_cli


def test_dspark_cli_rejects_unknown_nemotron(tmp_path, capsys):
    from tensorrt_edgellm.onnx import cli as export_script

    # Given an unsupported Nemotron checkpoint and a DSpark CLI request.
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps({"model_type": "nemotron_unknown"}))
    # When the CLI validates the target, then it rejects the architecture.
    with pytest.raises(SystemExit):
        export_script.main(
            [str(checkpoint),
             str(tmp_path / "output"), "--dspark-base"])
    assert "Nemotron external" in capsys.readouterr().err


@pytest.mark.parametrize(("flag", "expected_mode"),
                         [("--eagle-base", "eagle3"),
                          ("--dflash-base", "dflash"),
                          ("--jetspec-base", "jetspec"),
                          ("--dspark-base", "dspark_onnx")])
def test_official_export_passes_external_speculative_producer_mode(
        tmp_path, capsys, monkeypatch, flag, expected_mode):
    """Protect producer-specific target validation in the official exporter."""
    from tensorrt_edgellm.onnx import cli as export_script

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"model_type":
                                                        "qwen3"}))

    def validate(config, *, mode):
        assert config["model_type"] == "qwen3"
        raise ValueError(f"validated mode={mode}")

    monkeypatch.setattr(export_script.checkpoint_utils,
                        "validate_external_speculative_target", validate)

    # Given an official external-spec export request, when target validation
    # runs, then the producer is identified explicitly at the API boundary.
    with pytest.raises(SystemExit):
        export_script.main([str(checkpoint), str(tmp_path / "output"), flag])
    assert f"validated mode={expected_mode}" in capsys.readouterr().err


@pytest.mark.parametrize("options,diagnostic", [
    (["--externalize-weights", "lm_head"
      ], "--externalize-weights is not supported with --tp-size > 1"),
    (["--eagle-base"
      ], "Tensor-parallel speculative decoding export is not supported"),
])
def test_tp_export_rejects_unsupported_artifact_modes(tmp_path, capsys,
                                                      options, diagnostic):
    """Unsupported TP combinations produce a usage error identifying the conflict."""
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"model_type":
                                                        "llama"}),
                                            encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        export_cli.main([
            str(checkpoint),
            str(tmp_path / "output"), "--tp-size", "2", *options
        ])

    assert exc.value.code == 2
    assert diagnostic in capsys.readouterr().err
