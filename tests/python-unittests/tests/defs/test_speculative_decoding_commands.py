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

import pytest
from conftest import EnvironmentConfig
from defs.config import ModelType, TaskType, TestConfig
from defs.utils.command_generation import generate_build_commands

_GEMMA4_MTP_BUILD_PARAM = (
    "gemma-4-E2B-it-fp16-mxsl2048-mtp-mxbs2-mxil1024-mxkvp64")


def _environment(tmp_path):
    return EnvironmentConfig(llm_sdk_dir=".",
                             llm_models_dir="/models",
                             edgellm_data_dir="/data",
                             onnx_dir="/onnx",
                             engine_dir="/engine",
                             build_dir="/build",
                             test_log_dir=str(tmp_path),
                             trt_package_dir="/trt")


def _config(param, task_type, tmp_path):
    return TestConfig.from_param_string(param,
                                        ModelType.LLM,
                                        task_type,
                                        _environment(tmp_path),
                                        validate_environment=False)


def test_spec_build_commands_apply_kv_pool_pages_to_base_and_draft(tmp_path):
    # Given paired target/assistant builds, when generating commands, then both
    # receive the same nondefault physical pool and verification reservation.
    config = _config(f"{_GEMMA4_MTP_BUILD_PARAM}-mvts64", TaskType.BUILD,
                     tmp_path)

    commands = generate_build_commands(config, {"llm_build": "llm_build"})

    assert len(commands) == 2
    assert all("--maxKVPoolPages=64" in command for command, _ in commands)
    assert all("--maxSpecVerifyTokens=64" in command
               for command, _ in commands)


@pytest.mark.parametrize("route", ["inference", "bench", "direct"])
@pytest.mark.parametrize("mode", ["dspark", "dflash", "jetspec"])
def test_block_commands_leave_proposal_depth_to_checkpoint(
        tmp_path, monkeypatch, route, mode):
    # Given a block draft whose one backbone call produces multiple proposals,
    # When constructing any runtime command, Then preserve checkpoint-derived P.
    from defs import test_builder_pipeline
    from defs.utils import command_generation

    config = _config(
        "Qwen3-4B-Instruct-2507-nvfp4-mxsl2048-dspark-block7-fp16-"
        "mxbs1-mxil1024-mvts8-mdts7-llm_basic", TaskType.INFERENCE, tmp_path)
    config.is_dspark = mode == "dspark"
    config.is_dflash = mode == "dflash"
    config.is_jetspec = mode == "jetspec"
    if route == "direct":
        monkeypatch.setattr(config, f"get_{mode}_draft_model_dir",
                            lambda: "/models/draft")
        command = test_builder_pipeline._runtime_command(
            config, "/models/target", "/engine",
            {"llm_inference": "llm_inference"},
            "tests/test_cases/llm_basic.json")
    else:
        generator = (command_generation.generate_inference_commands
                     if route == "inference" else
                     command_generation.generate_e2e_bench_commands)
        command = generator(config, {"llm_inference": "llm_inference"})[0][0]
    assert not any(arg.startswith("--specProposalTokens=") for arg in command)
