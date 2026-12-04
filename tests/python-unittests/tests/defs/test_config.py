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
from defs.config import ModelType, TaskType
from defs.config import TestConfig as _TestConfig
from defs.model_test_config import ModelTest


def _public_environment(tmp_path):
    """Create a test environment without a managed model root."""
    return EnvironmentConfig(
        llm_sdk_dir=str(tmp_path / "source"),
        llm_models_dir=None,
        edgellm_data_dir=None,
        onnx_dir=str(tmp_path / "onnx"),
        engine_dir=str(tmp_path / "engines"),
        build_dir=str(tmp_path / "build"),
        test_log_dir=str(tmp_path / "logs"),
        trt_package_dir=str(tmp_path / "tensorrt"),
    )


def _public_model_test(task_type):
    """Create a model case whose checkpoint is a Hugging Face ID."""
    parameters = {
        "model_name": "Qwen3-0.6B",
        "checkpoint_dir": "Qwen/Qwen3-0.6B",
        "llm_precision": "fp16",
    }
    if task_type == TaskType.CHECKPOINT_BUILD:
        parameters.update({
            "max_kv_cache_capacity": 1024,
            "max_input_len": 1024,
            "max_batch_size": 1,
            "test_case": "llm_basic",
        })
    return ModelTest(
        node="unused",
        platform="l0_e2e_a30",
        case_id="Qwen3-0.6B/public",
        model_type="llm",
        model_parameters=parameters,
        requirements={},
    )


@pytest.mark.parametrize("task_type",
                         [TaskType.EXPORT, TaskType.CHECKPOINT_BUILD])
def test_explicit_model_id_does_not_require_a_model_root(tmp_path, task_type):
    """An explicit model ID satisfies export and direct-build validation."""
    config = _TestConfig.from_param_string(
        _public_model_test(task_type),
        ModelType.LLM,
        task_type,
        _public_environment(tmp_path),
    )

    assert config.checkpoint_dir == "Qwen/Qwen3-0.6B"
    assert config.llm_models_dir is None


def test_legacy_case_without_model_id_still_requires_a_model_root(tmp_path):
    """A legacy encoded case still requires LLM_MODELS_DIR."""
    with pytest.raises(ValueError, match="LLM_MODELS_DIR"):
        _TestConfig.from_param_string(
            "Qwen3-0.6B-fp16",
            ModelType.LLM,
            TaskType.CHECKPOINT_BUILD,
            _public_environment(tmp_path),
        )


@pytest.mark.parametrize("model_name",
                         ["gemma-4-12B-it", "gemma-4-12B-it-NVFP4"])
def test_dflash_drafts_keep_separate_base_exports(tmp_path, model_name):
    """Gemma drafts cannot overwrite each other's base ONNX export."""
    config = _TestConfig(param_str="unused",
                         model_name=model_name,
                         model_type=ModelType.LLM,
                         task_type=TaskType.BUILD,
                         llm_precision="nvfp4",
                         lm_head_precision="fp16",
                         is_dflash=True,
                         onnx_dir=str(tmp_path),
                         draft_model_id="block7")
    block7 = config.get_llm_onnx_dir()
    config.draft_model_id = "zlab"
    zlab = config.get_llm_onnx_dir()

    assert block7 != zlab
    assert block7.endswith("/llm-base-dflash-block7-nvfp4-fp16")
    assert zlab.endswith("/llm-base-dflash-zlab-nvfp4-fp16")
    config.is_dflash_tree = True
    assert config.get_llm_onnx_dir() == zlab


@pytest.mark.parametrize("is_dflash2", [False, True])
def test_other_dflash_models_preserve_base_export_names(tmp_path, is_dflash2):
    """Single-draft models retain their DFlash or DFlash2 base directory."""
    config = _TestConfig(param_str="unused",
                         model_name="Muse-Glimmer-NVFP4",
                         model_type=ModelType.LLM,
                         task_type=TaskType.BUILD,
                         llm_precision="nvfp4",
                         lm_head_precision="fp16",
                         is_dflash=True,
                         is_dflash2=is_dflash2,
                         onnx_dir=str(tmp_path),
                         draft_model_id="muse")
    variant = "dflash2" if is_dflash2 else "dflash"
    chain = config.get_llm_onnx_dir()

    assert chain.endswith(f"/llm-base-{variant}-nvfp4-fp16")
    config.is_dflash_tree = True
    assert config.get_llm_onnx_dir() == chain
