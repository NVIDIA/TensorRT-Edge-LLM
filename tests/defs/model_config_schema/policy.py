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
"""Shared ONNX workflows and checkpoint-name precision rules."""

from pathlib import Path
from typing import Any

ONNX_EXPORT_PLATFORM = {
    "l0_e2e_a30_trtrtx": "l0_onnx_export_1",
    "l0_e2e_b100": "l0_onnx_export_2",
    "l0_e2e_drive_thor": "l0_onnx_export_1",
    "l0_e2e_orin": "l0_onnx_export_1",
    "l0_e2e_rtx5080": "l0_onnx_export_2",
    "l0_e2e_spark": "l0_onnx_export_2",
    "l0_e2e_multi_device": "l0_onnx_export_1",
}
PIPELINE_NODES = {
    "llm": (
        "tests/defs/test_llm_pipeline.py::TestLLMPipeline::test_engine_build",
        "tests/defs/test_llm_pipeline.py::TestLLMPipeline::test_inference",
    ),
    "vlm": (
        "tests/defs/test_vlm_pipeline.py::TestVLMPipeline::test_engine_build",
        "tests/defs/test_vlm_pipeline.py::TestVLMPipeline::test_inference",
    ),
    "asr": (
        "tests/defs/test_audio_pipeline.py::TestASRPipeline::test_engine_build",
        "tests/defs/test_audio_pipeline.py::TestASRPipeline::test_inference",
    ),
    "tts": (
        "tests/defs/test_audio_pipeline.py::TestTTSPipeline::test_engine_build",
        "tests/defs/test_audio_pipeline.py::TestTTSPipeline::test_inference",
    ),
    "vla": (
        "tests/defs/test_vla_pipeline.py::TestVLAPipeline::test_engine_build",
        "tests/defs/test_vla_pipeline.py::TestVLAPipeline::test_inference",
    ),
}
_COMPONENT_PRECISION_SUFFIXES = (
    ("-VITMHAFP8", "visual_mha_precision", "fp8"),
    ("-VITFP8", "visual_precision", "fp8"),
    ("-AUDFP8", "audio_precision", "fp8"),
    ("-FP8-KV", "fp8_kv_cache", True),
    ("-FP8-EMBEDDING", "fp8_embedding", True),
    ("-TOKEMBNVFP4", "token_embedding_precision", "nvfp4"),
    ("-TOKEMBFP8", "token_embedding_precision", "fp8"),
    ("-PLEFP8", "ple_embedding_precision", "fp8"),
    ("-LMINT4-AWQ", "lm_head_precision", "int4_awq"),
    ("-LMNVFP4", "lm_head_precision", "nvfp4"),
    ("-LMMXFP8", "lm_head_precision", "mxfp8"),
    ("-LMFP8", "lm_head_precision", "fp8"),
)
_LLM_PRECISION_SUFFIXES = (
    ("-GPTQ-INT8", "int8_gptq"),
    ("-INT8-GPTQ", "int8_gptq"),
    ("-GPTQ-INT4", "int4_gptq"),
    ("-INT4-GPTQ", "int4_gptq"),
    ("-INT4-AWQ", "int4_awq"),
    ("-INT8-SQ", "int8_sq"),
    ("-NVFP4", "nvfp4"),
    ("-MXFP8", "mxfp8"),
    ("-FP8", "fp8"),
    ("-FP16", "fp16"),
)


def checkpoint_precisions(reference: str) -> dict[str, Any]:
    """Infer component precisions from the declared reference before root expansion."""
    checkpoint_name = Path(reference.rstrip("/")).name.upper().replace(
        "_", "-")
    remaining = checkpoint_name
    result: dict[str, Any] = {"lm_head_precision": "fp16"}

    while True:
        for suffix, field, value in _COMPONENT_PRECISION_SUFFIXES:
            if remaining.endswith(suffix):
                result[field] = value
                remaining = remaining[:-len(suffix)]
                break
        else:
            break

    result["llm_precision"] = "fp16"
    for suffix, precision in _LLM_PRECISION_SUFFIXES:
        if remaining.endswith(suffix):
            result["llm_precision"] = precision
            break
    return result
