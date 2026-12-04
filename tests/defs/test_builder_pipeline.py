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
"""ONNX-less engine builds and C++ runtime execution.

`test_build_and_run` builds and runs one case locally. `test_build` builds once
on the local or remote target and `test_dataset` reuses that engine for each
model-list dataset case.
"""

import json
import os
import pathlib
import shutil
import sys
from typing import Any, Dict, List, Optional

import pytest
from conftest import EnvironmentConfig, RemoteConfig
from pytest_helpers import run_with_trt_env, timer_context

from . import test_server_pipeline
from .config import (ModelType, TaskType, TestConfig,
                     infer_checkpoint_export_model_type)
from .utils import command_execution, command_generation, multistage_parity
from .utils.accuracy import check_accuracy_with_dataset
from .utils.command_execution import (_GUIDED_DECODING_TEST_CASES,
                                      _check_baseline_regression,
                                      _check_guided_decoding_conformance,
                                      check_declared_metrics,
                                      check_result_failures,
                                      prepare_spec_decode_input)


def _engine_dir(config: TestConfig, weightless_engine: bool = False) -> str:
    """Return a distinct artifact directory for each weight transport mode."""
    suffix = "-weightless" if weightless_engine else ""
    return os.path.join(config.get_engine_base_dir(),
                        f"onnxless-{config.get_engine_id()}{suffix}")


def _speculative_build_args(config: TestConfig) -> List[str]:
    if config.is_mtp:
        if config.model_name.lower().startswith("gemma-"):
            return [
                "--spec-type", "gemma4_mtp", "--draft-model-dir",
                config.get_gemma4_mtp_assistant_model_dir()
            ]
        return ["--spec-type", "mtp"]
    if config.is_dflash:
        return [
            "--spec-type", "dflash", "--draft-model-dir",
            config.get_dflash_draft_model_dir()
        ]
    if config.is_jetspec:
        return [
            "--spec-type", "jetspec", "--draft-model-dir",
            config.get_jetspec_draft_model_dir()
        ]
    if config.is_domino:
        return [
            "--spec-type", "domino", "--draft-model-dir",
            config.get_domino_draft_model_dir()
        ]
    if config.is_dspark:
        return [
            "--spec-type", "dspark", "--draft-model-dir",
            config.get_dspark_draft_model_dir()
        ]
    if config.is_eagle:
        return [
            "--spec-type", "eagle3", "--draft-model-dir",
            config.get_eagle_draft_checkpoint_dir()
        ]
    return []


def _build_command(config: TestConfig,
                   model_dir: str,
                   engine_dir: str,
                   env_config: EnvironmentConfig,
                   tp_size: int = 1,
                   tp_rank: int = 0,
                   weightless_engine: bool = False) -> List[str]:
    """Construct the direct-builder command with an optional experimental transport."""
    components = "llm" if tp_size > 1 else "all"
    command = [
        sys.executable,
        "-m",
        "tensorrt_edgellm.builder",
        "--model-dir",
        model_dir,
        "--engine-dir",
        engine_dir,
        "--components",
        components,
        "--plugin-path",
        os.path.join(env_config.build_dir, "lib",
                     "libNvInfer_edgellm_plugin.so"),
        "--max-input-len",
        str(config.max_input_len),
        "--max-kv-cache-capacity",
        str(config.max_kv_cache_capacity or config.max_seq_len),
        "--max-batch-size",
        str(config.max_batch_size),
        "--max-lora-rank",
        str(config.max_lora_rank or 0),
        "--max-spec-verify-tokens",
        str(config.max_spec_verify_tokens),
        "--max-spec-draft-tokens",
        str(config.max_spec_draft_tokens),
        "--min-image-tokens",
        str(config.min_image_tokens or 4),
        "--max-image-tokens",
        str(config.max_image_tokens or 1024),
        "--max-image-tokens-per-image",
        str(config.max_image_tokens_per_image or 512),
        "--min-time-steps",
        str(config.min_time_steps or 100),
        "--max-time-steps",
        str(config.max_time_steps or 6000),
    ]
    command.extend(_speculative_build_args(config))
    if weightless_engine:
        command.append("--weightless-engine")
    if tp_size > 1:
        command.extend(["--tp-size", str(tp_size), "--tp-rank", str(tp_rank)])
    if config.fp8_embedding:
        command.append("--fp8-embedding")
    if config.debug:
        command.append("--verbose")
    return command


def _runtime_command(config: TestConfig,
                     model_dir: str,
                     engine_dir: str,
                     executables: Dict[str, str],
                     input_file: str,
                     tp_size: int = 1) -> List[str]:
    common = [
        f"--inputFile={input_file}",
        f"--outputFile={config.get_output_json_file()}",
        "--dumpProfile",
    ]
    if config.model_type == ModelType.VLA:
        command = [
            executables["action_inference"],
            f"--engineDir={engine_dir}",
            f"--multimodalEngineDir={engine_dir}",
            f"--checkpointDir={model_dir}",
            *common,
        ]
        if not config.enable_action_cuda_graph:
            command.append("--disable-action-cuda-graph")
        if tp_size > 1:
            command.append(f"--tpSize={tp_size}")
        return command

    if _speaks(config, engine_dir):
        command = [
            executables["multistage_inference"],
            f"--config={engine_dir}",
            f"--checkpointDir={model_dir}",
            f"--outputAudioDir={config.get_output_audio_dir()}",
            "--wholeUtterance",
            *common,
        ]
        if config.model_type == ModelType.TTS:
            return command
    else:
        command = [
            executables["llm_inference"],
            f"--engineDir={engine_dir}",
            f"--checkpointDir={model_dir}",
            *common,
        ]
        if config.model_type in (ModelType.VLM, ModelType.ASR, ModelType.OMNI):
            command.append(f"--multimodalEngineDir={engine_dir}")
    if (config.is_eagle or config.is_mtp or config.is_dflash
            or config.is_jetspec or config.is_domino or config.is_dspark):
        command.extend([
            "--specDecode",
            f"--specDraftTopK={config.eagle_draft_top_k}",
        ])
        command.extend(command_generation.spec_verify_tokens_args(config))
        if not (config.is_dflash or config.is_jetspec or config.is_dspark):
            command.append(f"--specDraftStep={config.eagle_draft_step}")
        if config.is_dspark:
            command.append(
                f"--dsparkMaxProposalLen={config.max_spec_draft_tokens}")
        if config.is_mtp:
            draft_checkpoint = (config.get_gemma4_mtp_assistant_model_dir() if
                                config.model_name.lower().startswith("gemma-")
                                else None)
        elif config.is_dflash:
            draft_checkpoint = config.get_dflash_draft_model_dir()
        elif config.is_jetspec:
            draft_checkpoint = config.get_jetspec_draft_model_dir()
        elif config.is_domino:
            draft_checkpoint = config.get_domino_draft_model_dir()
        elif config.is_dspark:
            draft_checkpoint = config.get_dspark_draft_model_dir()
        elif config.is_eagle:
            draft_checkpoint = config.get_eagle_draft_checkpoint_dir()
        else:
            draft_checkpoint = None
        if draft_checkpoint:
            command.append(f"--draftCheckpointDir={draft_checkpoint}")
    if tp_size > 1:
        command.append(f"--tpSize={tp_size}")
    if config.ple_residency is not None:
        command.append(f"--pleResidency={config.ple_residency}")
    if config.ple_cache_slots is not None:
        command.append(f"--pleCacheSlots={config.ple_cache_slots}")
    if config.batch_size is not None:
        command.append(f"--batchSize={config.batch_size}")
    if config.output_seq_len is not None:
        command.append(f"--maxGenerateLength={config.output_seq_len}")
    if config.warmup:
        command.append(f"--warmup={config.warmup}")
    return command


def _assert_component_engines(model_dir: str,
                              engine_dir: str,
                              config: TestConfig,
                              tp_size: int = 1) -> None:
    from tensorrt_edgellm.builder.core import contracts
    from tensorrt_edgellm.builder.core.config import BundleConfig

    bundle = BundleConfig.from_pretrained(model_dir)
    speculative = bool(config.is_eagle or config.is_mtp or config.is_dflash
                       or config.is_jetspec or config.is_domino
                       or config.is_dspark)
    expected = []
    if tp_size > 1:
        # A tensor-parallel build emits the LLM component alone, one per rank.
        spec = contracts.component_spec(contracts.Component.LLM)
        expected = [
            spec.output_path(engine_dir, tp_size=tp_size, tp_rank=rank)
            for rank in range(tp_size)
        ]
    else:
        for component in bundle.components:
            spec = contracts.component_spec(component)
            if component == contracts.Component.LLM and speculative:
                expected.extend((
                    spec.output_path(engine_dir, contracts.SpecRole.BASE),
                    spec.output_path(engine_dir, contracts.SpecRole.DRAFT),
                ))
            else:
                expected.append(spec.output_path(engine_dir))

    missing = [path for path in expected if not os.path.isfile(path)]
    empty = [
        path for path in expected
        if os.path.isfile(path) and os.path.getsize(path) == 0
    ]
    if missing or empty:
        pytest.fail(f"component engine contract failed; missing={missing}, "
                    f"empty={empty}")


def _has_talker(engine_dir: str) -> bool:
    return os.path.isfile(os.path.join(engine_dir, "talker", "llm.engine"))


def _speaks(config: TestConfig, engine_dir: str) -> bool:
    """TTS speaks, and Omni speaks exactly when its build has a talker."""
    return config.model_type == ModelType.TTS or (
        config.model_type == ModelType.OMNI and _has_talker(engine_dir))


def _assert_multimodal_prompt_contract(engine_dir: str,
                                       responses: List[dict]) -> None:
    template_paths = (os.path.join(engine_dir, "chat_template.jinja"),
                      os.path.join(engine_dir, "chat_template.model"))
    placeholders = {
        "image": ("<|image_pad|>", "<image>", "<|image_1|>", "<|image|>"),
        "audio": ("<|audio_pad|>", "<so_embedding>", "<|audio_1|>"),
        "video": ("<|video_pad|>", "<video>", "<|video|>"),
    }
    media_types = {"image", "audio", "video"}
    for response in responses:
        present_types = {
            item.get("type")
            for message in response.get("messages", [])
            for item in message.get("content", [])
            if isinstance(item, dict) and item.get("type") in media_types
        }
        if not present_types:
            continue
        if not any(os.path.isfile(path) for path in template_paths):
            pytest.fail("multimodal runtime has no provider chat template")
        formatted = response.get("formatted_complete_request", "")
        for media_type in present_types:
            expected = placeholders[media_type]
            if not any(placeholder in formatted for placeholder in expected):
                pytest.fail(f"formatted request dropped the {media_type} "
                            f"placeholder; expected one of {expected!r}")


def _assert_runtime_contract(config: TestConfig, engine_dir: str,
                             output: dict) -> None:
    responses = output.get("responses") or []
    if not responses:
        pytest.fail("runtime produced no responses")
    _assert_multimodal_prompt_contract(engine_dir, responses)
    if config.model_type == ModelType.VLA:
        if not all(
                response.get("output_trajectory") for response in responses):
            pytest.fail("VLA runtime produced no action trajectory")
    if config.model_type == ModelType.TTS or _has_talker(engine_dir):
        audio_dir = config.get_output_audio_dir()
        audio_files = [] if not os.path.isdir(audio_dir) else [
            name for name in os.listdir(audio_dir) if name.endswith(".wav")
        ]
        if not audio_files:
            pytest.fail("TTS runtime produced no audio file")


def _run(command: List[str], name: str, timeout: int, env_config,
         test_logger) -> Dict[str, Any]:
    test_logger.info("Starting %s", name)
    result = run_with_trt_env(command, None, timeout, test_logger, env_config)
    if not result["success"]:
        pytest.fail(
            f"{name} failed: {result.get('error') or result['output']}")
    return result


def _write_streaming_graph(model_dir: str, engine_dir: str,
                           env_config: EnvironmentConfig,
                           test_logger) -> List[Dict[str, Any]]:
    """Rewrite the graph in *engine_dir* in the streaming form and return its stages.

    A graph with a backbone must put its stages on more than one lane; a
    speech-only one keeps one lane and must vocode a short first window.
    """
    _run([
        sys.executable, "-m", "tensorrt_edgellm.builder", "--model-dir",
        model_dir, "--engine-dir", engine_dir, "--graph-only", "--streaming"
    ], "streaming stage graph write", 600, env_config, test_logger)
    with open(os.path.join(engine_dir, "multistage_config.json"),
              encoding="utf-8") as stream:
        stages = json.load(stream)["stages"]
    if any(stage.get("runner") == "llm.backbone" for stage in stages):
        if len({stage.get("stream_lane", 0) for stage in stages}) < 2:
            pytest.fail(
                "--graph-only --streaming wrote a graph on one lane, so "
                "its run could not show that the stages stream")
    elif not any("first_chunk_frames" in stage.get("config", {})
                 for stage in stages):
        pytest.fail("--graph-only --streaming wrote a speech-only graph "
                    "without a short first vocoder window")
    return stages


def _move_vocoder_to_its_own_lane(engine_dir: str,
                                  stages: List[Dict[str, Any]]) -> None:
    """Rewrite the one-lane graph in *engine_dir* with its vocoder on lane 1."""
    for stage in stages:
        if stage.get("runner") == "qwen3_omni.code2wav":
            stage["stream_lane"] = 1
    path = os.path.join(engine_dir, "multistage_config.json")
    with open(path, encoding="utf-8") as stream:
        graph = json.load(stream)
    graph["stages"] = stages
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(graph, stream, indent=2)


def _check_multistage_parity(config: TestConfig, model_dir: str,
                             engine_dir: str, executables: Dict[str, str],
                             runtime_command: List[str], output: dict,
                             env_config: EnvironmentConfig,
                             test_logger) -> None:
    """multistage_inference on the same engines and input must reproduce *output*.

    A text case runs it after llm_inference, whose text it must give. A spoken
    case already ran it vocoding whole utterances, so it runs again with its
    default vocoder windows, then on the streaming graph of the same engines,
    which replaces the build's, and, when that graph keeps one lane, with the
    vocoder moved to a lane of its own; each run must reproduce the first. In
    that first run, requests that say the same messages with different fields
    must speak differently.
    """
    stem = os.path.join(config.test_log_dir, f"{config.param_str}-multistage")
    speaks = _speaks(config, engine_dir)

    def run(run_stem: str, name: str) -> dict:
        if speaks:
            # A stale dump would stand in for one this run failed to write.
            shutil.rmtree(run_stem, ignore_errors=True)
        _run(
            multistage_parity.command(executables["multistage_inference"],
                                      runtime_command, engine_dir,
                                      f"{run_stem}.json",
                                      run_stem if speaks else None), name,
            6000, env_config, test_logger)
        with open(f"{run_stem}.json", encoding="utf-8") as stream:
            return json.load(stream)

    if speaks:
        reference_name = "its whole-utterance run"
        audio_dir = config.get_output_audio_dir()
        windowed_stem, streaming_stem = f"{stem}-windowed", f"{stem}-streaming"
        windowed = run(windowed_stem,
                       "multistage_inference windowed vocoding run")
        mismatches = multistage_parity.windowed_mismatches(
            output, audio_dir, windowed, windowed_stem)
        stages = _write_streaming_graph(model_dir, engine_dir, env_config,
                                        test_logger)
        streamed = run(streaming_stem, "multistage_inference streaming run")
        mismatches += multistage_parity.streaming_mismatches(
            output, audio_dir, streamed, streaming_stem)
        outputs = [f"{windowed_stem}.json", f"{streaming_stem}.json"]
        # A speech-only graph streams on one lane; this run keeps a lane crossing in the case.
        if len({stage.get("stream_lane", 0) for stage in stages}) == 1:
            laned_stem = f"{stem}-two-lane"
            _move_vocoder_to_its_own_lane(engine_dir, stages)
            laned = run(laned_stem, "multistage_inference two-lane run")
            mismatches += multistage_parity.streaming_mismatches(
                output,
                audio_dir,
                laned,
                laned_stem,
                run_name=multistage_parity.TWO_LANE_RUN)
            outputs.append(f"{laned_stem}.json")
        input_file = next(
            argument.split("=", 1)[1] for argument in runtime_command
            if argument.startswith("--inputFile="))
        with open(input_file, encoding="utf-8") as stream:
            mismatches += multistage_parity.setting_mismatches(
                json.load(stream)["requests"], audio_dir)
    else:
        reference_name = os.path.basename(runtime_command[0])
        candidate = run(stem, "multistage_inference parity run")
        mismatches = multistage_parity.text_mismatches(output, candidate,
                                                       reference_name)
        outputs = [f"{stem}.json"]
    if mismatches:
        pytest.fail(f"multistage_inference differs on the same engines "
                    f"(outputs: {config.get_output_json_file()}, "
                    f"{', '.join(outputs)}):\n" + "\n".join(mismatches))
    test_logger.info("multistage_inference matches %s on %d requests",
                     reference_name, len(output["responses"]))


def test_build_and_run(test_param: str, executable_files: Dict[str, str],
                       test_logger, env_config: EnvironmentConfig,
                       request: pytest.FixtureRequest) -> None:
    """Build every checkpoint component once, then execute its runtime once."""
    # Given a checkpoint case, when direct build completes, then runtime satisfies its declared checks.
    _build_and_run(
        test_param,
        executable_files,
        test_logger,
        env_config,
        weightless_engine=request.config.getoption("--weightless-engine"))


def test_build_and_run_weightless(test_param: str, executable_files: Dict[str,
                                                                          str],
                                  test_logger,
                                  env_config: EnvironmentConfig) -> None:
    """Run refit coverage only with an explicitly qualified native runtime."""
    # Given a checkpoint case, when built weightless, then refitted runtime satisfies the same declared checks.
    if os.environ.get("ENABLE_EXPERIMENTAL_WEIGHTLESS") != "ON":
        pytest.skip("Requires ENABLE_EXPERIMENTAL_WEIGHTLESS=ON and a "
                    "qualified TensorRT/Myelin package")
    _build_and_run(test_param,
                   executable_files,
                   test_logger,
                   env_config,
                   weightless_engine=True)


def _build_and_run(test_param: str, executable_files: Dict[str, str],
                   test_logger, env_config: EnvironmentConfig, *,
                   weightless_engine: bool) -> None:
    """Run either weight transport without changing its baseline metric identity."""
    model_type = infer_checkpoint_export_model_type(test_param)
    config = TestConfig.from_param_string(test_param, model_type,
                                          TaskType.CHECKPOINT_BUILD,
                                          env_config)
    if weightless_engine:
        config.test_log_dir = os.path.join(config.test_log_dir, "weightless")
    config.check_trt_native_attn()
    tp_size = config.tp_size or 1
    if tp_size > 1 and (config.is_eagle or config.is_mtp or config.is_dflash
                        or config.is_jetspec or config.is_domino
                        or config.is_dspark):
        pytest.fail(
            "Tensor-parallel direct builds do not support speculative decoding."
        )
    model_dir = config.get_torch_model_dir()
    engine_dir = _engine_dir(config, weightless_engine)
    shutil.rmtree(engine_dir, ignore_errors=True)
    if config.model_type in (ModelType.TTS, ModelType.OMNI):
        shutil.rmtree(config.get_output_audio_dir(), ignore_errors=True)
    os.makedirs(os.path.dirname(engine_dir), exist_ok=True)
    output_file = config.get_output_json_file()
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with timer_context(f"direct build and runtime for {config.model_name}",
                       test_logger):
        for tp_rank in range(tp_size):
            label = ("single all-component engine build" if tp_size == 1 else
                     f"engine build for rank {tp_rank}/{tp_size}")
            _run(
                _build_command(config, model_dir, engine_dir, env_config,
                               tp_size, tp_rank, weightless_engine), label,
                7200, env_config, test_logger)
        _assert_component_engines(model_dir, engine_dir, config, tp_size)

        input_file = prepare_spec_decode_input(config, test_logger)
        runtime_command = _runtime_command(config, model_dir, engine_dir,
                                           executable_files, input_file,
                                           tp_size)
        runtime_result = _run(runtime_command,
                              "single end-to-end runtime execution", 6000,
                              env_config, test_logger)

    with open(output_file, encoding="utf-8") as stream:
        output = json.load(stream)
    _assert_runtime_contract(config, engine_dir, output)
    if config.multistage_parity:
        _check_multistage_parity(config, model_dir, engine_dir,
                                 executable_files, runtime_command, output,
                                 env_config, test_logger)

    reference = config.get_reference_json_file() or config.get_test_case_file()
    accuracy = check_accuracy_with_dataset(output_file, reference,
                                           config.test_case, test_logger)
    runtime_result.update(accuracy)
    if config.test_case in _GUIDED_DECODING_TEST_CASES:
        _check_guided_decoding_conformance(
            config,
            test_logger,
            require_completion=config.test_case ==
            command_execution._JUMP_FORWARD_TEST_CASE)
    if config.test_case == command_execution._JUMP_FORWARD_TEST_CASE:
        command_execution._check_jump_forward_ran(
            runtime_result.get('output', ''), test_logger)
    if config.metric_checks:
        check_declared_metrics(config, runtime_result, "test_build_and_run",
                               test_logger)
    elif (config.is_eagle or config.is_mtp or config.is_dflash
          or config.is_jetspec or config.is_domino or config.is_dspark
          ) and config.test_case not in _GUIDED_DECODING_TEST_CASES:
        # A guided fixture without metric checks is guarded by conformance, not by a baseline.
        _check_baseline_regression(config,
                                   "test_build_and_run",
                                   runtime_result,
                                   test_logger,
                                   check_perf=True)
    check_result_failures(runtime_result)


def _run_on_target(command, remote, env, logger, timeout=6000):
    result = run_with_trt_env(command, remote, timeout, logger, env)
    assert result["success"], result.get("output", result.get("error", ""))
    return result


def _engine_dir_on_target(config: TestConfig, env: EnvironmentConfig,
                          remote: Optional[RemoteConfig]) -> str:
    """Directory the direct builder writes a case's engine bundle to.

    It is under the workspace of the target the build and the runtime run on.
    """
    target_root = remote.remote_workspace if remote else env.llm_sdk_dir
    config.engine_dir = os.path.join(target_root, config.engine_dir)
    return _engine_dir(config)


def _checkpoint_case(test_param, env, remote, logger, task_type):
    config = TestConfig.from_param_string(
        test_param,
        infer_checkpoint_export_model_type(test_param),
        task_type,
        env,
        validate_environment=False)
    # Build entries carry no dataset, so they cannot use CHECKPOINT_BUILD,
    # which is the only task type that sets the checkpoint root.
    config.llm_models_dir = env.llm_models_dir
    env.validate_for_checkpoint_builder_tests()
    engine = _engine_dir_on_target(config, env, remote)
    config.test_log_dir = os.path.abspath(config.test_log_dir)
    assert (config.tp_size
            or 1) == 1, "This checkpoint list path is single-device"
    model, _, _ = test_server_pipeline.TestHLAPI._checkpoint_model_and_spec(
        config, remote, logger)
    return config, model, engine


def test_build(test_param, remote_config, test_logger, env_config):
    """Given a checkpoint profile, build all components on the selected device."""
    config, model, engine = _checkpoint_case(test_param, env_config,
                                             remote_config, test_logger,
                                             TaskType.BUILD)
    command = _build_command(config, model, engine, env_config)
    command[0] = test_server_pipeline.TestHLAPI._hlapi_python(
        env_config, remote_config)
    _run_on_target(command,
                   remote_config,
                   env_config,
                   test_logger,
                   timeout=7200)


def test_dataset(test_param, executable_files, remote_config, test_logger,
                 env_config):
    """Given a built checkpoint, run the whole dataset natively and score it."""
    config, model, engine = _checkpoint_case(test_param, env_config,
                                             remote_config, test_logger,
                                             TaskType.INFERENCE)
    # Without bs, llm_inference uses the batch size from the input file.
    assert (config.batch_size or 1) <= config.max_batch_size
    source = config.get_test_case_file()
    with open(source, encoding="utf-8") as stream:
        requests = json.load(stream)["requests"]
    output = config.get_output_json_file()
    # The remote fetch helper otherwise accepts an existing controller file.
    pathlib.Path(output).unlink(missing_ok=True)
    _run_on_target(["mkdir", "-p", os.path.dirname(output)], remote_config,
                   env_config, test_logger, 30)
    _run_on_target(["rm", "-f", output], remote_config, env_config,
                   test_logger, 30)
    target_root = remote_config.remote_workspace if remote_config else env_config.llm_sdk_dir
    executables = {
        key: os.path.join(target_root, path)
        for key, path in executable_files.items()
    }
    command = _runtime_command(config, model, engine, executables, source)
    # Shared datasets contain paths relative to updated_datasets; basic
    # inputs contain paths relative to the SDK working directory.
    if config.test_case not in {"llm_basic", "vlm_basic", "vlm_video_basic"}:
        base = os.path.join(config.edgellm_data_dir, "updated_datasets")
        command = [
            "bash", "-c", 'cd "$1" && shift && exec "$@"', "dataset", base,
            *command
        ]
    result = _run_on_target(command, remote_config, env_config, test_logger)
    command_execution._sync_remote_output_file(output, remote_config,
                                               test_logger)
    with open(output, encoding="utf-8") as stream:
        responses = json.load(stream).get("responses", [])
    # Scoring is positional, so a short output would misalign answers.
    assert len(responses) == len(requests), "Incomplete dataset output"
    result.update(
        check_accuracy_with_dataset(output, source, config.test_case,
                                    test_logger))
    if config.test_case in {"coco", "mtbench"}:
        assert result.get("metric_type") == "skipped"
        test_logger.info(
            f"Generation coverage only; {config.test_case} has no automatic judge"
        )
        return
    assert result.get("metric_type") in {"rouge",
                                         "accuracy"}, "Expected dataset metric"
    # A found baseline clears threshold_failure, so check the floor first.
    check_result_failures(result)
    _check_baseline_regression(config, "test_dataset", result, test_logger)
    check_result_failures(result)
