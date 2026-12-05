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
"""Isolated stage graphs and parameters for Omni multistage QA cases."""

import argparse
import copy
import json
from pathlib import Path

from tensorrt_edgellm.builder.core.artifacts import multistage


def split_parameter(parameter):
    """Keep streaming in the pytest ID while parsing the underlying profile."""
    streaming = parameter.endswith("-streaming")
    return (parameter[:-len("-streaming")] if streaming else parameter,
            streaming)


def prepare_graph(engine_dir, graph_dir, streaming=False):
    """Write a private graph with relative references through a bundle link."""
    source = Path(engine_dir).resolve()
    with (source / multistage.CONFIG_NAME).open(encoding="utf-8") as handle:
        graph = json.load(handle)
    graph = copy.deepcopy(graph)
    stages = graph.get("stages") or []
    if not any(stage.get("runner") == "qwen3_omni.talker" for stage in stages):
        raise ValueError("Omni speech coverage requires a talker stage")
    if not any(
            stage.get("runner") == "qwen3_omni.code2wav" for stage in stages):
        raise ValueError("Omni speech coverage requires a vocoder stage")
    if any(stage.get("stream_lane", 0) != 0 for stage in stages):
        raise ValueError("Rebuild the baseline bundle without --streaming")
    for stage in stages:
        if stage.get("artifact"):
            artifact = Path(stage["artifact"])
            if artifact.is_absolute() or ".." in artifact.parts:
                raise ValueError("Stage artifacts must stay inside the bundle")
            stage["artifact"] = str(Path("bundle") / artifact)
    multistage._apply_streaming(graph, streaming)
    if streaming:
        lanes = {stage.get("stream_lane", 0) for stage in stages}
        if len(lanes) < 2:
            raise ValueError("Omni streaming graph must cross stream lanes")
        if not any(
                stage.get("config", {}).get("first_chunk_frames", 0) > 0
                for stage in stages
                if stage.get("runner") == "qwen3_omni.code2wav"):
            raise ValueError("Streaming vocoder has no short first window")
    destination = Path(graph_dir)
    destination.mkdir(parents=True, exist_ok=True)
    bundle = destination / "bundle"
    try:
        bundle.symlink_to(source, target_is_directory=True)
    except FileExistsError:
        if not bundle.is_symlink() or bundle.resolve() != source:
            raise ValueError(f"Bundle path already points elsewhere: {bundle}")
    path = destination / multistage.CONFIG_NAME
    with path.open("w", encoding="utf-8") as handle:
        json.dump(graph, handle, indent=2)
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine_dir")
    parser.add_argument("graph_dir")
    parser.add_argument("--streaming", action="store_true")
    args = parser.parse_args()
    prepare_graph(args.engine_dir, args.graph_dir, args.streaming)


if __name__ == "__main__":
    main()
