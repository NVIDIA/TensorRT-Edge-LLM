#!/usr/bin/env python3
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

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the data file the interactive performance page loads.

Reads ../data/<release>.json (one record per measurement) and writes
../../source/_static/perf/perf-data.js, a compact columnar encoding: strings are stored once in a dictionary and every
row is a list of numbers and dictionary indexes. perf-explorer.js decodes it in the browser.

Usage:
  python build_site_data.py                       # public docs build
  python build_site_data.py --keep-internal --json --out X.json   # keep config ids (internal tooling only)
"""
import argparse
import json
from pathlib import Path

from model_names import canonical

HERE = Path(__file__).resolve().parent
STRING_FIELDS = [
    "release", "hardware", "model", "kind", "mode", "precision",
    "precision_primary", "dataset", "bench", "source", "draft_model",
    "image_size", "run_mode", "draft_config", "config_id"
]
NUMBER_FIELDS = [
    "batch", "prefill_tokens", "prefill_ms", "prefill_tps", "prefill_e2e_ms",
    "decode_tps", "e2e_tps", "ttft_ms", "accept_len", "accept_ratio",
    "gpu_mem_mb", "vit_ms", "vit_tokens", "vit_tps", "vit_images",
    "decode_past_kv", "speedup", "requests", "max_new_tokens"
]
NO_DATASET = "Not recorded"
LLM_BENCH = "llm_bench (synthetic)"


def normalise(r):
    r = dict(r)
    if r.get("dataset") in (None, "", "-"):
        r["dataset"] = LLM_BENCH if r["bench"] == "llm_bench" else NO_DATASET
    r["dataset"] = r["dataset"].strip()
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE.parent / "data"))
    ap.add_argument("--out",
                    default=str(HERE.parents[1] / "source" / "_static" /
                                "perf" / "perf-data.js"))
    ap.add_argument("--keep-internal", action="store_true")
    ap.add_argument(
        "--json",
        action="store_true",
        help="write plain JSON instead of a window.EDGELLM_PERF script")
    a = ap.parse_args(argv)
    rows = []
    for f in sorted(Path(a.data).glob("v*.json")):
        rows += [normalise(r) for r in json.load(open(f))]
    strings = STRING_FIELDS if a.keep_internal else [
        s for s in STRING_FIELDS if s != "config_id"
    ]
    seen = {}
    for r in rows:
        k = tuple(
            r.get(f) for f in ("hardware", "model", "kind", "mode",
                               "precision", "batch", "dataset", "bench",
                               "prefill_tokens", "decode_past_kv", "release"))
        if k in seen:
            raise SystemExit(f"duplicate result: {k}")
        seen[k] = r
    unknown = sorted(
        {r["model"]
         for r in rows if canonical(r["model"]) != r["model"]})
    if unknown:
        raise SystemExit(
            f"non-canonical model names (see model_names.py): {unknown}")
    fields = strings + NUMBER_FIELDS
    dicts = {f: [] for f in strings}
    index = {f: {} for f in strings}
    out = []
    for r in rows:
        row = []
        for f in strings:
            v = r.get(f)
            if v is None:
                row.append(-1)
                continue
            if v not in index[f]:
                index[f][v] = len(dicts[f])
                dicts[f].append(v)
            row.append(index[f][v])
        row += [r.get(f) for f in NUMBER_FIELDS]
        out.append(row)
    payload = {
        "fields": fields,
        "strings": strings,
        "dicts": dicts,
        "rows": out
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    Path(a.out).write_text(body + "\n" if a.json else "window.EDGELLM_PERF=" +
                           body + ";\n")
    print(
        f"{len(out)} rows, {Path(a.out).stat().st_size / 1024:.0f} KB -> {a.out}"
    )


if __name__ == "__main__":
    main()
