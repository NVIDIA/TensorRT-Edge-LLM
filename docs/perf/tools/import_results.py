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
"""Convert one release's benchmark outputs into performance-dataset records (schema in ../README.md).

Inputs (all optional, use what the release produced):
  --workbooks DIR   per-device parsed-output .xlsx files (two prompt sets per device)   (llm_inference + llm_bench)
  --bc DIR          <Device>/speed-bench/*/<model>/<mode>/<workload>/aiperf/profile_export_aiperf.json   (serving, AIPerf)
                    <Device>/speculative-decoding/*/inference_results/*_summary.json                    (spec-dec sweep)
Usage:
  python import_results.py --release v0.11.1 --workbooks <dir> --bc <dir> --out ../data/v0.11.1.json
Needs: openpyxl.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl
from model_names import canonical

HARDWARE = {  # workbook 'Target Platform' / result folder -> canonical hardware name
    "Jetson AGX Thor": "Jetson AGX Thor", "Jetson AGX Orin": "Jetson AGX Orin 64GB",
    "Jetson Orin NX 16GB": "Jetson Orin NX 16GB", "Jetson Orin Nano 8GB": "Jetson Orin Nano 8GB",
    "DGX Spark (Horizon) 128GB": "DGX Spark 128GB", "DGX Spark (Horizon) 64GB": "DGX Spark 64GB",
    "DGX Spark (Horizon)": "DGX Spark (GB10)",  # releases before 0.11.1 do not state the memory size
    "DGX Spark": "DGX Spark (GB10)",
    "DGX Spark 128GB": "DGX Spark 128GB",
    "DGX Spark 64GB": "DGX Spark 64GB",
    "Jetson AGX Orin (64GB)": "Jetson AGX Orin 64GB",
    "Jetson Orin NX (16GB)": "Jetson Orin NX 16GB",
    "Jetson Orin Nano (8GB)": "Jetson Orin Nano 8GB",
    "Jetson_AGX_Thor": "Jetson AGX Thor", "DGX_Spark_128GB": "DGX Spark 128GB", "DGX_Spark_64GB": "DGX Spark 64GB",
}
MODE = {
    "vanilla": "Vanilla",
    "mtp": "MTP",
    "dflash": "DFlash",
    "eagle": "EAGLE3",
    "eagle3": "EAGLE3",
    "none": "Vanilla",
    "dflash_ddtree": "DFlash DDTree",
    "dflash2": "DFlash2",
    "dflash2_ddtree": "DFlash2 DDTree",
    "dspark": "DSpark",
    "dspark_ddtree": "DSpark DDTree",
    "jetspec": "JetSpec",
    "mtp_ddtree": "MTP DDTree",
    "domino": "Domino",
    "domino_ddtree": "Domino DDTree",
    "eagle4": "EAGLE4",
    "vanilla decoding": "Vanilla",
    "eagle speculative decoding": "EAGLE3",
    "mtp speculative decoding": "MTP"
}
# Runtime benchmark inputs, read from the benchmark logs of each release. Two prompt sets exist: the original
# one (MTBench with the EAGLE3 system prompt, 101 COCO images) and a later one (plain MTBench prompts, 50 COCO images).
DATASET_LABELS = {
    "first": {
        "MTBench": "MTBench (mtbench_eagle3.json)",
        "COCO": "COCO (dataset.json, 101 images)"
    },
    "second": {
        "MTBench": "MTBench (mtbench_dataset.json)",
        "COCO": "COCO (dataset.json, 50 images)"
    }
}
OUTPUT_COLUMNS = {  # 0.7.1 workbooks name the run configuration columns differently
    "Output_run_mode": "Run Mode",
    "Output_base_precision": "Base Precision",
    "Output_draft_precision": "Draft Precision",
    "Output_llm_precision": "LLM Precision",
    "Output_visual_precision": "Visual Precision"
}
PREC = {
    "nvfp4": "NVFP4",
    "fp16": "FP16",
    "fp8": "FP8",
    "int4_awq": "INT4 AWQ",
    "int4_gptq": "INT4 GPTQ",
    "nvfp4-reduced-vocab": "NVFP4 (reduced vocab)"
}


def precisions_from_config(config_id, mode):
    """'Qwen3.5-9B_dflash_nvfp4_nvfp4_fp16_bs8' -> ('nvfp4', 'nvfp4', 'fp16')."""
    tail = re.sub(r"_bs\d+$", "", config_id.split(f"_{mode}_", 1)[-1])
    toks = re.findall(r"nvfp4|fp16|fp8|int4_awq|int4_gptq", tail)
    spec = mode not in ("vanilla", "none")
    if not toks:
        return None, None, None
    base = toks[0]
    draft = toks[1] if spec and len(toks) > 1 else None
    visual = toks[-1] if len(toks) > (2 if spec else 1) else None
    return base, draft, visual


def up(p):
    return PREC.get(p, p.upper()) if p else None


def rnd(v, n=1):
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError
            ):  # stray text in a results cell: treat as no measurement
        return None
    return int(round(v)) if n == 0 else round(v, n)


def load_sheet(path, name):
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True)[name]
    rows = list(ws.iter_rows(values_only=True))
    head = [OUTPUT_COLUMNS.get(c, c) for c in rows[0]]
    head = [c.strip() if isinstance(c, str) else c for c in head]
    head = [{
        "TRT Edge LLM Version": "trt_edgellm_version",
        "Model Config": "config_id"
    }.get(c, c) for c in head]
    return [dict(zip(head, r)) for r in rows[1:]]


DRAFTING = json.load(open(Path(__file__).with_name("drafting_configs.json")))


def draft_config(bench, config_id):
    """'top-K 8, 1 draft step, 64 verify tokens' for a speculative configuration of the sweep logs."""
    c = DRAFTING.get(f"{bench}|{config_id}")
    if not c:
        return None
    steps = c["draft_step"]
    return (
        f"top-K {c['top_k']}, {steps} draft step{'s' if steps > 1 else ''}, "
        f"{c['verify_tokens']} verify tokens")


VIT_INPUTS = json.load(open(Path(__file__).with_name("vit_inputs.json")))


def workbook_records(release, wbdir, fallback=None):
    recs, skipped = [], []
    seen_bench = set()
    seen_vit = {}
    files = sorted(Path(wbdir).glob("*parsed_output*.xlsx"))

    def prompt_set(path):
        name = path.name.lower()
        return "second" if ("_new_" in name or "_latest_" in name) else "first"

    def numeric(v):  # a stray text cell is not a measurement
        if isinstance(v, str):
            try:
                return float(v)
            except ValueError:
                return None
        return v

    # An earlier export of the same release can fill a value that is missing from the final one (for example a cell
    # that holds stray text). It never adds rows and never overrides a value.
    pool = defaultdict(dict)
    for path in sorted(
            Path(fallback).glob("*parsed_output*.xlsx")) if fallback else []:
        for r in load_sheet(path, "parsed_results"):
            v = numeric(r["Value"])
            if v is not None:
                pool[(prompt_set(path), r["Target Platform"], r["config_id"],
                      r["Batch Size"])][r["Metric"]] = v
    for path in files:
        dset = prompt_set(path)
        by = defaultdict(dict)
        meta = {}
        for r in load_sheet(path, "parsed_results"):
            key = (r["Target Platform"], r["config_id"], r["Batch Size"])
            v = numeric(r["Value"])
            if v is not None:
                by[key][r["Metric"]] = v
            meta[key] = r
        for key in by:
            for m, v in pool[(dset, ) + key].items():
                by[key].setdefault(m, v)
        for key, mt in sorted(by.items(),
                              key=lambda kv: tuple(str(x) for x in kv[0])):
            r = meta[key]
            if r["Target Platform"] not in HARDWARE:  # automotive and internal platforms are not published
                continue
            hardware = HARDWARE[r["Target Platform"]]
            model = canonical(re.sub(r"-(MTP|LLM)$", "", r["Model Name"]))
            base, draft, visual = (r["LLM Precision"] or r["Base Precision"],
                                   r["Draft Precision"], r["Visual Precision"])
            if base is None and r[
                    "config_id"]:  # some runs only carry the precisions in the configuration id
                base, draft, visual = precisions_from_config(
                    r["config_id"],
                    str(r["Run Mode"]).lower())
            if base is None:  # placeholder row of a configuration that was never built
                skipped.append((path.name, r["config_id"], r["Batch Size"],
                                "no precision"))
                continue
            vlm = visual is not None
            mode = MODE[str(r["Run Mode"]).lower()]
            parts = [up(base)]
            if draft:
                parts.append(up(draft))
            if vlm:
                parts.append(up(visual))
            common = {
                "release": release,
                "hardware": hardware,
                "model": model,
                "kind": "VLM" if vlm else "LLM",
                "mode": mode,
                "precision": " / ".join(parts),
                "precision_primary": up(base).split(" (")[0],
                "batch": int(r["Batch Size"]),
                "config_id": r["config_id"]
            }
            ds = DATASET_LABELS[dset]["COCO" if vlm else "MTBench"]
            spec = mode != "Vanilla"
            decode_key = "eagle_overall_tokens_per_sec" if spec else "generation_tokens_per_sec"
            if "prefill_avg_time_per_run_ms" in mt or decode_key in mt:
                rec = dict(common,
                           bench="runtime",
                           dataset=ds,
                           dataset_set=dset,
                           source=f"{release} runtime")
                rec.update(
                    prefill_tokens=rnd(mt.get("prefill_avg_tokens_per_run"),
                                       0),
                    prefill_ms=rnd(mt.get("prefill_avg_time_per_run_ms")),
                    prefill_tps=rnd(mt.get("prefill_tokens_per_sec")),
                    decode_tps=rnd(
                        mt.get("eagle_overall_tokens_per_sec"
                               if spec else "generation_tokens_per_sec")),
                    accept_len=rnd(mt.get("eagle_avg_acceptance_rate"), 2),
                    gpu_mem_mb=rnd(mt.get("peak_gpu_memory_mb"), 0))
                if vlm and mt.get("multimodal_time_per_token_ms") and mt.get(
                        "prefill_total_runs"):
                    rec["vit_ms"] = rnd(mt.get("multimodal_avg_gpu_time_ms"))
                    rec["vit_tps"] = rnd(1000.0 /
                                         mt["multimodal_time_per_token_ms"])
                    rec["vit_tokens"] = rnd(
                        mt["multimodal_total_image_tokens"] /
                        mt["prefill_total_runs"], 0)
                recs.append({k: v for k, v in rec.items() if v is not None})
            else:
                skipped.append((path.name, r["config_id"], r["Batch Size"],
                                "no runtime metrics"))
            lb_key = (hardware, r["config_id"], r["Batch Size"])
            # llm_bench is dataset independent. Some releases ran it with the first prompt set, others with the
            # second; publish one run per configuration.
            if "llm_bench_prefill_e2e_time_ms" in mt and lb_key not in seen_bench:
                seen_bench.add(lb_key)
                rec = dict(common,
                           bench="llm_bench",
                           dataset="llm_bench (synthetic)",
                           source=f"{release} llm_bench")
                batch = int(r["Batch Size"])
                tokens = mt.get("llm_bench_input_len")
                # The benchmark logs per-sequence rates. Publish aggregate throughput over the whole batch, like the
                # runtime rows: batch x input tokens / prefill time, batch / decode step time.
                rec.update(
                    prefill_tokens=rnd(tokens, 0),
                    prefill_e2e_ms=rnd(mt["llm_bench_prefill_e2e_time_ms"]),
                    prefill_tps=rnd(batch * tokens * 1000.0 /
                                    mt["llm_bench_prefill_e2e_time_ms"])
                    if tokens else None,
                    decode_past_kv=rnd(mt.get("llm_bench_past_kv_len"), 0),
                    decode_tps=rnd(batch * 1000.0 /
                                   mt["llm_bench_decode_e2e_time_ms"])
                    if mt.get("llm_bench_decode_e2e_time_ms") else None)
                recs.append({k: v for k, v in rec.items() if v is not None})
            # Visual encoder at a fixed image size: llm_bench "visual" mode, one run per model, precision and batch.
            vit = VIT_INPUTS.get(model)
            if vlm and vit and mt.get("llm_bench_visual_e2e_time_ms"):
                key = (hardware, model, " / ".join(parts), r["Batch Size"])
                if key not in seen_vit or (mode == "Vanilla"
                                           and seen_vit[key][0] != "Vanilla"):
                    images = vit["images"] * int(r["Batch Size"])
                    tokens = vit["tokens_per_image"] * images
                    ms = mt["llm_bench_visual_e2e_time_ms"]
                    seen_vit[key] = (mode,
                                     dict(
                                         common,
                                         mode="Vanilla",
                                         bench="vit",
                                         dataset="llm_bench (synthetic image)",
                                         source=f"{release} llm_bench visual",
                                         image_size=vit["image_size"],
                                         vit_images=images,
                                         vit_tokens=tokens,
                                         vit_ms=rnd(ms),
                                         vit_tps=rnd(tokens * 1000.0 / ms)))
    recs += [rec for _, rec in seen_vit.values()]
    return recs, skipped


EDGE_RUNTIMES = {  # runtime column of the multi-runtime workbooks -> benchmark type
    "Edge-LLM offline (edge_onnx)": "specdec",
    "Edge-LLM server (AIPerf)": "serving"
}
EDGE_DATASETS = {
    "specdec": {
        "humaneval": "HumanEval",
        "mtbench": "MTBench (first turn)",
        "speedbench": "SPEED-Bench (880 prompts)"
    },
    "serving": {
        "humaneval": "HumanEval",
        "mtbench": "MTBench (all turns)",
        "speedbench": "SPEED-Bench (880 prompts)"
    }
}


def edge_runtime_records(release, wbdir):
    """Edge-LLM rows of workbooks that compare several runtimes (offline llm_inference and the OpenAI server)."""
    recs = []
    for path in sorted(Path(wbdir).glob("*parsed_output*.xlsx")):
        by, meta = defaultdict(dict), {}
        for r in load_sheet(path, "parsed_results"):
            bench = EDGE_RUNTIMES.get(r.get("Runtime"))
            if bench is None or r["Target Platform"] not in HARDWARE:
                continue
            key = (r["Target Platform"], r["Runtime"], r["config_id"],
                   r["Dataset"], r["Batch Size"])
            if r["Value"] is not None:
                by[key][r["Metric"]] = r["Value"]
            meta[key] = (bench, r)
        for key, mt in sorted(by.items(),
                              key=lambda kv: tuple(str(x) for x in kv[0])):
            bench, r = meta[key]
            model = canonical(r["Model Name"])
            method = r["config_id"][len(r["Model Name"]) + 1:].lower().replace(
                "-", "_")
            if method in ("fp16", "nvfp4_fp8kv", "vanilla"):
                method = "vanilla"
            base = r["Base Precision"]
            draft = r["Draft Precision"]
            prec = base if draft in (None, "-") else f"{base} / {draft}"
            rec = {
                "release": release,
                "hardware": HARDWARE[r["Target Platform"]],
                "model": model,
                "kind": "LLM",
                "mode": MODE[method],
                "precision": prec,
                "precision_primary": base.split(" (")[0],
                "batch": int(r["Batch Size"]),
                "config_id": r["config_id"],
                "bench": bench,
                "dataset": EDGE_DATASETS[bench][r["Dataset"]],
                "source":
                f"{release} Edge-LLM {'offline' if bench == 'specdec' else 'server'}",
                "decode_tps": rnd(mt.get("Decode Tokens/s")),
                "e2e_tps": rnd(mt.get("E2E Tokens/s")),
                "requests": rnd(mt.get("Requests"), 0)
            }
            if bench == "specdec":
                rec.update(prefill_ms=rnd(mt.get("Prefill Time (ms)")),
                           prefill_tps=rnd(mt.get("Prefill Tokens/s")),
                           accept_len=rnd(mt.get("Accept Length"), 2),
                           accept_ratio=rnd(mt.get("Acceptance Rate"), 3),
                           gpu_mem_mb=rnd(mt.get("Peak GPU Memory (MB)"), 0))
                if mt.get("Prefill Tokens/s") and mt.get("Prefill Time (ms)"):
                    rec["prefill_tokens"] = rnd(
                        mt["Prefill Tokens/s"] * mt["Prefill Time (ms)"] /
                        1000.0, 0)
            else:
                rec.update(ttft_ms=rnd(mt.get("Prefill Time (TTFT, ms)")))
                tps = mt.get("Prefill Tokens/s (input / TTFT)")
                if tps and mt.get("Prefill Time (TTFT, ms)"
                                  ):  # input tokens = tokens/s x TTFT
                    rec["prefill_tokens"] = rnd(
                        tps * mt["Prefill Time (TTFT, ms)"] / 1000.0, 0)
                    rec["prefill_tps"] = rnd(tps)
            dcfg = draft_config(
                bench, r["config_id"]) if method != "vanilla" else None
            if dcfg:
                rec["draft_config"] = dcfg
            if rec["decode_tps"] is not None:
                recs.append({k: v for k, v in rec.items() if v is not None})
    # Every method of a sweep prompts the same requests, so the average prompt length is the same; use the value
    # computed from a method that reports prefill throughput for the rows that do not.
    tokens = {}
    for r in recs:
        if "prefill_tokens" in r and r["bench"] == "specdec":
            tokens.setdefault((r["hardware"], r["model"], r["dataset"]),
                              r["prefill_tokens"])
    for r in recs:
        if r["bench"] == "specdec" and "prefill_tokens" not in r:
            t = tokens.get((r["hardware"], r["model"], r["dataset"]))
            if t:
                r["prefill_tokens"] = t
    return recs


def label_precision(label_prec):
    """'NVFP4-FP8KV' -> ('NVFP4', 'NVFP4 (FP8 KV)')."""
    p = label_prec.upper().replace("-FP8KV", "")
    return p, (f"{p} (FP8 KV)" if "FP8KV" in label_prec.upper() else p)


def serving_records(release, bc):
    recs = []
    for f in sorted(
            Path(bc).glob(
                "*/speed-bench/*/*/*/*/aiperf/profile_export_aiperf.json")):
        dev, model_prec, mode, workload = f.parts[-8], f.parts[-5], f.parts[
            -4], f.parts[-3]
        model, prec = model_prec.rsplit("-", 1)
        d = json.load(open(f))
        if not d.get("is_complete") or d.get("was_cancelled") or d.get(
                "error_summary"):
            raise SystemExit(f"incomplete or errored AIPerf export: {f}")
        g = lambda k, s="avg": (d.get(k) or {}).get(s)
        recs.append({
            "release":
            release,
            "hardware":
            HARDWARE[dev],
            "model":
            model,
            "kind":
            "LLM",
            "mode":
            MODE[mode],
            "precision":
            prec,
            "precision_primary":
            prec,
            "batch":
            1,
            "bench":
            "serving",
            "dataset":
            f"SPEED-Bench {workload}",
            "dataset_set":
            workload,
            "source":
            f"{release} SPEED-Bench serving (AIPerf)",
            "prefill_tokens":
            rnd(g("input_sequence_length"), 0),
            "ttft_ms":
            rnd(g("time_to_first_token")),
            "e2e_tps":
            rnd(g("output_token_throughput")),
            "decode_tps":
            rnd(1000.0 / g("inter_token_latency"))
            if g("inter_token_latency") else None,
            "requests":
            int(g("request_count"))
        })
    return [{k: v for k, v in r.items() if v is not None} for r in recs]


def specdec_records(release, bc):
    recs = []
    for f in sorted(
            Path(bc).glob(
                "*/speculative-decoding/*/inference_results/*_summary.json")):
        dev = f.parts[-5]
        stem = f.name[:-len("_summary.json")]
        left, right = stem.split("_spec_bench_")
        m = re.match(
            r"^(?P<method>[a-z0-9_]+)_bs(?P<bs>\d+)_(?P<ds>humaneval|mtbench)_gen(?P<gen>\d+)$",
            right)
        if not m:
            raise SystemExit(f"unrecognised spec-dec file name: {f.name}")
        precpart = "NVFP4-FP8KV" if left.endswith("NVFP4-FP8KV") else "FP16"
        left = left[:-len(precpart) - 1]
        label = m["method"].upper().replace("_", "-")
        model = left[:-len(label) - 1] if left.endswith(
            "-" + label) else left  # vanilla rows carry no method label
        m = dict(m.groupdict(), model=model, prec=precpart)
        s = json.load(open(f))
        profile = f.with_name(f.name[:-len("_summary.json")] + "_profile.json")
        tokens = (json.load(open(profile)).get("prefill") or {}
                  ).get("average_tokens_per_run") if profile.exists() else None
        prec_p, prec = label_precision(m["prec"] or "FP16")
        method = m["method"]
        recs.append({
            "release": release,
            "hardware": HARDWARE[dev],
            "model": m["model"],
            "kind": "LLM",
            "mode": MODE[method],
            "precision": prec,
            "precision_primary": prec_p,
            "batch": int(m["bs"]),
            "bench": "specdec",
            "dataset": {
                "humaneval": "HumanEval",
                "mtbench": "MTBench (first turn)"
            }[m["ds"]],
            "dataset_set": m["ds"],
            "source": f"{release} HumanEval / MT-Bench speculative decoding",
            "prefill_tokens": rnd(tokens, 0),
            "prefill_ms": rnd(s.get("prefill_average_ms")),
            "decode_tps": rnd(s.get("decode_tokens_per_second")),
            "e2e_tps": rnd(s.get("wall_clock_tokens_per_second")),
            "accept_len": rnd(s.get("average_accept_length"), 2),
            "gpu_mem_mb": rnd(s.get("peak_gpu_memory_mb"), 0),
            "max_new_tokens": int(m["gen"])
        })
    return [{k: v for k, v in r.items() if v is not None} for r in recs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--workbooks")
    ap.add_argument("--edge-runtimes")
    ap.add_argument("--fallback-workbooks")
    ap.add_argument("--bc")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recs, skipped = [], []
    if a.workbooks:
        r, s = workbook_records(a.release, a.workbooks, a.fallback_workbooks)
        recs += r
        skipped += s
    if a.edge_runtimes:
        recs += edge_runtime_records(a.release, a.edge_runtimes)
    if a.bc:
        recs += serving_records(a.release, a.bc) + specdec_records(
            a.release, a.bc)
    for r in recs:
        r["model"] = canonical(r["model"])
        r["run_mode"] = "Server" if r["bench"] == "serving" else "Offline"
    # A configuration measured with both prompt sets can produce two runs with the same prompt length. Keep the later
    # run (the newer prompt set) so every published row is unique.
    unique, replaced = {}, 0
    for r in recs:
        k = tuple(
            r.get(f) for f in ("hardware", "model", "kind", "mode",
                               "precision", "batch", "dataset", "bench",
                               "prefill_tokens", "decode_past_kv"))
        replaced += k in unique
        unique[k] = r
    recs = list(unique.values())
    print(f"dropped {replaced} repeated runs of the same configuration")
    for r in recs:
        r.pop("dataset_set", None)
    Path(a.out).write_text("[\n" + ",\n".join(
        json.dumps(r, ensure_ascii=False) for r in recs) + "\n]\n")
    print(
        f"{len(recs)} records; skipped {len(skipped)} configs without runtime metrics"
    )
    for b, n in sorted(Counter(r["bench"] for r in recs).items()):
        print("  ", b, n)
    for k, n in sorted(Counter(r["hardware"] for r in recs).items()):
        print("  ", k, n)
    if skipped:
        print(
            "skipped models:",
            sorted(
                Counter(str(s[1]).rsplit("_", 3)[0]
                        for s in skipped).items())[:12])


if __name__ == "__main__":
    main()
