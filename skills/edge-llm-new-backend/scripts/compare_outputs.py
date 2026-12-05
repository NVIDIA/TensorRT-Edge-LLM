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
"""Compares llm_inference outputs, request by request.

    # against another llm_inference output (another backend, batch size or cache setting):
    python compare_outputs.py OUTPUT.json --against OTHER.json [--logprob-tol 0.02]
    # against HuggingFace transformers greedy decoding of the same formatted prompts:
    python compare_outputs.py OUTPUT.json --against-hf HF_DIR [--min-tokens 32]
    # within one output: requests that must produce the same text (e.g. a repeated prompt):
    python compare_outputs.py OUTPUT.json --same 0 2

Greedy requests (top_k 1) only. Exit status 0 when every comparison passes.

--against requires identical text and, with --logprob-tol, log-probabilities (from num_logprobs) that agree.
--against-hf decodes each formatted prompt with the model in FP16 for as many
tokens as the request generated. A request passes when its output agrees with the reference for the first
min(--min-tokens, generated) tokens, or when the first difference is at a near-tie: the token the output chose is
within --tie-margin of the reference's top logit at that step. Two correct FP16 implementations can pick either
side of a tie, and everything after it is no longer comparable; the report names the step and both logits.
"""
import argparse
import json
import sys


def _responses(path):
    with open(path) as f:
        data = json.load(f)
    return sorted(data["responses"],
                  key=lambda r:
                  (r.get("request_idx", 0), r.get("batch_idx", 0)))


def _against(responses, other_path, logprob_tol):
    ok = True
    for mine, theirs in zip(responses, _responses(other_path), strict=True):
        same = mine["output_text"] == theirs["output_text"]
        detail = ""
        if same and logprob_tol is not None:
            worst = _logprob_gap(mine, theirs)
            same = worst is not None and worst <= logprob_tol
            detail = (
                " (no logprobs to compare; set num_logprobs in the input file)"
                if worst is None else
                f" (largest logprob difference {worst:.4f})")
        ok &= same
        print(f"request {mine.get('request_idx')}/{mine.get('batch_idx')}: "
              f"{'same' if same else 'DIFFERENT'}{detail}")
        if mine["output_text"] != theirs["output_text"]:
            print(f"  this : {mine['output_text'][:200]!r}")
            print(f"  other: {theirs['output_text'][:200]!r}")
    return ok


def _logprob_gap(mine, theirs):
    """Largest difference between the chosen tokens' log-probabilities, or None when either side has none."""
    a, b = mine.get("logprobs"), theirs.get("logprobs")
    if not a or not b or len(a) != len(b):
        return None
    worst = 0.0
    for x, y in zip(a, b):
        if not x or not y or x[0]["token_id"] != y[0]["token_id"]:
            return float("inf")
        worst = max(worst, abs(x[0]["logprob"] - y[0]["logprob"]))
    return worst


def _tie_at(model, tokenizer, prompt_ids, reference, step, output_text,
            margin):
    """Describes the tie when the output's token at @p step is within @p margin of the reference's top logit."""
    import torch

    with torch.no_grad():
        logits = model(torch.tensor([prompt_ids + reference[:step]
                                     ]).cuda()).logits[0, -1].float()
    top_values, top_ids = logits.topk(8)
    for value, token in zip(top_values.tolist(), top_ids.tolist()):
        if token == reference[step]:
            continue
        if output_text.startswith(
                tokenizer.decode(reference[:step] + [token],
                                 skip_special_tokens=True)):
            gap = top_values[0].item() - value
            if gap <= margin:
                return (
                    f"reference {tokenizer.decode([reference[step]])!r} {top_values[0].item():.3f}, "
                    f"output {tokenizer.decode([token])!r} {value:.3f}")
            return None
    return None


def _against_hf(responses, hf_dir, min_tokens, tie_margin):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # hf_dir is a local checkpoint directory; nothing is downloaded.
    tokenizer = AutoTokenizer.from_pretrained(
        hf_dir, local_files_only=True)  # nosec B615
    model = AutoModelForCausalLM.from_pretrained(
        hf_dir, torch_dtype=torch.float16,
        local_files_only=True).cuda().eval()  # nosec B615
    ok = True
    for r in responses:
        prompt = tokenizer(r["formatted_complete_request"],
                           add_special_tokens=False,
                           return_tensors="pt")
        generated = tokenizer(r["output_text"],
                              add_special_tokens=False)["input_ids"]
        budget = max(len(generated), 1)
        with torch.no_grad():
            out = model.generate(**{
                k: v.cuda()
                for k, v in prompt.items()
            },
                                 max_new_tokens=budget,
                                 do_sample=False)
        reference = out[0][prompt["input_ids"].shape[1]:].tolist()
        agree = 0
        while agree < len(reference) and r["output_text"].startswith(
                tokenizer.decode(reference[:agree + 1],
                                 skip_special_tokens=True)):
            agree += 1
        needed = min(min_tokens, len(reference))
        passed = agree >= needed
        verdict = "ok" if passed else "FAIL"
        if not passed:
            tie = _tie_at(model, tokenizer, prompt["input_ids"][0].tolist(),
                          reference, agree, r["output_text"], tie_margin)
            if tie is not None:
                passed = True
                verdict = f"ok (near-tie at token {agree}: {tie})"
        ok &= passed
        print(
            f"request {r.get('request_idx')}/{r.get('batch_idx')}: {agree}/{len(reference)} reference tokens agree "
            f"(need {needed}) {verdict}")
        if agree < len(reference):
            print(f"  output   : {r['output_text'][:200]!r}")
            print(
                f"  reference: {tokenizer.decode(reference, skip_special_tokens=True)[:200]!r}"
            )
    return ok


def _same(responses, indices):
    texts = [responses[i]["output_text"] for i in indices]
    ok = all(t == texts[0] for t in texts)
    print(f"requests {indices}: {'same' if ok else 'DIFFERENT'}")
    if not ok:
        for i, t in zip(indices, texts):
            print(f"  {i}: {t[:200]!r}")
    return ok


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("output")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--against")
    group.add_argument("--against-hf")
    group.add_argument("--same", type=int, nargs="+")
    ap.add_argument("--min-tokens", type=int, default=32)
    ap.add_argument(
        "--logprob-tol",
        type=float,
        default=None,
        help=
        "with --against: also require every generated token's log-probability to agree within this"
    )
    ap.add_argument("--tie-margin",
                    type=float,
                    default=0.1,
                    help="logit gap that counts as a tie (--against-hf)")
    args = ap.parse_args()

    responses = _responses(args.output)
    if args.against:
        ok = _against(responses, args.against, args.logprob_tol)
    elif args.against_hf:
        ok = _against_hf(responses, args.against_hf, args.min_tokens,
                         args.tie_margin)
    else:
        ok = _same(responses, args.same)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
