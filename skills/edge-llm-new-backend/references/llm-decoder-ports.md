<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Bindings of a decoder-only LLM

What the runtime binds each step for a plain decoder-only attention LLM
(Qwen3- or Llama-style: no LoRA, no sliding window, no speculative decoding,
no multimodal input). Everything here is the **ragged decoder contract**
selected by `builder_config.ragged_backend = "entry_padded_compatibility"`.

Names are constants in `cpp/common/bindingNames.h`. All buffers are device
memory: `map.get(name)` in `prepare()`. Shapes are those of this step,
`registry.resolveShape(spec.shape, dims)`, not the tensor's allocation (see
`executor.md`). The runtime binds more than a plain model needs; read only
what yours uses.

## Symbols

| Symbol | Meaning |
|---|---|
| N | Sequences in this step. |
| T | Physical rows in this step. |
| S_pad | Rows given to each sequence in an entry-padded step: the largest query length in the step. T = N · S_pad. |
| q_i | Real (unpadded) rows of sequence i: `query_lengths[i]`. |
| p_i | Tokens of sequence i already in the cache before this step: `past_lengths[i]`. |
| P | Pages in each layer's pool: `builder_config.max_kv_pool_pages`. |
| M | Page-table width: `ceil(max_kv_cache_capacity / 128)`, `rt::computeMaxPagesPerSeq()`. |
| Hq, Hkv, D, H | Query heads, KV heads, head dim, hidden size, from `config.json`. |

## Batch layout

**Entry-padded** (the default): context work and decode work never share a
step. Sequence i owns physical rows `[i·S_pad, (i+1)·S_pad)`; its first q_i
rows are real, the rest are padding.

```text
prefill of 2 prompts, lengths 3 and 5:  S_pad = 5, T = 10
row:        0  1  2  3  4 | 5  6  7  8  9
sequence:   0  0  0  0  0 | 1  1  1  1  1
real?       y  y  y  .  . | y  y  y  y  y
positions:  0  1  2 -1 -1 | 0  1  2  3  4
```

Decode is the same layout with q_i = 1 and S_pad = 1, so T = N and there is
no padding.

**Compact** (only when the backend declares compact steps, see
`executor.md`): rows are packed with no
padding, context sequences first. Leave compact out until the entry-padded
path passes verification.

## Inputs

| Binding | dtype | Shape | Meaning |
|---|---|---|---|
| `inputs_embeds` | FP16 | [T, H] | Embedding of each physical row's token. The runtime did the lookup. Padding rows hold the embedding of token 0; ignore them. |
| `positions` | INT32 | [T] | Absolute position of each row: p_i + j for real row j of sequence i, −1 for padding rows. Use it for RoPE. |
| `query_start_offsets` | INT32 | [N + 1] | First physical row of each sequence; the last entry is T. Entry-padded: i · S_pad. |
| `query_lengths` | INT32 | [N] | q_i, at least 1. A row is real if and only if its index within its sequence is below q_i. |
| `past_lengths` | INT32 | [N] | p_i. 0 for a fresh prompt; positive for a reused prefix, a chunk, or decode. |
| `attention_sequence_lengths` | INT32 | [N] | p_i + q_i: the tokens sequence i attends to after this step. |
| `kv_page_table` | INT32 | [N, 2, M] | Pages of sequence i (see "KV cache"). Row i belongs to execution row i of this step. |
| `logits_indices` | INT64 | [L] | Physical row whose hidden state produces logits row k: the last real row of each sequence, `query_start_offsets[i] + q_i − 1`. L = N. |
| `rope_rotary_cos_sin` | FP32 | [T, R] | Optional. Per row, `[cos θ_0 … cos θ_{R/2−1}, sin θ_0 … sin θ_{R/2−1}]` at that row's position, with the model's RoPE scaling already applied; zero for padding rows. R = `head_dim · partial_rotary_factor`. Use it to avoid re-implementing RoPE scaling; otherwise compute RoPE from `positions`. |
| `state_indices` | INT32 | [N] | Resident slot of each sequence. Pure-attention models do not need it: `kv_page_table` is already per execution row. |
| `execution_phase_marker`, `context_sequence_count_carrier` | INT32 | shape only | TensorRT routing carriers; the payload is never written. Their extents are `dims.executionPhaseLen` and `dims.contextSequenceCount`. Ignore them. |

## KV cache

Per attention layer l the runtime binds **one** pool under two names,
`past_key_values_<l>` and `present_key_values_<l>` (`binding_names::
formatKVCacheName(l, isPast)`). Both names are the same memory; use either.

- dtype: `kv_cache_dtype` from `config.json` (FP16 for `"fp16"`).
- Shape: `[2, P, 128, Hkv, D]`. 128 tokens per page is fixed
  (`rt::kTOKENS_PER_PAGE`, `cpp/common/pagedKvTypes.h`).
- Treat the pool as `2·P` pages of `[128][Hkv][D]` elements: pages `0 … P−1`
  hold K, pages `P … 2P−1` hold V.
- `kv_page_table[i][0][m]` is the **K page** holding tokens
  `[128·m, 128·m + 128)` of sequence i, in `[0, P)`.
  `kv_page_table[i][1][m]` is its **V page**, always the K page + P. Entries
  past the sequence's length are −1.
- Element offset of K for token t of sequence i, KV head h, channel d:

  ```text
  page = kv_page_table[i][0][t / 128]
  ((page · 128 + t % 128) · Hkv + h) · D + d
  ```

  V is the same with `kv_page_table[i][1][t / 128]`. Equivalently, the V
  pool starts `P · 128 · Hkv · D` elements after the K pool and uses the K
  page ids.
- Pages of one sequence are not contiguous. With context reuse, several
  sequences may point at the same prefix pages; never write below p_i.

**The model writes the cache.** For real row j of sequence i, write K (after
qk-norm and RoPE, if the model has them) and V at token index t = p_i + j.
Write nothing for padding rows. The runtime only advances its length
bookkeeping after the step.

**Attention.** Real row j of sequence i attends causally to cache tokens
`0 … p_i + j` of sequence i, including the K/V written by this step. Scale
1/√D unless the model says otherwise.

## Outputs

| Binding | dtype | Shape | Meaning |
|---|---|---|---|
| `logits` | FP32 | [L, V] | Row k = LM head of the final-normed hidden state of row `logits_indices[k]`. V = `vocab_size` (or `reduced_vocab_size` when set). |
| `present_key_values_<l>` | `kv_cache_dtype` | [2, P, 128, Hkv, D] | The cache, written in place. |

The runtime reads logits as raw (unnormalized) values and samples itself.

## Per phase

`dims.executionPhaseLen` as an `ExecutionPhase`:

| | `kContextPrefill` | `kContextChunk` | `kAutoregressiveDecode` |
|---|---|---|---|
| p_i | all 0 | some > 0 | committed length |
| T | N · S_pad | N · S_pad | N |
| padding rows | yes | yes | no |
| L | N | N | N |

N is at most `max_batch_size` for every phase, prefill included.

## Sizes

From `config.json`:

- Sequences per step: up to `builder_config.max_batch_size`.
- Rows per step: up to `max_batch_size · max_input_len`.
- Tokens per sequence (cached + new): up to `max_kv_cache_capacity`.
- Page-table width M = `ceil(max_kv_cache_capacity / 128)`.
- Pool pages P = `builder_config.max_kv_pool_pages`, at least
  `max_batch_size · M`.

Size every platform-side limit (batch, rows per call, context length,
workspace) to cover these, or reject the engine directory in the factory or
`certify()`.

## Model details the runtime does not pass

The runtime passes no weights and no hyperparameters per step. The adapter
or the platform reads them from its own artifact. For Qwen3: Q and K get a
per-head RMSNorm over D (weights `q_norm`, `k_norm`, `rms_norm_eps`) before
RoPE; RoPE is rotate-half (non-interleaved); GQA maps query head h to KV head
`h / (Hq / Hkv)`.
