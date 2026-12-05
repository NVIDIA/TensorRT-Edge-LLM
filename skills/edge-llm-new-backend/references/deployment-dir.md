<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# The engine directory

`llm_inference --engine-dir DIR` reads the runtime's files from `DIR` and
passes `DIR` to your factory:

```text
DIR/
  backend.json             {"backend": "<name>"}
  config.json              runtime configuration
  embedding.safetensors    the runtime looks up token embeddings itself
  tokenizer.json, tokenizer_config.json, chat_template.jinja
  <name>/                  required: your platform's model, its compiled engine and/or weights
```

No `llm.engine` is needed. Keep `--tp-size` at 1.

## Writing the runtime files

`scripts/write_runtime_files.py` writes everything except your artifact from
a HuggingFace checkpoint of a dense decoder-only model. Run it from the
repository root with `PYTHONPATH=$PWD`, so it imports this checkout's
`tensorrt_edgellm`:

```bash
PYTHONPATH=$PWD python skills/edge-llm-new-backend/scripts/write_runtime_files.py \
  --hf-dir /path/to/hf/checkpoint --out /path/to/engine_dir --backend <name> \
  --max-batch-size 4 --max-input-len 1024 --max-kv-cache-capacity 4096
```

Add `--max-kv-pool-pages` for context reuse (verification V4). Size your
platform's artifact to the same limits ("Sizes" in `llm-decoder-ports.md`),
and check in `certify()` that the two agree.

## config.json fields to check

| Field | Meaning |
|---|---|
| `num_hidden_layers`, `num_key_value_heads`, `head_dim`, `hidden_size`, `num_attention_heads`, `vocab_size` | Model shape. |
| `kv_cache_dtype` | `fp16` in this skill's scope. |
| `builder_config.max_batch_size`, `max_input_len`, `max_kv_cache_capacity` | Sequences per step, rows per sequence, tokens per sequence. |
| `builder_config.max_kv_pool_pages` | Pages per layer pool, at least `max_batch_size · ceil(max_kv_cache_capacity / 128)`. |
| `builder_config.ragged_backend` | Must be `"entry_padded_compatibility"`. |
| `builder_config.max_lora_rank` | Leave out, or decline in `certify()`. |
