<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Flax checkpoint converter

The converter transforms a supported local Orbax/Flax checkpoint into the
Hugging Face-style checkpoint directory consumed by TensorRT Edge-LLM. JAX and
Flax are used only while reading and transforming checkpoint tensors; the
resulting directory follows the existing Edge-LLM checkpoint interface.

## How it works

```text
CLI model-family selection
    -> family ConversionRequest validation
    -> family OrbaxCheckpointReader restore
    -> family CheckpointAdapter mapping and HF config
    -> shared tensor transforms
    -> shared HFCheckpointWriter with family write policy
    -> atomic HF-style checkpoint directory
```

The package root contains family-independent interfaces and implementations:

- `schema.py`: abstract request, common path/resource validation, errors, and
  conversion result.
- `converter.py`: abstract request construction and conversion interface.
- `source.py`: abstract Orbax reader and common restore error handling.
- `adapter.py` and `variant.py`: abstract mapping and model-variant interfaces.
- `transforms.py`: shared layout and dtype transformations.
- `writer.py`: deterministic safetensors partitioning, serialization, indexing,
  hashing, and atomic publication.
- `models/__init__.py`: private family-converter registry.
- `cli.py`: common argument parsing and abstract converter dispatch.

Each `models/<family>/` package owns its request constraints, source API,
adapter, variant definitions, tokenizer validation, provider assets,
provenance, and writer policy.

## Installation

Use an isolated Python 3.12 environment so converter-only JAX/Flax dependencies
do not become Edge-LLM runtime dependencies:

```bash
python3.12 -m venv .venv-flax-converter
source .venv-flax-converter/bin/activate
python -m pip install -r experimental/checkpoint_converters/requirements.txt
```

## Obtain Gemma4 checkpoints and model tokenizer assets

The converter does not download checkpoints or tokenizer assets. Download all
objects under one of the supported public Orbax checkpoint prefixes and
preserve their relative paths in one local checkpoint directory:

- [Gemma4 E2B IT](https://storage.googleapis.com/gemma-data/checkpoints/gemma4-e2b-it/)
- [Gemma4 26B A4B IT](https://storage.googleapis.com/gemma-data/checkpoints/gemma4-26b-a4b-it/)

Provide the **model tokenizer** used to train the JAX checkpoint. For the public
checkpoints above, you can obtain these assets from the matching Hugging Face
reference revision in the support matrix. For a custom checkpoint with the same
supported architecture, supply that model's own tokenizer assets instead. A local
Hugging Face weight checkpoint is not required: every output weight comes from
the supplied JAX checkpoint, not from the reference model.

The model tokenizer directory must contain exactly `generation_config.json`,
`tokenizer.json`, `tokenizer_config.json`, and `chat_template.jinja`. The converter
preserves these files byte-for-byte in its output.

### Vocabulary and special-token consistency

The converter derives vocabulary capacity from the JAX input embedding tensor.
The complete model tokenizer vocabulary, including added tokens, must have one
unique, contiguous ID per embedding row. Padded or uncovered rows are rejected.
For E2B, the per-layer embedding table must have the same vocabulary capacity.
Other architecture dimensions remain fixed by the selected Gemma4 variant.

Special-token IDs are resolved from the supplied token spellings and ID map,
not from constants for the public model. The converter checks consistency across
vocabulary entries, added tokens, tokenizer roles, generation settings, and
post-processor token IDs. Conflicting assets fail conversion; it does not remap
token IDs or reorder embedding rows to repair a mismatch.

Generated `config.json` uses:

- The source vocabulary capacity for `text_config.vocab_size` and
  `text_config.vocab_size_per_layer_input`.
- The model tokenizer's BOS, EOS, pad, and mask IDs in `text_config`, and its
  image, audio, and video IDs in the root configuration.
- The complete `generation_config.json` EOS stop set in the root
  `eos_token_id` array. The text configuration's scalar EOS identifies the
  tokenizer's `eos_token`; it need not equal the complete generation stop set.
  For the public tokenizer, this means root stop IDs `[1, 106, 50]`, rather
  than the reference config's `[1, 106]`.

The supported serialization remains GemmaTokenizer with the `tokenizers`
backend and byte-fallback BPE. The tokenizer config must declare the existing
Gemma4 token roles and one video token in `extra_special_tokens`. Custom IDs,
spellings, and vocabulary sizes do not imply support for a different tokenizer
algorithm. Conversion checks structural consistency, not whether the tokenizer
was actually used in training or whether every tokenizer operation has runtime
parity. Validate custom checkpoints through export, engine build, and inference.

Speculative decoding is not newly enabled by this conversion change. An MTP
assistant must match the base model's vocabulary and token-ID map. Do not assume
a stock assistant works with a custom tokenizer; other draft methods also need
compatible token metadata, including their mask token.

## Interface

```bash
python -m experimental.checkpoint_converters.cli \
  --model-family gemma4 \
  --model-variant gemma-4-26B-A4B-it \
  --checkpoint-path /path/to/orbax-checkpoint \
  --tokenizer-path /path/to/model-tokenizer-assets \
  --output-path /path/to/hf-checkpoint
```

| Argument | Description |
| --- | --- |
| `--model-family` | Registered family converter to use. |
| `--model-variant` | Exact family variant. Defaults to `gemma-4-E2B-it`. |
| `--checkpoint-path` | Existing local Orbax checkpoint directory. |
| `--tokenizer-path` | Existing local directory containing the model's tokenizer assets. |
| `--output-path` | Absent or empty destination directory. |
| `--restore-concurrent-gb` | Orbax restore concurrency bound in GB; default `16`. |
| `--max-checkpoint-file-bytes` | Planned tensor payload bound per safetensors file; default `5 GiB`. |

The converter validates paths and tokenizer assets before restoring model memory,
then checks vocabulary capacity and tensor geometry against the restored checkpoint.
Publication uses a sibling staging directory and one final rename, so an incomplete
conversion is not exposed at the requested output path.

## Output

A successful conversion publishes:

- `model-*-of-*.safetensors`
- `model.safetensors.index.json`
- `config.json`
- model tokenizer assets, including the supplied chat template
- `conversion.json` containing source/reference revisions, dtype policy,
  mapping digest, file hashes, and tensor counts

Correctness is validated through the normal Edge-LLM end-to-end sequence:
checkpoint conversion, export or direct build, engine build, and inference.

## Adding a model family

A new family package implements the shared interfaces and registers one
`CheckpointConverter` instance in `models/__init__.py`:

```text
models/<family>/schema.py   ConversionRequest subclass and validation
models/<family>/source.py   OrbaxCheckpointReader subclass
models/<family>/converter.py  CheckpointConverter implementation
models/<family>/flax_adapter.py  CheckpointAdapter implementation
models/<family>/variant.py  CheckpointVariant implementation
models/<family>/writer.py   CheckpointWritePolicy implementation
```

Family-specific tensor names, tokenizer rules, source APIs, revision pins, and
oversize tensor policies must not be added to the package-root modules.

## Support matrix

HF reference revisions identify the architecture and output-schema reference,
not the provenance of a custom tokenizer or its weights. The output manifest's
file hashes identify the actual supplied model tokenizer assets.


| Family | Variant | Source format | Source revision | HF reference revision | Conversion | Modality |
| --- | --- | --- | --- | --- | --- | --- |
| `gemma4` | `gemma-4-E2B-it` | Orbax, canonical FP32 | `google-deepmind/gemma@0f7e7420e84c6789d96ba465608d2a008ecb443d` | `google/gemma-4-e2b-it@3e22461f65e89153144f8adb70e3b8c2cc9845a7` | FP32 to BF16, round-to-nearest-even | Text only |
| `gemma4` | `gemma-4-26B-A4B-it` | Orbax, canonical FP32 | `google-deepmind/gemma@0f7e7420e84c6789d96ba465608d2a008ecb443d` | `google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52` | FP32 to BF16, round-to-nearest-even | Text only |
