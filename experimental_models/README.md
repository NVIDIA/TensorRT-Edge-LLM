# Experimental Models

This tree hosts experimental model integrations that are **not** first-class models in the core
`tensorrt_edgellm` (Python export) / `cpp` (C++ runtime) packages. Code here **links against and reuses** the
core libraries (KV cache, builders, kernels, ONNX export utilities, runner patterns) rather than duplicating
them, and follows the same runtime design conventions as `cpp/` (a runner owns its config, device buffers and
TensorRT context, and drives its loop in-process on the GPU).

It is built only when `-DBUILD_EXPERIMENTAL_MODELS=ON` is passed to CMake.

## Models

| Model | Path | Status |
|-------|------|--------|
| Cosmos3-Edge | `cosmos3/` | autoregressive text scaffolding + diffusion policy / action generation |
| GR00T N1.7 | `gr00t_n1d7/` | FP16 flow-matching VLA policy; `GR00T-N1.7-LIBERO` `libero_10` checkpoint, `libero_sim` embodiment |
| Nemotron-3.5-ASR | `nemotron3_5_asr/` | offline (batch 1) RNN-T speech transcription (FastConformer encoder + LSTM prediction network; no LLM backbone) |
| pi0.5 | `pi05/` | FP16 flow-matching VLA policy; openpi's `pi05_libero`, `pi05_droid` and `pi05_aloha` contracts |

See each model's `README.md` (e.g. `cosmos3/README.md`, `nemotron3_5_asr/README.md`, `pi05/README.md`)
for details.
