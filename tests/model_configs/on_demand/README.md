<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# On-demand model cases

These model documents are not part of regular L0 selection. Run them through
[custom MR L0](../README.md#custom-mr-l0-run), or select them locally:

```bash
python3 -m pytest tests --rootdir=. --priority=l0_e2e_b100 \
  --additional-model-config=tests/model_configs/on_demand/lfm3_1_7b.yml \
  -k LFM3 --collect-only -q
```

Follow the [test setup and baseline procedure](../README.md#check-collection-and-run)
before executing the collected cases. ONNX generation needs the corresponding
`l0_onnx_export_2` case first.

LFM3 few-layer cases need `EDGE_LLM_GOLDEN_PYTHON` pointing to an isolated
Transformers installation with native LFM3 support. Weightless cases require
`ENABLE_EXPERIMENTAL_WEIGHTLESS=ON` and matching TensorRT refit libraries.
