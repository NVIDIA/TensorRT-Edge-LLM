# Performance data

The interactive page `docs/source/user_guide/performance/performance-benchmarks.md` is generated from the files in
this directory. Results are data, not hand-edited Markdown tables.

```
docs/perf/
  data/
    v<release>.json     one record per measurement, one file per release
  tools/
    import_results.py   turn a release's benchmark outputs into data/v<release>.json
    model_names.py      one canonical name per model (the importer and the page-data build both use it)
    drafting_configs.json  tree top-K, draft steps and verify tokens per speculative configuration of the v0.12.0 sweep
    vit_inputs.json     fixed image size and image tokens per model for the visual-encoder runs
    build_site_data.py  data/*.json -> docs/source/_static/perf/perf-data.js (what the page loads)
docs/source/_static/perf/
  perf-data.js          generated, commit it
  perf-explorer.js      the page (no dependencies)
  perf-explorer.css     styles, follows the documentation theme's light and dark colors
```

## Adding a release

1. Import the release outputs:

   ```bash
   python3 -m pip install openpyxl
   python3 docs/perf/tools/import_results.py --release v0.12.1 \
       --workbooks <dir with the per-device parsed-output .xlsx files> \
       --edge-runtimes <dir with multi-runtime comparison workbooks> \
       --fallback-workbooks <dir with an earlier export of the same release, used only to fill missing values> \
       --bc <dir with <Device>/speed-bench and <Device>/speculative-decoding> \
       --out docs/perf/data/v0.12.1.json
   ```

   Every input is optional; pass what the release produced. Workbooks of a second prompt set carry `new` or `latest` in
   the file name. The importer reads the dataset from the prompt set, skips platforms that are not published, stops on
   incomplete or errored AIPerf exports, and reports configurations that produced no runtime metrics.
2. Add the fixed image size of any new VLM to `vit_inputs.json` (the visual-encoder log prints it), and any new model
   alias to `model_names.py`.
3. Rebuild the page data and commit both files:

   ```bash
   python3 docs/perf/tools/build_site_data.py   # the docs build (conf.py) also runs this, so the page always matches the data
   ```

   The build stops on duplicate rows and on non-canonical model names.

## Record schema

One JSON object per measurement. Fields that do not apply to a measurement are omitted.

| Field | Meaning |
|-------|---------|
| `release`, `hardware` | Release tag (`v0.11.1`) and hardware platform name |
| `model`, `kind` | Model name and `LLM` or `VLM` |
| `mode` | `Vanilla`, `MTP`, `EAGLE3`, `DFlash`, `DFlash DDTree`, `DSpark`, `JetSpec`, ... |
| `precision`, `precision_primary` | Full precision string (`NVFP4 / NVFP4 / FP16` = base / draft / visual) and the base precision used by the precision filter |
| `batch`, `dataset`, `bench` | Batch size, dataset label, and benchmark type: `runtime`, `llm_bench`, `vit`, `serving` or `specdec` |
| `prefill_tokens`, `prefill_ms`, `prefill_tps`, `prefill_e2e_ms` | Prompt length, prefill time and throughput, `llm_bench` prefill end-to-end time |
| `decode_tps`, `e2e_tps`, `ttft_ms`, `gpu_mem_mb` | Decode and end-to-end throughput, serving time to first token, peak memory |
| `accept_len`, `accept_ratio` | Acceptance length (tokens accepted per verify step) and acceptance rate (accepted / proposed draft tokens) |
| `run_mode`, `draft_config` | `Offline` or `Server`; speculative drafting settings (display only, not a filter) |
| `vit_ms`, `vit_tokens`, `vit_tps`, `vit_images`, `image_size`, `decode_past_kv` | Visual encoder time, image tokens, throughput, images per run and fixed image size; `llm_bench` decode parameter |
| `source`, `draft_model`, `config_id` | Provenance label, draft model where known, internal configuration id (never published) |

`build_site_data.py` drops `config_id` from the published file. Keep the metric definitions in the page's
**Definitions** table in sync when a new field is added.
