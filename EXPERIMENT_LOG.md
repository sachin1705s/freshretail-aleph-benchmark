# FreshRetailNet × Aleph experiment log

Updated: 2026-12-24

This file is the handoff/index for the benchmark. It records the current
results, what each link points to, and where the final artifacts live.

> The original Modal terminal output was not present in this checkout. The
> timeline below is reconstructed from `project_memory.md`,
> `benchmark_report.md`, and the output paths in the runner scripts. Treat it
> as a project log, not a verbatim copy of the remote logs.

## Where things live

| Item | Location | Status |
|---|---|---|
| Local orchestration code | This repository | Present |
| Large data, predictions, metrics, checkpoints, plots | Modal Volume `fresh-retail-aleph-benchmark` | Remote; not stored locally |
| Modal mount point | `/data` | Used by every Modal runner |
| FreshRetailNet-50K source | [Hugging Face dataset](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) | External source |
| Published comparison numbers | [FreshRetailNet-50K paper, Table 3](https://arxiv.org/html/2505.16319v6#S5.T3) | External reference |
| Official TFT baseline repository | [Dingdong-Inc/frn-50k-baseline](https://github.com/Dingdong-Inc/frn-50k-baseline) | Cloned by Modal at runtime |

The `/data/...` paths are paths inside the Modal container/volume. They are
not public web links and will not open from a normal browser. To inspect them,
run the relevant Modal function or add a small download/inspection command to
the runner. The GitHub, Hugging Face, and arXiv entries above are browser links.

## Reconstructed execution log

### 1. Pilot and feature preparation

- `modal_benchmark.py` was created as the Modal-first entrypoint.
- The initial pilot streams a small sample and writes `/data/metadata.json`.
- The full feature pipeline writes source data and derived parquet files under
  `/data/full/`.
- `lag_features.py` adds leakage-safe sales and stockout lags, rolling demand
  statistics, calendar, promotion, weather, and activity features.
- The supervised setup predicts the next day from each store/product history;
  the official evaluation uses a seven-day horizon.

### 2. Raw-sales Aleph baseline

- The lightweight linear Aleph-style benchmark was run on raw observed sales.
- The official seven-day comparison currently reports:
  - daily WAPE `35.29%`, daily WPE `+0.24%`;
  - seven-day WAPE `19.66%`, seven-day WPE `+0.24%`.
- A five-origin rolling evaluation reports mean daily WAPE `35.77%` with
  standard deviation `0.68` percentage points and mean WPE `+0.32%`.

### 3. Latent-demand recovery

- `modal_recovery.py` ran the repository's official DLinear recovery pipeline.
- The resulting artifact is `/data/full/recovered_demand.parquet`, with about
  `4.5 million` rows.
- The recovery training MAE was approximately `0.047`; this is not a
  forecasting WAPE and must not be compared directly with the benchmark table.
- The recovered-demand summary is written to
  `/data/full/recovered_demand_summary.json`.

### 4. Recovered-demand Aleph and nonlinear controls

- The recovered-demand Aleph linear control reports daily WAPE `37.52%`, daily
  WPE `+13.57%`, and seven-day WAPE `22.95%`.
- The residual hybrid (`modal_aleph_nonlinear.py`) improves the current pilot to
  `34.33%` daily WAPE and `18.09%` seven-day WAPE on recovered demand.
- The raw-sales hybrid reports `34.36%` daily WAPE and `17.91%` seven-day WAPE.
- The pure nonlinear comparison performs worse than the hybrid in this pilot:
  raw `35.35%` daily WAPE and recovered `36.61%` daily WAPE.
- These hybrid results are external residual/tree corrections over the linear
  baseline; they are not evidence of a nonlinear Aleph core.

### 5. TFT comparison

- The local raw-sales TFT run reports daily WAPE `33.54%`, daily WPE `−5.79%`,
  and seven-day WAPE `18.52%`.
- The recovered-demand TFT run was started but stopped/deprioritized; no final
  local recovered-demand TFT metric is available.
- Published paper references are daily metrics only: raw TFT `31.75%` WAPE;
  recovered-demand TFT values range from `29.02%` to `29.71%` WAPE depending
  on the recovery model. These are external reference numbers, not local runs.

### 6. Aleph API fit/fine-tune run

- `modal_aleph_finetune.py` implements the actual Aleph API `fit()` →
  `fine_tune()` workflow.
- It checkpoints the raw track to
  `/data/full/aleph_raw_fit_finetune_metrics.json` and writes the combined
  result to `/data/full/aleph_fit_finetune_metrics.json`.
- Final fit/fine-tune metrics were still pending in the latest project notes;
  do not treat the control metrics above as API fine-tune results.
- Progress messages are stored in the Modal Dict named
  `fresh-retail-aleph-finetune-status` by the runner.

### 7. CUDA Aleph API rerun — 2026-12-24

- Retrieved `Aquinf03/aleph` at commit
  `db5f52dd16a74781603a3ac0b0f5c41ebcfdbb1f` into `/Users/sachin/aleph-upstream`.
- Updated `modal_aleph_finetune.py` to package that source, install CUDA PyTorch,
  request an A10G, bind Aleph's GQA backbone to `cuda`, and add the residual
  boosting hybrid stage after fine-tuning.
- The run verified one NVIDIA A10 (`torch 2.16.0+cu132`, CUDA capability 8.6).
- Raw and recovered tracks each used 25,000 fit rows, 5,000 fine-tune rows, and
  1,000 test rows. Results:

  | Track | Fine-tuned WAPE | Fine-tuned WPE | Hybrid WAPE | Hybrid WPE |
  |---|---:|---:|---:|---:|
  | Raw sales | 69.69% | −11.08% | 39.57% | −0.14% |
  | Recovered demand | 73.60% | −0.68% | 43.36% | +14.18% |

- The metrics are from the bounded CUDA API rerun and should not replace the
  earlier full-pilot hybrid table without a full-size evaluation.

### 8. Full CUDA closure — 2026-12-25

- Full-run target was 2,750,000 fit rows, 399,238 fine-tune rows, and 50,000
  evaluation rows per raw/recovered track on an H100 80GB.
- The first full H100 attempt reached 100% raw fit encoding but failed during
  Aleph's unchunked calibration prediction with CUDA OOM.
- A later attempt added chunked fit and prediction encoding, but the detached
  job was canceled near the end of raw fit and never produced final metrics.
- No full raw/recovered API fine-tuning result exists. The only valid API
  metrics currently available are the bounded CUDA results in section 7.
- The complete conversation/run handoff is recorded in
  [`CONVERSATION_LOG.md`](CONVERSATION_LOG.md).

## Final artifact index

### Local files

| File | Purpose |
|---|---|
| [`README.md`](README.md) | Setup and first-pilot instructions |
| [`project_memory.md`](project_memory.md) | Detailed project state and caveats |
| [`benchmark_report.md`](benchmark_report.md) | Readable results report |
| [`lag_features.py`](lag_features.py) | Leakage-safe temporal feature generation |
| [`modal_benchmark.py`](modal_benchmark.py) | Pilot, full data prep, and linear benchmark |
| [`modal_recovery.py`](modal_recovery.py) | DLinear latent-demand recovery |
| [`modal_aleph_rolling.py`](modal_aleph_rolling.py) | Five rolling-origin evaluation |
| [`modal_aleph_finetune.py`](modal_aleph_finetune.py) | Aleph API fit/fine-tune runner |
| [`modal_aleph_nonlinear.py`](modal_aleph_nonlinear.py) | Residual nonlinear correction |
| [`modal_aleph_pure_compare.py`](modal_aleph_pure_compare.py) | Pure nonlinear/hybrid comparison |
| [`modal_tft.py`](modal_tft.py) | Raw-sales TFT runner |
| [`modal_tft_recovered.py`](modal_tft_recovered.py) | Recovered-demand TFT runner |

### Modal Volume artifacts

| Artifact | Expected path |
|---|---|
| Pilot metadata | `/data/metadata.json` |
| Pilot features and splits | `/data/pilot/raw_features.parquet`, `train.parquet`, `valid.parquet`, `test.parquet` |
| Full source data | `/data/full/source/data/train.parquet`, `/data/full/source/data/eval.parquet` |
| Full feature data and splits | `/data/full/features.parquet`, `train.parquet`, `valid.parquet`, `test.parquet` |
| Official evaluation data | `/data/full/official_train.parquet`, `/data/full/official_eval.parquet` |
| Recovered demand | `/data/full/recovered_demand.parquet` |
| Recovery summary | `/data/full/recovered_demand_summary.json` |
| Linear/hybrid/pure comparison metrics | `/data/full/aleph_residual_boosting_metrics.json`, `/data/full/aleph_pure_hybrid_aggregate_metrics.json` |
| Aleph API metrics | `/data/full/aleph_raw_fit_finetune_metrics.json`, `/data/full/aleph_fit_finetune_metrics.json` |
| TFT predictions and metrics | `/data/tft/tft_official_predictions.parquet`, `/data/tft/tft_metrics.json` |
| Recovered TFT predictions and metrics | `/data/tft/tft_recovered_predictions.parquet`, `/data/tft/tft_recovered_metrics.json` |

## Open items before calling this final

1. Retrieve or rerun the Aleph API fit/fine-tune metrics.
2. Recompute no-stockout scores with a day-by-day mask shared by Aleph and TFT.
3. Confirm which Modal artifacts currently exist; this checkout contains no
   remote manifest or raw Modal logs.
4. Only then update the headline comparison as final.

