# Aleph fine-tuning conversation and run handoff

Updated: 2026-12-25

This file records the relevant conversation decisions, commands, and artifact
status so the experiment can be resumed without relying on chat history.

## Requested workflow

1. Retrieve updated Aleph code from `https://github.com/Aquinf03/aleph`.
2. Review the existing benchmark memory, experiment log, and conversation update.
3. Fine-tune Aleph on raw sales and recovered demand for the hybrid model using CUDA.
4. Run the full dataset rather than the bounded sample.

## Source and model

- Upstream checkout: `/Users/sachin/aleph-upstream`
- Aleph commit: `db5f52dd16a74781603a3ac0b0f5c41ebcfdbb1f`
- Model: `aleph-base`, GQA backbone, 32 dimensions, 4 heads, 2 KV groups,
  2 layers, LoRA adapter, frozen core.
- Hybrid definition: fine-tuned Aleph prediction plus a
  `HistGradientBoostingRegressor` residual correction.

## Data and full-run target

- FreshRetailNet-50K source: 4,500,000 train rows and 350,000 evaluation rows.
- Feature rows: 3,100,000 per raw/recovered track.
- Full fit rows: 2,750,000 per track.
- Full fine-tune rows: 399,238 per track.
- Full evaluation rows: 50,000 per track.
- Horizon: seven daily targets.

## Run history

### Bounded CUDA run — completed

- Hardware: NVIDIA A10, `torch 2.16.0+cu132`.
- Samples: 25,000 fit, 5,000 fine-tune, 1,000 test per track.
- Raw: fine-tuned WAPE/WPE `69.69% / -11.08%`; hybrid `39.57% / -0.14%`.
- Recovered: fine-tuned WAPE/WPE `73.60% / -0.68%`; hybrid
  `43.36% / +14.18%`.
- These are valid bounded-run results, not full-data results.

### Full H100 attempt 1 — stopped by client disconnect

- Modal app: `ap-FfuAu6WE4KsHl8fBRcowyg`
- Reached 38.1% of raw fit encoding before the local client disconnected.

### Full H100 attempt 2 — failed during calibration

- Modal app: `ap-HCZXMY3ewx5Mss3uVPBzEf`
- Completed raw fit encoding to 100%.
- Failed in Aleph `_fit_calibration()` because `Predictor.predict()` encoded
  all 2,750,000 examples in one CUDA batch and exhausted the 80GB H100.
- No full metrics were produced.

### Full H100 attempt 3 — stopped near completion

- Modal app: `ap-FgmriOKMv9Dg769nCMpNNW`
- Reached 95.3% of raw fit encoding.
- Received a Modal cancellation signal before producing full metrics.

### Full H100 attempt 4 — closed with no final result

- Modal app: `ap-39stPMyZGIwRRGlkMHrKXN`
- Added chunked prediction/calibration and relaunched detached.
- At the time of closure it was still in raw full-fit processing; no final
  full-run metrics were available.

## Code changes made for the full run

- `modal_aleph_finetune.py`: H100, float32 CUDA path, 32,768-row batches,
  eight-hour timeout, checkpoint validation/reuse, and hybrid metrics.
- `/Users/sachin/aleph-upstream/src/train/loop.py`: chunked fit encoding and
  progress logs with rows, percentage, elapsed time, and ETA.
- `/Users/sachin/aleph-upstream/src/models/gqa.py`: float32 on CUDA.
- `/Users/sachin/aleph-upstream/src/models/predictor.py`: chunked prediction
  encoding to prevent full-manifest CUDA OOM.

## Artifact truth table

| Artifact | Status |
|---|---|
| `/data/full/aleph_fit_finetune_metrics.json` | Existing bounded-run output; not full-run output |
| `/data/full/aleph_raw_fit_finetune_metrics.json` | Existing bounded/raw checkpoint; not full-run output |
| `/data/full/aleph_raw_fit.json` | Checkpoint exists, but must be checked for row count before reuse |
| `/data/full/aleph_recovered_fit.json` | Checkpoint exists, but must be checked for row count before reuse |
| Full raw/recovered fine-tuned metrics | Not produced |

No active Aleph benchmark app was present when this handoff was written.

## Restart command

```bash
cd /Users/sachin/freshretail-aleph-benchmark
modal run -d modal_aleph_finetune.py
```

Do not report the bounded metrics as full-run results.
