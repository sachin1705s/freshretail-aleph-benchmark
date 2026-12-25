# FreshRetailNet × Aleph benchmark

Modal-first experiment harness for comparing demand forecasts on
FreshRetailNet-50K:

- TFT on raw sales
- TFT on recovered demand
- Aleph `fit()` on raw sales
- Aleph `fit()` on recovered demand
- city-level specialists
- DLinear specialists

The repository contains the orchestration code, feature engineering, reports,
and run history. The Modal Volume `fresh-retail-aleph-benchmark` stores the
large dataset, caches, model checkpoints, metrics, and plots; those files are
not duplicated in Git.

## Project map

| File | Purpose |
|---|---|
| `modal_benchmark.py` | Pilot, full data preparation, and linear Aleph-style benchmark |
| `lag_features.py` | Leakage-safe lag, rolling, calendar, promotion, and weather features |
| `modal_recovery.py` | DLinear latent-demand recovery |
| `modal_aleph_rolling.py` | Five rolling-origin Aleph evaluation |
| `modal_aleph_finetune.py` | Aleph API `fit()` → `fine_tune()` experiment on CUDA |
| `modal_aleph_nonlinear.py` | Residual boosting correction |
| `modal_aleph_pure_compare.py` | Pure nonlinear and hybrid comparison |
| `modal_tft.py` / `modal_tft_recovered.py` | TFT baselines |
| `benchmark_report.md` | Results-focused report |
| `EXPERIMENT_LOG.md` | Reconstructed experiment timeline and artifact index |
| `CONVERSATION_LOG.md` | Fine-tuning handoff, failures, and truth table |

## Requirements

- Python 3.11+
- A configured [Modal](https://modal.com/) account and CLI
- Access to the `fresh-retail-aleph-benchmark` Modal Volume
- A local checkout of the upstream Aleph source for the API runner. By default
  the runner expects it at `../aleph-upstream/src`; override this with
  `ALEPH_SOURCE_DIR=/path/to/aleph/src`.

The lightweight runners install their own dependencies inside Modal images.
The repository intentionally does not vendor the multi-million-row dataset or
the upstream Aleph implementation.

## Run the benchmark

From this directory:

```bash
modal run modal_benchmark.py
```

The first run only streams a few rows from FreshRetailNet-50K and writes
`/data/metadata.json` in the Modal Volume. It does not download the full
dataset or start GPU training.

To launch the CUDA Aleph API experiment:

```bash
ALEPH_SOURCE_DIR=/path/to/aleph/src modal run -d modal_aleph_finetune.py
modal run modal_aleph_finetune.py::get_status
```

The fine-tuning runner requests an H100 and writes checkpoints and metrics
under `/data/full/`. It uses all rows by default; set the three `*_SAMPLE_SIZE`
constants in `modal_aleph_finetune.py` for a bounded smoke test.

## Current results

These are the current pilot results. The final comparison still needs the
day-by-day stockout-mask correction and completed Aleph API
`fit()` → `fine_tune()` metrics.

| Target | Model | Daily WAPE | Daily WPE | 7-day WAPE | 7-day WPE |
|---|---|---:|---:|---:|---:|
| Raw sales | Aleph linear | 35.29% | +0.24% | 19.66% | +0.24% |
| Raw sales | Aleph hybrid | **34.36%** | +3.41% | **17.91%** | +3.41% |
| Raw sales | Aleph pure nonlinear | 35.35% | −2.90% | 20.38% | −2.90% |
| Raw sales | Our trained TFT | 33.54% | −5.79% | 18.52% | −5.79% |
| Recovered demand | Aleph linear | 37.52% | +13.57% | 22.95% | +13.57% |
| Recovered demand | Aleph hybrid | **34.33%** | +2.69% | **18.09%** | +2.69% |
| Recovered demand | Aleph pure nonlinear | 36.61% | +10.06% | 22.56% | +10.06% |

The hybrid is a linear Aleph-style prediction plus an external residual
boosting correction; it is not a nonlinear Aleph core. Across five rolling
origins, Aleph achieved mean daily WAPE of **35.77%** on raw sales and
**38.04%** on recovered demand.

The official DLinear recovery pipeline produced approximately **4.5 million**
rows at `/data/full/recovered_demand.parquet`. Its training MAE of about
`0.047` is a recovery metric, not a forecasting WAPE.

Published FreshRetailNet-50K TFT references report raw-sales WAPE of **31.75%**
and recovered-demand WAPE from **29.02% to 29.71%**, depending on the recovery
model. These are paper references, not results from this local run: [paper
Table 3](https://arxiv.org/html/2505.16319v6#S5.T3).

For the full reconstructed run log, link behavior, caveats, and artifact index,
see [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) and
[`benchmark_report.md`](benchmark_report.md).

The complete conversation/run handoff and artifact truth table are in
[`CONVERSATION_LOG.md`](CONVERSATION_LOG.md).

The API fine-tuning numbers currently available are from a bounded CUDA run.
The full H100 run did not produce final raw/recovered metrics, so it is not
presented as a completed result.

## Temporal context

The first Aleph comparison uses `lag_features.py`. It converts each
store/product daily series into a next-day tabular problem with lagged sales,
lagged stockout hours, rolling demand, weather, promotions, and calendar
features. This gives Aleph history without claiming that the current Aleph
backbone is a native sequence model.
