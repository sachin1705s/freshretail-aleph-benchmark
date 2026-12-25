# Project Memory: FreshRetailNet × Aleph

Updated: 2026-12-23

## Goal

Compare Aleph-based demand forecasting against TFT and DLinear on FreshRetailNet-50K, using raw observed sales and recovered/latent demand. Evaluate daily WAPE/WPE and seven-day aggregate WAPE/WPE.

## Dataset and infrastructure

- Dataset: Dingdong-Inc/FreshRetailNet-50K.
- Modal workspace/profile: `aquin`.
- Modal volume: `fresh-retail-aleph-benchmark`.
- Local project: `/Users/sachin/freshretail-aleph-benchmark`.
- Hugging Face CLI username: `maxmill`.
- Codex CLI status: logged in using ChatGPT; the CLI does not expose the email.
- Large data, checkpoints, predictions, and metrics are stored on Modal rather than locally.

## Concepts

- Raw sales: observed `sale_amount`, which is censored when products stock out.
- Recovered demand: estimated latent demand after imputing demand during stockouts. It is not simply “recovered sales.”
- WAPE: `sum(abs(prediction - actual)) / sum(abs(actual)) × 100`; lower is better.
- WPE: `sum(prediction - actual) / sum(abs(actual)) × 100`; positive means overprediction, negative means underprediction.
- Aleph `fit()`: creates a specialist from a dataset while keeping the core frozen.
- Aleph `fine_tune()`: creates a child specialist from a parent using new data, with the core still frozen.
- Current Aleph API base: blank `aleph-base`, default GQA backbone, LoRA adapter, frozen core. It is not a pretrained forecasting model.

## Completed data/model work

- Added leakage-safe lag and rolling features: sales lags 1/2/3/7/14/28 days, stockout lags, rolling means/std, calendar, discount, weather, and activity fields.
- Added official-origin evaluation at 2024-06-25 with a seven-day horizon.
- Added five rolling-origin Aleph evaluation.
- Ran the official latent-demand recovery pipeline using DLinear; produced 4.5 million recovered-demand rows at `/data/full/recovered_demand.parquet`.
- Built a residual nonlinear workaround: linear Aleph prediction plus a HistGradientBoosting residual correction.
- Built a pure nonlinear comparison using HistGradientBoosting directly on the target.
- Built an actual Aleph API `fit()` → `fine_tune()` runner, but final metrics are still pending.

## Main results so far

### Official/all-evaluation daily and seven-day results

| Target | Model | Daily WAPE | Daily WPE | 7-day WAPE | 7-day WPE |
|---|---|---:|---:|---:|---:|
| Raw sales | Aleph linear | 35.29% | +0.24% | 19.66% | +0.24% |
| Raw sales | Aleph hybrid | 34.36% | +3.41% | 17.91% | +3.41% |
| Raw sales | Aleph pure nonlinear | 35.35% | −2.90% | 20.38% | −2.90% |
| Raw sales | Our trained TFT | 33.54% | −5.79% | 18.52% | −5.79% |
| Recovered demand | Aleph linear | 37.52% | +13.57% | 22.95% | +13.57% |
| Recovered demand | Aleph hybrid | 34.33% | +2.69% | 18.09% | +2.69% |
| Recovered demand | Aleph pure nonlinear | 36.61% | +10.06% | 22.56% | +10.06% |

### Five rolling-origin Aleph results

- Raw-sales Aleph mean daily WAPE: 35.77%, standard deviation 0.68 percentage points, mean WPE +0.32%.
- Recovered-demand Aleph mean daily WAPE: 38.04%, standard deviation 1.60 percentage points, mean WPE +12.90%.

### Published TFT references from the FreshRetailNet-50K paper

- Raw sales TFT: 31.75% WAPE, −7.37% WPE.
- TimesNet recovered demand + TFT: 29.02% WAPE, +2.58% WPE.
- ImputeFormer recovered demand + TFT: 29.54% WAPE, +2.77% WPE.
- iTransformer recovered demand + TFT: 29.26% WAPE, +0.57% WPE.
- DLinear recovered demand + TFT: 29.71% WAPE, +2.63% WPE.
- Paper source: https://arxiv.org/html/2505.16319v6#S5.T3

These paper numbers are daily reference metrics and do not include seven-day aggregate WAPE.

## Important caveats

- The current Aleph no-stockout score used an origin-day stockout mask across all seven horizons, while TFT’s official code filters stockouts day by day. Final no-stockout comparisons must be recomputed with a matched daily mask.
- The earlier Aleph official results were lightweight NumPy ridge controls. The actual API `fit()` → `fine_tune()` experiment is separate and has not produced final metrics yet.
- The hybrid result is not a pure Aleph nonlinear core; it is an external residual boosting correction on top of the linear Aleph-style baseline.
- The DLinear recovery training MAE around 0.047 is not comparable to forecasting WAPE.
- Recovered-demand TFT was started but stopped because it was not a priority; its final local metric is not available.

## Current code/artifacts

- `lag_features.py`: lag and rolling feature generation.
- `modal_benchmark.py`: raw Aleph benchmark and official evaluation preparation.
- `modal_recovery.py`: official DLinear latent-demand recovery.
- `modal_aleph_rolling.py`: five rolling-origin evaluation.
- `modal_aleph_finetune.py`: Aleph API fit/fine-tune experiment.
- `modal_aleph_nonlinear.py`: residual nonlinear correction.
- `modal_aleph_pure_compare.py`: pure nonlinear, hybrid, and aggregate comparison.
- `modal_tft.py`: official raw-sales TFT runner.
- `modal_tft_recovered.py`: recovered-demand TFT runner; deprioritized/stopped.
- `benchmark_report.md`: readable benchmark report.

## Pending next steps

1. Correct the no-stockout mask to be day-by-day for all models.
2. Treat the bounded CUDA API metrics as the latest completed API results;
   no full raw/recovered API run completed.
3. Optionally rerun the full job with the chunked calibration patch and a
   durable external runner before replacing the pilot headline.
4. Optionally add a true nonlinear Aleph head rather than the external residual workaround.
5. Avoid spending more compute on recovered-demand TFT unless specifically requested.

## CUDA API rerun (2026-12-24)

- Upstream Aleph is checked out at `/Users/sachin/aleph-upstream`, commit
  `db5f52dd16a74781603a3ac0b0f5c41ebcfdbb1f`.
- `modal_aleph_finetune.py` now uses the upstream source, Modal A10G, CUDA
  PyTorch, and `base.bind_device("cuda")`; it also emits the residual hybrid
  metrics.
- Raw: fine-tuned WAPE/WPE `69.69% / -11.08%`; hybrid `39.57% / -0.14%`.
- Recovered: fine-tuned WAPE/WPE `73.60% / -0.68%`; hybrid `43.36% / +14.18%`.
- Run size was 25,000 fit, 5,000 fine-tune, and 1,000 test examples per track;
  artifacts are in `/data/full/aleph_fit_finetune_metrics.json`.

See [`CONVERSATION_LOG.md`](CONVERSATION_LOG.md) for the complete run history,
failure modes, and artifact truth table.
