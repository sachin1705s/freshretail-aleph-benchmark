# FreshRetailNet × Aleph benchmark

Modal-first experiment harness for comparing:

- TFT on raw sales
- TFT on recovered demand
- Aleph `fit()` on raw sales
- Aleph `fit()` on recovered demand
- city-level specialists
- DLinear specialists

The Modal Volume `fresh-retail-aleph-benchmark` stores data, caches, model
checkpoints, metrics, and plots. Local storage is limited to this orchestration
code and small summaries.

## First pilot

```bash
cd /Users/sachin/freshretail-aleph-benchmark
modal run modal_benchmark.py
```

The first run only streams a few rows from FreshRetailNet-50K and writes
`/data/metadata.json` in the Modal Volume. It does not download the full
dataset or start GPU training.

## Temporal context

The first Aleph comparison uses `lag_features.py`. It converts each
store/product daily series into a next-day tabular problem with lagged sales,
lagged stockout hours, rolling demand, weather, promotions, and calendar
features. This gives Aleph history without claiming that the current Aleph
backbone is a native sequence model.
