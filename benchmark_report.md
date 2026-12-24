# FreshRetailNet × Aleph Benchmark Report

_Status: current pilot results, before final day-by-day stockout-mask correction and Aleph fine-tune scoring._

## Executive summary

On the current official seven-day window, TFT is ahead of the present Aleph tabular baseline:

| Model | Daily WAPE | Seven-day aggregate WAPE |
|---|---:|---:|
| Aleph, raw sales | 35.37% | 20.04% |
| TFT, raw sales | 33.54% | 18.52% |

TFT leads by 1.83 percentage points on daily WAPE and 1.52 points on aggregate WAPE. The comparison is preliminary because the no-stockout filtering still needs to be aligned day-by-day for both models.

## What the metrics mean

| Metric | Meaning | How to read it |
|---|---|---|
| **WAPE** | Weighted Absolute Percentage Error: `sum(abs(prediction - actual)) / sum(abs(actual)) × 100` | Overall size of the error relative to total demand. Lower is better. A 20% WAPE means total absolute error is 20% of total actual demand. High-volume products matter more. |
| **WPE** | Weighted Percentage Error: `sum(prediction - actual) / sum(abs(actual)) × 100` | Signed bias. Positive means systematic overprediction; negative means underprediction; zero means little aggregate bias. |

WAPE and WPE are metrics, not models. WAPE measures error magnitude; WPE measures direction of error.

## Results so far

### Official seven-day window

| Model / target | Daily WAPE | Daily WPE | Seven-day aggregate WAPE |
|---|---:|---:|---:|
| Aleph — raw sales | **35.37%** | +4.96% | **20.04%** |
| Aleph — recovered demand | **39.07%** | +19.35% | Not yet calculated |
| TFT — raw sales | **33.54%** | −5.79% | **18.52%** |

The recovered-demand Aleph model overpredicts, which is visible in its strongly positive WPE.

### Linear, hybrid, pure nonlinear, and TFT comparison

| Pipeline | Model | Daily WAPE | Daily WPE | Seven-day WAPE | Seven-day WPE |
|---|---|---:|---:|---:|---:|
| Raw sales | Aleph linear | 35.29% | +0.24% | 19.66% | +0.24% |
| Raw sales | Aleph hybrid | **34.36%** | +3.41% | **17.91%** | +3.41% |
| Raw sales | Aleph pure nonlinear | 35.35% | −2.90% | 20.38% | −2.90% |
| Raw sales | Our trained TFT | 33.54% | −5.79% | 18.52% | −5.79% |
| Recovered demand | Aleph linear | 37.52% | +13.57% | 22.95% | +13.57% |
| Recovered demand | Aleph hybrid | **34.33%** | +2.69% | **18.09%** | +2.69% |
| Recovered demand | Aleph pure nonlinear | 36.61% | +10.06% | 22.56% | +10.06% |

The hybrid is a linear Aleph model plus a nonlinear residual correction. The pure nonlinear model replaces the linear fit and performs worse in this pilot.

### Published TFT recovered-demand references

The paper reports TFT results using specific recovery models. These are published reference numbers, not results from our local run:

| Paper pipeline | TFT WAPE | TFT WPE |
|---|---:|---:|
| Raw sales | 31.75% | −7.37% |
| TimesNet recovered demand | 29.02% | +2.58% |
| ImputeFormer recovered demand | 29.54% | +2.77% |
| iTransformer recovered demand | 29.26% | +0.57% |
| DLinear recovered demand | 29.71% | +2.63% |

Source: [FreshRetailNet-50K paper, Table 3](https://arxiv.org/html/2505.16319v6#S5.T3). The paper's recovery models and evaluation protocol are not identical to our DLinear recovery pilot, so these values are reference benchmarks rather than direct apples-to-apples scores.

### Five rolling-origin Aleph evaluation

| Training target | Mean daily WAPE | WAPE standard deviation | Mean WPE |
|---|---:|---:|---:|
| Raw sales | **35.77%** | ±0.68 pp | +0.32% |
| Recovered demand | **38.04%** | ±1.60 pp | +12.90% |

The raw-sales model is both more accurate and better calibrated across time windows.

### Recovery model

The official DLinear recovery pipeline completed successfully and produced 4.5 million recovered-demand rows. Its training MAE was approximately **0.047**, but that is a recovery-training metric and is **not comparable** to forecasting WAPE.

## What has been implemented

- Lag and rolling temporal features for Aleph.
- Raw-sales Aleph benchmark.
- Official latent-demand recovery using the repository's DLinear pipeline.
- Recovered-demand Aleph benchmark.
- Five rolling-origin Aleph evaluation.
- Actual Aleph `fit()` → `fine_tune()` runner, currently awaiting completed metrics.

Still pending:

- Final day-by-day stockout-mask alignment.
- Completed Aleph fit/fine-tune scores.
- DLinear as a forecasting model on the same seven-day task.
- Nonlinear Aleph head benchmark.

## What a nonlinear Aleph head means

The current tabular regression head is approximately linear:

```text
prediction = intercept + weight_1 × lag_1 + weight_2 × lag_7 + ...
```

A nonlinear head learns a general function instead:

```text
prediction = f(lags, price, promotion, weather, store, product, ...)
```

It can learn thresholds and interactions such as:

- A discount works differently on weekends than weekdays.
- A product reacts differently to stockouts in different stores.
- Holiday demand changes by product category.
- Recent demand growth matters only when inventory availability is high.

This would improve Aleph's tabular prediction head; it would not automatically turn Aleph into a native temporal model. The temporal understanding still comes from the lag and rolling features unless a sequence backbone is added.

## When a nonlinear head is useful

It is most useful for structured tabular data with:

- Strong feature interactions.
- Different demand regimes across stores, products, or cities.
- Promotion and price thresholds.
- Skewed, intermittent, or zero-heavy targets.
- Categorical variables that change the meaning of numerical features.

It is less useful when the relationship is genuinely close to linear, the dataset is very small, or the goal is long-range extrapolation beyond the observed feature range.

## Practical workaround before changing Aleph's core

The safest workaround is a **residual boosting head**:

1. Fit the current linear Aleph model.
2. Calculate its residuals on the training/validation data.
3. Train LightGBM, CatBoost, or XGBoost to predict those residuals.
4. Return `linear_prediction + boosted_residual`.

This preserves the stable Aleph baseline while adding nonlinear corrections. It is easier to debug than replacing the entire head and works well for demand data.

Other useful workarounds are:

- A gradient-boosted tree head directly on the lag features.
- Separate specialists by city, product category, or stockout regime.
- Explicit feature crosses such as `discount × weekday` and `stockout_rate × product_category`.
- A linear-plus-tree ensemble with validation-selected blending weights.
- Horizon-specific heads for days 1 through 7.

The recommended next upgrade is the residual boosting head, followed by raw non-stockout calibration of the recovered-demand model.
