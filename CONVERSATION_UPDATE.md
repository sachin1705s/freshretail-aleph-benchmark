# Aleph benchmark conversation update

Updated: 2026-12-25

- **Control runs:** The original Aleph-style controls ran on Modal CPU containers
  with **32 GB RAM**; no GPU was used for those runs.
- **Dataset:** FreshRetailNet-50K, with about **4.5M training rows** and **350K evaluation rows**.
- **Processed data:** Lag/rolling preprocessing produced roughly **3.1M usable rows** per raw/recovered-demand track.
- **Forecast task:** Daily store/product forecasting with a **seven-day horizon**.
- **Aleph model:** `aleph-base` using a **32-dimensional GQA backbone**, 4 attention heads, 2 KV groups, and 2 layers.
- **Adaptation:** LoRA adapter with a frozen core; `fit()` creates the parent specialist and `fine_tune()` creates a child specialist.
- **Features:** Sales/stockout lags, rolling demand statistics, promotions, weather, calendar, store, product, and activity fields.

## CUDA rerun — 2026-12-24

- Updated Aleph source: `Aquinf03/aleph` at commit
  `db5f52dd16a74781603a3ac0b0f5c41ebcfdbb1f`, checked out locally at
  `/Users/sachin/aleph-upstream`.
- Hardware: Modal NVIDIA A10 (`torch 2.16.0+cu132`, CUDA capability 8.6).
- Each track used 25,000 fit examples, 5,000 fine-tune examples, and a 1,000-row test sample.
- Raw fine-tuned WAPE/WPE: `69.69% / -11.08%`; raw hybrid: `39.57% / -0.14%`.
- Recovered fine-tuned WAPE/WPE: `73.60% / -0.68%`; recovered hybrid: `43.36% / +14.18%`.
- Artifacts: `/data/full/aleph_fit_finetune_metrics.json` and
  `/data/full/aleph_cuda_raw_fit_finetune_metrics.json` in the Modal volume.
- These are sampled API-run metrics and are not directly comparable to the earlier
  full pilot hybrid table; the hybrid remains Aleph fine-tune plus residual boosting.

## Full-run status — 2026-12-25

- The full H100 API attempt did not produce final raw/recovered metrics.
- The first attempt hit CUDA OOM during unchunked calibration prediction; later
  attempts were canceled before completion.
- The bounded CUDA metrics above are the latest completed API results.
- See `CONVERSATION_LOG.md` and `EXPERIMENT_LOG.md` for the detailed timeline and
  Modal artifact truth table.

