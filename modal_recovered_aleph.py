"""Aleph lag-feature benchmark trained on official recovered demand."""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "fresh-retail-aleph-recovered"
VOLUME_NAME = "fresh-retail-aleph-benchmark"
DATASET_ID = "Dingdong-Inc/FreshRetailNet-50K"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "pandas>=2.2",
        "numpy>=1.26",
        "pyarrow>=15",
        "datasets>=3.0",
        "huggingface_hub>=0.25",
    )
    .add_local_dir("/private/tmp/aleph-repo/src", remote_path="/root/aleph")
    .add_local_dir(".", remote_path="/root/project")
)


@app.function(image=image, volumes={"/data": volume}, timeout=3600, memory=32768)
def run_recovered_aleph() -> dict:
    import sys

    sys.path.insert(0, "/root/project")
    sys.path.insert(0, "/root")
    import numpy as np
    import pandas as pd
    from lag_features import add_direct_targets, add_next_day_lags, daily_frame

    root = Path("/data/full")
    recovered = pd.read_parquet(root / "recovered_demand.parquet")
    eval_path = root / "source/data/eval.parquet"
    if not eval_path.exists():
        from huggingface_hub import hf_hub_download

        eval_path = Path(
            hf_hub_download(
                repo_id=DATASET_ID,
                filename="data/eval.parquet",
                repo_type="dataset",
                local_dir=str(root / "source"),
            )
        )
    eval_raw = pd.read_parquet(eval_path)

    # Train history/targets use recovered demand; held-out evaluation remains
    # the observed sales series, matching the official non-stockout scoring.
    train_model = recovered.copy()
    train_model["sale_amount"] = train_model["sale_amount_pred"]
    combined = pd.concat([train_model, eval_raw], ignore_index=True)
    frame = daily_frame(combined.to_dict(orient="records"))
    frame = add_direct_targets(frame)
    features = add_next_day_lags(frame, horizon_days=7, target_name="target_7d")
    train_max = pd.Timestamp(recovered["dt"].max())
    train = features[features["dt"] <= train_max - pd.Timedelta(days=7)].copy()
    test = features[features["dt"] == train_max].copy()

    target_columns = [f"target_day_{horizon}" for horizon in range(1, 8)]
    numeric = train.select_dtypes(include=["number"]).columns.tolist()
    feature_columns = [c for c in numeric if c not in {"target_7d", *target_columns}]
    x_train_raw = train[feature_columns].to_numpy(dtype=np.float64, copy=True)
    x_test_raw = test[feature_columns].to_numpy(dtype=np.float64, copy=False)
    means = x_train_raw.mean(axis=0)
    stds = x_train_raw.std(axis=0)
    stds[stds < 1e-8] = 1.0
    x_train = (x_train_raw - means) / stds
    x_test = (x_test_raw - means) / stds

    predictions = []
    actuals = []
    for column in target_columns:
        y = train[column].to_numpy(dtype=np.float64, copy=False)
        valid = np.isfinite(y)
        y_valid = y[valid]
        y_mean = y_valid.mean()
        beta = np.linalg.solve(
            x_train[valid].T @ x_train[valid] + np.eye(len(feature_columns)),
            x_train[valid].T @ (y_valid - y_mean),
        )
        predictions.append(np.clip(x_test @ beta + y_mean, 0.0, None))
        actuals.append(test[column].to_numpy(dtype=np.float64, copy=False))

    pred = np.stack(predictions, axis=1)
    gold = np.stack(actuals, axis=1)
    stockout = test["stockout_6_22"].to_numpy() == 0

    def scores(mask):
        p, y = pred[mask], gold[mask]
        denom = np.abs(y).sum() or 1.0
        return {
            "n_series": int(mask.sum()),
            "n_daily_targets": int(y.size),
            "wape": float(np.abs(p - y).sum() / denom),
            "wpe": float((p - y).sum() / denom),
        }

    metrics = {
        "model": "aleph_official_daily_recovered_train_raw_eval",
        "train_rows": int(len(train)),
        "eval_series": int(len(test)),
        "all_eval": scores(np.ones(len(test), dtype=bool)),
        "no_open_stockout": scores(stockout),
        "feature_count": int(len(feature_columns)),
    }
    out = root / "aleph_official_daily_recovered_metrics.json"
    out.write_text(json.dumps(metrics, indent=2))
    volume.commit()
    return metrics


@app.local_entrypoint()
def main():
    print(json.dumps(run_recovered_aleph.remote(), indent=2))
