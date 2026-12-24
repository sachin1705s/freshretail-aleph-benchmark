"""Five rolling-origin Aleph evaluations for raw and recovered demand."""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "fresh-retail-aleph-rolling"
VOLUME_NAME = "fresh-retail-aleph-benchmark"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("pandas>=2.2", "numpy>=1.26", "pyarrow>=15")
    .add_local_dir(".", remote_path="/root/project")
)


@app.function(image=image, volumes={"/data": volume}, timeout=3600, memory=32768)
def run_rolling() -> dict:
    import sys

    sys.path.insert(0, "/root/project")
    import numpy as np
    import pandas as pd
    from lag_features import add_direct_targets, add_next_day_lags, daily_frame

    root = Path("/data/full")
    train_raw = pd.read_parquet(root / "source/data/train.parquet")
    eval_raw = pd.read_parquet(root / "source/data/eval.parquet")
    recovered = pd.read_parquet(root / "recovered_demand.parquet")
    train_max = pd.Timestamp(train_raw["dt"].max())
    origins = [train_max - pd.Timedelta(days=28 - 7 * i) for i in range(5)]

    raw_frame = daily_frame(
        pd.concat([train_raw, eval_raw], ignore_index=True).to_dict(orient="records")
    )
    recovered_train = recovered.copy()
    recovered_train["sale_amount"] = recovered_train["sale_amount_pred"]
    recovered_frame = daily_frame(
        pd.concat([recovered_train, eval_raw], ignore_index=True).to_dict(orient="records")
    )
    gold_frame = raw_frame.copy()

    def make_features(frame):
        return add_next_day_lags(
            add_direct_targets(frame), horizon_days=7, target_name="target_7d"
        )

    def score_model(model_frame, name):
        features = make_features(model_frame)
        gold = make_features(gold_frame)
        target_columns = [f"target_day_{horizon}" for horizon in range(1, 8)]
        numeric = features.select_dtypes(include=["number"]).columns.tolist()
        feature_columns = [c for c in numeric if c not in {"target_7d", *target_columns}]
        results = []
        for origin in origins:
            train = features[features["dt"] <= origin - pd.Timedelta(days=7)]
            test = features[features["dt"] == origin]
            gold_test = gold[gold["dt"] == origin]
            x_train_raw = train[feature_columns].to_numpy(dtype=np.float64, copy=True)
            x_test_raw = test[feature_columns].to_numpy(dtype=np.float64, copy=False)
            means = x_train_raw.mean(axis=0)
            stds = x_train_raw.std(axis=0)
            stds[stds < 1e-8] = 1.0
            x_train = (x_train_raw - means) / stds
            x_test = (x_test_raw - means) / stds
            pred, gold_values = [], []
            for column in target_columns:
                y = train[column].to_numpy(dtype=np.float64, copy=False)
                valid = np.isfinite(y)
                y_valid = y[valid]
                y_mean = y_valid.mean()
                beta = np.linalg.solve(
                    x_train[valid].T @ x_train[valid] + np.eye(len(feature_columns)),
                    x_train[valid].T @ (y_valid - y_mean),
                )
                pred.append(np.clip(x_test @ beta + y_mean, 0.0, None))
                gold_values.append(gold_test[column].to_numpy(dtype=np.float64, copy=False))
            pred = np.stack(pred, axis=1)
            actual = np.stack(gold_values, axis=1)
            no_stockout = test["stockout_6_22"].to_numpy() == 0

            def metrics(mask):
                p, y = pred[mask], actual[mask]
                denom = np.abs(y).sum() or 1.0
                return {
                    "n_series": int(mask.sum()),
                    "wape": float(np.abs(p - y).sum() / denom),
                    "wpe": float((p - y).sum() / denom),
                }

            results.append(
                {
                    "origin": str(origin.date()),
                    "all_eval": metrics(np.ones(len(test), dtype=bool)),
                    "no_open_stockout": metrics(no_stockout),
                }
            )

        def summary(key):
            wapes = np.array([row[key]["wape"] for row in results])
            wpes = np.array([row[key]["wpe"] for row in results])
            return {
                "mean_wape": float(wapes.mean()),
                "std_wape": float(wapes.std(ddof=1)),
                "mean_wpe": float(wpes.mean()),
                "std_wpe": float(wpes.std(ddof=1)),
            }

        return {
            "model": name,
            "origins": results,
            "summary_all": summary("all_eval"),
            "summary_no_open_stockout": summary("no_open_stockout"),
            "feature_count": len(feature_columns),
        }

    output = {
        "raw_sales": score_model(raw_frame, "aleph_raw_rolling"),
        "recovered_train_raw_eval": score_model(
            recovered_frame, "aleph_recovered_rolling"
        ),
    }
    out = root / "aleph_rolling_metrics.json"
    out.write_text(json.dumps(output, indent=2))
    volume.commit()
    return output


@app.local_entrypoint()
def main():
    print(json.dumps(run_rolling.remote(), indent=2))
