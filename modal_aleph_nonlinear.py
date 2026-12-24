"""Residual nonlinear correction on top of the Aleph lag regression baseline."""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "fresh-retail-aleph-nonlinear"
VOLUME_NAME = "fresh-retail-aleph-benchmark"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "pandas>=2.2",
        "numpy>=1.26",
        "pyarrow>=15",
        "scikit-learn>=1.5",
    )
    .add_local_dir(".", remote_path="/root/project")
)


@app.function(image=image, volumes={"/data": volume}, timeout=14400, memory=32768)
def run_residual_boosting() -> dict:
    import sys

    sys.path.insert(0, "/root/project")
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingRegressor
    from lag_features import add_direct_targets, add_next_day_lags, daily_frame

    root = Path("/data/full")
    train_raw = pd.read_parquet(root / "source/data/train.parquet")
    eval_raw = pd.read_parquet(root / "source/data/eval.parquet")
    recovered = pd.read_parquet(root / "recovered_demand.parquet")
    train_max = pd.Timestamp(train_raw["dt"].max())

    raw_frame = daily_frame(
        pd.concat([train_raw, eval_raw], ignore_index=True).to_dict(orient="records")
    )
    recovered_train = recovered.copy()
    recovered_train["sale_amount"] = recovered_train["sale_amount_pred"]
    recovered_frame = daily_frame(
        pd.concat([recovered_train, eval_raw], ignore_index=True).to_dict(orient="records")
    )

    def features(frame):
        return add_next_day_lags(
            add_direct_targets(frame), horizon_days=7, target_name="target_7d"
        )

    gold = features(raw_frame)
    target_columns = [f"target_day_{horizon}" for horizon in range(1, 8)]

    def run_track(name, model_frame):
        model = features(model_frame)
        numeric = model.select_dtypes(include=["number"]).columns.tolist()
        feature_columns = [c for c in numeric if c not in {"target_7d", *target_columns}]
        base_train = model[model["dt"] < train_max - pd.Timedelta(days=14)].copy()
        calibration = model[
            (model["dt"] >= train_max - pd.Timedelta(days=14))
            & (model["dt"] < train_max)
        ].copy()
        gold_calibration = gold[gold["dt"].isin(calibration["dt"].unique())].copy()
        test = model[model["dt"] == train_max].copy()
        gold_test = gold[gold["dt"] == train_max].copy()

        x_base_raw = base_train[feature_columns].to_numpy(float)
        x_cal_raw = calibration[feature_columns].to_numpy(float)
        x_test_raw = test[feature_columns].to_numpy(float)
        means = x_base_raw.mean(axis=0)
        stds = x_base_raw.std(axis=0)
        stds[stds < 1e-8] = 1.0
        x_base = (x_base_raw - means) / stds
        x_cal = (x_cal_raw - means) / stds
        x_test = (x_test_raw - means) / stds

        base_predictions, nonlinear_predictions, actuals = [], [], []
        rng = np.random.default_rng(2025)
        for column in target_columns:
            y = base_train[column].to_numpy(float)
            valid = np.isfinite(y)
            yv = y[valid]
            ym = yv.mean()
            beta = np.linalg.solve(
                x_base[valid].T @ x_base[valid] + np.eye(len(feature_columns)),
                x_base[valid].T @ (yv - ym),
            )
            base_cal_pred = x_cal @ beta + ym
            base_test_pred = x_test @ beta + ym
            residual = gold_calibration[column].to_numpy(float) - base_cal_pred
            finite = np.isfinite(residual)
            indices = np.flatnonzero(finite)
            if len(indices) > 250_000:
                indices = rng.choice(indices, size=250_000, replace=False)
            booster = HistGradientBoostingRegressor(
                max_iter=120,
                learning_rate=0.05,
                max_leaf_nodes=31,
                min_samples_leaf=100,
                l2_regularization=1.0,
                random_state=2025,
            )
            booster.fit(x_cal[indices], residual[indices])
            correction = booster.predict(x_test)
            base_predictions.append(np.clip(base_test_pred, 0.0, None))
            nonlinear_predictions.append(np.clip(base_test_pred + correction, 0.0, None))
            actuals.append(gold_test[column].to_numpy(float))

        base = np.stack(base_predictions, axis=1)
        nonlinear = np.stack(nonlinear_predictions, axis=1)
        actual = np.stack(actuals, axis=1)
        origin_mask = test["stockout_6_22"].to_numpy() == 0

        def score(pred, mask):
            p, y = pred[mask], actual[mask]
            d = np.abs(y).sum() or 1.0
            return {
                "wape": float(np.abs(p - y).sum() / d),
                "wpe": float((p - y).sum() / d),
                "n_targets": int(y.size),
            }

        return {
            "linear_control": {
                "all_eval": score(base, np.ones(len(test), dtype=bool)),
                "no_open_origin_mask": score(base, origin_mask),
            },
            "residual_boosted": {
                "all_eval": score(nonlinear, np.ones(len(test), dtype=bool)),
                "no_open_origin_mask": score(nonlinear, origin_mask),
            },
            "base_examples": int(len(base_train)),
            "calibration_examples": int(len(calibration)),
            "feature_count": len(feature_columns),
        }

    output = {
        "raw_sales": run_track("raw", raw_frame),
        "recovered_demand": run_track("recovered", recovered_frame),
    }
    (root / "aleph_residual_boosting_metrics.json").write_text(json.dumps(output, indent=2))
    volume.commit()
    return output


@app.local_entrypoint()
def main():
    print(json.dumps(run_residual_boosting.remote(), indent=2, default=str))
