"""Pure nonlinear and hybrid Aleph comparison with daily and aggregate metrics."""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("fresh-retail-aleph-pure-compare")
volume = modal.Volume.from_name("fresh-retail-aleph-benchmark", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("pandas>=2.2", "numpy>=1.26", "pyarrow>=15", "scikit-learn>=1.5")
    .add_local_dir(".", remote_path="/root/project")
)


@app.function(image=image, volumes={"/data": volume}, timeout=14400, memory=32768)
def run_compare() -> dict:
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

    def make(rows):
        frame = daily_frame(rows.to_dict(orient="records"))
        return add_next_day_lags(add_direct_targets(frame), horizon_days=7, target_name="target_7d")

    raw = make(pd.concat([train_raw, eval_raw], ignore_index=True))
    recovered_train = recovered.copy()
    recovered_train["sale_amount"] = recovered_train["sale_amount_pred"]
    recovered_frame = make(pd.concat([recovered_train, eval_raw], ignore_index=True))
    gold = raw
    targets = [f"target_day_{h}" for h in range(1, 8)]

    def run(name, model_frame):
        numeric = model_frame.select_dtypes(include=["number"]).columns.tolist()
        cols = [c for c in numeric if c not in {"target_7d", *targets}]
        base = model_frame[model_frame.dt < train_max - pd.Timedelta(days=14)].copy()
        cal = model_frame[(model_frame.dt >= train_max - pd.Timedelta(days=14)) & (model_frame.dt < train_max)].copy()
        test = model_frame[model_frame.dt == train_max].copy()
        gold_cal = gold[gold.dt.isin(cal.dt.unique())].copy()
        gold_test = gold[gold.dt == train_max].copy()
        xb0 = base[cols].to_numpy(float); xc0 = cal[cols].to_numpy(float); xt0 = test[cols].to_numpy(float)
        mean = xb0.mean(axis=0); std = xb0.std(axis=0); std[std < 1e-8] = 1.0
        xb = (xb0 - mean) / std; xc = (xc0 - mean) / std; xt = (xt0 - mean) / std
        rng = np.random.default_rng(2025)
        linear, hybrid, pure, actual = [], [], [], []
        for col in targets:
            y = base[col].to_numpy(float); valid = np.isfinite(y); yv = y[valid]; ym = yv.mean()
            beta = np.linalg.solve(xb[valid].T @ xb[valid] + np.eye(len(cols)), xb[valid].T @ (yv - ym))
            pbase_cal = xc @ beta + ym; pbase_test = xt @ beta + ym
            residual = gold_cal[col].to_numpy(float) - pbase_cal
            idx = np.flatnonzero(np.isfinite(residual))
            if len(idx) > 250_000: idx = rng.choice(idx, 250_000, replace=False)
            booster_residual = HistGradientBoostingRegressor(max_iter=120, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0, random_state=2025)
            booster_residual.fit(xc[idx], residual[idx])
            booster_direct = HistGradientBoostingRegressor(max_iter=120, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0, random_state=2025)
            yd = base[col].to_numpy(float); idd = np.flatnonzero(np.isfinite(yd))
            if len(idd) > 500_000: idd = rng.choice(idd, 500_000, replace=False)
            booster_direct.fit(xb[idd], yd[idd])
            linear.append(np.clip(pbase_test, 0, None))
            hybrid.append(np.clip(pbase_test + booster_residual.predict(xt), 0, None))
            pure.append(np.clip(booster_direct.predict(xt), 0, None))
            actual.append(gold_test[col].to_numpy(float))
        actual = np.stack(actual, 1); masks = np.ones(actual.shape, dtype=bool)

        def metric(pred):
            pred = np.stack(pred, 1); d = np.abs(actual).sum() or 1
            daily = {"wape": float(np.abs(pred-actual).sum()/d), "wpe": float((pred-actual).sum()/d)}
            long = []
            for j, col in enumerate(targets):
                long.append(pd.DataFrame({"store_id": test.store_id.to_numpy(), "product_id": test.product_id.to_numpy(), "prediction": pred[:,j], "actual": actual[:,j]}))
            lf = pd.concat(long, ignore_index=True)
            grouped = lf.groupby(["store_id", "product_id"], as_index=False)[["prediction", "actual"]].sum()
            gd = np.abs(grouped.actual.to_numpy()).sum() or 1
            aggregate = {"wape": float(np.abs(grouped.prediction-grouped.actual).sum()/gd), "wpe": float((grouped.prediction-grouped.actual).sum()/gd)}
            return {"daily": daily, "aggregate_7d": aggregate}
        return {"linear": metric(linear), "hybrid": metric(hybrid), "pure_nonlinear": metric(pure), "base_examples": len(base), "calibration_examples": len(cal)}

    output = {"raw_sales": run("raw", raw), "recovered_demand": run("recovered", recovered_frame)}
    (root / "aleph_pure_hybrid_aggregate_metrics.json").write_text(json.dumps(output, indent=2))
    volume.commit()
    return output


@app.local_entrypoint()
def main():
    print(json.dumps(run_compare.remote(), indent=2))
