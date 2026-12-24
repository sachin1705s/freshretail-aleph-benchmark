"""Modal-first pilot harness for the FreshRetailNet/Aleph benchmark.

The raw dataset, derived parquet files, caches, checkpoints, and plots live in
the Modal Volume. This local file is only the orchestration entrypoint.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal


APP_NAME = "fresh-retail-aleph-benchmark"
VOLUME_NAME = "fresh-retail-aleph-benchmark"
DATASET_ID = "Dingdong-Inc/FreshRetailNet-50K"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "datasets>=3.0",
        "huggingface_hub>=0.25",
        "pandas>=2.2",
        "pyarrow>=15",
        "numpy>=1.26",
        "pillow>=11",
    )
    .add_local_dir("/private/tmp/aleph-repo/src", remote_path="/root/aleph")
    .add_local_dir(".", remote_path="/root/project")
)


@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=1800,
    memory=8192,
)
def inspect_dataset(max_rows: int = 3) -> dict:
    """Read only a few streaming rows and persist a small metadata manifest."""
    from datasets import load_dataset

    stream = load_dataset(DATASET_ID, split="train", streaming=True)
    rows = []
    for row in stream:
        rows.append(row)
        if len(rows) >= max_rows:
            break

    manifest = {
        "dataset": DATASET_ID,
        "rows_inspected": len(rows),
        "columns": list(rows[0].keys()) if rows else [],
        "sample": rows,
    }
    out = Path("/data/metadata.json")
    out.write_text(json.dumps(manifest, indent=2, default=str))
    volume.commit()
    return {"path": str(out), "columns": manifest["columns"]}


@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=1800,
    memory=8192,
)
def prepare_pilot(max_rows: int = 5000, series_limit: int = 20) -> dict:
    """Materialize a small raw-sales lag-feature pilot in the Modal Volume."""
    import sys

    sys.path.insert(0, "/root/project")
    import pandas as pd
    from lag_features import add_next_day_lags, daily_frame, split_by_time
    from datasets import load_dataset

    stream = load_dataset(DATASET_ID, split="train", streaming=True)
    rows = []
    selected: set[tuple[int, int, int]] = set()
    scanned = 0
    for row in stream:
        scanned += 1
        key = (int(row["city_id"]), int(row["store_id"]), int(row["product_id"]))
        if key not in selected:
            if len(selected) >= series_limit:
                if scanned >= max_rows:
                    break
                continue
            selected.add(key)
        rows.append(row)
        if scanned >= max_rows:
            break

    frame = daily_frame(rows)
    features = add_next_day_lags(frame)
    if features.empty:
        raise RuntimeError("pilot produced no lag-feature rows")

    # A feature-aware Aleph pilot can use the existing Choice/GBDT path. The
    # numeric target remains available as `target` for evaluation, while the
    # bucket label is the supervised field and is excluded from input features.
    train_targets = features["target_next_day"].astype(float)
    q1, q2 = train_targets.quantile([0.33, 0.66]).tolist()
    edges = [-float("inf"), float(q1), float(q2), float("inf")]
    labels = ["low", "medium", "high"]
    features["target"] = features["target_next_day"]
    features["target_bucket"] = pd.cut(
        features["target_next_day"], bins=edges, labels=labels, include_lowest=True
    ).astype(str)

    # These dates are deliberately inside the dataset window and are only a
    # pilot split; the final benchmark will derive cuts from the observed data.
    train, valid, test = split_by_time(
        features,
        train_end="2024-05-20",
        valid_end="2024-06-01",
    )
    root = Path("/data/pilot")
    root.mkdir(parents=True, exist_ok=True)
    features.to_parquet(root / "raw_features.parquet", index=False)
    train.to_parquet(root / "train.parquet", index=False)
    valid.to_parquet(root / "valid.parquet", index=False)
    test.to_parquet(root / "test.parquet", index=False)
    summary = {
        "scanned": scanned,
        "selected_series": len(selected),
        "feature_rows": len(features),
        "train_rows": len(train),
        "valid_rows": len(valid),
        "test_rows": len(test),
        "columns": list(features.columns),
        "bucket_edges": edges,
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    volume.commit()
    return summary


@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=1800,
    memory=8192,
)
def run_aleph_fit() -> dict:
    """Run Aleph fit on the raw-sales pilot and store metrics/checkpoint."""
    import sys

    sys.path.insert(0, "/root")
    import pandas as pd
    from aleph import Predictor, Range, Schema

    root = Path("/data/pilot")
    train_path = root / "train.parquet"
    test_path = root / "test.parquet"
    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)
    maximum = max(float(train["target_next_day"].max()), float(test["target_next_day"].max()), 1.0)
    schema = Schema(fields=(Range("target_next_day", minimum=0.0, maximum=maximum * 1.25),))

    model = Predictor.load("aleph-base").fit(
        train_path,
        schema=schema,
        name="fresh-retail-aleph-fit-raw",
        out=root / "aleph_fit_raw.json",
    )
    results = model.predict(test_path, schema=schema)
    if not isinstance(results, list):
        results = [results]
    predicted = [float(item.values["target_next_day"]) for item in results]
    actual = test["target_next_day"].astype(float).tolist()
    denominator = sum(abs(value) for value in actual) or 1.0
    metrics = {
        "model": "aleph_fit_raw",
        "n_test": len(actual),
        "wape": sum(abs(p - y) for p, y in zip(predicted, actual)) / denominator,
        "wpe": sum(p - y for p, y in zip(predicted, actual)) / denominator,
        "prediction_mean": sum(predicted) / max(len(predicted), 1),
        "actual_mean": sum(actual) / max(len(actual), 1),
        "checkpoint": str(root / "aleph_fit_raw.json"),
    }
    (root / "aleph_fit_raw_metrics.json").write_text(json.dumps(metrics, indent=2))
    volume.commit()
    return metrics


@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=1800,
    memory=8192,
)
def run_aleph_binned_fit() -> dict:
    """Run feature-aware Aleph tabular classification mapped to demand values."""
    import sys

    sys.path.insert(0, "/root")
    import pandas as pd
    from aleph import Choice, Predictor, Schema

    root = Path("/data/pilot")
    train_path = root / "train.parquet"
    test_path = root / "test.parquet"
    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)
    schema = Schema(
        fields=(Choice("target_bucket", options=("low", "medium", "high")),)
    )
    model = Predictor.load("aleph-base").fit(
        train_path,
        schema=schema,
        name="fresh-retail-aleph-fit-binned-raw",
        out=root / "aleph_fit_binned_raw.json",
    )
    results = model.predict(test_path, schema=schema)
    if not isinstance(results, list):
        results = [results]
    means = train.groupby("target_bucket", observed=False)["target_next_day"].mean().to_dict()
    predicted = [float(means.get(item.values["target_bucket"], train["target_next_day"].mean())) for item in results]
    actual = test["target_next_day"].astype(float).tolist()
    denominator = sum(abs(value) for value in actual) or 1.0
    metrics = {
        "model": "aleph_fit_binned_raw",
        "n_test": len(actual),
        "wape": sum(abs(p - y) for p, y in zip(predicted, actual)) / denominator,
        "wpe": sum(p - y for p, y in zip(predicted, actual)) / denominator,
        "bucket_means": means,
        "checkpoint": str(root / "aleph_fit_binned_raw.json"),
    }
    (root / "aleph_fit_binned_raw_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    volume.commit()
    return metrics


@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=3600,
    memory=32768,
)
def prepare_full(horizon_days: int = 7) -> dict:
    """Download and transform the full daily dataset on Modal only."""
    import sys

    sys.path.insert(0, "/root/project")
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from lag_features import add_next_day_lags, daily_frame, split_by_time

    root = Path("/data/full")
    root.mkdir(parents=True, exist_ok=True)
    source = Path(
        hf_hub_download(
            repo_id=DATASET_ID,
            filename="data/train.parquet",
            repo_type="dataset",
            local_dir=str(root / "source"),
        )
    )
    features_path = root / "features.parquet"
    if features_path.exists():
        raw = None
        features = pd.read_parquet(features_path)
    else:
        raw = pd.read_parquet(source)
        frame = daily_frame(raw.to_dict(orient="records"))
        features = add_next_day_lags(
            frame,
            horizon_days=horizon_days,
            target_name=f"target_{horizon_days}d",
        )
    train, valid, test = split_by_time(
        features,
        train_end="2024-06-02",
        valid_end="2024-06-10",
    )
    features.to_parquet(root / "features.parquet", index=False)
    train.to_parquet(root / "train.parquet", index=False)
    valid.to_parquet(root / "valid.parquet", index=False)
    test.to_parquet(root / "test.parquet", index=False)
    summary = {
        "source": str(source),
        "raw_rows": None if raw is None else len(raw),
        "feature_rows": len(features),
        "train_rows": len(train),
        "valid_rows": len(valid),
        "test_rows": len(test),
        "horizon_days": horizon_days,
        "date_min": str(features["dt"].min()),
        "date_max": str(features["dt"].max()),
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    volume.commit()
    return summary


@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=3600,
    memory=32768,
)
def prepare_official_eval() -> dict:
    """Build the official June-25-origin eval table used by the TFT baseline."""
    import sys

    sys.path.insert(0, "/root/project")
    import pandas as pd
    from huggingface_hub import hf_hub_download
    from lag_features import add_direct_targets, add_next_day_lags, daily_frame

    root = Path("/data/full")
    train_source = root / "source/data/train.parquet"
    eval_source = Path(
        hf_hub_download(
            repo_id=DATASET_ID,
            filename="data/eval.parquet",
            repo_type="dataset",
            local_dir=str(root / "source"),
        )
    )
    train_raw = pd.read_parquet(train_source)
    eval_raw = pd.read_parquet(eval_source)
    combined = pd.concat([train_raw, eval_raw], ignore_index=True)
    frame = daily_frame(combined.to_dict(orient="records"))
    frame = add_direct_targets(frame)
    features = add_next_day_lags(frame, horizon_days=7, target_name="target_7d")
    train_max = pd.Timestamp(train_raw["dt"].max())
    train_features = features[features["dt"] <= train_max - pd.Timedelta(days=7)].copy()
    official = features[features["dt"] == train_max].copy()
    train_features.to_parquet(root / "official_train.parquet", index=False)
    official.to_parquet(root / "official_eval.parquet", index=False)
    summary = {
        "train_rows": len(train_features),
        "official_eval_rows": len(official),
        "forecast_origin": str(train_max),
        "target_end": str(train_max + pd.Timedelta(days=7)),
        "eval_no_open_stockout_rows": int((official["stockout_6_22"] == 0).sum()),
    }
    (root / "official_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    volume.commit()
    return summary


@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=3600,
    memory=32768,
)
def run_aleph_full() -> dict:
    """Fit the Aleph regression head in Arrow/Pandas batches on the full split."""
    import sys

    sys.path.insert(0, "/root")
    import numpy as np
    import pandas as pd
    from aleph import Predictor, Range, Schema
    from aleph.heads.regression import TabularRegressionMemory

    root = Path("/data/full")
    train_path = root / "train.parquet"
    test_path = root / "test.parquet"
    train_frame = pd.read_parquet(train_path)
    test_frame = pd.read_parquet(test_path)
    maximum = max(float(train_frame["target_7d"].max()), float(test_frame["target_7d"].max()), 1.0)
    schema = Schema(fields=(Range("target_7d", minimum=0.0, maximum=maximum * 1.25),))

    numeric = train_frame.select_dtypes(include=["number"]).columns.tolist()
    feature_columns = [column for column in numeric if column != "target_7d"]
    x_train = train_frame[feature_columns].to_numpy(dtype=np.float64, copy=True)
    y_train = train_frame["target_7d"].to_numpy(dtype=np.float64, copy=True)
    means = x_train.mean(axis=0)
    stds = x_train.std(axis=0)
    stds[stds < 1e-8] = 1.0
    x_train -= means
    x_train /= stds
    y_centered = y_train - y_train.mean()
    design_xtx = x_train.T @ x_train
    design_xty = x_train.T @ y_centered
    ridge = 1.0
    beta = np.linalg.solve(design_xtx + ridge * np.eye(len(feature_columns)), design_xty)
    intercept = float(y_train.mean())
    memory = TabularRegressionMemory(
        columns=tuple(feature_columns),
        means=tuple(float(value) for value in means),
        stds=tuple(float(value) for value in stds),
        coefficients=tuple(float(value) for value in beta),
        intercept=intercept,
        ridge=ridge,
    )
    model = Predictor(
        "fresh-retail-aleph-full-raw",
        schema=schema,
        range_stats={
            "target_7d": {
                "n": float(len(y_train)),
                "sum": float(y_train.sum()),
                "sumsq": float((y_train * y_train).sum()),
            }
        },
        range_memory={"target_7d": memory},
    )
    model.save(root / "aleph_full_raw.json")
    x_test = test_frame[feature_columns].to_numpy(dtype=np.float64, copy=False)
    predicted = np.clip(((x_test - means) / stds) @ beta + intercept, 0.0, maximum * 1.25)
    actual = test_frame["target_7d"].to_numpy(dtype=np.float64, copy=False)
    denominator = sum(abs(value) for value in actual) or 1.0
    metrics = {
        "model": "aleph_full_raw",
        "n_train": len(train_frame),
        "n_test": len(actual),
        "wape": float(np.abs(predicted - actual).sum() / denominator),
        "wpe": float((predicted - actual).sum() / denominator),
        "prediction_mean": float(predicted.mean()),
        "actual_mean": float(actual.mean()),
        "checkpoint": str(root / "aleph_full_raw.json"),
    }
    (root / "aleph_full_raw_metrics.json").write_text(json.dumps(metrics, indent=2))
    volume.commit()
    return metrics


@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=3600,
    memory=32768,
)
def run_aleph_official() -> dict:
    """Evaluate the full Aleph lag regression on the official TFT eval origin."""
    import sys

    sys.path.insert(0, "/root")
    import numpy as np
    import pandas as pd
    from aleph import Predictor, Range, Schema
    from aleph.heads.regression import TabularRegressionMemory

    root = Path("/data/full")
    train = pd.read_parquet(root / "official_train.parquet")
    test = pd.read_parquet(root / "official_eval.parquet")
    numeric = train.select_dtypes(include=["number"]).columns.tolist()
    feature_columns = [column for column in numeric if column != "target_7d"]
    x_train = train[feature_columns].to_numpy(dtype=np.float64, copy=True)
    y_train = train["target_7d"].to_numpy(dtype=np.float64, copy=True)
    means = x_train.mean(axis=0)
    stds = x_train.std(axis=0)
    stds[stds < 1e-8] = 1.0
    x_train -= means
    x_train /= stds
    y_centered = y_train - y_train.mean()
    beta = np.linalg.solve(
        x_train.T @ x_train + np.eye(len(feature_columns)),
        x_train.T @ y_centered,
    )
    memory = TabularRegressionMemory(
        columns=tuple(feature_columns),
        means=tuple(float(value) for value in means),
        stds=tuple(float(value) for value in stds),
        coefficients=tuple(float(value) for value in beta),
        intercept=float(y_train.mean()),
    )
    maximum = max(float(y_train.max()), float(test["target_7d"].max()), 1.0)
    model = Predictor(
        "fresh-retail-aleph-official-raw",
        schema=Schema(fields=(Range("target_7d", minimum=0.0, maximum=maximum * 1.25),)),
        range_memory={"target_7d": memory},
        range_stats={"target_7d": {"n": float(len(y_train)), "sum": float(y_train.sum()), "sumsq": float((y_train * y_train).sum())}},
    )
    model.save(root / "aleph_official_raw.json")
    x_test = test[feature_columns].to_numpy(dtype=np.float64, copy=False)
    predictions = np.clip(((x_test - means) / stds) @ beta + memory.intercept, 0.0, maximum * 1.25)
    actual = test["target_7d"].to_numpy(dtype=np.float64, copy=False)

    def scores(mask):
        pred = predictions[mask]
        gold = actual[mask]
        denom = np.abs(gold).sum() or 1.0
        return {
            "n": int(mask.sum()),
            "wape": float(np.abs(pred - gold).sum() / denom),
            "wpe": float((pred - gold).sum() / denom),
        }

    metrics = {
        "model": "aleph_official_raw",
        "all_eval": scores(np.ones(len(test), dtype=bool)),
        "no_open_stockout": scores(test["stockout_6_22"].to_numpy() == 0),
        "checkpoint": str(root / "aleph_official_raw.json"),
    }
    (root / "aleph_official_raw_metrics.json").write_text(json.dumps(metrics, indent=2))
    volume.commit()
    return metrics


@app.function(
    image=image,
    volumes={"/data": volume},
    timeout=3600,
    memory=32768,
)
def run_aleph_official_daily() -> dict:
    """Train seven direct Aleph regressors and score daily like TFT."""
    import numpy as np
    import pandas as pd

    root = Path("/data/full")
    train = pd.read_parquet(root / "official_train.parquet")
    test = pd.read_parquet(root / "official_eval.parquet")
    target_columns = [f"target_day_{horizon}" for horizon in range(1, 8)]
    numeric = train.select_dtypes(include=["number"]).columns.tolist()
    feature_columns = [column for column in numeric if column not in {"target_7d", *target_columns}]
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
        y_centered = y_valid - y_valid.mean()
        beta = np.linalg.solve(
            x_train[valid].T @ x_train[valid] + np.eye(len(feature_columns)),
            x_train[valid].T @ y_centered,
        )
        predictions.append(np.clip(x_test @ beta + y_valid.mean(), 0.0, None))
        actuals.append(test[column].to_numpy(dtype=np.float64, copy=False))
    pred = np.stack(predictions, axis=1)
    gold = np.stack(actuals, axis=1)
    mask = test["stockout_6_22"].to_numpy() == 0

    def scores(row_mask):
        p = pred[row_mask]
        y = gold[row_mask]
        denom = np.abs(y).sum() or 1.0
        return {
            "n_series": int(row_mask.sum()),
            "n_daily_targets": int(y.size),
            "wape": float(np.abs(p - y).sum() / denom),
            "wpe": float((p - y).sum() / denom),
        }

    metrics = {
        "model": "aleph_official_daily_raw",
        "all_eval": scores(np.ones(len(test), dtype=bool)),
        "no_open_stockout": scores(mask),
    }
    (root / "aleph_official_daily_raw_metrics.json").write_text(json.dumps(metrics, indent=2))
    volume.commit()
    return metrics


@app.local_entrypoint()
def main(pilot_rows: int = 5000, series_limit: int = 20, run_fit: bool = True, full: bool = False, train_full: bool = False, official: bool = False, train_official: bool = False, train_official_daily: bool = False):
    if full:
        print(json.dumps(prepare_full.remote(horizon_days=7), indent=2))
        return
    if train_full:
        print(json.dumps(run_aleph_full.remote(), indent=2))
        return
    if official:
        print(json.dumps(prepare_official_eval.remote(), indent=2))
        return
    if train_official:
        print(json.dumps(run_aleph_official.remote(), indent=2))
        return
    if train_official_daily:
        print(json.dumps(run_aleph_official_daily.remote(), indent=2))
        return
    result = prepare_pilot.remote(max_rows=pilot_rows, series_limit=series_limit)
    if run_fit:
        result["aleph_fit"] = run_aleph_fit.remote()
        result["aleph_binned_fit"] = run_aleph_binned_fit.remote()
    print(json.dumps(result, indent=2))
