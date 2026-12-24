"""Aleph API fit -> fine_tune experiments for raw and recovered demand."""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "fresh-retail-aleph-finetune"
VOLUME_NAME = "fresh-retail-aleph-benchmark"
FIT_SAMPLE_SIZE = 25_000
FINETUNE_SAMPLE_SIZE = 5_000
TEST_SAMPLE_SIZE = 10_000

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("pandas>=2.2", "numpy>=1.26", "pyarrow>=15", "pillow>=11")
    .add_local_dir("/private/tmp/aleph-repo/src", remote_path="/root/aleph")
    .add_local_dir(".", remote_path="/root/project")
)


@app.function(image=image, volumes={"/data": volume}, timeout=14400, memory=32768)
def run_fit_finetune() -> dict:
    import sys
    import threading
    import time

    sys.path.insert(0, "/root/project")
    sys.path.insert(0, "/root")
    import numpy as np
    import pandas as pd
    from lag_features import add_direct_targets, add_next_day_lags, daily_frame
    from aleph import Predictor, Range, Schema

    status_store = modal.Dict.from_name(
        "fresh-retail-aleph-finetune-status", create_if_missing=True
    )
    started = time.time()
    state = {"stage": "starting"}
    heartbeat_stop = threading.Event()

    def write_status(message: str) -> None:
        payload = {
            "stage": state["stage"],
            "message": message,
            "elapsed_seconds": round(time.time() - started, 1),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        try:
            status_store["latest"] = payload
        except Exception as exc:
            print(f"[aleph-finetune] status update unavailable: {exc}", flush=True)

    def progress(message: str) -> None:
        state["stage"] = message
        print(f"[aleph-finetune] {time.strftime('%H:%M:%S')} {message}", flush=True)
        write_status(message)

    def heartbeat() -> None:
        while not heartbeat_stop.wait(30):
            elapsed = int(time.time() - started)
            message = f"heartbeat: {state['stage']} (elapsed {elapsed // 60}m {elapsed % 60}s)"
            print(f"[aleph-finetune] {time.strftime('%H:%M:%S')} {message}", flush=True)
            write_status(message)

    threading.Thread(target=heartbeat, daemon=True).start()
    write_status("starting")

    root = Path("/data/full")
    progress("loading source and recovered-demand parquet files")
    train_raw = pd.read_parquet(root / "source/data/train.parquet")
    eval_raw = pd.read_parquet(root / "source/data/eval.parquet")
    recovered = pd.read_parquet(root / "recovered_demand.parquet")
    train_max = pd.Timestamp(train_raw["dt"].max())
    progress(
        f"loaded train={len(train_raw):,}, eval={len(eval_raw):,}, "
        f"recovered={len(recovered):,}; origin={train_max.date()}"
    )

    progress("normalizing raw daily frame")
    raw_frame = daily_frame(
        pd.concat([train_raw, eval_raw], ignore_index=True).to_dict(orient="records"),
        progress_label="raw daily_frame",
    )
    recovered_train = recovered.copy()
    recovered_train["sale_amount"] = recovered_train["sale_amount_pred"]
    progress("normalizing recovered daily frame")
    recovered_frame = daily_frame(
        pd.concat([recovered_train, eval_raw], ignore_index=True).to_dict(orient="records"),
        progress_label="recovered daily_frame",
    )

    def make_features(frame, label):
        progress(f"[{label}] adding direct targets")
        with_targets = add_direct_targets(frame)
        progress(f"[{label}] adding lag and rolling features")
        return add_next_day_lags(with_targets, horizon_days=7, target_name="target_7d")

    raw_features = make_features(raw_frame, "raw")
    recovered_features = make_features(recovered_frame, "recovered")
    progress(
        f"built features: raw={len(raw_features):,}, recovered={len(recovered_features):,} rows"
    )
    target_columns = [f"target_day_{horizon}" for horizon in range(1, 8)]
    numeric = raw_features.select_dtypes(include=["number"]).columns.tolist()
    feature_columns = [c for c in numeric if c not in {"target_7d", *target_columns}]
    schema = Schema(
        fields=tuple(
            Range(
                name=column,
                minimum=0.0,
                maximum=float(max(raw_features[column].max(), 1.0) * 1.5),
            )
            for column in target_columns
        )
    )

    def materialize(frame: pd.DataFrame, path: Path) -> None:
        # Keep the Aleph manifest compact and explicitly numeric.
        columns = feature_columns + target_columns
        frame[columns].to_parquet(path, index=False)

    def score(model, test_path: Path, gold_frame: pd.DataFrame) -> dict:
        results = model.predict(test_path, schema=schema)
        pred = np.asarray(
            [[float(result.values[column]) for column in target_columns] for result in results],
            dtype=float,
        )
        gold = gold_frame[target_columns].to_numpy(dtype=float)
        denom = np.abs(gold).sum() or 1.0
        no_stockout = gold_frame["stockout_6_22"].to_numpy() == 0

        def metrics(mask):
            p, y = pred[mask], gold[mask]
            d = np.abs(y).sum() or 1.0
            return {
                "n_series": int(mask.sum()),
                "wape": float(np.abs(p - y).sum() / d),
                "wpe": float((p - y).sum() / d),
            }

        return {
            "all_eval": metrics(np.ones(len(gold), dtype=bool)),
            "no_open_stockout": metrics(no_stockout),
        }

    def run_track(name: str, model_features: pd.DataFrame, finetune_features: pd.DataFrame):
        progress(f"[{name}] preparing fit, calibration, and test manifests")
        train = model_features[model_features["dt"] <= train_max - pd.Timedelta(days=7)].copy()
        test = model_features[model_features["dt"] == train_max].copy()
        # Recent non-stockout raw data is the calibration slice for both tracks.
        calibration = finetune_features[
            (finetune_features["dt"] >= train_max - pd.Timedelta(days=14))
            & (finetune_features["dt"] < train_max)
            & (finetune_features["stockout_6_22"] == 0)
        ].copy()
        # Full-data Aleph adapter encoding is prohibitively slow because the
        # current backbone encodes each tabular example in a Python loop.
        # Use deterministic representative samples for the fit/tune stages;
        # keep the test slice unchanged for comparable evaluation.
        if len(train) > FIT_SAMPLE_SIZE:
            train = train.sample(FIT_SAMPLE_SIZE, random_state=42).sort_values(
                ["store_id", "product_id", "dt"]
            )
        if len(calibration) > FINETUNE_SAMPLE_SIZE:
            calibration = calibration.sample(FINETUNE_SAMPLE_SIZE, random_state=43).sort_values(
                ["store_id", "product_id", "dt"]
            )
        if len(test) > TEST_SAMPLE_SIZE:
            test = test.sample(TEST_SAMPLE_SIZE, random_state=44).sort_values(
                ["store_id", "product_id", "dt"]
            )
        train_path = root / f"{name}_fit.parquet"
        calibration_path = root / f"{name}_finetune.parquet"
        test_path = root / f"{name}_test.parquet"
        materialize(train, train_path)
        materialize(calibration, calibration_path)
        materialize(test, test_path)
        progress(
            f"[{name}] manifests ready: fit={len(train):,}, "
            f"fine_tune={len(calibration):,}, test={len(test):,}"
        )

        progress(f"[{name}] starting Predictor.fit")
        parent = Predictor.load("aleph-base").fit(
            train_path,
            schema,
            name=f"{name}-fit",
            out=root / f"{name}_fit.json",
            calibrate=False,
        )
        progress(f"[{name}] Predictor.fit complete; starting fine_tune")
        child = parent.fine_tune(
            calibration_path,
            schema,
            name=f"{name}-fine-tuned",
            out=root / f"{name}_fine_tuned.json",
            verify=False,
            calibrate=False,
        )
        progress(f"[{name}] fine_tune complete; scoring fit and fine-tuned models")
        fit_metrics = score(parent, test_path, test)
        fine_tune_metrics = score(child, test_path, test)
        progress(f"[{name}] scoring complete")
        return {
            "fit": fit_metrics,
            "fine_tune": fine_tune_metrics,
            "fit_examples": int(len(train)),
            "fine_tune_examples": int(len(calibration)),
            "lineage": child.manifest(),
        }

    raw_checkpoint = root / "aleph_raw_fit_finetune_metrics.json"
    if raw_checkpoint.exists():
        progress("raw track checkpoint found; loading persisted raw metrics")
        raw_metrics = json.loads(raw_checkpoint.read_text())
    else:
        progress("starting raw track")
        raw_metrics = run_track("aleph_raw", raw_features, raw_features)
        raw_checkpoint.write_text(json.dumps(raw_metrics, indent=2, default=str))
        volume.commit()
        progress("raw track complete and checkpointed to Modal volume")
    output = {"raw": raw_metrics}
    progress("raw track complete; starting recovered track")
    output["recovered"] = run_track("aleph_recovered", recovered_features, raw_features)
    (root / "aleph_fit_finetune_metrics.json").write_text(json.dumps(output, indent=2, default=str))
    volume.commit()
    progress("all tracks complete; metrics committed to Modal volume")
    heartbeat_stop.set()
    return output


@app.function()
def get_status() -> dict:
    status_store = modal.Dict.from_name(
        "fresh-retail-aleph-finetune-status", create_if_missing=True
    )
    return dict(status_store.get("latest", {"stage": "no run recorded"}))


@app.local_entrypoint()
def main():
    print(json.dumps(run_fit_finetune.remote(), indent=2, default=str))
