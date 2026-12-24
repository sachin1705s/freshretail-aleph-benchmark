"""Modal runner for the official FreshRetailNet-50K TFT baseline."""

from __future__ import annotations

import json
import modal

APP_NAME = "fresh-retail-tft-baseline"
VOLUME_NAME = "fresh-retail-aleph-benchmark"
REPO_URL = "https://github.com/Dingdong-Inc/frn-50k-baseline.git"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git")
    .pip_install(
        "numpy==1.23.5",
        "pandas==1.5.3",
        "torch==2.0.1",
        "pytorch-lightning==1.9.4",
        "pytorch-forecasting==1.0.0",
        "datasets==3.1.0",
        "tensorboard==2.14.0",
        "pyarrow>=15",
        "einops==0.7.0",
        "h5py==3.9.0",
        "sympy==1.12",
    )
)


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/data": volume},
    timeout=14400,
    memory=32768,
)
def train_and_score_tft() -> dict:
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path("/data/tft")
    repo = root / "frn-50k-baseline"
    root.mkdir(parents=True, exist_ok=True)
    if not repo.exists():
        subprocess.run(["git", "clone", REPO_URL, str(repo)], check=True)

    work = repo / "demand_forecasting" / "TFT"
    env = dict(os.environ)
    env["HF_HOME"] = "/data/hf"
    env["PYTHONUNBUFFERED"] = "1"
    subprocess.run([sys.executable, "trainTFT.py"], cwd=work, env=env, check=True)

    sys.path.insert(0, str(work))
    import predictTFT as official

    dataset, _df_train, df_eval = official.loadDataset("censored")
    checkpoint_dir = work / "lightning_logs" / "censored" / "checkpoints"
    checkpoints = sorted(checkpoint_dir.glob("*.ckpt"))
    if not checkpoints:
        raise FileNotFoundError(f"No TFT checkpoints found in {checkpoint_dir}")
    checkpoint = checkpoints[-1]
    merged = official.do_predict(dataset, str(checkpoint), df_eval, verbose=True)
    merged.to_parquet(root / "tft_official_predictions.parquet", index=False)

    import numpy as np

    actual = merged["sale_amount"].to_numpy(dtype=float)
    pred = merged["prediction"].to_numpy(dtype=float)
    daily_denom = np.abs(actual).sum() or 1.0
    daily = {
        "wape": float(np.abs(pred - actual).sum() / daily_denom),
        "wpe": float((pred - actual).sum() / daily_denom),
        "n_daily": int(len(merged)),
    }
    grouped = merged.groupby(["store_id", "product_id"], as_index=False)[["prediction", "sale_amount"]].sum()
    aggregate_actual = grouped["sale_amount"].to_numpy(dtype=float)
    aggregate_pred = grouped["prediction"].to_numpy(dtype=float)
    aggregate_denom = np.abs(aggregate_actual).sum() or 1.0
    aggregate = {
        "wape": float(np.abs(aggregate_pred - aggregate_actual).sum() / aggregate_denom),
        "wpe": float((aggregate_pred - aggregate_actual).sum() / aggregate_denom),
        "n_series": int(len(grouped)),
    }
    no_stockout = merged["stock_hour6_22_cnt"] == 0
    ns_actual = merged.loc[no_stockout, "sale_amount"].to_numpy(dtype=float)
    ns_pred = merged.loc[no_stockout, "prediction"].to_numpy(dtype=float)
    ns_denom = np.abs(ns_actual).sum() or 1.0
    metrics = {
        "checkpoint": str(checkpoint),
        "daily_all": daily,
        "aggregate_all": aggregate,
        "daily_no_open_stockout": {
            "wape": float(np.abs(ns_pred - ns_actual).sum() / ns_denom),
            "wpe": float((ns_pred - ns_actual).sum() / ns_denom),
            "n_daily": int(no_stockout.sum()),
        },
    }
    (root / "tft_metrics.json").write_text(json.dumps(metrics, indent=2))
    volume.commit()
    return metrics


@app.local_entrypoint()
def main():
    call = train_and_score_tft.spawn()
    print(json.dumps({"function_call_id": call.object_id, "status": "spawned"}))
