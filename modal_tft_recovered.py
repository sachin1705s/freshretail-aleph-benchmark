"""Official TFT baseline trained on the official recovered-demand artifact."""

from __future__ import annotations

import json
import modal

app = modal.App("fresh-retail-tft-recovered")
volume = modal.Volume.from_name("fresh-retail-aleph-benchmark", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git")
    .pip_install(
        "numpy==1.23.5", "pandas==1.5.3", "torch==2.0.1",
        "pytorch-lightning==1.9.4", "pytorch-forecasting==1.0.0",
        "datasets==3.1.0", "tensorboard==2.14.0", "pyarrow>=15",
        "einops==0.7.0", "h5py==3.9.0", "sympy==1.12",
    )
)


@app.function(image=image, gpu="A10G", volumes={"/data": volume}, timeout=14400, memory=32768)
def train_recovered_tft() -> dict:
    import os, subprocess, sys
    from pathlib import Path
    import numpy as np

    repo = Path("/data/tft/frn-50k-baseline")
    work = repo / "demand_forecasting" / "TFT"
    env = dict(os.environ); env["HF_HOME"] = "/data/hf"; env["PYTHONUNBUFFERED"] = "1"
    subprocess.run([sys.executable, "trainTFT.py", "--demand"], cwd=work, env=env, check=True)
    sys.path.insert(0, str(work))
    import predictTFT as official
    demand_path = repo / "latent_demand_recovery" / "exp" / "demand" / "demand.parquet"
    dataset, _, df_eval = official.loadDataset("recovered", str(demand_path))
    checkpoint_dir = work / "lightning_logs" / "recovered" / "checkpoints"
    checkpoints = sorted(checkpoint_dir.glob("*.ckpt"))
    if not checkpoints:
        raise FileNotFoundError(checkpoint_dir)
    merged = official.do_predict(dataset, str(checkpoints[-1]), df_eval, verbose=True)
    out = Path("/data/tft/tft_recovered_predictions.parquet")
    merged.to_parquet(out, index=False)
    actual = merged.sale_amount.to_numpy(float); pred = merged.prediction.to_numpy(float)
    def score(mask):
        y, p = actual[mask], pred[mask]; d = np.abs(y).sum() or 1
        return {"wape": float(np.abs(p-y).sum()/d), "wpe": float((p-y).sum()/d), "n_daily": int(mask.sum())}
    daily_mask = merged.stock_hour6_22_cnt.to_numpy() == 0
    grouped = merged.groupby(["store_id", "product_id"], as_index=False)[["prediction", "sale_amount"]].sum()
    y, p = grouped.sale_amount.to_numpy(float), grouped.prediction.to_numpy(float); d = np.abs(y).sum() or 1
    metrics = {
        "checkpoint": str(checkpoints[-1]),
        "daily_all": score(np.ones(len(merged), dtype=bool)),
        "daily_no_open_stockout": score(daily_mask),
        "aggregate_7d_all": {"wape": float(np.abs(p-y).sum()/d), "wpe": float((p-y).sum()/d), "n_series": int(len(grouped))},
    }
    Path("/data/tft/tft_recovered_metrics.json").write_text(json.dumps(metrics, indent=2))
    volume.commit()
    return metrics


@app.local_entrypoint()
def main():
    print(json.dumps(train_recovered_tft.remote(), indent=2))
