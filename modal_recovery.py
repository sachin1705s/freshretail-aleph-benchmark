"""Run the official FreshRetailNet latent-demand recovery on Modal."""

from __future__ import annotations

import json
import modal

APP_NAME = "fresh-retail-recovered-demand"
VOLUME_NAME = "fresh-retail-aleph-benchmark"
REPO_DIR = "/data/tft/frn-50k-baseline"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("pkg-config", "libsentencepiece-dev")
    .pip_install(
        "numpy==1.23.5",
        "pandas==1.5.3",
        "torch==2.0.1",
        "transformers==4.30.2",
        "datasets==3.1.0",
        "pyarrow>=15",
        "pypots",
    )
)


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/data": volume},
    timeout=14400,
    memory=65536,
)
def recover_demand() -> dict:
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(REPO_DIR)
    work = repo / "latent_demand_recovery" / "exp"
    if not work.exists():
        raise FileNotFoundError(work)

    env = dict(os.environ)
    env["HF_HOME"] = "/data/hf"
    env["PYTHONUNBUFFERED"] = "1"
    # The repository imports every legacy PyPOTS model and metric even though
    # this run only needs DLinear. Current PyPOTS removed a few of those legacy
    # exports, so temporarily narrow the loader to the requested DLinear model.
    models_file = work / "model" / "models.py"
    original_models = models_file.read_text()
    models_file.write_text(
        "import os, torch\n"
        "from pypots.imputation import DLinear\n"
        "from pypots.optim import Adam\n"
        "DEVICE = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')\n"
        "def load_model(CONFIG):\n"
        "    saving_path = os.path.join(CONFIG['saving_path'], CONFIG.get('model', 'DLinear'))\n"
        "    return DLinear(n_steps=CONFIG['n_steps'], n_features=CONFIG['n_features'], "
        "moving_avg_window_size=CONFIG['patch_len'] // 2 * 2 + 1, individual=False, "
        "d_model=CONFIG['d_model'], ORT_weight=1, MIT_weight=1, batch_size=CONFIG['batch_size'], "
        "epochs=CONFIG['EPOCHS'], optimizer=Adam(lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay']), "
        "device=DEVICE, saving_path=saving_path, patience=CONFIG['patience'])\n"
    )
    # The official script creates exp/demand/demand.parquet for missing_rate=0.
    compatibility = (
        "import torch, pypots.optim; "
        "pypots.optim.RAdam = getattr(pypots.optim, 'RAdam', torch.optim.RAdam); "
        "import runpy, sys; sys.argv = ['app.py', '--model', 'DLinear', '--missing_rate', '0']; "
        "runpy.run_path('app.py', run_name='__main__')"
    )
    try:
        subprocess.run(
            [sys.executable, "-c", compatibility],
            cwd=work,
            env=env,
            check=True,
        )
    finally:
        models_file.write_text(original_models)
    source = work / "demand" / "demand.parquet"
    target = Path("/data/full/recovered_demand.parquet")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    summary = {
        "source": str(source),
        "target": str(target),
        "rows": int(__import__("pandas").read_parquet(target).shape[0]),
    }
    Path("/data/full/recovered_demand_summary.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    return summary


@app.local_entrypoint()
def main():
    print(json.dumps(recover_demand.remote(), indent=2))
