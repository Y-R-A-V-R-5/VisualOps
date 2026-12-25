"""Plan training runs: skip finished ones, resume interrupted ones, retry on memory errors."""
import json
import subprocess
import sys

import pandas as pd

from src.data.dataset import DATASET
from src.training.worker import LOADER, OOM
from src.utils import state
from src.utils.config import ROOT, WORK, device, load_config

METRIC = "metrics/mAP50-95(B)"


def build_config(recipe, extra=None):
    train = load_config("train")
    params = {**recipe, **(extra or {})}
    augment = train["augmentation"][params.pop("augment")]
    cfg = {**train["common"], **augment, **params}
    cfg["device"] = device(cfg["device"])
    cfg["amp"] = cfg["device"] != "cpu"
    cfg["cache"] = load_config("data")["cache"]
    return cfg


def run_dir(name, group="runs"):
    return WORK / group / name


def train_run(name, model, cfg, group="runs"):
    weights = str(WORK / "pretrained" / load_config("train")["models"][model])
    # batch/workers/device may change after a crash without forcing a retrain
    stable = {k: v for k, v in cfg.items() if k not in ("batch", "workers", "device", "cache")}
    fp = state.fingerprint(model, stable, state.read("data")["fp"])
    best = run_dir(name, group) / "weights/best.pt"
    record = state.read(name)
    if record.get("fp") == fp and record.get("done") and best.is_file():
        print(f"SKIP {name}: already trained")
        return best
    resume = record.get("fp") == fp and not record.get("done")
    cfg = dict(cfg)
    job_file = WORK / "jobs" / f"{name}.json"
    job_file.parent.mkdir(parents=True, exist_ok=True)
    while True:
        state.write(name, {"fp": fp, "done": False})
        job_file.write_text(json.dumps({"name": name, "weights": weights, "cfg": cfg,
                                        "data": str(DATASET), "resume": resume,
                                        "project": str(WORK / group)}), encoding="utf-8")
        print(f"\n--- {name} (batch {cfg['batch']}, workers {cfg['workers']}) ---", flush=True)
        code = subprocess.run([sys.executable, "-m", "src.training.worker", str(job_file)],
                              cwd=ROOT).returncode
        if code == 0:
            break
        if code == OOM and cfg["batch"] > 2:
            cfg["batch"] //= 2
        elif code == LOADER and cfg["workers"] > 0:
            cfg["workers"] = 0
        else:
            raise RuntimeError(f"Training '{name}' failed (exit code {code}). See the error above.")
        resume = True
    state.write(name, {"fp": fp, "done": True, "model": model, "cfg": cfg})
    return best


def best_score(name, group="runs"):
    history = pd.read_csv(run_dir(name, group) / "results.csv").rename(columns=str.strip)
    return float(history[METRIC].max())


def baseline_names():
    train = load_config("train")
    return {f"{m}__{e}": (m, e) for m in train["models"] for e in train["experiments"]}


def train_baselines():
    experiments = load_config("train")["experiments"]
    for name, (model, experiment) in baseline_names().items():
        train_run(name, model, build_config(experiments[experiment]))
