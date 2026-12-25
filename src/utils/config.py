"""Paths and configuration. --quick switches to a separate workspace."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
QUICK = os.getenv("VISIONOPS_QUICK") == "1"
WORK = ROOT / "artifacts" / ("quick" if QUICK else "dev")
RELEASE = ROOT / "artifacts" / ("quick/release" if QUICK else "release")


def _read(name):
    return yaml.safe_load((ROOT / "configs" / f"{name}.yaml").read_text(encoding="utf-8"))


def load_config(name):
    cfg = _read(name)
    if QUICK:
        for key, value in _read("quick").get(name, {}).items():
            # common is merged; everything else is replaced
            cfg[key] = {**cfg[key], **value} if key == "common" else value
    return cfg


def device(wanted="auto"):
    import torch

    if wanted == "auto":
        return 0 if torch.cuda.is_available() else "cpu"
    return wanted
