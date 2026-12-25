"""Evaluate every model on val and test and compare each one with the champion."""
import json
import time

import pandas as pd
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops, get_num_params

from src.data.dataset import DATASET, split_images
from src.optimization.tuning import CANDIDATE
from src.training.trainer import baseline_names, run_dir
from src.utils import state
from src.utils.config import WORK, device, load_config

OUT = WORK / "evaluation"


def validate(model, split, name, imgsz, **kwargs):
    kwargs.setdefault("device", device())
    return model.val(data=str(DATASET), split=split, imgsz=imgsz, plots=True, exist_ok=True,
                     project=str(OUT / "plots"), name=f"{name}_{split}", **kwargs).box


def scores(box, prefix):
    p, r = float(box.mp), float(box.mr)
    values = {"precision": p, "recall": r, "f1": 2 * p * r / (p + r + 1e-9),
              "mAP50": float(box.map50), "mAP75": float(box.map75), "mAP50_95": float(box.map)}
    return {f"{prefix}_{k}": round(v, 4) for k, v in values.items()}


def efficiency(weights, imgsz, count, on=None):
    """Single-image latency on purpose: it is what one API request costs."""
    on = device() if on is None else on
    model = YOLO(str(weights), task="detect")
    images = split_images("val")[:count]
    model.predict(images[0], imgsz=imgsz, device=on, verbose=False)  # warm-up
    start = time.perf_counter()
    for image in images:
        model.predict(image, imgsz=imgsz, device=on, verbose=False)
    latency = (time.perf_counter() - start) * 1000 / len(images)
    result = {"size_MB": round(weights.stat().st_size / 1e6, 2),
              "latency_ms": round(latency, 2), "fps": round(1000 / latency, 1)}
    if weights.suffix == ".pt":
        result["params_M"] = round(get_num_params(model.model) / 1e6, 2)
        result["GFLOPs"] = round(get_flops(model.model, imgsz), 2)
    return result


def evaluate_all(tuned=True):
    cfg = load_config("evaluation")
    names = list(baseline_names()) + ([CANDIDATE] if tuned else [])
    rows = []
    for name in names:
        record = state.read(name)
        weights = run_dir(name) / "weights/best.pt"
        if not record.get("done") or not weights.is_file():
            raise FileNotFoundError(f"'{name}' is not trained yet. Run the training stages first.")
        imgsz = record["cfg"]["imgsz"]
        model = YOLO(str(weights))
        row = {"run": name, "model": record["model"]}
        for split in ("train", "val", "test"):
            row |= scores(validate(model, split, name, imgsz), split)
        row["overfit_gap"] = round(row["train_mAP50_95"] - row["val_mAP50_95"], 4)
        row |= efficiency(weights, imgsz, cfg["benchmark_images"])
        rows.append(row)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    table = pd.DataFrame(rows).sort_values(cfg["selection_metric"], ascending=False)
    champion = table.iloc[0]
    table["is_champion"] = table.run == champion.run
    for column in ("val_mAP50_95", "test_mAP50_95", "latency_ms"):
        table[f"delta_{column}"] = (table[column] - champion[column]).round(4)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "comparison.csv", index=False)
    (OUT / "champion.json").write_text(json.dumps({"run": champion.run}), encoding="utf-8")
    columns = ["run", "val_mAP50_95", "test_mAP50_95", "delta_test_mAP50_95", "latency_ms"]
    print(table[columns].to_string(index=False))
    print("Champion:", champion.run)
