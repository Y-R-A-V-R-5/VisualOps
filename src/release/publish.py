"""Gate the champion and write the release bundle: the only thing app/ reads."""
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image
from ultralytics import YOLO

from src.data.dataset import read_labels, split_images
from src.evaluation.metrics import OUT, scores, validate
from src.training.trainer import run_dir
from src.utils import state
from src.utils.config import RELEASE, WORK, load_config


def architecture(model):
    net = model.model
    backbone = len(net.yaml["backbone"])
    layers = [{"index": i, "type": m.type.split(".")[-1], "from": str(m.f), "params": int(m.np),
               "stage": "backbone" if i < backbone else
                        "head" if i == len(net.model) - 1 else "neck"}
              for i, m in enumerate(net.model)]
    return {"layers": layers, "total_params": sum(x["params"] for x in layers)}


def dataset_details(classes):
    """Image formats, sizes and box counts per split (reads headers and labels only)."""
    formats, widths, heights, boxes = set(), [], [], {}
    for split in ("train", "val", "test"):
        counts = [0] * len(classes)
        for path in split_images(split):
            with Image.open(path) as image:
                formats.add(image.format)
                widths.append(image.width)
                heights.append(image.height)
            for c, *_ in read_labels(path):
                counts[c] += 1
        boxes[split] = counts
    size = lambda v: {"min": min(v), "median": sorted(v)[len(v) // 2], "max": max(v)}
    return {"name": Path(load_config("data")["dataset"]).stem, "formats": sorted(formats),
            "width": size(widths), "height": size(heights), "boxes": boxes}


def run_records(names):
    records = []
    for name in names:
        folder = run_dir(name)
        args = yaml.safe_load((folder / "args.yaml").read_text(encoding="utf-8"))
        history = pd.read_csv(folder / "results.csv")
        finished = datetime.fromtimestamp((folder / "results.csv").stat().st_mtime, timezone.utc)
        records.append({"run": name, "epochs_configured": args.get("epochs"),
                        "epochs_run": len(history), "optimizer": args.get("optimizer"),
                        "finished": finished.strftime("%Y-%m-%d %H:%M")})
    return records


def release():
    cfg = load_config("evaluation")
    table = pd.read_csv(OUT / "comparison.csv")
    name = json.loads((OUT / "champion.json").read_text(encoding="utf-8"))["run"]
    row = table[table.run == name].iloc[0]
    record, weights = state.read(name), run_dir(name) / "weights/best.pt"
    imgsz = record["cfg"]["imgsz"]
    model = YOLO(str(weights))
    classes = list(model.names.values())

    test_score = float(row.test_mAP50_95)
    reasons, current_score = [], None
    if test_score < cfg["min_test_mAP50_95"]:
        reasons.append(f"test mAP50-95 {test_score} is below {cfg['min_test_mAP50_95']}")
    current = RELEASE / "model.pt"
    if current.is_file():
        old = YOLO(str(current))
        if list(old.names.values()) == classes:  # same task: compare on the same test set
            current_score = scores(validate(old, "test", "current_release", imgsz),
                                   "test")["test_mAP50_95"]
            if test_score < current_score - cfg["max_regression"]:
                reasons.append(f"worse than the released model ({test_score} < {current_score})")
    gate = {"passed": not reasons, "reasons": reasons, "current_release_mAP50_95": current_score}
    (OUT / "gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    if reasons:
        print("NOT RELEASED:", "; ".join(reasons))
        return

    box = validate(model, "test", "champion", imgsz)
    per_class = []
    for i, cls in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(i)
        per_class.append({"class": classes[int(cls)], "precision": round(float(p), 4),
                          "recall": round(float(r), 4), "mAP50": round(float(ap50), 4),
                          "mAP50_95": round(float(ap), 4)})
    compression = []
    if cfg["compression"]["enabled"]:
        try:  # optional report: never block a good model because of it
            from src.optimization.compression import compress
            compression = compress(weights, imgsz, cfg["compression"], cfg["benchmark_images"])
        except Exception as error:
            print("Compression report skipped:", error)

    staging = RELEASE.with_name("release_tmp")
    shutil.rmtree(staging, ignore_errors=True)
    (staging / "plots").mkdir(parents=True)
    shutil.copy2(weights, staging / "model.pt")
    for folder in (run_dir(name), OUT / "plots/champion_test"):
        for image in folder.glob("*"):  # png or svg, depending on the Ultralytics version
            wanted = image.stem == "results" or "curve" in image.stem or "confusion" in image.stem
            if wanted and image.suffix in (".png", ".svg"):
                shutil.copy2(image, staging / "plots" / image.name)
    summary = WORK / "data/summary.json"
    args = yaml.safe_load((run_dir(name) / "args.yaml").read_text(encoding="utf-8"))
    history = pd.read_csv(run_dir(name) / "results.csv").rename(columns=str.strip)
    trials = WORK / "tuning_trials.csv"
    head = model.model.model[-1]
    for entry in per_class:
        entry["support"] = None
    details = dataset_details(classes)
    for entry in per_class:
        entry["support"] = details["boxes"]["test"][classes.index(entry["class"])]
    card = {
        "version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
        "sha256": state.sha256(staging / "model.pt"), "run": name,
        "base_model": record["model"], "imgsz": imgsz, "conf": cfg["conf"], "classes": classes,
        "train_config": record["cfg"], "architecture": architecture(model),
        "data": {**json.loads(summary.read_text(encoding="utf-8")),
                 "splits": state.read("data")["counts"]},
        "metrics": {k: row[k].item() for k in table.columns if k.startswith(("val_", "test_"))},
        "per_class": per_class, "comparison": json.loads(table.to_json(orient="records")),
        "compression": compression, "gate": gate, "dataset": details,
        "train_args": args, "history": json.loads(history.to_json(orient="records")),
        "runs": run_records(table.run),
        "trials": json.loads(pd.read_csv(trials).to_json(orient="records"))
                  if "tuned_production" in set(table.run) and trials.is_file() else [],
        "head": {"reg_max": int(head.reg_max), "strides": [int(s) for s in head.stride],
                 "end2end": bool(getattr(head, "end2end", False))}}
    (staging / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    shutil.rmtree(RELEASE, ignore_errors=True)
    staging.rename(RELEASE)
    print("Released", card["version"], "->", RELEASE)
