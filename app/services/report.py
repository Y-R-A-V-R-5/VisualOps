"""Turn the model card into what the pages show. Missing data stays missing."""
import math
from pathlib import Path

from app.services import descriptions as text


def components(card):
    layers = card["architecture"]["layers"]
    rows = []
    for name, stage, description, purpose, role in text.COMPONENTS:
        used = [x for x in layers if x["stage"] == stage]
        rows.append({"name": name, "description": description, "purpose": purpose, "role": role,
                     "layers": len(used), "params": sum(x["params"] for x in used),
                     "blocks": sorted({x["type"] for x in used})})
    return rows


def blocks(card):
    found = dict.fromkeys(x["type"] for x in card["architecture"]["layers"])
    return [(name, text.BLOCKS.get(name, "model-specific block")) for name in found]


def parameters(card):
    values = {**card.get("train_config", {}), **card.get("train_args", {})}
    groups = {}
    for group, name, unit, what, effect in text.PARAMETERS:
        value = values.get(name)
        if isinstance(value, float):
            value = f"{value:.4g}"
        shown = ("Not recorded" if name not in values else
                 "Not set" if value is None else f"{value} {unit}".strip())
        groups.setdefault(group, []).append((name, shown, what, effect))
    return groups


def per_class(card):
    rows = []
    for row in card.get("per_class", []):
        total = row["precision"] + row["recall"]
        rows.append({**row, "f1": 2 * row["precision"] * row["recall"] / total if total else 0.0})
    return rows


def comparison(card):
    champion = next((r for r in card["comparison"] if r.get("is_champion")), None)
    rows = []
    for run in card["comparison"]:
        cells = []
        for key, _, higher in text.COMPARE:
            value, base = run.get(key), champion.get(key) if champion else None
            cell = {"value": value, "delta": None, "percent": None, "state": ""}
            if value is not None and base is not None and not run.get("is_champion"):
                delta = value - base
                cell["delta"] = delta
                cell["percent"] = delta / abs(base) * 100 if base else None
                if abs(delta) > 1e-9:
                    cell["state"] = "better" if (delta > 0) == higher else "worse"
            cells.append(cell)
        rows.append({**run, "cells": cells})
    return rows


def compression(card):
    by_name = {r["model"]: r for r in card.get("compression", [])}
    full, small = by_name.get("onnx_fp32"), by_name.get("onnx_int8")
    if not full or not small:
        return None
    measures = [("Model size (MB)", "size_MB"), ("CPU latency (ms)", "latency_ms"),
                ("CPU throughput (FPS)", "fps"), ("Test mAP@50", "test_mAP50"),
                ("Test mAP@50-95", "test_mAP50_95")]
    rows = [{"label": label, "full": full.get(key), "small": small.get(key),
             "max": max(full.get(key) or 0, small.get(key) or 0)} for label, key in measures]
    return {"rows": rows, "ratio": full["size_MB"] / small["size_MB"],
            "reduction": (1 - small["size_MB"] / full["size_MB"]) * 100}


def plots(folder):
    files = [p for p in folder.glob("*") if p.suffix in (".png", ".svg")]
    order = list(text.PLOT_TITLES)
    files.sort(key=lambda p: (order.index(p.stem) if p.stem in order else len(order), p.name))
    return [{"file": p.name,
             "title": text.PLOT_TITLES.get(p.stem, p.stem.replace("_", " ").title())}
            for p in files]


def curves(card):
    """Line charts from the champion run's per-epoch log, as SVG point lists."""
    history = card.get("history", [])
    specs = [
        ("Training Loss", [("Box", "train/box_loss"), ("Class", "train/cls_loss"), ("DFL", "train/dfl_loss")]),
        ("Validation Loss", [("Box", "val/box_loss"), ("Class", "val/cls_loss"), ("DFL", "val/dfl_loss")]),
        ("mAP@50 Curve", [("mAP@50", "metrics/mAP50(B)")]),
        ("mAP@50-95 Curve", [("mAP@50-95", "metrics/mAP50-95(B)")]),
    ]
    charts = []
    for title, series in specs:
        data = []
        for label, key in series:
            points = [(r["epoch"], r[key]) for r in history
                      if r.get(key) is not None and math.isfinite(r[key])]
            if points and any(y for _, y in points):  # an all-zero loss is not used
                data.append((label, points))
        if not data:
            continue
        top = max(y for _, pts in data for _, y in pts) * 1.05 or 1
        first, last = history[0]["epoch"], history[-1]["epoch"]
        lines = []
        for label, pts in data:
            xy = [(60 + (x - first) / max(last - first, 1) * 520, 340 - y / top * 310) for x, y in pts]
            lines.append({"label": label, "points": " ".join(f"{x:.1f},{y:.1f}" for x, y in xy),
                          "dots": xy if len(xy) == 1 else []})
        charts.append({"title": title, "lines": lines, "top": f"{top:.3g}",
                       "first": first, "last": last})
    return charts
