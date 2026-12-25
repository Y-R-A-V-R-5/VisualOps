"""One training run in its own process, so memory is fully released afterwards."""
import json
import sys
import traceback
from pathlib import Path

OOM, LOADER = 42, 43


def main(job_file):
    from ultralytics import YOLO

    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    cfg, last = job["cfg"], Path(job["project"]) / job["name"] / "weights/last.pt"
    if job["resume"] and last.is_file():
        try:
            YOLO(str(last)).train(resume=True, batch=cfg["batch"], workers=cfg["workers"],
                                  device=cfg["device"])
            return
        except AssertionError:
            print("Nothing to resume; training from the start")
    YOLO(job["weights"]).train(data=job["data"], project=job["project"], name=job["name"],
                               exist_ok=True, **cfg)


if __name__ == "__main__":  # required on Windows
    try:
        main(sys.argv[1])
    except Exception as error:
        traceback.print_exc()
        text = f"{type(error).__name__} {error}".lower()
        if "out of memory" in text:
            sys.exit(OOM)
        if any(s in text for s in ("dataloader worker", "shared file", "paging file", "1455")):
            sys.exit(LOADER)
        sys.exit(1)
