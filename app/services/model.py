"""Load the released model and run predictions."""
import hashlib
import json
import threading
import time
import uuid

import cv2
import numpy as np

from app import config
from app.database import db

UPLOADS = config.DATA_DIR / "predictions"


class ModelService:
    def __init__(self):
        from ultralytics import YOLO

        card_file, weights = config.RELEASE_DIR / "model_card.json", config.RELEASE_DIR / "model.pt"
        if not card_file.is_file() or not weights.is_file():
            raise RuntimeError(f"No released model in {config.RELEASE_DIR}. "
                               "Run: python -m src.main")
        self.card = json.loads(card_file.read_text(encoding="utf-8"))
        with open(weights, "rb") as f:  # .pt files can run code: load only the file we released
            if hashlib.file_digest(f, "sha256").hexdigest() != self.card["sha256"]:
                raise RuntimeError("model.pt does not match model_card.json")
        self.model = YOLO(str(weights))
        self.model_id = db.register_model(self.card)
        self.lock = threading.Lock()  # one model instance, one request at a time
        UPLOADS.mkdir(parents=True, exist_ok=True)

    def predict(self, data, filename, conf=None):
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Not a readable image")
        conf = self.card["conf"] if conf is None else conf
        start = time.perf_counter()
        with self.lock:
            result = self.model.predict(image, conf=conf, imgsz=self.card["imgsz"],
                                        verbose=False)[0]
        latency = round((time.perf_counter() - start) * 1000, 1)
        found = [{"label": result.names[int(c)], "confidence": round(float(p), 4),
                  "box_xyxy": [round(float(v), 1) for v in box]}
                 for box, p, c in zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls)]
        name = f"{uuid.uuid4().hex}.jpg"  # never use the uploaded name as a path
        cv2.imwrite(str(UPLOADS / name), result.plot())
        row_id = db.add(db.Prediction(
            model_id=self.model_id, filename=(filename or "image")[:200], image_file=name,
            detections=found, count=len(found), conf=conf, latency_ms=latency))
        return {"id": row_id, "detections": found, "latency_ms": latency}
