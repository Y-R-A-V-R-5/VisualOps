"""Pages, API and database, with the model and release replaced by fakes."""
import os
import tempfile

os.environ["VISIONOPS_DATA_DIR"] = tempfile.mkdtemp()
os.environ.pop("VISIONOPS_API_KEY", None)
os.environ.pop("DATABASE_URL", None)

from fastapi.testclient import TestClient  # noqa: E402

import app.main as main  # noqa: E402

CARD = {"version": "test", "conf": 0.25, "imgsz": 640}


class FakeService:
    card = CARD

    def predict(self, data, filename, conf):
        if data == b"bad":
            raise ValueError("Not a readable image")
        return {"id": 1, "detections": [], "latency_ms": 1.0}


def test_health_upload_and_errors(monkeypatch):
    monkeypatch.setattr(main, "ModelService", FakeService)
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200
        assert "PPE detection" in client.get("/").text
        ok = client.post("/api/v1/predict", files={"file": ("a.jpg", b"x")})
        assert ok.status_code == 200
        bad = client.post("/api/v1/predict", files={"file": ("a.jpg", b"bad")})
        assert bad.status_code == 400
        assert client.get("/history/999").status_code == 404


def test_api_key_is_enforced(monkeypatch):
    monkeypatch.setattr(main, "ModelService", FakeService)
    monkeypatch.setattr(main.config, "API_KEY", "secret")
    with TestClient(main.app) as client:
        assert client.get("/api/v1/stats").status_code == 401
        assert client.get("/api/v1/stats", headers={"X-API-Key": "secret"}).status_code == 200
        assert client.get("/", auth=("user", "secret")).status_code == 200
