"""All deployment settings. Every one can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE_DIR = Path(os.getenv("VISIONOPS_RELEASE_DIR", ROOT / "artifacts/release")).resolve()
DATA_DIR = Path(os.getenv("VISIONOPS_DATA_DIR", ROOT / "artifacts/app")).resolve()
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(DATA_DIR / 'app.db').as_posix()}")
API_KEY = os.getenv("VISIONOPS_API_KEY") or None
MAX_UPLOAD_BYTES = int(os.getenv("VISIONOPS_MAX_UPLOAD_MB", "10")) * 1024 * 1024
PAGE_SIZE = 20
