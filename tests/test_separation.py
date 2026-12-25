"""app/ and src/ must only share the files in artifacts/release."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def imports(folder, other):
    pattern = re.compile(rf"^\s*(from|import)\s+{other}\b", re.M)
    return [p for p in (ROOT / folder).rglob("*.py") if pattern.search(p.read_text("utf-8"))]


def test_app_does_not_import_src():
    assert not imports("app", "src")


def test_src_does_not_import_app():
    assert not imports("src", "app")
