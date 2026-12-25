"""Pages render for a release with and without the newer card fields."""
from app.services import report

ROW = {"run": "a", "model": "m", "is_champion": True, "test_mAP50_95": 0.5, "latency_ms": 10.0}


def test_comparison_knows_lower_latency_is_better():
    other = {**ROW, "run": "b", "is_champion": False, "test_mAP50_95": 0.4, "latency_ms": 5.0}
    states = [c["state"] for c in report.comparison({"comparison": [ROW, other]})[1]["cells"]]
    assert states.count("worse") == 1 and states.count("better") == 1


def test_missing_values_are_not_invented(tmp_path):
    (tmp_path / "BoxF1_curve.png").touch()
    assert report.plots(tmp_path) == [{"file": "BoxF1_curve.png", "title": "F1 Curve"}]
    assert report.compression({}) is None and report.curves({}) == []
    assert all(v == "Not recorded" for g in report.parameters({}).values() for _, v, *_ in g)
