"""The two regional-gain pictures draw from saved metrics alone; a tiny synthetic metrics dict is enough to run them."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
pytest.importorskip("matplotlib")
import regional_gain_figures as fig  # noqa: E402

REGIONS = ("cheeks", "forehead", "jaw", "brow", "chin", "nose", "lips")


def _pricing():
    gains = [0.0, 0.4, 0.8, 1.0]
    res = {f"{g:g}": {"1.0": {"recovered": {"16": 0.5 + 0.4 * g, "8": 0.3 + 0.3 * g}, "region_error_mm": 0.1,
                              "region_seen_share": 0.9}} for g in gains}
    return {"gains": gains, "global_gain": 0.8, "regions": {r: {"results": res} for r in REGIONS}}


def _run(r):
    entry = {"value": r, "coverage": 0.9, "n_seen": 9, "n_total": 10, "status": "ok"}
    return {"reliability": {name: {"R_half": dict(entry)} for name in REGIONS}}


def _controls():
    s = {"positive": {"R_min": 0.8, "R_max": 0.9}, "negative": {"R_min": -0.2, "R_max": 0.2},
         "banding": {"R_min": -0.1, "R_max": 0.7}}
    return {"summary": {name: dict(s) for name in REGIONS}}


def test_pricing_picture_is_written(tmp_path):
    out = fig.pricing(_pricing(), tmp_path / "pricing.png")
    assert Path(out).stat().st_size > 5000


def test_reliability_picture_marks_an_insufficient_region(tmp_path):
    burst, guided = _run(0.9), _run(0.8)
    guided["reliability"]["jaw"]["R_half"]["status"] = "insufficient"
    guided["reliability"]["jaw"]["R_half"]["coverage"] = 0.13
    out = fig.reliability(burst, guided, _controls(), tmp_path / "rel.png")
    assert Path(out).stat().st_size > 5000
