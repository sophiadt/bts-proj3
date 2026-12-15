"""tools/recheck.py: what changed between two fits, and the properties that must hold whatever the data (synthetic fits, no capture)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from test_region_metrics import _grid                                          # noqa: E402

import recheck as rc                                                           # noqa: E402
from pipeline import region_metrics as rm                                      # noqa: E402


def _run(V, seen, scale=1.0, held=1.9, unseen=0.2):
    return {"X": V, "seen": seen, "scale": scale, "metrics": {"unseen_skin_frac": unseen, "held_out": {"median_mm": held}}}


def test_diff_names_the_region_that_crossed_the_floor_and_compares_on_the_skin_both_saw():
    lab, F = _grid(21)
    n = len(lab)
    fregions = {"left": np.flatnonzero(lab[:, 0] < 0), "right": np.flatnonzero(lab[:, 0] > 0)}
    ripple = np.flatnonzero(lab[:, 0] < -3)
    X_a, _ = _grid(21, bumpy=ripple)
    seen_a = np.zeros(n, dtype=bool)
    seen_a[fregions["left"][: int(0.4 * len(fregions["left"]))]] = True          # the left region 40 % seen: insufficient
    seen_a[fregions["right"]] = True
    seen_b = seen_a.copy()
    seen_b[fregions["left"]] = True                                                # a view added: the left region is now all seen
    d = rc.diff(_run(X_a, seen_a), _run(X_a, seen_b, unseen=0.1, held=1.8), lab, F, fregions)
    assert d["status_changed"] == ["left"] and d["coverage_fell"] == []
    assert d["regions"]["left"]["status"] == ["insufficient", "ok"]
    assert d["regions"]["right"]["status"] == ["ok", "ok"] and not d["regions"]["right"]["status_change"]
    li = d["regions"]["left"]["lumpiness_intersection"]
    assert li["a"] == li["b"]                                                       # same surface, same skin: like for like is unchanged
    assert d["unseen_skin_frac"] == [0.2, 0.1] and d["held_out_median_mm"] == [1.9, 1.8]


def test_diff_flags_coverage_that_fell_and_invariants_catch_a_wrong_status():
    lab, F = _grid(21)
    fregions = {"left": np.flatnonzero(lab[:, 0] < 0)}
    seen_a = np.zeros(len(lab), dtype=bool)
    seen_a[fregions["left"]] = True
    seen_b = seen_a.copy()
    seen_b[fregions["left"][:60]] = False                                           # a refit that loses a third of the region
    d = rc.diff(_run(lab, seen_a), _run(lab, seen_b), lab, F, fregions)
    assert d["coverage_fell"] == ["left"]
    assert any("coverage fell" in p for p in rc.check_invariants({}, d))
    idx = np.arange(100)
    good = rm.entry(1.0, idx, np.arange(100) < 80)
    wrong = dict(good, status="insufficient")                                       # 80 % seen but called insufficient
    assert rc.check_invariants({"nose": {"lumpiness_vs_lab": good}}) == []
    assert any("status" in p for p in rc.check_invariants({"nose": {"lumpiness_vs_lab": wrong}}))
