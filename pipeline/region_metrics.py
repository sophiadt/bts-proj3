"""Per-region metrics that never travel without their coverage. (numpy only)

A region of the skin is only as measured as the part of it the scan reached. Skin the camera never saw is tethered to the
template, and the template is smooth, so a region that is half template reads as suspiciously good (the jaw scored 1.02x the
lab skin's lumpiness, the forehead 5.79x). So every region value is an *entry*:

    {"value": 1.22, "coverage": 0.41, "n_seen": 318, "n_total": 776, "status": "insufficient"}

`status` is `ok` when at least REGION_COVERAGE_FLOOR of the region's vertices are seen and `insufficient` below it. The value is
still computed, but `fmt` is the only way tools print one and it always prints the coverage and status beside it; tables, docs
and the artifact read `status`, not the raw number. Metrics are computed over seen vertices only (the template's own smoothness is
not averaged in).

`compare` sets two runs side by side on the intersection of their seen sets (the like-for-like number for a before/after claim) and
on each run's full seen set (what can be said now), with both coverages. It is what makes the arrival of new captures a diff, not
a re-derivation: the seen set grows, so a before/after over two different surfaces would otherwise confuse the new skin with the
method.
"""
import numpy as np

from core import geometry as geo
from pipeline import detail, smoothness

# Start value, chosen by the project, not measured: a region counts as measured when most of it was scanned. The coverages the real
# captures give are in docs/error_budget.md; move the floor only with that table in hand.
REGION_COVERAGE_FLOOR = 0.6
MIN_VERTICES = 20            # fewer seen vertices than this and a curvature statistic is not computed (value None)


def seen_mask(ctx):
    """Skin the scan reached and the fit did not tether: inside the fitted face region, a scan point within the coverage
    distance, and the unseen-skin ramp at 0. (tools/ablation.py's global `seen` leaves out the ramp term and is unchanged, so the
    published global numbers keep reproducing.)"""
    return (np.asarray(ctx["face_region"], dtype=bool) & np.isfinite(np.asarray(ctx["near"]))
            & (np.asarray(ctx["unseen_ramp"]) == 0))


def coverage_fields(idx, seen, floor=None):
    """-> {"coverage", "n_seen", "n_total", "status"} for the region vertices `idx`."""
    floor = REGION_COVERAGE_FLOOR if floor is None else floor
    idx = np.asarray(idx, dtype=np.int64)
    n_total = int(len(idx))
    n_seen = int(np.asarray(seen, dtype=bool)[idx].sum()) if n_total else 0
    cov = n_seen / n_total if n_total else 0.0
    return {"coverage": cov, "n_seen": n_seen, "n_total": n_total, "status": "ok" if cov >= floor else "insufficient"}


def entry(value, idx, seen, floor=None):
    """A region value with its coverage. `value` may be None (not computed)."""
    return dict({"value": value}, **coverage_fields(idx, seen, floor))


def fmt(e, unit="", digits=2):
    """The one way to print a region entry: '1.22 mm (41% seen, insufficient)'. Never a bare number."""
    v = e.get("value")
    num = "n/a" if v is None else ("{0:d}{1}".format(int(v), unit) if isinstance(v, (int, np.integer)) else "{0:.{1}f}{2}".format(v, digits, unit))
    return "{0} ({1:.0%} seen, {2})".format(num, e["coverage"], e["status"])


def _lumpiness(X, lab_scaled, F, mask):
    if int(mask.sum()) < MIN_VERTICES:
        return None
    a = smoothness.score(X, F, mask)["curv_robust_per_mm"]
    b = smoothness.score(lab_scaled, F, mask)["curv_robust_per_mm"]
    return None if a is None or not b else float(a / b)


def table(X, X0, F, lab_scaled, fregions, seen, cloud=None, floor=None):
    """Per-region lumpiness (x the lab skin at the same size), scan-to-skin median and folds, over seen vertices only, each as an
    entry. Regions are partitioned first (detail.partition), so no vertex is counted in two. `rest` is not reported.
    -> {region: {"lumpiness_vs_lab": entry, "scan_to_skin_median_mm": entry, "folds": entry}}."""
    X, F = np.asarray(X, dtype=np.float64), np.asarray(F, dtype=np.int64)
    seen = np.asarray(seen, dtype=bool)
    part = {k: v for k, v in detail.partition(fregions, len(X)).items() if k != "rest"}
    flipped = geo.flipped_faces(X0, X, F, min_area_ratio=0.05)
    scan = detail.feature_metric(X, F, cloud, part) if cloud is not None and len(cloud) else {}
    out = {}
    for name, idx in part.items():
        mask = np.zeros(len(X), dtype=bool)
        mask[idx] = True
        mask &= seen
        folds = int((flipped & mask[F].all(axis=1)).sum())
        out[name] = {"lumpiness_vs_lab": entry(_lumpiness(X, lab_scaled, F, mask), idx, seen, floor),
                     "scan_to_skin_median_mm": entry(scan.get(name, {}).get("median_mm"), idx, seen, floor),
                     "folds": entry(folds, idx, seen, floor)}
    return out


def compare(X_a, seen_a, lab_a, X_b, seen_b, lab_b, F, fregions, floor=None):
    """Lumpiness (x lab at the same size) of two fits of the same mesh, per region, on the intersection of their seen sets and on
    each one's full seen set. A before/after claim uses `intersection`; 'what is the region like' uses `full`.
    -> {region: {"intersection": {"a", "b", "delta", "rel", entry fields}, "full": {"a": entry, "b": entry},
                 "status_change": bool}}"""
    F = np.asarray(F, dtype=np.int64)
    seen_a, seen_b = np.asarray(seen_a, dtype=bool), np.asarray(seen_b, dtype=bool)
    both = seen_a & seen_b
    part = {k: v for k, v in detail.partition(fregions, len(seen_a)).items() if k != "rest"}
    out = {}
    for name, idx in part.items():
        def masked(seen):
            m = np.zeros(len(seen_a), dtype=bool)
            m[idx] = True
            return m & seen
        va, vb = _lumpiness(X_a, lab_a, F, masked(both)), _lumpiness(X_b, lab_b, F, masked(both))
        inter = entry(None, idx, both, floor)
        inter.update({"a": va, "b": vb, "delta": None if va is None or vb is None else vb - va,
                      "rel": None if va is None or vb is None or not va else (vb - va) / va})
        inter.pop("value")
        full_a = entry(_lumpiness(X_a, lab_a, F, masked(seen_a)), idx, seen_a, floor)
        full_b = entry(_lumpiness(X_b, lab_b, F, masked(seen_b)), idx, seen_b, floor)
        out[name] = {"intersection": inter, "full": {"a": full_a, "b": full_b},
                     "status_change": full_a["status"] != full_b["status"]}
    return out
