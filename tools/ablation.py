"""Ablation of the skin fit: which step moved which number (mayapy or any Python with numpy+scipy).

    $MP tools/ablation.py s01_20261110T212937Z_burst [more capture ids]

Skin-only fits from the lab head (no Maya licence), one row per setting, same capture and
pipeline, so a change shows up as one number moving:

  lm_only      dense scan term off (data weight 0): the landmarks and openings alone
  dense        + the dense scan term, no detail pass
  detail       + the detail pass: the pipeline's current default
  taubin5..40  + Taubin smoothing of the fitted skin (--smooth-skin N)
  denoise16/64 the scan denoised with another k (default 32), detail pass on
  soft         stiffness /10, scan pull 1.0, denoise k=16 (candidate; +taubin40 adds smoothing)
  pull1.0      scan pull 1.0 instead of 0.3 (the "raise w_surf" question), detail pass on

Columns: RMS and median distance from the scan to the skin, landmark residual, per-region
median (nose, brow, cheeks, chin, lips) so a better average cannot hide a worse nose, nose
protrusion against the scan's, folds, lumpiness (pipeline/smoothness.py; robust curvature spread, its p95 and the median dihedral
angle) as a ratio to the lab head at the same size, and wall time (in metrics.json). Written to runs/<id>/ablation/<run>/metrics.json,
including failures, with each row's skin in outputs/<row>.npz for the heat maps.
"""
import argparse
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np                                               # noqa: E402
from scipy.spatial import cKDTree                                # noqa: E402

from core import geometry as geo                                 # noqa: E402
from core import io as cio                                       # noqa: E402
from pipeline import capture as cap                              # noqa: E402
from pipeline import detail as detail_mod                        # noqa: E402
from pipeline import region_metrics as rm                        # noqa: E402
from pipeline import fit_subject as fs                           # noqa: E402
from pipeline import fixture as fx                               # noqa: E402
from pipeline import merge_views, mouth, nonrigid, smoothness    # noqa: E402

REGIONS = detail_mod.REGIONS

LEGACY_K = 32          # the old default: rows without a k use it, and smooth_skin 0 unless a row gives one
# name -> (fit_skin kwargs, NONRIGID overrides, DENOISE_K[, bilateral denoise sigma_n in radians])
ROWS = {
    "lm_only": (dict(detail=False), dict(beta=0.0), None),
    "dense": (dict(detail=False), {}, None),
    "detail": (dict(detail=True), {}, None),                 # the old default (k=32, no smoothing)
    "default": (dict(detail=True, smooth_skin=40), {}, 16),  # the pipeline default since 2026-12-13 (= denoise16+taubin40)
    "taubin5": (dict(detail=True, smooth_skin=5), {}, None),
    "taubin10": (dict(detail=True, smooth_skin=10), {}, None),
    "taubin20": (dict(detail=True, smooth_skin=20), {}, None),
    "taubin40": (dict(detail=True, smooth_skin=40), {}, None),
    "denoise16": (dict(detail=True), {}, 16),
    "denoise64": (dict(detail=True), {}, 64),
    "pull1.0": (dict(detail=True), dict(beta=1.0), None),
    "soft": (dict(detail=True), dict(schedule=(40.0, 20.0), beta=1.0), 16),
    "soft+taubin40": (dict(detail=True, smooth_skin=40), dict(schedule=(40.0, 20.0), beta=1.0), 16),
    "pull1.0+taubin40": (dict(detail=True, smooth_skin=40), dict(beta=1.0), None),
    "bilateral0.15": (dict(detail=True), {}, None, 0.15),
    "bilateral0.3": (dict(detail=True), {}, None, 0.3),
    "bilateral0.6": (dict(detail=True), {}, None, 0.6),
    "bilateral0.3+taubin40": (dict(detail=True, smooth_skin=40), {}, None, 0.3),
    "denoise16+taubin40": (dict(detail=True, smooth_skin=40), {}, 16),
    # candidates relative to the current default (k=16, Taubin 40); 4th element = fs.overrides extras
    "default+angle3": (dict(detail=True, smooth_skin=40), {}, 16, {"angle_power": 3.0}),
    "default+angle0.5": (dict(detail=True, smooth_skin=40), {}, 16, {"angle_power": 0.5}),
    "default+angle1+patch2": (dict(detail=True, smooth_skin=40), {}, 16, {"angle_power": 1.0, "patch_rings": 2}),
    "default+angle1": (dict(detail=True, smooth_skin=40), {}, 16, {"angle_power": 1.0}),
    "default+angle2": (dict(detail=True, smooth_skin=40), {}, 16, {"angle_power": 2.0}),
    "default+patch1": (dict(detail=True, smooth_skin=40), {}, 16, {"patch_rings": 1}),
    "default+patch2": (dict(detail=True, smooth_skin=40), {}, 16, {"patch_rings": 2}),
    "default+angle1+patch1": (dict(detail=True, smooth_skin=40), {}, 16, {"angle_power": 1.0, "patch_rings": 1}),
    "default+allregions0.8": (dict(detail=True, smooth_skin=40), {}, 16, {"detail_gain_regions": {r: 0.8 for r in detail_mod.REGIONS}}),   # must equal `default` exactly
    "default+uniform0.8": (dict(detail=True, smooth_skin=40), {}, 16, {"detail_gain_regions": {"forehead": 0.8, "cheeks": 0.8, "nose": 0.8}}),
    "regional:fh+cheeks0.4": (dict(detail=True, smooth_skin=40), {}, 16, {"detail_gain_regions": {"forehead": 0.4, "cheeks": 0.4}}),
    "regional:fh+cheeks0.4,face1.0": (dict(detail=True, smooth_skin=40), {}, 16,
                                       {"detail_gain_regions": {"forehead": 0.4, "cheeks": 0.4, "nose": 1.0, "brow": 1.0, "lips": 1.0}}),
    "regional:fh0.2,cheeks0.4,face1.2": (dict(detail=True, smooth_skin=40), {}, 16,
                                          {"detail_gain_regions": {"forehead": 0.2, "cheeks": 0.4, "nose": 1.2, "brow": 1.0, "lips": 1.0, "chin": 1.0}}),
    "default+unseen_affine": (dict(detail=True, smooth_skin=40), {}, 16, {"unseen_mode": "affine"}),
    "default+unseen_quadratic": (dict(detail=True, smooth_skin=40), {}, 16, {"unseen_mode": "quadratic"}),
    "default+gain0": (dict(detail=True, smooth_skin=40), {}, 16, {"detail_gain": 0.0}),
    "default+gain0.4": (dict(detail=True, smooth_skin=40), {}, 16, {"detail_gain": 0.4}),
    "default+gain1.0": (dict(detail=True, smooth_skin=40), {}, 16, {"detail_gain": 1.0}),
    "default+gain1.2": (dict(detail=True, smooth_skin=40), {}, 16, {"detail_gain": 1.2}),
    "lm_only+lmw5": (dict(detail=False), dict(beta=0.0), None, {"lm_weight": 5.0}),
    "lm_only+holew2": (dict(detail=False), dict(beta=0.0), None, {"hole_weight": 2.0}),
    "lm_only+lmw5+holew2": (dict(detail=False), dict(beta=0.0), None, {"lm_weight": 5.0, "hole_weight": 2.0}),
    "default+lmw5": (dict(detail=True, smooth_skin=40), {}, 16, {"lm_weight": 5.0}),
    "default+lmw10": (dict(detail=True, smooth_skin=40), {}, 16, {"lm_weight": 10.0}),
    "default+holew2": (dict(detail=True, smooth_skin=40), {}, 16, {"hole_weight": 2.0}),
    "default+lmw5+holew2": (dict(detail=True, smooth_skin=40), {}, 16, {"lm_weight": 5.0, "hole_weight": 2.0}),
    "lm_only+patch1": (dict(detail=False), dict(beta=0.0), None, {"patch_rings": 1}),
    "lm_only+patch2": (dict(detail=False), dict(beta=0.0), None, {"patch_rings": 2}),
    "bilateral0.3+pull1.0+taubin40": (dict(detail=True, smooth_skin=40), dict(beta=1.0), None, 0.3),
}


def _nose_protrusion(P, cloud, nose, cheeks, tip=None):
    """Height of the nose tip above the cheeks along the view axis (-Z toward the camera)."""
    tip = nose[np.argmin(P[nose, 2])] if tip is None else tip
    return float(np.median(P[cheeks, 2]) - P[tip, 2]), tip


def _scan_protrusion(cloud, X_ref, tip, cheeks):
    near = (np.abs(cloud[:, 0] - X_ref[tip, 0]) < 8) & (np.abs(cloud[:, 1] - X_ref[tip, 1]) < 8)
    return float(np.median(X_ref[cheeks, 2]) - np.percentile(cloud[near, 2], 5))


LOCAL = ("nasal root", "brow", "forehead", "cheeks", "jaw")
# `local_lumpiness_vs_lab` below is the LEGACY per-region figure: whole region mask, unseen skin included, and its own forehead
# (a box above the glabella, not detail.feature_regions' forehead). It stays so published numbers keep reproducing. The canonical
# per-region figures are the `regions` block (pipeline/region_metrics.py): seen vertices only, one region definition, each value
# with its coverage and status.


def local_regions(lab_scaled, fixture, fregions):
    """Where lumpiness shows: 12 mm around the nasion (landmark 6), 20 mm around the glabella (landmark 9), the
    forehead above the brows, and the cheeks. Vertex index sets on the lab skin."""
    v = fixture["vertex"]
    L = lab_scaled
    return {"nasal root": np.flatnonzero(np.linalg.norm(L - L[v[6]], axis=1) < 12.0),
            "brow": np.flatnonzero(np.linalg.norm(L - L[v[9]], axis=1) < 20.0),
            "forehead": np.flatnonzero((L[:, 1] > L[v[9]][1] + 15) & (np.abs(L[:, 0]) < 40) & (L[:, 2] < np.percentile(L[:, 2], 40))),
            "cheeks": fregions["cheeks"], "jaw": fregions["jaw"]}


def local_lumpiness(X, F, lab_scaled, regions):
    """Robust curvature spread per local region, as a ratio to the lab skin at the same size."""
    out = {}
    for name, idx in regions.items():
        mk = np.zeros(len(X), dtype=bool)
        mk[idx] = True
        ref = smoothness.score(lab_scaled, F, mk)["curv_robust_per_mm"]
        out[name] = smoothness.score(X, F, mk)["curv_robust_per_mm"] / ref if ref else None
    return out


def measure(X, X0, F, ctx, cloud, fregions, lab_scaled, seen, local=None):
    cd = nonrigid.cloud_to_mesh_distance(cloud, X, F)
    ok = np.isfinite(cd)
    feats = detail_mod.feature_metric(X, F, cloud, fregions)
    sm, sm_lab = smoothness.score(X, F, seen), smoothness.score(lab_scaled, F, seen)
    n = ctx["metrics"]["nonrigid"]
    prot, _tip = _nose_protrusion(X, cloud, fregions["nose"], fregions["cheeks"])
    return {
        "rms_mm": float(np.sqrt(np.mean(cd[ok] ** 2))), "scan_to_skin_median_mm": float(np.median(cd[ok])),
        "scan_to_skin_p95_mm": float(np.percentile(cd[ok], 95)),
        "landmark_median_mm": n["landmark_residual_median_mm"], "coverage_frac": n["skin_coverage_frac"],
        "iterations": len(n["history"]), "accepted_last": n["history"][-1]["accepted"],
        "region_median_mm": {k: feats[k]["median_mm"] for k in REGIONS if k in feats},
        "nose_protrusion_mm": prot,
        "folds": int(geo.flipped_faces(X0, X, F, min_area_ratio=0.05).sum()),
        "smoothness": sm, "smoothness_lab_same_size": sm_lab,
        "curv_ratio_vs_lab": sm["curv_robust_per_mm"] / sm_lab["curv_robust_per_mm"],
        "curv_p95_ratio_vs_lab": sm["curv_p95_per_mm"] / sm_lab["curv_p95_per_mm"],
        "dihedral_ratio_vs_lab": sm["dihedral_median_deg"] / sm_lab["dihedral_median_deg"],
        "smooth_skin": ctx["metrics"].get("smooth_skin"),
        "local_lumpiness_vs_lab": None if local is None else local_lumpiness(X, F, lab_scaled, local),
        "regions": rm.table(X, X0, F, lab_scaled, fregions, rm.seen_mask(ctx), cloud),
        "region_coverage_floor": rm.REGION_COVERAGE_FLOOR,
    }


def row_setup(name):
    """-> (fit_skin kwargs, fs.overrides kwargs) for a row. The row's 4th element is a bilateral sigma_n (a float)
    or a dict of extra overrides: sigma_n, angle_power, patch_rings, detail_gain."""
    kw, nr, k = ROWS[name][:3]
    extra = ROWS[name][3] if len(ROWS[name]) > 3 else {}
    if not isinstance(extra, dict):
        extra = {"sigma_n": extra}
    return dict({"smooth_skin": 0}, **kw), dict(denoise_k=(k or LEGACY_K), nonrigid=nr, **extra)


def run_capture(capture_arg, rows):
    capture = cap.resolve_capture(capture_arg)
    cid = cap.capture_id(capture)
    manifest = cap.read_manifest(capture) or {}
    lab, F = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    views = cap.load_capture(capture)
    if manifest.get("labels") == "swapped":
        fs.relabel(views)
    mv = merge_views.merge(views, fixture, lab)
    s = mv["scale"]
    regions = fx.skin_regions(lab, F)
    fregions = detail_mod.feature_regions(lab, regions)
    cloud = mv["cloud"]
    lab_scaled = s * lab
    base_nonrigid, base_k = dict(fs.NONRIGID), fs.DENOISE_K
    results = {}
    with cio.RunDir(cid, "ablation", "tools/ablation.py") as run:
        run.metrics.update({"capture": cid, "scale": float(s), "cloud_points": int(len(cloud)),
                            "burst_frames_merged": manifest.get("depth_frames_merged"),
                            "note": "per-pixel std across the burst needs the 16 frames; only their median is stored"})
        run.metrics["rows"] = results
        for name in rows:
            kw, ov = row_setup(name)
            t0 = time.perf_counter()
            try:
              with fs.overrides(**ov):
                    X, X0, ctx = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=s * lab, verbose=False, **kw)
                    seen = ctx["face_region"] & np.isfinite(ctx["near"])
                    row = measure(X, X0, F, ctx, cloud, fregions, lab_scaled, seen, local=local_regions(lab_scaled, fixture, fregions))
                    row["wall_s"] = round(time.perf_counter() - t0, 2)
                    np.savez_compressed(run.path / "outputs" / (name + ".npz"), vertices=X.astype(np.float32), faces=F,
                                        seen=rm.seen_mask(ctx), x0=X0.astype(np.float32), scale=s)
                    results[name] = row
            except Exception as exc:                              # a failed row is data, not a crash
                results[name] = {"error": repr(exc), "wall_s": round(time.perf_counter() - t0, 2)}
                print("row {0} failed: {1!r}".format(name, exc))
        base = results.get("detail", {}).get("nose_protrusion_mm")
        if base is not None:
            _p, tip = _nose_protrusion(np.load(run.path / "outputs" / "detail.npz")["vertices"].astype(float), cloud,
                                       fregions["nose"], fregions["cheeks"])
            Xd = np.load(run.path / "outputs" / "detail.npz")["vertices"].astype(float)
            run.metrics["scan_nose_protrusion_mm"] = _scan_protrusion(cloud, Xd, tip, fregions["cheeks"])
        print_table(cid, results, run.metrics.get("scan_nose_protrusion_mm"))
        print("metrics:", run.path / "metrics.json")
    return results


def _cell(results_row, region, width=5):
    """A region's scan-to-skin median for the printed table: the number only where the region is mostly scanned, else the
    word; the coverage of every region is printed once under the table (region_metrics.fmt)."""
    e = results_row.get("regions", {}).get(region, {}).get("scan_to_skin_median_mm")
    if e is None:
        return "%*s" % (width, "-")
    return "%*s" % (width, "%.2f" % e["value"] if e["status"] == "ok" and e["value"] is not None else "insuff")


def print_table(cid, results, scan_prot):
    print("\n== {0}  (scan's nose protrusion {1})".format(cid, "n/a" if scan_prot is None else "%.1f mm" % scan_prot))
    print("%-10s %5s %5s %5s | %5s %5s %6s %5s %5s | %5s %5s | %5s %5s %5s" % (
        "row", "RMS", "med", "lm", "nose", "brow", "cheek", "chin", "lips", "prot", "folds", "curv", "p95", "dih"))
    first = None
    for name, r in results.items():
        if "error" in r:
            print("%-10s FAILED %s" % (name, r["error"]))
            continue
        first = first or r
        print("%-10s %5.2f %5.2f %5.2f | %s %s %s %s %s | %5.1f %5d | %5.2f %5.2f %5.2f" % (
            name, r["rms_mm"], r["scan_to_skin_median_mm"], r["landmark_median_mm"],
            _cell(r, "nose"), _cell(r, "brow"), _cell(r, "cheeks", 6), _cell(r, "chin"), _cell(r, "lips"),
            r["nose_protrusion_mm"], r["folds"], r["curv_ratio_vs_lab"], r["curv_p95_ratio_vs_lab"], r["dihedral_ratio_vs_lab"]))
    if first and first.get("regions"):
        print("region coverage (seen = scanned and not tethered; below %.0f%% a region's value is shown as 'insuff'):" % (
            100 * rm.REGION_COVERAGE_FLOOR))
        for region, e in first["regions"].items():
            print("  %-9s scan-to-skin %s   lumpiness %s" % (
                region, rm.fmt(e["scan_to_skin_median_mm"], " mm"), rm.fmt(e["lumpiness_vs_lab"], "x")))
    print("legacy local lumpiness (whole region incl. unseen skin), x lab at the same size (nasal root / brow / forehead / cheeks):")
    for name, r in results.items():
        if "error" not in r and r.get("local_lumpiness_vs_lab"):
            q = r["local_lumpiness_vs_lab"]
            print("  %-26s %5.2f %5.2f %5.2f %5.2f" % (name, q["nasal root"], q["brow"], q["forehead"], q["cheeks"]))
    print("(curv: robust curvature spread, p95: its 95th percentile, dih: median dihedral angle; all as a ratio to the lab head at the same size, 1.0 = as smooth as the lab head)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("captures", nargs="+", help="capture ids or folders")
    ap.add_argument("--rows", nargs="*", default=list(ROWS), choices=list(ROWS))
    args = ap.parse_args(argv)
    for c in args.captures:
        run_capture(c, args.rows)


if __name__ == "__main__":
    main()
