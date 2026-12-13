"""Ablation of the skin fit: which step moved which number (mayapy or any Python with numpy+scipy).

    $MP tools/ablation.py s01_20261110T212937Z_burst [more capture ids]

Skin-only fits from the lab head (no Maya licence), one row per setting, same capture and
pipeline, so a change shows up as one number moving:

  lm_only      dense scan term off (data weight 0): the landmarks and openings alone
  dense        + the dense scan term, no detail pass
  detail       + the detail pass: the pipeline's current default
  taubin5..40  + Taubin smoothing of the fitted skin (--smooth-skin N)
  denoise16/64 the scan denoised with another k (default 32), detail pass on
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
from pipeline import fit_subject as fs                           # noqa: E402
from pipeline import fixture as fx                               # noqa: E402
from pipeline import merge_views, mouth, nonrigid, smoothness    # noqa: E402

REGIONS = ("nose", "brow", "cheeks", "chin", "lips")

# name -> (fit_skin kwargs, NONRIGID overrides, DENOISE_K)
ROWS = {
    "lm_only": (dict(detail=False), dict(beta=0.0), None),
    "dense": (dict(detail=False), {}, None),
    "detail": (dict(detail=True), {}, None),
    "taubin5": (dict(detail=True, smooth_skin=5), {}, None),
    "taubin10": (dict(detail=True, smooth_skin=10), {}, None),
    "taubin20": (dict(detail=True, smooth_skin=20), {}, None),
    "taubin40": (dict(detail=True, smooth_skin=40), {}, None),
    "denoise16": (dict(detail=True), {}, 16),
    "denoise64": (dict(detail=True), {}, 64),
    "pull1.0": (dict(detail=True), dict(beta=1.0), None),
}


def _nose_protrusion(P, cloud, nose, cheeks, tip=None):
    """Height of the nose tip above the cheeks along the view axis (-Z toward the camera)."""
    tip = nose[np.argmin(P[nose, 2])] if tip is None else tip
    return float(np.median(P[cheeks, 2]) - P[tip, 2]), tip


def _scan_protrusion(cloud, X_ref, tip, cheeks):
    near = (np.abs(cloud[:, 0] - X_ref[tip, 0]) < 8) & (np.abs(cloud[:, 1] - X_ref[tip, 1]) < 8)
    return float(np.median(X_ref[cheeks, 2]) - np.percentile(cloud[near, 2], 5))


def measure(X, X0, F, ctx, cloud, fregions, lab_scaled, seen):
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
    }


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
            kw, nr, k = ROWS[name]
            fs.NONRIGID, fs.DENOISE_K = dict(base_nonrigid, **nr), (k or base_k)
            t0 = time.perf_counter()
            try:
                X, X0, ctx = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=s * lab, verbose=False, **kw)
                seen = ctx["face_region"] & np.isfinite(ctx["near"])
                row = measure(X, X0, F, ctx, cloud, fregions, lab_scaled, seen)
                row["wall_s"] = round(time.perf_counter() - t0, 2)
                np.savez_compressed(run.path / "outputs" / (name + ".npz"), vertices=X.astype(np.float32), faces=F)
                results[name] = row
            except Exception as exc:                              # a failed row is data, not a crash
                results[name] = {"error": repr(exc), "wall_s": round(time.perf_counter() - t0, 2)}
                print("row {0} failed: {1!r}".format(name, exc))
            finally:
                fs.NONRIGID, fs.DENOISE_K = base_nonrigid, base_k
        base = results.get("detail", {}).get("nose_protrusion_mm")
        if base is not None:
            _p, tip = _nose_protrusion(np.load(run.path / "outputs" / "detail.npz")["vertices"].astype(float), cloud,
                                       fregions["nose"], fregions["cheeks"])
            Xd = np.load(run.path / "outputs" / "detail.npz")["vertices"].astype(float)
            run.metrics["scan_nose_protrusion_mm"] = _scan_protrusion(cloud, Xd, tip, fregions["cheeks"])
        print_table(cid, results, run.metrics.get("scan_nose_protrusion_mm"))
        print("metrics:", run.path / "metrics.json")
    return results


def print_table(cid, results, scan_prot):
    print("\n== {0}  (scan's nose protrusion {1})".format(cid, "n/a" if scan_prot is None else "%.1f mm" % scan_prot))
    print("%-10s %5s %5s %5s | %5s %5s %6s %5s %5s | %5s %5s | %5s %5s %5s" % (
        "row", "RMS", "med", "lm", "nose", "brow", "cheek", "chin", "lips", "prot", "folds", "curv", "p95", "dih"))
    nan = float("nan")
    for name, r in results.items():
        if "error" in r:
            print("%-10s FAILED %s" % (name, r["error"]))
            continue
        g = r["region_median_mm"]
        print("%-10s %5.2f %5.2f %5.2f | %5.2f %5.2f %6.2f %5.2f %5.2f | %5.1f %5d | %5.2f %5.2f %5.2f" % (
            name, r["rms_mm"], r["scan_to_skin_median_mm"], r["landmark_median_mm"],
            g.get("nose", nan), g.get("brow", nan), g.get("cheeks", nan), g.get("chin", nan), g.get("lips", nan),
            r["nose_protrusion_mm"], r["folds"], r["curv_ratio_vs_lab"], r["curv_p95_ratio_vs_lab"], r["dihedral_ratio_vs_lab"]))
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
