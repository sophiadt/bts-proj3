"""Can unseen skin follow the subject instead of snapping back to the lab skin? (mayapy; numpy, scipy)

    $MP tools/unseen_eval.py <capture id> [--widths 8 16 24]

`fit_subject.UNSEEN_MODE` replaces the target of unseen skin (the start shape) with an affine or quadratic model of the
SEEN skin's displacement (`unseen_targets`); off by default. Unseen skin has no ground truth, so this measures it three
indirect ways and one direct one:

  gate         seen-skin numbers must not move (scan RMS, nose and chin to scan, folds, lumpiness), compared with tether;
  indirect     tethered-edge silhouette gap and the render's height against the photo (tools/widths.py), the unseen
               anchors' displacement from the similarity-only start (tools/anchor_coverage.py);
  held out     the held-out landmark error of the whole fit (tools/heldout.py is run separately, per row);
  direct       cross-validation on SEEN skin: a band of seen skin next to the real unseen region is hidden (its scan points
               and landmarks removed), the fit is redone under each mode, and the band's vertices are compared with the fit that
               saw them. Widths of the band are matched to the real unseen regions. recovered = 1 - error(mode) / error(tether).

Writes runs/<id>/unseen_eval/<run>/metrics.json.
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                               # noqa: E402
from scipy.spatial import cKDTree                                # noqa: E402

import ablation                                                  # noqa: E402
import anchor_coverage as ac                                     # noqa: E402
import widths as wd                                              # noqa: E402
from core import geometry as geo                                 # noqa: E402
from core import io as cio                                       # noqa: E402
from pipeline import detail as detail_mod                        # noqa: E402
from pipeline import fit_subject as fs                           # noqa: E402
from pipeline import merge_views                                 # noqa: E402

MODES = ("tether", "affine", "quadratic")


def hide_band(mv, X_full, hidden, fixture):
    """A copy of the merged capture with the scan points nearest the `hidden` skin vertices, and the landmarks whose
    fixture vertex is hidden, removed."""
    out = dict(mv)
    _d, nearest = cKDTree(X_full).query(mv["cloud"])
    keep = ~np.isin(nearest, hidden)
    for k in ("cloud", "cloud_normals", "cloud_view"):
        out[k] = mv[k][keep]
    valid = mv["valid"].copy()
    lm = mv["landmarks"].copy()
    hid = set(int(h) for h in hidden)
    for i, v in enumerate(fixture["vertex"]):
        if v is not None and int(v) in hid:
            valid[i] = False
            lm[i] = np.nan
    out["valid"], out["landmarks"] = valid, lm
    return out, int((~keep).sum())


def run(capture_arg, band_widths=(8.0, 16.0, 24.0)):
    setup = wd.capture_setup(capture_arg)
    lab, F, fixture = setup["lab"], setup["F"], setup["fixture"]
    cid = setup["cid"]
    mv = merge_views.merge(setup["views"], fixture, lab)
    s = mv["scale"]
    fregions = detail_mod.feature_regions(lab, ablation.fx.skin_regions(lab, F))
    lab_scaled = s * lab
    cloud = mv["cloud"]
    local = ablation.local_regions(lab_scaled, fixture, fregions)
    with cio.RunDir(cid, "unseen_eval", "tools/unseen_eval.py") as run_:
        fits = {}
        for mode in MODES:
            with fs.overrides(unseen_mode=mode):
                X, X0, ctx = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=s * lab, verbose=False)
            fits[mode] = (X, X0, ctx)
        base_seen = fits["tether"][2]["face_region"] & np.isfinite(fits["tether"][2]["near"])
        st = ac.status(fits["tether"][2]["unseen_ramp"])
        rows = {}
        for mode in MODES:
            X, X0, ctx = fits[mode]
            row = ablation.measure(X, X0, F, ctx, cloud, fregions, lab_scaled, base_seen, local=local)
            res, _mask = wd.measure_setup(setup, X, st)
            m, _st2, _a, _per, _bc, _allv = ac.analyse(X, X0, ctx)
            chin = [r for r in res["levels"].get("chin", []) if "silhouette_minus_photo_mm" in r]
            row.update({"side_gap_by_skin_status": res["side_gap_by_skin_status"],
                        "silhouette_height_mm": res.get("aspect", {}).get("silhouette_height_mm"),
                        "photo_height_mm": res.get("aspect", {}).get("photo_height_mm"),
                        "chin_row_minus_photo_mm": [r["silhouette_minus_photo_mm"] for r in chin],
                        "unseen_anchor_moved_from_start_mm": m["unseen_anchor_moved_from_start_mm"],
                        "unseen_mode_info": ctx["metrics"].get("unseen_mode")})
            rows[mode] = row
        run_.metrics["modes"] = rows
        # cross-validation on seen skin
        X_full, X0_full, ctx_full = fits["tether"]
        ramp = ctx_full["unseen_ramp"]
        unseen_idx = np.flatnonzero(ramp > 0.5)
        seen_idx = np.flatnonzero(ramp == 0)
        dist_to_unseen = cKDTree(X0_full[unseen_idx]).query(X0_full[seen_idx])[0]
        cv = {}
        for w in band_widths:
            hidden = seen_idx[dist_to_unseen < w]
            mv_h, n_removed = hide_band(mv, X_full, hidden, fixture)
            res_w = {"band_mm": w, "hidden_vertices": int(len(hidden)), "scan_points_removed": n_removed}
            fits_h = {}
            for mode in MODES:
                with fs.overrides(unseen_mode=mode):
                    Xh, _x0h, ctx_h = fs.fit_skin(lab, F, mv_h, fixture, s, gap_ref=s * lab, verbose=False)
                fits_h[mode] = (Xh, ctx_h)
            # judged where the hidden skin really became tethered in the refit
            now_unseen = hidden[fits_h["tether"][1]["unseen_ramp"][hidden] > 0.5]
            res_w["judged_vertices"] = int(len(now_unseen))
            if len(now_unseen) >= 20:
                errs = {mode: np.linalg.norm(fits_h[mode][0][now_unseen] - X_full[now_unseen], axis=1) for mode in MODES}
                res_w["error_mm"] = {mode: {"median": float(np.median(e)), "p90": float(np.percentile(e, 90)), "mean": float(e.mean())}
                                     for mode, e in errs.items()}
                base = res_w["error_mm"]["tether"]["median"]
                res_w["recovered_of_template_difference"] = {mode: float(1.0 - res_w["error_mm"][mode]["median"] / base) if base > 0 else None
                                                              for mode in MODES if mode != "tether"}
            cv[str(w)] = res_w
        run_.metrics["cross_validation"] = cv
        print("{0}: gate and indirect measures (burst/guided tables use the same columns as tools/ablation.py)".format(cid))
        print("{0:<10} {1:>6} {2:>6} {3:>6} {4:>6} | {5:>9} {6:>9} | {7:>9} {8:>8} {9:>12}".format(
            "mode", "RMS", "nose", "chin", "folds", "lump", "forehead", "tether gap", "height", "anchor move"))
        for mode, r in rows.items():
            gap = r["side_gap_by_skin_status"].get("unseen", {}).get("median_mm")
            print("{0:<10} {1:>6.2f} {2:>6.2f} {3:>6.2f} {4:>6d} | {5:>8.2f}x {6:>8.2f}x | {7:>9} {8:>8} {9:>12}".format(
                mode, r["rms_mm"], r["region_median_mm"]["nose"], r["region_median_mm"]["chin"], r["folds"], r["curv_ratio_vs_lab"],
                r["local_lumpiness_vs_lab"]["forehead"], "n/a" if gap is None else "%+.1f" % gap,
                "n/a" if r["silhouette_height_mm"] is None else "%.1f" % r["silhouette_height_mm"],
                "%.2f" % r["unseen_anchor_moved_from_start_mm"]["median"]))
        print("photo height {0:.1f} mm".format(rows["tether"]["photo_height_mm"]))
        print("cross-validation (band of seen skin hidden beside the unseen region):")
        for w, r in cv.items():
            if "error_mm" in r:
                print("  band {0:>4} mm: {1} vertices judged; median error tether {2:.2f}, affine {3:.2f}, quadratic {4:.2f} mm -> recovered {5}".format(
                    w, r["judged_vertices"], r["error_mm"]["tether"]["median"], r["error_mm"]["affine"]["median"], r["error_mm"]["quadratic"]["median"],
                    {k: "%.0f%%" % (100 * v) for k, v in r["recovered_of_template_difference"].items()}))
            else:
                print("  band {0:>4} mm: only {1} vertices judged, skipped".format(w, r["judged_vertices"]))
        print("run:", run_.path)
        return run_.metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture")
    ap.add_argument("--widths", nargs="*", type=float, default=[8.0, 16.0, 24.0])
    args = ap.parse_args(argv)
    run(args.capture, tuple(args.widths))


if __name__ == "__main__":
    main()
