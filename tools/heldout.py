"""Out-of-sample landmark check: how far is the fit from landmarks it never saw? (mayapy or numpy+scipy Python)

    $MP tools/heldout.py <capture id> [--folds 5] [--seed 0]

The landmark residual the pipeline reports (1.15 mm on the burst) is in-sample: the fit was pulled onto
exactly those points. And scan-to-skin distance cannot see a feature that slid along the surface, because
point-to-plane matching lets vertices slide (a mouth 4 mm high on a face that is still on the scan stays
close to every scan point). Only landmarks speak to position on the surface, so this holds some out.

The landmarks that constrain the fit are not all 478 (~270 are used: no face oval, no outliers, none of
zero weight on the eye and mouth contours). They are split into k folds; for each fold the skin is refitted
without it (`fit_skin(skip_landmarks=...)`, everything else unchanged) and the distance to that fold's
landmarks is measured. Reported next to the in-sample distance of the full fit and the distance of the
start head (the rigid + scale fit alone). The landmarks themselves carry ~1 mm of depth noise, which sets
the floor of every number here.

Written to runs/<id>/heldout/<run>/metrics.json.
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                               # noqa: E402

from core import io as cio                                       # noqa: E402
from pipeline import capture as cap                              # noqa: E402
from pipeline import detail as detail_mod                        # noqa: E402
from pipeline import region_metrics as rm                        # noqa: E402
from pipeline import fit_subject as fs                           # noqa: E402
from pipeline import fixture as fx                               # noqa: E402
from pipeline import merge_views, mouth                          # noqa: E402
import ablation                                                  # noqa: E402


def distances(X, fixture, lm, idx):
    vert = np.array([fixture["vertex"][i] for i in idx])
    return np.linalg.norm(X[vert] - lm[idx], axis=1)


def summary(d):
    return {"n": int(len(d)), "median_mm": float(np.median(d)), "p90_mm": float(np.percentile(d, 90)),
            "rms_mm": float(np.sqrt(np.mean(d ** 2)))}


def region_map(fregions, n):
    """vertex -> region name over the disjoint partition (detail.partition: the overlap rule is explicit, `rest` left out)."""
    return {int(v): name for name, idx in detail_mod.partition(fregions, n).items() if name != "rest" for v in idx}


def run(capture_arg, folds=5, seed=0, row="detail"):
    folder = cap.resolve_capture(capture_arg)
    cid = cap.capture_id(folder)
    manifest = cap.read_manifest(folder) or {}
    lab, F = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    views = cap.load_capture(folder)
    if manifest.get("labels") == "swapped":
        fs.relabel(views)
    mv = merge_views.merge(views, fixture, lab)
    s = mv["scale"]
    fregions = detail_mod.feature_regions(lab, fx.skin_regions(lab, F))
    region_of = region_map(fregions, len(lab))
    kw, ov = ablation.row_setup(row)
    with fs.overrides(**ov):
        return _run(cid, lab, F, fixture, mv, s, region_of, folds, seed, row, kw)


def _run(cid, lab, F, fixture, mv, s, region_of, folds, seed, row, kw):
    with cio.RunDir(cid, "heldout", "tools/heldout.py") as run_:
        X_all, X0, ctx = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=s * lab, verbose=False, **kw)
        used = np.array(ctx["metrics"]["landmarks_used"])
        run_.metrics.update({"capture": cid, "row": row, "landmarks_used": int(len(used)), "folds": folds, "seed": seed})
        order = np.random.default_rng(seed).permutation(len(used))
        parts = [used[order[k::folds]] for k in range(folds)]
        held, ins_same = [], []
        for k, fold in enumerate(parts):
            X_k, _x0, _c = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=s * lab, verbose=False, skip_landmarks=fold, **kw)
            held.append(distances(X_k, fixture, mv["landmarks"], fold))
            rest = np.setdiff1d(used, fold)
            ins_same.append(distances(X_k, fixture, mv["landmarks"], rest))
            print("fold {0}: {1} held out, median {2:.2f} mm (the same landmarks in the full fit: {3:.2f})".format(
                k, len(fold), np.median(held[-1]), np.median(distances(X_all, fixture, mv["landmarks"], fold))))
        hd = np.concatenate(held)
        order_all = np.concatenate(parts)
        run_.metrics["held_out"] = summary(hd)
        run_.metrics["in_sample_full_fit"] = summary(distances(X_all, fixture, mv["landmarks"], used))
        run_.metrics["in_sample_in_fold_fits"] = summary(np.concatenate(ins_same))
        run_.metrics["start_head"] = summary(distances(X0, fixture, mv["landmarks"], used))
        by_region = {}
        regions_e = {}
        seen = rm.seen_mask(ctx)
        by_name = {}
        for v, nm in region_of.items():
            by_name.setdefault(nm, []).append(v)
        for name in detail_mod.REGIONS:
            sel = np.array([region_of.get(int(fixture["vertex"][i]), "") == name for i in order_all])
            if sel.sum() >= 5:
                by_region[name] = summary(hd[sel])
                regions_e[name] = {k: (rm.entry(v, by_name[name], seen) if k == "median_mm" else v) for k, v in by_region[name].items()}
        run_.metrics["held_out_by_region"] = by_region          # legacy: bare summaries
        run_.metrics["held_out_regions"] = regions_e            # canonical: the median is an entry with coverage and status
        r = run_.metrics
        print("{0} [{1}]: {2} fitting landmarks, {3} folds".format(cid, row, r["landmarks_used"], folds))
        for key, label in (("start_head", "start head (similarity only)"), ("in_sample_full_fit", "in-sample, full fit"),
                           ("held_out", "HELD OUT")):
            print("  {0:<30} median {1:.2f}  p90 {2:.2f}  rms {3:.2f} mm".format(label, r[key]["median_mm"], r[key]["p90_mm"], r[key]["rms_mm"]))
        print("  by region (held out median; coverage = share of the region's skin that is scanned and not tethered):")
        for k, v in regions_e.items():
            print("    {0:<9} {1}   ({2} landmarks)".format(k, rm.fmt(v["median_mm"], " mm"), v["n"]))
        return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--row", default="detail", choices=list(ablation.ROWS), help="a tools/ablation.py setting (default: the current fit)")
    args = ap.parse_args(argv)
    run(args.capture, args.folds, args.seed, args.row)


if __name__ == "__main__":
    main()
