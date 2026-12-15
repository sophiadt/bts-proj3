"""Does adding a second capture session help the skin the first never saw, and what does it cost the front face?

    $MP tools/merge_captures.py [BASE_ID EXTRA_ID ...]        # default: the s01 burst, then the s01 guided

Builds one views dict from several sessions of the same subject: the first session's views keep their names
(front, left, right; its front is the primary), the others' are renamed `g1_front`, `g1_left`, ... and relabelled
if their capture.json says labels are swapped. pipeline/merge_views.merge registers every extra view onto the first
session's front by ICP and drops points the front already covers. Sessions differ in expression and head pose, so:

  * `tools/blendshape_compare.py` is run first and its numbers are stored: is the union two anatomies or two expressions?
  * the extra views are registered on the upper face only (`icp_above_mouth`), so an opening jaw cannot bias the rigid fit;
    both registrations are measured;
  * the offset of each extra view to the front at the overlap is reported above and below the mouth: the difference
    is the jaw mismatch, to be read against the same number for the base session's own turned views.

Measured for base alone, extra alone and the union (default skin-fit settings), always against the BASE scan and over the
BASE fit's seen skin, so the numbers are comparable: scan-to-skin RMS and nose distance, lumpiness, folds, held-out
landmark error (the same landmarks, since the base front is the primary), the unseen share of the skin and of the bone,
fat and muscle anchors, the anchors at the skin-to-jaw attachments, and the nose height by a coverage-independent
reference (cheek landmarks' patches, front view only vs merged).

Writes runs/<base>/merge_captures/<run>/metrics.json.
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
import blendshape_compare as bc                                  # noqa: E402
import heldout                                                   # noqa: E402
from core import io as cio                                       # noqa: E402
from pipeline import capture as cap                              # noqa: E402
from pipeline import detail as detail_mod                        # noqa: E402
from pipeline import fit_subject as fs                           # noqa: E402
from pipeline import fixture as fx                               # noqa: E402
from pipeline import merge_views, mouth                          # noqa: E402

CHEEK_LM = (205, 425, 50, 280, 123, 352)
DEFAULT_IDS = ("s01_20261110T212937Z_burst", "s01_20261030T170049Z_guided")


def load_session(arg):
    folder = cap.resolve_capture(arg)
    views = cap.load_capture(folder)
    if (cap.read_manifest(folder) or {}).get("labels") == "swapped":
        fs.relabel(views)
    return cap.capture_id(folder), views


def load_union(ids):
    """One views dict from several sessions. The first keeps its names; the k-th other session's views are renamed
    `g<k>_<name>` (View.name too: merge_views indexes by it). -> (views, {session id: [view names]})."""
    out, names = {}, {}
    for k, arg in enumerate(ids):
        cid, views = load_session(arg)
        names[cid] = []
        for name, v in views.items():
            new = name if k == 0 else "g{0}_{1}".format(k, name)
            v.name = new
            out[new] = v
            names[cid].append(new)
    return out, names


def nose_reference(mv, lab_fixture_idx=1):
    """Nose tip above fixed cheek-landmark patches (10 mm), from a merged cloud: independent of which cheek skin the
    fit covers. -> mm or None."""
    cloud, lm = mv["cloud"], mv["landmarks"]
    if not np.isfinite(lm[1]).all():
        return None
    near = np.linalg.norm(cloud[:, :2] - lm[1, :2], axis=1) < 6.0
    if near.sum() < 10:
        return None
    tip = np.percentile(cloud[near, 2], 5)
    ref = []
    for i in CHEEK_LM:
        if np.isfinite(lm[i]).all():
            m = np.linalg.norm(cloud[:, :2] - lm[i, :2], axis=1) < 10.0
            if m.sum() > 20:
                ref.append(np.median(cloud[m, 2]))
    return float(np.mean(ref) - tip) if ref else None


def evaluate(label, mv, lab, F, fixture, base_cloud, base_seen, fregions, lab_scaled, s, local):
    """Fit with the default settings and measure against the base scan."""
    X, X0, ctx = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=s * lab, verbose=False)
    row = ablation.measure(X, X0, F, ctx, base_cloud, fregions, lab_scaled, base_seen, local=local)
    m, st, _anchors, per, by_class, allv = ac.analyse(X, X0, ctx)
    jaw = per.get("middleres_Jaw", {})
    row.update({"label": label, "unseen_skin_frac": m["skin_status_frac"]["unseen"], "seen_skin_frac": m["skin_status_frac"]["seen"],
                "anchor_unseen_by_class": {k: v["unseen_weighted_frac"] for k, v in by_class.items()},
                "jaw_attachment_unseen": jaw.get("unseen_weighted_frac"),
                "polySurface5_unseen": per.get("polySurface5", {}).get("unseen_weighted_frac"),
                "polySurface6_unseen": per.get("polySurface6", {}).get("unseen_weighted_frac"),
                "nose_height_reference_mm": nose_reference(mv), "views": mv["view_names"],
                "per_view": {k: {kk: vv for kk, vv in v.items() if kk in ("icp_rms_mm", "icp_overlap", "n_cloud_beyond_front",
                                                                           "overlap_offset_upper_mm", "overlap_offset_lower_mm",
                                                                           "overlap_n_upper", "overlap_n_lower")}
                             for k, v in mv["per_view"].items()}})
    return row, (X, X0, ctx)


def run(ids):
    lab, F = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    regions = fx.skin_regions(lab, F)
    fregions = detail_mod.feature_regions(lab, regions)
    base_id, extra_id = ids[0], ids[1]
    base_cid, base_views = load_session(base_id)
    extra_cid, extra_views = load_session(extra_id)
    union_views, _names = load_union(ids)
    with cio.RunDir(base_cid, "merge_captures", "tools/merge_captures.py") as run_:
        mv_base = merge_views.merge(base_views, fixture, lab)
        s = mv_base["scale"]
        lab_scaled = s * lab
        local = ablation.local_regions(lab_scaled, fixture, fregions)
        base_cloud = mv_base["cloud"]
        Xb, X0b, ctxb = fs.fit_skin(lab, F, mv_base, fixture, s, gap_ref=s * lab, verbose=False)
        base_seen = ctxb["face_region"] & np.isfinite(ctxb["near"])
        run_.metrics["expression"] = {pose: bc.compare(base_views, extra_views, pose) for pose in ("front", "left", "right")
                                      if pose in base_views and pose in extra_views}
        rows = {}
        rows["base alone"], _ = evaluate("base alone", mv_base, lab, F, fixture, base_cloud, base_seen, fregions, lab_scaled, s, local)
        mv_extra = merge_views.merge(extra_views, fixture, lab)
        rows["extra alone"], _ = evaluate("extra alone", mv_extra, lab, F, fixture, base_cloud, base_seen, fregions, lab_scaled, s, local)
        # the extra session fitted alone lives in its own frame (its own head pose): distances to the BASE scan mean nothing
        rows["extra alone"].update(rms_mm=None, scan_to_skin_median_mm=None, scan_to_skin_p95_mm=None,
                                   region_median_mm={}, nose_protrusion_mm=None,
                                   not_comparable="own frame: scan distances and nose height are not against the base scan")
        mv_u = merge_views.merge(union_views, fixture, lab)
        rows["union, ICP on the whole face"], _ = evaluate("union (whole-face ICP)", mv_u, lab, F, fixture, base_cloud, base_seen, fregions, lab_scaled, s, local)
        mv_u2 = merge_views.merge(union_views, fixture, lab, icp_above_mouth=True)
        rows["union, ICP above the mouth"], _ = evaluate("union (upper-face ICP)", mv_u2, lab, F, fixture, base_cloud, base_seen, fregions, lab_scaled, s, local)
        # front-view-only nose reference for the base, as the A5 diagnostic did
        rows["base alone"]["nose_height_reference_front_only_mm"] = nose_reference(merge_views.merge({"front": base_views["front"]}, fixture, lab))
        # held-out landmark error: same landmarks (the base front is the primary of every fit)
        region_of = {int(v): n for n, idx in fregions.items() for v in idx}
        for key, mv in (("base alone", mv_base), ("union, ICP above the mouth", mv_u2)):
            r = heldout._run(base_cid + "_" + key.replace(" ", "_").replace(",", ""), lab, F, fixture, mv, s, region_of, 5, 0, "default",
                             {"smooth_skin": fs.SMOOTH_SKIN_ITERS})
            rows[key]["held_out_median_mm"] = r["held_out"]["median_mm"]
            rows[key]["held_out_p90_mm"] = r["held_out"]["p90_mm"]
        run_.metrics["rows"] = rows
        print("{0:<30} {1:>6} {2:>7} {3:>6} {4:>6} {5:>9} {6:>9} {7:>10} {8:>8}".format(
            "", "RMS", "nose", "folds", "lump", "unseen", "jaw-att", "held-out", "nose ref"))
        for k, r in rows.items():
            print("{0:<30} {1:>6} {2:>7} {3:>6d} {4:>5.2f}x {5:>8.1%} {6:>9} {7:>10} {8:>8}".format(
                k, "n/a" if r["rms_mm"] is None else "%.2f" % r["rms_mm"],
                "n/a" if "nose" not in r["region_median_mm"] else "%.2f" % r["region_median_mm"]["nose"],
                r["folds"], r["curv_ratio_vs_lab"], r["unseen_skin_frac"],
                "n/a" if r["jaw_attachment_unseen"] is None else "{0:.0%}".format(r["jaw_attachment_unseen"]),
                "-" if "held_out_median_mm" not in r else "{0:.2f}".format(r["held_out_median_mm"]),
                "-" if r["nose_height_reference_mm"] is None else "{0:.1f}".format(r["nose_height_reference_mm"])))
        for k in ("union, ICP on the whole face", "union, ICP above the mouth"):
            for v, d in rows[k]["per_view"].items():
                if "overlap_offset_upper_mm" in d:
                    print("  {0:<30} {1:<9} icp rms {2} overlap {3}; overlap offset upper {4} lower {5} mm".format(
                        k, v, None if d.get("icp_rms_mm") is None else round(d["icp_rms_mm"], 2),
                        None if d.get("icp_overlap") is None else round(d["icp_overlap"], 2),
                        None if d["overlap_offset_upper_mm"] is None else round(d["overlap_offset_upper_mm"], 2),
                        None if d["overlap_offset_lower_mm"] is None else round(d["overlap_offset_lower_mm"], 2)))
        print("run:", run_.path)
        return run_.metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", default=list(DEFAULT_IDS))
    args = ap.parse_args(argv)
    run(args.ids)


if __name__ == "__main__":
    main()
