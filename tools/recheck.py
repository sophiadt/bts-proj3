"""A new capture (or another view) arrives: fit it, say what it covers, and say what changed against an earlier fit. (mayapy)

    $MP tools/recheck.py --captures ID[:pose,pose] [ID[:pose,...] ...] [--against RUN_DIR] [--no-heldout]
    $MP tools/recheck.py --withheld BASE_ID [EXTRA_ID]      # the withheld-view test: add views one step at a time, diff each step

`--captures` is a union of sessions as tools/merge_captures.py builds it (the first session's front is the primary; a view of the
same name from a later session is prefixed with its capture id), then the pipeline's default skin fit, then, per region, over
SEEN skin only: lumpiness against the lab skin, scan-to-skin median, folds, each with its coverage and status
(pipeline/region_metrics.py: below REGION_COVERAGE_FLOOR of a region seen, the value is `insufficient`, never a bare number),
plus the unseen share of the skin and of the bone, fat and muscle anchors, and the held-out landmark error.

It writes runs/<first id>/recheck/<run>/outputs/fit.npz (vertices, faces, seen) and metrics.json. With `--against RUN_DIR` (an earlier
recheck run) it also writes diff.json and prints what moved, region by region:
  * coverage before -> after, and whether the status changed (a region can cross the floor: that is the news);
  * lumpiness on the skin BOTH fits saw (the like-for-like number: adding a view that reveals new skin does not make the old
    skin look better or worse by changing what is averaged) and on each fit's own seen skin;
  * the unseen shares and the held-out error.

The withheld-view test is the same path run on views taken away: base:front, base:front,left, base (all its views), and the union
with a second session, each step diffed against the last. It checks what must hold whatever the data: a region's coverage does not
fall when a view is added (within COVERAGE_TOLERANCE, the fit's own tether ramp moves a little), `status` is exactly
`coverage >= floor`, and a like-for-like lumpiness that moves by more than INTERSECTION_FLAG is reported (a flag, not yet a pass/fail:
there is no distribution of these changes to set a threshold from).
"""
import argparse
import sys
from pathlib import Path

for _p in (Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np                                               # noqa: E402

import anchor_coverage as ac                                     # noqa: E402
import merge_captures as mc                                      # noqa: E402
import regional_gain as rg                                       # noqa: E402
from core import io as cio                                       # noqa: E402
from pipeline import capture as cap                              # noqa: E402
from pipeline import detail as detail_mod                        # noqa: E402
from pipeline import fit_subject as fs                           # noqa: E402
from pipeline import fixture as fx                               # noqa: E402
from pipeline import merge_views, mouth                          # noqa: E402
from pipeline import region_metrics as rm                        # noqa: E402

COVERAGE_TOLERANCE = 0.02       # a region's coverage may fall by this much when a view is added (the tether ramp is refitted)
INTERSECTION_FLAG = 0.10        # a like-for-like lumpiness change above this share is reported


def diff(a, b, lab, F, fregions):
    """What changed between two recheck runs. `a`, `b`: {"X", "seen", "scale", "metrics": {...}}. -> dict, JSON-ready."""
    cmp_ = rm.compare(a["X"], a["seen"], a["scale"] * lab, b["X"], b["seen"], b["scale"] * lab, F, fregions)
    regions = {}
    for name, c in cmp_.items():
        fa, fb = c["full"]["a"], c["full"]["b"]
        regions[name] = {"coverage": [fa["coverage"], fb["coverage"]], "status": [fa["status"], fb["status"]],
                         "status_change": c["status_change"], "coverage_fell": bool(fb["coverage"] < fa["coverage"] - COVERAGE_TOLERANCE),
                         "lumpiness_intersection": {"a": c["intersection"]["a"], "b": c["intersection"]["b"], "rel": c["intersection"]["rel"],
                                                    "coverage": c["intersection"]["coverage"], "status": c["intersection"]["status"]},
                         "lumpiness_full": [fa["value"], fb["value"]],
                         "flag_intersection_moved": bool(c["intersection"]["rel"] is not None and abs(c["intersection"]["rel"]) > INTERSECTION_FLAG)}
    ma, mb = a["metrics"], b["metrics"]
    return {"regions": regions,
            "unseen_skin_frac": [ma.get("unseen_skin_frac"), mb.get("unseen_skin_frac")],
            "held_out_median_mm": [(ma.get("held_out") or {}).get("median_mm"), (mb.get("held_out") or {}).get("median_mm")],
            "status_changed": sorted(k for k, v in regions.items() if v["status_change"]),
            "coverage_fell": sorted(k for k, v in regions.items() if v["coverage_fell"])}


def check_invariants(metrics_regions, d=None):
    """The properties that must hold whatever the data. -> list of problems (empty = all hold).
    `metrics_regions`: {region: {"lumpiness_vs_lab": entry, ...}} of one run; `d`: diff against the previous step, if any."""
    bad = []
    for name, r in metrics_regions.items():
        for key, e in r.items():
            if e["status"] != ("ok" if e["coverage"] >= rm.REGION_COVERAGE_FLOOR else "insufficient"):
                bad.append("{0} {1}: status {2} at {3:.0%} coverage".format(name, key, e["status"], e["coverage"]))
    if d:
        for name in d["coverage_fell"]:
            bad.append("{0}: coverage fell {1:.0%} -> {2:.0%} when a view was added".format(name, *d["regions"][name]["coverage"]))
        listed = sorted(k for k, v in d["regions"].items() if v["status"][0] != v["status"][1])
        if listed != d["status_changed"]:
            bad.append("status_changed lists {0} but the statuses that differ are {1}".format(d["status_changed"], listed))
    return bad


def fit_union(specs, do_heldout=True):
    """-> (result dict for diff/saving, views used)."""
    lab, F = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    fregions = detail_mod.feature_regions(lab, fx.skin_regions(lab, F))
    views, names = mc.load_union(specs)
    mv = merge_views.merge(views, fixture, lab, icp_above_mouth=len(specs) > 1)
    s = mv["scale"]
    X, X0, ctx = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=s * lab, verbose=False)
    seen = rm.seen_mask(ctx)
    m, _st, _anchors, _per, by_class, _allv = ac.analyse(X, X0, ctx)
    metrics = {"specs": list(specs), "views": mv["view_names"], "scale": float(s), "cloud_points": int(len(mv["cloud"])),
               "regions": rm.table(X, X0, F, s * lab, fregions, seen, mv["cloud"]),
               "unseen_skin_frac": m["skin_status_frac"]["unseen"], "seen_skin_frac": m["skin_status_frac"]["seen"],
               "anchor_unseen_by_class": {k: v["unseen_weighted_frac"] for k, v in by_class.items()},
               "region_coverage_floor": rm.REGION_COVERAGE_FLOOR}
    if do_heldout:
        metrics["held_out"] = rg.held_out_global(lab, F, fixture, mv, s)
    return {"X": X, "seen": seen, "scale": float(s), "metrics": metrics, "F": F, "lab": lab, "fregions": fregions}


def load_run(path):
    import json
    path = Path(path)
    z = np.load(path / "outputs" / "fit.npz")
    m = json.load(open(path / "metrics.json", encoding="utf-8"))["metrics"]
    return {"X": z["vertices"], "seen": z["seen"], "scale": float(m["scale"]), "metrics": m}


def print_fit(label, res):
    m = res["metrics"]
    print("\n== {0}: views {1}, unseen skin {2:.1%}{3}".format(label, m["views"], m["unseen_skin_frac"],
          "" if "held_out" not in m else ", held-out median {0:.2f} mm".format(m["held_out"]["median_mm"])))
    for name, r in m["regions"].items():
        print("  {0:<9} lumpiness {1:<34} scan-to-skin {2:<36} folds {3}".format(
            name, rm.fmt(r["lumpiness_vs_lab"], "x"), rm.fmt(r["scan_to_skin_median_mm"], " mm"), rm.fmt(r["folds"])))


def print_diff(d, a_label, b_label):
    print("\n-- {0} -> {1}".format(a_label, b_label))
    for name, r in d["regions"].items():
        li = r["lumpiness_intersection"]
        print("  {0:<9} coverage {1:>4.0%} -> {2:>4.0%} ({3} -> {4}){5}; lumpiness on the skin both saw {6} -> {7}{8}{9}".format(
            name, r["coverage"][0], r["coverage"][1], r["status"][0], r["status"][1], "  STATUS CHANGED" if r["status_change"] else "",
            "n/a" if li["a"] is None else "%.2fx" % li["a"], "n/a" if li["b"] is None else "%.2fx" % li["b"],
            "" if li["rel"] is None else " (%+.0f%%)" % (100 * li["rel"]), "  MOVED >10%" if r["flag_intersection_moved"] else ""))
    print("  unseen skin {0:.1%} -> {1:.1%}".format(*d["unseen_skin_frac"]) if None not in d["unseen_skin_frac"] else "")
    if None not in d["held_out_median_mm"]:
        print("  held-out median {0:.2f} -> {1:.2f} mm".format(*d["held_out_median_mm"]))


def save(run_, res):
    np.savez_compressed(run_.path / "outputs" / "fit.npz", vertices=res["X"].astype(np.float32), faces=res["F"], seen=res["seen"])
    run_.metrics.update(res["metrics"])


def run(specs, against=None, do_heldout=True, label=None):
    base_cid = cap.capture_id(cap.resolve_capture(mc.parse_spec(specs[0])[0]))
    with cio.RunDir(base_cid, "recheck", "tools/recheck.py") as run_:
        res = fit_union(specs, do_heldout)
        save(run_, res)
        run_.metrics["label"] = label or " + ".join(specs)
        print_fit(run_.metrics["label"], res)
        d = None
        if against:
            prev = load_run(against)
            d = diff(prev, res, res["lab"], res["F"], res["fregions"])
            run_.metrics["against"] = str(against)
            run_.metrics["diff"] = d
            cio.write_json_atomic(run_.path / "diff.json", d)
            print_diff(d, Path(against).name, run_.path.name)
        else:
            print("\n(no --against: this run is the baseline for later rechecks)")
        run_.metrics["invariants_broken"] = check_invariants(res["metrics"]["regions"], d)
        for line in run_.metrics["invariants_broken"]:
            print("  INVARIANT BROKEN:", line)
        print("run:", run_.path)
        return run_.path, run_.metrics


def withheld(base, extra=None, do_heldout=True):
    """base:front -> base:front,left -> base (all views) [-> base + extra], each diffed against the last."""
    ident = mc.parse_spec(base)[0]
    poses = sorted(cap.load_capture(cap.resolve_capture(ident)))
    order = [p for p in ("front", "left", "right") if p in poses] + [p for p in poses if p not in ("front", "left", "right")]
    steps = [["{0}:{1}".format(ident, ",".join(order[:k]))] for k in range(1, len(order) + 1)]
    if extra:
        steps.append([ident, extra])
    prev, report = None, []
    for specs in steps:
        path, metrics = run(specs, against=prev, do_heldout=do_heldout)
        report.append({"specs": specs, "run": str(path), "invariants_broken": metrics["invariants_broken"],
                       "status_changed": (metrics.get("diff") or {}).get("status_changed"),
                       "coverage_fell": (metrics.get("diff") or {}).get("coverage_fell")})
        prev = path
    print("\n== withheld-view test")
    for r in report:
        print("  {0:<60} invariants {1}; status changed {2}; coverage fell {3}".format(
            " + ".join(r["specs"]), "hold" if not r["invariants_broken"] else r["invariants_broken"], r["status_changed"], r["coverage_fell"]))
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--captures", nargs="+", help="ID[:pose,pose] ...: the sessions to merge and fit")
    ap.add_argument("--against", default=None, help="an earlier recheck run folder to diff against")
    ap.add_argument("--no-heldout", action="store_true")
    ap.add_argument("--withheld", nargs="+", metavar="ID", help="BASE_ID [EXTRA_ID]: the withheld-view test")
    args = ap.parse_args(argv)
    if args.withheld:
        withheld(args.withheld[0], args.withheld[1] if len(args.withheld) > 1 else None, not args.no_heldout)
    elif args.captures:
        run(args.captures, args.against, not args.no_heldout)
    else:
        ap.error("give --captures or --withheld")


if __name__ == "__main__":
    main()
