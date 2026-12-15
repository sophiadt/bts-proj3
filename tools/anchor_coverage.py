"""Which muscle anchors sit on skin the scan never saw? (mayapy or any Python with numpy, scipy, matplotlib)

    $MP tools/anchor_coverage.py <capture id>

The held-out landmark check (tools/heldout.py) measures feature position on SEEN skin: about 2 mm. A skin
vertex the scan never reached is tethered to the start shape, so an anchor there is not personalized at all:
its error is the whole template-versus-subject difference. This asks, for every Ziva attachment that has a
skin side (ziva_attachment_weights.json, every vertex with weight > 0, not the > 0.5 cut the probe uses),
how much of each muscle's anchor sits on seen, partly tethered and unseen skin.

Skin status, as fit_skin defines it (ctx["unseen_ramp"]): the ramp is 0 within UNSEEN_MM (8 mm) of a scan point
and rises to 1 at twice that. seen: ramp 0. band: 0 < ramp <= 0.5 (the fit's unseen stiffness and tether
start). unseen: ramp > 0.5 (what the report counts as unseen_skin_frac). Fractions are given by vertex count
and weighted by attachment weight. For the unseen share the expected error is the start head's landmark
distance (the template against this subject, from tools/heldout.py), and the table reports how far those
vertices moved from the similarity-only start.

Writes runs/<id>/anchor_coverage/<run>/: metrics.json, views/anchor_coverage.png.
"""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                               # noqa: E402

import config                                                    # noqa: E402
from core import io as cio                                       # noqa: E402
from pipeline import capture as cap                              # noqa: E402
from pipeline import fit_subject as fs                           # noqa: E402
from pipeline import fixture as fx                               # noqa: E402
from pipeline import merge_views, mouth                          # noqa: E402

WEIGHTS = Path(config.REPO_ROOT) / "ziva_attachment_weights.json"
SKIN = fx.SKIN
BAND_MAX = 0.5


def short(name):
    return name.split("|")[-1]


def anchors_on_skin(attachments, skin=SKIN):
    """-> {other body: [(vertex indices, weights)]} for every attachment with a skin side. The map keys are
    the mesh positions in the attachment's `meshes` list."""
    out = {}
    for _name, a in attachments.items():
        ms = [short(m) for m in a["meshes"]]
        for side, m in a["maps"].items():
            side = int(side)
            if side < len(ms) and ms[side] == skin and len(ms) > 1:
                other = ms[1 - side]
                out.setdefault(other, []).append((np.asarray(m["vertex"], dtype=int), np.asarray(m["weight"], dtype=float)))
    return out


def body_class(name):
    """muscle, fat (the polySurface pieces) or bone (skull, jaw, the legacy head bone)."""
    if name.startswith("polySurface"):
        return "fat"
    if name in ("middleres_skull", "middleres_Jaw") or "bone" in name:
        return "bone"
    return "muscle"


def status(ramp):
    """0 seen, 1 band (partly tethered), 2 unseen (tethered): per skin vertex."""
    s = np.zeros(len(ramp), dtype=int)
    s[ramp > 0] = 1
    s[ramp > BAND_MAX] = 2
    return s


def coverage(anchor_lists, st):
    """Fractions of a body's anchor on each status, by vertex and weighted by attachment weight. Every
    (attachment, vertex) pair with weight > 0 counts once; weights are summed per status."""
    v = np.concatenate([a[0] for a in anchor_lists])
    w = np.concatenate([a[1] for a in anchor_lists])
    keep = w > 0
    v, w = v[keep], w[keep]
    out = {"n": int(len(v)), "weight_sum": float(w.sum())}
    for k, label in enumerate(("seen", "band", "unseen")):
        sel = st[v] == k
        out[label + "_frac"] = float(sel.mean()) if len(v) else None
        out[label + "_weighted_frac"] = float(w[sel].sum() / w.sum()) if w.sum() > 0 else None
    strong = w > 0.5
    out["strong_n"] = int(strong.sum())
    out["strong_unseen_frac"] = float((st[v[strong]] == 2).mean()) if strong.any() else None
    return out


def analyse(X, X0, ctx):
    """Anchor coverage of one fit: -> (metrics dict, status per skin vertex, anchors by body, per body, by class, all)."""
    st = status(ctx["unseen_ramp"])
    with open(WEIGHTS, encoding="utf-8") as fh:
        attachments = json.load(fh)
    anchors = anchors_on_skin(attachments)
    per = {body: coverage(lists, st) for body, lists in anchors.items()}
    allv = coverage([a for lists in anchors.values() for a in lists], st)
    by_class = {}
    for cls in ("muscle", "fat", "bone"):
        lists = [a for body, ls in anchors.items() if body_class(body) == cls for a in ls]
        if lists:
            by_class[cls] = coverage(lists, st)
    moved = np.linalg.norm(X - X0, axis=1)
    unseen_anchor = np.unique(np.concatenate([a[0][a[1] > 0] for lists in anchors.values() for a in lists]))
    unseen_anchor = unseen_anchor[st[unseen_anchor] == 2]
    m = {"skin_vertices": int(len(st)),
         "skin_status_frac": {"seen": float((st == 0).mean()), "band": float((st == 1).mean()), "unseen": float((st == 2).mean())},
         "all_anchors": allv, "by_class": by_class, "by_body": per,
         "unseen_anchor_vertices": int(len(unseen_anchor)),
         "unseen_anchor_moved_from_start_mm": {
             "median": float(np.median(moved[unseen_anchor])) if len(unseen_anchor) else None,
             "max": float(moved[unseen_anchor].max()) if len(unseen_anchor) else None},
         "note": "expected error on unseen anchors = the start head's landmark distance (tools/heldout.py, ~5.4 mm median)"}
    return m, st, anchors, per, by_class, allv


def run(capture_arg):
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
    with cio.RunDir(cid, "anchor_coverage", "tools/anchor_coverage.py") as run_:
        X, X0, ctx = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=s * lab, verbose=False)
        m, st, anchors, per, by_class, allv = analyse(X, X0, ctx)
        run_.metrics.update(dict(m, capture=cid, scale=float(s)))
        for cls, c in by_class.items():
            print("  {0:<7} anchors ({1} vertices): seen {2:.0%}, band {3:.0%}, unseen {4:.0%} (weighted)".format(
                cls, c["n"], c["seen_weighted_frac"], c["band_weighted_frac"], c["unseen_weighted_frac"]))
        order = sorted(per, key=lambda b: -(per[b]["unseen_weighted_frac"] or 0))
        print("{0}: skin seen {1:.0%}, band {2:.0%}, unseen {3:.0%}; all anchors (weighted): seen {4:.0%}, band {5:.0%}, unseen {6:.0%}".format(
            cid, (st == 0).mean(), (st == 1).mean(), (st == 2).mean(), allv["seen_weighted_frac"], allv["band_weighted_frac"], allv["unseen_weighted_frac"]))
        print("  {0:<38} {1:>6} {2:>7} {3:>7} {4:>7} {5:>8}".format("body", "n", "seen", "band", "unseen", "strong>0.5 unseen"))
        for b in order:
            c = per[b]
            print("  {0:<38} {1:>6} {2:>6.0%} {3:>7.0%} {4:>7.0%} {5:>8}".format(
                b, c["n"], c["seen_weighted_frac"], c["band_weighted_frac"], c["unseen_weighted_frac"],
                "-" if c["strong_unseen_frac"] is None else "{0:.0%}".format(c["strong_unseen_frac"])))
        am = run_.metrics["unseen_anchor_moved_from_start_mm"]
        print("  unseen anchor vertices: {0}; moved from the similarity-only start: median {1}, max {2} mm".format(
            run_.metrics["unseen_anchor_vertices"], None if am["median"] is None else round(am["median"], 2),
            None if am["max"] is None else round(am["max"], 2)))
        figure(run_.path / "views" / "anchor_coverage.png", X, F, st, anchors)
        print("figure:", run_.path / "views" / "anchor_coverage.png")
        return run_.metrics


def figure(path, X, F, st, anchors):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import render_fit as rf
    cmap = ListedColormap([[0.80, 0.86, 0.93, 1.0], [0.98, 0.84, 0.55, 1.0], [0.92, 0.55, 0.50, 1.0]])
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), facecolor=rf.BG)
    for ax, view in zip(axes, ("front", "side")):
        rf.draw(ax, X, F, view, values=st.astype(float) / 2.0, vmax=1.0, cmap=cmap, distance_mm=350.0)
        xy, _ = rf.project(X, view, 350.0)
        for body, colour, label in (("middleres_Frontalis", "#16202b", "Frontalis anchor"),
                                    ("middleres_OrbicularisOris", "#1d5fa8", "Orbicularis oris anchor")):
            v = np.unique(np.concatenate([a[0][a[1] > 0] for a in anchors.get(body, [])])) if body in anchors else []
            if len(v):
                ax.scatter(xy[v, 0], xy[v, 1], s=2.0, c=colour, label=label if view == "front" else None, zorder=5)
    axes[0].legend(loc="lower left", fontsize=8, frameon=False, markerscale=4)
    fig.suptitle("Skin the scan saw (blue), partly tethered (amber), unseen and tethered to the start shape (red); anchor vertices as dots", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=85, facecolor=rf.BG)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture")
    args = ap.parse_args(argv)
    run(args.capture)


if __name__ == "__main__":
    main()
