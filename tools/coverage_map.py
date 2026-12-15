"""Which skin has no capture reached? (mayapy or any Python with numpy, scipy, matplotlib)

    $MP tools/coverage_map.py ID [EXTRA_ID ...]      # one capture, or the union of several sessions of one subject

Colours every skin vertex seen / partly tethered / unseen (the fit's own tether ramp, `ctx["unseen_ramp"]`, as
tools/anchor_coverage.py uses it) from fixed perspective cameras (350 mm, as the phone sat): front, three-quarter,
profile, and an under-jaw camera (the head tilted back so the underside of the jaw faces the viewer). The anchors of
the bone and fat bodies that attach to the skin (ziva_attachment_weights.json, weight > 0.5) are drawn as dots, so the
red patches can be read against the attachments that depend on them. Coverage is an angle problem, not a distance
one: the under-jaw is missing because that surface faces down, so this says where to aim the next pose.

Several ids are merged as in tools/merge_captures.py (the first session's front is the primary). Writes
runs/<first id>/coverage_map/<run>/: views/coverage.png and metrics.json (the seen / band / unseen shares, and the
unseen share at the skin-to-jaw attachments and the two worst fat pieces).
"""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                               # noqa: E402

import anchor_coverage as ac                                     # noqa: E402
import merge_captures as mc                                      # noqa: E402
import render_fit as rf                                          # noqa: E402
from core import io as cio                                       # noqa: E402
from pipeline import capture as cap                              # noqa: E402
from pipeline import fit_subject as fs                           # noqa: E402
from pipeline import fixture as fx                               # noqa: E402
from pipeline import merge_views, mouth                          # noqa: E402

CAMERA_MM = 350.0
UNDER_JAW_PITCH_DEG = 55.0


def pitched(P, deg):
    """P turned about the horizontal axis through its centre: positive tips the face up, so the jaw's underside
    turns toward a viewer in front."""
    a = np.radians(deg)
    c = P.mean(axis=0)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return (P - c) @ R.T + c


def run(ids):
    lab, F = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    views, _names = mc.load_union(ids)
    mv = merge_views.merge(views, fixture, lab, icp_above_mouth=len(ids) > 1)
    s = mv["scale"]
    base_cid = cap.capture_id(cap.resolve_capture(ids[0]))
    with cio.RunDir(base_cid, "coverage_map", "tools/coverage_map.py") as run_:
        X, X0, ctx = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=s * lab, verbose=False)
        m, st, anchors, per, by_class, allv = ac.analyse(X, X0, ctx)
        run_.metrics.update(dict(m, captures=list(ids), views=mv["view_names"]))
        with open(ac.WEIGHTS, encoding="utf-8") as fh:
            _ = json.load(fh)
        dots = {}
        for body, lists in anchors.items():
            if ac.body_class(body) in ("bone", "fat"):
                for v, w in lists:
                    dots.setdefault(ac.body_class(body), []).append(v[w > 0.5])
        dots = {k: np.unique(np.concatenate(v)) for k, v in dots.items() if v}
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        cmap = ListedColormap([[0.80, 0.86, 0.93, 1.0], [0.98, 0.84, 0.55, 1.0], [0.92, 0.55, 0.50, 1.0]])
        panels = (("front", X, "front"), ("three-quarter", rf.yawed(X, 35.0), "front"), ("profile", X, "side"),
                  ("under the jaw", pitched(X, UNDER_JAW_PITCH_DEG), "front"))
        fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 5.6), facecolor=rf.BG)
        for ax, (title, P, view) in zip(axes, panels):
            rf.draw(ax, P, F, view, values=st.astype(float) / 2.0, vmax=1.0, cmap=cmap, distance_mm=CAMERA_MM)
            xy, _d = rf.project(P, view, CAMERA_MM)
            for cls, colour in (("bone", "#16202b"), ("fat", "#1d5fa8")):
                if cls in dots:
                    ax.scatter(xy[dots[cls], 0], xy[dots[cls], 1], s=1.4, c=colour, zorder=5, label="{0} anchors (weight > 0.5)".format(cls))
            ax.set_title(title, fontsize=11)
        axes[0].legend(loc="lower left", fontsize=7, frameon=False, markerscale=5)
        fig.suptitle("{0}: skin the scan saw (blue), partly tethered (amber), unseen (red){1}".format(
            " + ".join(i[-14:] for i in ids), "; " + "union of {0} sessions".format(len(ids)) if len(ids) > 1 else ""), fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(run_.path / "views" / "coverage.png", dpi=80, facecolor=rf.BG)
        plt.close(fig)
        jaw = per.get("middleres_Jaw", {})
        print("skin: seen {0:.1%}, partly tethered {1:.1%}, unseen {2:.1%}; skin-to-jaw attachments unseen {3}; polySurface5 {4}, polySurface6 {5}".format(
            m["skin_status_frac"]["seen"], m["skin_status_frac"]["band"], m["skin_status_frac"]["unseen"],
            None if not jaw else "{0:.0%}".format(jaw["unseen_weighted_frac"]),
            "{0:.0%}".format(per["polySurface5"]["unseen_weighted_frac"]), "{0:.0%}".format(per["polySurface6"]["unseen_weighted_frac"])))
        print("figure:", run_.path / "views" / "coverage.png")
        return run_.metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="+")
    args = ap.parse_args(argv)
    run(args.ids)


if __name__ == "__main__":
    main()
