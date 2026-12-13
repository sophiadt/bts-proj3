"""Error heat map of a fitted skin against its scan, from fixed cameras (mayapy or any Python with numpy+scipy+matplotlib).

    $MP tools/heatmap.py <capture id>                          # the saved fit, template_export/subjects/<id>/
    $MP tools/heatmap.py <capture id> A.npz B.npz --labels lm_only detail
                                                               # e.g. runs/<id>/ablation/<run>/outputs/*.npz

One row per skin, three columns: front, three-quarter (turned 35 deg), profile. Seen through a perspective camera at the phone's
distance (350 mm), not orthographically: an orthographic view makes the same face look rounder and its
features shift. Every vertex is
coloured by its distance to the nearest scan point, blue 0 mm to red 5 mm; skin with no scan point
within 8 mm (unseen) is grey, so it cannot read as error. The cameras and light never change
between runs, so two heat maps (and tools/blink.py) compare directly.

Written to runs/<id>/heatmap/<run>/views/heatmap.png; metrics.json holds each skin's median and p95
distance over the seen skin.
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                               # noqa: E402
from matplotlib.colors import ListedColormap                     # noqa: E402
from matplotlib.cm import ScalarMappable                         # noqa: E402
import matplotlib                                                # noqa: E402
import matplotlib.pyplot as plt                                  # noqa: E402
from scipy.spatial import cKDTree                                # noqa: E402

import config                                                    # noqa: E402
import render_fit as rf                                          # noqa: E402
from core import io as cio                                       # noqa: E402

VMAX_MM = 5.0
UNSEEN_MM = 8.0
TURN_DEG = 35.0
CAMERA_MM = 350.0     # the phone's distance: a perspective camera, as the lens saw the face (tools/reproject.py)
VIEWS = (("front", 0.0, "front"), ("three-quarter", TURN_DEG, "front"), ("profile", 0.0, "side"))


def colormap():
    """Grey for index 0 (unseen), then blue -> red."""
    ramp = plt.get_cmap("jet")(np.linspace(0.08, 0.95, 252))
    return ListedColormap(np.vstack([np.tile([0.82, 0.83, 0.85, 1.0], (4, 1)), ramp]))


def vertex_error(X, cloud):
    """-> (distance to the nearest scan point (N,), seen mask). Unseen vertices are given 0 for drawing."""
    d = cKDTree(cloud).query(X)[0]
    seen = d <= UNSEEN_MM
    return np.where(seen, np.minimum(d, VMAX_MM), 0.0), seen, d


def render(path, skins, F, cloud, title):
    """skins: [(label, vertices)]. Saves the picture, -> per-skin stats."""
    cmap = colormap()
    fig, axes = plt.subplots(len(skins), len(VIEWS), figsize=(4.2 * len(VIEWS), 4.6 * len(skins)),
                             facecolor=rf.BG, squeeze=False)
    stats = {}
    for r, (label, X) in enumerate(skins):
        err, seen, d = vertex_error(X, cloud)
        stats[label] = {"median_mm": float(np.median(d[seen])), "p95_mm": float(np.percentile(d[seen], 95)),
                        "seen_frac": float(seen.mean()), "over_3mm_frac": float((d[seen] > 3.0).mean())}
        for c, (name, yaw, view) in enumerate(VIEWS):
            P = rf.yawed(X, yaw) if yaw else X
            rf.draw(axes[r, c], P, F, view, values=err, vmax=VMAX_MM, cmap=cmap, distance_mm=CAMERA_MM)
            if r == 0:
                axes[r, c].set_title(name, fontsize=12)
        axes[r, 0].text(0.0, 1.0, "{0}: median {1:.2f}, p95 {2:.2f} mm".format(
            label, stats[label]["median_mm"], stats[label]["p95_mm"]), transform=axes[r, 0].transAxes, fontsize=10, va="top")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    cax = fig.add_axes([0.3, 0.045, 0.4, 0.012])
    fig.colorbar(ScalarMappable(norm=matplotlib.colors.Normalize(0, VMAX_MM), cmap=cmap), cax=cax, orientation="horizontal",
                 label="distance from the skin vertex to the nearest scan point (mm); grey = not seen")
    fig.savefig(path, dpi=80, facecolor=rf.BG)
    plt.close(fig)
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture", help="capture id (the scan comes from template_export/subjects/<id>/skin_fit_output.npz)")
    ap.add_argument("skins", nargs="*", help=".npz files with 'vertices' (default: the saved fit)")
    ap.add_argument("--labels", nargs="*")
    args = ap.parse_args(argv)
    base = Path(config.template_export_dir()) / "subjects" / args.capture / "skin_fit_output.npz"
    with np.load(base) as z:
        cloud, F, X_saved = z["cloud"].astype(float), z["faces"].astype(np.int64), z["vertices"].astype(float)
    if args.skins:
        labels = args.labels or [Path(p).stem for p in args.skins]
        skins = []
        for p, lab in zip(args.skins, labels):
            with np.load(p) as z:
                skins.append((lab, z["vertices"].astype(float)))
    else:
        skins = [("saved fit", X_saved)]
    with cio.RunDir(args.capture, "heatmap", "tools/heatmap.py") as run:
        stats = render(run.path / "views" / "heatmap.png", skins, F, cloud, "Fit error against the scan: " + args.capture)
        run.metrics.update({"capture": args.capture, "vmax_mm": VMAX_MM, "unseen_mm": UNSEEN_MM, "skins": stats})
        for k, v in stats.items():
            print("{0:<12} median {1:.2f}  p95 {2:.2f} mm, seen {3:.0%}, over 3 mm {4:.1%}".format(
                k, v["median_mm"], v["p95_mm"], v["seen_frac"], v["over_3mm_frac"]))
        print("picture:", run.path / "views" / "heatmap.png")


if __name__ == "__main__":
    main()
