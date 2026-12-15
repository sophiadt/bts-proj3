"""What each stage of the skin fit does, side by side. (mayapy or any Python with numpy, scipy, matplotlib, Pillow)

    $MP tools/stage_sheet.py <capture id> [--out DIR]

One smooth-shaded render per stage, same perspective camera (350 mm) and light, each labelled with its lumpiness
(robust curvature spread, x the lab skin at the same size) and nose distance to the scan:

  start head            the lab skin scaled and rotated to the person, nothing else
  landmarks only        the 270 landmarks and the eye and mouth openings, no scan term
  + dense scan          the scan term on (k=32, no detail pass)
  + detail pass         the old default (k=32, no smoothing)
  + scan denoise k=16
  + Taubin 40           the pipeline default

Two rows, a camera-axis light and a raking light (raking shows lumps best). Taken from the latest tools/ablation.py
run that holds each row (run it first). Also writes a blink GIF of Taubin 0 against Taubin 40 (rows `denoise16` and
`default`) from the same camera, which makes a change this subtle visible.

Written to runs/<id>/stage_sheet/<run>/: views/stage_sheet.png, views/blink_taubin.gif, metrics.json.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                               # noqa: E402

import config                                                    # noqa: E402
import blink                                                     # noqa: E402
import render_fit as rf                                          # noqa: E402
from core import io as cio                                       # noqa: E402
from pipeline import detail as detail_mod                        # noqa: E402
from pipeline import fixture as fx                               # noqa: E402
from pipeline import mouth, smoothness                           # noqa: E402

STAGES = (("lm_only", "landmarks only"), ("dense", "+ dense scan"), ("detail", "+ detail pass (k=32)"),
          ("denoise16", "+ scan denoise k=16"), ("default", "+ Taubin 40 (default)"))
CAMERA_MM = 350.0
LIGHTS = {"camera light": (-0.3, 0.4, -1.0), "raking light": (-0.9, -0.1, -0.5)}


def latest(capture, row):
    """(metrics row, vertices npz path) from the newest ablation run holding `row`."""
    root = Path(config.RUNS_DIR) / capture / "ablation"
    for f in sorted(glob.glob(str(root / "*" / "metrics.json")), reverse=True):
        m = json.load(open(f, encoding="utf-8"))
        m = m.get("metrics", m)
        r = m.get("rows", {}).get(row)
        npz = Path(f).parent / "outputs" / (row + ".npz")
        if r and "error" not in r and npz.exists():
            return r, npz, m
    return None, None, None


def run(capture, out_dir=None):
    lab, F = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    fregions = detail_mod.feature_regions(lab, fx.skin_regions(lab, F))
    with np.load(Path(config.template_export_dir()) / "subjects" / capture / "skin_fit_output.npz") as z:
        cloud = z["cloud"].astype(np.float64)
    stages, meta = [], {}
    for row, label in STAGES:
        r, npz, m = latest(capture, row)
        if r is None:
            raise SystemExit("no ablation run holds row {0!r} for {1}; run tools/ablation.py first".format(row, capture))
        with np.load(npz) as z:
            X = z["vertices"].astype(np.float64)
        stages.append((label, X, r["curv_ratio_vs_lab"], r["region_median_mm"]["nose"]))
        s = m["scale"]
        meta[row] = str(npz.parent.parent.name)
    X0 = s * lab
    nose0 = detail_mod.feature_metric(X0, F, cloud, fregions)["nose"]["median_mm"]
    stages.insert(0, ("start head (lab skin at this size)", X0, 1.0, nose0))
    with cio.RunDir(capture, "stage_sheet", "tools/stage_sheet.py") as run_:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(LIGHTS), len(stages), figsize=(2.6 * len(stages), 3.9 * len(LIGHTS)), facecolor=rf.BG, squeeze=False)
        for r_, (ln, light) in enumerate(LIGHTS.items()):
            for c, (label, X, lump, nose) in enumerate(stages):
                rf.draw(axes[r_, c], X, F, "front", distance_mm=CAMERA_MM, light=light)
                if r_ == 0:
                    axes[r_, c].set_title("{0}\nlumpiness {1:.2f}x, nose {2:.2f} mm".format(label, lump, nose), fontsize=8)
            axes[r_, 0].text(-0.02, 0.5, ln, transform=axes[r_, 0].transAxes, rotation=90, ha="right", va="center", fontsize=9)
        fig.suptitle("{0}: the skin fit, stage by stage (smooth shading, perspective camera at {1:g} mm, x = lumpiness against the lab skin)".format(
            capture, CAMERA_MM), fontsize=10)
        fig.tight_layout(rect=(0.02, 0, 1, 0.95))
        fig.savefig(run_.path / "views" / "stage_sheet.png", dpi=80, facecolor=rf.BG)
        plt.close(fig)
        # blink: Taubin 0 vs 40, same camera, raking light, same crop
        frames = {}
        for row in ("denoise16", "default"):
            _r, npz, _m = latest(capture, row)
            with np.load(npz) as z:
                Xb = z["vertices"].astype(np.float64)
            fig, ax = plt.subplots(figsize=(4.6, 6.0), facecolor=rf.BG)
            rf.draw(ax, Xb, F, "front", distance_mm=CAMERA_MM, light=LIGHTS["raking light"])
            ax.set_xlim(*ax.get_xlim())
            fig.tight_layout(pad=0.1)
            p = run_.path / "views" / "blink_{0}.png".format(row)
            fig.savefig(p, dpi=90, facecolor=rf.BG)
            plt.close(fig)
            frames[row] = p
        blink.blink(frames["denoise16"], frames["default"], run_.path / "views" / "blink_taubin.gif", ms=900, labels=("Taubin 0", "Taubin 40"))
        run_.metrics.update({"capture": capture, "camera_mm": CAMERA_MM, "ablation_runs": meta,
                             "stages": [{"label": l, "lumpiness_vs_lab": float(lu), "nose_to_scan_mm": float(n)} for l, _x, lu, n in stages]})
        for l, _x, lu, n in stages:
            print("{0:<38} lumpiness {1:.2f}x, nose {2:.2f} mm".format(l, lu, n))
        print("sheet:", run_.path / "views" / "stage_sheet.png")
        return run_.path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture")
    args = ap.parse_args(argv)
    run(args.capture)


if __name__ == "__main__":
    main()
