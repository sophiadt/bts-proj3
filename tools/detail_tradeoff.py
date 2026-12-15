"""The detail pass strength as a curve: what it buys and what it costs. (numpy + matplotlib)

    $MP tools/detail_tradeoff.py [OUT.png]

Reads the latest runs/<capture>/ablation/*/metrics.json rows `default+gain0`, `+gain0.4`, `default` (gain 0.8),
`+gain1.0`, `+gain1.2` for both captures, and the width sweeps' (runs/synthetic_bumps/width_sweep) recovery of 8 and
16 mm-wide bumps at 1 mm noise for the same settings. Panel 1: nose distance to the scan against lumpiness (global
and forehead). Panel 2: bump recovery against lumpiness. The point labelled 0.8 is the pipeline default.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAPTURES = ("s01_20261110T212937Z_burst", "s01_20261030T170049Z_guided")
GAINS = (("default+gain0", 0.0), ("default+gain0.4", 0.4), ("default", 0.8), ("default+gain1.0", 1.0), ("default+gain1.2", 1.2))


def _load(path):
    m = json.load(open(path, encoding="utf-8"))
    return m.get("metrics", m)


def latest_row(capture, name):
    for f in sorted(glob.glob(str(ROOT / "runs" / capture / "ablation" / "*" / "metrics.json")), reverse=True):
        rows = _load(f).get("rows", {})
        if name in rows and "error" not in rows[name]:
            return rows[name], Path(f).parent.name
    return None, None


def latest_sweep(setting):
    for f in sorted(glob.glob(str(ROOT / "runs" / "synthetic_bumps" / "width_sweep" / "*" / "metrics.json")), reverse=True):
        res = _load(f).get("results", {})
        if setting in res and "1.0" in res[setting]:
            return res[setting]["1.0"]["recovered"], Path(f).parent.name
    return None, None


def collect():
    out = {"ablation": {}, "sweep": {}, "sources": {}}
    for cap in CAPTURES:
        out["ablation"][cap] = {}
        for name, g in GAINS:
            row, run = latest_row(cap, name)
            out["ablation"][cap][g] = row
            out["sources"]["{0}:{1}".format(cap, name)] = run
    for name, g in GAINS:
        rec, run = latest_sweep(name)
        out["sweep"][g] = rec
        out["sources"]["sweep:" + name] = run
    return out


def figure(path, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    ax = axes[0]
    for cap, col in zip(CAPTURES, ("#1d5fa8", "#b5651d")):
        gs = [g for _n, g in GAINS if data["ablation"][cap].get(g)]
        x = [data["ablation"][cap][g]["curv_ratio_vs_lab"] for g in gs]
        y = [data["ablation"][cap][g]["region_median_mm"]["nose"] for g in gs]
        ax.plot(x, y, marker="o", color=col, label="{0} (nose)".format("burst" if "burst" in cap else "guided"))
        for g, xi, yi in zip(gs, x, y):
            ax.annotate("%g" % g, (xi, yi), textcoords="offset points", xytext=(5, 4), fontsize=8, color=col, fontweight="bold" if g == 0.8 else "normal")
    for cap, col in zip(CAPTURES, ("#1d5fa8", "#b5651d")):                      # Taubin 40: free gain, a short arrow to the left
        a, _ = latest_row(cap, "denoise16")
        b, _ = latest_row(cap, "default")
        if a and b:
            ax.annotate("", xy=(b["curv_ratio_vs_lab"], b["region_median_mm"]["nose"]), xytext=(a["curv_ratio_vs_lab"], a["region_median_mm"]["nose"]),
                        arrowprops=dict(arrowstyle="->", color=col, lw=1.4, linestyle="--"))
            ax.text(0.5 * (a["curv_ratio_vs_lab"] + b["curv_ratio_vs_lab"]), a["region_median_mm"]["nose"] - 0.025, "Taubin 40 (0.8)", fontsize=7, color=col, ha="center")
    ax.set_xlabel("lumpiness of the whole skin (x the lab skin; 1 = as smooth)")
    ax.set_ylabel("nose distance to the scan (mm)")
    ax.set_title("Detail pass gain: what it buys on the nose, what it costs", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    for w, col in ((8.0, "#8a929a"), (16.0, "#1d5fa8")):
        gs = [g for _n, g in GAINS if data["sweep"].get(g)]
        x = [data["ablation"][CAPTURES[0]][g]["curv_ratio_vs_lab"] for g in gs]
        y = [data["sweep"][g][("%g" % w) if ("%g" % w) in data["sweep"][g] else str(w)] for g in gs]
        ax.plot(x, y, marker="o", color=col, label="{0:g} mm-wide bump (burst lumpiness)".format(w))
        for g, xi, yi in zip(gs, x, y):
            ax.annotate("%g" % g, (xi, yi), textcoords="offset points", xytext=(5, -10), fontsize=8, color=col, fontweight="bold" if g == 0.8 else "normal")
    ax.set_xlabel("lumpiness of the whole skin, burst (x the lab skin)")
    ax.set_ylabel("fraction of a 2 mm bump kept (1 mm noise)")
    ax.set_title("What the same dial buys in recovered features", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=105)
    plt.close(fig)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0]) if argv else ROOT / "runs" / "detail_tradeoff.png"
    data = collect()
    missing = [k for k, v in data["sources"].items() if v is None]
    if missing:
        print("missing runs for:", missing)
    figure(out, data)
    print("{0:>5} | {1:>11} {2:>9} {3:>9} {4:>9} | {5:>11} {6:>9} | {7:>8} {8:>8}".format(
        "gain", "burst nose", "lumpy", "forehead", "folds", "guided nose", "lumpy", "8 mm", "16 mm"))
    for _n, g in GAINS:
        b, gd, sw = data["ablation"][CAPTURES[0]].get(g), data["ablation"][CAPTURES[1]].get(g), data["sweep"].get(g)
        if not (b and gd):
            continue
        print("{0:>5g} | {1:>11.2f} {2:>8.2f}x {3:>8.2f}x {4:>9d} | {5:>11.2f} {6:>8.2f}x | {7} {8}".format(
            g, b["region_median_mm"]["nose"], b["curv_ratio_vs_lab"], b["local_lumpiness_vs_lab"]["forehead"], b["folds"],
            gd["region_median_mm"]["nose"], gd["curv_ratio_vs_lab"],
            "{0:>8.2f}".format(sw["8"] if "8" in sw else sw["8.0"]) if sw else "     n/a", "{0:>8.2f}".format(sw["16"] if "16" in sw else sw["16.0"]) if sw else "     n/a"))
    print("figure:", out)
    print("sources:", json.dumps(data["sources"]))


if __name__ == "__main__":
    main()
