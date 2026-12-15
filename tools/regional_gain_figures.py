"""Two pictures for the regional-gain result, drawn from saved metrics only (no fitting, no Maya licence).

  python tools/regional_gain_figures.py pricing  PRICING_RUN  OUT.png
      what lowering a region's detail gain costs in recovered bump (synthetic, simulated scan)
  python tools/regional_gain_figures.py reliability BURST_RUN GUIDED_RUN CONTROLS_RUN OUT.png
      split-half reliability of each region on the real captures against what the controls read

Each argument is a run folder (its metrics.json is read) or a metrics.json. Colours: the validated categorical slots 1
(blue) and 2 (orange) on a white surface; text in the text inks, never the series colour. The orange is below 3:1
against white, so every orange mark is also named in text and the numbers sit in the tables beside the pictures.
"""
import json
import sys
from pathlib import Path

import numpy as np

BLUE, ORANGE, INK, INK_SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e6ea"
REGION_ORDER = ("cheeks", "forehead", "jaw", "brow", "chin", "nose", "lips")


def load(path):
    path = Path(path)
    if path.is_dir():
        path = path / "metrics.json"
    return json.loads(path.read_text())["metrics"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_SOFT, "axes.labelcolor": INK_SOFT,
                         "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "text.color": INK})
    return plt


def _quiet(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def pricing(metrics, out, sigma="1.0", widths=("16", "8")):
    """Share of a 2 mm bump kept against the region's detail gain, one panel per region."""
    plt = _plt()
    regions = [r for r in REGION_ORDER if r in metrics["regions"]]
    gains = [f"{g:g}" for g in metrics["gains"]]
    x = [float(g) for g in gains]
    glob = float(metrics["global_gain"])
    ncol = 4
    nrow = int(np.ceil((len(regions) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 3.1 * nrow))
    axes = np.atleast_1d(axes).ravel()
    colours = dict(zip(widths, (BLUE, ORANGE)))
    for ax, region in zip(axes, regions):
        res = metrics["regions"][region]["results"]
        _quiet(ax)
        for w in widths:
            y = [res[g][sigma]["recovered"][w] for g in gains]
            ax.plot(x, y, color=colours[w], linewidth=2, marker="o", markersize=5, markeredgecolor="white",
                    markeredgewidth=1.5)
            ax.annotate(f"{w} mm", (x[-1], y[-1]), xytext=(5, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=INK)
        ax.axvline(glob, color=INK_SOFT, linewidth=1, linestyle=":")
        share = res[gains[-1]][sigma]["region_seen_share"]
        flag = "" if share >= 0.6 else ", insufficient"
        ax.set_title(f"{region}  ({share:.0%} seen{flag})", loc="left", fontsize=10, color=INK)
        ax.set_xlim(-0.03, 1.22)
        ax.set_ylim(0, 1.15)
        ax.set_xticks([0, 0.4, 0.8])
    for ax in axes[len(regions):]:
        ax.axis("off")
    note = axes[len(regions)]
    note.text(0, 0.95, "Simulated: a 2 mm bump on the lab skin,\nvirtual camera, 1 mm sensor noise.\n\n"
                       "Each line is a bump width; x is the gain of that\nregion alone (every other region 0.8).\n"
                       "Dotted: the default, 0.8.\n\nValues above 1 mean the fit overshoots the bump.\n"
                       "'Seen' is the share of the region's skin that the\nvirtual camera reaches; under 60% the panel is\nnot a measurement of the fit.",
              va="top", fontsize=9, color=INK_SOFT)
    for i, ax in enumerate(axes[:len(regions)]):
        ax.set_xlabel("region gain")
        if i % ncol:
            ax.tick_params(labelleft=False)
    fig.supylabel("share of the bump kept", color=INK_SOFT, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def reliability(burst, guided, controls, out):
    """R_half of each region, both captures, against the range each control reads."""
    plt = _plt()
    regions = [r for r in REGION_ORDER if r in burst["reliability"]]
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    _quiet(ax)
    ax.grid(False, axis="y")
    lane = {"positive": (0.30, BLUE, 0.35), "banding": (0.14, ORANGE, 0.55), "negative": (-0.02, INK_SOFT, 0.45)}
    labels = []
    for i, region in enumerate(regions):
        y = len(regions) - 1 - i
        for kind, (dy, colour, alpha) in lane.items():
            s = controls["summary"][region][kind]
            ax.plot([s["R_min"], s["R_max"]], [y + dy, y + dy], color=colour, linewidth=5, alpha=alpha,
                    solid_capstyle="butt")
        tag = []
        for name, run, marker, face in (("burst", burst, "o", INK), ("guided", guided, "o", "white")):
            entry = run["reliability"].get(region)
            if not entry:
                continue
            e = entry["R_half"]
            ax.plot(e["value"], y - 0.25, marker=marker, markersize=8, markerfacecolor=face, markeredgecolor=INK,
                    markeredgewidth=1.5, linestyle="none")
            if e["status"] != "ok":
                tag.append(f"{name} {e['coverage']:.0%} seen: insufficient")
        labels.append((y, region, "; ".join(tag)))
    ax.set_yticks([y for y, _, _ in labels])
    ax.set_yticklabels([r for _, r, _ in labels], color=INK)
    for y, _, tag in labels:
        if tag:
            ax.text(1.02, y - 0.25, tag, va="center", fontsize=8, color=INK_SOFT, transform=ax.get_yaxis_transform())
    ax.set_xlim(-0.65, 1.0)
    ax.set_ylim(-0.7, len(regions) - 0.35)
    ax.set_xlabel("split-half reliability R (1 = the two halves give the same detail, 0 = unrelated)")
    ax.axvline(0.7, color=INK_SOFT, linewidth=1, linestyle=":")
    ax.text(0.71, -0.62, "0.7: the rule's floor for the nose", fontsize=8, color=INK_SOFT, va="bottom")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=BLUE, linewidth=5, alpha=0.35, label="positive control: real bumps, range of 3 seeds"),
               Line2D([], [], color=ORANGE, linewidth=5, alpha=0.55, label="banding control: stripes, no real structure"),
               Line2D([], [], color=INK_SOFT, linewidth=5, alpha=0.45, label="negative control: noise only"),
               Line2D([], [], marker="o", markerfacecolor=INK, markeredgecolor=INK, markersize=8, linestyle="none",
                      label="real capture, burst"),
               Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.5,
                      markersize=8, linestyle="none", label="real capture, guided")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 3 and argv[0] == "pricing":
        print(pricing(load(argv[1]), argv[2]))
    elif len(argv) == 5 and argv[0] == "reliability":
        print(reliability(load(argv[1]), load(argv[2]), load(argv[3]), argv[4]))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
