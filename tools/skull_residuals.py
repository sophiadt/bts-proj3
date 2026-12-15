"""What is the 6.2 mm skull "residual"? Its distribution, where it sits, and whether a smooth correction would take it away.

    $MP tools/skull_residuals.py <capture id>

The skull and jaw are placed by one similarity fitted to depth targets: at the skin vertices the camera saw, the
template's skin-to-bone depth (at subject scale) is laid off again under the FITTED skin (`volumetric.bone_from_skin`).
The residual the report quotes is how far those targets are from the best single similarity: the part of the fitted
skin's change that a rigid, uniformly scaled skull cannot follow. It is therefore NOT a measurement of skull error (nothing
here measures bone) but the disagreement between "the skull is a similarity of the template's" and the fitted face, which is
a non-rigid change of the template's.

This takes the same joint fit apart: the residual's distribution (tight around its median = a near-uniform offset a scalar or
rigid correction would take; wide = a regional misregistration), where it lies on the face, and how much of it a smooth model of
the residual vectors would take away (an affine map of the targets, then a quadratic). If an affine skull explains most of it,
the template skull is the wrong shape, not the wrong place; either way the true skull is unknown without data on bone (MRI).

Writes runs/<id>/skull_residuals/<run>/: metrics.json and views/skull_residuals.png.
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                               # noqa: E402

import config                                                    # noqa: E402
import merge_captures as mc                                      # noqa: E402
import render_fit as rf                                          # noqa: E402
from core import geometry as geo                                 # noqa: E402
from core import io as cio                                       # noqa: E402
from core.similarity import apply_similarity, similarity_transform   # noqa: E402
from pipeline import detail as detail_mod                        # noqa: E402
from pipeline import fit_subject as fs                           # noqa: E402
from pipeline import fixture as fx                               # noqa: E402
from pipeline import merge_views, mouth, volumetric              # noqa: E402


def collect_pairs(capture_arg):
    """-> (h0, h1, labels per pair, skin points per pair, info): the paired depth targets of the joint skull+jaw fit,
    after the same robust trimming as the pipeline."""
    lab, F = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    cid, views = mc.load_session(capture_arg)
    mv = merge_views.merge(views, fixture, lab)
    s = mv["scale"]
    X, X0, ctx = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=s * lab, verbose=False)
    bodies, _joints, _manifest = fs.load_template_bodies()
    scaled = {k: s * b["rest"] for k, b in bodies.items()}
    rng = np.random.default_rng(0)
    seen = np.flatnonzero(ctx["face_region"] & np.isfinite(ctx["near"]))
    sample = np.sort(rng.choice(seen, min(fs.BONE_RAYS, len(seen)), replace=False))
    inward = volumetric.inward_normals(X0, F, scaled[fs.SKULL].mean(axis=0))
    depth = {b: volumetric_ray(X0[sample], inward[sample], scaled[b], bodies[b]["faces"]) for b in fs.BONE_GROUPS}
    stack = np.stack([depth[b] for b in fs.BONE_GROUPS])
    owner = np.where(np.isfinite(stack).any(axis=0), np.argmin(stack, axis=0), -1)
    h0s, h1s, who, where = [], [], [], []
    for gi, bone in enumerate(fs.BONE_GROUPS):
        idx = sample[owner == gi]
        sim, info = volumetric.bone_from_skin(X0, X, F, idx, scaled[bone], bodies[bone]["faces"])
        if "_pairs" in info:
            h0, h1 = info["_pairs"]
            h0s.append(h0)
            h1s.append(h1)
            who += [bone] * len(h0)
    h0, h1 = np.concatenate(h0s), np.concatenate(h1s)
    sim, joint = volumetric.similarity_from_pairs(h0, h1)
    fregions = detail_mod.feature_regions(lab, fx.skin_regions(lab, F))
    return {"cid": cid, "h0": h0, "h1": h1, "who": np.array(who), "sim": sim, "joint": joint, "X": X, "X0": X0, "F": F,
            "fregions": fregions, "scale": s}


def volumetric_ray(origins, dirs, bone0, faces, max_mm=40.0):
    lo = origins.min(axis=0) - max_mm
    hi = origins.max(axis=0) + max_mm
    cen = bone0[faces].mean(axis=1)
    near = ((cen > lo) & (cen < hi)).all(axis=1)
    return geo.ray_hit_distance(origins, dirs, bone0, faces[near], max_dist=max_mm)


def poly_fit(src, vec, mode):
    """Least-squares map of the residual vectors from their position: affine (12) or quadratic (30)."""
    c = src.mean(axis=0)
    q = (src - c) / 50.0
    cols = [np.ones(len(q)), q[:, 0], q[:, 1], q[:, 2]]
    if mode == "quadratic":
        cols += [q[:, 0] ** 2, q[:, 1] ** 2, q[:, 2] ** 2, q[:, 0] * q[:, 1], q[:, 0] * q[:, 2], q[:, 1] * q[:, 2]]
    B = np.stack(cols, axis=1)
    coef = np.linalg.lstsq(B, vec, rcond=None)[0]
    return vec - B @ coef


def run(capture_arg):
    d = collect_pairs(capture_arg)
    s_, R, t = d["sim"]
    res_vec = d["h1"] - apply_similarity(d["h0"], s_, R, t)
    res = np.linalg.norm(res_vec, axis=1)
    src = apply_similarity(d["h0"], s_, R, t)
    # region of each pair: the nearest region's skin vertex
    from scipy.spatial import cKDTree
    pt_skin = cKDTree(d["X"]).query(d["h1"])[1]
    region_of = np.full(len(d["X"]), "other", dtype=object)
    for name, idx in d["fregions"].items():
        region_of[idx] = name
    where = region_of[pt_skin]
    with cio.RunDir(d["cid"], "skull_residuals", "tools/skull_residuals.py") as run_:
        pct = {str(p): float(np.percentile(res, p)) for p in (5, 25, 50, 75, 90, 95)}
        affine = np.linalg.norm(poly_fit(src, res_vec, "affine"), axis=1)
        quad = np.linalg.norm(poly_fit(src, res_vec, "quadratic"), axis=1)
        by_region = {r: {"n": int((where == r).sum()), "median_mm": float(np.median(res[where == r]))} for r in np.unique(where) if (where == r).sum() >= 20}
        by_bone = {b: {"n": int((d["who"] == b).sum()), "median_mm": float(np.median(res[d["who"] == b]))} for b in np.unique(d["who"])}
        # spatial coherence: do neighbouring targets share a residual direction?
        tree = cKDTree(src)
        _dist, nb = tree.query(src, k=9)
        unit = res_vec / np.maximum(res[:, None], 1e-9)
        coherence = float(np.mean([np.dot(unit[i], unit[j]) for i in range(len(src)) for j in nb[i, 1:]]) ) if len(src) < 4000 else None
        run_.metrics.update({
            "capture": d["cid"], "pairs": int(len(res)), "extra_scale": d["joint"]["extra_scale"], "rot_deg": d["joint"]["rot_deg"],
            "residual_mm": {"mean": float(res.mean()), "std": float(res.std()), "percentiles": pct, "iqr_over_median": (pct["75"] - pct["25"]) / pct["50"]},
            "by_region": by_region, "by_bone": by_bone, "neighbour_direction_coherence": coherence,
            "median_after_affine_mm": float(np.median(affine)), "median_after_quadratic_mm": float(np.median(quad)),
            "reading": "residual = what one similarity cannot follow of the fitted skin's change; not a measurement of skull error"})
        print("{0}: {1} depth targets, joint similarity extra scale {2:.3f}, turn {3:.1f} deg".format(d["cid"], len(res), d["joint"]["extra_scale"], d["joint"]["rot_deg"]))
        print("  residual median {0:.2f} mm, p5 {1:.2f}, p95 {2:.2f}; IQR / median {3:.2f}".format(pct["50"], pct["5"], pct["95"], run_.metrics["residual_mm"]["iqr_over_median"]))
        print("  after an affine map of the residual vectors: median {0:.2f} mm; after a quadratic one: {1:.2f} mm".format(
            run_.metrics["median_after_affine_mm"], run_.metrics["median_after_quadratic_mm"]))
        print("  neighbouring targets share a residual direction: mean cosine {0}".format(None if coherence is None else round(coherence, 2)))
        print("  by region: " + ", ".join("{0} {1:.1f} (n {2})".format(k, v["median_mm"], v["n"]) for k, v in sorted(by_region.items())))
        print("  by bone: " + ", ".join("{0} {1:.1f}".format(k.split('_')[-1], v["median_mm"]) for k, v in by_bone.items()))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=rf.BG)
        axes[0].hist(res, bins=40, color="#1d5fa8")
        axes[0].axvline(pct["50"], color="#16202b")
        axes[0].set_xlabel("residual to the best single similarity (mm)")
        axes[0].set_ylabel("depth targets")
        axes[0].set_title("distribution, median {0:.1f} mm".format(pct["50"]), fontsize=10)
        for ax, (title, vals) in zip(axes[1:], (("residual (mm)", res), ("after an affine map of it (mm)", affine))):
            rf.draw(ax, d["X"], d["F"], "front", rgb=np.array([0.88, 0.89, 0.90]), distance_mm=350.0)
            xy, _ = rf.project(d["h1"], "front", 350.0)
            sc = ax.scatter(xy[:, 0], xy[:, 1], c=vals, s=4, cmap="turbo", vmin=0, vmax=np.percentile(res, 98), zorder=5)
            fig.colorbar(sc, ax=ax, shrink=0.6, label="mm")
            ax.set_title(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(run_.path / "views" / "skull_residuals.png", dpi=85, facecolor=rf.BG)
        plt.close(fig)
        print("figure:", run_.path / "views" / "skull_residuals.png")
        return run_.metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture")
    args = ap.parse_args(argv)
    run(args.capture)


if __name__ == "__main__":
    main()
