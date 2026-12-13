"""Can the skin fit carry small features through sensor noise? (mayapy or any Python with numpy+scipy+matplotlib)

    $MP tools/synthetic_bumps.py [--scale 0.739] [--sigmas 0 0.25 0.5 1 1.5 2] [--seeds 3] [--settings current soft ...]

The known truth is the lab skin at the person's size plus Gaussian bumps of 0.5, 1, 2 and 4 mm
(standing in for a mole, ~6 mm across) and a raised ridge (a scar, 1 mm high). It is "scanned"
by a virtual TrueDepth camera at the real capture's intrinsics, distance (356 mm) and sample
spacing (every second pixel, ~1.6 mm): a ray per sample, the first front-facing hit is the
depth. Gaussian noise of 0..2 mm is added along each ray. The cloud and landmarks (taken from
the known geometry, so MediaPipe is not a variable) go through the pipeline's own skin fit
(`fit_subject.fit_skin`, detail pass on), and a control with the same noise but no features is
fitted too: recovered = (fit with features - fit without) along the normal at each feature,
over its height. Four placebo sites (nothing added) give the floor, and the control fit's
lumpiness and error against the truth give the price of each setting.

Written to runs/synthetic_bumps/bump_recovery/<run>/: metrics.json, views/bump_recovery.png.
Limits, stated in the figure: the fit starts from the same lab skin the truth was made from,
so the low-frequency shape is easier than on a real face; the noise is white along the ray
(real depth also has structure); a few seeds averaged. The ray cast is cached in cache/.
"""
import argparse
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np                                               # noqa: E402
from scipy.spatial import cKDTree                                # noqa: E402

import config                                                    # noqa: E402
from core import geometry as geo                                 # noqa: E402
from core import io as cio                                       # noqa: E402
from pipeline import fit_subject as fs                           # noqa: E402
from pipeline import fixture as fx                               # noqa: E402
from pipeline import mouth, nonrigid, smoothness                 # noqa: E402

DISTANCE_MM = 356.0           # median face depth of the real burst capture
FX_PX = 2743.76 * 640 / 4032  # that capture's focal length at the depth map's width
STRIDE_PX = 2                 # the pipeline's cloud stride
HEIGHTS_MM = (0.5, 1.0, 2.0, 4.0)
BUMP_SIGMA_MM = 2.5           # a Gaussian bump ~5.9 mm across at half height: a mole
RIDGE_H_MM, RIDGE_SIGMA_MM, RIDGE_LEN_MM = 1.0, 1.5, 30.0
N_PLACEBO = 4                 # sites with no feature: what the method reads where nothing is there

# name -> (NONRIGID overrides, scan denoise k, Taubin iterations). All run with the detail pass.
SETTINGS = {
    "current": ({}, None, 0),
    "taubin40": ({}, None, 40),
    "denoise16": ({}, 16, 0),
    "pull1.0": (dict(beta=1.0), None, 0),
    "soft": (dict(schedule=(40.0, 20.0), beta=1.0), 16, 0),
}


def gaussian_bumps(V, normals, centres, heights, sigma):
    """V displaced along its normals by the sum of Gaussian bumps at `centres` (points)."""
    d = np.zeros(len(V))
    for c, h in zip(centres, heights):
        d += h * np.exp(-((V - c) ** 2).sum(axis=1) / (2.0 * sigma ** 2))
    return V + d[:, None] * normals, d


def ridge_profile(V, a, b, height, sigma):
    """Displacement of a raised ridge along the segment a-b (Gaussian across it)."""
    ab = b - a
    t = np.clip(((V - a) @ ab) / (ab @ ab), 0.0, 1.0)
    dist = np.linalg.norm(V - (a + t[:, None] * ab), axis=1)
    return height * np.exp(-dist ** 2 / (2.0 * sigma ** 2))


def make_rays(centre, half_w_mm, half_h_mm, distance=DISTANCE_MM, fpx=FX_PX, stride=STRIDE_PX):
    """Camera at `centre` looking along +Z (the face points toward -Z in the fit frame):
    -> (origin (3,), unit directions (N,3)) for every `stride`-th pixel that covers the
    +-half_w x +-half_h window at `distance`."""
    px = stride * distance / fpx
    xs = np.arange(-int(half_w_mm / px), int(half_w_mm / px) + 1) * px
    ys = np.arange(-int(half_h_mm / px), int(half_h_mm / px) + 1) * px
    gx, gy = np.meshgrid(xs, ys)
    d = np.stack([gx.ravel() / distance, gy.ravel() / distance, np.ones(gx.size)], axis=1)
    return np.asarray(centre, dtype=np.float64), d / np.linalg.norm(d, axis=1, keepdims=True)


def cast(verts, faces, origin, dirs, max_dist=2.0 * DISTANCE_MM):
    """First front-facing hit of each ray: -> (points (M,3), ray index (M,)).
    Front-facing = the surface's outward normal points back at the camera, so a ray through an
    eye or mouth opening that lands on the inside of the head is dropped (as the real mask does)."""
    org = np.broadcast_to(origin, dirs.shape)
    t = geo.ray_hit_distance(org, dirs, verts, faces, max_dist=max_dist, chunk=24)
    ok = np.isfinite(t)
    pts = org[ok] + dirs[ok] * t[ok, None]
    vn = geo.vertex_normals(verts, faces) * nonrigid.outward_sign(verts, faces)
    _, j = cKDTree(verts).query(pts)
    front = (vn[j] * dirs[ok]).sum(axis=1) < 0
    return pts[front], np.flatnonzero(ok)[front]


def scan(points, idx, ray_dirs, origin, sigma, seed):
    """The cloud of one noisy capture: each point moved along its ray by N(0, sigma).
    -> (points, normals oriented toward the camera)."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, len(points)) if sigma > 0 else np.zeros(len(points))
    pts = points + noise[:, None] * ray_dirs[idx]
    return pts, nonrigid.orient_toward(pts, nonrigid.cloud_normals(pts), origin)


def make_mv(cloud, normals, truth, fixture, s):
    """What fit_skin needs from merge_views, built from a known truth: landmarks at the fixture
    vertices of `truth`, no rejected landmarks. Both fits of a pair take the landmarks from the
    feature-free truth, so a landmark cannot pin a feature."""
    lm = np.full((478, 3), np.nan)
    valid = np.zeros(478, dtype=bool)
    for i, v in enumerate(fixture["vertex"]):
        if v is not None:
            lm[i], valid[i] = truth[v], True
    return {"scale": s, "landmarks": lm, "valid": valid, "cloud": cloud, "cloud_normals": normals,
            "cloud_view": np.zeros(len(cloud), dtype=int), "view_names": ["front"],
            "per_view": {"front": {"rejected": []}}, "primary": "front"}


def pick_features(V, F, rim_dist, s, n_sites=len(HEIGHTS_MM) + N_PLACEBO):
    """Feature sites on the cheeks and forehead that face the camera (a bump on a surface seen at a
    grazing angle is not a fair test), away from the holes, spread out by farthest-point sampling. -> (sites (n_sites,3): the first len(HEIGHTS_MM) take bumps, the rest
    are placebo; ridge a, ridge b)."""
    P = s * V
    n = geo.vertex_normals(P, F) * nonrigid.outward_sign(P, F)
    face = (n[:, 2] < -0.85) & (rim_dist > 12.0)
    cand = np.flatnonzero(face & (np.abs(P[:, 0]) > 15.0))
    chosen = [cand[np.argmin(P[cand, 2])]]
    while len(chosen) < n_sites + 1:
        chosen.append(cand[np.argmax(cKDTree(P[chosen]).query(P[cand])[0])])
    mid = P[chosen[n_sites]]
    half = np.array([0.0, RIDGE_LEN_MM / 2, 0.0])
    return P[chosen[:n_sites]], mid - half, mid + half


def recovery(X_feat, X_ctrl, normals, own, mask):
    """Recovered height / true height at a feature: the fit's extra displacement along the
    normal, averaged over the vertices where the feature is above half its height."""
    got = ((X_feat - X_ctrl) * normals).sum(axis=1)
    return float(got[mask].mean() / own[mask].mean()) if mask.any() else float("nan")


def simulate(scale, sigmas, seeds, settings):
    lab, F = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    regions = fx.skin_regions(lab, F)
    s = scale
    T0 = s * lab
    nrm = geo.vertex_normals(T0, F) * nonrigid.outward_sign(T0, F)
    sites_c, ra, rb = pick_features(lab, F, regions[1], s)
    centres, placebo = sites_c[:len(HEIGHTS_MM)], sites_c[len(HEIGHTS_MM):]
    Tb, _ = gaussian_bumps(T0, nrm, centres, HEIGHTS_MM, BUMP_SIGMA_MM)
    d_r = ridge_profile(T0, ra, rb, RIDGE_H_MM, RIDGE_SIGMA_MM)
    Tb = Tb + d_r[:, None] * nrm
    sites = {}
    for c, h in zip(centres, HEIGHTS_MM):
        own = h * np.exp(-((T0 - c) ** 2).sum(axis=1) / (2 * BUMP_SIGMA_MM ** 2))
        sites["bump %.1f mm" % h] = (own > 0.5 * h, own)
    sites["ridge %.1f mm" % RIDGE_H_MM] = (d_r > 0.5 * RIDGE_H_MM, d_r)
    pl = [np.exp(-((T0 - c) ** 2).sum(axis=1) / (2 * BUMP_SIGMA_MM ** 2)) > 0.5 for c in placebo]
    centre = T0.mean(axis=0) * np.array([1, 1, 0]) + np.array([0, 0, T0[:, 2].min() - DISTANCE_MM])
    origin, dirs = make_rays(centre, 0.5 * np.ptp(T0[:, 0]) + 5, 0.5 * np.ptp(T0[:, 1]) + 5)
    cache = Path(config.REPO_ROOT) / "cache" / "synthetic_bumps_v4_{0:.3f}.npz".format(s)
    if cache.exists():
        z = np.load(cache)
        pts_b, idx_b, pts_c, idx_c = z["pts_b"], z["idx_b"], z["pts_c"], z["idx_c"]
        print("rays from cache", cache)
    else:
        print("casting {0} rays per truth".format(len(dirs)))
        t0 = time.perf_counter()
        pts_b, idx_b = cast(Tb, F, origin, dirs)
        pts_c, idx_c = cast(T0, F, origin, dirs)
        print("  {0} and {1} hits in {2:.0f} s".format(len(pts_b), len(pts_c), time.perf_counter() - t0))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, pts_b=pts_b, idx_b=idx_b, pts_c=pts_c, idx_c=idx_c)
    out = {}
    base_nr, base_k = dict(fs.NONRIGID), fs.DENOISE_K
    for label in settings:
        nr, k, iters = SETTINGS[label]
        fs.NONRIGID, fs.DENOISE_K = dict(base_nr, **nr), (k or base_k)
        out[label] = {"sites": {name: {} for name in sites}, "placebo_abs_mm": {}, "lumpiness_vs_truth": {},
                      "control_rms_vs_truth_mm": {}}
        try:
            for sg in sigmas:
                acc = {name: [] for name in sites}
                plc, lump, err = [], [], []
                for seed in range(seeds if sg > 0 else 1):
                    fits = []
                    for pts, idx, truth in ((pts_b, idx_b, Tb), (pts_c, idx_c, T0)):
                        cl, cn = scan(pts, idx, dirs, origin, sg, seed)
                        X, _X0, ctx = fs.fit_skin(lab, F, make_mv(cl, cn, T0, fixture, s), fixture, s,
                                                  gap_ref=s * lab, verbose=False, detail=True, smooth_skin=iters)
                        fits.append(X)
                    seen = ctx["face_region"] & np.isfinite(ctx["near"])
                    for name, (mask, own) in sites.items():
                        acc[name].append(recovery(fits[0], fits[1], nrm, own, mask))
                    diff = ((fits[0] - fits[1]) * nrm).sum(axis=1)
                    plc.append(np.mean([abs(diff[m].mean()) for m in pl]))
                    lump.append(smoothness.score(fits[1], F, seen)["curv_robust_per_mm"]
                                / smoothness.score(T0, F, seen)["curv_robust_per_mm"])
                    err.append(float(np.sqrt(np.mean(((fits[1] - T0)[seen] * nrm[seen]).sum(axis=1) ** 2))))
                for name in sites:
                    out[label]["sites"][name][sg] = float(np.nanmean(acc[name]))
                out[label]["placebo_abs_mm"][sg] = float(np.mean(plc))
                out[label]["lumpiness_vs_truth"][sg] = float(np.mean(lump))
                out[label]["control_rms_vs_truth_mm"][sg] = float(np.mean(err))
                print("  {0:<10} sigma {1:>4}: ".format(label, sg) + "  ".join(
                    "{0} {1:.2f}".format(n.split()[1] if n.startswith("bump") else "ridge", out[label]["sites"][n][sg]) for n in sites)
                    + "  | placebo {0:.2f} mm, lumpiness x{1:.2f}, error vs truth {2:.2f} mm".format(
                        out[label]["placebo_abs_mm"][sg], out[label]["lumpiness_vs_truth"][sg],
                        out[label]["control_rms_vs_truth_mm"][sg]))
        finally:
            fs.NONRIGID, fs.DENOISE_K = base_nr, base_k
    return out, centres


def figure(path, out, sigmas, scale):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(out)
    cols = 3
    rows = int(np.ceil((n + 1) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.9 * cols, 3.7 * rows), squeeze=False)
    flat = axes.ravel()
    for ax, (label, r) in zip(flat, out.items()):
        for name, curve in r["sites"].items():
            ax.plot(sigmas, [curve[x] for x in sigmas], marker="o", ms=3, ls="--" if name.startswith("ridge") else "-", label=name)
        ax.axvspan(0.9, 1.3, color="#bbbbbb", alpha=0.35, lw=0)
        ax.axhline(1.0, color="#444", lw=0.8)
        ax.set_ylim(-0.2, 2.6)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("sensor noise sigma along the view (mm)", fontsize=8)
        ax.grid(alpha=0.25)
    flat[0].set_ylabel("recovered / true height")
    flat[0].legend(fontsize=7, frameon=False, loc="upper left")
    ax = flat[n]
    for label, r in out.items():
        ax.plot(sigmas, [r["lumpiness_vs_truth"][x] for x in sigmas], marker="o", ms=3, label=label)
    ax.axvspan(0.9, 1.3, color="#bbbbbb", alpha=0.35, lw=0)
    ax.axhline(1.0, color="#444", lw=0.8)
    ax.set_title("the price: lumpiness of the fit (1 = as smooth as the truth)", fontsize=10)
    ax.set_xlabel("sensor noise sigma (mm)", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.25)
    for ax in flat[n + 1:]:
        ax.axis("off")
    fig.suptitle("Feature recovery through sensor noise (lab skin at scale {0:.2f} + Gaussian bumps of sigma {1} mm and a 1 mm ridge); grey band = the burst's measured ~1.1 mm.\n"
                 "Truth is made from the lab skin the fit starts from, so the large-scale shape is easier than on a real face.".format(
                     scale, BUMP_SIGMA_MM), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=100)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", type=float, default=0.739, help="the burst fit's scale against the lab head")
    ap.add_argument("--sigmas", type=float, nargs="*", default=[0.0, 0.25, 0.5, 1.0, 1.5, 2.0])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--settings", nargs="*", default=list(SETTINGS), choices=list(SETTINGS))
    args = ap.parse_args(argv)
    with cio.RunDir("synthetic_bumps", "bump_recovery", "tools/synthetic_bumps.py") as rd:
        rd.metrics.update({"scale": args.scale, "distance_mm": DISTANCE_MM, "bump_sigma_mm": BUMP_SIGMA_MM,
                           "heights_mm": list(HEIGHTS_MM), "ridge_mm": [RIDGE_H_MM, RIDGE_SIGMA_MM, RIDGE_LEN_MM],
                           "sigmas_mm": args.sigmas, "seeds": args.seeds})
        out, centres = simulate(args.scale, args.sigmas, args.seeds, args.settings)
        rd.metrics["settings"] = {k: {"nonrigid": SETTINGS[k][0], "denoise_k": SETTINGS[k][1], "taubin": SETTINGS[k][2]}
                                  for k in out}
        rd.metrics["results"] = {lab: {key: ({n: {str(k): v for k, v in c.items()} for n, c in val.items()} if key == "sites"
                                         else {str(k): v for k, v in val.items()}) for key, val in r.items()}
                                 for lab, r in out.items()}
        rd.metrics["bump_centres_mm"] = centres.tolist()
        figure(rd.path / "views" / "bump_recovery.png", out, args.sigmas, args.scale)
        print("figure:", rd.path / "views" / "bump_recovery.png")


if __name__ == "__main__":
    main()
