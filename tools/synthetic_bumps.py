"""Can the skin fit carry small features through sensor noise? (mayapy or any Python with numpy+scipy+matplotlib)

    $MP tools/synthetic_bumps.py [--scale 0.739] [--sigmas 0 0.25 0.5 1 1.5 2] [--seeds 3] [--settings current soft ...] [--widths 2 4 8 16 32]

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
import contextlib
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
from pipeline import detail as detail_mod                        # noqa: E402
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

LEGACY_K = 32   # settings without a k use the old default's, as measured
# name -> (NONRIGID overrides, scan denoise k, Taubin iterations). All run with the detail pass.
SETTINGS = {
    "current": ({}, None, 0),
    "taubin40": ({}, None, 40),
    "denoise16": ({}, 16, 0),
    "pull1.0": (dict(beta=1.0), None, 0),
    "soft": (dict(schedule=(40.0, 20.0), beta=1.0), 16, 0),
    "pull1.0+taubin40": (dict(beta=1.0), None, 40),
    "denoise16+taubin40": ({}, 16, 40),
    "bilateral0.3+taubin40": ({}, None, 40, 0.3),     # 4th: edge-preserving denoise sigma_n (radians), or a dict of fs.overrides extras
    "default": ({}, 16, 40),
    "default+angle1": ({}, 16, 40, {"angle_power": 1.0}),
    "default+angle2": ({}, 16, 40, {"angle_power": 2.0}),
    "regional:fh+cheeks0.4,face1.0": ({}, 16, 40, {"detail_gain_regions": {"forehead": 0.4, "cheeks": 0.4, "nose": 1.0, "brow": 1.0, "lips": 1.0}}),
    "dense": ({}, LEGACY_K, 0, {"detail_gain": 0.0}),                    # stage 3 of the stage sheet: dense scan term, no detail pass, no Taubin
    "default+gain0": ({}, 16, 40, {"detail_gain": 0.0}),
    "default+gain1.0": ({}, 16, 40, {"detail_gain": 1.0}),
    "default+gain0.4": ({}, 16, 40, {"detail_gain": 0.4}),
    "default+gain1.2": ({}, 16, 40, {"detail_gain": 1.2}),
}


def setting_overrides(label):
    """fs.overrides kwargs for a setting: k (None = the old default's), Taubin iterations are passed to fit_skin."""
    nr, k, _iters = SETTINGS[label][:3]
    extra = SETTINGS[label][3] if len(SETTINGS[label]) > 3 else {}
    if not isinstance(extra, dict):
        extra = {"sigma_n": extra}
    return dict(denoise_k=(k or LEGACY_K), nonrigid=nr, **extra)
WIDTHS_MM = (2.0, 4.0, 8.0, 16.0, 32.0)    # bump full width at half height, for the width sweep
WIDTH_HEIGHT_MM = 2.0
FWHM_PER_SIGMA = 2.3548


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


def make_mv(cloud, normals, truth, fixture, s, camera_centre=None):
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
            "per_view": {"front": dict({"rejected": []}, **({} if camera_centre is None else {"camera_centre": np.asarray(camera_centre)}))},
            "primary": "front"}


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
        iters = SETTINGS[label][2]
        stack = contextlib.ExitStack()
        stack.enter_context(fs.overrides(**setting_overrides(label)))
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
                        X, _X0, ctx = fs.fit_skin(lab, F, make_mv(cl, cn, T0, fixture, s, origin), fixture, s,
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
            stack.close()
    return out, centres


def simulate_widths(scale, sigmas, seeds, settings, widths=WIDTHS_MM, height=WIDTH_HEIGHT_MM):
    """How much of a bump survives, against its width: the pipeline's spatial frequency response.
    One truth with a bump of each width (full width at half height) at `height`; -> {setting: {sigma:
    {"recovered": {width: recovered / true height}, "placebo_abs_mm"}}}."""
    lab, F = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    regions = fx.skin_regions(lab, F)
    s = scale
    T0 = s * lab
    nrm = geo.vertex_normals(T0, F) * nonrigid.outward_sign(T0, F)
    sites_c, _ra, _rb = pick_features(lab, F, regions[1], s, n_sites=len(widths) + N_PLACEBO)
    centres = sites_c[:len(widths)]
    Tb, own_sites = T0.copy(), []
    for c, w in zip(centres, widths):
        sg = w / FWHM_PER_SIGMA
        own = height * np.exp(-((T0 - c) ** 2).sum(axis=1) / (2 * sg ** 2))
        Tb = Tb + own[:, None] * nrm
        own_sites.append((own > 0.5 * height, own))
    centre = T0.mean(axis=0) * np.array([1, 1, 0]) + np.array([0, 0, T0[:, 2].min() - DISTANCE_MM])
    origin, dirs = make_rays(centre, 0.5 * np.ptp(T0[:, 0]) + 5, 0.5 * np.ptp(T0[:, 1]) + 5)
    cache = Path(config.REPO_ROOT) / "cache" / "synthetic_widths_{0:.3f}_{1}.npz".format(s, "_".join("%g" % w for w in widths))
    if cache.exists():
        z = np.load(cache)
        pts_b, idx_b, pts_c, idx_c = z["pts_b"], z["idx_b"], z["pts_c"], z["idx_c"]
    else:
        print("casting {0} rays per truth".format(len(dirs)))
        pts_b, idx_b = cast(Tb, F, origin, dirs)
        pts_c, idx_c = cast(T0, F, origin, dirs)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, pts_b=pts_b, idx_b=idx_b, pts_c=pts_c, idx_c=idx_c)
    pl = [np.exp(-((T0 - c) ** 2).sum(axis=1) / (2 * (8.0 / FWHM_PER_SIGMA) ** 2)) > 0.5 for c in sites_c[len(widths):]]
    out = {}
    base_nr, base_k = dict(fs.NONRIGID), fs.DENOISE_K
    for label in settings:
        iters = SETTINGS[label][2]
        stack = contextlib.ExitStack()
        stack.enter_context(fs.overrides(**setting_overrides(label)))
        out[label] = {}
        try:
            for sg in sigmas:
                acc = [[] for _ in widths]
                plc = []
                for seed in range(seeds if sg > 0 else 1):
                    fits = []
                    for pts, idx in ((pts_b, idx_b), (pts_c, idx_c)):
                        cl, cn = scan(pts, idx, dirs, origin, sg, seed)
                        X, _X0, _ctx = fs.fit_skin(lab, F, make_mv(cl, cn, T0, fixture, s, origin), fixture, s, gap_ref=s * lab,
                                                   verbose=False, detail=True, smooth_skin=iters)
                        fits.append(X)
                    for i, (mask, own) in enumerate(own_sites):
                        acc[i].append(recovery(fits[0], fits[1], nrm, own, mask))
                    diff = ((fits[0] - fits[1]) * nrm).sum(axis=1)
                    plc.append(np.mean([abs(diff[m].mean()) for m in pl]))
                out[label][sg] = {"recovered": {w: float(np.nanmean(a)) for w, a in zip(widths, acc)},
                                  "placebo_abs_mm": float(np.mean(plc))}
                print("  {0:<22} sigma {1:>4}: ".format(label, sg) + "  ".join(
                    "{0:g} mm {1:.2f}".format(w, out[label][sg]["recovered"][w]) for w in widths) +
                    "  | placebo {0:.2f} mm".format(out[label][sg]["placebo_abs_mm"]))
        finally:
            stack.close()
    return out


# --- per-region pricing of the detail gain ------------------------------------------------------------------------------------

REGION_WIDTHS_MM = (4.0, 8.0, 16.0, 32.0)
REGION_GAINS = (0.0, 0.2, 0.4, 0.8, 1.0)
# facing the camera and away from the holes, as pick_features does; the chin and jaw turn away from the camera sooner, and the nose
# and lips sit next to the holes, so those limits are looser (stated in the report)
SITE_RULES = {"cheeks": (-0.85, 12.0), "forehead": (-0.85, 12.0), "brow": (-0.85, 6.0), "nose": (-0.85, 4.0), "lips": (-0.85, 4.0),
              "chin": (-0.5, 6.0), "jaw": (-0.5, 6.0)}
SITE_INSIDE_FRACTION = 0.9      # of the vertices within half a bump's width of its centre, the share that must be in the region


def pick_region_sites(V, F, rim_dist, s, fregions, widths=REGION_WIDTHS_MM):
    """Bump sites inside each feature region. A bump of full width w fits at a vertex when 90 % of the vertices within w/2 of it
    belong to the region (detail.partition, so no vertex is in two); sites in one region are at least the sum of their half widths
    apart; one placebo site per region at least a bump's width plus 4 mm from every bump (None when the region has no such room). -> {region: {"bumps": {width: centre or None}, "placebo": centre or
    None, "reason": {width: why not}}}. A width with None did not fit: the report says so rather than moving the bump out of the region."""
    P = s * V
    n = geo.vertex_normals(P, F) * nonrigid.outward_sign(P, F)
    part = {k: v for k, v in detail_mod.partition(fregions, len(P)).items() if k != "rest"}
    tree = cKDTree(P)
    out = {}
    for name, idx in part.items():
        nz, rim = SITE_RULES.get(name, (-0.85, 12.0))
        inside = np.zeros(len(P), dtype=bool)
        inside[idx] = True
        cand = idx[(n[idx, 2] < nz) & (rim_dist[idx] > rim)]
        res = {"bumps": {}, "placebo": None, "reason": {}}
        chosen = []                                                  # (centre, width)
        for w in sorted(widths, reverse=True):
            ok = []
            for c in cand:
                near = tree.query_ball_point(P[c], w / 2.0)
                if inside[near].mean() < SITE_INSIDE_FRACTION:
                    continue
                if all(np.linalg.norm(P[c] - q) >= (w + qw) / 2.0 for q, qw in chosen):
                    ok.append(c)
            if not ok:
                res["bumps"][w] = None
                res["reason"][w] = "region narrower than the bump" if not any(
                    inside[tree.query_ball_point(P[c], w / 2.0)].mean() >= SITE_INSIDE_FRACTION for c in cand) else "no room beside the others"
                continue
            ok = np.array(ok)
            if chosen:
                d = cKDTree(np.array([q for q, _ in chosen])).query(P[ok])[0]
                pick = ok[np.argmax(d)]
            else:
                pick = ok[np.argmin(((P[ok] - P[idx].mean(axis=0)) ** 2).sum(axis=1))]       # the region's middle
            chosen.append((P[pick], w))
            res["bumps"][w] = P[pick]
        # a placebo is only a placebo outside every bump's reach: at least one full width plus 4 mm from each centre
        far = [c for c in cand if all(np.linalg.norm(P[c] - q) >= qw + 4.0 for q, qw in chosen)
               and inside[tree.query_ball_point(P[c], 2.0)].mean() >= SITE_INSIDE_FRACTION]
        if far:
            far = np.array(far)
            res["placebo"] = P[far[np.argmax(cKDTree(np.array([q for q, _ in chosen])).query(P[far])[0])]] if chosen else P[far[0]]
        out[name] = res
    return out


def simulate_regions(scale, sigmas, seeds, gains=REGION_GAINS, widths=REGION_WIDTHS_MM, height=WIDTH_HEIGHT_MM, only=None, setting="default"):
    """What each region's detail gain buys and costs, on synthetic truth. One truth per region (the lab skin plus that region's bumps
    of `widths` at `height`), a control without them; for each gain g, region r is fitted with detail_gain_regions={r: g} and the rest
    at the global gain, both truths scanned with the same noise. Per region, width and gain: recovered share (fit with - fit without,
    along the normal, over the bump), the effective gain at the bump (the blended gain field there, so leakage over the region's border
    shows), the placebo floor, and the control fit's error against the truth over the region's seen skin (noise amplification).
    -> {region: {"sites": {...}, "results": {str(g): {str(sigma): {...}}}}}."""
    lab, F = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    sk = fx.skin_regions(lab, F)
    rim_dist = sk[1]
    fregions = detail_mod.feature_regions(lab, sk)
    s = scale
    T0 = s * lab
    nrm = geo.vertex_normals(T0, F) * nonrigid.outward_sign(T0, F)
    part = {k: v for k, v in detail_mod.partition(fregions, len(T0)).items() if k != "rest"}
    sites = pick_region_sites(lab, F, rim_dist, s, fregions, widths)
    centre = T0.mean(axis=0) * np.array([1, 1, 0]) + np.array([0, 0, T0[:, 2].min() - DISTANCE_MM])
    origin, dirs = make_rays(centre, 0.5 * np.ptp(T0[:, 0]) + 5, 0.5 * np.ptp(T0[:, 1]) + 5)
    cache_c = Path(config.REPO_ROOT) / "cache" / "synthetic_bumps_v4_{0:.3f}.npz".format(s)
    if cache_c.exists():
        z = np.load(cache_c)
        pts_c, idx_c = z["pts_c"], z["idx_c"]
    else:
        pts_c, idx_c = cast(T0, F, origin, dirs)
    iters = SETTINGS[setting][2]
    out = {}
    for r, site in sites.items():
        if only and r not in only:
            continue
        have = {w: c for w, c in site["bumps"].items() if c is not None}
        info = {"bumps": {("%g" % w): (None if c is None else [float(x) for x in c]) for w, c in site["bumps"].items()},
                "not_placed": {("%g" % w): why for w, why in site["reason"].items()}}
        out[r] = {"sites": info, "results": {}}
        if not have:
            print("  %-9s no bump fits" % r)
            continue
        Tb, own_sites = T0.copy(), {}
        for w, c in have.items():
            sg = w / FWHM_PER_SIGMA
            own = height * np.exp(-((T0 - c) ** 2).sum(axis=1) / (2 * sg ** 2))
            Tb = Tb + own[:, None] * nrm
            own_sites[w] = (own > 0.5 * height, own)
        plc = None if site["placebo"] is None else np.exp(-((T0 - site["placebo"]) ** 2).sum(axis=1) / (2 * (4.0 / FWHM_PER_SIGMA) ** 2)) > 0.5
        cache = Path(config.REPO_ROOT) / "cache" / "synthetic_region_{0}_{1:.3f}_{2}.npz".format(r, s, "_".join("%g" % w for w in have))
        if cache.exists():
            z = np.load(cache)
            pts_b, idx_b = z["pts"], z["idx"]
        else:
            t0 = time.perf_counter()
            pts_b, idx_b = cast(Tb, F, origin, dirs)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, pts=pts_b, idx=idx_b)
            print("  %-9s ray cast %.0f s" % (r, time.perf_counter() - t0), flush=True)
        for g in gains:
            res = {}
            with contextlib.ExitStack() as stack:
                stack.enter_context(fs.overrides(**dict(setting_overrides(setting), detail_gain_regions={r: g})))
                gfield = detail_mod.gain_field(len(T0), F, fregions, fs.DETAIL_GAIN, {r: g})
                for sg in sigmas:
                    acc = {w: [] for w in have}
                    pl, noise, cov = [], [], []
                    for seed in range(seeds if sg > 0 else 1):
                        fits = []
                        for pts, idx in ((pts_b, idx_b), (pts_c, idx_c)):
                            cl, cn = scan(pts, idx, dirs, origin, sg, seed)
                            X, _x0, ctx = fs.fit_skin(lab, F, make_mv(cl, cn, T0, fixture, s, origin), fixture, s, gap_ref=s * lab,
                                                      verbose=False, detail=True, smooth_skin=iters)
                            fits.append(X)
                        for w, (mask, own) in own_sites.items():
                            acc[w].append(recovery(fits[0], fits[1], nrm, own, mask))
                        diff = ((fits[0] - fits[1]) * nrm).sum(axis=1)
                        if plc is not None:
                            pl.append(abs(diff[plc].mean()))
                        sn = (ctx["face_region"] & np.isfinite(ctx["near"]) & (ctx["unseen_ramp"] == 0))
                        m = np.zeros(len(T0), dtype=bool)
                        m[part[r]] = True
                        m &= sn
                        cov.append(float(m.sum() / max(len(part[r]), 1)))
                        if m.sum():
                            noise.append(float(np.sqrt(np.mean(((fits[1] - T0)[m] * nrm[m]).sum(axis=1) ** 2))))
                    res[str(sg)] = {"recovered": {("%g" % w): float(np.nanmean(a)) for w, a in acc.items()},
                                    "effective_gain": {("%g" % w): float(gfield[own_sites[w][0]].mean()) for w in have},
                                    "placebo_abs_mm": None if not pl else float(np.mean(pl)),
                                    "region_error_mm": None if not noise else float(np.mean(noise)),
                                    "region_seen_share": float(np.mean(cov))}
            out[r]["results"]["%g" % g] = res
            last = res[str(sigmas[-1])]
            print("  %-9s gain %.1f sigma %g: " % (r, g, sigmas[-1]) + "  ".join(
                "%s mm %.2f (g_eff %.2f)" % (w, last["recovered"][w], last["effective_gain"][w]) for w in last["recovered"]) +
                "  | placebo %s, error %s mm, seen %.0f%%" % (
                    "n/a" if last["placebo_abs_mm"] is None else "%.2f" % last["placebo_abs_mm"],
                    "n/a" if last["region_error_mm"] is None else "%.2f" % last["region_error_mm"], 100 * last["region_seen_share"]), flush=True)
    return out


def figure_widths(path, out, widths, sigma, nose=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for label, r in out.items():
        ax.plot(widths, [r[sigma]["recovered"][w] for w in widths], marker="o", ms=4, label=label)
    if nose:
        ax.scatter([nose[0]], [nose[1]], marker="*", s=140, c="#222", zorder=5,
                   label="nose height retained (fit / scan), ~{0:g} mm wide".format(nose[0]))
    ax.set_xscale("log")
    ax.set_xticks(list(widths))
    ax.set_xticklabels(["{0:g}".format(w) for w in widths])
    ax.axhline(1.0, color="#444", lw=0.8)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("feature width at half height (mm)")
    ax.set_ylabel("recovered / true height")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title("What the skin fit keeps of a {0:g} mm bump, by its width (sensor noise sigma {1:g} mm)".format(
        WIDTH_HEIGHT_MM, sigma), fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)


def half_recovery_width(widths, values):
    """Width (mm) at which the recovered fraction first reaches 0.5, interpolated linearly in log width;
    None if it never does."""
    w = np.asarray(widths, dtype=float)
    v = np.asarray(values, dtype=float)
    for i in range(1, len(w)):
        if v[i - 1] < 0.5 <= v[i]:
            t = (0.5 - v[i - 1]) / (v[i] - v[i - 1])
            return float(np.exp(np.log(w[i - 1]) + t * (np.log(w[i]) - np.log(w[i - 1]))))
    return None


def figure_report(path, results, widths, nose, labels=(("current", "old default (k=32, no smoothing)"),
                                                       ("denoise16+taubin40", "pipeline default (k=16, Taubin 40)"))):
    """The report figure: what the skin fit keeps of a bump, by its width. `results` is the width sweep's
    metrics (setting -> sigma -> recovered per width). Solid: 1 mm sensor noise; dashed: noise-free."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    colours = ["#8a929a", "#1d5fa8"]
    summary = {}
    for (key, label), col in zip(labels, colours):
        for sg, ls in (("1.0", "-"), ("0.0", "--")):
            if sg not in results[key]:
                continue
            vals = [results[key][sg]["recovered"][("%g" % w)] if ("%g" % w) in results[key][sg]["recovered"] else results[key][sg]["recovered"][str(float(w))] for w in widths]
            ax.plot(widths, vals, ls=ls, marker="o", ms=4, color=col, label="{0}, {1}".format(label, "1 mm noise" if sg == "1.0" else "no noise"))
            if sg == "1.0":
                summary[key] = {"half_width_mm": half_recovery_width(widths, vals), "recovered": dict(zip(map(float, widths), vals))}
    ax.axhline(0.5, color="#444", lw=0.7, ls=":")
    ax.text(widths[0], 0.51, "half kept", fontsize=8, color="#444")
    d = summary.get("denoise16+taubin40")
    if d:
        for w in (4.0, 8.0):
            if w in d["recovered"]:
                ax.annotate("{0:.0%}".format(d["recovered"][w]), (w, d["recovered"][w]), textcoords="offset points", xytext=(6, -12), fontsize=9)
    ax.scatter([nose[0]], [nose[1]], marker="*", s=170, c="#16202b", zorder=5, label="nose: {0:.0%} of the scan's height (~{1:g} mm wide)".format(nose[1], nose[0]))
    ax.set_xscale("log")
    ax.set_xticks(list(widths))
    ax.set_xticklabels(["{0:g}".format(w) for w in widths])
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("feature width at half height (mm)")
    ax.set_ylabel("fraction of a 2 mm bump the fitted skin keeps")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title("What size of feature the skin fit carries", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return summary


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
    ap.add_argument("--widths", nargs="*", type=float, default=None,
                    help="width sweep instead of the height sweep: bump widths in mm (e.g. 2 4 8 16 32), fixed height")
    ap.add_argument("--regions", action="store_true", help="per-region pricing of the detail gain (REGION_GAINS x REGION_WIDTHS_MM)")
    ap.add_argument("--only", nargs="*", default=None, help="with --regions: just these regions")
    ap.add_argument("--gains", nargs="*", type=float, default=list(REGION_GAINS), help="with --regions")
    ap.add_argument("--replot", metavar="RUN_DIR", default=None,
                    help="redraw the report figure and print the half-recovery widths from a finished width sweep's metrics.json")
    args = ap.parse_args(argv)
    if args.replot:
        import json
        m = json.load(open(Path(args.replot) / "metrics.json", encoding="utf-8"))
        m = m.get("metrics", m)
        widths = m["widths_mm"]
        summary = figure_report(Path(args.replot) / "views" / "width_report.png", m["results"], widths, (30.0, 32.8 / 34.2))
        for k, v in summary.items():
            print("{0}: half of a feature kept at {1} mm wide; recovered {2}".format(
                k, None if v["half_width_mm"] is None else round(v["half_width_mm"], 1), {w: round(r, 2) for w, r in v["recovered"].items()}))
        print("figure:", Path(args.replot) / "views" / "width_report.png")
        return
    if args.regions:
        sigmas = [x for x in args.sigmas if x in (0.0, 1.0)] or [1.0]
        with cio.RunDir("synthetic_bumps", "region_gain", "tools/synthetic_bumps.py --regions") as rd:
            rd.metrics.update({"scale": args.scale, "height_mm": WIDTH_HEIGHT_MM, "widths_mm": list(REGION_WIDTHS_MM), "gains": args.gains,
                               "sigmas_mm": sigmas, "seeds": args.seeds, "global_gain": fs.DETAIL_GAIN, "site_rules": SITE_RULES,
                               "site_inside_fraction": SITE_INSIDE_FRACTION})
            rd.metrics["regions"] = simulate_regions(args.scale, sigmas, args.seeds, tuple(args.gains), only=args.only)
            print("run:", rd.path)
        return
    if args.widths is not None:
        sigmas = [x for x in args.sigmas if x in (0.0, 1.0)] or [1.0]
        widths = tuple(args.widths) or WIDTHS_MM
        with cio.RunDir("synthetic_bumps", "width_sweep", "tools/synthetic_bumps.py --widths") as rd:
            rd.metrics.update({"scale": args.scale, "height_mm": WIDTH_HEIGHT_MM, "widths_mm": list(widths),
                               "sigmas_mm": sigmas, "seeds": args.seeds,
                               "settings": {k: list(SETTINGS[k]) for k in args.settings}})
            out = simulate_widths(args.scale, sigmas, args.seeds, args.settings, widths)
            rd.metrics["results"] = {lab: {str(sg): {"recovered": {str(w): v for w, v in d["recovered"].items()},
                                                   "placebo_abs_mm": d["placebo_abs_mm"]} for sg, d in r.items()}
                                     for lab, r in out.items()}
            figure_widths(rd.path / "views" / "width_sweep.png", out, widths, sigmas[-1], nose=(30.0, 32.8 / 34.2))
            print("figure:", rd.path / "views" / "width_sweep.png")
        return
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
