"""Bring the scan's features back after the stiff skin fit, and measure them.

The skin fit (pipeline/nonrigid.py) keeps the start head's local shape at a
stiff setting, so it follows the scan only to about its noise level. From the
human base head that keeps the averaged MediaPipe face's detail instead of the
person's: the nose, brow, cheekbones and chin come out softer than the scan.

detail_pass moves each seen skin vertex along its normal by a smoothed,
clamped share of its distance to the (already denoised) scan. Moving only
along the normals of a surface that is already smooth brings the shape back
without the crumpling a softer full fit gave (stiffness 20: 1,047 folds).

feature_metric reports the scan-to-skin distance per facial region, so a
softer or sharper result shows up as a number.
"""

import numpy as np
from scipy.spatial import cKDTree

from core import geometry as geo
from pipeline import nonrigid

GAIN = 0.8
CLAMP_MM = 4.0
SMOOTH_ITERS = 4
SEARCH_MM = 6.0
HOLE_FADE_MM = (3.0, 8.0)          # no detail within 3 mm of a hole, full beyond 8 mm
SEEN_SMOOTH_ITERS = 6              # how far detail fades in from unseen skin (in rings of vertices)
REGIONS = ("nose", "brow", "cheeks", "chin", "lips", "jaw", "forehead")
# Where regions overlap the first of these wins (this is the order the later-key-wins rule gave for feature_regions'
# insertion order, so every published per-region number is unchanged). Overlap on the lab skin: 56 vertices, lips/nose only.
PRIORITY = ("cheeks", "forehead", "jaw", "brow", "chin", "nose", "lips")


def _neighbour_mean(n, faces):
    """Uniform vertex-averaging operator (sparse, rows sum to 1)."""
    import scipy.sparse as sp
    e = geo.edges(faces)
    i, j = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    A = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    deg = np.asarray(A.sum(axis=1)).ravel()
    return sp.diags(1.0 / np.maximum(deg, 1)) @ A


def partition(fregions, n, priority=PRIORITY):
    """Disjoint regions: every vertex in at most one, the first of `priority` that claims it (names outside `priority` rank
    after it, in the order given). Vertices no region claims are `rest` (sides and crown of the head, neck): the cover is
    complete and nothing is counted twice. -> {name: sorted vertex indices, ..., "rest": ...}."""
    names = [k for k in priority if k in fregions] + [k for k in fregions if k not in priority and k != "rest"]
    label = np.full(n, -1, dtype=np.int64)
    for rank in range(len(names) - 1, -1, -1):                # lowest priority first, so the highest overwrites
        label[np.asarray(fregions[names[rank]], dtype=np.int64)] = rank
    out = {name: np.flatnonzero(label == rank) for rank, name in enumerate(names)}
    out["rest"] = np.flatnonzero(label < 0)
    return out


def core(idx, faces, n, rings=8):
    """The vertices of region `idx` whose `rings` rings of neighbours are all in it: the region without the strip
    that the gain blend (gain_field, `blend_iters` neighbour averages) leaks across its border. -> sorted indices."""
    inside = np.zeros(n, dtype=bool)
    inside[np.asarray(idx, dtype=np.int64)] = True
    W = _neighbour_mean(n, faces)
    for _ in range(int(rings)):
        inside = inside & (W @ inside.astype(np.float64) > 1.0 - 1e-9)
    return np.flatnonzero(inside)


def gain_field(n, faces, regions, default, per_region, blend_iters=8):
    """Per-vertex detail gain: `default` everywhere, `per_region[name]` on that region's vertices, blended smoothly over
    `blend_iters` neighbour averages so no seam shows at a region boundary. A uniform field is returned exactly as it
    is (no blending), so a per-region setting equal to the default reproduces the global result."""
    g = np.full(n, float(default))
    part = partition(regions, n)                   # overlaps resolved by PRIORITY, not by the order of `per_region`
    for name, value in (per_region or {}).items():
        if name not in regions:
            raise KeyError("unknown region {0!r}; have {1}".format(name, sorted(regions)))
        g[part[name]] = float(value)
    if np.all(g == g[0]):
        return g
    W = _neighbour_mean(n, faces)
    for _ in range(int(blend_iters)):
        g = W @ g
    return g


def detail_pass(X, faces, cloud, cloud_n, seen, rim_dist=None, gain=GAIN, clamp_mm=CLAMP_MM,
                smooth_iters=SMOOTH_ITERS, search_mm=SEARCH_MM, cloud_w=None):
    """X moved along its outward normals toward the scan.

    cloud, cloud_n: denoised scan and its normals (any sign); seen: (N,) bool,
    skin the scan covers (the fit's data mask and coverage); rim_dist: geodesic
    mm to the nearest hole, for the fade near openings. gain: a number or a per-vertex array (gain_field). cloud_w: optional per-scan-point weight (view angle);
    it weights the smoothed distance, so grazing samples count less. -> (X', info)."""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    vn = geo.vertex_normals(X, faces) * nonrigid.outward_sign(X, faces)
    d = np.zeros(n)
    have = np.zeros(n, dtype=bool)
    hw = np.ones(n)
    if len(cloud):
        dist, j = cKDTree(cloud).query(X, distance_upper_bound=search_mm)
        ok = np.isfinite(dist) & np.asarray(seen, dtype=bool)
        cn = np.asarray(cloud_n)[j[ok]]
        cn = cn * np.sign((cn * vn[ok]).sum(axis=1))[:, None]          # orient like the skin
        cos = (cn * vn[ok]).sum(axis=1)
        good = cos > 0.5
        idx = np.flatnonzero(ok)[good]
        # distance to the scan's tangent plane, measured along the skin normal
        d[idx] = ((cloud[j[idx]] - X[idx]) * cn[good]).sum(axis=1) / cos[good]
        have[idx] = True
        if cloud_w is not None:
            hw[idx] = np.asarray(cloud_w, dtype=np.float64)[j[idx]]
    # weights: seen skin, faded in from unseen skin and away from holes
    W = _neighbour_mean(n, faces)
    w = have.astype(np.float64)
    for _ in range(SEEN_SMOOTH_ITERS):
        w = np.minimum(w, W @ w)                    # erode: low near any unseen vertex
    if rim_dist is not None:
        a, b = HOLE_FADE_MM
        w = w * np.clip((np.asarray(rim_dist) - a) / (b - a), 0.0, 1.0)
    # smooth the distance over the mesh (weighted), then clamp
    num, den = d * have * hw, have * hw
    for _ in range(smooth_iters):
        num, den = W @ num, W @ den
    ds = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)
    ds = np.clip(ds, -clamp_mm, clamp_mm)
    step = gain * w * ds
    Xn = X + step[:, None] * vn
    moved = np.abs(step) > 1e-6
    return Xn, {"gain": float(np.mean(gain)) if np.ndim(gain) else gain, "gain_min": float(np.min(gain)), "gain_max": float(np.max(gain)),
                "clamp_mm": clamp_mm, "n_moved": int(moved.sum()),
                "move_median_mm": float(np.median(np.abs(step[moved]))) if moved.any() else 0.0,
                "move_max_mm": float(np.abs(step).max())}


def smooth_skin(X, faces, rim_dist=None, iters=10, lam=0.5, mu=-0.53, fade_mm=HOLE_FADE_MM):
    """Taubin (shrink-free) smoothing of the skin after the fit and detail pass.

    The scan's roughness (about 1.1 mm, the same in every frame) is carried into the
    skin by the data term and shows as small lumps. Taubin smoothing alternates a
    shrinking step (lam) and an inflating step (mu < -lam), which flattens
    short-wavelength lumps and keeps the face's size and its nose, lip and brow shape.
    Skin within fade_mm[0] of a hole is not moved at all and fades in to full strength at
    fade_mm[1], so the eyelid and lip lines the fit placed stay where they are.
    -> (X', info)."""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if iters <= 0:
        return X, {"iters": 0}
    W = _neighbour_mean(n, faces)
    w = np.ones(n)
    if rim_dist is not None:
        a, b = fade_mm
        w = np.clip((np.asarray(rim_dist, dtype=np.float64) - a) / (b - a), 0.0, 1.0)

    def roughness(P):
        return float(np.median(np.linalg.norm(P - W @ P, axis=1)[w > 0.5])) if (w > 0.5).any() else 0.0

    before = roughness(X)
    Y = X.copy()
    for _ in range(int(iters)):
        for k in (lam, mu):
            Y = Y + (k * w)[:, None] * (W @ Y - Y)
    moved = np.linalg.norm(Y - X, axis=1)
    return Y, {"iters": int(iters), "lambda": lam, "mu": mu, "roughness_before_mm": before,
               "roughness_after_mm": roughness(Y), "move_median_mm": float(np.median(moved[w > 0.5])) if (w > 0.5).any() else 0.0,
               "move_max_mm": float(moved.max())}


def feature_regions(V, regions):
    """Facial regions on the skin (start head positions, template frame:
    +Y up, face toward -Z, +X the subject's right), from fixture.skin_regions'
    labels and anchors. -> {name: vertex indices}."""
    label, _rim, info, an = regions
    V = np.asarray(V, dtype=np.float64)
    out = {"lips": np.flatnonzero(np.isin(label, ["lip_upper", "lip_lower"]))}
    loops = info["loops"]
    eye_c = [V[loops[k]].mean(axis=0) for k in ("eye_r", "eye_l")]
    eye_top = max(V[loops[k]][:, 1].max() for k in ("eye_r", "eye_l"))
    eye_bot = min(V[loops[k]][:, 1].min() for k in ("eye_r", "eye_l"))
    eye_dx = abs(eye_c[0][0] - eye_c[1][0])
    x0 = info["x0"]
    mouth_top = V[loops["mouth"]][:, 1].max()
    front = V[:, 2] < np.percentile(V[:, 2], 60)                 # the face, not the sides of the head
    out["nose"] = np.flatnonzero((np.linalg.norm(V - an["prn"], axis=1) < 0.45 * eye_dx) & front)
    out["chin"] = np.flatnonzero((np.linalg.norm(V - an["gn"], axis=1) < 0.4 * eye_dx) & front)
    out["brow"] = np.flatnonzero((V[:, 1] > eye_top + 3.0) & (V[:, 1] < eye_top + 0.5 * eye_dx) &
                                 (np.abs(V[:, 0] - x0) < 1.0 * eye_dx) & front & (label == "face"))
    mouth_bot = V[loops["mouth"]][:, 1].min()
    # the jaw: the lower face outside the chin, from under the mouth corners down to the jawline and its angle
    out["jaw"] = np.flatnonzero((V[:, 1] < mouth_bot + 5.0) & (np.abs(V[:, 0] - x0) > 0.4 * eye_dx) &
                                (V[:, 2] < np.percentile(V[:, 2], 88)) &
                                (np.linalg.norm(V - an["gn"], axis=1) >= 0.4 * eye_dx) & (label == "face"))
    out["forehead"] = np.flatnonzero((V[:, 1] > eye_top + 0.5 * eye_dx) & (np.abs(V[:, 0] - x0) < 1.2 * eye_dx) &
                                     front & (label == "face"))
    out["cheeks"] = np.flatnonzero((V[:, 1] < eye_bot - 3.0) & (V[:, 1] > mouth_top) &
                                   (np.abs(V[:, 0] - x0) > 0.45 * eye_dx) & (np.abs(V[:, 0] - x0) < 1.1 * eye_dx) &
                                   front & (label == "face"))
    return out


def feature_metric(X, faces, cloud, fregions, max_mm=10.0, seen=None):
    """Scan-to-skin distance per region: for each region, the scan points whose
    nearest skin vertex is in it. -> {region: {"median_mm", "p90_mm", "n"}}.
    With `seen` (bool per vertex: scanned and not tethered, pipeline/region_metrics.seen_mask), each entry also carries
    "coverage" (the share of the region's vertices that are seen), "n_seen", "n_total" and "status" (ok / insufficient),
    so no region value travels without it."""
    out = {}
    if not len(cloud):
        return out
    tree = cKDTree(X)
    d, j = tree.query(cloud, distance_upper_bound=max_mm)
    ok = np.isfinite(d)
    vn = geo.vertex_normals(X, faces)
    dist = np.full(len(cloud), np.inf)
    dist[ok] = np.abs(((cloud[ok] - X[j[ok]]) * vn[j[ok]]).sum(axis=1))
    part = partition(fregions, len(X))
    owner = np.full(len(X), "", dtype=object)
    for name, idx in part.items():
        if name != "rest":
            owner[idx] = name
    for name in fregions:
        sel = ok & (owner[np.where(ok, j, 0)] == name)
        if sel.sum() < 10:
            continue
        out[name] = {"median_mm": float(np.median(dist[sel])), "p90_mm": float(np.percentile(dist[sel], 90)),
                     "n": int(sel.sum())}
        if seen is not None:
            from pipeline import region_metrics as rm          # late: region_metrics imports this module
            out[name].update(rm.coverage_fields(part[name], seen))
    return out
