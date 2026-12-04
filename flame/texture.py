"""Bake the capture's photos into FLAME's UV texture.

Each photo's camera comes from the landmarks: a rigid fit of the fitted head's
embedded landmarks to that view's MediaPipe landmarks (camera frame, mm), with
the capture's intrinsics scaled to the photo. The raw sensor-landscape
<view>_rgb.jpg is used (it matches the intrinsics), not the upright copy.
Lens distortion is ignored.

Per texel and view: visible if not behind the view's z-buffer (+2 mm) and, when
given, inside that view's face region (the MediaPipe face oval, so hair, hoodie
and background never paint the head); weight cos^2 of the angle to the camera
(zero below 0.2), feathered over FEATHER_PX near silhouette edges and depth
jumps (nose over cheek, jaw over neck). Texels whose summed weight reaches
MIN_WSUM take the photo; weaker ones blend toward the fill; the rest are filled
push-pull from the confident ones, so nothing is left black.
"""
import numpy as np
from PIL import Image, ImageDraw
from matplotlib.path import Path as Polygon
from scipy.ndimage import distance_transform_edt

from flame.assets import embed
from flame.raster import Camera, raster2d, sample_px, zbuffer

DEPTH_TOL_MM = 2.0
MIN_COS = 0.2
FEATHER_PX = 40.0
VIS_MAX_PX = 2000          # visibility z-buffer at most this wide
SEAM_MIN_W = 0.2
MIN_WSUM = 0.15           # summed view weight for full photo colour
SEAM_PX = 4.0             # "best" view selection: blend width where the chosen view changes
BAND_PX = 16.0            # "best": below this scale brightness is averaged over the views
JUMP_MM = 15.0            # depth step between neighbouring pixels that counts as an edge
                          # (steep but smooth surfaces, like the nose's sides, stay below it)


def load_rgb(view):
    return np.asarray(Image.open(view.folder / (view.prefix + "rgb.jpg")).convert("RGB"))


def _rigid(src, dst):
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cd - R @ cs


def rgb_camera(view, V_fit, F, emb, width, height):
    """Camera mapping the fit frame into this view's photo."""
    m = view.meta
    s = float(width) / float(m["intrinsics_ref_width"])
    K = np.array([[m["fx"] * s, 0, m["cx"] * s], [0, m["fy"] * s, m["cy"] * s], [0, 0, 1.0]])
    lm = np.asarray(view.landmarks, dtype=np.float64)[emb.mp_index]
    ok = np.asarray(view.valid, dtype=bool)[emb.mp_index] & np.isfinite(lm).all(axis=1)
    if ok.sum() < 6:
        raise ValueError("only {0} usable landmarks for this view's camera".format(int(ok.sum())))
    R, t = _rigid(embed(V_fit, F, emb)[ok], lm[ok])
    return Camera(K=K, R=R, t=t, width=int(width), height=int(height))


def face_region_px(view, cam):
    """The view's MediaPipe face oval in its photo's pixels (k,2), for bake(regions=)."""
    from pipeline import canonical as mp
    oval = np.asarray(view.landmarks, dtype=np.float64)[mp.FACE_OVAL]
    keep = np.asarray(view.valid)[mp.FACE_OVAL] & np.isfinite(oval).all(axis=1)
    own = Camera(K=cam.K, R=np.eye(3), t=np.zeros(3), width=cam.width, height=cam.height)
    return own.project(oval[keep])[0]


def uv_faces_raster(uv, uv_faces, size):
    """(size,size) face id per texel, -1 outside the layout. Row 0 is v = 1."""
    return _uv_raster(uv, uv_faces, size)[0]


def _uv_raster(uv, uv_faces, size):
    tri = np.asarray(uv)[np.asarray(uv_faces)]
    xy = np.stack([tri[..., 0] * size - 0.5, (1.0 - tri[..., 1]) * size - 0.5], axis=-1)
    return raster2d(xy, size, size)


def _vertex_normals(V, F):
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def edge_distance(depth, fid):
    """Pixels to the nearest silhouette edge or depth jump (> JUMP_MM between neighbours)."""
    barrier = fid < 0
    d = np.where(np.isfinite(depth), depth, np.nan)
    with np.errstate(invalid="ignore"):
        jx = np.abs(np.diff(d, axis=1)) > JUMP_MM
        jy = np.abs(np.diff(d, axis=0)) > JUMP_MM
    barrier[:, 1:] |= jx
    barrier[:, :-1] |= jx
    barrier[1:] |= jy
    barrier[:-1] |= jy
    return distance_transform_edt(np.pad(~barrier, 1))[1:-1, 1:-1]


def push_pull(img, seen):
    """Fill texels where seen is False from seen neighbours, coarse to fine."""
    img = img.astype(np.float64)
    w = seen.astype(np.float64)
    if w.all() or not w.any():
        return img
    H, W = w.shape
    if H < 2 or W < 2:
        return img
    h2, w2 = (H + 1) // 2, (W + 1) // 2
    pad_i = np.zeros((2 * h2, 2 * w2) + img.shape[2:])
    pad_w = np.zeros((2 * h2, 2 * w2))
    pad_i[:H, :W], pad_w[:H, :W] = img * w[..., None], w
    sw = pad_w.reshape(h2, 2, w2, 2).sum(axis=(1, 3))
    si = pad_i.reshape(h2, 2, w2, 2, -1).sum(axis=(1, 3))
    coarse = np.where(sw[..., None] > 0, si / np.maximum(sw, 1e-12)[..., None], 0.0)
    coarse = push_pull(coarse, sw > 0)
    return np.where(w[..., None] > 0, img, _upsample2(coarse, H, W))


def _upsample2(c, H, W):
    """Bilinear 2x upsample of c (h,w,C) to (H,W,C), texel centres aligned."""
    h, w = c.shape[:2]
    y = np.clip((np.arange(H) + 0.5) / 2.0 - 0.5, 0, h - 1)
    x = np.clip((np.arange(W) + 0.5) / 2.0 - 0.5, 0, w - 1)
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = (y - y0)[:, None, None], (x - x0)[None, :, None]
    top = c[y0][:, x0] * (1 - fx) + c[y0][:, x1] * fx
    bot = c[y1][:, x0] * (1 - fx) + c[y1][:, x1] * fx
    return top * (1 - fy) + bot * fy


def bake(V, F, uv, uv_faces, views, size=2048, exclude_faces=None, regions=None, select="blend",
         priority=None, match_colour=False, seam_px=SEAM_PX, band_px=BAND_PX):
    """views: {name: (Camera, image (H,W,3) uint8)}; regions: optional {name: polygon
    (k,2) in that photo's pixels} outside which the view gives no colour.

    select "blend": every view averaged by its weight. "best": each texel takes the view
    with the highest weight x priority[name] (default 1), blended only across a
    seam_px-wide band where the choice changes: no ghosting where photos disagree.
    With band_px > 0 only the detail comes from the chosen view; the brightness below
    band_px (a Gaussian low band) is the weighted average of all views, so exposure and
    lighting steps at the seams are spread wide instead of showing as edges.
    match_colour: each view's colour is scaled per channel to the reference view's
    (the highest priority view; with no priorities, the one seeing most) over the area
    both see well.
    -> (texture (size,size,3) uint8, report)."""
    V, F = np.asarray(V, dtype=np.float64), np.asarray(F)
    fid, b = _uv_raster(uv, uv_faces, size)
    inside = fid >= 0
    if exclude_faces is not None:
        usable = inside & ~np.asarray(exclude_faces, dtype=bool)[np.maximum(fid, 0)]
    else:
        usable = inside
    idx = np.nonzero(usable.ravel())[0]
    f = fid.ravel()[idx]
    bb = b.reshape(-1, 3)[idx]
    P = np.einsum("nk,nkj->nj", bb, V[F[f]])
    vn = _vertex_normals(V, F)
    N = np.einsum("nk,nkj->nj", bb, vn[F[f]])
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12

    acc = np.zeros((len(idx), 3))
    wsum = np.zeros(len(idx))
    per_w, per_c, used = [], [], {}
    for name, (cam, img) in views.items():
        s = min(1.0, VIS_MAX_PX / max(cam.width, cam.height))
        small = cam.scaled(s)
        depth, sfid, _ = zbuffer(V, F, small)
        edge = edge_distance(depth, sfid)
        xy_s, z = small.project(P)
        px = np.rint(xy_s).astype(np.int64)
        on = (px[:, 0] >= 0) & (px[:, 0] < small.width) & (px[:, 1] >= 0) & (px[:, 1] < small.height) & (z > 0)
        w = np.zeros(len(idx))
        j = np.nonzero(on)[0]
        d = depth[px[j, 1], px[j, 0]]
        vis = np.isfinite(d) & (z[j] <= d + DEPTH_TOL_MM)
        j = j[vis]
        centre = -cam.R.T @ cam.t
        to_cam = centre - P[j]
        cos = np.abs((N[j] * to_cam).sum(axis=1)) / (np.linalg.norm(to_cam, axis=1) + 1e-12)
        feather = np.clip(edge[px[j, 1], px[j, 0]] / (FEATHER_PX * s), 0.0, 1.0)
        w[j] = np.where(cos > MIN_COS, cos ** 2, 0.0) * feather
        xy, _ = cam.project(P[j])
        if regions is not None and name in regions:
            out = ~Polygon(np.asarray(regions[name], dtype=np.float64)).contains_points(xy)
            w[j[out]] = 0.0
        col = np.zeros((len(idx), 3), dtype=np.float32)
        col[j] = sample_px(img, xy)[:, :3]
        acc += w[:, None] * col
        wsum += w
        per_w.append(w.astype(np.float32))
        per_c.append(col)
        used[name] = int((w > 0).sum())

    names = list(views)
    gains = {}
    if match_colour and len(per_w) >= 2:
        pr = np.array([(priority or {}).get(nm, 1.0) for nm in names])
        Wm = np.stack(per_w, axis=1)
        ref = int(np.argmax(pr)) if pr.max() > pr.min() else int(np.argmax(Wm.sum(axis=0)))
        for k in range(len(per_w)):
            if k == ref:
                continue
            ov = (per_w[ref] > SEAM_MIN_W) & (per_w[k] > SEAM_MIN_W)
            if ov.sum() < 50:
                continue
            g = np.median(per_c[ref][ov], axis=0) / np.maximum(np.median(per_c[k][ov], axis=0), 1.0)
            g = np.clip(g, 0.5, 2.0)
            per_c[k] = np.clip(per_c[k] * g, 0, 255).astype(np.float32)
            gains[names[k]] = [float(x) for x in g]
    if select == "best" and len(per_w) >= 2:
        from scipy.ndimage import gaussian_filter
        pr = np.array([(priority or {}).get(nm, 1.0) for nm in names])
        Wm = np.stack(per_w, axis=1)
        win = np.argmax(Wm * pr, axis=1)
        inside_img = np.zeros(size * size)
        inside_img[idx] = 1.0
        den = gaussian_filter(inside_img.reshape(size, size), seam_px).ravel()[idx]
        acc = np.zeros((len(idx), 3))
        weff = np.zeros(len(idx))
        for k in range(len(per_w)):
            one = np.zeros(size * size)
            one[idx] = (win == k) & (per_w[k] > 0)
            sm = gaussian_filter(one.reshape(size, size), seam_px).ravel()[idx] / np.maximum(den, 1e-9)
            sm = sm * (per_w[k] > 0)
            acc += sm[:, None] * per_c[k]
            weff += sm
        ok = weff > 1e-6
        acc[ok] = acc[ok] / weff[ok, None]
        if band_px > 0:
            seen_any = wsum > 0
            blended = np.zeros_like(acc)
            blended[seen_any] = sum(w[seen_any, None] * c[seen_any] for w, c in zip(per_w, per_c)) / \
                wsum[seen_any, None]
            good = ok & seen_any
            low_best = _lowpass(acc, good, idx, size, band_px)
            low_blend = _lowpass(blended, good, idx, size, band_px)
            acc[good] = low_blend[good] + (acc[good] - low_best[good])
        acc[ok] = acc[ok] * wsum[ok, None]                        # keep wsum's meaning below
        acc[~ok] = 0.0
    elif gains:
        acc = sum(w[:, None] * c for w, c in zip(per_w, per_c))

    seen_t = wsum > 0
    sure = wsum >= MIN_WSUM
    weak = seen_t & ~sure
    photo = np.zeros((len(idx), 3))
    photo[seen_t] = acc[seen_t] / wsum[seen_t, None]
    tex = np.zeros((size * size, 3))
    tex[idx[sure]] = photo[sure]
    sure_mask = np.zeros(size * size, dtype=bool)
    sure_mask[idx[sure]] = True
    filled = push_pull(tex.reshape(size, size, 3), sure_mask.reshape(size, size)).reshape(-1, 3)
    a = (wsum[weak] / MIN_WSUM)[:, None]                  # weak texels: blend photo into the fill
    filled[idx[weak]] = a * photo[weak] + (1 - a) * filled[idx[weak]]
    filled = filled.reshape(size, size, 3)
    seen_mask = np.zeros(size * size, dtype=bool)
    seen_mask[idx[seen_t]] = True
    seen_mask = seen_mask.reshape(size, size)

    seam = float("nan")
    if len(per_w) >= 2:
        Wm = np.stack(per_w, axis=1)
        order = np.argsort(-Wm, axis=1)
        a, c2 = order[:, 0], order[:, 1]
        rows = np.arange(len(idx))
        both = (Wm[rows, a] > SEAM_MIN_W) & (Wm[rows, c2] > SEAM_MIN_W)
        if both.any():
            Cm = np.stack(per_c, axis=1)
            seam = float(np.linalg.norm(Cm[rows[both], a[both]] - Cm[rows[both], c2[both]], axis=1).mean())
    report = {"coverage_face": float(seen_t.mean()) if len(idx) else 0.0,
              "seam_rgb_diff": seam, "n_views_used": used, "weak_texels": int(weak.sum()),
              "select": select, "colour_gains": gains,
              "seen_mask": seen_mask, "photo_mask": _mask(idx[sure], size)}
    return np.clip(np.rint(filled), 0, 255).astype(np.uint8), report


def _lowpass(col, valid, idx, size, sigma):
    """Gaussian low band of per-texel colours (n,3) over the texture image, averaging
    only valid texels (normalised convolution)."""
    from scipy.ndimage import gaussian_filter
    img = np.zeros((size * size, 3))
    wt = np.zeros(size * size)
    img[idx[valid]] = col[valid]
    wt[idx[valid]] = 1.0
    den = gaussian_filter(wt.reshape(size, size), sigma).ravel()
    out = np.zeros((size * size, 3))
    for k in range(3):
        out[:, k] = gaussian_filter(img[:, k].reshape(size, size), sigma).ravel()
    out = out / np.maximum(den, 1e-9)[:, None]
    return out[idx]


def _mask(flat_idx, size):
    m = np.zeros(size * size, dtype=bool)
    m[flat_idx] = True
    return m.reshape(size, size)


def overlay_landmarks(view, img, cam, emb, V_fit, F, scale=0.25):
    """The photo with MediaPipe's landmarks (red) and the fitted head's (green)."""
    im = Image.fromarray(img).convert("RGB")
    im = im.resize((int(im.width * scale), int(im.height * scale)))
    d = ImageDraw.Draw(im)
    own = Camera(K=cam.K, R=np.eye(3), t=np.zeros(3), width=cam.width, height=cam.height)
    lm = np.asarray(view.landmarks, dtype=np.float64)
    ok = np.asarray(view.valid, dtype=bool) & np.isfinite(lm).all(axis=1)
    for pts, colour in ((own.project(lm[ok])[0], (255, 40, 40)),
                        (cam.project(embed(V_fit, F, emb))[0], (40, 255, 40))):
        for x, y in pts * scale:
            d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=colour)
    return im
