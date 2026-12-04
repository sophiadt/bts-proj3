"""A small numpy rasteriser: projection, z-buffer, textured render.

Camera frame as the phone's: x right, y down, z away from the lens.
`Camera.R, t` map the fit frame into the camera frame: P_cam = R @ P + t.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Camera:
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    width: int
    height: int

    def to_cam(self, P):
        return np.asarray(P, dtype=np.float64) @ np.asarray(self.R).T + self.t

    def project(self, P):
        """-> (uv px (n,2), z (n,)) for fit-frame points."""
        Pc = self.to_cam(P)
        z = Pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.K[0, 0] * Pc[:, 0] / z + self.K[0, 2]
            v = self.K[1, 1] * Pc[:, 1] / z + self.K[1, 2]
        return np.stack([u, v], axis=1), z

    def scaled(self, f):
        """The same camera at f times the resolution (for cheaper visibility)."""
        K = self.K.copy()
        K[:2] *= f
        return Camera(K=K, R=self.R, t=self.t, width=int(round(self.width * f)), height=int(round(self.height * f)))


def zbuffer(V, F, cam):
    """-> (depth (H,W) inf where empty, face_id (H,W) -1 where empty, bary (H,W,3)).
    Pixel centres at integer coordinates; depth is camera z, perspective-correct."""
    H, W = cam.height, cam.width
    depth = np.full((H, W), np.inf)
    fid = np.full((H, W), -1, dtype=np.int64)
    bary = np.zeros((H, W, 3))
    uv, z = cam.project(V)
    F = np.asarray(F)
    tri_uv, tri_z = uv[F], z[F]
    front = (tri_z > 1e-6).all(axis=1) & np.isfinite(tri_uv).all(axis=(1, 2))
    lo = np.floor(tri_uv.min(axis=1)).astype(np.int64)
    hi = np.ceil(tri_uv.max(axis=1)).astype(np.int64)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [W - 1, H - 1])
    for f in np.nonzero(front & (hi >= lo).all(axis=1))[0]:
        (x0, y0), (x1, y1) = lo[f], hi[f]
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        a, b, c = tri_uv[f]
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / den
        w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue
        # perspective-correct: interpolate 1/z
        iz = w0 / tri_z[f, 0] + w1 / tri_z[f, 1] + w2 / tri_z[f, 2]
        zz = 1.0 / iz
        py, px = ys[inside], xs[inside]
        cand = zz[inside]
        win = cand < depth[py, px]
        py, px = py[win], px[win]
        depth[py, px] = cand[win]
        fid[py, px] = f
        pb = np.stack([w0[inside][win] / tri_z[f, 0], w1[inside][win] / tri_z[f, 1],
                       w2[inside][win] / tri_z[f, 2]], axis=1) * cand[win][:, None]
        bary[py, px] = pb
    return depth, fid, bary


def sample(tex, uv):
    """Bilinear sample of tex (h,w,C) at uv in [0,1] (v up, OBJ convention) -> (n,C) float."""
    h, w = tex.shape[:2]
    x = np.clip(uv[:, 0], 0, 1) * (w - 1)
    y = (1.0 - np.clip(uv[:, 1], 0, 1)) * (h - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    t = tex.astype(np.float64)
    return (t[y0, x0] * (1 - fx) * (1 - fy) + t[y0, x1] * fx * (1 - fy)
            + t[y1, x0] * (1 - fx) * fy + t[y1, x1] * fx * fy)


def vertex_normals(V, F):
    """(N,3) unit area-weighted vertex normals (winding sets the side)."""
    V, F = np.asarray(V, dtype=np.float64), np.asarray(F)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def render_textured(V, F, uv, uv_faces, tex, cam, light_dir=None, background=(255, 255, 255),
                    smooth=False, ssaa=1, ambient=0.35):
    """(H,W,3) uint8. With light_dir (fit frame), a Lambert shade, ambient + (1 - ambient) |n.L|,
    from per-face normals, or interpolated per-vertex normals with smooth; else unlit.
    ssaa > 1 renders at ssaa x the size and box-filters down (anti-aliased edges).
    background: an RGB triple or an (H,W,3) image at the camera's size."""
    if ssaa > 1:
        big = cam.scaled(ssaa)
        bg = background
        if np.ndim(background) == 3:
            bg = np.repeat(np.repeat(np.asarray(background), ssaa, axis=0), ssaa, axis=1)
        img = render_textured(V, F, uv, uv_faces, tex, big, light_dir, bg, smooth, 1, ambient).astype(np.float64)
        H, W = cam.height, cam.width
        img = img[:H * ssaa, :W * ssaa].reshape(H, ssaa, W, ssaa, 3).mean(axis=(1, 3))
        return np.clip(np.round(img), 0, 255).astype(np.uint8)
    depth, fid, bary = zbuffer(V, F, cam)
    img = np.empty((cam.height, cam.width, 3))
    img[:] = background
    hit = fid >= 0
    f = fid[hit]
    b = bary[hit]
    tuv = np.einsum("nk,nkj->nj", b, np.asarray(uv)[np.asarray(uv_faces)[f]])
    col = sample(tex, tuv)[:, :3]
    if light_dir is not None:
        if smooth:
            vn = vertex_normals(V, F)
            n = np.einsum("nk,nkj->nj", b, vn[np.asarray(F)[f]])
        else:
            tri = np.asarray(V)[np.asarray(F)[f]]
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        L = np.asarray(light_dir, float) / np.linalg.norm(light_dir)
        col = col * (ambient + (1.0 - ambient) * np.abs(n @ L))[:, None]
    img[hit] = col
    return np.clip(img, 0, 255).astype(np.uint8)


def raster2d(tri_xy, W, H):
    """Flat 2D rasteriser (no depth): tri_xy (F,3,2) in pixel coords, pixel centres
    at integers. -> (face_id (H,W) -1 where empty, bary (H,W,3)). Later faces win ties."""
    fid = np.full((H, W), -1, dtype=np.int64)
    bary = np.zeros((H, W, 3))
    lo = np.maximum(np.floor(tri_xy.min(axis=1)).astype(np.int64), 0)
    hi = np.minimum(np.ceil(tri_xy.max(axis=1)).astype(np.int64), [W - 1, H - 1])
    for f in np.nonzero((hi >= lo).all(axis=1))[0]:
        (x0, y0), (x1, y1) = lo[f], hi[f]
        xs, ys = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        a, b, c = tri_xy[f]
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / den
        w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        fid[ys[inside], xs[inside]] = f
        bary[ys[inside], xs[inside]] = np.stack([w0[inside], w1[inside], w2[inside]], axis=1)
    return fid, bary


def sample_px(img, xy):
    """Bilinear sample of img (H,W,C) at pixel coords xy (n,2) -> (n,C) float."""
    H, W = img.shape[:2]
    x = np.clip(xy[:, 0], 0, W - 1)
    y = np.clip(xy[:, 1], 0, H - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    t = img.astype(np.float64)
    return (t[y0, x0] * (1 - fx) * (1 - fy) + t[y0, x1] * fx * (1 - fy)
            + t[y1, x0] * (1 - fx) * fy + t[y1, x1] * fx * fy)
