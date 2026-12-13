"""Non-rigid ICP: deform a mesh onto landmarks and a point cloud.

Unknown: new positions X (N,3) of the source mesh, same vertex order. Each
stage solves one sparse linear least-squares problem

    alpha * ||L (X - X0)||^2                     keep the template's shape
  + sum_l  w_l ||X[idx_l] - q_l||^2              landmarks
  + beta  * sum_i ||X_i - c_i||^2                closest cloud point, if accepted

with L the graph Laplacian, so the regulariser penalises change of local
shape, not position: a uniform scale or translation costs nothing locally,
and regions the camera never saw are carried along smoothly. alpha runs a
stiff-to-soft schedule; correspondences are re-found at every iteration.

A data correspondence is accepted only if the source vertex is not masked
(hole rims, eyelid and lip margins), the cloud point is within `max_dist`,
and the local normals agree to within ~55 degrees. With oriented cloud
normals (`cloud_n` pointing toward the camera that saw each point) the test
is signed: skin that faces away -- the lining that wraps 24 mm into the
mouth, the inside of the nostrils -- is never pulled onto the visible surface.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree

from core import geometry as geo

DEFAULT_SCHEDULE = (100.0, 50.0, 20.0, 10.0, 5.0, 2.0, 1.0)


def cloud_normals(pts, k=12):
    """Unoriented PCA normals of a point cloud (sign is arbitrary)."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 3:
        return np.zeros_like(pts)
    tree = cKDTree(pts)
    _, nb = tree.query(pts, k=min(k, len(pts)))
    q = pts[nb] - pts[nb].mean(axis=1, keepdims=True)
    cov = np.einsum("nki,nkj->nij", q, q)
    _w, v = np.linalg.eigh(cov)
    return v[:, :, 0]


def denoise_cloud(pts, k=32):
    """Project each point onto the plane through its k nearest neighbours.

    Raw TrueDepth depth (filtering off) carries roughly 1 mm of noise that the
    skin otherwise copies. On the first real capture, k=32 with the stiffer
    schedule cut folded skin triangles from 1,322 to 745 while the match to
    the raw scan stayed at ~0.9 mm."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < k:
        return pts.copy()
    _, nb = cKDTree(pts).query(pts, k=k)
    q = pts[nb]
    c = q.mean(axis=1)
    d = q - c[:, None]
    _w, vec = np.linalg.eigh(np.einsum("nki,nkj->nij", d, d))
    n = vec[:, :, 0]
    return pts - ((pts - c) * n).sum(axis=1, keepdims=True) * n


def denoise_cloud_bilateral(pts, k=32, sigma_n=0.3, normals=None):
    """Edge-preserving scan denoise. Each point moves along its own normal by the weighted mean of its
    k neighbours' heights above its tangent plane, a neighbour counting less the farther it is
    (Gaussian over the k-th neighbour distance) and the more its normal disagrees with the point's
    (Gaussian in the angle between them, sigma_n radians). A flat patch is smoothed as hard as
    denoise_cloud does; across a crease (nose wing, lip edge) the neighbours on the other face carry
    little weight, so the ridge is not rounded off. sigma_n -> infinity gives an isotropic filter.
    `normals`: unit normals (the sign does not matter); default cloud_normals."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < k:
        return pts.copy()
    n = cloud_normals(pts) if normals is None else np.asarray(normals, dtype=np.float64)
    d, nb = cKDTree(pts).query(pts, k=k)
    q = pts[nb]
    cos = np.clip(np.abs(np.einsum("nj,nkj->nk", n, n[nb])), 0.0, 1.0)
    theta = np.arccos(cos)
    sigma_s = np.maximum(d[:, -1:] / 1.5, 1e-9)
    w = np.exp(-(d ** 2) / (2.0 * sigma_s ** 2)) * np.exp(-(theta ** 2) / (2.0 * sigma_n ** 2))
    t = np.einsum("nj,nkj->nk", n, q - pts[:, None, :])
    delta = (w * t).sum(axis=1) / np.maximum(w.sum(axis=1), 1e-12)
    return pts + delta[:, None] * n


def boundary_points(pts, normals, k=16, ratio=0.35):
    """Points on the edge of a cloud: their neighbours' centroid sits off to one
    side in the tangent plane. Correspondences to these are rejected -- skin the
    camera never saw (ears, under the jaw) would otherwise be dragged onto the
    cloud's rim."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < k:
        return np.zeros(len(pts), dtype=bool)
    d, nb = cKDTree(pts).query(pts, k=k)
    off = pts[nb[:, 1:]].mean(axis=1) - pts
    off -= (off * normals).sum(axis=1, keepdims=True) * normals          # tangent part
    return np.linalg.norm(off, axis=1) > ratio * d[:, 1:].mean(axis=1)


def orient_toward(pts, normals, centres):
    """Flip each normal to face its viewpoint (centres: (3,) or (M,3))."""
    s = np.sign(((np.asarray(centres) - pts) * normals).sum(axis=1))
    s[s == 0] = 1.0
    return normals * s[:, None]


def outward_sign(verts, faces):
    """+1 if the mesh's face winding gives outward normals (away from the
    vertex centroid on average), else -1."""
    vn = geo.vertex_normals(verts, faces)
    return 1.0 if ((verts - verts.mean(axis=0)) * vn).sum(axis=1).mean() >= 0 else -1.0


def vertex_rings(n, faces, rings=1):
    """For each vertex, an array of itself and every vertex within `rings` edges."""
    import scipy.sparse as sp
    e = geo.edges(faces)
    A = sp.csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))
    reach = sp.identity(n, format="csr")
    for _ in range(int(rings)):
        reach = ((reach + reach @ A) > 0).astype(np.float64)
    reach = reach.tocsr()
    return [reach.indices[reach.indptr[i]:reach.indptr[i + 1]] for i in range(n)]


def angle_weights(points, normals, centres, power=1.0, floor=0.05):
    """Weight of each depth point by how squarely the camera sees it: cos(angle between its normal and the
    ray back to the camera) ** power. Structured-light depth degrades on surfaces angled away from the camera
    (the flanks of the nose, the sides of the face), so grazing samples count less. `centres`: the camera's
    position, (3,) or one per point; normals need not be oriented. -> (M,) in [floor, 1]."""
    points = np.asarray(points, dtype=np.float64)
    ray = np.asarray(centres, dtype=np.float64) - points
    ray /= np.linalg.norm(ray, axis=1, keepdims=True) + 1e-12
    cos = np.abs((np.asarray(normals, dtype=np.float64) * ray).sum(axis=1))
    return np.maximum(np.clip(cos, 0.0, 1.0) ** power, floor)


def fit(src_verts, faces, lm_idx=None, lm_pts=None, lm_w=None, cloud=None, cloud_n=None,
        data_mask=None, data_w=None, reg_w=None, schedule=DEFAULT_SCHEDULE, iters_per_stage=3, beta=1.0,
        max_dist=10.0, normal_cos=0.55, oriented=False, point_to_plane=False, max_tangent=None,
        eps=1e-6, verbose=False, cloud_w=None, lm_patch=None):
    """-> (X (N,3), info dict). All inputs in mm, one frame.

    oriented=True: `cloud_n` must face outward (toward the camera) and the
    source normals are made outward with `outward_sign`; the test is signed.
    data_w: optional per-vertex multiplier on the data term (Poisson-disk
    anchors in important regions follow the scan more tightly).
    reg_w: optional per-vertex multiplier on the shape-keeping term (below 1
    where the face moves and creases, so the skin may take more detail there).
    cloud_w: optional per-scan-point weight on the data term (angle_weights).
    lm_patch: optional list aligned with lm_idx; an entry that is an array of vertex indices constrains the
    MEAN of those vertices to the landmark instead of pinning the single vertex (no pucker), None keeps the pin."""
    x0 = np.asarray(src_verts, dtype=np.float64)
    n = len(x0)
    faces = np.asarray(faces, dtype=np.int64)
    L = geo.uniform_laplacian(n, faces)
    LtL = (L.T @ L).tocsr() if reg_w is None else (L.T @ sp.diags(np.asarray(reg_w, dtype=np.float64)) @ L).tocsr()
    rhs_reg = LtL @ x0

    lm_idx = np.asarray([] if lm_idx is None else lm_idx, dtype=np.int64)
    lm_pts = np.asarray(np.zeros((0, 3)) if lm_pts is None else lm_pts, dtype=np.float64)
    lm_w = np.ones(len(lm_idx)) if lm_w is None else np.asarray(lm_w, dtype=np.float64)
    keep = np.isfinite(lm_pts).all(axis=1) & (lm_w > 0)
    patches = None if lm_patch is None else [p for p, k in zip(lm_patch, keep) if k]
    lm_idx, lm_pts, lm_w = lm_idx[keep], lm_pts[keep], lm_w[keep]
    pinned = np.ones(len(lm_idx), dtype=bool) if patches is None else np.array([p is None for p in patches])
    d_lm = np.bincount(lm_idx[pinned], weights=lm_w[pinned], minlength=n)
    rhs_lm = np.zeros((n, 3))
    np.add.at(rhs_lm, lm_idx[pinned], lm_w[pinned][:, None] * lm_pts[pinned])
    A_patch = None
    if patches is not None and (~pinned).any():
        # E = w |mean(x[patch]) - L|^2  ->  matrix w a a' on the patch, right-hand side w a L (a = 1/m)
        pr, pc, pv = [], [], []
        for i in np.flatnonzero(~pinned):
            p = np.asarray(patches[i], dtype=np.int64)
            a = 1.0 / len(p)
            pr.append(np.repeat(p, len(p)))
            pc.append(np.tile(p, len(p)))
            pv.append(np.full(len(p) * len(p), lm_w[i] * a * a))
            np.add.at(rhs_lm, p, (lm_w[i] * a) * lm_pts[i][None, :])
        A_patch = sp.csr_matrix((np.concatenate(pv), (np.concatenate(pr), np.concatenate(pc))), shape=(n, n))

    has_cloud = cloud is not None and len(cloud) > 0
    if has_cloud:
        cloud = np.asarray(cloud, dtype=np.float64)
        tree = cKDTree(cloud)
        cn = cloud_normals(cloud) if cloud_n is None else np.asarray(cloud_n)
        on_rim = boundary_points(cloud, cn)
    mask = np.ones(n, dtype=bool) if data_mask is None else np.asarray(data_mask, dtype=bool)
    nsign = outward_sign(x0, faces) if oriented else 1.0

    x = x0.copy()
    history = []
    for alpha in schedule:
        for _ in range(iters_per_stage if has_cloud else 1):
            d_data = np.zeros(n)
            rhs_data = np.zeros((n, 3))
            n_acc = 0
            if has_cloud:
                dist, j = tree.query(x, distance_upper_bound=max_dist)
                ok = mask & np.isfinite(dist)
                ok[ok] &= ~on_rim[j[ok]]
                if normal_cos > 0 and ok.any():
                    vn = geo.vertex_normals(x, faces) * nsign
                    jj = np.where(ok, j, 0)
                    dots = (vn * cn[jj]).sum(axis=1)
                    ok &= (dots if oriented else np.abs(dots)) >= normal_cos
                target = np.zeros((n, 3))
                if point_to_plane and ok.any():
                    # onto the scan's tangent plane at the matched point, not
                    # onto the point, so vertices are not dragged sideways
                    # (standard point-to-plane ICP; on the first capture it
                    # measured about the same as point-to-point)
                    off = cloud[j[ok]] - x[ok]
                    along = (off * cn[j[ok]]).sum(axis=1)
                    if max_tangent is not None:
                        side = np.linalg.norm(off - along[:, None] * cn[j[ok]], axis=1)
                        ok[np.flatnonzero(ok)[side > max_tangent]] = False
                        along = along[side <= max_tangent]
                    target[ok] = x[ok] + along[:, None] * cn[j[ok]]
                else:
                    target[ok] = cloud[j[ok]]
                n_acc = int(ok.sum())
                bw = beta * (np.ones(n) if data_w is None else np.asarray(data_w, dtype=np.float64))
                if cloud_w is not None:
                    bw = bw * np.asarray(cloud_w, dtype=np.float64)[np.where(ok, j, 0)]
                d_data[ok] = bw[ok]
                rhs_data[ok] = bw[ok][:, None] * target[ok]
            A = alpha * LtL + sp.diags(d_lm + d_data + eps)
            if A_patch is not None:
                A = A + A_patch
            A = A.tocsc()
            solve = factorized(A)
            b = alpha * rhs_reg + rhs_lm + rhs_data + eps * x0
            x = np.column_stack([solve(b[:, k]) for k in range(3)])
            rec = {"alpha": alpha, "accepted": n_acc}
            if len(lm_idx):
                rec["lm_rms_mm"] = float(np.sqrt(np.mean(np.sum((x[lm_idx] - lm_pts) ** 2, axis=1))))
            if has_cloud and n_acc:
                rec["data_rms_mm"] = float(np.sqrt(np.mean(np.sum((x[ok] - target[ok]) ** 2, axis=1))))
            history.append(rec)
            if verbose:
                print("   nonrigid", rec)
    return x, {"history": history}


def cloud_to_mesh_distance(cloud, verts, faces, max_dist=20.0):
    """One-sided distance (mm) from each cloud point to the mesh, approximated
    by point-to-plane distance at the nearest vertex (exact enough at ~2 mm
    vertex spacing). Points farther than max_dist return inf (not covered)."""
    tree = cKDTree(verts)
    d, j = tree.query(cloud, distance_upper_bound=max_dist)
    vn = geo.vertex_normals(verts, faces)
    ok = np.isfinite(d)
    out = np.full(len(cloud), np.inf)
    out[ok] = np.abs(((cloud[ok] - verts[j[ok]]) * vn[j[ok]]).sum(axis=1))
    out[ok] = np.minimum(out[ok], d[ok])
    return out
