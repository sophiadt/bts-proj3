"""How lumpy is a skin mesh? Two numbers that RMS residual cannot give.

A fit can sit within 0.6 mm of the scan on average and still read as modelled in clay,
because the error alternates in direction from vertex to vertex. Two scores catch that:

  curv_robust_per_mm  robust spread (1.4826 * MAD) of the per-vertex mean curvature (cotangent
                    Laplacian). Noise on a smooth surface raises it. Read this one: a plain std
                    is ruled by a few spiky vertices (the lab head's own std is 4x its robust spread).
  dihedral_median_deg median angle between the normals of neighbouring triangles (0 = flat);
                    the typical crease, so it is also robust.
  curv_std_per_mm, dihedral_std_deg  the plain spreads, for the record.

Compare a fit with the lab head at the same size (`s * lab skin`), which is smooth by
construction; the ratio is what to read. Curvature is per mm, so the two meshes must be in
the same units and scale. numpy and scipy only.
"""
import numpy as np
import scipy.sparse as sp


def _cot_laplacian(V, F):
    """-> (L (n,n) sparse so that (L @ V)[i] is the cotangent Laplacian of vertex i, area (n,)).
    `area` is the barycentric area (a third of each incident triangle)."""
    n = len(V)
    i0, i1, i2 = F[:, 0], F[:, 1], F[:, 2]
    p0, p1, p2 = V[i0], V[i1], V[i2]
    cross = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    tri_area = 0.5 * cross
    eps = 1e-12

    def cot(a, b, c):                                  # cotangent of the angle at a
        u, v = b - a, c - a
        return (u * v).sum(axis=1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), eps)

    c0, c1, c2 = cot(p0, p1, p2), cot(p1, p2, p0), cot(p2, p0, p1)
    # weight of edge (a,b) is 0.5 * cot of the angle opposite it
    I = np.r_[i1, i2, i2, i0, i0, i1]
    J = np.r_[i2, i1, i0, i2, i1, i0]
    W = 0.5 * np.r_[c0, c0, c1, c1, c2, c2]
    Wm = sp.coo_matrix((W, (I, J)), shape=(n, n)).tocsr()
    L = sp.diags(np.asarray(Wm.sum(axis=1)).ravel()) - Wm
    area = np.bincount(F.ravel(), weights=np.repeat(tri_area / 3.0, 3), minlength=n)
    return L, area


def mean_curvature(V, F):
    """Mean curvature per vertex, 1/unit: 1/r on a sphere of radius r with outward-wound faces."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    L, area = _cot_laplacian(V, F)
    lap = (L @ V) / np.maximum(2.0 * area, 1e-12)[:, None]      # = H * n (up to sign)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    return (lap * vn).sum(axis=1)


def dihedral_angles(V, F):
    """-> (angles in degrees (E,), edges (E,2)) over interior edges (shared by exactly 2 faces)."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    face = np.tile(np.arange(len(F)), 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, face = key[order], face[order]
    same = (key[1:] == key[:-1]).all(axis=1)
    a, b = face[:-1][same], face[1:][same]
    cos = np.clip((fn[a] * fn[b]).sum(axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(cos)), key[:-1][same]


def score(V, F, mask=None):
    """Lumpiness of a mesh, optionally over a vertex mask (leave out hole rims).
    -> {"curv_robust_per_mm", "curv_std_per_mm", "curv_p95_per_mm", "dihedral_median_deg",
        "dihedral_std_deg", "dihedral_p95_deg", "n"}."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    H = mean_curvature(V, F)
    ang, edges = dihedral_angles(V, F)
    if mask is None:
        mask = np.ones(len(V), dtype=bool)
    mask = np.asarray(mask, dtype=bool)
    em = mask[edges].all(axis=1)
    if not mask.any() or not em.any():
        return {"curv_robust_per_mm": None, "curv_std_per_mm": None, "curv_p95_per_mm": None,
                "dihedral_median_deg": None, "dihedral_std_deg": None, "dihedral_p95_deg": None, "n": 0}
    h = H[mask]
    return {"curv_robust_per_mm": float(1.4826 * np.median(np.abs(h - np.median(h)))),
            "curv_std_per_mm": float(np.std(h)), "curv_p95_per_mm": float(np.percentile(np.abs(h), 95)),
            "dihedral_median_deg": float(np.median(ang[em])), "dihedral_std_deg": float(np.std(ang[em])), "dihedral_p95_deg": float(np.percentile(ang[em], 95)),
            "n": int(mask.sum())}
