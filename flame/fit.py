"""FLAME fitted to a capture: landmarks plus the merged scan, coarse to fine.

Stages (scipy least_squares, soft_l1 loss):
  a. similarity only, landmarks only (from a closed-form Umeyama start);
  b. + shape[:n_shape], jaw and neck pose, landmarks and scan;
  c. + expression[:n_expr].
The scan term matches cloud points to their closest point on the current mesh
(fixed per outer iteration, ICP style), trimmed beyond TRIM_MM. Shape and
expression are FLAME's unit-variance coefficients with Gaussian priors.
"""
from dataclasses import dataclass, field

import numpy as np
import trimesh
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from core.similarity import similarity_transform
from flame.assets import embed

TRIM_MM = 10.0
MAX_CLOUD = 20000
OUTER_ITERS = 50        # most; stops once the mean matched distance improves < OUTER_TOL
OUTER_TOL = 0.005
F_SCALE_MM = 2.0
W_SHAPE = 0.03          # prior weights, times sqrt(number of data residuals)
W_EXPR = 0.05
W_POSE = 0.1
W_LANDMARKS = 1.0     # landmark term's total weight relative to the scan term's
MAX_NFEV = 200


@dataclass
class FlameFit:
    scale: float
    R: np.ndarray
    t: np.ndarray
    shape: np.ndarray
    expr: np.ndarray
    pose: np.ndarray
    verts: np.ndarray
    info: dict = field(default_factory=dict)

    def to_npz(self, path):
        np.savez(path, scale=self.scale, R=self.R, t=self.t, shape=self.shape, expr=self.expr,
                 pose=self.pose, verts=self.verts)

    @classmethod
    def from_npz(cls, path):
        with np.load(path, allow_pickle=False) as z:
            return cls(scale=float(z["scale"]), R=z["R"], t=z["t"], shape=z["shape"], expr=z["expr"],
                       pose=z["pose"], verts=z["verts"])


class _Params(object):
    """x = [log scale, rotvec(3), t(3), shape(S), jaw(3), neck(3), expr(E)]; R = R0 @ rot(rotvec)."""

    def __init__(self, R0, n_shape, n_expr):
        self.R0, self.S, self.E = R0, n_shape, n_expr
        self.n = 7 + n_shape + 6 + n_expr
        self.sl_shape = slice(7, 7 + n_shape)
        self.sl_jaw = slice(7 + n_shape, 10 + n_shape)
        self.sl_neck = slice(10 + n_shape, 13 + n_shape)
        self.sl_expr = slice(13 + n_shape, self.n)

    def unpack(self, x):
        pose = np.zeros((5, 3))
        pose[1], pose[2] = x[self.sl_neck], x[self.sl_jaw]
        R = self.R0 @ Rotation.from_rotvec(x[1:4]).as_matrix()
        return np.exp(x[0]), R, x[4:7], x[self.sl_shape], x[self.sl_expr], pose


def _mesh(model, P, x):
    s, R, t, shape, expr, pose = P.unpack(x)
    return s * model.vertices(shape=shape, expr=expr, pose=pose) @ R.T + t


def _correspond(V, faces, cloud):
    """Closest point on the mesh for each cloud point -> (face index, bary, distance)."""
    tm = trimesh.Trimesh(V, faces, process=False)
    pts, dist, tri = trimesh.proximity.closest_point(tm, cloud)
    bary = trimesh.triangles.points_to_barycentric(V[faces[tri]], pts)
    return tri, bary, dist


def fit_flame(model, emb, landmarks, valid, cloud, n_shape=100, n_expr=50, seed=0):
    n_shape, n_expr = min(n_shape, model.n_shape), min(n_expr, model.n_expr)
    lm = np.asarray(landmarks, dtype=np.float64)
    ok = np.asarray(valid, dtype=bool)[emb.mp_index] & np.isfinite(lm[emb.mp_index]).all(axis=1)
    if ok.sum() < 6:
        raise ValueError("only {0} usable landmarks in the embedding; need 6".format(int(ok.sum())))
    lm_dst = lm[emb.mp_index][ok]
    rng = np.random.default_rng(seed)
    cloud = np.asarray(cloud, dtype=np.float64)
    if len(cloud) > MAX_CLOUD:
        cloud = cloud[rng.choice(len(cloud), MAX_CLOUD, replace=False)]

    src = embed(model.v_template, model.faces, emb)[ok]
    s0, R0, t0 = similarity_transform(src, lm_dst)
    P = _Params(np.asarray(R0), n_shape, n_expr)
    x = np.zeros(P.n)
    x[0], x[4:7] = np.log(s0), t0
    F = model.faces

    def lm_res(V):
        return (embed(V, F, emb)[ok] - lm_dst).ravel()

    info = {}

    def solve(x, free, corr):
        n_scan = 0 if corr is None else 3 * len(corr[0])
        # landmarks and scan carry equal total weight, whatever their counts
        w_lm = W_LANDMARKS * np.sqrt(n_scan / lm_dst.size) if n_scan else 1.0
        w = np.sqrt(lm_dst.size + n_scan)

        def res(xf):
            xx = x.copy()
            xx[free] = xf
            V = _mesh(model, P, xx)
            parts = [w_lm * lm_res(V)]
            if corr is not None:
                tri, bary, cl = corr
                parts.append((np.einsum("nk,nkj->nj", bary, V[F[tri]]) - cl).ravel())
            parts.append(W_SHAPE * w * xx[P.sl_shape][free[P.sl_shape]] if free[P.sl_shape].any() else [])
            parts.append(W_EXPR * w * xx[P.sl_expr][free[P.sl_expr]] if free[P.sl_expr].any() else [])
            pose = np.r_[xx[P.sl_jaw], xx[P.sl_neck]]
            parts.append(W_POSE * w * pose if free[P.sl_jaw].any() else [])
            return np.concatenate([np.ravel(p) for p in parts])

        r = least_squares(res, x[free], loss="soft_l1", f_scale=F_SCALE_MM, x_scale="jac", max_nfev=MAX_NFEV)
        out = x.copy()
        out[free] = r.x
        return out

    free = np.zeros(P.n, dtype=bool)
    free[:7] = True
    x = solve(x, free, None)
    stages = [("shape", [P.sl_shape, P.sl_jaw, P.sl_neck]), ("expr", [P.sl_expr])]
    for name, slices in stages:
        for sl in slices:
            free[sl] = True
        last = np.inf
        for it in range(OUTER_ITERS):
            V = _mesh(model, P, x)
            tri, bary, dist = _correspond(V, F, cloud)
            keep = dist < TRIM_MM
            now = float(dist[keep].mean())
            if now > last * (1 - OUTER_TOL):
                break
            last = now
            x = solve(x, free, (tri[keep], bary[keep], cloud[keep]))
        info.setdefault("outer_iters", {})[name] = it + 1
        info[name] = _report(model, P, x, emb, ok, lm_dst, cloud)

    s, R, t, shape, expr, pose = P.unpack(x)
    V = _mesh(model, P, x)
    info.update(_report(model, P, x, emb, ok, lm_dst, cloud))
    return FlameFit(scale=float(s), R=R, t=np.asarray(t), shape=np.asarray(shape), expr=np.asarray(expr),
                    pose=pose, verts=V, info=info)


def _report(model, P, x, emb, ok, lm_dst, cloud):
    V = _mesh(model, P, x)
    le = np.linalg.norm(embed(V, model.faces, emb)[ok] - lm_dst, axis=1)
    _, _, d = _correspond(V, model.faces, cloud)
    return {"landmark_mm": {"median": float(np.median(le)), "p90": float(np.percentile(le, 90))},
            "scan_mm": {"median": float(np.median(d)), "p90": float(np.percentile(d, 90))}}
