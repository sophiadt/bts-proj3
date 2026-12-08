"""Splats that ride on a mesh: each splat is bound to its nearest triangle, as in GaussianAvatars
(Qian et al. 2024), but bound after training rather than trained bound.

Per triangle: a frame (first edge, in-plane perpendicular, normal) at its centroid and a size
k = sqrt(area). A splat keeps its centre, rotation and size in that frame, so when the mesh
moves (jaw, expression, head turn) the splat moves, turns and grows with its triangle.
"""
from dataclasses import dataclass

import numpy as np
import trimesh

from splat.render import _rotations


@dataclass
class Binding:
    tri: np.ndarray          # (N,) triangle index
    local: np.ndarray        # (N,3) centre in the triangle's frame, in units of k
    rot: np.ndarray          # (N,3,3) splat rotation in the triangle's frame
    k: np.ndarray            # (N,) the triangle's size at bind time
    faces: np.ndarray        # (T,3) the mesh's faces


def _frames(V, F):
    """-> (centroid (T,3), frame (T,3,3) with columns e1, e2, n, size (T,))."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1 = b - a
    n = np.cross(e1, c - a)
    area2 = np.linalg.norm(n, axis=1)
    n /= np.maximum(area2, 1e-30)[:, None]
    e1 /= np.maximum(np.linalg.norm(e1, axis=1), 1e-30)[:, None]
    e2 = np.cross(n, e1)
    return (a + b + c) / 3.0, np.stack([e1, e2, n], axis=2), np.sqrt(0.5 * area2)


def _quat(Rm):
    """(N,3,3) -> (N,4) wxyz."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(Rm).as_quat()[:, [3, 0, 1, 2]]


def bind(s, V, F):
    """Bind splats (dict from splat.render.load_ply) to the nearest triangle of mesh (V, F)."""
    V, F = np.asarray(V, float), np.asarray(F)
    _, _, tri = trimesh.proximity.closest_point(trimesh.Trimesh(V, F, process=False), s["means"])
    c, M, k = _frames(V, F)
    c, M, k = c[tri], M[tri], k[tri]
    local = np.einsum("nji,nj->ni", M, s["means"] - c) / k[:, None]
    rot = np.einsum("nji,njk->nik", M, _rotations(s["quats"]))
    return Binding(tri=tri, local=local, rot=rot, k=k, faces=F)


def deform(b, s, V):
    """The splats placed on the mesh's new vertex positions V (same faces as at bind time)."""
    c, M, k = _frames(np.asarray(V, float), b.faces)
    c, M, k = c[b.tri], M[b.tri], k[b.tri]
    out = dict(s)
    out["means"] = c + np.einsum("nij,nj->ni", M, b.local) * k[:, None]
    out["quats"] = _quat(M @ b.rot)
    out["scales"] = s["scales"] * (k / b.k)[:, None]
    return out

