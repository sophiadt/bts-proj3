"""Finer detail than FLAME's 5,023 vertices: one subdivision, then the lab
pipeline's detail pass (seen skin moved along its normals toward the scan,
clamped, faded near openings), reused unchanged."""
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from pipeline import detail as lab_detail


def subdivide(V, F, uv, uv_faces):
    """Midpoint subdivision of the mesh and its UV layout together.
    Face k's four children are rows 4k..4k+3 in both, so they stay matched."""
    if len(F) != len(uv_faces):
        raise ValueError("faces and uv_faces differ in count")
    V2, F2 = trimesh.remesh.subdivide(np.asarray(V), np.asarray(F))
    uv2, uvf2 = trimesh.remesh.subdivide(np.asarray(uv), np.asarray(uv_faces))
    if len(F2) != len(uvf2):
        raise AssertionError("subdivision changed face counts differently")
    return V2, F2, uv2, uvf2


def boundary_vertices(F):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    return np.unique(u[c == 1])


def add_detail(V, F, scan, seen_mm=3.0):
    """-> (V', info). seen = within seen_mm of the scan; rim distance is Euclidean
    to the nearest open-edge vertex (mouth and neck rims)."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F)
    d, _ = cKDTree(scan.cloud).query(V)
    seen = d < seen_mm
    rim = boundary_vertices(F)
    rim_dist = cKDTree(V[rim]).query(V)[0] if len(rim) else None
    V2, info = lab_detail.detail_pass(V, F, scan.cloud, scan.cloud_normals, seen, rim_dist)
    info = dict(info) if isinstance(info, dict) else {"detail": info}
    info["n_seen"] = int(seen.sum())
    return V2, info
