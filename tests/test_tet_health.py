"""rig/tet_health.py: tet orientation and quality from the faces of a tet mesh (the Maya reading itself needs a licence)."""
import numpy as np
import pytest

tet_health = pytest.importorskip("rig.tet_health")


def _regular_tet():
    p = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=float)       # a regular tetrahedron
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])                       # wound outward (checked below)
    # make every face point away from the centroid
    c = p.mean(axis=0)
    for i, f in enumerate(faces):
        n = np.cross(p[f[1]] - p[f[0]], p[f[2]] - p[f[0]])
        if np.dot(n, p[f].mean(axis=0) - c) < 0:
            faces[i] = f[::-1]
    return p, faces


def test_regular_tet_has_positive_volume_and_unit_quality_and_a_flipped_one_is_inverted():
    p, faces = _regular_tet()
    pts = np.vstack([p, p + 10.0])                                       # two copies, the second turned inside out
    good = faces
    bad = faces[:, ::-1] + 4
    groups = tet_health.tets_from_mesh(pts, np.vstack([good, bad]))
    assert groups.shape == (2, 4, 3)
    st = tet_health.tet_stats(pts, groups)
    assert st["tets"] == 2 and st["inverted"] == 1 and st["slivers"] == 0
    assert st["quality_p05"] < 0 < st["quality_median"] + 1.0
    only_good = tet_health.tet_stats(pts, tet_health.tets_from_mesh(pts, good))
    assert only_good["inverted"] == 0 and only_good["quality_median"] == pytest.approx(1.0, abs=1e-6)


def test_faces_that_do_not_group_into_tets_are_refused():
    assert tet_health.tets_from_mesh(np.zeros((5, 3)), np.array([[0, 1, 2], [0, 1, 2], [0, 1, 2], [0, 1, 2]])) is None   # 3 vertices, not 4
    assert tet_health.tets_from_mesh(np.zeros((5, 3)), np.array([[0, 1, 2]] * 5)) is None                               # not a multiple of 4


def test_a_flat_tet_is_a_sliver():
    p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.3, 0.3, 1e-4]], dtype=float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    c = p.mean(axis=0)
    for i, f in enumerate(faces):
        n = np.cross(p[f[1]] - p[f[0]], p[f[2]] - p[f[0]])
        if np.dot(n, p[f].mean(axis=0) - c) < 0:
            faces[i] = f[::-1]
    st = tet_health.tet_stats(p, tet_health.tets_from_mesh(p, faces))
    assert st["inverted"] == 0 and st["slivers"] == 1
