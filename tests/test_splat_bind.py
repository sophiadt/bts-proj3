"""splat/bind.py: splats ride on a mesh's triangles (position, rotation, size)."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("trimesh")                                   # splat.bind needs it; mayapy has none

from splat import bind                                           # noqa: E402


def _grid(n=6):
    """A bumpy square sheet, z up, triangles facing +z."""
    xs, ys = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    V = np.stack([xs.ravel(), ys.ravel(), 0.1 * np.sin(2 * xs.ravel()) * np.cos(ys.ravel())], 1)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            F += [[a, b, d], [a, d, c]]
    return V, np.array(F)


def _splats(seed=0, n=40):
    rng = np.random.default_rng(seed)
    return dict(
        means=np.c_[rng.uniform(-0.8, 0.8, (n, 2)), rng.uniform(0.05, 0.3, n)],
        dc=rng.normal(size=(n, 3)),
        opacity=rng.uniform(0.2, 0.9, n),
        scales=rng.uniform(0.01, 0.05, (n, 3)),
        quats=Rotation.random(n, random_state=seed).as_quat()[:, [3, 0, 1, 2]],
    )


def _same_rotation(qa, qb):
    return np.abs(np.abs((qa * qb).sum(1)) - 1).max() < 1e-6


def test_the_rest_mesh_gives_the_splats_back():
    V, F = _grid()
    s = _splats()
    b = bind.bind(s, V, F)
    t = bind.deform(b, s, V)
    assert np.allclose(t["means"], s["means"], atol=1e-9)
    assert _same_rotation(t["quats"], s["quats"])
    assert np.allclose(t["scales"], s["scales"])
    assert np.array_equal(t["dc"], s["dc"])


def test_moving_the_mesh_rigidly_moves_the_splats_the_same_way():
    V, F = _grid()
    s = _splats()
    b = bind.bind(s, V, F)
    R = Rotation.from_euler("xyz", [20, -35, 50], degrees=True).as_matrix()
    T = np.array([0.3, -2.0, 5.0])
    t = bind.deform(b, s, V @ R.T + T)
    assert np.allclose(t["means"], s["means"] @ R.T + T, atol=1e-9)
    want = (Rotation.from_matrix(R) * Rotation.from_quat(s["quats"][:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
    assert _same_rotation(t["quats"], want)
    assert np.allclose(t["scales"], s["scales"])


def test_growing_the_mesh_grows_the_splats():
    V, F = _grid()
    s = _splats()
    b = bind.bind(s, V, F)
    t = bind.deform(b, s, 2.0 * V)
    assert np.allclose(t["scales"], 2.0 * s["scales"])
    assert np.allclose(t["means"], 2.0 * s["means"], atol=1e-9)


def test_a_local_bend_moves_only_the_splats_on_it():
    V, F = _grid()
    s = _splats()
    b = bind.bind(s, V, F)
    V2 = V.copy()
    moved = V[:, 0] > 0.5
    V2[moved, 2] += 0.4
    t = bind.deform(b, s, V2)
    shift = np.linalg.norm(t["means"] - s["means"], axis=1)
    far = s["means"][:, 0] < -0.2
    assert far.any() and np.allclose(shift[far], 0, atol=1e-9)
    assert shift[s["means"][:, 0] > 0.7].min() > 0.1
