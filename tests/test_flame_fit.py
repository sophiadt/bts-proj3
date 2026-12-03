"""flame.fit: FLAME fitted to landmarks and a noisy scan."""
import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from scipy.spatial.transform import Rotation                     # noqa: E402

from flame.assets import embed                                   # noqa: E402
from flame.fit import FlameFit, fit_flame                        # noqa: E402
from tests.flame_toy import toy_embedding, toy_model             # noqa: E402

TRUE_SCALE = 1.05


def _synthetic(seed=3):
    m = toy_model()
    emb = toy_embedding(m)
    rng = np.random.default_rng(seed)
    beta = rng.normal(size=m.n_shape)
    R = Rotation.from_euler("y", 200, degrees=True).as_matrix()      # 180 + 20 degrees of yaw
    t = np.array([3.0, -5.0, 400.0])
    V = TRUE_SCALE * m.vertices(shape=beta) @ R.T + t
    lm = np.full((478, 3), np.nan)
    lm[emb.mp_index] = embed(V, m.faces, emb)
    valid = np.zeros(478, bool)
    valid[emb.mp_index] = True
    pts, _ = trimesh.sample.sample_surface(trimesh.Trimesh(V, m.faces, process=False), 5000, seed=seed)
    cloud = pts + rng.normal(scale=1.0, size=pts.shape)
    return m, emb, V, lm, valid, cloud


def test_recovers_similarity_and_shape():
    m, emb, V, lm, valid, cloud = _synthetic()
    f = fit_flame(m, emb, lm, valid, cloud, n_shape=10, n_expr=5)
    err = np.linalg.norm(f.verts - V, axis=1)
    assert np.median(err) < 1.0
    assert abs(f.scale - TRUE_SCALE) / TRUE_SCALE < 0.01
    assert "scan_mm" in f.info and "landmark_mm" in f.info


def test_ignores_invalid_landmarks():
    # 20 landmarks missing and 5 moved 50 mm, all flagged invalid: the moved ones
    # must have no pull at all, so the fit equals one where they were not moved.
    m, emb, V, lm, valid, cloud = _synthetic()
    valid[emb.mp_index[:25]] = False
    lm[emb.mp_index[:20]] = np.nan
    clean = fit_flame(m, emb, lm.copy(), valid, cloud, n_shape=10, n_expr=5)
    lm[emb.mp_index[20:25]] += 50.0
    moved = fit_flame(m, emb, lm, valid, cloud, n_shape=10, n_expr=5)
    assert np.abs(moved.verts - clean.verts).max() < 1e-6
    assert np.median(np.linalg.norm(moved.verts - V, axis=1)) < 1.5


def test_npz_roundtrip(tmp_path):
    m, emb, V, lm, valid, cloud = _synthetic()
    f = FlameFit(scale=1.1, R=np.eye(3), t=np.ones(3), shape=np.arange(3.0), expr=np.zeros(2),
                 pose=np.zeros((5, 3)), verts=V, info={"a": 1})
    p = tmp_path / "fit.npz"
    f.to_npz(p)
    g = FlameFit.from_npz(p)
    assert g.scale == 1.1 and np.allclose(g.verts, V) and np.allclose(g.shape, [0, 1, 2])
