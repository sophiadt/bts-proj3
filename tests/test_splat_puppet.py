"""splat/puppet.py: FLAME expression, jaw and head pose tracked per video frame, shape held fixed."""
import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from scipy.spatial.transform import Rotation                     # noqa: E402

from flame.assets import embed                                   # noqa: E402
from flame.fit import FlameFit                                   # noqa: E402
from splat import puppet                                         # noqa: E402
from tests.flame_toy import toy_embedding, toy_model             # noqa: E402


def _base(m):
    R = Rotation.from_euler("y", 180, degrees=True).as_matrix()
    shape = np.random.default_rng(0).normal(size=m.n_shape)
    t = np.array([0.0, 0.0, 450.0])
    V = 0.95 * m.vertices(shape=shape) @ R.T + t
    return FlameFit(scale=0.95, R=R, t=t, shape=shape, expr=np.zeros(m.n_expr), pose=np.zeros((5, 3)), verts=V)


def _frame(m, emb, base, expr, jaw, yaw_deg, shift, seed=0):
    pose = np.zeros((5, 3))
    pose[2] = jaw
    R = Rotation.from_euler("y", yaw_deg, degrees=True).as_matrix() @ base.R
    V = base.scale * m.vertices(shape=base.shape, expr=expr, pose=pose) @ R.T + base.t + shift
    lm = np.full((478, 3), np.nan)
    lm[emb.mp_index] = embed(V, m.faces, emb)
    rng = np.random.default_rng(seed)
    pts, _ = trimesh.sample.sample_surface(trimesh.Trimesh(V, m.faces, process=False), 4000, seed=seed)
    return V, lm, pts + rng.normal(scale=0.5, size=pts.shape)


def test_track_frame_recovers_expression_jaw_and_head_pose():
    m = toy_model()
    emb = toy_embedding(m)
    base = _base(m)
    expr = np.array([1.2, -0.8, 0.5, 0.0, 0.3])
    V, lm, cloud = _frame(m, emb, base, expr, jaw=[0.15, 0, 0], yaw_deg=8, shift=[4.0, -2.0, 6.0])
    f = puppet.track_frame(m, emb, base, lm, cloud)
    assert np.median(np.linalg.norm(f.verts - V, axis=1)) < 0.7
    assert f.scale == base.scale and np.array_equal(f.shape, base.shape)


def test_track_frame_starts_from_the_previous_frame_and_stays_put_when_nothing_moved():
    m = toy_model()
    emb = toy_embedding(m)
    base = _base(m)
    V, lm, cloud = _frame(m, emb, base, np.zeros(m.n_expr), jaw=[0, 0, 0], yaw_deg=0, shift=[0, 0, 0])
    f = puppet.track_frame(m, emb, base, lm, cloud, prev=base)
    assert np.abs(f.verts - V).max() < 0.5
