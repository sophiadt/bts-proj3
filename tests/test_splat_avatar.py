"""splat/avatar.py: placing an existing FLAME fit onto a new recording."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("trimesh")                                   # splat.bind needs it; mayapy has none

from splat import avatar                                         # noqa: E402


def _dome(n=30):
    u, v = np.meshgrid(np.linspace(-1.2, 1.2, n), np.linspace(-1.2, 1.2, n))
    V = np.stack([u.ravel(), v.ravel(), 0.6 * np.exp(-(u.ravel() ** 2 + 2 * v.ravel() ** 2))], 1) * 80
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
            F += [[a, b, d], [a, d, c]]
    return V, np.array(F)


def test_align_recovers_a_similarity_from_rough_landmarks_and_a_cloud():
    V, F = _dome()
    R = Rotation.from_euler("xyz", [10, -25, 5], degrees=True).as_matrix()
    s, t = 1.07, np.array([5.0, -12.0, 420.0])
    target = s * V @ R.T + t
    rng = np.random.default_rng(1)
    idx = rng.choice(len(V), 12, replace=False)
    lm = target[idx] + rng.normal(scale=3.0, size=(12, 3))          # landmarks a few mm off
    cloud = target[rng.choice(len(V), 600, replace=False)]
    s2, R2, t2 = avatar.align(V, F, V[idx], lm, cloud)
    err = np.linalg.norm(s2 * V @ R2.T + t2 - target, axis=1)
    assert err.max() < 1.0
