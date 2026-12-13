"""pipeline/smoothness.py: the lumpiness score reads curvature and noise correctly."""
import numpy as np
from scipy.spatial import ConvexHull

from pipeline import smoothness


def _sphere(r=50.0, n=1500, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.normal(size=(n, 3))
    P = r * P / np.linalg.norm(P, axis=1, keepdims=True)
    F = ConvexHull(P).simplices
    out = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    flip = (out * P[F].mean(axis=1)).sum(axis=1) < 0
    F[flip] = F[flip][:, ::-1]
    return P, F


def _grid(n=30, step=1.0):
    xs, ys = np.meshgrid(np.arange(n) * step, np.arange(n) * step)
    V = np.c_[xs.ravel(), ys.ravel(), np.zeros(n * n)]
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    F = np.r_[np.c_[a.ravel(), b.ravel(), d.ravel()], np.c_[a.ravel(), d.ravel(), c.ravel()]]
    return V, F


def test_sphere_curvature_is_one_over_radius():
    V, F = _sphere(r=50.0)
    H = smoothness.mean_curvature(V, F)
    assert abs(np.median(H) - 1 / 50.0) < 0.15 / 50.0


def test_plane_scores_zero():
    V, F = _grid()
    s = smoothness.score(V, F, mask=np.ones(len(V), dtype=bool))
    assert s["dihedral_std_deg"] < 1e-6
    assert s["curv_std_per_mm"] < 1e-9 and s["curv_robust_per_mm"] < 1e-9


def test_noise_raises_both_scores_and_scales_with_it():
    V, F = _grid()
    rng = np.random.default_rng(1)
    low = V + np.c_[np.zeros((len(V), 2)), rng.normal(0, 0.05, len(V))]
    high = V + np.c_[np.zeros((len(V), 2)), rng.normal(0, 0.3, len(V))]
    inner = np.zeros((30, 30), dtype=bool)
    inner[3:-3, 3:-3] = True
    inner = inner.ravel()
    a, b = smoothness.score(low, F, inner), smoothness.score(high, F, inner)
    assert a["curv_robust_per_mm"] > 0 and b["curv_robust_per_mm"] > 3 * a["curv_robust_per_mm"]
    assert b["dihedral_median_deg"] > 3 * a["dihedral_median_deg"]


def test_empty_mask_does_not_crash():
    V, F = _grid(5)
    assert smoothness.score(V, F, mask=np.zeros(len(V), dtype=bool))["n"] == 0


def test_bilateral_denoise_smooths_a_plane_and_keeps_a_crease():
    from pipeline import nonrigid
    rng = np.random.default_rng(3)
    xs, ys = np.meshgrid(np.arange(-12, 12.01, 0.8), np.arange(-12, 12.01, 0.8))
    flat = np.c_[xs.ravel(), ys.ravel(), np.zeros(xs.size)]
    noisy = flat + np.c_[np.zeros((len(flat), 2)), rng.normal(0, 0.3, len(flat))]
    out = nonrigid.denoise_cloud_bilateral(noisy, k=32, sigma_n=1.0)
    assert np.std(out[:, 2]) < 0.6 * np.std(noisy[:, 2])                  # a flat patch is smoothed
    ridge = np.c_[xs.ravel(), ys.ravel(), -0.8 * np.abs(xs.ravel())]      # a crease along y at x = 0
    apex = np.abs(ridge[:, 0]) < 0.5
    iso = nonrigid.denoise_cloud(ridge, k=32)
    bil = nonrigid.denoise_cloud_bilateral(ridge, k=32, sigma_n=0.3)
    err = lambda P: np.abs(P[apex, 2] - ridge[apex, 2]).mean()            # noqa: E731
    assert err(bil) < 0.6 * err(iso)                                       # the crease is rounded off less
    assert np.allclose(nonrigid.denoise_cloud_bilateral(flat[:10], k=32), flat[:10])   # fewer than k points: unchanged
