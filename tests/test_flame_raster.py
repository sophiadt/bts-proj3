"""flame.raster: projection, z-buffer, textured render."""
import numpy as np
import pytest

pytest.importorskip("trimesh")

from flame.raster import Camera, render_textured, zbuffer        # noqa: E402

K = np.array([[500.0, 0, 160], [0, 500.0, 120], [0, 0, 1]])


def _cam():
    return Camera(K=K, R=np.eye(3), t=np.zeros(3), width=320, height=240)


def _quad(z, half=80.0):
    V = np.array([[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]], float)
    return V, np.array([[0, 1, 2], [0, 2, 3]])


def test_project_principal_point():
    uv, z = _cam().project(np.array([[0.0, 0.0, 300.0]]))
    assert np.allclose(uv, [[160, 120]]) and np.allclose(z, [300])


def test_zbuffer_nearest_wins():
    Va, Fa = _quad(400.0)
    Vb, Fb = _quad(300.0, half=20.0)
    V = np.vstack([Va, Vb])
    F = np.vstack([Fa, Fb + 4])
    depth, fid, bary = zbuffer(V, F, _cam())
    assert np.isclose(depth[120, 160], 300.0)
    assert fid[120, 160] in (2, 3)
    assert np.isclose(depth[120, 100], 400.0)          # big quad only (it spans x 60..260)
    assert fid[120, 100] in (0, 1)
    assert fid[0, 0] == -1 and np.isinf(depth[0, 0])
    assert np.allclose(bary[120, 160].sum(), 1.0)


def test_render_samples_texture():
    V, F = _quad(300.0, half=200.0)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    tex = np.zeros((64, 64, 3), np.uint8)
    tex[:, :32] = (255, 0, 0)            # left half of the texture red, right half blue
    tex[:, 32:] = (0, 0, 255)
    img = render_textured(V, F, uv, F, tex, _cam())
    assert img[120, 40, 0] > 200 and img[120, 40, 2] < 50     # image left = u < 0.5
    assert img[120, 280, 2] > 200 and img[120, 280, 0] < 50


def _ball():
    import trimesh
    ico = trimesh.creation.icosphere(subdivisions=2, radius=60.0)
    V = np.asarray(ico.vertices) + [0, 0, 400.0]
    F = np.asarray(ico.faces)
    uv = np.full((len(V), 2), 0.5)
    return V, F, uv


def test_smooth_shading_has_no_facet_steps():
    """Per-vertex normals: the shade changes gradually across a coarse sphere;
    flat per-face normals jump at every edge."""
    V, F, uv = _ball()
    grey = np.full((2, 2, 3), 200, np.uint8)
    light = (0.3, 0.4, -1.0)
    flat = render_textured(V, F, uv, F, grey, _cam(), light_dir=light, smooth=False)[..., 0].astype(float)
    soft = render_textured(V, F, uv, F, grey, _cam(), light_dir=light, smooth=True)[..., 0].astype(float)
    row = slice(100, 140)
    cols = slice(110, 210)
    jump = lambda img: np.percentile(np.abs(np.diff(img[row, cols], axis=1)), 99)
    assert jump(soft) < 0.5 * jump(flat)


def test_supersampling_keeps_size_and_softens_the_edge():
    V, F, uv = _ball()
    grey = np.full((2, 2, 3), 0, np.uint8)
    img = render_textured(V, F, uv, F, grey, _cam(), ssaa=3)
    assert img.shape == (240, 320, 3)
    edge = img[120, :, 0]
    assert ((edge > 10) & (edge < 245)).any()          # partial-coverage pixels on the silhouette
