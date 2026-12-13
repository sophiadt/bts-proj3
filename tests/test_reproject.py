"""tools/reproject.py: the capture camera, orthographic flattening and the distortion table."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import reproject as rp                                           # noqa: E402
from pipeline import capture as cap, rigid                       # noqa: E402

META = {"fx": 2743.76, "fy": 2743.76, "cx": 2024.3, "cy": 1518.4, "intrinsics_ref_width": 4032,
        "intrinsics_ref_height": 3024, "lens_distortion_center_x": 2024.3, "lens_distortion_center_y": 1518.4}


def test_photo_k_scales_with_the_photo_width():
    K = rp.photo_K(META, 2016)
    assert K[0, 0] == pytest.approx(2743.76 / 2) and K[0, 2] == pytest.approx(2024.3 / 2) and K[2, 2] == 1.0


def test_camera_from_alignment_inverts_to_fit_frame():
    """A camera-frame point, carried into the fit frame the way merge_views does, projects back to
    exactly K p / z."""
    rng = np.random.default_rng(0)
    R = Rotation.from_rotvec(rng.normal(size=3) * 0.3).as_matrix()
    t = rng.normal(size=3) * 50
    p_cam = np.c_[rng.normal(size=8) * 40, rng.normal(size=8) * 50, 350 + rng.normal(size=8) * 20]
    fit = rigid.to_fit_frame(cap.to_template(p_cam), R, t)
    K = rp.photo_K(META, 4032)
    cam = rp.camera_from_alignment(R, t, K, 4032, 3024)
    uv = cam.project(fit)[0]
    want = np.c_[K[0, 0] * p_cam[:, 0] / p_cam[:, 2] + K[0, 2], K[1, 1] * p_cam[:, 1] / p_cam[:, 2] + K[1, 2]]
    assert np.allclose(uv, want, atol=1e-6)


def test_orthographic_matches_perspective_at_the_reference_depth_and_not_elsewhere():
    z0 = 350.0
    V = np.array([[30.0, 10.0, z0], [30.0, 10.0, z0 + 60.0], [30.0, 10.0, z0 - 40.0]])
    flat = rp.orthographic_vertices(V, z0)
    assert np.allclose(flat[:, 2], V[:, 2])                             # depth kept for the z-buffer
    u_persp = 1000.0 * V[:, 0] / V[:, 2]
    u_orth = 1000.0 * flat[:, 0] / flat[:, 2]                           # what a perspective camera draws of it
    assert u_orth[0] == pytest.approx(u_persp[0])
    assert np.allclose(u_orth, 1000.0 * 30.0 / z0)                      # the same at every depth: orthographic
    assert u_persp[1] < u_persp[0] < u_persp[2]                         # perspective shrinks what is farther


def test_distortion_table_is_identity_when_flat_and_radial_when_not():
    flat = dict(META, lens_distortion_lookup=[0.0] * 10)
    uv = np.array([[100.0, 200.0], [3900.0, 2900.0]])
    assert np.allclose(rp.Distortion(flat).apply(uv), uv)
    m = dict(META, lens_distortion_lookup=[0.01] * 10)
    d = rp.Distortion(m)
    p = np.array([[2024.3 + 500.0, 1518.4]])
    assert d.apply(p)[0, 0] == pytest.approx(2024.3 + 505.0)             # 1% farther out
    assert d.shift_px(p)[0] == pytest.approx(5.0)
    assert d.shift_px(np.array([[2024.3, 1518.4]]))[0] == pytest.approx(0.0)


def test_render_is_deterministic_and_marks_the_surface():
    V = np.array([[-20.0, -20.0, 350.0], [20.0, -20.0, 350.0], [0.0, 20.0, 350.0]])
    F = np.array([[0, 2, 1]])
    cam = rp.camera_from_alignment(np.eye(3), np.zeros(3), np.array([[500.0, 0, 50], [0, 500.0, 50], [0, 0, 1]]), 100, 100)
    cam.R, cam.t = np.eye(3), np.zeros(3)
    a, ma, _ = rp.render(V, F, cam)
    b, mb, _ = rp.render(V, F, cam)
    assert np.array_equal(a, b) and np.array_equal(ma, mb) and ma.any() and not ma.all()
