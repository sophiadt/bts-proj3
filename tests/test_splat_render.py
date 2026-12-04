"""splat/render.py: draw a trained Gaussian splat (.ply) from a COLMAP camera."""
import numpy as np

from splat import render

K = np.array([[100.0, 0, 32], [0, 100.0, 24], [0, 0, 1]])


def _splats(means, colours, opac=0.99, scale=0.01):
    n = len(means)
    C0 = 0.28209479177387814
    return dict(
        means=np.asarray(means, float),
        dc=(np.asarray(colours, float) - 0.5) / C0,
        opacity=np.full(n, opac),
        scales=np.full((n, 3), scale),
        quats=np.tile([1.0, 0, 0, 0], (n, 1)),
    )


def test_a_splat_lands_where_the_camera_projects_it():
    s = _splats([[0.1, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    img, alpha = render.render(s, K, np.eye(3), np.zeros(3), 64, 48, background=(0, 0, 0))
    y, x = np.unravel_index(np.argmax(alpha), alpha.shape)
    assert (x, y) == (42, 24)                                     # 32 + 100 * 0.1 / 1.0
    assert img[24, 42, 0] > 0.9 and img[24, 42, 1] < 0.05
    assert alpha[0, 0] < 1e-3


def test_the_nearer_splat_covers_the_farther_one():
    s = _splats([[0, 0, 2.0], [0, 0, 1.0]], [[0, 0, 1.0], [0, 1.0, 0]])
    img, _ = render.render(s, K, np.eye(3), np.zeros(3), 64, 48, background=(0, 0, 0))
    assert img[24, 32, 1] > 0.9 and img[24, 32, 2] < 0.05


def test_splats_behind_the_camera_are_ignored():
    s = _splats([[0, 0, -1.0]], [[1.0, 1.0, 1.0]])
    _, alpha = render.render(s, K, np.eye(3), np.zeros(3), 64, 48)
    assert alpha.max() == 0


def test_ply_round_trip(tmp_path):
    s = _splats([[0, 0, 1.0], [0.1, 0.2, 1.5]], [[0.2, 0.4, 0.6], [1, 1, 1]], opac=0.7, scale=0.02)
    render.save_ply(tmp_path / "a.ply", s)
    t = render.load_ply(tmp_path / "a.ply")
    for k in s:
        assert np.allclose(s[k], t[k], atol=1e-5), k


def test_view_dependent_colour_changes_with_viewing_side():
    """A degree-1 SH term along +x: brighter seen from one side than from the other."""
    s = _splats([[0, 0, 0.0]], [[0.5, 0.5, 0.5]])
    s["rest"] = np.zeros((1, 3, 3))
    s["rest"][0, :, 2] = 1.0                                   # SH index 3 is the x term (coefficient -C1 * x)
    out = []
    for cam_x in (-1.0, 1.0):                                  # camera at (cam_x, 0, -1) looking at the origin
        c = np.array([cam_x, 0, -1.0])
        f = -c / np.linalg.norm(c)
        rx = np.cross([0, 1.0, 0], f)
        rx /= np.linalg.norm(rx)
        R = np.stack([rx, np.cross(f, rx), f])
        img, _ = render.render(s, K, R, -R @ c, 64, 48, background=(0, 0, 0))
        out.append(img[24, 32, 0])
    assert abs(out[0] - out[1]) > 0.2


def test_depth_image_reads_the_splat_depth():
    s = _splats([[0, 0, 0.7]], [[1, 1, 1]], scale=0.05)
    D, alpha = render.depth_image(s, K, np.eye(3), np.zeros(3), 64, 48)
    assert alpha[24, 32] > 0.9 and abs(D[24, 32] - 0.7) < 1e-6


def test_shaded_depth_of_a_tilted_plane_is_darker_than_a_facing_one():
    ys, xs = np.mgrid[0:48, 0:64]
    alpha = np.ones((48, 64))
    flat = np.full((48, 64), 1.0)
    tilted = 1.0 + 0.02 * (xs - 32)                             # surface turned away from the camera
    a = render.shade_depth(flat, alpha, K, light_cam=(0, 0, -1.0))
    b = render.shade_depth(tilted, alpha, K, light_cam=(0, 0, -1.0))
    assert a[24, 32, 0] > b[24, 32, 0] + 0.05


def test_cloud_depth_keeps_the_nearest_point_and_fills_small_gaps():
    xs, ys = np.meshgrid(np.linspace(-0.05, 0.05, 40), np.linspace(-0.05, 0.05, 40))
    near = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 0.5)], 1)
    far = near + [0, 0, 0.2]
    D, cover = render.cloud_depth(np.vstack([far, near]), K, np.eye(3), np.zeros(3), 64, 48, radius_px=2)
    assert cover[24, 32] and abs(D[24, 32] - 0.5) < 1e-6
    assert not cover[2, 2]
