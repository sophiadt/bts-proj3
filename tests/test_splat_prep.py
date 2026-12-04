"""splat/prep.py: a record capture -> a masked, posed image set for Gaussian splatting."""
import numpy as np
import pytest

from splat import prep

K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])


def _rot(axis, deg):
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler(axis, deg, degrees=True).as_matrix()


def _blob(n=6000, seed=0):
    """A lumpy head-sized blob (mm) around the origin, so ICP has shape to lock on to."""
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    r = 90 + 12 * np.sin(3 * d[:, 0]) * np.cos(2 * d[:, 1]) + 8 * d[:, 2] ** 3
    return d * r[:, None] * np.array([0.8, 1.0, 0.9])


def test_unproject_inverts_projection():
    depth = np.full((480, 640), 0.5)                              # metres
    pts, ok = prep.unproject(depth, K)
    assert ok.all() and pts.shape == (480, 640, 3)
    assert np.allclose(pts[240, 320], [0, 0, 500.0])
    assert np.allclose(pts[240, 420, 0], 100 * 500 / 500.0)


def test_chained_icp_recovers_a_head_turn_without_landmarks():
    """Frames turning 0..60 degrees; each starts from the previous frame's pose."""
    head = _blob()
    poses_true = []
    clouds = []
    for k, yaw in enumerate(range(0, 61, 10)):
        R = _rot("y", yaw) @ _rot("x", 3 * np.sin(k))
        t = np.array([2.0 * k, -1.0 * k, 450.0])
        poses_true.append((R, t))
        P = head @ R.T + t
        clouds.append(P[P[:, 2] < t[2]])                           # the half facing the camera
    init = [poses_true[0]] + [None] * (len(clouds) - 1)
    poses, stats = prep.chain_icp(clouds, init, centre=np.zeros(3), radius=200.0, cut_y=None)
    for (R, t), (Rt, tt) in zip(poses, poses_true):
        ang = np.degrees(np.arccos(np.clip((np.trace(R.T @ Rt) - 1) / 2, -1, 1)))
        assert ang < 1.0 and np.linalg.norm(t - tt) < 2.0
    assert all(s["rms_mm"] < 1.0 for s in stats[1:])


def test_head_region_cuts_below_the_chin_and_far_points():
    P = np.array([[0, 0, 0], [0, 90, 0], [0, -120, 0], [300, 0, 0]], float)
    keep = prep.head_region(P, centre=np.zeros(3), radius=150.0, cut_y=60.0)
    assert keep.tolist() == [True, False, True, False]             # y down: +90 is below the chin cut


def test_colmap_files_round_trip(tmp_path):
    R = _rot("y", 30) @ _rot("x", 10)
    t = np.array([0.01, -0.02, 0.5])
    prep.write_colmap(tmp_path, K, 640, 480, ["a.png"], [(R, t)],
                      np.zeros((2, 3)), np.full((2, 3), 128, np.uint8))
    cams = (tmp_path / "cameras.txt").read_text().split("\n")
    assert any(ln.startswith("1 PINHOLE 640 480 500") for ln in cams)
    line = [ln for ln in (tmp_path / "images.txt").read_text().split("\n") if ln.endswith("a.png")][0]
    q = np.array(line.split()[1:5], float)
    tt = np.array(line.split()[5:8], float)
    from scipy.spatial.transform import Rotation
    Rq = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()     # COLMAP stores qw first
    assert np.allclose(Rq, R, atol=1e-6) and np.allclose(tt, t)
    assert len((tmp_path / "points3D.txt").read_text().strip().split("\n")) >= 2


def test_mask_keeps_the_head_not_the_wall():
    """A head-sized sphere at 0.45 m in front of a wall at 1.2 m."""
    h, w = 480, 640
    ys, xs = np.mgrid[0:h, 0:w]
    ray = np.stack([(xs - 320) / 500.0, (ys - 240) / 500.0, np.ones_like(xs, float)], axis=-1)
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    c = np.array([0, 0, 450.0])
    b = ray @ c
    disc = b ** 2 - (c @ c - 90.0 ** 2)
    hit = disc > 0
    dist = np.where(hit, b - np.sqrt(np.maximum(disc, 0)), 1200.0 / ray[..., 2])
    depth = (dist * ray[..., 2]) / 1000.0
    mask = prep.depth_mask(depth, K, np.eye(3), np.zeros(3), centre=c, radius=150.0, cut_y=None)
    assert mask[240, 320] and not mask[20, 20]
    assert abs(mask.mean() - hit.mean()) < 0.03


def test_head_region_cut_follows_the_heads_down_direction():
    """The phone stores frames sideways: the head's 'down' can be camera +X."""
    P = np.array([[0, 0, 0], [90, 0, 0], [-120, 0, 0], [0, 90, 0]], float)
    keep = prep.head_region(P, centre=np.zeros(3), radius=150.0, cut_y=60.0, down=(1.0, 0.0, 0.0))
    assert keep.tolist() == [True, False, True, True]


def test_refine_poses_pulls_a_slipped_stretch_back_onto_the_whole_head():
    """The chain slipped on one stretch of the turn (a side the tracker lost): re-fitted against
    the head fused from all the other frames, that stretch comes back."""
    head = _blob(n=9000)
    truth, clouds, drifted = [], [], []
    for k, yaw in enumerate(range(0, 91, 10)):
        R = _rot("y", yaw)
        t = np.array([0.0, 0.0, 450.0])
        truth.append((R, t))
        P = head @ R.T + t
        clouds.append(P[P[:, 2] < t[2] + 20])
        slip = k >= 7
        drifted.append((R @ _rot("x", 5.0 * slip), t + np.array([3.0 * slip, 0, 0])))
    fixed, _ = prep.refine_poses(clouds, drifted, centre=np.zeros(3), radius=200.0, passes=2, use=range(7))

    def err(poses):
        return max(np.degrees(np.arccos(np.clip((np.trace(R.T @ Rt) - 1) / 2, -1, 1)))
                   for (R, _), (Rt, _) in zip(poses, truth))
    assert err(drifted) > 4.0
    assert err(fixed) < 0.5 * err(drifted)
