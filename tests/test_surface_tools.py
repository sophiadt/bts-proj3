"""tools/synthetic_bumps.py, tools/heatmap.py, tools/blink.py: the building blocks do what they say."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import blink                                                     # noqa: E402
import heatmap                                                   # noqa: E402
import synthetic_bumps as sb                                     # noqa: E402


def _plane(n=61, step=1.0, z=0.0):
    """A flat grid facing -Z (wound so the outward normal is -Z): -> (V, F)."""
    xs, ys = np.meshgrid((np.arange(n) - n // 2) * step, (np.arange(n) - n // 2) * step)
    V = np.c_[xs.ravel(), ys.ravel(), np.full(n * n, z)]
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    F = np.r_[np.c_[a.ravel(), d.ravel(), b.ravel()], np.c_[a.ravel(), c.ravel(), d.ravel()]]
    return V, F


def test_gaussian_bump_peaks_at_its_height_along_the_normal():
    V, _F = _plane()
    n = np.tile([0.0, 0.0, -1.0], (len(V), 1))
    X, d = sb.gaussian_bumps(V, n, [np.array([0.0, 0.0, 0.0])], [2.0], 2.5)
    assert d.max() == pytest.approx(2.0, abs=1e-9)
    assert X[np.argmax(d), 2] == pytest.approx(-2.0, abs=1e-9)
    assert d[np.linalg.norm(V[:, :2], axis=1) > 12].max() < 0.01        # gone beyond ~5 sigma


def test_ridge_profile_is_constant_along_and_gaussian_across():
    V, _F = _plane()
    d = sb.ridge_profile(V, np.array([0.0, -10.0, 0.0]), np.array([0.0, 10.0, 0.0]), 1.0, 1.5)
    on = np.isclose(V[:, 0], 0) & (np.abs(V[:, 1]) <= 10)
    assert np.allclose(d[on], 1.0)
    assert d[np.isclose(V[:, 0], 3.0) & np.isclose(V[:, 1], 0)][0] == pytest.approx(np.exp(-0.5 * (3 / 1.5) ** 2))


def test_cast_hits_a_plane_at_the_right_distance_and_noise_runs_along_the_ray():
    V, F = _plane(z=0.0)
    origin = np.array([0.0, 0.0, -sb.DISTANCE_MM])
    o, dirs = sb.make_rays(origin, 20.0, 20.0)
    pts, idx = sb.cast(V, F, o, dirs, max_dist=2 * sb.DISTANCE_MM)
    assert len(pts) > 100 and np.allclose(pts[:, 2], 0.0, atol=1e-6)
    noisy, _n = sb.scan(pts, idx, dirs, o, sigma=1.0, seed=3)
    moved = noisy - pts
    along = np.einsum("ij,ij->i", moved, dirs[idx])
    assert np.allclose(np.linalg.norm(moved, axis=1), np.abs(along), atol=1e-9)        # only along the ray
    assert abs(np.std(along) - 1.0) < 0.15
    clean, _n = sb.scan(pts, idx, dirs, o, sigma=0.0, seed=3)
    assert np.array_equal(clean, pts)


def test_cast_drops_rays_that_land_on_the_inside_of_a_surface():
    V, F = _plane()
    back = F[:, ::-1]                       # wound the other way: the front is now the "inside"
    o, dirs = sb.make_rays(np.array([0.0, 0.0, -sb.DISTANCE_MM]), 10.0, 10.0)
    pts, _idx = sb.cast(V, back, o, dirs)
    # a lone open plane has no centroid to say which way is out, so outward_sign picks one side;
    # either all hits are kept or none are: never a mix
    assert len(pts) in (0, len(sb.cast(V, F, o, dirs)[0]))


def test_recovery_is_one_for_an_exact_feature_and_zero_for_none():
    V, _F = _plane()
    n = np.tile([0.0, 0.0, -1.0], (len(V), 1))
    Xb, d = sb.gaussian_bumps(V, n, [np.zeros(3)], [1.0], 2.5)
    mask = d > 0.5
    assert sb.recovery(Xb, V, n, d, mask) == pytest.approx(1.0)
    assert sb.recovery(V, V, n, d, mask) == pytest.approx(0.0)


def test_heatmap_error_is_distance_to_the_nearest_scan_point_and_unseen_is_zero():
    cloud = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    X = np.array([[0.0, 0.0, 2.0], [10.0, 0.0, 9.0], [50.0, 0.0, 0.0]])
    err, seen, d = heatmap.vertex_error(X, cloud)
    assert np.allclose(d, [2.0, 9.0, 40.0])
    assert seen.tolist() == [True, False, False]                        # beyond UNSEEN_MM
    assert err.tolist() == [2.0, 0.0, 0.0]


def test_blink_writes_a_two_frame_gif(tmp_path):
    from PIL import Image
    Image.new("RGB", (40, 30), (200, 0, 0)).save(tmp_path / "a.png")
    Image.new("RGB", (80, 60), (0, 0, 200)).save(tmp_path / "b.png")
    out = blink.blink(tmp_path / "a.png", tmp_path / "b.png", tmp_path / "o.gif", ms=100)
    with Image.open(out) as g:
        assert g.n_frames == 2 and g.size == (40, 30)


def test_heldout_summary_and_distances():
    import heldout
    fixture = {"vertex": [0, 1, 2]}
    X = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0]])
    lm = np.array([[0.0, 0, 3.0], [1.0, 0, 0.0], [2.0, 4.0, 0.0]])
    d = heldout.distances(X, fixture, lm, np.array([0, 1, 2]))
    assert np.allclose(d, [3.0, 0.0, 4.0])
    s = heldout.summary(d)
    assert s["n"] == 3 and s["median_mm"] == 3.0 and s["rms_mm"] == pytest.approx(np.sqrt(25 / 3))


def test_widths_extent_and_pair_measure():
    import widths
    mask = np.zeros((100, 120), dtype=bool)
    mask[20:81, 30:91] = True                                   # rows (y) 20..80, columns (x) 30..90
    assert widths.extent(mask, 60) == (20.0, 80.0)
    assert widths.extent(mask, 5) is None
    lm = np.full((478, 2), np.nan)
    lm[10] = [60.0, 25.0]                                      # (x, y): the landmark pair's y gives the width
    lm[11] = [60.0, 75.0]
    out = widths.pair_measure(lm, (10, 11), mask, None, mm_per_px=0.5)
    assert out["photo_mm"] == pytest.approx(25.0)               # 50 px
    assert out["silhouette_mm"] == pytest.approx(30.0)          # 60 px
    assert out["silhouette_minus_photo_mm"] == pytest.approx(5.0)
    assert out["side_gap_mm"] == {"low_y": pytest.approx(2.5), "high_y": pytest.approx(2.5)}   # reaches 5 px past each


def test_anchor_coverage_fractions_are_exact():
    import anchor_coverage as ac
    st = np.array([0, 0, 1, 2, 2, 2])                          # seen, seen, band, unseen x3
    lists = [(np.array([0, 2, 3]), np.array([1.0, 0.5, 0.5])), (np.array([4, 5, 1]), np.array([0.2, 0.0, 0.8]))]
    c = ac.coverage(lists, st)
    assert c["n"] == 5                                          # the weight-0 pair is not counted
    assert c["seen_frac"] == pytest.approx(2 / 5) and c["band_frac"] == pytest.approx(1 / 5) and c["unseen_frac"] == pytest.approx(2 / 5)
    assert c["seen_weighted_frac"] == pytest.approx(1.8 / 3.0)
    assert c["unseen_weighted_frac"] == pytest.approx(0.7 / 3.0)
    att = {"a": {"meshes": ["|skin", "|muscle"], "maps": {"0": {"vertex": [1], "weight": [1.0]}}},
           "b": {"meshes": ["|skin", "|muscle"], "maps": {"0": {"vertex": [2, 3], "weight": [0.5, 0.5]}}},
           "c": {"meshes": ["|muscle", "|skull"], "maps": {"0": {"vertex": [9], "weight": [1.0]}}}}
    got = ac.anchors_on_skin(att, skin="skin")
    assert list(got) == ["muscle"] and sum(len(v[0]) for v in got["muscle"]) == 3
    assert ac.body_class("polySurface4") == "fat" and ac.body_class("middleres_Jaw") == "bone" and ac.body_class("middleres_Frontalis") == "muscle"


def _grid_mesh(n=21, step=1.0):
    xs, ys = np.meshgrid((np.arange(n) - n // 2) * step, (np.arange(n) - n // 2) * step)
    V = np.c_[xs.ravel(), ys.ravel(), np.zeros(n * n)]
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    F = np.r_[np.c_[a.ravel(), d.ravel(), b.ravel()], np.c_[a.ravel(), c.ravel(), d.ravel()]]
    return V, F


def test_vertex_rings_and_angle_weights():
    from pipeline import nonrigid
    V, F = _grid_mesh(7)
    centre = 3 * 7 + 3
    r1 = nonrigid.vertex_rings(len(V), F, 1)
    assert centre in r1[centre] and 5 <= len(r1[centre]) <= 7                    # itself and its neighbours
    assert len(nonrigid.vertex_rings(len(V), F, 2)[centre]) > len(r1[centre])
    cam = np.array([0.0, 0.0, -350.0])
    pts = np.zeros((3, 3))
    normals = np.array([[0, 0, -1.0], [1.0, 0, 0], [0, np.sin(np.radians(60)), -np.cos(np.radians(60))]])
    w1 = nonrigid.angle_weights(pts, normals, cam, 1.0)
    assert w1[0] == pytest.approx(1.0) and w1[1] == pytest.approx(0.05)         # square on; grazing hits the floor
    assert w1[2] == pytest.approx(0.5, abs=1e-6)                                # cos 60 deg
    assert nonrigid.angle_weights(pts, normals, cam, 2.0)[2] == pytest.approx(0.25, abs=1e-6)


def test_landmark_patch_spreads_the_pull_and_cloud_weights_gate_the_data():
    from pipeline import nonrigid
    V, F = _grid_mesh(21)
    centre = 10 * 21 + 10
    target = np.array([[0.0, 0.0, 2.0]])
    kw = dict(schedule=(5.0,), iters_per_stage=1)
    pinned, _ = nonrigid.fit(V, F, lm_idx=[centre], lm_pts=target, lm_w=[50.0], **kw)
    patch = nonrigid.vertex_rings(len(V), F, 2)[centre]
    spread, _ = nonrigid.fit(V, F, lm_idx=[centre], lm_pts=target, lm_w=[50.0], lm_patch=[patch], **kw)
    ring = nonrigid.vertex_rings(len(V), F, 1)[centre]
    ring = ring[ring != centre]
    spike = lambda X: X[centre, 2] - X[ring, 2].mean()                          # noqa: E731  how far the pinned vertex stands out
    assert spike(pinned) > 2.0 * spike(spread) > 0                              # the single pin is a spike, the patch a plateau
    assert spread[patch, 2].mean() > 0.5 * pinned[centre, 2]                   # but the patch is still pulled
    cloud = np.c_[V[:, :2], np.full(len(V), 3.0)]
    cn = np.tile([0.0, 0.0, 1.0], (len(V), 1))
    run = dict(cloud=cloud, cloud_n=cn, schedule=(1.0,), iters_per_stage=2, beta=1.0, max_dist=10.0)
    full, _ = nonrigid.fit(V, F, cloud_w=np.ones(len(V)), **run)
    none, _ = nonrigid.fit(V, F, cloud_w=np.zeros(len(V)), **run)
    assert full[:, 2].mean() > 1.0 and abs(none[:, 2].mean()) < 1e-3           # weight 0: the scan is ignored


def test_fit_overrides_restore_the_settings():
    from pipeline import fit_subject as fs
    before = (fs.DENOISE_K, fs.DENOISE_SIGMA_N, fs.ANGLE_POWER, fs.LM_PATCH_RINGS, fs.DETAIL_GAIN, fs.LM_WEIGHT, dict(fs.NONRIGID))
    with fs.overrides(denoise_k=7, sigma_n=0.3, angle_power=2.0, patch_rings=1, detail_gain=0.4, lm_weight=5.0, nonrigid={"beta": 1.0}):
        assert (fs.DENOISE_K, fs.ANGLE_POWER, fs.LM_PATCH_RINGS, fs.DETAIL_GAIN, fs.LM_WEIGHT) == (7, 2.0, 1, 0.4, 5.0)
        assert fs.NONRIGID["beta"] == 1.0
    assert (fs.DENOISE_K, fs.DENOISE_SIGMA_N, fs.ANGLE_POWER, fs.LM_PATCH_RINGS, fs.DETAIL_GAIN, fs.LM_WEIGHT, dict(fs.NONRIGID)) == before
    assert fs.ANGLE_POWER == 0 and fs.LM_PATCH_RINGS == 0                       # the candidates are off by default


def test_smooth_shading_hides_the_mesh_that_flat_shading_shows():
    import shading_check
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(2)
    P = rng.normal(size=(400, 3))
    P = 50.0 * P / np.linalg.norm(P, axis=1, keepdims=True) + np.array([0.0, 0.0, 350.0])
    F = ConvexHull(P).simplices
    out = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    F[(out * (P[F].mean(axis=1) - [0, 0, 350.0])).sum(axis=1) < 0] = F[(out * (P[F].mean(axis=1) - [0, 0, 350.0])).sum(axis=1) < 0][:, ::-1]
    import reproject as rp
    cam = rp.camera_from_alignment(np.eye(3), np.zeros(3), np.array([[2000.0, 0, 200], [0, 2000.0, 200], [0, 0, 1]]), 400, 400)
    cam.R, cam.t = np.eye(3), np.zeros(3)
    flat, mask, _ = rp.render(P, F, cam, smooth=False)
    smooth, mask2, _ = rp.render(P, F, cam, smooth=True)
    assert mask.any() and np.array_equal(mask, mask2)
    assert shading_check.texture_energy(smooth, mask) < 0.6 * shading_check.texture_energy(flat, mask)


def test_raster_screen_interpolates_and_respects_depth():
    import render_fit as rf
    # two overlapping triangles: the nearer one (smaller depth) must win where they overlap
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    depth = np.array([5.0, 5.0, 5.0, 2.0, 2.0, 2.0])
    F = np.array([[0, 1, 2], [3, 4, 5]])
    fid, bary = rf.raster_screen(xy, depth, F, 21, 21, np.array([0.0, 0.0]), np.array([10.0, 10.0]))
    assert (fid[fid >= 0] == 1).all() and (fid >= 0).sum() > 100
    # a linear attribute is reproduced exactly: value = x on the single triangle
    xy1 = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    fid, bary = rf.raster_screen(xy1, np.zeros(3), np.array([[0, 1, 2]]), 21, 21, np.array([0.0, 0.0]), np.array([10.0, 10.0]))
    hit = fid >= 0
    xs = np.tile(np.linspace(0, 10, 21), (21, 1))
    got = bary[hit] @ xy1[:, 0]
    assert np.allclose(got, xs[hit], atol=1e-9)


def test_smooth_draw_has_less_mesh_texture_than_flat():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import render_fit as rf
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(5)
    P = rng.normal(size=(500, 3))
    P = 40.0 * P / np.linalg.norm(P, axis=1, keepdims=True)
    P[:, 2] -= 60.0                                                     # a ball in front of a viewer at -Z
    F = ConvexHull(P).simplices
    out = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    flip = (out * (P[F].mean(axis=1) - P.mean(axis=0))).sum(axis=1) < 0
    F[flip] = F[flip][:, ::-1]
    energy = {}
    for smooth in (False, True):
        fig, ax = plt.subplots(figsize=(4, 4), dpi=80)
        rf.draw(ax, P, F, "front", smooth=smooth)
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        plt.close(fig)
        from scipy.ndimage import gaussian_filter
        lum = img.astype(float).mean(axis=2)
        hp = lum - gaussian_filter(lum, 2.0)
        from scipy.ndimage import binary_erosion
        inner = binary_erosion(lum < 250, iterations=12)             # the interior, away from the silhouette
        energy[smooth] = float(np.sqrt(np.mean(hp[inner] ** 2)))
    assert energy[True] < 0.7 * energy[False]


def test_gain_field_is_exactly_uniform_when_uniform_and_smooth_otherwise():
    from pipeline import detail
    V, F = _grid_mesh(21)
    regions = {"a": np.arange(0, 100), "b": np.arange(300, 441)}
    g = detail.gain_field(len(V), F, regions, 0.8, {"a": 0.8, "b": 0.8})
    assert np.array_equal(g, np.full(len(V), 0.8))                       # same value everywhere: returned untouched
    h = detail.gain_field(len(V), F, regions, 0.8, {"b": 0.2})
    assert h.min() >= 0.2 - 1e-12 and h.max() <= 0.8 + 1e-12
    assert h[regions["b"]].mean() < 0.5 < h[regions["a"]].mean()         # lowered where asked, blended at the edge
    assert len(np.unique(np.round(h, 3))) > 5                            # a ramp, not a step
    with pytest.raises(KeyError):
        detail.gain_field(len(V), F, regions, 0.8, {"nose": 1.0})


def test_detail_pass_with_a_uniform_gain_array_equals_the_scalar():
    from pipeline import detail
    V, F = _grid_mesh(21)
    cloud = np.c_[V[:, :2], np.full(len(V), 1.5)]
    cn = np.tile([0.0, 0.0, -1.0], (len(V), 1))
    seen = np.ones(len(V), dtype=bool)
    a, _ = detail.detail_pass(V, F, cloud, cn, seen, gain=0.8)
    b, _ = detail.detail_pass(V, F, cloud, cn, seen, gain=np.full(len(V), 0.8))
    assert np.array_equal(a, b)
    c, _ = detail.detail_pass(V, F, cloud, cn, seen, gain=np.where(V[:, 0] > 0, 0.8, 0.2))
    assert not np.array_equal(a, c)


def test_unseen_targets_recover_a_known_deformation_and_are_capped():
    from pipeline import fit_subject as fs
    rng = np.random.default_rng(7)
    X0 = rng.uniform(-60, 60, size=(600, 3))
    A = np.array([[0.05, 0.01, 0.0], [0.0, -0.03, 0.02], [0.01, 0.0, 0.04]])
    b = np.array([2.0, -1.0, 0.5])
    seen = X0[:, 1] > -10                                                # the "front"; the rest is unseen
    X = X0 + X0 @ A.T + b
    tgt = fs.unseen_targets(X0, X, seen, "affine", ridge=0.0)
    assert np.allclose(tgt, X, atol=1e-6)                                # an affine deformation is extrapolated exactly
    q = rng.normal(0, 1e-3, size=(3,))
    Xq = X0 + np.c_[q[0] * X0[:, 0] ** 2, q[1] * X0[:, 1] * X0[:, 2], q[2] * X0[:, 2] ** 2]
    tq = fs.unseen_targets(X0, Xq, seen, "quadratic", ridge=0.0)
    assert np.allclose(tq, Xq, atol=1e-5)
    # cap: a model far outside the data cannot exceed cap x the largest seen displacement
    Xw = X0 + np.c_[np.zeros(600), np.zeros(600), 0.0001 * X0[:, 0] ** 2 * (X0[:, 1] > -10)]
    tw = fs.unseen_targets(X0, Xw, seen, "quadratic", ridge=0.0, cap=1.5)
    limit = 1.5 * np.linalg.norm((Xw - X0)[seen], axis=1).max()
    assert np.linalg.norm(tw - X0, axis=1).max() <= limit + 1e-9
    assert fs.UNSEEN_MODE == "tether"                                    # off by default


def test_burst_landmarks_average_jitter_and_relift_against_the_merged_depth():
    from pipeline import capture as cap
    dh, dw = 120, 160
    depth = np.full((dh, dw), 0.35)                                      # a flat wall at 350 mm
    K = {"fx": 400.0, "fy": 400.0, "cx": 80.0, "cy": 60.0}
    rng = np.random.default_rng(11)
    truth_px = np.stack([rng.uniform(40, 120, 478), rng.uniform(30, 90, 478)], axis=1)     # (column, row)
    # MediaPipe normalised coordinates for those pixels: column = y*dw, row = (1 - x)*dh
    norm = np.stack([1.0 - truth_px[:, 1] / dh, truth_px[:, 0] / dw], axis=1)
    jitter_px = 1.0
    frames = []
    for _ in range(16):
        j = rng.normal(0, jitter_px, size=(478, 2))
        frames.append([[float(1.0 - (truth_px[i, 1] + j[i, 1]) / dh), float((truth_px[i, 0] + j[i, 0]) / dw)] for i in range(478)])
    px = cap.burst_landmark_pixels(frames, dw, dh)
    single = px[0]
    avg, spread = cap.average_pixels(px)
    err_single = np.linalg.norm(single - truth_px, axis=1).mean()
    err_avg = np.linalg.norm(avg - truth_px, axis=1).mean()
    assert err_avg < 0.5 * err_single                                    # 16 frames: ~4x less jitter in theory, > 2x in practice
    assert abs(np.median(spread) - jitter_px * np.sqrt(2)) < 0.25        # the measured spread recovers the jitter
    lifted = cap.lift_pixels(depth, K, avg)
    assert np.allclose(lifted[:, 2], 350.0)                              # depth read at the averaged pixel
    expect_x = (avg[:, 0] - K["cx"]) * 350.0 / K["fx"]
    assert np.allclose(lifted[:, 0], expect_x)
    nan_frames = frames[:2] + [None] + frames[3:]
    assert np.isfinite(cap.average_pixels(cap.burst_landmark_pixels(nan_frames, dw, dh))[0]).all()   # a missed frame is skipped
    hole = depth.copy()
    hole[50:70, 70:90] = np.nan
    assert cap.sample_depth(hole, 80.0, 60.0, windows=(1, 3)) is None    # the window is all holes: no reading
    assert cap.sample_depth(hole, 71.0, 60.0, windows=(1, 3)) == 0.35    # the wider window reaches valid pixels
