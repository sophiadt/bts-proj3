"""splat/body.py: the still body (neck, shirt, shoulders) as a textured depth mesh."""
import numpy as np

from splat import body

K = np.array([[100.0, 0, 16], [0, 100.0, 12], [0, 0, 1]])


def test_depth_mesh_skips_jumps_and_maps_pixels_to_the_photo():
    depth = np.full((24, 32), 0.5)
    depth[:, 20:] = 0.9                                         # a step: no triangle may bridge it
    keep = np.ones_like(depth, bool)
    V, F, uv = body.depth_mesh(depth, K, keep, step=1, max_jump_mm=15)
    z = V[F][:, :, 2]
    assert (z.max(1) - z.min(1)).max() < 15
    assert np.allclose(V[:, 2][np.isclose(V[:, 2], 500)].mean(), 500)
    i = np.argmin(np.linalg.norm(V - [(0 - 16) * 0.5 * 1000 / 100, (0 - 12) * 5, 500], axis=1))
    assert np.allclose(uv[i], [0.0, 1.0])                       # pixel (0,0) is the photo's top-left (v up)


def test_depth_mesh_only_where_kept():
    depth = np.full((24, 32), 0.5)
    keep = np.zeros_like(depth, bool)
    keep[5:15, 5:15] = True
    V, F, _ = body.depth_mesh(depth, K, keep, step=1)
    assert len(F) == 2 * 9 * 9


def test_body_mask_is_the_near_piece_outside_the_head():
    depth = np.full((24, 32), 2.0)                              # far wall
    depth[10:, 4:28] = 0.55                                     # shoulders
    depth[2:12, 12:20] = 0.5                                    # head
    head = np.zeros_like(depth, bool)
    head[2:12, 12:20] = True
    m = body.body_mask(depth, head, near_m=0.5, reach_m=0.3)
    assert m[20, 6] and not m[5, 15] and not m[0, 0]


def test_smooth_depth_flattens_ripples_without_pulling_in_the_wall():
    rng = np.random.default_rng(0)
    depth = np.full((40, 40), 2.0)
    keep = np.zeros_like(depth, bool)
    keep[5:35, 5:35] = True
    depth[keep] = 0.5 + 0.004 * rng.standard_normal(keep.sum())
    sm = body.smooth_depth(depth, keep)
    assert sm[keep].std() < 0.4 * depth[keep].std()
    assert abs(sm[6, 6] - 0.5) < 0.01 and sm[0, 0] == 2.0
