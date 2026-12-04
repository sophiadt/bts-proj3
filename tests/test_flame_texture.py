"""flame.texture: per-view cameras from landmarks, and the texture bake."""
from types import SimpleNamespace

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from scipy.spatial.transform import Rotation                     # noqa: E402

from flame import texture as tx                                  # noqa: E402
from flame.assets import embed                                   # noqa: E402
from flame.raster import Camera, render_textured                 # noqa: E402
from tests.flame_toy import toy_embedding, toy_model             # noqa: E402

TEX = 512
K = np.array([[600.0, 0, 200], [0, 600.0, 150], [0, 0, 1]])


def colour(P):
    """Smooth, never dark: 28..228 per channel."""
    return 128 + 100 * np.sin(np.asarray(P) / np.array([30.0, 37.0, 43.0]))


def atlas(F, size=TEX):
    """Every face its own triangle in a grid cell (a UV layout with seams everywhere)."""
    n = int(np.ceil(np.sqrt(len(F))))
    cell = 1.0 / n
    pad = 0.12 * cell
    uv = np.zeros((3 * len(F), 2))
    for k in range(len(F)):
        i, j = divmod(k, n)
        x0, y0 = j * cell + pad, i * cell + pad
        s = cell - 2 * pad
        uv[3 * k:3 * k + 3] = [[x0, y0], [x0 + s, y0], [x0, y0 + s]]
    return uv, np.arange(3 * len(F)).reshape(-1, 3), n


def truth_texture(V, F, uv, uvf, n, size=TEX):
    """colour() of the 3D point under each texel (barycentrics extrapolated across
    the cell, so bilinear sampling near triangle edges stays smooth)."""
    ys, xs = np.mgrid[0:size, 0:size]
    u = (xs + 0.5) / size
    v = 1.0 - (ys + 0.5) / size
    k = np.minimum((v * n).astype(int), n - 1) * n + np.minimum((u * n).astype(int), n - 1)
    k = np.minimum(k, len(F) - 1)
    tri_uv = uv[uvf[k.ravel()]]                                  # (n,3,2)
    b = trimesh.triangles.points_to_barycentric(_pad3(tri_uv), np.c_[u.ravel(), v.ravel(), np.zeros(u.size)])
    P = np.einsum("nk,nkj->nj", b, V[F[k.ravel()]])
    tex = colour(P).reshape(size, size, 3)
    return np.clip(tex, 0, 255).astype(np.uint8)


def _pad3(t2):
    return np.concatenate([t2, np.zeros(t2.shape[:2] + (1,))], axis=2)


def cam_at(yaw_deg):
    R = Rotation.from_euler("y", yaw_deg, degrees=True).as_matrix()
    return Camera(K=K, R=R, t=np.array([0.0, 0.0, 500.0]), width=400, height=300)


@pytest.fixture(scope="module")
def scene():
    ico = trimesh.creation.icosphere(subdivisions=3, radius=90.0)
    V, F = np.asarray(ico.vertices), np.asarray(ico.faces)
    uv, uvf, n = atlas(F)
    tex = truth_texture(V, F, uv, uvf, n)
    views = {}
    for name, yaw in (("left", -35), ("front", 0), ("right", 35)):
        cam = cam_at(yaw)
        views[name] = (cam, render_textured(V, F, uv, uvf, tex, cam))
    return V, F, uv, uvf, tex, views


def _seen_error(baked, tex, report_mask):
    d = np.abs(baked.astype(float) - tex.astype(float)).mean(axis=2)
    return d[report_mask].mean()


def test_bake_recovers_texture(scene):
    V, F, uv, uvf, tex, views = scene
    baked, rep = tx.bake(V, F, uv, uvf, views, size=TEX)
    assert baked.shape == (TEX, TEX, 3)
    assert _seen_error(baked, tex, rep["photo_mask"]) < 8.0      # texels taken from the photos
    assert rep["photo_mask"].sum() > 0.4 * rep["seen_mask"].sum()
    assert rep["coverage_face"] > 0.4
    assert set(rep["n_views_used"]) == {"left", "front", "right"}


def test_single_view_still_bakes(scene):
    V, F, uv, uvf, tex, views = scene
    baked, rep = tx.bake(V, F, uv, uvf, {"front": views["front"]}, size=TEX)
    assert rep["coverage_face"] > 0.3
    assert not (baked.max(axis=2) < 5).any()


def test_fill_has_no_black(scene):
    V, F, uv, uvf, tex, views = scene
    baked, _ = tx.bake(V, F, uv, uvf, views, size=TEX)
    assert not (baked.max(axis=2) < 5).any()


def test_excluded_faces_get_no_photo(scene):
    V, F, uv, uvf, tex, views = scene
    ex = np.zeros(len(F), bool)
    ex[:100] = True
    _, rep = tx.bake(V, F, uv, uvf, views, size=TEX, exclude_faces=ex)
    fid = tx.uv_faces_raster(uv, uvf, TEX)
    assert not rep["seen_mask"][ex[np.maximum(fid, 0)] & (fid >= 0)].any()


def test_camera_from_landmarks_ignores_invalid():
    m = toy_model()
    emb = toy_embedding(m)
    V = m.vertices()
    true = cam_at(20)
    lm = np.full((478, 3), np.nan)
    lm[emb.mp_index] = true.to_cam(embed(V, m.faces, emb))
    valid = np.zeros(478, bool)
    valid[emb.mp_index] = True
    half = emb.mp_index[::2]
    lm[half[:10]] = np.nan
    valid[half] = False
    lm[half[10:]] += 40.0                                   # wrong but flagged invalid
    view = SimpleNamespace(landmarks=lm, valid=valid,
                           meta={"fx": 600.0, "fy": 600.0, "cx": 200.0, "cy": 150.0, "intrinsics_ref_width": 400})
    cam = tx.rgb_camera(view, V, m.faces, emb, width=400, height=300)
    centre = -cam.R.T @ cam.t
    assert np.linalg.norm(centre - (-true.R.T @ true.t)) < 2.0
    assert np.allclose(cam.K, K)


def test_outside_face_region_gives_no_colour(scene):
    """Review fix 1: the photo below the face is a dark hoodie. Only texels inside
    each view's face region take photo colour; the rest are filled from the face,
    so the lower head must not come out dark."""
    V, F, uv, uvf, tex, views = scene
    dark = {}
    regions = {}
    for name, (cam, img) in views.items():
        im = img.copy()
        im[200:] = (10, 10, 10)                                  # hoodie band in every photo
        dark[name] = (cam, im)
        regions[name] = np.array([[0, 0], [400, 0], [400, 190], [0, 190]], float)   # face above it
    baked, rep = tx.bake(V, F, uv, uvf, dark, size=TEX, regions=regions)
    fid, b = tx._uv_raster(uv, uvf, TEX)
    P = np.einsum("hwk,hwkj->hwj", b, V[F[np.maximum(fid, 0)]])
    low = (fid >= 0) & (P[..., 1] > 40)                          # image rows > ~200 = world y > 40 (y down)
    assert low.any()
    assert baked[low].mean() > 60


def test_low_weight_texels_blend_into_fill(scene):
    """Review fix 1: a texel seen only at a grazing angle must not take 100% of a photo."""
    V, F, uv, uvf, tex, views = scene
    cam, img = views["front"]
    white = np.full_like(img, 250)
    baked, rep = tx.bake(V, F, uv, uvf, {"front": (cam, white)}, size=TEX)
    assert "weak_texels" in rep and rep["weak_texels"] > 0


def test_edge_distance_sees_depth_jumps():
    """Review fix 5: a pixel next to a depth jump inside the silhouette is near an edge."""
    depth = np.full((50, 50), 400.0)
    depth[:, 25:] = 300.0                                        # nose in front of cheek
    fid = np.zeros((50, 50), int)
    d = tx.edge_distance(depth, fid)
    assert d[25, 24] <= 1.5 and d[25, 26] <= 1.5
    assert d[25, 10] > 9


def test_fill_is_smooth():
    """Unseen areas fill as a gradient, not as blocks."""
    img = np.zeros((64, 64, 3))
    seen = np.zeros((64, 64), bool)
    img[0, 0], seen[0, 0] = 0.0, True
    img[63, 63], seen[63, 63] = 255.0, True
    out = tx.push_pull(img, seen)
    assert np.abs(np.diff(out[..., 0], axis=1)).max() < 40
    assert np.abs(np.diff(out[..., 0], axis=0)).max() < 40


def test_steep_smooth_slope_is_not_an_edge():
    """The side of a nose seen at an angle: depth climbs steadily, no jump."""
    depth = 400.0 + 8.0 * np.arange(50)[None, :].repeat(50, axis=0)
    d = tx.edge_distance(depth, np.zeros((50, 50), int))
    assert d[25, 25] > 9


def test_best_view_avoids_ghosting_from_a_misaligned_photo(scene):
    """The right photo is rendered from 3 degrees off its stated camera (a registration
    error). Blending smears it over the front; taking each area from its best photo,
    the front first, keeps the front's area sharp."""
    V, F, uv, uvf, tex, views = scene
    bad = dict(views)
    cam = views["right"][0]
    bad["right"] = (cam, render_textured(V, F, uv, uvf, tex, cam_at(38)))
    blend, rep = tx.bake(V, F, uv, uvf, bad, size=TEX)
    best, _ = tx.bake(V, F, uv, uvf, bad, size=TEX, select="best", priority={"front": 1.5})
    _, front_rep = tx.bake(V, F, uv, uvf, {"front": views["front"]}, size=TEX)
    m = rep["photo_mask"] & front_rep["photo_mask"]               # where the front photo is a good source
    assert _seen_error(best, tex, m) < 0.8 * _seen_error(blend, tex, m)


def test_colour_match_brings_a_darker_photo_to_the_reference(scene):
    V, F, uv, uvf, tex, views = scene
    dim = dict(views)
    cam, img = views["left"]
    dim["left"] = (cam, (img.astype(float) * 0.6).astype(np.uint8))
    plain, rep = tx.bake(V, F, uv, uvf, dim, size=TEX, select="best", priority={"front": 1.5})
    fixed, _ = tx.bake(V, F, uv, uvf, dim, size=TEX, select="best", priority={"front": 1.5}, match_colour=True)
    m = rep["photo_mask"]
    assert _seen_error(fixed, tex, m) < 0.7 * _seen_error(plain, tex, m)


def test_colour_reference_is_the_priority_view(scene):
    V, F, uv, uvf, tex, views = scene
    dim = dict(views)
    cam, img = views["left"]
    dim["left"] = (cam, (img.astype(float) * 0.6).astype(np.uint8))
    small = {"front": np.array([[150, 100], [250, 100], [250, 200], [150, 200]], float)}   # front covers least
    _, rep = tx.bake(V, F, uv, uvf, dim, size=TEX, select="best", priority={"front": 1.5}, match_colour=True,
                     regions=small)
    assert "front" not in rep["colour_gains"] and "left" in rep["colour_gains"]
    assert min(rep["colour_gains"]["left"]) > 1.4                 # brought up toward the front's level


def _step(baked, tex, mask):
    """The sharpest steps in the bake's error, away from the baked area's own edge."""
    from scipy.ndimage import binary_erosion
    d = baked.astype(float).mean(axis=2) - tex.astype(float).mean(axis=2)
    gy, gx = np.gradient(d)
    return np.percentile(np.hypot(gx, gy)[binary_erosion(mask, iterations=6)], 99.5)


def _hemisphere(size=TEX):
    """The front half of a sphere (toward the cameras, -Z) with a continuous planar UV
    layout, its true texture and three photos of it."""
    ico = trimesh.creation.icosphere(subdivisions=4, radius=90.0)
    V, F = np.asarray(ico.vertices), np.asarray(ico.faces)
    F = F[(V[F][:, :, 2] < -5).all(axis=1)]
    uv = np.c_[V[:, 0] / 190 + 0.5, V[:, 1] / 190 + 0.5]
    ys, xs = np.mgrid[0:size, 0:size]
    x = ((xs + 0.5) / size - 0.5) * 190
    y = ((1 - (ys + 0.5) / size) - 0.5) * 190
    z = -np.sqrt(np.clip(90.0 ** 2 - x ** 2 - y ** 2, 0, None))
    tex = np.clip(colour(np.stack([x, y, z], axis=-1).reshape(-1, 3)), 0, 255).reshape(size, size, 3).astype(np.uint8)
    views = {name: (cam_at(yaw), render_textured(V, F, uv, F, tex, cam_at(yaw)))
             for name, yaw in (("left", -35), ("front", 0), ("right", 35))}
    return V, F, uv, tex, views


def test_wide_low_band_hides_an_exposure_step_at_the_seam():
    """The left photo is 30% darker and not colour-matched: with one band, the step
    where the chosen photo changes stays sharp; with the brightness blended over a wide
    band (detail still from the best photo), the step is spread out."""
    V, F, uv, tex, views = _hemisphere()
    cam, img = views["left"]
    views["left"] = (cam, (img.astype(float) * 0.7).astype(np.uint8))
    kw = dict(size=TEX, select="best", priority={"front": 1.5})
    one, rep = tx.bake(V, F, uv, F, views, band_px=0, **kw)
    two, _ = tx.bake(V, F, uv, F, views, band_px=16, **kw)
    m = rep["photo_mask"]
    assert _step(two, tex, m) < 0.85 * _step(one, tex, m)
