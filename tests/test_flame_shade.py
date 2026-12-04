"""flame.shade: skin look (delit texture, crease darkening, soft mask edge, lit render)."""
import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from flame import shade                                          # noqa: E402
from flame.raster import Camera                                  # noqa: E402


def _grid(n=41, half=40.0, groove=0.0):
    xs = np.linspace(-half, half, n)
    X, Y = np.meshgrid(xs, xs)
    Z = -groove * np.clip(1 - np.abs(X) / 6.0, 0, None)          # a V-groove along y (into +Z is "in")
    dome = (X ** 2 + Y ** 2) / 200.0                              # bulges toward -Z, like a face
    V = np.stack([X.ravel(), Y.ravel(), (dome - Z).ravel()], axis=1)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            F += [[a, a + n + 1, a + 1], [a, a + n, a + n + 1]]
    return V, np.array(F)


def test_delight_flattens_a_lighting_gradient_and_keeps_the_mean():
    ramp = np.linspace(0.5, 1.5, 256)[None, :, None]
    tex = np.clip(120 * ramp * np.ones((256, 256, 3)), 0, 255).astype(np.uint8)
    out = shade.delight(tex, strength=1.0).astype(float)
    assert out[128].std(axis=0).max() < 0.3 * tex[128].astype(float).std(axis=0).max()
    assert abs(out.mean() - tex.astype(float).mean()) < 0.06 * tex.mean()


def test_cavity_is_darker_in_a_crease_than_on_the_flat():
    V, F = _grid(groove=4.0)
    ao = shade.cavity(V, F)
    assert ao.shape == (len(V),) and (ao <= 1).all() and (ao >= 0).all()
    mid = np.abs(V[:, 1]) < 20
    crease = mid & (np.abs(V[:, 0]) < 1)
    flat = mid & (np.abs(V[:, 0]) > 20)
    assert ao[crease].mean() < ao[flat].mean() - 0.1


def test_edge_alpha_fades_at_the_outer_border_only():
    V, F = _grid()
    a = shade.edge_alpha(V, F, width_mm=6.0)
    border = (np.abs(V[:, :2]) > 39).any(axis=1)
    assert np.allclose(a[border], 0.0)
    assert np.allclose(a[np.linalg.norm(V[:, :2], axis=1) < 20], 1.0)


def _ball():
    ico = trimesh.creation.icosphere(subdivisions=4, radius=60.0)
    V = np.asarray(ico.vertices) + [0, 0, 400.0]
    return V, np.asarray(ico.faces)


def _cam():
    K = np.array([[500.0, 0, 160], [0, 500.0, 120], [0, 0, 1]])
    return Camera(K=K, R=np.eye(3), t=np.zeros(3), width=320, height=240)


def test_render_skin_size_background_and_glossy_highlight():
    """Camera at the origin looking +Z at a ball; 'outward' = toward the camera side."""
    V, F = _ball()
    uv = np.full((len(V), 2), 0.5)
    tex = np.full((2, 2, 3), 170, np.uint8)
    bg = np.full((240, 320, 3), 40, np.uint8)
    lights = [((0.0, 0.0, -1.0), (1.0, 1.0, 1.0), 2.0)]
    matte = shade.render_skin(V, F, uv, tex, _cam(), bg, lights=lights, gloss=np.zeros(len(F)), pores=False,
                              ssaa=1)
    shiny = shade.render_skin(V, F, uv, tex, _cam(), bg, lights=lights, gloss=np.ones(len(F)), pores=False,
                              ssaa=1)
    assert matte.shape == (240, 320, 3)
    assert (matte[0, 0] == 40).all()                              # background untouched
    assert shiny.astype(int).sum() > matte.astype(int).sum()
    assert shiny.max() > matte.max()


def test_pores_break_up_the_highlight():
    V, F = _ball()
    uv = np.full((len(V), 2), 0.5)
    tex = np.full((2, 2, 3), 170, np.uint8)
    bg = np.zeros((240, 320, 3), np.uint8)
    lights = [((0.0, 0.0, -1.0), (1.0, 1.0, 1.0), 2.0)]
    kw = dict(lights=lights, ssaa=1, gloss=np.full(len(F), 0.0))
    plain = shade.render_skin(V, F, uv, tex, _cam(), bg, pores=False, **kw).astype(float)
    pored = shade.render_skin(V, F, uv, tex, _cam(), bg, pores=True, **kw).astype(float)
    win = (slice(100, 140), slice(140, 180))
    assert np.abs(np.diff(pored[win][..., 1], axis=1)).mean() > 1.5 * np.abs(np.diff(plain[win][..., 1], axis=1)).mean()


def test_delight_removes_a_colour_cast_that_varies_across_the_face():
    """A warm lamp on one side: blue falls off toward the left. With chroma on, the
    blue/red ratio is close to even across the image; brightness-only delight leaves it."""
    x = np.linspace(0.0, 1.0, 256)[None, :]
    tex = np.zeros((256, 256, 3))
    tex[..., 0] = 190
    tex[..., 1] = 140
    tex[..., 2] = 150 * (0.6 + 0.4 * x)
    tex = tex.astype(np.uint8)

    def spread(img):
        r = img[..., 2].astype(float) / img[..., 0].astype(float)
        return r[:, 20].mean() - r[:, 235].mean()

    lum_only = shade.delight(tex, strength=1.0, chroma=0.0)
    both = shade.delight(tex, strength=1.0, chroma=1.0)
    assert abs(spread(both)) < 0.3 * abs(spread(lum_only))
