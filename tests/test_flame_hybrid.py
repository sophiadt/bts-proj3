"""flame/hybrid.py: lab skin fitted to a FLAME target, photos baked on it."""
import json
import pickle

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

import config                                                    # noqa: E402
from flame import hybrid                                         # noqa: E402
from flame import model as fm                                    # noqa: E402

BURST = "s01_20261110T212937Z_burst"


def _sphere():
    ico = trimesh.creation.icosphere(subdivisions=3, radius=90.0)
    return np.asarray(ico.vertices), np.asarray(ico.faces)


def test_target_samples_only_the_masked_region():
    V, F = _sphere()
    front = np.nonzero(V[:, 2] < -40)[0]
    masks = {"face": front, "left_eyeball": front[:5]}
    pts, nrm = hybrid.flame_target(V, F, masks, n=5000)
    assert len(pts) > 1000 and nrm.shape == pts.shape
    assert pts[:, 2].max() < -30                          # nothing from the back of the head
    assert np.allclose(np.linalg.norm(nrm, axis=1), 1.0)
    assert (nrm[:, 2] < 0).mean() > 0.95                  # outward on the front


def test_target_without_masks_uses_whole_surface():
    V, F = _sphere()
    pts, _ = hybrid.flame_target(V, F, None, n=3000)
    assert pts[:, 2].max() > 60 and pts[:, 2].min() < -60


def test_cylindrical_uv_has_no_wrap_on_a_front_mask():
    V, F = _sphere()
    keep = np.nonzero((V[F][:, :, 2] < 0).all(axis=1))[0]        # front half as a "mask"
    Fm = F[keep]
    uv = hybrid.cylindrical_uv(V, Fm)
    used = np.unique(Fm)
    assert (uv[used] >= 0).all() and (uv[used] <= 1).all()
    span = np.ptp(uv[Fm][:, :, 0], axis=1)
    assert span.max() < 0.2                                       # no triangle across a seam
    # the subject's right (+X) is on the image left, as in the renders
    right = used[V[used, 0] > 50]
    left = used[V[used, 0] < -50]
    assert uv[right, 0].mean() < uv[left, 0].mean()


def _toy_flame_dir(root):
    from tests.test_flame_cli import _toy_flame_dir as base
    d = base(root)
    from tests.flame_toy import toy_model
    V = toy_model().v_template
    with open(d / "FLAME_masks" / "FLAME_masks.pkl", "wb") as fh:
        pickle.dump({"face": np.nonzero(V[:, 2] < -20)[0], "left_eyeball": np.arange(0, 12)}, fh)
    return d


def test_hybrid_end_to_end_toy_assets(tmp_path, monkeypatch):
    """The whole command on the real capture with stand-in FLAME files: lab
    topology kept, every output written, both fits measured."""
    if not (config.CAPTURES_DIR / "s01" / BURST).exists():
        pytest.skip("burst capture not in this checkout")
    flame_dir = _toy_flame_dir(tmp_path / "flame")
    monkeypatch.delenv("FLAME_DIR", raising=False)
    monkeypatch.setattr(fm, "FLAME_DIR", flame_dir)
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(hybrid, "load_flame", lambda p: fm.load_flame(p, n_shape=10))
    out = hybrid.run(BURST, tex_size=256, n_shape=10, n_expr=5)
    assert str(out).startswith(str(tmp_path))
    for name in ("skin.obj", "skin.mtl", "skin_texture.png", "skin_raw.obj", "flame_fit.npz", "skin_display.obj"):
        assert (out / "outputs" / name).exists(), name
    for name in ("compare_front.png", "turntable.png"):
        assert (out / "views" / name).exists(), name
    rec = json.loads((out / "metrics.json").read_text())
    assert rec["status"] == "ok", rec["error"]
    met = rec["metrics"]
    for fit in ("hybrid", "raw"):
        for k in ("folds", "roughness_mm", "scan_to_skin_mm", "landmark_residual_median_mm"):
            assert k in met[fit], (fit, k)
    m = trimesh.load(out / "outputs" / "skin.obj", process=False, force="mesh")
    assert len(m.vertices) == 15905                               # lab topology unchanged
    d = trimesh.load(out / "outputs" / "skin_display.obj", process=False, force="mesh")
    assert len(d.vertices) > 15905                                # eye and mouth caps added
    assert "snap" in met
    assert (out / "metrics.json").stat().st_size < 200_000


def test_flags_reach_run_with_snap_on_and_detail_off_by_default(monkeypatch):
    seen = {}
    monkeypatch.setattr(hybrid, "run", lambda capture, **kw: seen.update(kw, capture=capture))
    hybrid.main(["cap"])
    assert seen["capture"] == "cap" and seen["detail"] is False and seen["snap"] is True
    hybrid.main(["cap", "--detail", "--no-snap"])
    assert seen["detail"] is True and seen["snap"] is False


def _grid(n=41, half=40.0, hole=0.0):
    """A flat z=0 sheet over [-half, half]^2; with hole > 0, faces whose centre is
    within `hole` of the origin are removed (a small opening)."""
    xs = np.linspace(-half, half, n)
    X, Y = np.meshgrid(xs, xs)
    V = np.stack([X.ravel(), Y.ravel(), np.zeros(n * n)], axis=1)
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            F += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
    F = np.array(F)
    if hole:
        F = F[np.linalg.norm(V[F].mean(axis=1)[:, :2], axis=1) > hole]
    return V, F


def test_snap_to_flame_flattens_bumps_but_not_hole_edges_or_far_skin():
    V, F = _grid()
    rng = np.random.default_rng(0)
    X = V.copy()
    X[:, 2] = rng.normal(0, 0.8, len(V))                       # lumpy skin
    X[V[:, 0] > 30, 2] += 20.0                                 # a strip far from the target
    rim = np.full(len(V), 50.0)
    rim[np.abs(V[:, 0]) < 3] = 0.0                             # a "hole edge" column
    T, TF = _grid(81, 60.0)                                    # flat target
    Y, info = hybrid.snap_to_flame(X, F, rim, T, TF)
    body = (np.abs(V[:, 0]) > 10) & (V[:, 0] < 20)              # clear of the hole and the step
    assert np.abs(Y[body, 2]).max() < 0.25 * np.abs(X[body, 2]).max()
    edge = np.abs(V[:, 0]) < 3
    assert np.allclose(Y[edge], X[edge])
    far = V[:, 0] > 35
    assert np.allclose(Y[far, 2], X[far, 2], atol=0.5)
    assert info["n_snapped"] > 0



def _boundary_edge_count(F):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return int((c == 1).sum())


def test_cap_holes_closes_openings_but_not_the_outer_border():
    V, F = _grid(hole=8.0)
    outer = _boundary_edge_count(_grid()[1])
    assert _boundary_edge_count(F) > outer
    V2, F2 = hybrid.cap_holes(V, F, back=(0, 0, 1))
    assert np.array_equal(V2[:len(V)], V) and np.array_equal(F2[:len(F)], F)
    assert _boundary_edge_count(F2) == outer                   # only the outer border is left
    new = V2[len(V):]
    assert (new[:, 2] >= 0).all() and new[:, 2].max() > 0.5   # recessed behind the opening
    assert (np.linalg.norm(new[:, :2], axis=1) < 9.5).all()
    # consistent winding: every interior edge used once in each direction
    d = np.vstack([F2[:, [0, 1]], F2[:, [1, 2]], F2[:, [2, 0]]])
    _, c = np.unique(d, axis=0, return_counts=True)
    assert c.max() == 1
