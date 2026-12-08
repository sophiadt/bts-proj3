"""flame/fit_head.py: the command, its gates and its outputs."""
import json

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

import config                                                    # noqa: E402
from flame import fit_head                                       # noqa: E402
from flame import model as fm                                    # noqa: E402

BURST = "s01_20261110T212937Z_burst"


def _no_run_dir(*a, **k):
    raise AssertionError("a run folder was created before the gates")


def test_missing_flame_dir_fails_fast(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FLAME_DIR", str(tmp_path))
    monkeypatch.setattr(fit_head, "RunDir", _no_run_dir)
    with pytest.raises(SystemExit) as e:
        fit_head.main([BURST])
    assert e.value.code != 0
    assert "flame.is.tue.mpg.de" in capsys.readouterr().err


def test_refuses_swapped_capture(monkeypatch):
    if not (config.CAPTURES_DIR / "s01" / BURST).exists():
        pytest.skip("burst capture not in this checkout")
    monkeypatch.setattr(fit_head, "find_flame_files", lambda *a: {"model": None})
    monkeypatch.setattr(fit_head.mirror_check, "check", lambda views: {"verdict": "LABELS_SWAPPED", "views": {}})
    monkeypatch.setattr(fit_head, "RunDir", _no_run_dir)
    with pytest.raises(RuntimeError, match="LABELS_SWAPPED"):
        fit_head.run(BURST)


def test_front_only_capture_passes_gate(monkeypatch):
    """Review fix 2: a capture with no turned views (INCONCLUSIVE_OK) is fitted, with a warning."""
    if not (config.CAPTURES_DIR / "s01" / BURST).exists():
        pytest.skip("burst capture not in this checkout")
    monkeypatch.setattr(fit_head, "find_flame_files", lambda *a: {"model": None})
    monkeypatch.setattr(fit_head.mirror_check, "check", lambda views: {"verdict": "INCONCLUSIVE_OK", "views": {}})
    monkeypatch.setattr(fit_head, "RunDir", _no_run_dir)
    with pytest.raises(AssertionError, match="run folder"):          # got past the gate
        fit_head.run(BURST)


def test_textured_obj_roundtrip(tmp_path):
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    F = np.array([[0, 1, 2]])
    uv = np.array([[0, 0], [1, 0], [0, 1]], float)
    fit_head.write_textured_obj(tmp_path / "h.obj", V, F, uv, F, "h_texture.png")
    text = (tmp_path / "h.obj").read_text()
    assert "mtllib h.mtl" in text and "f 1/1 2/2 3/3" in text
    assert "map_Kd h_texture.png" in (tmp_path / "h.mtl").read_text()
    m = trimesh.load(tmp_path / "h.obj", process=False, force="mesh")
    assert np.allclose(m.vertices, V)


def test_end_to_end_real():
    try:
        fm.find_flame_files()
    except FileNotFoundError:
        pytest.skip("FLAME files not downloaded")
    if not (config.CAPTURES_DIR / "s01" / BURST).exists():
        pytest.skip("burst capture not in this checkout")
    out = fit_head.run(BURST, tex_size=512)
    # (writes a real run under runs/s01/flame; only its metrics.json is tracked)
    for name in ("head.obj", "head.mtl", "head_texture.png", "fit.npz", "head_flame.obj"):
        assert (out / "outputs" / name).exists(), name
    assert (out / "views" / "compare_front.png").exists()
    m = trimesh.load(out / "outputs" / "head.obj", process=False, force="mesh")
    assert len(m.faces) > 0
    metrics = json.loads((out / "metrics.json").read_text())["metrics"]
    assert metrics["scan_to_surface_mm"]["median"] < 2.0


def _toy_flame_dir(root):
    """Stand-in FLAME files from the toy head, MediaPipe ids on nose, eyes, lips, oval."""
    import pickle
    from pipeline import canonical as mp
    from tests.flame_toy import toy_model
    from tests.test_flame_texture import atlas
    m = toy_model()
    (root / "FLAME2023").mkdir(parents=True, exist_ok=True)
    (root / "FLAME_masks").mkdir(parents=True, exist_ok=True)
    with open(root / "FLAME_masks" / "FLAME_masks.pkl", "wb") as fh:
        pickle.dump({"left_eyeball": np.arange(0, 12), "right_eyeball": np.arange(12, 24)}, fh)
    with open(root / "FLAME2023" / "flame2023.pkl", "wb") as fh:
        pickle.dump({"v_template": m.v_template / 1000, "posedirs": m.posedirs / 1000,
                     "shapedirs": np.concatenate([m.shapedirs, m.exprdirs], axis=2) / 1000,
                     "J_regressor": m.J_regressor, "weights": m.weights, "f": m.faces,
                     "kintree_table": np.array([[2 ** 32 - 1, 0, 1, 1, 1], [0, 1, 2, 3, 4]])}, fh)
    uv, uvf, _ = atlas(m.faces)
    lines = ["v {0} {1} {2}".format(*p) for p in m.v_template / 1000]
    lines += ["vt {0} {1}".format(*t) for t in uv]
    lines += ["f {0}/{3} {1}/{4} {2}/{5}".format(*(np.r_[f, g] + 1)) for f, g in zip(m.faces, uvf)]
    (root / "head_template_mesh.obj").write_text("\n".join(lines) + "\n")
    ids = np.array(sorted(set(mp.FACE_OVAL + mp.LIPS_OUTER_UPPER + mp.RIGHT_EYE_UPPER + mp.LEFT_EYE_UPPER
                              + [1, 4, 6])))
    # each id on the sphere face closest to a front-facing direction spread like a face
    front = m.v_template[:, 2] < -30
    faces_front = np.nonzero(front[m.faces].all(axis=1))[0]
    rng = np.random.default_rng(0)
    np.savez(root / "mediapipe_landmark_embedding.npz", lmk_face_idx=rng.choice(faces_front, len(ids)),
             lmk_b_coords=np.full((len(ids), 3), 1 / 3), landmark_indices=ids)
    return root


def test_end_to_end_toy_assets(tmp_path, monkeypatch):
    """The whole command on the real capture with stand-in FLAME files: every
    output is written and readable. (Fit quality means nothing here.)"""
    if not (config.CAPTURES_DIR / "s01" / BURST).exists():
        pytest.skip("burst capture not in this checkout")
    flame_dir = _toy_flame_dir(tmp_path / "flame")
    monkeypatch.delenv("FLAME_DIR", raising=False)
    monkeypatch.setattr(fm, "FLAME_DIR", flame_dir)          # the default folder, as most users will have it
    monkeypatch.setattr(config, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(fit_head, "load_flame", lambda p: fm.load_flame(p, n_shape=10))
    out = fit_head.run(BURST, detail_on=True, tex_size=256, n_shape=10, n_expr=5)
    assert str(out).startswith(str(tmp_path))
    for name in ("head.obj", "head.mtl", "head_texture.png", "fit.npz", "head_flame.obj"):
        assert (out / "outputs" / name).exists(), name
    for name in ("compare_front.png", "compare_left.png", "landmarks_front.png", "turntable.png"):
        assert (out / "views" / name).exists(), name
    rec = json.loads((out / "metrics.json").read_text())
    assert rec["status"] == "ok", rec["error"]
    met = rec["metrics"]
    assert set(met["texture"]["n_views_used"]) == {"front", "left", "right"}
    assert not any(k.endswith("_mask") for k in met["texture"])   # per-texel arrays stay out of metrics.json
    assert (out / "metrics.json").stat().st_size < 200_000
    m = trimesh.load(out / "outputs" / "head.obj", process=False, force="mesh")
    assert len(m.faces) == 4 * 1280
