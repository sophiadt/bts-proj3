"""flame.model: FLAME vertices from parameters, and the licensed-file loader."""
import pickle
import sys
import types

import numpy as np
import pytest

pytest.importorskip("trimesh")

from flame import model as fm                                    # noqa: E402
from tests.flame_toy import toy_model                            # noqa: E402


def _rot_x(a):
    return np.array([a, 0.0, 0.0])


def test_zero_params_is_template():
    m = toy_model()
    assert np.allclose(m.vertices(), m.v_template)


def test_shape_is_linear():
    m = toy_model()
    assert np.allclose(m.vertices(shape=[1.0]) - m.v_template, m.shapedirs[:, :, 0])


def test_expression_is_linear():
    m = toy_model()
    assert np.allclose(m.vertices(expr=[0.0, 2.0]) - m.v_template, 2.0 * m.exprdirs[:, :, 1])


def test_jaw_rotation_moves_only_jaw():
    m = toy_model()
    pose = np.zeros((5, 3))
    pose[2] = _rot_x(0.3)
    d = np.linalg.norm(m.vertices(pose=pose) - m.v_template, axis=1)
    jaw = m.weights[:, 2] > 0
    assert d[~jaw].max() < 1e-9
    assert d[jaw].max() > 1.0


def test_global_rotation_is_rigid():
    m = toy_model()
    pose = np.zeros((5, 3))
    pose[0] = [0.0, 0.5, 0.0]
    V = m.vertices(pose=pose)
    assert np.allclose(np.linalg.norm(V, axis=1), np.linalg.norm(m.v_template, axis=1))


def test_loader_stubs_chumpy(tmp_path, monkeypatch):
    # A pickle that references chumpy.ch.Ch, as FLAME's does; chumpy is not installed.
    mod_pkg, mod_ch = types.ModuleType("chumpy"), types.ModuleType("chumpy.ch")

    class Ch(object):
        pass
    Ch.__module__, Ch.__qualname__ = "chumpy.ch", "Ch"
    mod_ch.Ch = Ch
    monkeypatch.setitem(sys.modules, "chumpy", mod_pkg)
    monkeypatch.setitem(sys.modules, "chumpy.ch", mod_ch)
    m = toy_model()
    sd = Ch()
    sd.x = np.concatenate([m.shapedirs, m.exprdirs], axis=2) / 1000.0    # FLAME stores metres
    payload = {"v_template": m.v_template / 1000.0, "shapedirs": sd, "posedirs": m.posedirs / 1000.0,
               "J_regressor": m.J_regressor, "weights": m.weights,
               "kintree_table": np.array([[2 ** 32 - 1, 0, 1, 1, 1], [0, 1, 2, 3, 4]]), "f": m.faces}
    p = tmp_path / "flame_test.pkl"
    with open(p, "wb") as fh:
        pickle.dump(payload, fh, protocol=2)
    monkeypatch.delitem(sys.modules, "chumpy")
    monkeypatch.delitem(sys.modules, "chumpy.ch")

    got = fm.load_flame(p, n_shape=10)
    assert "chumpy" not in sys.modules
    assert np.allclose(got.v_template, m.v_template)                 # metres -> mm
    assert np.allclose(got.shapedirs, m.shapedirs)
    assert got.exprdirs.shape[2] == 5
    assert list(got.parents) == [-1, 0, 1, 1, 1]


def test_missing_files_message(tmp_path):
    with pytest.raises(FileNotFoundError) as e:
        fm.find_flame_files(tmp_path)
    assert "flame.is.tue.mpg.de" in str(e.value)


def test_real_flame_loads():
    try:
        files = fm.find_flame_files()
    except FileNotFoundError:
        pytest.skip("FLAME files not downloaded")
    m = fm.load_flame(files["model"])
    assert m.v_template.shape == (5023, 3)
    assert m.faces.shape == (9976, 3)
    V = m.vertices()
    assert 250 < V[:, 1].max() - V[:, 1].min() < 380            # head and neck (FLAME 2023: 319 mm)


def test_loader_rejects_wrong_shapes(tmp_path):
    """Review fix 4: a wrongly laid-out array must fail at load, not give a garbage head."""
    m = toy_model()
    payload = {"v_template": m.v_template / 1000.0,
               "shapedirs": np.concatenate([m.shapedirs, m.exprdirs], axis=2) / 1000.0,
               "posedirs": np.zeros((len(m.v_template), 3, 35)),               # 35, not 36
               "J_regressor": m.J_regressor, "weights": m.weights, "f": m.faces,
               "kintree_table": np.array([[2 ** 32 - 1, 0, 1, 1, 1], [0, 1, 2, 3, 4]])}
    p = tmp_path / "bad.pkl"
    with open(p, "wb") as fh:
        pickle.dump(payload, fh)
    with pytest.raises(ValueError, match="posedirs"):
        fm.load_flame(p, n_shape=10)
    payload["posedirs"] = m.posedirs / 1000.0
    payload["weights"] = m.weights * 2.0                                       # rows sum to 2
    with open(p, "wb") as fh:
        pickle.dump(payload, fh)
    with pytest.raises(ValueError, match="weights"):
        fm.load_flame(p, n_shape=10)
