"""flame.assets: UV layout and the MediaPipe -> FLAME landmark embedding."""
import numpy as np
import pytest

pytest.importorskip("trimesh")

from flame import assets, model as fm                           # noqa: E402


def _tri():
    V = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 10, 0]], float)
    F = np.array([[0, 1, 2], [1, 3, 2]])
    return V, F


def test_embed_vertex_corner():
    V, F = _tri()
    emb = assets.Embedding(faces_idx=np.array([1]), bary=np.array([[1.0, 0, 0]]), mp_index=np.array([7]))
    assert np.allclose(assets.embed(V, F, emb), [[10, 0, 0]])


def test_embed_centroid():
    V, F = _tri()
    emb = assets.Embedding(faces_idx=np.array([0]), bary=np.full((1, 3), 1 / 3), mp_index=np.array([0]))
    assert np.allclose(assets.embed(V, F, emb), [V[F[0]].mean(0)])


def test_uv_obj_roundtrip(tmp_path):
    p = tmp_path / "m.obj"
    p.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nv 1 1 0\n"
                 "vt 0.1 0.1\nvt 0.9 0.1\nvt 0.1 0.9\nvt 0.9 0.9\nvt 0.5 0.5\n"
                 "f 1/1 2/2 3/3\nf 2/5 4/4 3/3\n")
    uv, uvf, faces = assets.load_uv(p)
    assert uv.shape == (5, 2)
    assert np.allclose(uv[4], [0.5, 0.5])
    assert uvf.tolist() == [[0, 1, 2], [4, 3, 2]]
    assert faces.tolist() == [[0, 1, 2], [1, 3, 2]]


def test_embedding_npz(tmp_path):
    p = tmp_path / "e.npz"
    np.savez(p, lmk_face_idx=np.array([3, 4]), lmk_b_coords=np.array([[1, 0, 0], [0, 1, 0]], float),
             landmark_indices=np.array([1, 33]))
    e = assets.load_mp_embedding(p)
    assert e.mp_index.tolist() == [1, 33]
    assert e.bary.shape == (2, 3)


def test_real_embedding():
    try:
        files = fm.find_flame_files()
    except FileNotFoundError:
        pytest.skip("FLAME files not downloaded")
    e = assets.load_mp_embedding(files["mp_embedding"])
    assert len(e.mp_index) == 105
    assert e.mp_index.min() >= 0 and e.mp_index.max() <= 477
    m = fm.load_flame(files["model"])
    uv, uvf, faces = assets.load_uv(files["uv_mesh"])
    assert len(uvf) == len(m.faces)
    assert faces is None or np.array_equal(faces, m.faces)


def test_uv_from_texture_space_npz(tmp_path):
    """FLAME's TextureSpace download ships the UV layout as vt/ft in FLAME_texture.npz."""
    p = tmp_path / "FLAME_texture.npz"
    np.savez(p, vt=np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]]), ft=np.array([[0, 1, 2]], np.uint32),
             mean=np.zeros((4, 4, 3)))
    uv, uvf, faces = assets.load_uv(p)
    assert uv.shape == (3, 2) and uvf.tolist() == [[0, 1, 2]] and uvf.dtype == np.int64
    assert faces is None                       # vertex faces come from the model
