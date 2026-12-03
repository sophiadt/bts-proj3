"""FLAME's UV layout and the MediaPipe -> FLAME landmark embedding."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Embedding:
    faces_idx: np.ndarray      # (L,) FLAME face per landmark
    bary: np.ndarray           # (L,3) barycentric weights in that face
    mp_index: np.ndarray       # (L,) MediaPipe landmark index (0..477)


def embed(V, faces, emb):
    """(L,3) landmark points on the mesh V."""
    tri = np.asarray(V)[np.asarray(faces)[emb.faces_idx]]          # (L,3,3)
    return np.einsum("lk,lkj->lj", emb.bary, tri)


def load_mp_embedding(path):
    """MICA's mediapipe_landmark_embedding.npz."""
    d = np.load(path, allow_pickle=False)
    return Embedding(faces_idx=np.asarray(d["lmk_face_idx"], dtype=np.int64).ravel(),
                     bary=np.asarray(d["lmk_b_coords"], dtype=np.float64).reshape(-1, 3),
                     mp_index=np.asarray(d["landmark_indices"], dtype=np.int64).ravel())


def load_uv(path):
    """-> (uv (T,2), uv_faces (F,3), faces (F,3) or None).

    From an OBJ with `f v/vt` faces (kept in file order, never re-indexed), or
    from FLAME's TextureSpace FLAME_texture.npz (vt, ft; its faces follow the
    model's, so None is returned for them)."""
    if str(path).endswith(".npz"):
        with np.load(path) as d:
            return (np.asarray(d["vt"], dtype=np.float64), np.asarray(d["ft"], dtype=np.int64), None)
    uv, faces, uvf = [], [], []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "vt":
                uv.append([float(parts[1]), float(parts[2])])
            elif parts[0] == "f":
                corners = [c.split("/") for c in parts[1:]]
                if len(corners) != 3:
                    raise ValueError("{0}: non-triangle face".format(path))
                if any(len(c) < 2 or not c[1] for c in corners):
                    raise ValueError("{0}: face without UV indices".format(path))
                faces.append([int(c[0]) - 1 for c in corners])
                uvf.append([int(c[1]) - 1 for c in corners])
    return (np.asarray(uv, dtype=np.float64), np.asarray(uvf, dtype=np.int64),
            np.asarray(faces, dtype=np.int64))
