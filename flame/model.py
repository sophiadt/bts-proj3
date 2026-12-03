"""FLAME head model: vertices from shape, expression and pose. mm throughout.

The licensed files are never committed. Download them from
https://flame.is.tue.mpg.de (and MICA's MediaPipe embedding) into $FLAME_DIR,
default <repo>/flame_data/ (git-ignored).

The FLAME pickle holds chumpy objects. It is read without chumpy or torch:
every chumpy.* class is mapped to a stub that keeps its state, and the array is
taken from that state.
"""
import os
import pickle
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
FLAME_DIR = Path(os.environ.get("FLAME_DIR") or (REPO / "flame_data"))
DOWNLOAD = "https://flame.is.tue.mpg.de"
M_TO_MM = 1000.0
N_JOINTS = 5                      # global, neck, jaw, eye_l, eye_r

# file name candidates, first found wins (searched recursively under FLAME_DIR)
FILES = {
    "model": ("flame2023.pkl", "flame2023_no_jaw.pkl", "generic_model.pkl", "FLAME_NEUTRAL.pkl"),
    "uv_mesh": ("head_template_mesh.obj", "head_template.obj", "FLAME_texture.npz"),
    "mp_embedding": ("mediapipe_landmark_embedding.npz",),
}
WHERE = {
    "model": "FLAME 2023 model, " + DOWNLOAD,
    "uv_mesh": "FLAME texture space (FLAME_texture.npz, or head_template_mesh.obj with UVs), " + DOWNLOAD,
    "mp_embedding": "FLAME Mediapipe Landmark Embedding, " + DOWNLOAD,
}


class FlameModel(object):
    def __init__(self, v_template, shapedirs, exprdirs, posedirs, J_regressor, weights, parents, faces):
        self.v_template = np.asarray(v_template, dtype=np.float64)          # (N,3) mm
        self.shapedirs = np.asarray(shapedirs, dtype=np.float64)            # (N,3,S) mm
        self.exprdirs = np.asarray(exprdirs, dtype=np.float64)              # (N,3,E) mm
        self.posedirs = np.asarray(posedirs, dtype=np.float64)              # (N,3,36) mm
        J = J_regressor.toarray() if hasattr(J_regressor, "toarray") else J_regressor
        self.J_regressor = np.asarray(J, dtype=np.float64)                  # (5,N)
        self.weights = np.asarray(weights, dtype=np.float64)                # (N,5)
        self.parents = np.asarray(parents, dtype=np.int64)
        self.faces = np.asarray(faces, dtype=np.int64)

    @property
    def n_shape(self):
        return self.shapedirs.shape[2]

    @property
    def n_expr(self):
        return self.exprdirs.shape[2]

    def shaped(self, shape=None, expr=None):
        v = self.v_template.copy()
        for dirs, coef in ((self.shapedirs, shape), (self.exprdirs, expr)):
            if coef is not None and len(coef):
                c = np.asarray(coef, dtype=np.float64)
                v += dirs[:, :, :len(c)] @ c
        return v

    def vertices(self, shape=None, expr=None, pose=None):
        """(N,3) mm. pose: (5,3) axis-angle [global, neck, jaw, eye_l, eye_r]."""
        v = self.shaped(shape, expr)
        if pose is None:
            return v
        pose = np.asarray(pose, dtype=np.float64).reshape(N_JOINTS, 3)
        if not pose.any():
            return v
        J = self.J_regressor @ v
        R = rodrigues(pose)
        feat = (R[1:] - np.eye(3)).ravel()
        v = v + self.posedirs @ feat
        G = np.zeros((N_JOINTS, 4, 4))
        for i in range(N_JOINTS):
            local = np.eye(4)
            local[:3, :3] = R[i]
            p = self.parents[i]
            local[:3, 3] = J[i] - (J[p] if p >= 0 else 0.0)
            G[i] = local if p < 0 else G[p] @ local
        # remove the rest-pose joint positions
        rest = np.einsum("kij,kj->ki", G[:, :3, :3], J)
        G[:, :3, 3] -= rest
        T = np.einsum("nk,kij->nij", self.weights, G)
        return np.einsum("nij,nj->ni", T[:, :3, :3], v) + T[:, :3, 3]


def rodrigues(r):
    """(K,3) axis-angle -> (K,3,3)."""
    r = np.asarray(r, dtype=np.float64).reshape(-1, 3)
    th = np.linalg.norm(r, axis=1)
    out = np.tile(np.eye(3), (len(r), 1, 1))
    nz = th > 1e-12
    if nz.any():
        k = r[nz] / th[nz, None]
        Kx = np.zeros((nz.sum(), 3, 3))
        Kx[:, 0, 1], Kx[:, 0, 2] = -k[:, 2], k[:, 1]
        Kx[:, 1, 0], Kx[:, 1, 2] = k[:, 2], -k[:, 0]
        Kx[:, 2, 0], Kx[:, 2, 1] = -k[:, 1], k[:, 0]
        s, c = np.sin(th[nz])[:, None, None], np.cos(th[nz])[:, None, None]
        out[nz] = np.eye(3) + s * Kx + (1 - c) * (Kx @ Kx)
    return out


class _Stub(object):
    """Stands in for any chumpy class; keeps whatever state the pickle gives it."""

    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        if isinstance(state, tuple) and len(state) == 2:          # (dict, slots)
            state = {**(state[0] or {}), **(state[1] or {})}
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


class _Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "chumpy" or module.startswith("chumpy."):
            return _Stub
        if module.split(".")[0] in ("torch",):
            return _Stub
        return super().find_class(module, name)


def _array(x):
    while isinstance(x, _Stub):
        for key in ("x", "r", "a"):
            if key in x.__dict__:
                x = x.__dict__[key]
                break
        else:
            raise ValueError("chumpy object without an array (keys {0})".format(sorted(x.__dict__)))
    return x


def load_flame(path, n_shape=300):
    """FlameModel from FLAME's pickle. shapedirs holds shape then expression
    components; the first n_shape (300 in FLAME) are shape."""
    with open(path, "rb") as fh:
        d = _Unpickler(fh, encoding="latin1").load()
    sd = np.asarray(_array(d["shapedirs"]), dtype=np.float64) * M_TO_MM
    N = sd.shape[0]
    pd = np.asarray(_array(d["posedirs"]), dtype=np.float64) * M_TO_MM
    if pd.size != N * 3 * 36:
        raise ValueError("posedirs has {0} values, expected {1} x 3 x 36".format(pd.size, N))
    pd = pd.reshape(N, 3, 36)
    parents = np.asarray(d["kintree_table"])[0].astype(np.int64)
    parents[0] = -1
    J = _array(d["J_regressor"])
    _check_shapes(d, sd, J, n_shape)
    return FlameModel(v_template=np.asarray(_array(d["v_template"])) * M_TO_MM,
                      shapedirs=sd[:, :, :n_shape], exprdirs=sd[:, :, n_shape:], posedirs=pd,
                      J_regressor=J, weights=np.asarray(_array(d["weights"])),
                      parents=parents, faces=np.asarray(_array(d["f"]), dtype=np.int64))


def _check_shapes(d, sd, J, n_shape):
    """Fail at load on a wrong layout (e.g. a chumpy node that isn't a plain array)."""
    vt = np.asarray(_array(d["v_template"]))
    N = len(vt)
    w = np.asarray(_array(d["weights"]))
    f = np.asarray(_array(d["f"]))
    J = J.toarray() if hasattr(J, "toarray") else np.asarray(J)
    probs = []
    if vt.shape != (N, 3):
        probs.append("v_template {0}".format(vt.shape))
    if sd.ndim != 3 or sd.shape[:2] != (N, 3) or sd.shape[2] <= n_shape:
        probs.append("shapedirs {0}, expected ({1}, 3, > {2})".format(sd.shape, N, n_shape))
    if J.shape != (N_JOINTS, N) or not np.allclose(J.sum(axis=1), 1.0, atol=1e-3):
        probs.append("J_regressor {0}, rows should sum to 1".format(J.shape))
    if w.shape != (N, N_JOINTS) or not np.allclose(w.sum(axis=1), 1.0, atol=1e-3):
        probs.append("weights {0}, rows should sum to 1".format(w.shape))
    if f.ndim != 2 or f.shape[1] != 3 or f.max() >= N:
        probs.append("f {0}".format(f.shape))
    if probs:
        raise ValueError("FLAME file has an unexpected layout: " + "; ".join(probs))


def find_flame_files(flame_dir=None):
    """-> {model, uv_mesh, mp_embedding: Path}. Raises naming every missing file."""
    root = Path(flame_dir) if flame_dir is not None else FLAME_DIR
    found, missing = {}, []
    for key, names in FILES.items():
        hit = None
        if root.exists():
            for name in names:
                hits = sorted(root.rglob(name))
                if hits:
                    hit = hits[0]
                    break
        if hit is None:
            missing.append("  {0} (one of {1}): {2}".format(key, ", ".join(names), WHERE[key]))
        else:
            found[key] = hit
    if missing:
        raise FileNotFoundError("FLAME files missing under {0}:\n{1}\nDownload after accepting the licence at {2}; "
                                "set FLAME_DIR to their folder.".format(root, "\n".join(missing), DOWNLOAD))
    return found
