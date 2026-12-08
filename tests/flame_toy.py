"""A small stand-in for FLAME, so the flame/ tests run without the licensed files.

An icosphere head (radius 90 mm) with seeded random shape and expression
directions and five joints in FLAME's order [global, neck, jaw, eye_l, eye_r].
The lower-front cap is skinned to the jaw; everything else to the global joint.
"""
import numpy as np
import trimesh

from flame.model import FlameModel

JOINT_SPOTS = np.array([[0, 0, 0], [0, -80, 0], [0, -40, 60], [30, 25, 80], [-30, 25, 80]], float)


def toy_model(n_shape=10, n_expr=5, seed=0):
    ico = trimesh.creation.icosphere(subdivisions=3, radius=90.0)
    V = np.asarray(ico.vertices, dtype=np.float64)
    F = np.asarray(ico.faces, dtype=np.int64)
    n = len(V)
    rng = np.random.default_rng(seed)

    def smooth_dirs(k):
        # low-frequency fields so the shapes look like shapes, not noise
        d = np.zeros((n, 3, k))
        for j in range(k):
            a = rng.normal(size=(3, 3))
            d[:, :, j] = np.tanh(V / 90.0 @ a) * 5.0
        return d

    jreg = np.zeros((5, n))
    for j, spot in enumerate(JOINT_SPOTS):
        jreg[j, np.argmin(np.linalg.norm(V - spot, axis=1))] = 1.0
    jreg[0] = 1.0 / n                     # root joint at the centre, like a real head's
    jaw = (V[:, 1] < -40) & (V[:, 2] > 20)
    weights = np.zeros((n, 5))
    weights[jaw, 2] = 1.0
    weights[~jaw, 0] = 1.0
    return FlameModel(v_template=V, shapedirs=smooth_dirs(n_shape), exprdirs=smooth_dirs(n_expr),
                      posedirs=np.zeros((n, 3, 36)), J_regressor=jreg, weights=weights,
                      parents=np.array([-1, 0, 1, 1, 1]), faces=F)


def toy_embedding(model, n=60, seed=1):
    """n landmarks on random faces, MediaPipe indices 0..n-1."""
    from flame.assets import Embedding
    rng = np.random.default_rng(seed)
    fidx = rng.choice(len(model.faces), size=n, replace=False)
    b = rng.dirichlet([2.0, 2.0, 2.0], size=n)
    return Embedding(faces_idx=fidx, bary=b, mp_index=np.arange(n))
