"""splat/lab.py: the lab (Ziva) skin placed on the splat, and its motion driving the splat."""
import numpy as np
from scipy.spatial.transform import Rotation

from splat import lab


def _fit(scale, R, t):
    return dict(scale=scale, R=R, t=np.asarray(t, float))


def test_fit_change_maps_the_old_fits_frame_onto_the_new_one():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(20, 3)) * 50                              # FLAME canonical points
    R0 = Rotation.from_euler("xyz", [5, -20, 3], degrees=True).as_matrix()
    R1 = Rotation.from_euler("xyz", [80, 10, -95], degrees=True).as_matrix()
    old, new = _fit(1.1, R0, [1, 2, 3]), _fit(1.2, R1, [40, -5, 450])
    s, R, t = lab.fit_change(old, new)
    V_old = old["scale"] * P @ R0.T + old["t"]
    V_new = new["scale"] * P @ R1.T + new["t"]
    assert np.allclose(s * V_old @ R.T + t, V_new)


def test_transfer_motion_scales_the_generic_heads_displacements_onto_the_subject():
    rest = np.zeros((4, 3))
    generic_rest = np.full((4, 3), 7.0)
    frames = np.stack([generic_rest, generic_rest + [0, -10, 0]])
    out = lab.transfer_motion(rest, frames, generic_rest, scale=0.5)
    assert out.shape == (2, 4, 3)
    assert np.allclose(out[0], 0) and np.allclose(out[1], [0, -5, 0])

