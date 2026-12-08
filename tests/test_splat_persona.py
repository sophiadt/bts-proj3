"""splat/persona.py: upright portrait cameras, splat clean-up, soft grade."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from splat import persona


def _project(K, R, t, P):
    pc = P @ R.T + t
    return np.c_[K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2], K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]], pc[:, 2]


def test_portrait_camera_looks_at_the_head_and_keeps_it_upright():
    Rh = Rotation.from_euler("xyz", [80, 10, -95], degrees=True).as_matrix()   # head lying sideways in the world
    centre = np.array([0.02, -0.01, 0.45])
    for yaw in (-30, 0, 30):
        K, R, t = persona.portrait_camera(centre, Rh, yaw, width=400, height=500)
        uv, z = _project(K, R, t, np.array([centre, centre + Rh @ [0, 0.1, 0], centre + Rh @ [0, 0, 0.1]]))
        assert np.allclose(uv[0], [200, 250], atol=1e-6) and z[0] > 0
        assert uv[1, 1] < uv[0, 1] - 10                       # the head's up is the picture's up
        assert z[2] < z[0]                                    # the face (+z in FLAME) faces the camera
    _, R0, _ = persona.portrait_camera(centre, Rh, 0, 400, 500)
    _, R1, _ = persona.portrait_camera(centre, Rh, 30, 400, 500)
    assert abs(np.degrees(np.arccos(np.clip((np.trace(R0 @ R1.T) - 1) / 2, -1, 1))) - 30) < 1e-6


def test_clean_drops_faint_and_far_away_splats():
    pytest.importorskip("trimesh")                    # persona.clean measures distance to the mesh with it
    s = dict(means=np.array([[0, 0, 0.0], [0, 0, 0.001], [0.5, 0, 0]]), opacity=np.array([0.9, 0.01, 0.9]),
             dc=np.zeros((3, 3)), scales=np.full((3, 3), 0.001), quats=np.tile([1.0, 0, 0, 0], (3, 1)))
    V = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]], float)
    F = np.array([[0, 1, 2]])
    kept = persona.clean(s, V, F, max_dist=0.05, min_opacity=0.05)
    assert kept["means"].shape == (1, 3) and np.allclose(kept["means"][0], 0)


def test_grade_keeps_the_background_and_softens_noise_on_the_subject():
    rng = np.random.default_rng(0)
    img = np.full((64, 64, 3), 0.5) + rng.normal(scale=0.08, size=(64, 64, 3))
    alpha = np.zeros((64, 64))
    alpha[16:48, 16:48] = 1
    bg = np.full((64, 64, 3), 0.2)
    out = persona.grade(img, alpha, bg)
    assert np.allclose(out[0, 0], 0.2, atol=0.02)
    assert out[24:40, 24:40].std() < 0.7 * img[24:40, 24:40].std()


def test_room_fill_hides_the_person_and_keeps_the_room():
    img = np.zeros((60, 80, 3))
    img[:, :40] = [0.8, 0.5, 0.2]                               # warm wall left
    img[:, 40:] = [0.2, 0.3, 0.6]                               # blue window right
    person = np.zeros((60, 80), bool)
    person[20:, 30:50] = True
    img[person] = [1, 1, 1]                                      # white shirt
    room = persona.room_fill(img, person, blur_px=2)
    assert room[40, 32].max() < 0.9                              # no shirt left where the person was
    assert abs(room[5, 5, 0] - 0.8) < 0.05 and abs(room[5, 75, 2] - 0.6) < 0.05


def test_dissolve_fades_the_body_to_nothing_at_the_bottom():
    alpha = np.ones((100, 50))
    a = persona.dissolve(alpha, fade=(0.5, 0.9), edge_px=2)
    assert a[20, 25] > 0.95 and a[95, 25] < 0.02 and a[70, 25] < a[55, 25]
