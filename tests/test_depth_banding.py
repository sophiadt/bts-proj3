"""The raw-depth banding check finds a known stripe, ignores face shape, and does not invent one in noise."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import depth_banding as db                                                    # noqa: E402


def _window(stripe_mm=0.0, wavelength_px=12.0, axis=1, noise_mm=0.2, seed=0, size=120):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    bowl = 0.01 * ((xx - size / 2) ** 2 + (yy - size / 2) ** 2)               # face shape: must drop out
    coord = xx if axis == 1 else yy
    return 350.0 + bowl + stripe_mm * np.sin(2 * np.pi * coord / wavelength_px) + rng.normal(0, noise_mm, (size, size))


def test_a_known_stripe_is_found_at_its_wavelength_and_orientation():
    d = _window(stripe_mm=0.3, wavelength_px=12.0, axis=1)
    r = db.analyse_window(d, np.ones_like(d, dtype=bool), permutations=40)
    assert r["above_null"]
    assert abs(r["wavelength_px"] - 12.0) < 1.5
    assert abs(r["orientation_deg"]) < 10                                       # wave vector along the image x axis
    r90 = db.analyse_window(_window(stripe_mm=0.3, wavelength_px=12.0, axis=0), np.ones_like(d, dtype=bool), permutations=40)
    assert abs(abs(r90["orientation_deg"]) - 90) < 10


def test_noise_alone_does_not_rise_above_its_own_null():
    flags = [db.analyse_window(_window(seed=s), np.ones((120, 120), dtype=bool), seed=s, permutations=60)["above_null"] for s in range(6)]
    assert sum(flags) <= 1                                                       # a 99th-percentile null: about 1 chance in 100 each


def test_invalid_pixels_are_left_out_and_a_small_window_is_refused():
    d = _window(stripe_mm=0.3, wavelength_px=12.0)
    valid = np.ones_like(d, dtype=bool)
    valid[:, 50:70] = False
    d[~valid] = np.nan
    r = db.analyse_window(np.nan_to_num(d), valid, permutations=40)
    assert r["n_pixels"] < valid.size and abs(r["wavelength_px"] - 12.0) < 2.0
    assert db.analyse_window(d[:10, :10], np.ones((10, 10), dtype=bool)) is None
