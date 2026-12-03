"""flame.scan: the merged capture scan in the lab fit frame."""
import numpy as np
import pytest

pytest.importorskip("trimesh")

import config                                                    # noqa: E402
from pipeline import canonical as mp                             # noqa: E402

BURST = "s01_20261110T212937Z_burst"


def test_burst_scan():
    if not (config.CAPTURES_DIR / "s01" / BURST).exists():
        pytest.skip("burst capture not in this checkout")
    from flame.scan import load_scan
    s = load_scan(BURST)
    assert s.capture_id == BURST
    assert s.valid.sum() > 350
    assert len(s.cloud) > 5000
    assert s.cloud_normals.shape == s.cloud.shape
    z = s.landmarks[s.valid, 2]
    assert s.landmarks[mp.NOSE_TIP, 2] - z.min() < 8.0             # face toward -Z: nose near the front
    assert s.landmarks[mp.NOSE_TIP, 2] < s.landmarks[mp.CHIN, 2]
    assert set(s.views) == {"front", "left", "right"}
