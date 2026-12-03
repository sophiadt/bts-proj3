"""flame.detail: subdivision keeping UVs, and the scan detail pass."""
import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from flame.detail import add_detail, subdivide                   # noqa: E402
from flame.scan import Scan                                      # noqa: E402


def test_subdivide_keeps_uv_match():
    ico = trimesh.creation.icosphere(subdivisions=1, radius=90.0)
    V, F = np.asarray(ico.vertices), np.asarray(ico.faces)
    # a UV layout with its own topology: every face gets its own three UV corners
    uvf = np.arange(3 * len(F)).reshape(-1, 3)
    rng = np.random.default_rng(0)
    uv = rng.random((3 * len(F), 2))
    V2, F2, uv2, uvf2 = subdivide(V, F, uv, uvf)
    assert len(F2) == 4 * len(F) and len(uvf2) == 4 * len(F)
    for k in range(len(F)):
        for child in range(4):
            i = 4 * k + child                           # trimesh keeps each face's 4 children together
            c = uv2[uvf2[i]].mean(0)
            b = trimesh.triangles.points_to_barycentric(uv[uvf[k]][None], c[None])[0]
            assert (b > -1e-9).all()
            c3 = V2[F2[i]].mean(0)
            b3 = trimesh.triangles.points_to_barycentric(V[F[k]][None], c3[None])[0]
            assert np.allclose(b, b3, atol=1e-9)        # same child in 3D and in UV


def test_detail_moves_toward_scan():
    ico = trimesh.creation.icosphere(subdivisions=3, radius=90.0)
    V, F = np.asarray(ico.vertices), np.asarray(ico.faces)
    big = trimesh.creation.icosphere(subdivisions=5, radius=92.0)
    scan = Scan(capture_id="toy", views={}, landmarks=np.zeros((478, 3)), valid=np.zeros(478, bool),
                cloud=np.asarray(big.vertices), cloud_normals=np.asarray(big.vertex_normals))
    V2, info = add_detail(V, F, scan)
    move = np.linalg.norm(V2 - V, axis=1)
    assert 1.0 <= np.median(move) <= 2.0
    assert move.max() <= 4.0 + 1e-9
