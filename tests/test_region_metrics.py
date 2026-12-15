"""pipeline/region_metrics.py and detail.partition/core: regions are disjoint, cover the skin, and no value travels without coverage."""
import numpy as np
import pytest

from pipeline import detail, region_metrics as rm


def _grid(n=21, step=1.0, bumpy=None):
    xs, ys = np.meshgrid((np.arange(n) - n // 2) * step, (np.arange(n) - n // 2) * step)
    z = np.zeros(n * n)
    if bumpy is not None:                                    # a deterministic ripple on the vertices in `bumpy`
        z[bumpy] = 0.6 * np.sin(1.9 * xs.ravel()[bumpy]) * np.cos(2.3 * ys.ravel()[bumpy])
    z = z + 0.004 * (xs.ravel() ** 2 + ys.ravel() ** 2)      # a shallow bowl: the "lab skin" has some curvature to take a ratio of
    V = np.c_[xs.ravel(), ys.ravel(), z]
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    F = np.r_[np.c_[a.ravel(), d.ravel(), b.ravel()], np.c_[a.ravel(), c.ravel(), d.ravel()]]
    return V, F


def test_partition_is_disjoint_complete_and_resolved_by_priority_not_dict_order():
    n = 100
    fr = {"lips": np.arange(0, 40), "nose": np.arange(30, 60), "cheeks": np.arange(55, 70)}
    part = detail.partition(fr, n)
    total = sum(len(v) for v in part.values())
    assert total == n                                                       # nothing counted twice, nothing dropped
    assert len(np.unique(np.concatenate(list(part.values())))) == n
    assert set(part["nose"]) & set(part["lips"]) == set()
    assert set(range(30, 40)) <= set(part["nose"])                          # nose outranks lips (the old later-key-wins order)
    assert set(range(55, 60)) <= set(part["cheeks"])                        # cheeks outrank nose
    assert set(part["rest"]) == set(range(70, 100))
    flipped = detail.partition({k: fr[k] for k in ("cheeks", "nose", "lips")}, n)
    assert all(np.array_equal(part[k], flipped[k]) for k in fr)             # the dict's order does not matter


def test_partition_matches_the_old_owner_rule_on_the_lab_regions_order():
    n = 60
    fr = {"lips": np.arange(0, 30), "nose": np.arange(20, 40), "chin": np.arange(35, 50), "brow": np.arange(45, 55)}
    owner = np.full(n, "", dtype=object)
    for name, idx in fr.items():                                            # what feature_metric did: later key wins
        owner[idx] = name
    part = detail.partition(fr, n)
    for name in fr:
        assert set(np.flatnonzero(owner == name)) == set(part[name])


def test_core_removes_the_strip_the_blend_leaks_across():
    V, F = _grid(21)
    idx = np.flatnonzero(V[:, 0] < 0)                                       # left half
    c = detail.core(idx, F, len(V), rings=3)
    assert set(c) < set(idx)
    assert V[c, 0].max() <= -3 + 1e-9                                       # three rings in from the border at x = 0
    assert len(detail.core(idx, F, len(V), rings=0)) == len(idx)


def test_gain_field_resolves_an_overlap_by_priority_whatever_the_order_asked():
    V, F = _grid(21)
    regions = {"nose": np.arange(0, 220), "cheeks": np.arange(200, 300)}
    a = detail.gain_field(len(V), F, regions, 0.8, {"nose": 1.0, "cheeks": 0.2}, blend_iters=0)
    b = detail.gain_field(len(V), F, regions, 0.8, {"cheeks": 0.2, "nose": 1.0}, blend_iters=0)
    assert np.array_equal(a, b)
    assert np.all(a[200:220] == 0.2)                                        # the overlap belongs to cheeks (higher priority)


def test_entry_status_follows_the_floor_and_fmt_never_prints_a_bare_number():
    seen = np.zeros(100, dtype=bool)
    seen[:60] = True
    ok = rm.entry(1.22, np.arange(100), seen)
    assert ok["status"] == "ok" and ok["coverage"] == 0.6 and ok["n_seen"] == 60 and ok["n_total"] == 100
    low = rm.entry(1.22, np.arange(100), seen & (np.arange(100) < 59))
    assert low["status"] == "insufficient"
    assert rm.fmt(low, " mm") == "1.22 mm (59% seen, insufficient)"
    assert rm.fmt(rm.entry(None, np.arange(10), seen)) == "n/a (100% seen, ok)"
    assert rm.fmt(rm.entry(7, np.arange(10), seen)).startswith("7 ")      # a count prints as a count
    assert rm.entry(1.0, np.array([], dtype=int), seen)["status"] == "insufficient"   # an empty region is never "ok"


def test_seen_mask_needs_the_scan_close_and_no_tether():
    ctx = {"face_region": np.array([1, 1, 1, 0], bool), "near": np.array([1.0, np.inf, 2.0, 1.0]),
           "unseen_ramp": np.array([0.0, 0.0, 0.3, 0.0])}
    assert rm.seen_mask(ctx).tolist() == [True, False, False, False]


def test_table_is_over_seen_vertices_only_so_unseen_roughness_or_smoothness_cannot_leak_in():
    V0, F = _grid(21)
    left = np.flatnonzero(V0[:, 0] < 0)
    right = np.flatnonzero(V0[:, 0] >= 0)
    X, _ = _grid(21, bumpy=right)                                           # the right half is rough
    seen = np.zeros(len(V0), dtype=bool)
    seen[left] = True                                                       # ...and unseen; the left half is flat and seen
    fr = {"cheeks": np.arange(len(V0))}                                     # one region over the whole grid
    t = rm.table(X, V0, F, V0, fr, seen)["cheeks"]["lumpiness_vs_lab"]
    assert t["coverage"] == pytest.approx(len(left) / len(V0))
    assert t["status"] == "insufficient"                                    # 52% seen is under the floor
    t_all = rm.table(X, V0, F, V0, fr, np.ones(len(V0), dtype=bool))["cheeks"]["lumpiness_vs_lab"]
    assert t_all["status"] == "ok"
    # seen-only the surface is the smooth bowl (ratio near 1); with the rough half counted in it is much larger
    assert t["value"] is not None and t_all["value"] is not None
    assert t_all["value"] > 1.5 * t["value"]                                # the rough, unseen half is what makes it large


def test_compare_reports_intersection_and_full_and_flags_a_status_change():
    V0, F = _grid(21)
    X_a, _ = _grid(21, bumpy=np.flatnonzero(V0[:, 0] < -4))                 # run A: rough on the left only
    X_b, _ = _grid(21, bumpy=np.flatnonzero(V0[:, 0] < -4))
    seen_a = V0[:, 0] < 2                                                   # A sees 12 columns
    seen_b = np.ones(len(V0), dtype=bool)                                   # B sees everything (the new view arrived)
    fr = {"cheeks": np.arange(len(V0))}
    c = rm.compare(X_a, seen_a, V0 * 1.0, X_b, seen_b, V0 * 1.0, F, fr)["cheeks"]
    assert c["status_change"] is True                                       # insufficient -> ok
    assert c["full"]["a"]["coverage"] < c["full"]["b"]["coverage"]
    assert c["intersection"]["coverage"] == pytest.approx(seen_a.mean())    # the intersection is A's seen set
    assert c["intersection"]["delta"] == pytest.approx(0.0, abs=1e-12)      # same surface on the shared skin: no change
    assert "value" not in c["intersection"]


def test_feature_metric_with_seen_adds_coverage_and_status_to_every_region():
    rng = np.random.default_rng(3)
    V, F = _grid(31)
    cloud = V[rng.choice(len(V), 600)] + np.array([0.0, 0.0, 0.1])
    fr = {"nose": np.flatnonzero(V[:, 0] < 0), "chin": np.flatnonzero(V[:, 0] >= 0)}
    seen = V[:, 0] < 0
    out = detail.feature_metric(V, F, cloud, fr, seen=seen)
    assert out["nose"]["status"] == "ok" and out["nose"]["coverage"] == 1.0
    assert out["chin"]["status"] == "insufficient" and out["chin"]["coverage"] == 0.0
    assert "coverage" not in detail.feature_metric(V, F, cloud, fr)["nose"]          # unchanged when seen is not given


def test_split_half_reads_agreement_and_none_when_there_is_nothing_to_compare():
    rng = np.random.default_rng(0)
    sig = rng.normal(0, 1.0, 400)
    a, b = sig + rng.normal(0, 0.3, 400), sig + rng.normal(0, 0.3, 400)
    s = rm.split_half(a, b, np.ones(400, dtype=bool))
    assert s["r"] > 0.85 and s["R_half"] > s["r"]                           # Spearman-Brown raises the half-vs-half r
    n = rm.split_half(rng.normal(0, 1, 400), rng.normal(0, 1, 400), np.ones(400, dtype=bool))
    assert abs(n["r"]) < 0.2                                                # independent noise: no agreement
    assert rm.split_half(a, b, np.arange(400) < 10)["R_half"] is None       # too few vertices
    assert rm.split_half(np.zeros(400), b, np.ones(400, dtype=bool))["r"] is None   # no variance


def _plane_points(step=1.0, n=70, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(n) * step, np.arange(n) * step)
    P = np.c_[xs.ravel(), ys.ravel(), np.zeros(n * n)] + rng.normal(0, 0.05, (n * n, 3)) * [1, 1, 0]
    return P


def test_banding_sees_stripes_and_their_wavelength_and_not_noise():
    P = _plane_points()
    stripes = 0.4 * np.sin(2 * np.pi * (P[:, 0] * np.cos(0.3) + P[:, 1] * np.sin(0.3)) / 7.0)
    b = rm.banding(P, stripes, np.arange(len(P)))
    assert b["coherence"] > 0.9 and b["peak_power_frac"] > 0.3
    assert b["dominant_wavelength_mm"] == pytest.approx(7.0, rel=0.2)
    noise = np.random.default_rng(1).normal(0, 0.4, len(P))
    q = rm.banding(P, noise, np.arange(len(P)))
    assert q["coherence"] < 0.35 and q["peak_power_frac"] < b["peak_power_frac"]
    blobs = 0.4 * np.sin(P[:, 0] / 3.0) * np.sin(P[:, 1] / 3.0)             # no single direction
    assert rm.banding(P, blobs, np.arange(len(P)))["coherence"] < b["coherence"]
    assert rm.banding(P, stripes, np.arange(8)) is None                     # a region too small to say
