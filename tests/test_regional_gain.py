"""The regional detail gain machinery must not change anything by itself (checked on the committed s01 captures)."""
import sys
from pathlib import Path

import numpy as np

from test_pipeline import BURST, GUIDED, needs_capture, needs_export

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


def _fit(cid, **override):
    from pipeline import capture as cap, fit_subject as fs, fixture as fxm, merge_views, mouth
    lab, F = mouth.load_lab_mesh(mouth.SKIN)
    fixture = fxm.load_fixture()
    mv = merge_views.merge(cap.load_capture(cap.resolve_capture(cid)), fixture, lab)
    with fs.overrides(**override):
        return fs.fit_skin(lab, F, mv, fixture, mv["scale"], gap_ref=mv["scale"] * lab, verbose=False, smooth_skin=fs.SMOOTH_SKIN_ITERS)


@needs_export
@needs_capture(BURST, GUIDED)
def test_every_region_at_the_global_gain_reproduces_the_default_skin_exactly():
    from pipeline import detail, fit_subject as fs
    uniform = {r: fs.DETAIL_GAIN for r in detail.REGIONS}
    for cid in (BURST, GUIDED):
        X_a, _x0, _c = _fit(cid)
        X_b, _x0, _c = _fit(cid, detail_gain_regions=uniform)
        assert np.array_equal(X_a, X_b), cid                      # byte for byte, not just close


@needs_export
@needs_capture(BURST)
def test_fit_report_regions_carry_coverage_and_status():
    from pipeline import region_metrics as rm
    _X, _x0, ctx = _fit(BURST)
    feats = ctx["metrics"]["features"]
    assert set(feats) >= {"nose", "brow", "cheeks", "chin", "lips"}
    for name, f in feats.items():
        assert {"coverage", "n_seen", "n_total", "status"} <= set(f), name
        assert f["status"] == ("ok" if f["coverage"] >= rm.REGION_COVERAGE_FLOOR else "insufficient")


# --- the reliability tools and the pre-registered rule, on synthetic inputs (no capture needed) -------------------------------

def _entry(value, coverage=0.9):
    from pipeline import region_metrics as rm
    idx = np.arange(100)
    seen = np.zeros(100, dtype=bool)
    seen[:int(round(coverage * 100))] = True
    return rm.entry(value, idx, seen)


def _rel(values, coverage=None, coherence=0.2):
    coverage = coverage or {}
    return {k: {"R_half": _entry(v, coverage.get(k, 0.9)), "r": v, "n": 90, "detail_rms_mm": 0.3,
                "banding": {"coherence": coherence, "dominant_wavelength_mm": 15.0, "peak_power_frac": 0.4}}
            for k, v in values.items()}


def _ctrl(pos=0.9, neg=0.05, names=("nose", "forehead", "cheeks")):
    def table(v, coh):
        return {k: {"R_half": _entry(v), "banding": {"coherence": coh, "dominant_wavelength_mm": 15.0, "peak_power_frac": 0.4}}
                for k in names}
    return {"positive": [table(pos, 0.3)], "negative": [table(neg, 0.3)], "banding v16": [table(0.6, 0.8)]}


def test_halves_are_complementary_and_repeatable():
    import regional_gain as rg
    a, b = rg.half_masks(1000, seed=3)
    assert not (a & b).any() and (a | b).all()
    assert 400 < a.sum() < 600
    a2, _b2 = rg.half_masks(1000, seed=3)
    assert np.array_equal(a, a2)


def test_half_normals_are_recomputed_and_keep_the_orientation_of_the_originals():
    import regional_gain as rg
    rng = np.random.default_rng(0)
    cloud = np.c_[rng.uniform(0, 30, (600, 2)), rng.normal(0, 0.05, 600)]
    mv = {"cloud": cloud, "cloud_normals": np.tile([0.0, 0.0, -1.0], (600, 1)), "cloud_view": np.zeros(600, dtype=int)}
    keep = rng.random(600) < 0.5
    out = rg.subset_mv(mv, keep)
    assert out["cloud"].shape == (keep.sum(), 3) and out["cloud_normals"].shape == (keep.sum(), 3)
    assert (out["cloud_normals"][:, 2] < -0.9).all()                      # flat sheet: normals along -z, like the originals
    assert np.allclose(np.linalg.norm(out["cloud_normals"], axis=1), 1.0)


def test_rule_scales_a_gain_down_by_reliability_relative_to_the_nose_and_never_above_the_global_gain():
    import regional_gain as rg
    rel = _rel({"nose": 0.9, "forehead": 0.45, "cheeks": 0.99})
    out = rg.decide(rel, _ctrl(), {"nose": None, "forehead": None, "cheeks": None}, detail_gain=0.8)
    assert out["test_valid"] and out["case"] == "ratio rule"
    assert out["gains"]["forehead"] == 0.4                                 # 0.8 * 0.45 / 0.9
    assert out["gains"]["nose"] == 0.8
    assert out["gains"]["cheeks"] == 0.8                                   # more reliable than the nose: still capped at the global gain


def test_rule_keeps_the_global_gain_where_coverage_is_insufficient_and_flags_banding_without_a_value():
    import regional_gain as rg
    rel = _rel({"nose": 0.9, "forehead": 0.3, "cheeks": 0.3}, coverage={"forehead": 0.4})
    rel["cheeks"]["banding"]["coherence"] = 0.9
    out = rg.decide(rel, _ctrl(), {"nose": 0.5, "forehead": 0.5, "cheeks": 0.5}, detail_gain=0.8)
    assert "forehead" in out["kept"] and "forehead" not in out["gains"]    # insufficient: no data to decide on
    assert "cheeks" in out["flagged"] and "cheeks" not in out["gains"]     # flagged: a flag, not a value
    assert out["gains"]["nose"] == 0.8


def test_rule_does_not_apply_the_ratio_when_the_nose_itself_is_not_reproducible():
    import regional_gain as rg
    rel = _rel({"nose": 0.4, "forehead": 0.2, "cheeks": 0.4})
    out = rg.decide(rel, _ctrl(), {}, detail_gain=0.8)
    assert out["gains"] is None and "not applied" in out["case"]
    assert "global gain" in out["reading"]                                  # read as a global-gain question, not a regional one


def test_rule_refuses_when_a_control_disagrees():
    import regional_gain as rg
    rel = _rel({"nose": 0.9, "forehead": 0.5, "cheeks": 0.9})
    weak_positive = rg.decide(rel, _ctrl(pos=0.5), {}, detail_gain=0.8)
    leaky_negative = rg.decide(rel, _ctrl(neg=0.35), {}, detail_gain=0.8)
    for out in (weak_positive, leaky_negative):
        assert out["gains"] is None and not out["test_valid"]


def test_a_control_counts_against_the_test_by_its_worst_seed():
    import regional_gain as rg
    ctrl = _ctrl()
    ctrl["negative"].append(_ctrl(neg=0.31)["negative"][0])                 # one bad seed among two
    out = rg.decide(_rel({"nose": 0.9, "forehead": 0.5, "cheeks": 0.9}), ctrl, {}, detail_gain=0.8)
    assert not out["test_valid"] and abs(out["negative_control_R_nose_max"] - 0.31) < 1e-9


def test_flag_threshold_exists_only_where_the_banding_controls_separate_from_the_others():
    import regional_gain as rg
    ctrl = _ctrl()
    thr = rg.calibrate_flag(ctrl)
    assert abs(thr["nose"] - 0.55) < 1e-9                                   # midway between 0.3 and 0.8
    ctrl["banding v16"][0]["forehead"]["banding"]["coherence"] = 0.2        # now below the controls
    assert rg.calibrate_flag(ctrl)["forehead"] is None                      # not separable: not calibrated, the flag means nothing


def _row(**lumpiness):
    from pipeline import region_metrics as rm
    idx, seen = np.arange(100), np.ones(100, dtype=bool)
    return {"regions": {r: {"lumpiness_vs_lab": rm.entry(v, idx, seen)} for r, v in lumpiness.items()}}


def test_interaction_is_the_gap_between_the_single_effect_and_the_combined_effect():
    import regional_gain as rg
    base = _row(forehead=5.0, cheeks=3.0)
    singles = {("forehead", 0.4): _row(forehead=4.0, cheeks=3.0), ("cheeks", 0.4): _row(forehead=5.0, cheeks=2.5)}
    combo = _row(forehead=4.05, cheeks=2.5)                              # the forehead moved 5 % less than alone
    out = rg.interaction(base, singles, combo, {"forehead": 0.4, "cheeks": 0.4})
    assert abs(out["forehead"]["gap"] - 0.05) < 1e-9 and not out["forehead"]["flag"]
    assert out["cheeks"]["gap"] == 0 and not out["cheeks"]["flag"]
    leaky = rg.interaction(base, singles, _row(forehead=4.4, cheeks=2.5), {"forehead": 0.4, "cheeks": 0.4})
    assert leaky["forehead"]["flag"]                                       # 40 % of its own effect lost in the blend
