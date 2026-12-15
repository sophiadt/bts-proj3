"""The regional detail gain machinery must not change anything by itself (checked on the committed s01 captures)."""
import numpy as np

from test_pipeline import BURST, GUIDED, needs_capture, needs_export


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
