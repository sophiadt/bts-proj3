"""Regional detail gain: is the detail pass's work in a region signal or noise, and what does each gain cost? (mayapy or numpy+scipy Python)

    $MP tools/regional_gain.py controls                      # synthetic positive, negative and banding controls
    $MP tools/regional_gain.py reliability CAPTURE [--cross OTHER] [--controls RUN_DIR]
    $MP tools/regional_gain.py sweep CAPTURE [--combo forehead=0.4,cheeks=0.4] [--no-heldout] [--combo-only]

reliability: the scan is split at random into two halves; each half is fitted at the pipeline's detail gain and at gain 0
(everything else identical, the denoise window halved to match the halved density), and the detail displacement
d = (gain 0.8 fit - gain 0 fit) along the normals is compared half against half, region by region, over seen skin only.
R_half = 2r / (1 + r) is the reliability of the full scan's detail displacement.

WHAT R IS NOT. It bounds random error only. Both halves come from one session, sensor and pose, so they share any systematic
artefact (structured-light banding on the forehead is the candidate): a faithfully reproduced artefact makes the halves agree and
R high. So R can only be used to LOWER a gain, never to raise or defend one, and it is printed with that caveat, with the
cross-session figure (burst against guided: independent frames, but the expression differs, so a lower bound), and with a
banding flag (pipeline/region_metrics.banding) whose threshold comes from three synthetic controls run through the same code:
  positive  a smooth random relief of known size on the lab skin, 1 mm noise: R high
  negative  the smooth lab skin, noise only: R near 0
  banding   the smooth lab skin plus a deterministic stripe offset along the rays (0.5 mm; periods of 8, 16, 32 depth pixels, and
            16 horizontal): no real structure, yet R high. It models a generic periodic artefact along the rays, not the geometry
            of TrueDepth's dot pattern, so it calibrates the flag; it does not reproduce the real artefact.

The controls run on several seeds (noise and split). A control counts against the test by its worst seed: the positive control's
lowest R_nose and the negative control's highest. This was fixed after the first single-seed run read the negative control's nose
at 0.302 against the 0.3 line, and before any further seed was run.

Fine-scale supplement (added after the first real reliability run, so exploratory and separate from the rule: it does not gate). That
run read R_half 0.86-0.97 in every region, but d is dominated by its smooth part (what the stiff fit leaves between itself and the
scan), which both halves reproduce, and lumpiness is the fine-scale part. So R is also computed on d minus HF_SMOOTH_ITERS passes of
neighbour averaging (features narrower than roughly 10 mm), against its own controls: a positive control with fine-scale relief
(FINE_RELIEF_RMS_MM, FINE_RELIEF_ITERS passes of smoothing), and the same noise and stripe controls. It is read the same way: a region
whose fine-scale R sits inside the noise-only range has fine detail that is not reproducible; stripes make it higher, not lower.

sweep: each region at SWEEP_GAINS with every other region at the global gain (a sparse `detail_gain_regions`, so no new ablation rows),
each row measured per region over seen skin only (lumpiness against the lab skin, scan-to-skin median, folds; coverage and status with
every value) and globally (RMS, folds, 5-fold held-out landmark error). Then one combination (default: forehead and cheeks at 0.4, the
earlier test) is fitted and compared with what adding the single-region effects predicts: a gap above INTERACTION_FLAG (10 % of the
single-region effect) means the blend between regions leaks and `blend_iters` is revisited. A seam picture of the gain field and of
the (combination - global) displacement is saved.

The pre-registered rule for a region's gain (written before any number existed, tools/regional_gain.decide):
  R_nose >= 0.7 and the controls valid:  g = min(0.8, 0.8 R_region / R_nose) rounded to 0.1; regions with insufficient
                                         coverage keep 0.8; a banding-like region gets the flag, not a value.
  R_nose < 0.7:                          the ratio rule is NOT applied (it would keep the status quo by construction). Suspect the
                                         test first; if it is valid, the finding is that the global gain is too high.
"""
import argparse
import sys
import time
from pathlib import Path

for _p in (Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np                                               # noqa: E402

import config                                                    # noqa: E402
from core import geometry as geo                                 # noqa: E402
from core import io as cio                                       # noqa: E402
from pipeline import capture as cap                              # noqa: E402
from pipeline import detail as detail_mod                        # noqa: E402
from pipeline import fit_subject as fs                           # noqa: E402
from pipeline import fixture as fx                               # noqa: E402
from pipeline import merge_views, mouth, nonrigid                # noqa: E402
from pipeline import region_metrics as rm                        # noqa: E402

R_NOSE_MIN = 0.7            # below this the nose itself is not reproducible: the ratio rule is not applied
POSITIVE_R_MIN = 0.7        # the positive control must read R at least this at the nose for the test to count as valid
NEGATIVE_R_MAX = 0.3        # ...and the negative control no more than this
CAVEAT = ("R bounds random error only: both halves share the session's sensor and pose, so a systematic artefact (banding) "
          "raises it. It can lower a gain, never raise or defend one.")
BAND_PERIODS_PX = (8.0, 16.0, 32.0)      # stripe periods of the banding controls, in depth pixels (a ray sample is 2 px)
BAND_AMP_MM = 0.5
RELIEF_RMS_MM, RELIEF_SMOOTH_ITERS = 1.5, 60
SWEEP_GAINS = (0.0, 0.2, 0.4, 1.0)
DEFAULT_COMBO = {"forehead": 0.4, "cheeks": 0.4}
INTERACTION_FLAG = 0.10
FINE_RELIEF_RMS_MM, FINE_RELIEF_ITERS = 1.0, 8
HF_SMOOTH_ITERS = 6


def caveat_line():
    return "R_half caveat: " + CAVEAT


# --- the detail displacement field ---------------------------------------------------------------------------------------------

def half_masks(n, seed=0):
    """Two complementary random halves of n scan points (fixed seed): no parity of the pixel grid can alias a periodic artefact."""
    pick = np.random.default_rng(seed).random(n) < 0.5
    return pick, ~pick


def subset_mv(mv, keep, k_normals=6):
    """merge_views output restricted to the scan points `keep`. The normals are recomputed from the half (the full cloud's
    neighbours would have been in both halves, sharing their noise) and oriented like the originals."""
    cloud = mv["cloud"][keep]
    n = nonrigid.cloud_normals(cloud, k=k_normals)
    sign = np.sign((n * mv["cloud_normals"][keep]).sum(axis=1))
    sign[sign == 0] = 1.0
    return dict(mv, cloud=cloud, cloud_normals=n * sign[:, None], cloud_view=mv["cloud_view"][keep])


def detail_field(lab, F, fixture, mv, s, denoise_k=None, gain=None):
    """The detail pass's own displacement: (fit at the pipeline's detail gain - fit at gain 0) along the normals of the gain-0
    skin, with everything else (denoise, Taubin, holes) identical. -> (d (N,), seen mask, fit at gain, ctx)."""
    gain = fs.DETAIL_GAIN if gain is None else gain
    k = fs.DENOISE_K if denoise_k is None else denoise_k
    with fs.overrides(denoise_k=k, detail_gain=0.0):
        X0, _x, _c = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=s * lab, verbose=False)
    with fs.overrides(denoise_k=k, detail_gain=gain):
        X1, _x, ctx = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=s * lab, verbose=False)
    vn = geo.vertex_normals(X0, F) * nonrigid.outward_sign(X0, F)
    return ((X1 - X0) * vn).sum(axis=1), rm.seen_mask(ctx), X1, ctx


def reliability_table(lab, F, fixture, mv, s, fregions, seed=0):
    """Split-half reliability of the detail displacement, per region, plus the banding statistics of the full-scan field.
    -> {region: {...}}, plus the arrays needed by `cross_session`."""
    pick_a, pick_b = half_masks(len(mv["cloud"]), seed)
    k_half = max(2, fs.DENOISE_K // 2)
    t0 = time.perf_counter()
    d_full, seen_full, X_full, _ctx = detail_field(lab, F, fixture, mv, s)
    d_a, seen_a, _xa, _ca = detail_field(lab, F, fixture, subset_mv(mv, pick_a), s, denoise_k=k_half)
    d_b, seen_b, _xb, _cb = detail_field(lab, F, fixture, subset_mv(mv, pick_b), s, denoise_k=k_half)
    seen = seen_full & seen_a & seen_b
    W = detail_mod._neighbour_mean(len(lab), F)
    hf_full, hf_a, hf_b = fine_part(d_full, W), fine_part(d_a, W), fine_part(d_b, W)
    part = {k: v for k, v in detail_mod.partition(fregions, len(lab)).items() if k != "rest"}
    out = {}
    for name, idx in part.items():
        mask = np.zeros(len(lab), dtype=bool)
        mask[idx] = True
        sh = rm.split_half(d_a, d_b, mask & seen)
        band = rm.banding(X_full, d_full, idx[seen[idx]]) if seen[idx].sum() >= rm.MIN_RELIABILITY_VERTICES else None
        sh_hf = rm.split_half(hf_a, hf_b, mask & seen)
        out[name] = {"R_half": rm.entry(sh["R_half"], idx, seen), "r": sh["r"], "n": sh["n"],
                     "detail_rms_mm": sh["rms_a_mm"], "banding": band,
                     "R_half_hf": rm.entry(sh_hf["R_half"], idx, seen), "detail_hf_rms_mm": sh_hf["rms_a_mm"]}
    return out, {"d_full": d_full, "seen": seen_full, "seen_both_halves": seen, "wall_s": round(time.perf_counter() - t0, 1)}


def cross_session(d_a, seen_a, d_b, seen_b, fregions, n):
    """Pearson r of two sessions' full-scan detail displacement per region, over the skin both saw: the same quantity R_half
    estimates (the correlation of two full-scan replicates), here with independent frames and session. Different pose and
    expression too, so it is a lower bound, pessimistic for brow, lips and jaw."""
    seen = seen_a & seen_b
    part = {k: v for k, v in detail_mod.partition(fregions, n).items() if k != "rest"}
    out = {}
    for name, idx in part.items():
        mask = np.zeros(n, dtype=bool)
        mask[idx] = True
        sh = rm.split_half(d_a, d_b, mask & seen)
        out[name] = {"r_cross": sh["r"], "n": sh["n"]}
    return out


# --- synthetic controls --------------------------------------------------------------------------------------------------------

def _relief(T0, F, seed=7, rms=RELIEF_RMS_MM, iters=RELIEF_SMOOTH_ITERS):
    W = detail_mod._neighbour_mean(len(T0), F)
    z = np.random.default_rng(seed).normal(size=len(T0))
    for _ in range(iters):
        z = W @ z
    return rms * z / np.sqrt(np.mean(z ** 2))


def fine_part(d, W, iters=HF_SMOOTH_ITERS):
    """d minus `iters` passes of neighbour averaging: the part of the field narrower than roughly 10 mm."""
    smooth = d
    for _ in range(iters):
        smooth = W @ smooth
    return d - smooth


def controls(scale=0.739, sigma=1.0, seeds=(0, 1, 2), verbose=True):
    """Run the split-half reliability test on a synthetic scan with a known truth, once per seed (scan noise and split).
    -> {control: [table per seed]}."""
    import synthetic_bumps as sb
    lab, F = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    regions = fx.skin_regions(lab, F)
    fregions = detail_mod.feature_regions(lab, regions)
    s = scale
    T0 = s * lab
    nrm = geo.vertex_normals(T0, F) * nonrigid.outward_sign(T0, F)
    Tr = T0 + _relief(T0, F)[:, None] * nrm
    Tf = T0 + _relief(T0, F, seed=11, rms=FINE_RELIEF_RMS_MM, iters=FINE_RELIEF_ITERS)[:, None] * nrm
    half_w, half_h = 0.5 * np.ptp(T0[:, 0]) + 5, 0.5 * np.ptp(T0[:, 1]) + 5
    centre = T0.mean(axis=0) * np.array([1, 1, 0]) + np.array([0, 0, T0[:, 2].min() - sb.DISTANCE_MM])
    origin, dirs = sb.make_rays(centre, half_w, half_h)
    px = sb.STRIDE_PX * sb.DISTANCE_MM / sb.FX_PX
    nx = 2 * int(half_w / px) + 1
    cache_c = Path(config.REPO_ROOT) / "cache" / "synthetic_bumps_v4_{0:.3f}.npz".format(s)
    cache_r = Path(config.REPO_ROOT) / "cache" / "synthetic_relief_{0:.3f}.npz".format(s)
    cache_f = Path(config.REPO_ROOT) / "cache" / "synthetic_relief_fine_{0:.3f}.npz".format(s)
    if cache_c.exists():
        z = np.load(cache_c)
        pts_c, idx_c = z["pts_c"], z["idx_c"]
    else:
        pts_c, idx_c = sb.cast(T0, F, origin, dirs)
    if cache_r.exists():
        z = np.load(cache_r)
        pts_r, idx_r = z["pts"], z["idx"]
    else:
        pts_r, idx_r = sb.cast(Tr, F, origin, dirs)
        cache_r.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_r, pts=pts_r, idx=idx_r)
    if cache_f.exists():
        z = np.load(cache_f)
        pts_f, idx_f = z["pts"], z["idx"]
    else:
        pts_f, idx_f = sb.cast(Tf, F, origin, dirs)
        np.savez_compressed(cache_f, pts=pts_f, idx=idx_f)

    def stripes(period_px, vertical=True):
        col = (idx_c % nx) if vertical else (idx_c // nx)
        return BAND_AMP_MM * np.sin(2 * np.pi * (col * sb.STRIDE_PX) / period_px + 0.7)

    cases = {"positive": (pts_r, idx_r, None), "positive fine": (pts_f, idx_f, None), "negative": (pts_c, idx_c, None)}
    for p in BAND_PERIODS_PX:
        cases["banding v%d" % int(p)] = (pts_c, idx_c, stripes(p, True))
    cases["banding h16"] = (pts_c, idx_c, stripes(16.0, False))
    out = {}
    for label, (pts, idx, offset) in cases.items():
        out[label] = []
        for seed in seeds:
            cl, cn = sb.scan(pts, idx, dirs, origin, sigma, seed)
            if offset is not None:
                cl = cl + offset[:, None] * dirs[idx]
                cn = nonrigid.orient_toward(cl, nonrigid.cloud_normals(cl), origin)
            mv = sb.make_mv(cl, cn, T0, fixture, s, origin)
            table, _extra = reliability_table(lab, F, fixture, mv, s, fregions, seed=seed)
            out[label].append(table)
            if verbose:
                print("{0:<12} seed {1} ".format(label, seed) + "  ".join(
                    "{0} {1}".format(k, "n/a" if v["R_half"]["value"] is None else "%.2f" % v["R_half"]["value"])
                    for k, v in table.items()), flush=True)
    return out


def _vals(ctrl, label, region, getter):
    return [x for x in (getter(t[region]) for t in ctrl[label]) if x is not None]


def _R(e):
    return e["R_half"]["value"]


def _Rhf(e):
    return e["R_half_hf"]["value"]


def _coh(e):
    return None if e["banding"] is None else e["banding"]["coherence"]


def calibrate_flag(ctrl):
    """Per region, the banding flag's coherence threshold: the midpoint between the highest coherence any positive or negative
    control seed reaches and the lowest any banding control seed reaches, when the banding controls are above both; None (the flag
    is not calibrated for that region, and its absence means nothing) when they do not separate."""
    out = {}
    for region in ctrl["positive"][0]:
        base = [c for k in ctrl if k.startswith("positive") or k == "negative" for c in _vals(ctrl, k, region, _coh)]
        bands = [c for k in ctrl if k.startswith("banding") for c in _vals(ctrl, k, region, _coh)]
        out[region] = 0.5 * (max(base) + min(bands)) if base and bands and min(bands) > max(base) else None
    return out


def control_summary(ctrl, getter=_R, positive="positive"):
    """Per region and control: R min / max over seeds (the banding controls pooled)."""
    def span(v):
        return {"R_min": min(v) if v else None, "R_max": max(v) if v else None}
    out = {}
    for region in ctrl["positive"][0]:
        out[region] = {"positive": span(_vals(ctrl, positive, region, getter)), "negative": span(_vals(ctrl, "negative", region, getter)),
                       "banding": span([x for k in ctrl if k.startswith("banding") for x in _vals(ctrl, k, region, getter)])}
    return out


def place_against_controls(value, row):
    """Where a real region's R_half sits among the controls' ranges (`control_summary` row). A description, not a verdict:
    the controls show a noise floor with a spread of about +-0.3, and stripes that reach 0.6-0.8."""
    if value is None or row is None:
        return "no value"
    if value <= row["negative"]["R_max"]:
        return "inside the noise-only range (%.2f..%.2f)" % (row["negative"]["R_min"], row["negative"]["R_max"])
    if value >= row["positive"]["R_min"]:
        return "as reproducible as a real relief, and stripes alone reach %.2f here" % row["banding"]["R_max"]
    return "between noise (<= %.2f) and a real relief (>= %.2f); stripes alone reach %.2f" % (
        row["negative"]["R_max"], row["positive"]["R_min"], row["banding"]["R_max"])


# --- the pre-registered rule ---------------------------------------------------------------------------------------------------

def decide(rel, ctrl, flag_threshold, nose="nose", detail_gain=None):
    """The rule from the module docstring. `rel`: reliability_table output; `ctrl`: controls output. -> dict with the case, the
    values and the reasons. Never raises a gain above the global one."""
    g0 = fs.DETAIL_GAIN if detail_gain is None else detail_gain
    pos_v, neg_v = _vals(ctrl, "positive", nose, _R), _vals(ctrl, "negative", nose, _R)
    pos, neg = (min(pos_v) if pos_v else None), (max(neg_v) if neg_v else None)       # worst seed of each
    test_valid = pos is not None and neg is not None and pos >= POSITIVE_R_MIN and neg < NEGATIVE_R_MAX
    r_nose = rel[nose]["R_half"]["value"]
    out = {"R_nose": r_nose, "positive_control_R_nose_min": pos, "negative_control_R_nose_max": neg, "test_valid": test_valid,
           "gains": None, "kept": {}, "flagged": {}, "caveat": CAVEAT}
    if r_nose is None or r_nose < R_NOSE_MIN or not test_valid:
        out["case"] = "R_nose below %.1f or controls invalid: the ratio rule is not applied" % R_NOSE_MIN
        out["reading"] = ("test invalid: check the controls first" if not test_valid else
                          "the nose's own detail is not reproducible: if the test is valid, the global gain is too high "
                          "everywhere, a decision for the global sweep, not for regional values")
        return out
    out["case"] = "ratio rule"
    gains = {}
    for name, e in rel.items():
        if name == "rest":
            continue
        thr = flag_threshold.get(name)
        b = e["banding"]
        if e["R_half"]["status"] != "ok" or e["R_half"]["value"] is None:
            out["kept"][name] = "insufficient coverage ({0:.0%} seen)".format(e["R_half"]["coverage"])
            continue
        if thr is not None and b is not None and b["coherence"] > thr:
            out["flagged"][name] = {"coherence": b["coherence"], "threshold": thr, "wavelength_mm": b["dominant_wavelength_mm"]}
            continue
        g = min(g0, g0 * e["R_half"]["value"] / r_nose)
        gains[name] = round(g * 10) / 10.0
    out["gains"] = gains
    return out


# --- the one-region-at-a-time sweep ---------------------------------------------------------------------------------------------

def held_out_global(lab, F, fixture, mv, s, folds=5, seed=0):
    """5-fold landmark hold-out under the current overrides (tools/heldout.py's method, without its run folders)."""
    import heldout
    X_all, _x0, ctx = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=s * lab, verbose=False)
    used = np.array(ctx["metrics"]["landmarks_used"])
    order = np.random.default_rng(seed).permutation(len(used))
    d = []
    for k in range(folds):
        fold = used[order[k::folds]]
        X_k, _a, _b = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=s * lab, verbose=False, skip_landmarks=fold)
        d.append(heldout.distances(X_k, fixture, mv["landmarks"], fold))
    return heldout.summary(np.concatenate(d))


def fit_row(lab, F, fixture, mv, s, fregions, gains, do_heldout=True):
    """One fit with `detail_gain_regions=gains`, measured. -> (row dict, X, seen mask)."""
    lab_scaled = s * lab
    with fs.overrides(detail_gain_regions=gains):
        X, X0, ctx = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=lab_scaled, verbose=False)
        seen = rm.seen_mask(ctx)
        cd = nonrigid.cloud_to_mesh_distance(mv["cloud"], X, F)
        ok = np.isfinite(cd)
        row = {"gains": dict(gains), "rms_mm": float(np.sqrt(np.mean(cd[ok] ** 2))),
               "folds": int(geo.flipped_faces(X0, X, F, min_area_ratio=0.05).sum()),
               "regions": rm.table(X, X0, F, lab_scaled, fregions, seen, mv["cloud"])}
        if do_heldout:
            row["held_out"] = held_out_global(lab, F, fixture, mv, s)
    return row, X, seen


def _value(row, region, key):
    e = row["regions"][region][key]
    return None if e["value"] is None else float(e["value"])


def interaction(base, singles, combo, combo_gains):
    """Per region in the combination: the effect on that region's lumpiness of its own single-region row (what adding the one-at-a-time
    effects predicts for it, since the others do not touch it) against the effect in the combined fit. `gap` is the difference as a
    share of the single effect; above INTERACTION_FLAG the blend leaks between regions."""
    out = {}
    for r, g in combo_gains.items():
        b, one, both = (_value(x, r, "lumpiness_vs_lab") for x in (base, singles[(r, g)], combo))
        if None in (b, one, both):
            out[r] = None
            continue
        single, together = one - b, both - b
        out[r] = {"single_effect": single, "combined_effect": together,
                  "gap": None if not single else abs(together - single) / abs(single)}
        out[r]["flag"] = bool(out[r]["gap"] is not None and out[r]["gap"] > INTERACTION_FLAG)
    return out


def seam_picture(path, lab, F, fregions, X_base, X_combo, combo_gains, seen):
    """Front view of the gain field and of the (combination - global) displacement along the normals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = detail_mod.gain_field(len(lab), F, fregions, fs.DETAIL_GAIN, combo_gains)
    vn = geo.vertex_normals(X_base, F) * nonrigid.outward_sign(X_base, F)
    delta = ((X_combo - X_base) * vn).sum(axis=1)
    front = X_base[:, 2] < np.median(X_base[:, 2])
    fig, axs = plt.subplots(1, 2, figsize=(9, 5.2))
    for ax, v, title, cmap, lim in ((axs[0], g, "detail gain field", "viridis", None),
                                    (axs[1], delta, "combination - global, along the normals (mm)", "RdBu", np.abs(delta).max())):
        kw = {"vmin": -lim, "vmax": lim} if lim else {}
        im = ax.scatter(X_base[front, 0], X_base[front, 1], c=v[front], s=1.5, cmap=cmap, **kw)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle("seam check: regions at " + ", ".join("%s %.1f" % kv for kv in combo_gains.items()) + ", others %.1f" % fs.DETAIL_GAIN, fontsize=10)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    ed = geo.edges(F)
    jump = np.abs(delta[ed[:, 0]] - delta[ed[:, 1]]) / np.maximum(np.linalg.norm(X_base[ed[:, 0]] - X_base[ed[:, 1]], axis=1), 1e-9)
    return {"delta_rms_mm": float(np.sqrt(np.mean(delta[seen] ** 2))), "delta_max_abs_mm": float(np.abs(delta).max()),
            "edge_slope_p99_mm_per_mm": float(np.percentile(jump[seen[ed[:, 0]] & seen[ed[:, 1]]], 99))}


def print_sweep(cid, rows, base_key):
    base = rows[base_key]
    names = list(base["regions"])
    print("\n== {0}: one region at a time (others at {1}); every region value over seen skin only".format(cid, fs.DETAIL_GAIN))
    print("baseline: rms %.2f mm, folds %d%s" % (base["rms_mm"], base["folds"],
          "" if "held_out" not in base else ", held-out median %.2f mm" % base["held_out"]["median_mm"]))
    for r in names:
        print("-- %s" % r)
        for g in sorted({0.0, 0.2, 0.4, fs.DETAIL_GAIN, 1.0}):
            key = base_key if g == fs.DETAIL_GAIN else "%s=%g" % (r, g)
            row = rows.get(key)
            if row is None:
                continue
            e = row["regions"][r]
            print("   gain %.1f  lumpiness %-34s scan-to-skin %-36s folds %-26s global: rms %.2f folds %d%s" % (
                g, rm.fmt(e["lumpiness_vs_lab"], "x"), rm.fmt(e["scan_to_skin_median_mm"], " mm"), rm.fmt(e["folds"]),
                row["rms_mm"], row["folds"], "" if "held_out" not in row else " held-out %.2f" % row["held_out"]["median_mm"]))


def run_sweep(args):
    cid, lab, F, fixture, mv = _load_capture(args.capture)
    s = mv["scale"]
    fregions = detail_mod.feature_regions(lab, fx.skin_regions(lab, F))
    combo = dict(DEFAULT_COMBO)
    if args.combo:
        combo = {k: float(v) for k, v in (kv.split("=") for kv in args.combo.split(","))}
    with cio.RunDir(cid, "regional_gain_sweep", "tools/regional_gain.py sweep") as run_:
        rows, singles, t0 = {}, {}, time.perf_counter()
        base_key = "all=%g" % fs.DETAIL_GAIN
        rows[base_key], X_base, seen = fit_row(lab, F, fixture, mv, s, fregions, {}, not args.no_heldout)
        for r in ([] if args.combo_only else detail_mod.REGIONS):
            for g in SWEEP_GAINS:
                rows["%s=%g" % (r, g)], _x, _s = fit_row(lab, F, fixture, mv, s, fregions, {r: g}, not args.no_heldout)
                singles[(r, g)] = rows["%s=%g" % (r, g)]
                print("  %s=%g done (%.0f s)" % (r, g, time.perf_counter() - t0), flush=True)
        ckey = "combo " + ",".join("%s=%g" % kv for kv in combo.items())
        rows[ckey], X_combo, _s = fit_row(lab, F, fixture, mv, s, fregions, combo, not args.no_heldout)
        for kv in combo.items():
            if kv not in singles:
                singles[kv] = fit_row(lab, F, fixture, mv, s, fregions, {kv[0]: kv[1]}, False)[0]
        inter = interaction(rows[base_key], singles, rows[ckey], combo)
        seam = seam_picture(run_.path / "views" / "seam_check.png", lab, F, fregions, X_base, X_combo, combo, seen)
        run_.metrics.update({"capture": cid, "global_gain": fs.DETAIL_GAIN, "sweep_gains": list(SWEEP_GAINS), "coverage_floor": rm.REGION_COVERAGE_FLOOR,
                             "baseline": base_key, "combo": combo, "rows": rows, "interaction": inter, "seam": seam,
                             "wall_s": round(time.perf_counter() - t0, 1)})
        if not args.combo_only:
            print_sweep(cid, rows, base_key)
        print("\ncombination", combo, ": rms %.2f folds %d%s" % (rows[ckey]["rms_mm"], rows[ckey]["folds"],
              "" if "held_out" not in rows[ckey] else ", held-out median %.2f mm" % rows[ckey]["held_out"]["median_mm"]))
        for r, v in inter.items():
            print("  interaction %-9s %s" % (r, "n/a" if v is None else "single %+.3f, combined %+.3f, gap %.0f%%%s" % (
                v["single_effect"], v["combined_effect"], 100 * (v["gap"] or 0), "  FLAG: the blend leaks" if v["flag"] else "")))
        print("  seam:", seam, "->", run_.path / "views" / "seam_check.png")
        print("run:", run_.path)
        return run_.metrics


# --- command line --------------------------------------------------------------------------------------------------------------

def _load_capture(arg):
    folder = cap.resolve_capture(arg)
    views = cap.load_capture(folder)
    if (cap.read_manifest(folder) or {}).get("labels") == "swapped":
        fs.relabel(views)
    lab, F = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    mv = merge_views.merge(views, fixture, lab)
    return cap.capture_id(folder), lab, F, fixture, mv


def _latest_controls():
    """The newest controls run in the multi-seed layout (earlier single-seed runs are kept but not read)."""
    import json
    root = Path(config.RUNS_DIR) / "synthetic_bumps" / "regional_gain_controls"
    for f in sorted(root.glob("*/metrics.json"), reverse=True) if root.exists() else []:
        if "seeds" in json.load(open(f, encoding="utf-8")).get("metrics", {}):
            return f.parent
    return None


def _print_reliability(cid, rel, cross, flag_thr, decision, summary=None, summary_hf=None):
    print("\n== {0}: reliability of the detail displacement (gain {1})".format(cid, fs.DETAIL_GAIN))
    print(caveat_line())
    print("%-9s %-38s %8s %8s | %s" % ("region", "R_half (coverage, status)", "detail", "r_cross", "banding (coherence, wavelength, peak share; flag threshold)"))
    for name, e in rel.items():
        b = e["banding"]
        rc = cross.get(name, {}).get("r_cross") if cross else None
        bs = "n/a" if b is None else "coh %.2f  %.1f mm  %.0f%%" % (b["coherence"], b["dominant_wavelength_mm"], 100 * b["peak_power_frac"])
        thr = flag_thr.get(name) if flag_thr else None
        print("%-9s %-38s %6.2f mm %8s | %s; %s" % (
            name, rm.fmt(e["R_half"]), e["detail_rms_mm"] or 0.0, "n/a" if rc is None else "%.2f" % rc, bs,
            "uncalibrated" if thr is None else "threshold %.2f" % thr))
    if summary:
        print("against the controls (noise-only / positive relief / stripe controls, worst seeds):")
        for name, e in rel.items():
            print("  %-9s R_half %s: %s" % (name, "n/a" if e["R_half"]["value"] is None else "%.2f" % e["R_half"]["value"],
                                          place_against_controls(e["R_half"]["value"], summary.get(name))))
    if summary_hf:
        print("fine-scale part of d (exploratory; compared with its own controls, positive = fine relief):")
        for name, e in rel.items():
            v = e["R_half_hf"]["value"]
            print("  %-9s R_half_hf %s (%.2f mm rms): %s" % (name, "n/a" if v is None else "%.2f" % v, e["detail_hf_rms_mm"] or 0.0,
                                                            place_against_controls(v, summary_hf.get(name))))
    print("decision:", decision["case"])
    if decision.get("reading"):
        print("  ", decision["reading"])
    if decision["gains"] is not None:
        print("  gains:", decision["gains"], "| kept at the global gain:", decision["kept"], "| flagged:", decision["flagged"])


def run_controls(args):
    with cio.RunDir("synthetic_bumps", "regional_gain_controls", "tools/regional_gain.py controls") as run_:
        seeds = tuple(range(args.seeds))
        ctrl = controls(args.scale, args.sigma, seeds)
        thr = calibrate_flag(ctrl)
        run_.metrics.update({"scale": args.scale, "sigma_mm": args.sigma, "seeds": list(seeds), "coverage_floor": rm.REGION_COVERAGE_FLOOR,
                             "caveat": CAVEAT, "controls": ctrl, "summary": control_summary(ctrl),
                             "summary_hf": control_summary(ctrl, _Rhf, "positive fine"), "flag_threshold": thr})
        print("\nR_half over seeds (min..max)   region: positive | negative | banding (all stripe controls)")
        for region, row in run_.metrics["summary"].items():
            print("  %-9s " % region + " | ".join("%s %.2f..%.2f" % (k[:3], v["R_min"], v["R_max"]) for k, v in row.items()))
        print("fine-scale part of d (R_half_hf over seeds)")
        for region, row in run_.metrics["summary_hf"].items():
            print("  %-9s " % region + " | ".join("%s %.2f..%.2f" % (k[:3], v["R_min"], v["R_max"]) for k, v in row.items()))
        print("flag thresholds:", {k: (None if v is None else round(v, 2)) for k, v in thr.items()})
        print("run:", run_.path)
        return run_.metrics


def run_reliability(args):
    import json
    cid, lab, F, fixture, mv = _load_capture(args.capture)
    s = mv["scale"]
    fregions = detail_mod.feature_regions(lab, fx.skin_regions(lab, F))
    ctrl_dir = Path(args.controls) if args.controls else _latest_controls()
    if ctrl_dir is None:
        raise SystemExit("no controls run found: run `tools/regional_gain.py controls` first (R_nose cannot be read without them)")
    cm = json.load(open(ctrl_dir / "metrics.json", encoding="utf-8"))["metrics"]
    with cio.RunDir(cid, "regional_gain", "tools/regional_gain.py reliability") as run_:
        rel, extra = reliability_table(lab, F, fixture, mv, s, fregions, seed=args.seed)
        cross = None
        if args.cross:
            cid2, lab2, F2, fixture2, mv2 = _load_capture(args.cross)
            d2, seen2, _x, _c = detail_field(lab2, F2, fixture2, mv2, mv2["scale"])
            cross = cross_session(extra["d_full"], extra["seen"], d2, seen2, fregions, len(lab))
        flag_thr = cm["flag_threshold"]
        decision = decide(rel, cm["controls"], flag_thr)
        run_.metrics.update({"capture": cid, "controls_run": str(ctrl_dir.name), "seed": args.seed, "detail_gain": fs.DETAIL_GAIN,
                             "denoise_k": fs.DENOISE_K, "denoise_k_half": max(2, fs.DENOISE_K // 2), "caveat": CAVEAT,
                             "coverage_floor": rm.REGION_COVERAGE_FLOOR, "reliability": rel, "cross_session": cross,
                             "cross_against": args.cross, "flag_threshold": flag_thr, "decision": decision,
                             "against_controls": {k: place_against_controls(e["R_half"]["value"], cm["summary"].get(k)) for k, e in rel.items()},
                             "against_controls_hf": {k: place_against_controls(e["R_half_hf"]["value"], cm["summary_hf"].get(k)) for k, e in rel.items()}, "wall_s": extra["wall_s"]})
        np.savez_compressed(run_.path / "outputs" / "detail_field.npz", d_full=extra["d_full"].astype(np.float32), seen=extra["seen"])
        _print_reliability(cid, rel, cross, flag_thr, decision, cm.get("summary"), cm.get("summary_hf"))
        print("run:", run_.path)
        return run_.metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("controls")
    c.add_argument("--scale", type=float, default=0.739)
    c.add_argument("--sigma", type=float, default=1.0)
    c.add_argument("--seeds", type=int, default=3)
    r = sub.add_parser("reliability")
    r.add_argument("capture")
    r.add_argument("--cross", default=None, help="another session of the same subject, for the cross-session figure")
    r.add_argument("--controls", default=None, help="a controls run folder (default: the latest)")
    r.add_argument("--seed", type=int, default=0)
    w = sub.add_parser("sweep")
    w.add_argument("capture")
    w.add_argument("--combo", default=None, help="region=gain,... (default forehead=0.4,cheeks=0.4)")
    w.add_argument("--no-heldout", action="store_true")
    w.add_argument("--combo-only", action="store_true", help="skip the one-at-a-time rows: the baseline, the combination and its single-region rows")
    args = ap.parse_args(argv)
    {"controls": run_controls, "reliability": run_reliability, "sweep": run_sweep}[args.cmd](args)


if __name__ == "__main__":
    main()


def regions_picture(path, X, F, fregions, seen, title=""):
    """Front view of which skin each region name covers (disjoint partition), and which of it the scan saw."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    part = detail_mod.partition(fregions, len(X))
    colours = {"cheeks": "#1d5fa8", "forehead": "#c0392b", "jaw": "#7f6a3a", "brow": "#8e44ad", "chin": "#e67e22", "nose": "#1f7a4d",
               "lips": "#d81b60", "rest": "#cfd6dc"}
    lab_of = np.full(len(X), "rest", dtype=object)
    for name, idx in part.items():
        lab_of[idx] = name
    front = X[:, 2] < np.median(X[:, 2])
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 5.2))
    for name, c in colours.items():
        m = front & (lab_of == name)
        axs[0].scatter(X[m, 0], X[m, 1], s=2.2, c=c, label="%s (%d vertices)" % (name, len(part[name])))
    axs[0].legend(loc="lower center", fontsize=7, frameon=False, ncol=2, markerscale=3, bbox_to_anchor=(0.5, -0.17))
    axs[0].set_title("which skin each region name is", fontsize=9)
    col = np.where(seen, "#1d5fa8", "#d5dce3")
    axs[1].scatter(X[front, 0], X[front, 1], s=2.2, c=col[front])
    axs[1].set_title("seen by the scan (blue) and not seen or tethered (grey)", fontsize=9)
    for ax in axs:
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
