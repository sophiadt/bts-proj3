"""Is there a periodic pattern in the raw depth map itself, before any fitting? (mayapy or numpy+scipy Python)

    $MP tools/depth_banding.py CAPTURE [--views front,left,right]

Why. The detail pass follows the scan, so a periodic artefact in the depth (banding) would be reproduced faithfully by the fit, and the
split-half test cannot see it (both halves share it; tools/regional_gain.py says so beside every R). The mesh-level banding statistic
did not separate the synthetic banding control from the others (region_metrics.banding), so its absence on a real fit means nothing.
This looks at the source instead: the depth map of each view, per region.

Method. Depth in mm over a region's pixels, minus a least-squares quadratic surface (the face's shape there), minus its own
Gaussian-smoothed copy (normalised convolution over the valid pixels, sigma HP_SIGMA_PX). A smooth taper to zero at the window's edge and
at every hole, zero-padded 2D FFT, power spectrum over wavelengths MIN_WAVELENGTH_PX to MAX_WAVELENGTH_PX (and no more than 0.4 of the
window's size). Reported: the strongest peak's wavelength (pixels, and millimetres at the face), its
orientation against the image axes, and its prominence = peak power / the median power in its own radial ring.

Controls, same code, same view:
  wall        a patch of the background (far behind the face, outside the outline): a flat surface, so whatever it shows is the sensor
              and the depth processing, not the face.
  null        the region's own detrended values randomly permuted over the window, then high-passed the same way (no spatial structure,
              the same amplitude and spectral colour): the prominence a spectrum of this size reaches by chance (99th percentile of
              PERMUTATIONS shuffles).
A region shows a pattern when its prominence is above the null's 99th percentile. Not seeing one only means something with the method's
detection limit beside it, so each face window is also run with sinusoids of known wavelength and amplitude added to its real depth
(detection_limit): the smallest amplitude the check can see there. It is a sensor/processing pattern, not the face, when the
same wavelength (in pixels) and orientation appear in the wall patch and in the other views, and a face pattern when they move with the
face. Pixels are the sensor's frame here: the face is rotated about 90 degrees in it (landscape sensor).
"""
import argparse
import sys
from pathlib import Path

for _p in (Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np                                               # noqa: E402
from scipy import ndimage                                        # noqa: E402

from core import io as cio                                       # noqa: E402
from pipeline import canonical as mp                             # noqa: E402
from pipeline import capture as cap                              # noqa: E402

HP_SIGMA_PX = 6.0
MIN_WAVELENGTH_PX, MAX_WAVELENGTH_PX = 3.0, 24.0       # the upper end is cut further to 0.4 of the window's size
TAPER_PX = 10.0
PAD = 256
PERMUTATIONS = 100
MIN_PIXELS = 400
BROW_TOP = (105, 334, 107, 336, 66, 296)
CHEEKS = {"cheek_a": 50, "cheek_b": 280}
NOSE_TIP = 4
REGION_RADIUS_MM = {"cheek_a": 22.0, "cheek_b": 22.0, "nose": 14.0}
WALL_MIN_BEHIND_MM = 120.0
WALL_WINDOW_PX = 48
LIMIT_WAVELENGTHS_PX = (6.0, 10.0, 14.0, 20.0)
LIMIT_AMPLITUDES_MM = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
LIMIT_REGIONS = ("face", "forehead", "cheek_a", "cheek_b")
HOLE_DILATE_PX = 4


def detrend(depth_mm, valid):
    """Residual of a least-squares quadratic surface over the valid pixels: the face's shape in this window, removed exactly where
    it is quadratic. 0 where invalid."""
    h, w = depth_mm.shape
    yy, xx = np.mgrid[0:h, 0:w]
    x, y = 2.0 * xx / max(w - 1, 1) - 1.0, 2.0 * yy / max(h - 1, 1) - 1.0
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)
    coef, *_ = np.linalg.lstsq(A[valid], depth_mm[valid], rcond=None)
    return np.where(valid, depth_mm - A @ coef, 0.0)


def high_pass(values, valid, sigma=HP_SIGMA_PX):
    """values minus their Gaussian-smoothed copy, the smoothing normalised over the valid pixels. -> (high-passed, pixels used)."""
    num = ndimage.gaussian_filter(np.where(valid, values, 0.0), sigma, mode="constant")
    den = ndimage.gaussian_filter(valid.astype(np.float64), sigma, mode="constant")
    used = valid & (den > 0.2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(used, values - num / den, 0.0), used


def taper(used, width=TAPER_PX):
    """Weight 0 outside and on the edge of the used pixels (window border and holes alike), rising smoothly to 1 over `width` px."""
    padded = np.pad(used, 1, constant_values=False)
    dist = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
    return np.sin(0.5 * np.pi * np.clip(dist / width, 0.0, 1.0)) ** 2


def peak(hp, weight, max_wavelength_px=MAX_WAVELENGTH_PX):
    """The strongest spectral peak of a tapered, zero-padded window. -> dict(wavelength_px, orientation_deg, prominence, peak_share)
    or None. The spectrum of a real signal is symmetric: one half is searched so a peak is not counted twice."""
    spec = np.fft.fftshift(np.abs(np.fft.fft2(hp * weight, s=(PAD, PAD))) ** 2)
    f = np.fft.fftshift(np.fft.fftfreq(PAD))
    fy, fx = f[:, None] * np.ones(PAD)[None, :], np.ones(PAD)[:, None] * f[None, :]
    r = np.hypot(fy, fx)
    band = (r >= 1.0 / max_wavelength_px) & (r <= 1.0 / MIN_WAVELENGTH_PX)
    half = band & ((fy > 0) | ((fy == 0) & (fx > 0)))
    if not half.any() or spec[half].max() <= 0:
        return None
    iy, ix = np.unravel_index(np.argmax(np.where(half, spec, -1.0)), spec.shape)
    ring = band & (np.abs(r - r[iy, ix]) <= 0.2 * r[iy, ix])
    return {"wavelength_px": float(1.0 / r[iy, ix]),
            "orientation_deg": float(np.degrees(np.arctan2(fy[iy, ix], fx[iy, ix]))),
            "prominence": float(spec[iy, ix] / max(np.median(spec[ring]), 1e-30)),
            "peak_share": float(spec[max(iy - 1, 0):iy + 2, max(ix - 1, 0):ix + 2].sum() / spec[band].sum())}


def analyse_window(depth_mm, valid, seed=0, permutations=PERMUTATIONS):
    """A region's strongest periodic component, and the prominence the same window reaches by chance. The null shuffles the detrended
    depth values over the window (no spatial structure at all, the same amplitude) and puts them through the same high-pass, so it
    has the data's spectral colour. -> dict or None (too few pixels)."""
    valid = valid & np.isfinite(depth_mm)
    if valid.sum() < MIN_PIXELS:
        return None
    res = detrend(np.nan_to_num(depth_mm), valid)
    hp, used = high_pass(res, valid)
    w = taper(used)
    ys, xs = np.nonzero(used)
    max_wl = min(MAX_WAVELENGTH_PX, 0.4 * min(np.ptp(ys) + 1, np.ptp(xs) + 1))
    p = peak(hp, w, max_wl)
    if p is None:
        return None
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(permutations):
        sh = np.zeros_like(res)
        sh[valid] = rng.permutation(res[valid])
        q = peak(high_pass(sh, valid)[0], w, max_wl)
        if q is not None:
            null.append(q["prominence"])
    p.update({"n_pixels": int(used.sum()), "hp_rms_mm": float(np.sqrt(np.mean(hp[used] ** 2))), "max_wavelength_px": float(max_wl),
              "null_prominence_p99": float(np.percentile(null, 99)) if null else None})
    p["above_null"] = bool(null and p["prominence"] > p["null_prominence_p99"])
    return p


def _bbox(mask, pad=2):
    ys, xs = np.nonzero(mask)
    return slice(max(ys.min() - pad, 0), ys.max() + pad + 1), slice(max(xs.min() - pad, 0), xs.max() + pad + 1)


def view_regions(view):
    """Region masks in depth pixels, from the view's landmarks (template axes, so the same definition on a rotated face).
    -> ({name: mask}, mm per pixel at the face)."""
    from matplotlib.path import Path as Polygon
    depth = view.depth
    h, w = depth.shape
    k = view.K
    vv, uu = np.mgrid[0:h, 0:w]
    z = depth * 1000.0
    ok = np.isfinite(z)
    cam = np.stack([(uu - k["cx"]) * z / k["fx"], (vv - k["cy"]) * z / k["fy"], z], axis=-1)
    tpl = np.where(ok[..., None], cap.to_template(np.nan_to_num(cam).reshape(-1, 3)).reshape(h, w, 3), np.nan)
    outline = view.face_outline_px(shrink=0.04)
    out = {}
    if outline is None:
        return out, None
    inside = Polygon(outline).contains_points(np.c_[uu.ravel(), vv.ravel()]).reshape(h, w) & ok
    lm = cap.to_template(view.landmarks)
    good = view.valid
    mm_per_px = float(np.nanmedian(z[inside] / k["fx"]))
    brow = [i for i in BROW_TOP if good[i]]
    if brow:
        out["forehead"] = inside & (tpl[..., 1] > np.median(lm[brow, 1]) + 6.0)
    for name, i in dict(CHEEKS, nose=NOSE_TIP).items():
        if good[i]:
            d = np.hypot(tpl[..., 0] - lm[i, 0], tpl[..., 1] - lm[i, 1])
            out[name] = inside & (d < REGION_RADIUS_MM[name])
    # the whole face minus the eyes and mouth: the largest window, so the one that can see the longest wavelengths
    from scipy.spatial import ConvexHull
    holes = np.zeros((h, w), dtype=bool)
    for ring in (mp.RIGHT_EYE_UPPER + mp.RIGHT_EYE_LOWER, mp.LEFT_EYE_UPPER + mp.LEFT_EYE_LOWER, mp.LIPS_OUTER_UPPER + mp.LIPS_OUTER_LOWER):
        ids = sorted({i for i in ring if good[i]})
        if len(ids) >= 6:
            uv = view.project(view.landmarks[ids])
            hull = uv[ConvexHull(uv).vertices]
            holes |= Polygon(hull).contains_points(np.c_[uu.ravel(), vv.ravel()]).reshape(h, w)
    out["face"] = inside & ~ndimage.binary_dilation(holes, iterations=HOLE_DILATE_PX)
    # the wall: far behind the nose, outside the face outline grown by 30 %, as large a clean square as there is
    if good[NOSE_TIP]:
        c = outline.mean(axis=0)
        big = Polygon(c + (outline - c) * 1.3).contains_points(np.c_[uu.ravel(), vv.ravel()]).reshape(h, w)
        far = ok & ~big & (z > view.landmarks[NOSE_TIP, 2] + WALL_MIN_BEHIND_MM)
        s = WALL_WINDOW_PX
        frac = ndimage.uniform_filter(far.astype(np.float64), size=s, mode="constant")
        frac[: s // 2, :] = 0
        frac[-(s // 2):, :] = 0
        frac[:, : s // 2] = 0
        frac[:, -(s // 2):] = 0
        if frac.max() >= 0.9:
            cy, cx = np.unravel_index(np.argmax(frac), frac.shape)
            m = np.zeros((h, w), dtype=bool)
            m[cy - s // 2: cy + s // 2, cx - s // 2: cx + s // 2] = True
            out["wall"] = m & far
    return out, mm_per_px


def detection_limit(depth_mm, valid, wavelengths=LIMIT_WAVELENGTHS_PX, amplitudes=LIMIT_AMPLITUDES_MM, seed=0, permutations=40):
    """How faint a stripe pattern this method can see in THIS window: a sinusoid of each wavelength, running along the sensor's columns
    and along its rows, is added to the real depth, and the smallest amplitude whose peak is above the null at the right wavelength
    (within 20 %) is reported. -> {"<wavelength>px <axis>": smallest detected amplitude in mm, or None if none of the amplitudes}."""
    yy, xx = np.mgrid[0:depth_mm.shape[0], 0:depth_mm.shape[1]]
    out = {}
    for wl in wavelengths:
        for axis, coord in (("columns", xx), ("rows", yy)):
            found = None
            for a in amplitudes:
                r = analyse_window(depth_mm + a * np.sin(2 * np.pi * coord / wl + 0.7), valid, seed=seed, permutations=permutations)
                if r is not None and r["above_null"] and abs(r["wavelength_px"] - wl) <= 0.2 * wl:
                    found = a
                    break
            out["%gpx %s" % (wl, axis)] = found
    return out


def analyse_view(view, seed=0, limit=True):
    regions, mm_px = view_regions(view)
    res = {"mm_per_px": mm_px, "regions": {}, "detection_limit_mm": {}}
    for name, mask in regions.items():
        if mask.sum() < MIN_PIXELS:
            res["regions"][name] = None
            continue
        sl = _bbox(mask)
        d = (view.depth * 1000.0)[sl]
        r = analyse_window(d, mask[sl], seed=seed)
        if r is not None and mm_px is not None:
            r["wavelength_mm_at_face"] = r["wavelength_px"] * mm_px
        res["regions"][name] = r
        if limit and r is not None and name in LIMIT_REGIONS:
            res["detection_limit_mm"][name] = detection_limit(d, mask[sl], seed=seed)
    return res


def fmt(r):
    if r is None:
        return "n/a (too few pixels)"
    return "%.1f px (%.1f mm at the face) at %+4.0f deg, prominence %.1f (null p99 %.1f)%s, hp rms %.2f mm" % (
        r["wavelength_px"], r.get("wavelength_mm_at_face", float("nan")), r["orientation_deg"], r["prominence"],
        r["null_prominence_p99"], " ABOVE NULL" if r["above_null"] else "", r["hp_rms_mm"])


def run(capture_arg, views=None, seed=0, limit=True):
    folder = cap.resolve_capture(capture_arg)
    vs = cap.load_capture(folder)
    names = [n for n in (views or list(vs)) if n in vs]
    with cio.RunDir(cap.capture_id(folder), "depth_banding", "tools/depth_banding.py") as run_:
        run_.metrics.update({"capture": cap.capture_id(folder), "hp_sigma_px": HP_SIGMA_PX, "wavelength_px_range": [MIN_WAVELENGTH_PX, MAX_WAVELENGTH_PX],
                             "permutations": PERMUTATIONS, "views": {}})
        for n in names:
            if vs[n].depth is None or vs[n].K is None:
                continue
            res = analyse_view(vs[n], seed=seed, limit=limit)
            run_.metrics["views"][n] = res
            print("\n== {0} / {1} view  ({2:.2f} mm per depth pixel)".format(cap.capture_id(folder), n, res["mm_per_px"] or float("nan")))
            for name, r in res["regions"].items():
                print("  %-9s %s" % (name, fmt(r)))
            for name, lim in res["detection_limit_mm"].items():
                print("  smallest stripe amplitude seen in %-8s: %s" % (name, "; ".join(
                    "%s %s" % (k, "-" if v is None else "%g mm" % v) for k, v in lim.items())))
            if "wall" not in res["regions"]:
                print("  (no clean background patch in this view: the sensor control is missing)")
        print("run:", run_.path)
        return run_.metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture")
    ap.add_argument("--views", default=None, help="comma-separated view names (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-limit", action="store_true", help="skip the detection-limit sweep (injected stripes)")
    a = ap.parse_args(argv)
    run(a.capture, a.views.split(",") if a.views else None, a.seed, limit=not a.no_limit)


if __name__ == "__main__":
    main()
