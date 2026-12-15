"""Is the fit the right width? (mayapy or any Python with numpy, scipy, matplotlib, Pillow)

    $MP tools/widths.py <capture id> [--view front]

tools/reproject.py checked where features sit; this checks the face's width at four levels and its aspect,
the axis that check did not look at. The fit is rendered through the capture's own camera (as in
reproject.py) and compared with the photo's FACE_OVAL landmarks. Those 36 landmarks are out of sample: the
fit skips them (silhouette depth is biased), and their pixels are exact (X/Z, Y/Z), whatever depth they carry.

Levels (pairs of FACE_OVAL landmarks, subject's right / left):
  temple        54/284 (upper forehead side) and 21/251
  cheekbone     234/454 (the face edge) and 127/356
  jaw angle     172/397, 58/288 and 132/361
  chin          150/379 and 136/365 (the width of the chin), plus the chin point 152 for height
Face aspect = cheekbone width / forehead(10)-to-chin(152) height.

Two readings of the fit, both reported:
  vertex      the skin vertices mapped to those landmarks, projected (the fixture mapping can sit off a
              silhouette point; reproject.py measured 5-7 mm for 234/454 along the face's vertical axis)
  silhouette  the render's outline on the same row (level line) as the photo pair, which does not depend on
              the mapping
Each side is also reported (render edge minus landmark, + = the render reaches past the landmark), split by
whether the skin at that edge is seen by the scan or tethered to the start shape (the rim question), and
re-run with the scan mask at 3% (the default), 1.5% and 0% inside the oval (capture.FACE_OUTLINE_SHRINK).

Written to runs/<id>/widths/<run>/: metrics.json, views/widths.png. The photo reference is MediaPipe's own
oval, an estimate of the face boundary, not a segmentation.
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                               # noqa: E402
from PIL import Image                                            # noqa: E402

import config                                                    # noqa: E402
import reproject as rp                                           # noqa: E402
import anchor_coverage as ac                                     # noqa: E402
from core import io as cio                                       # noqa: E402
from flame.raster import Camera, zbuffer                         # noqa: E402
from pipeline import canonical as mp                             # noqa: E402
from pipeline import capture as cap                              # noqa: E402
from pipeline import fit_subject as fs                           # noqa: E402
from pipeline import fixture as fx                               # noqa: E402
from pipeline import merge_views, mouth, rigid                   # noqa: E402

LEVELS = {"temple": [(54, 284), (21, 251)], "cheekbone": [(234, 454), (127, 356)],
          "jaw angle": [(172, 397), (58, 288), (132, 361)], "chin": [(150, 379), (136, 365)]}
FOREHEAD, CHIN = mp.FOREHEAD, mp.CHIN
SHRINKS = (0.03, 0.015, 0.0)


def extent(mask, col, half=2):
    """(first, last) true row of `mask` along column `col` (averaged over +-half columns); None if empty.
    In the raw landscape photo the face's horizontal axis is the image's y."""
    lo, hi = max(col - half, 0), min(col + half + 1, mask.shape[1])
    firsts, lasts = [], []
    for c in range(lo, hi):
        rows = np.flatnonzero(mask[:, c])
        if len(rows):
            firsts.append(rows[0])
            lasts.append(rows[-1])
    if not firsts:
        return None
    return float(np.mean(firsts)), float(np.mean(lasts))


def pair_measure(lm_px, pair, mask, vert_px, mm_per_px, side_status=None):
    """One landmark pair: photo width, the render's width on the same level line, the mapped vertices' width,
    and the signed gap of each side. Landscape photo: face-horizontal is y, face-vertical is x."""
    a, b = pair
    ya, yb = lm_px[a, 1], lm_px[b, 1]
    level = int(round(0.5 * (lm_px[a, 0] + lm_px[b, 0])))
    lo, hi = min(ya, yb), max(ya, yb)
    e = extent(mask, level)
    out = {"pair": [a, b], "photo_mm": float((hi - lo) * mm_per_px)}
    if e is not None:
        out["silhouette_mm"] = float((e[1] - e[0]) * mm_per_px)
        out["silhouette_minus_photo_mm"] = out["silhouette_mm"] - out["photo_mm"]
        # sides: the smaller-y edge against the smaller-y landmark, and likewise for the larger
        out["side_gap_mm"] = {"low_y": float((lo - e[0]) * mm_per_px), "high_y": float((e[1] - hi) * mm_per_px)}
        out["_edge_px"] = [float(e[0]), float(e[1]), float(level)]
    if vert_px is not None:
        out["vertex_mm"] = float(abs(vert_px[a, 1] - vert_px[b, 1]) * mm_per_px)
        out["vertex_minus_photo_mm"] = out["vertex_mm"] - out["photo_mm"]
    return out


def measure_fit(X, F, cam, lm_px, lm_valid, fixture, z0, ramp_status=None):
    """All levels, the aspect, and the side split, for the fit `X` through `cam`."""
    mm_per_px = z0 / cam.K[0, 0]
    rgb, mask, _d = rp.render(X, F, cam)
    flat = Camera(K=cam.K, R=np.eye(3), t=np.zeros(3), width=cam.width, height=cam.height)
    _depth, fid, _b = zbuffer(cam.to_cam(X), F, flat)
    vert = np.array([v if v is not None else -1 for v in fixture["vertex"]])
    vpx = np.full((478, 2), np.nan)
    have = vert >= 0
    vpx[have] = rp.project(cam, X[vert[have]])
    out = {"levels": {}, "mm_per_px": mm_per_px}
    sides = {"seen": [], "band": [], "unseen": []}
    for name, pairs in LEVELS.items():
        rows = []
        for pr in pairs:
            if not (lm_valid[pr[0]] and lm_valid[pr[1]]):
                continue
            m = pair_measure(lm_px, pr, mask, vpx, mm_per_px)
            rows.append(m)
            if ramp_status is not None and "_edge_px" in m:
                e0, e1, level = m["_edge_px"]
                for edge, key in ((e0, "low_y"), (e1, "high_y")):
                    r, c = int(round(edge)), int(level)
                    r = min(max(r, 0), fid.shape[0] - 1)
                    # nearest hit pixel on the column to the edge, then the vertices of that face
                    f = fid[r, c] if fid[r, c] >= 0 else -1
                    if f >= 0:
                        sides[("seen", "band", "unseen")[int(ramp_status[F[f]].max())]].append(m["side_gap_mm"][key])
            m.pop("_edge_px", None)
        out["levels"][name] = rows
    if lm_valid[FOREHEAD] and lm_valid[CHIN]:
        ph = abs(lm_px[CHIN, 0] - lm_px[FOREHEAD, 0]) * mm_per_px
        mid_y = int(round(0.5 * (lm_px[CHIN, 1] + lm_px[FOREHEAD, 1])))
        band = mask[:, max(mid_y - 3, 0):mid_y + 4]
        cols = np.flatnonzero(band.any(axis=1))
        # in the landscape photo the face's vertical axis is the image's x: rows of `mask` run along y, so
        # take the extent along x of the mask near the face's midline (image y = mid_y)
        xs = np.flatnonzero(mask[mid_y - 3:mid_y + 4, :].any(axis=0))
        rh = float((xs[-1] - xs[0]) * mm_per_px) if len(xs) else None
        cheek = [m for m in out["levels"].get("cheekbone", []) if "photo_mm" in m]
        out["aspect"] = {
            "photo_height_mm": float(ph),
            "silhouette_height_mm": rh,
            "photo_aspect": float(cheek[0]["photo_mm"] / ph) if cheek else None,
            "silhouette_aspect": float(cheek[0]["silhouette_mm"] / rh) if cheek and rh and "silhouette_mm" in cheek[0] else None}
    if ramp_status is not None:
        out["side_gap_by_skin_status"] = {k: ({"n": len(v), "median_mm": float(np.median(v)), "mean_mm": float(np.mean(v))} if v else {"n": 0})
                                          for k, v in sides.items()}
    return out, mask


def capture_setup(capture_arg, view_name="front", scale=0.5):
    """What a width measurement of any fit of this capture needs: the capture camera (as tools/reproject.py builds it), the
    photo's landmark pixels and the views. -> dict."""
    folder = cap.resolve_capture(capture_arg)
    cid = cap.capture_id(folder)
    manifest = cap.read_manifest(folder) or {}
    views = cap.load_capture(folder)
    if manifest.get("labels") == "swapped":
        fs.relabel(views)
    view = views[view_name]
    lab, F = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    photo = Image.open(folder / (view.prefix + "rgb.jpg")).convert("RGB")
    W0, H0 = photo.size
    W, H = int(round(W0 * scale)), int(round(H0 * scale))
    al = rigid.align(lab, fixture, cap.to_template(view.landmarks), view.valid)
    cam = rp.camera_from_alignment(al["R"], al["t"], rp.photo_K(view.meta, W), W, H)
    lm = view.landmarks
    lm_valid = np.isfinite(lm).all(axis=1)
    lm_px = np.full((478, 2), np.nan)
    lm_px[lm_valid] = np.stack([cam.K[0, 0] * lm[lm_valid, 0] / lm[lm_valid, 2] + cam.K[0, 2],
                                cam.K[1, 1] * lm[lm_valid, 1] / lm[lm_valid, 2] + cam.K[1, 2]], axis=1)
    return {"cid": cid, "folder": folder, "views": views, "view": view, "lab": lab, "F": F, "fixture": fixture, "photo": photo,
            "cam": cam, "lm_px": lm_px, "lm_valid": lm_valid, "scale": scale}


def measure_setup(setup, X, st=None):
    """measure_fit for a fit X of the capture in `setup`. -> (result dict, render mask)."""
    lab, F = setup["lab"], setup["F"]
    loops = fx.skin_regions(lab, F)[2]["loops"]
    z0 = float(np.median(setup["cam"].to_cam(X[np.asarray(loops["mouth"])])[:, 2]))
    res, mask = measure_fit(X, F, setup["cam"], setup["lm_px"], setup["lm_valid"], setup["fixture"], z0, st)
    res["face_distance_mm"] = z0
    return res, mask


def run(capture_arg, view_name="front"):
    folder = cap.resolve_capture(capture_arg)
    cid = cap.capture_id(folder)
    manifest = cap.read_manifest(folder) or {}
    views = cap.load_capture(folder)
    if manifest.get("labels") == "swapped":
        fs.relabel(views)
    view = views[view_name]
    lab, F = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    with np.load(Path(config.template_export_dir()) / "subjects" / cid / "skin_fit_output.npz") as z:
        X = z["vertices"].astype(np.float64)
        F = z["faces"].astype(np.int64)
    with cio.RunDir(cid, "widths", "tools/widths.py") as run_:
        photo = Image.open(folder / (view.prefix + "rgb.jpg")).convert("RGB")
        W0, H0 = photo.size
        scale = 0.5
        W, H = int(round(W0 * scale)), int(round(H0 * scale))
        al = rigid.align(lab, fixture, cap.to_template(view.landmarks), view.valid)
        cam = rp.camera_from_alignment(al["R"], al["t"], rp.photo_K(view.meta, W), W, H)
        lm = view.landmarks
        lm_valid = np.isfinite(lm).all(axis=1)
        lm_px = np.full((478, 2), np.nan)
        lm_px[lm_valid] = np.stack([cam.K[0, 0] * lm[lm_valid, 0] / lm[lm_valid, 2] + cam.K[0, 2],
                                    cam.K[1, 1] * lm[lm_valid, 1] / lm[lm_valid, 2] + cam.K[1, 2]], axis=1)
        loops = fx.skin_regions(lab, F)[2]["loops"]
        z0 = float(np.median(cam.to_cam(X[np.asarray(loops["mouth"])])[:, 2]))
        # skin status (seen / band / unseen) from the fit's own tether ramp
        mv = merge_views.merge(views, fixture, lab)
        s = mv["scale"]
        _Xr, _X0, ctx = fs.fit_skin(lab, F, mv, fixture, s, gap_ref=s * lab, verbose=False)
        st = ac.status(ctx["unseen_ramp"])
        res, mask = measure_fit(X, F, cam, lm_px, lm_valid, fixture, z0, st)
        res["face_distance_mm"] = z0
        run_.metrics.update({"capture": cid, "view": view_name, "saved_fit": res})
        # the 3% scan mask against the rim
        shrink_rows = {}
        default = cap.View.face_outline_px.__defaults__
        try:
            for sh in SHRINKS:
                cap.View.face_outline_px.__defaults__ = (sh,)
                mvs = merge_views.merge(views, fixture, lab)
                Xs, _x0, _c = fs.fit_skin(lab, F, mvs, fixture, mvs["scale"], gap_ref=mvs["scale"] * lab, verbose=False)
                r, _m = measure_fit(Xs, F, cam, lm_px, lm_valid, fixture, z0)
                shrink_rows[str(sh)] = {lvl: {"silhouette_minus_photo_mm": [m.get("silhouette_minus_photo_mm") for m in rows]}
                                        for lvl, rows in r["levels"].items()}
                shrink_rows[str(sh)]["aspect"] = r.get("aspect")
        finally:
            cap.View.face_outline_px.__defaults__ = default
        run_.metrics["scan_mask_shrink"] = shrink_rows
        print_report(cid, res, shrink_rows)
        figure(run_.path / "views" / "widths.png", photo, X, F, cam, mask, lm_px, lm_valid, res, scale)
        print("figure:", run_.path / "views" / "widths.png")
        return run_.metrics


def print_report(cid, res, shrink_rows):
    print("{0}: width of the fit's silhouette against the photo's FACE_OVAL pairs (mm; + = the fit is wider)".format(cid))
    print("  {0:<11} {1:<9} {2:>8} {3:>11} {4:>9} {5:>8} {6:>8}".format("level", "pair", "photo", "silhouette", "diff", "vertex", "diff"))
    for lvl, rows in res["levels"].items():
        for m in rows:
            print("  {0:<11} {1:<9} {2:>8.1f} {3:>11.1f} {4:>+9.1f} {5:>8.1f} {6:>+8.1f}".format(
                lvl, "{0}/{1}".format(*m["pair"]), m["photo_mm"], m.get("silhouette_mm", float("nan")),
                m.get("silhouette_minus_photo_mm", float("nan")), m.get("vertex_mm", float("nan")), m.get("vertex_minus_photo_mm", float("nan"))))
    a = res.get("aspect")
    if a:
        print("  height forehead(10)-chin(152): photo {0:.1f} mm, silhouette {1}; aspect (cheekbone width / height): photo {2:.3f}, fit {3}".format(
            a["photo_height_mm"], None if a["silhouette_height_mm"] is None else round(a["silhouette_height_mm"], 1), a["photo_aspect"],
            None if a["silhouette_aspect"] is None else round(a["silhouette_aspect"], 3)))
    print("  side gap by skin status at the silhouette edge (render edge minus landmark, mm; + = the render reaches past): " +
          ", ".join("{0} n={1}{2}".format(k, v["n"], "" if not v["n"] else " median {0:+.1f}".format(v["median_mm"]))
                    for k, v in res["side_gap_by_skin_status"].items()))
    print("  scan mask inside the oval (silhouette minus photo, first pair per level):")
    for sh, rows in shrink_rows.items():
        print("    {0:>5}: ".format(sh) + ", ".join("{0} {1:+.1f}".format(l, rows[l]["silhouette_minus_photo_mm"][0]) for l in LEVELS if rows[l]["silhouette_minus_photo_mm"] and rows[l]["silhouette_minus_photo_mm"][0] is not None))


def figure(path, photo, X, F, cam, mask, lm_px, lm_valid, res, scale):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    W, H = cam.width, cam.height
    img = np.asarray(photo.resize((W, H), Image.LANCZOS)).astype(np.float64)
    edge = rp.outline(mask)
    img[edge] = (255, 40, 40)
    ov = lm_px[[i for i in mp.FACE_OVAL if lm_valid[i]]]
    lo, hi = ov.min(axis=0), ov.max(axis=0)
    pad = 0.15 * (hi - lo)
    x0, y0 = np.maximum(lo - pad, 0).astype(int)
    x1, y1 = np.minimum(hi + pad, [W, H]).astype(int)
    crop = rp.upright(img[y0:y1, x0:x1].astype(np.uint8))
    h_crop = y1 - y0
    fig, ax = plt.subplots(figsize=(6.4, 8.2))
    ax.imshow(crop)
    ax.axis("off")
    ax.scatter(h_crop - (ov[:, 1] - y0), ov[:, 0] - x0, s=10, c="#2a6fdb", zorder=3)
    for lvl, rows in res["levels"].items():
        for m in rows:
            a, b = m["pair"]
            if not (lm_valid[a] and lm_valid[b]):
                continue
            xr = 0.5 * (lm_px[a, 0] + lm_px[b, 0]) - x0
            ya, yb = lm_px[a, 1] - y0, lm_px[b, 1] - y0
            ax.plot([h_crop - ya, h_crop - yb], [xr, xr], color="#f5b301", lw=1.6, zorder=4)
            d = m.get("silhouette_minus_photo_mm")
            if d is not None:
                ax.text(h_crop - min(ya, yb) + 4, xr - 4, "{0} {1:+.1f}".format(lvl, d), color="#16202b", fontsize=7,
                        bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.8), zorder=5)
    ax.set_title("Fit silhouette (red) against the photo's face-oval landmarks (blue); yellow: landmark pair width,\nlabel = fit minus photo on that row (mm)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture")
    ap.add_argument("--view", default="front")
    args = ap.parse_args(argv)
    run(args.capture, args.view)


if __name__ == "__main__":
    main()
