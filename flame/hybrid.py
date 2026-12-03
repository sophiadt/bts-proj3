"""FLAME hybrid: the lab head's skin fitted to the person with FLAME's surface as
the target, then the capture photos baked onto it.

    python flame/hybrid.py <capture id> [--no-compare] [--no-detail] [--tex-size 2048]

The lab skin is fitted exactly as tools/mouth_check.py --preview does (lab start
head, mouth "gap", detail pass), except that the dense target is ~60k points on
the fitted FLAME surface's face region instead of the raw phone depth. FLAME
sits 0.3-0.5 mm from the scan and is smooth, so the skin keeps the person's
shape without the depth noise's lumps. Landmarks and the rigid fit stay the
capture's. The old raw-scan fit runs too, for comparison.

The lab skin's real UVs live in the Maya scene; until they're exported, a
cylindrical layout around the head's vertical axis is generated per run.

Writes runs/<subject>/hybrid/<stamp>_<id>/:
  outputs/ skin.obj + skin.mtl + skin_texture.png, skin_raw.obj (old fit), flame_fit.npz
  views/   compare_<view>.png (hybrid textured | hybrid shape | old fit | photo), turntable.png
  metrics.json  both fits: folds, roughness, scan-to-skin, landmark residual
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np                                               # noqa: E402
import trimesh                                                   # noqa: E402
from PIL import Image                                            # noqa: E402

from core import geometry as geo                                 # noqa: E402
from core.io import RunDir, save_obj                             # noqa: E402
from flame import assets, texture                                # noqa: E402
from flame import model as flame_model                           # noqa: E402
from flame.fit import fit_flame                                  # noqa: E402
from flame.fit_head import ACCEPTED, _orbit_camera, write_textured_obj   # noqa: E402
from flame.model import find_flame_files, load_flame             # noqa: E402
from flame.raster import render_textured                         # noqa: E402
from pipeline import capture as cap                              # noqa: E402
from pipeline import fit_subject as fs                           # noqa: E402
from pipeline import fixture as fx                               # noqa: E402
from pipeline import merge_views, mirror_check, mouth, nonrigid  # noqa: E402

TARGET_MASKS = ("face", "forehead", "nose", "lips", "eye_region")
DROP_MASKS = ("left_eyeball", "right_eyeball")
N_TARGET = 60000
PREVIEW_SCALE = 0.25
GREY = np.full((2, 2, 3), 205, np.uint8)
LIGHT = (0.3, 0.4, -1.0)


def flame_target(V, F, masks, n=N_TARGET, seed=0):
    """-> (points (n',3), unit outward normals) sampled on FLAME's face region:
    faces whose three vertices are all in TARGET_MASKS and none on the eyeballs.
    No masks (or none of those keys): the whole surface."""
    V, F = np.asarray(V, dtype=np.float64), np.asarray(F)
    keep_v = None
    if masks:
        have = [k for k in TARGET_MASKS if k in masks]
        if have:
            keep_v = np.zeros(len(V), dtype=bool)
            for k in have:
                keep_v[np.asarray(masks[k], dtype=np.int64)] = True
            for k in DROP_MASKS:
                if k in masks:
                    keep_v[np.asarray(masks[k], dtype=np.int64)] = False
    faces = np.arange(len(F)) if keep_v is None else np.nonzero(keep_v[F].all(axis=1))[0]
    sub = trimesh.Trimesh(V, F[faces], process=False)
    pts, fi = trimesh.sample.sample_surface(sub, n, seed=seed)
    nrm = np.asarray(sub.face_normals)[fi]
    centre = V.mean(axis=0)
    flip = ((pts - centre) * nrm).sum(axis=1) < 0                   # outward, whatever the winding
    nrm[flip] *= -1
    return np.asarray(pts), nrm


def cylindrical_uv(V, F):
    """(N,2) per-vertex UVs: angle around a vertical axis placed behind the mask
    (so no vertex crosses the seam; front = middle, the subject's right on the
    left) and height, each scaled into [0.02, 0.98]."""
    V = np.asarray(V, dtype=np.float64)
    used = np.unique(np.asarray(F))
    c = V[used].mean(axis=0)
    c[2] = V[used, 2].max() + 0.5 * np.ptp(V[used, 0])           # about a head radius behind the mask
    theta = np.arctan2(V[:, 0] - c[0], -(V[:, 2] - c[2]))          # 0 facing -Z (the front)
    u = -theta
    v = V[:, 1]
    uv = np.zeros((len(V), 2))
    for k, a in enumerate((u, v)):
        lo, hi = a[used].min(), a[used].max()
        uv[:, k] = 0.02 + 0.96 * (a - lo) / max(hi - lo, 1e-9)
    return np.clip(uv, 0.0, 1.0)


def _load_masks(flame_dir):
    hits = sorted(Path(flame_dir).rglob("FLAME_masks.pkl")) if flame_dir else []
    if not hits:
        return None
    with open(hits[0], "rb") as fh:
        return pickle.load(fh, encoding="latin1")


def _measure(X, X0, F, ctx, cloud):
    seen = np.asarray(ctx["data_mask"], dtype=bool)
    L = geo.uniform_laplacian(len(X), F)
    lap = np.linalg.norm(L @ X, axis=1)
    _, d, _ = trimesh.proximity.closest_point(trimesh.Trimesh(X, F, process=False), cloud)
    n = ctx["metrics"]["nonrigid"]
    return {"folds": int(geo.flipped_faces(X0, X, F, min_area_ratio=0.05).sum()),
            "roughness_mm": float(np.median(lap[seen])),
            "scan_to_skin_mm": {"median": float(np.median(d)), "p90": float(np.percentile(d, 90))},
            "landmark_residual_median_mm": n["landmark_residual_median_mm"]}


def _upright(img):
    return Image.fromarray(img).rotate(-90, expand=True)          # sensor landscape -> upright


def run(capture, tex_size=2048, n_shape=100, n_expr=50, compare=True, detail=True):
    flame_dir = os.environ.get("FLAME_DIR") or None
    files = find_flame_files(flame_dir)
    folder = cap.resolve_capture(capture)
    views = cap.load_capture(folder)
    gate = mirror_check.check(views)
    if gate["verdict"] not in ACCEPTED:
        raise RuntimeError("mirror check: {0} (only OK captures are fitted). {1}".format(
            gate["verdict"], mirror_check.ADVICE.get(gate["verdict"], "")))
    cid = cap.capture_id(folder)
    with RunDir(cid.split("_")[0], "hybrid", "flame/hybrid.py") as run_dir:
        M = run_dir.metrics
        M.update({"capture": cid, "mirror_verdict": gate["verdict"], "tex_size": tex_size,
                  "uv": "cylindrical (lab UVs not exported)", "lens_distortion": "ignored",
                  "hybrid_detail_pass": detail})
        out, vdir = run_dir.path / "outputs", run_dir.path / "views"

        lab_skin, F = mouth.load_lab_mesh(fx.SKIN)
        fixture = fx.load_fixture()
        mv = merge_views.merge(views, fixture, lab_skin)
        s = mv["scale"]
        scan = nonrigid.denoise_cloud(mv["cloud"], fs.DENOISE_K)

        model = load_flame(files["model"])
        emb = assets.load_mp_embedding(files["mp_embedding"])
        fit = fit_flame(model, emb, mv["landmarks"], mv["valid"], scan, n_shape=n_shape, n_expr=n_expr)
        fit.to_npz(out / "flame_fit.npz")
        M["flame"] = fit.info
        masks = _load_masks(flame_dir or flame_model.FLAME_DIR)
        M["flame_masks"] = masks is not None
        pts, nrm = flame_target(fit.verts, model.faces, masks)
        M["n_target"] = len(pts)

        mv_h = dict(mv, cloud=pts, cloud_normals=nrm)
        X, X0, ctx = fs.fit_skin(lab_skin, F, mv_h, fixture, s, gap_ref=s * lab_skin, mouth=fs.MOUTH_GAP,
                                 detail=detail, verbose=False)
        M["hybrid"] = _measure(X, X0, F, ctx, scan)
        if compare:
            Xr, X0r, ctx_r = fs.fit_skin(lab_skin, F, mv, fixture, s, gap_ref=s * lab_skin, mouth=fs.MOUTH_GAP,
                                         verbose=False)
            M["raw"] = _measure(Xr, X0r, F, ctx_r, scan)
            save_obj(out / "skin_raw.obj", Xr, F)

        uv = cylindrical_uv(X, F)
        cams, regions = {}, {}
        for name, view in views.items():
            img = texture.load_rgb(view)
            cam = texture.rgb_camera(view, fit.verts, model.faces, emb, width=img.shape[1], height=img.shape[0])
            cams[name] = (cam, img)
            regions[name] = texture.face_region_px(view, cam)
        tex, rep = texture.bake(X, F, uv, F, cams, size=tex_size, regions=regions)
        M["texture"] = {k: v for k, v in rep.items() if not k.endswith("_mask")}
        Image.fromarray(tex).save(out / "skin_texture.png")
        write_textured_obj(out / "skin.obj", X, F, uv, F, "skin_texture.png")

        for name, (cam, img) in cams.items():
            sm = cam.scaled(PREVIEW_SCALE)
            panels = [render_textured(X, F, uv, F, tex, sm),
                      render_textured(X, F, uv, F, GREY, sm, light_dir=LIGHT)]
            if compare:
                panels.append(render_textured(Xr, F, uv, F, GREY, sm, light_dir=LIGHT))
            panels.append(np.asarray(Image.fromarray(img).resize((sm.width, sm.height))))
            ups = [_upright(p) for p in panels]
            sheet = Image.new("RGB", (sum(u.width for u in ups), ups[0].height), "white")
            x = 0
            for u in ups:
                sheet.paste(u, (x, 0))
                x += u.width
            sheet.save(vdir / "compare_{0}.png".format(name))
        centre = X.mean(axis=0)
        frames = [render_textured(X, F, uv, F, tex, _orbit_camera(centre, y), light_dir=LIGHT)
                  for y in range(-60, 61, 30)]
        Image.fromarray(np.concatenate(frames, axis=1)).save(vdir / "turntable.png")
        print("hybrid skin written to", out)
        return run_dir.path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("capture", help="capture id or folder")
    ap.add_argument("--no-compare", action="store_true", help="skip the old raw-scan fit")
    ap.add_argument("--no-detail", action="store_true",
                    help="skip fit_skin's detail pass on the hybrid (it pulls toward the FLAME target)")
    ap.add_argument("--tex-size", type=int, default=2048)
    ap.add_argument("--n-shape", type=int, default=100)
    ap.add_argument("--n-expr", type=int, default=50)
    a = ap.parse_args(argv)
    try:
        run(a.capture, tex_size=a.tex_size, n_shape=a.n_shape, n_expr=a.n_expr, compare=not a.no_compare,
            detail=not a.no_detail)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
