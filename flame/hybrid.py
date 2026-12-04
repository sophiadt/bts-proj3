"""FLAME hybrid: the lab head's skin fitted to the person with FLAME's surface as
the target, then the capture photos baked onto it.

    python flame/hybrid.py <capture id> [--no-compare] [--detail] [--no-snap] [--tex-size 2048]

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
from flame import assets, beauty, shade, texture                # noqa: E402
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
PREVIEW_SCALE = 0.5
SSAA = 2
VIEW_PRIORITY = {"front": 1.5}  # texture: the front photo wins where views tie (sharpest, least distorted)
DELIGHT = 0.8                  # how much of the room's light is taken out of the texture before shading
GREY = np.full((2, 2, 3), 205, np.uint8)
LIGHT = (0.3, 0.4, -1.0)


def flame_target(V, F, masks, n=N_TARGET, seed=0):
    """-> (points (n',3), unit outward normals) sampled on FLAME's face region:
    faces whose three vertices are all in TARGET_MASKS and none on the eyeballs.
    No masks (or none of those keys): the whole surface."""
    V, F = np.asarray(V, dtype=np.float64), np.asarray(F)
    faces = face_region(F, masks)
    sub = trimesh.Trimesh(V, F[faces], process=False)
    pts, fi = trimesh.sample.sample_surface(sub, n, seed=seed)
    nrm = np.asarray(sub.face_normals)[fi]
    centre = V.mean(axis=0)
    flip = ((pts - centre) * nrm).sum(axis=1) < 0                   # outward, whatever the winding
    nrm[flip] *= -1
    return np.asarray(pts), nrm


def face_region(F, masks):
    """Indices of FLAME faces whose three vertices are all in TARGET_MASKS and none
    on the eyeballs; every face without masks (or none of those keys)."""
    F = np.asarray(F)
    keep_v = None
    if masks:
        have = [k for k in TARGET_MASKS if k in masks]
        if have:
            keep_v = np.zeros(int(F.max()) + 1, dtype=bool)
            for k in have:
                keep_v[np.asarray(masks[k], dtype=np.int64)] = True
            for k in DROP_MASKS:
                if k in masks:
                    keep_v[np.asarray(masks[k], dtype=np.int64)] = False
    return np.arange(len(F)) if keep_v is None else np.nonzero(keep_v[F].all(axis=1))[0]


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


SNAP_NEAR_MM = (3.0, 8.0)      # skin within 3 mm of FLAME snaps fully, beyond 8 mm not at all
SNAP_FADE_MM = (3.0, 8.0)      # nothing moves within 3 mm of a hole, full strength from 8 mm
SNAP_SMOOTH_ITERS = 20


def snap_to_flame(X, F, rim_dist, fV, fF, near_mm=SNAP_NEAR_MM, fade_mm=SNAP_FADE_MM,
                  smooth_iters=SNAP_SMOOTH_ITERS):
    """Move the fitted skin onto the fitted FLAME surface (fV, fF: its face region), so the
    lumps the fit leaves are replaced by FLAME's smooth shape. Weight per vertex = hole fade
    (rim_dist: the eyelid and lip lines the fit placed stay put) x nearness (skin far from
    FLAME, where FLAME has no face or disagrees, stays). Then a weighted Taubin pass blends
    the snapped area into the rest. Topology unchanged. -> (X', info)."""
    from pipeline import detail as detail_mod
    X = np.asarray(X, dtype=np.float64)
    target = trimesh.Trimesh(np.asarray(fV, dtype=np.float64), np.asarray(fF), process=False)
    cp, d, _ = trimesh.proximity.closest_point(target, X)
    a, b = fade_mm
    hole_w = np.clip((np.asarray(rim_dist, dtype=np.float64) - a) / (b - a), 0.0, 1.0)
    n0, n1 = near_mm
    near_w = np.clip(1.0 - (d - n0) / (n1 - n0), 0.0, 1.0)
    w = hole_w * near_w
    Y = X + w[:, None] * (cp - X)
    if smooth_iters > 0:
        Wm = detail_mod._neighbour_mean(len(Y), F)
        for _ in range(int(smooth_iters)):
            for k in (0.5, -0.53):
                Y = Y + (k * w)[:, None] * (Wm @ Y - Y)
    moved = np.linalg.norm(Y - X, axis=1)
    on = w > 0.5
    return Y, {"n_snapped": int(on.sum()),
               "move_median_mm": float(np.median(moved[on])) if on.any() else 0.0,
               "move_p90_mm": float(np.percentile(moved[on], 90)) if on.any() else 0.0}


def _boundary_loops(F):
    """Boundary loops as vertex lists, each in the direction its faces run (a -> b)."""
    F = np.asarray(F)
    d = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    have = set(map(tuple, d))
    nxt = {int(a): int(b) for a, b in d if (b, a) not in have}
    loops, seen = [], set()
    for start in list(nxt):
        if start in seen:
            continue
        loop, v = [], start
        while v not in seen and v in nxt:
            seen.add(v)
            loop.append(v)
            v = nxt[v]
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def cap_holes(V, F, rings=4, recess_frac=0.08, back=(0.0, 0.0, 1.0)):
    """Close every boundary loop but the longest (the outer border) with a shallow dish of
    `rings` rings recessed along `back` by recess_frac x the opening's width at its centre,
    wound like the skin. For display and the texture bake only: the eye and mouth openings
    then take the photo's eyes and lips instead of showing through the head.
    -> (V2, F2): V and F unchanged at the front, the caps appended."""
    V, F = np.asarray(V, dtype=np.float64), np.asarray(F)
    loops = _boundary_loops(F)
    if len(loops) < 2:
        return V.copy(), F.copy()
    loops.sort(key=len)
    back = np.asarray(back, dtype=np.float64) / np.linalg.norm(back)
    newV, newF, n = [], [], len(V)
    for loop in loops[:-1]:
        P = V[loop]
        c = P.mean(axis=0)
        depth = recess_frac * np.ptp(P, axis=0).max()
        ring_ids = [np.asarray(loop)]
        for k in range(1, rings):
            t = k / rings
            Q = (1 - t) * P + t * c + back * depth * (1 - (1 - t) ** 2)
            ring_ids.append(np.arange(n, n + len(P)))
            newV.append(Q)
            n += len(P)
        centre = n
        newV.append((c + back * depth)[None])
        n += 1
        m = len(P)
        for k in range(rings - 1):
            r0, r1 = ring_ids[k], ring_ids[k + 1]
            for i in range(m):
                a, b = r0[i], r0[(i + 1) % m]
                c1, d1 = r1[(i + 1) % m], r1[i]
                newF += [[b, a, d1], [b, d1, c1]]
        r = ring_ids[-1]
        for i in range(m):
            newF.append([r[(i + 1) % m], r[i], centre])
    return np.vstack([V] + newV), np.vstack([F, np.asarray(newF, dtype=F.dtype)])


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


def _backdrop(h, w, landscape=False):
    """A soft studio grey, lighter at the top (for the sensor-landscape camera views the
    top of the upright picture is the image's right)."""
    t = np.linspace(0.0, 1.0, w if landscape else h)
    g = 78 - 40 * t ** 1.2
    if landscape:
        img = np.broadcast_to(g[::-1][None, :, None], (h, w, 3))
    else:
        img = np.broadcast_to(g[:, None, None], (h, w, 3))
    return np.ascontiguousarray(img).astype(np.uint8)


def _upright(img):
    return Image.fromarray(img).rotate(-90, expand=True)          # sensor landscape -> upright


def run(capture, tex_size=2048, n_shape=100, n_expr=50, compare=True, detail=False, snap=True):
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
                  "hybrid_detail_pass": detail, "snap_to_flame": snap})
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
        if snap:
            rim = fx.skin_regions(lab_skin, F)[1]
            X, M["snap"] = snap_to_flame(X, F, rim, fit.verts, model.faces[face_region(model.faces, masks)])
        M["hybrid"] = _measure(X, X0, F, ctx, scan)
        if compare:
            Xr, X0r, ctx_r = fs.fit_skin(lab_skin, F, mv, fixture, s, gap_ref=s * lab_skin, mouth=fs.MOUTH_GAP,
                                         verbose=False)
            M["raw"] = _measure(Xr, X0r, F, ctx_r, scan)
            save_obj(out / "skin_raw.obj", Xr, F)

        # Display mesh: the lab skin with its eye and mouth openings capped, so they take
        # the photo's eyes and lips. skin.obj keeps the lab topology (the rig's).
        Xc, Fc = cap_holes(X, F)
        uv = cylindrical_uv(Xc, Fc)
        cams, regions = {}, {}
        for name, view in views.items():
            img = texture.load_rgb(view)
            cam = texture.rgb_camera(view, fit.verts, model.faces, emb, width=img.shape[1], height=img.shape[0])
            cams[name] = (cam, img)
            regions[name] = texture.face_region_px(view, cam)
        tex, rep = texture.bake(Xc, Fc, uv, Fc, cams, size=tex_size, regions=regions, select="best",
                                priority=VIEW_PRIORITY, match_colour=True)
        M["texture"] = {k: v for k, v in rep.items() if not k.endswith("_mask")}
        Image.fromarray(tex).save(out / "skin_texture.png")
        write_textured_obj(out / "skin.obj", X, F, uv[:len(X)], F, "skin_texture.png")
        write_textured_obj(out / "skin_display.obj", Xc, Fc, uv, Fc, "skin_texture.png")

        look = dict(gloss=beauty.eye_gloss(Xc, Fc, n_lab=len(X)), ao=shade.cavity(Xc, Fc),
                    alpha=shade.edge_alpha(Xc, Fc))
        tex_lit = shade.delight(tex, strength=DELIGHT)
        for name, (cam, img) in cams.items():
            sm = cam.scaled(PREVIEW_SCALE)
            bg = _backdrop(sm.height, sm.width, landscape=True)
            panels = [shade.render_skin(Xc, Fc, uv, tex_lit, sm, bg, **look),
                      render_textured(X, F, uv, F, GREY, sm, light_dir=LIGHT, background=bg, smooth=True, ssaa=SSAA)]
            if compare:
                panels.append(render_textured(Xr, F, uv, F, GREY, sm, light_dir=LIGHT, background=bg, smooth=True,
                                              ssaa=SSAA))
            panels.append(np.asarray(Image.fromarray(img).resize((sm.width, sm.height))))
            ups = [_upright(p) for p in panels]
            sheet = Image.new("RGB", (sum(u.width for u in ups), ups[0].height), "white")
            x = 0
            for u in ups:
                sheet.paste(u, (x, 0))
                x += u.width
            sheet.save(vdir / "compare_{0}.png".format(name))
        centre = X.mean(axis=0)
        frames = []
        for y in range(-60, 61, 30):
            oc = _orbit_camera(centre, y)
            frames.append(shade.render_skin(Xc, Fc, uv, tex_lit, oc, beauty.backdrop(oc.height, oc.width), **look))
        Image.fromarray(np.concatenate(frames, axis=1)).save(vdir / "turntable.png")
        Image.fromarray(frames[2]).save(vdir / "beauty_front.png")
        print("hybrid skin written to", out)
        return run_dir.path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("capture", help="capture id or folder")
    ap.add_argument("--no-compare", action="store_true", help="skip the old raw-scan fit")
    ap.add_argument("--detail", action="store_true",
                    help="run fit_skin's detail pass on the hybrid (off: it measured lumpier)")
    ap.add_argument("--no-snap", action="store_true", help="keep the fitted skin as it is, not snapped onto FLAME")
    ap.add_argument("--tex-size", type=int, default=2048)
    ap.add_argument("--n-shape", type=int, default=100)
    ap.add_argument("--n-expr", type=int, default=50)
    a = ap.parse_args(argv)
    try:
        run(a.capture, tex_size=a.tex_size, n_shape=a.n_shape, n_expr=a.n_expr, compare=not a.no_compare,
            detail=a.detail, snap=not a.no_snap)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
