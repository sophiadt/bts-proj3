"""Textured FLAME head from a capture: python flame/fit_head.py <capture id> [--detail].

Separate from the lab-head pipeline (which it only imports from). Needs the
licensed FLAME files in $FLAME_DIR (default flame_data/, git-ignored).

Writes runs/<subject>/flame/<timestamp>_<id>/:
  outputs/ head.obj + head.mtl + head_texture.png (opens in Blender/Maya),
           head_flame.obj (FLAME topology, untextured), fit.npz (parameters)
  views/   compare_<view>.png (render | photo), landmarks_<view>.png, turntable.png
  metrics.json
"""
import argparse
import os
import pickle
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np                                               # noqa: E402
from PIL import Image                                            # noqa: E402

from core.io import RunDir, save_obj                             # noqa: E402
from flame import assets, detail, texture                        # noqa: E402
from flame import model as flame_model                           # noqa: E402
from flame.fit import fit_flame                                  # noqa: E402
from flame.model import find_flame_files, load_flame             # noqa: E402
from flame.raster import Camera, render_textured                 # noqa: E402
from flame.scan import load_scan                                 # noqa: E402
from pipeline import canonical as mp                             # noqa: E402
from pipeline import capture as cap                              # noqa: E402
from pipeline import mirror_check                                # noqa: E402

PREVIEW_SCALE = 0.25
ACCEPTED = ("OK", "INCONCLUSIVE_OK")     # INCONCLUSIVE_OK: no turned views to check against
REGIONS = {
    "eyes": mp.RIGHT_EYE_UPPER + mp.RIGHT_EYE_LOWER + mp.LEFT_EYE_UPPER + mp.LEFT_EYE_LOWER,
    "nose": [1, 4, 5, 6, 19, 94, 168, 195, 197],
    "lips": mp.LIPS_OUTER_UPPER + mp.LIPS_OUTER_LOWER + mp.LIPS_INNER_UPPER + mp.LIPS_INNER_LOWER,
    "jaw": mp.FACE_OVAL,
}


def write_textured_obj(path, V, F, uv, uv_faces, texture_name):
    path = Path(path)
    mtl = path.with_suffix(".mtl")
    mtl.write_text("newmtl skin\nKa 1 1 1\nKd 1 1 1\nKs 0 0 0\nillum 1\nmap_Kd {0}\n".format(texture_name))
    lines = ["mtllib {0}".format(mtl.name)]
    lines += ["v {0:.6f} {1:.6f} {2:.6f}".format(*p) for p in V]
    lines += ["vt {0:.6f} {1:.6f}".format(*t) for t in uv]
    lines.append("usemtl skin")
    lines += ["f {0}/{3} {1}/{4} {2}/{5}".format(*(np.r_[f, g] + 1)) for f, g in zip(F, uv_faces)]
    path.write_text("\n".join(lines) + "\n")


def _eye_faces(flame_dir, F):
    """Faces entirely on the eyeballs (FLAME_masks.pkl, if downloaded)."""
    hits = sorted(Path(flame_dir).rglob("FLAME_masks.pkl")) if flame_dir else []
    if not hits:
        return None
    with open(hits[0], "rb") as fh:
        masks = pickle.load(fh, encoding="latin1")
    eye = np.zeros(F.max() + 1, dtype=bool)
    for key in ("left_eyeball", "right_eyeball"):
        if key in masks:
            eye[np.asarray(masks[key], dtype=np.int64)] = True
    return eye[F].all(axis=1)


def _face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def _orbit_camera(centre, yaw_deg, dist=650.0, size=(600, 800), f=1400.0):
    """A camera in front of the face (fit frame: Y up, face toward -Z), image y down,
    the subject's right on the viewer's left."""
    a = np.radians(yaw_deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    R = np.diag([-1.0, -1.0, 1.0]) @ Ry
    W, H = size
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    return Camera(K=K, R=R, t=np.array([0, 0, dist]) - R @ centre, width=W, height=H)


def _upright(img):
    return Image.fromarray(img).rotate(-90, expand=True)          # sensor landscape -> upright


def run(capture, detail_on=False, tex_size=2048, n_shape=100, n_expr=50):
    flame_dir = os.environ.get("FLAME_DIR") or None
    files = find_flame_files(flame_dir)
    folder = cap.resolve_capture(capture)
    gate = mirror_check.check(cap.load_capture(folder))
    if gate["verdict"] not in ACCEPTED:
        raise RuntimeError("mirror check: {0} (only OK captures are fitted). {1}".format(
            gate["verdict"], mirror_check.ADVICE.get(gate["verdict"], "")))
    if gate["verdict"] != "OK":
        print("warning: mirror check {0}: no turned views, so a mirrored capture can't be ruled out".format(
            gate["verdict"]), file=sys.stderr)
    cid = cap.capture_id(folder)
    subject = cid.split("_")[0]
    with RunDir(subject, "flame", "flame/fit_head.py") as run_dir:
        M = run_dir.metrics
        M.update({"capture": cid, "mirror_verdict": gate["verdict"], "detail": detail_on, "tex_size": tex_size,
                  "lens_distortion": "ignored"})
        out, views_dir = run_dir.path / "outputs", run_dir.path / "views"
        model = load_flame(files["model"])
        emb = assets.load_mp_embedding(files["mp_embedding"])
        uv, uvf, uv_mesh_faces = assets.load_uv(files["uv_mesh"])
        if not np.array_equal(uv_mesh_faces, model.faces):
            raise ValueError("{0}: faces differ from the FLAME model's".format(files["uv_mesh"]))
        scan = load_scan(folder)
        M["n_cloud"], M["n_valid_landmarks"] = len(scan.cloud), int(scan.valid.sum())

        fit = fit_flame(model, emb, scan.landmarks, scan.valid, scan.cloud, n_shape=n_shape, n_expr=n_expr)
        fit.to_npz(out / "fit.npz")
        save_obj(out / "head_flame.obj", fit.verts, model.faces)
        M["fit_info"], M["scale"] = fit.info, fit.scale

        V, F, UV, UVF = fit.verts, model.faces, uv, uvf
        eye = _eye_faces(flame_dir or flame_model.FLAME_DIR, model.faces)
        M["eye_mask"] = eye is not None
        if eye is None:
            print("warning: FLAME_masks.pkl not found; eyeballs take photo colour", file=sys.stderr)
        if detail_on:
            V, F, UV, UVF = detail.subdivide(V, F, uv, uvf)
            before = _face_normals(V, F)
            V, M["detail_info"] = detail.add_detail(V, F, scan)
            M["folded_triangles"] = int(((_face_normals(V, F) * before).sum(axis=1) < 0).sum())
            if eye is not None:
                eye = np.repeat(eye, 4)
        else:
            M["folded_triangles"] = 0

        import trimesh
        _, d, _ = trimesh.proximity.closest_point(trimesh.Trimesh(V, F, process=False), scan.cloud)
        M["scan_to_surface_mm"] = {"median": float(np.median(d)), "p90": float(np.percentile(d, 90))}
        lm_fit = assets.embed(fit.verts, model.faces, emb)
        err = np.full(478, np.nan)
        ok = scan.valid[emb.mp_index]
        err[emb.mp_index[ok]] = np.linalg.norm(lm_fit[ok] - scan.landmarks[emb.mp_index[ok]], axis=1)
        M["landmark_mm"] = {k: (float(np.nanmedian(err[idx])) if np.isfinite(err[idx]).any() else None)
                            for k, idx in list(REGIONS.items()) + [("all", list(range(478)))]}

        views, photos, regions = {}, {}, {}
        for name, view in scan.views.items():
            img = texture.load_rgb(view)
            cam = texture.rgb_camera(view, fit.verts, model.faces, emb, width=img.shape[1], height=img.shape[0])
            views[name], photos[name] = (cam, img), img
            oval = np.asarray(view.landmarks, dtype=np.float64)[mp.FACE_OVAL]
            keep = np.asarray(view.valid)[mp.FACE_OVAL] & np.isfinite(oval).all(axis=1)
            own = Camera(K=cam.K, R=np.eye(3), t=np.zeros(3), width=cam.width, height=cam.height)
            regions[name] = own.project(oval[keep])[0]
            texture.overlay_landmarks(view, img, cam, emb, fit.verts, model.faces).rotate(
                -90, expand=True).save(views_dir / "landmarks_{0}.png".format(name))
        tex, rep = texture.bake(V, F, UV, UVF, views, size=tex_size, exclude_faces=eye, regions=regions)
        M["texture"] = {k: v for k, v in rep.items() if k != "seen_mask"}
        Image.fromarray(tex).save(out / "head_texture.png")
        write_textured_obj(out / "head.obj", V, F, UV, UVF, "head_texture.png")

        for name, (cam, img) in views.items():
            small = cam.scaled(PREVIEW_SCALE)
            r = render_textured(V, F, UV, UVF, tex, small)
            p = Image.fromarray(img).resize((small.width, small.height))
            pair = Image.new("RGB", (2 * small.height, small.width), "white")
            pair.paste(_upright(r), (0, 0))
            pair.paste(p.rotate(-90, expand=True), (small.height, 0))
            pair.save(views_dir / "compare_{0}.png".format(name))
        centre = V.mean(axis=0)
        frames = [render_textured(V, F, UV, UVF, tex, _orbit_camera(centre, y), light_dir=(0.3, 0.4, -1.0))
                  for y in range(-90, 91, 30)]
        Image.fromarray(np.concatenate(frames, axis=1)).save(views_dir / "turntable.png")
        print("FLAME head written to", out)
        return run_dir.path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("capture", help="capture id or folder")
    ap.add_argument("--detail", action="store_true", help="subdivide once and pull seen skin toward the scan")
    ap.add_argument("--tex-size", type=int, default=2048)
    ap.add_argument("--n-shape", type=int, default=100)
    ap.add_argument("--n-expr", type=int, default=50)
    a = ap.parse_args(argv)
    try:
        run(a.capture, detail_on=a.detail, tex_size=a.tex_size, n_shape=a.n_shape, n_expr=a.n_expr)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
