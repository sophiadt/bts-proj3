"""Does the fit land on the photograph it came from? (mayapy or any Python with numpy, scipy, matplotlib, Pillow)

    $MP tools/reproject.py <capture id> [--view front] [--scale 0.5]

Renders the saved fit (template_export/subjects/<id>/skin_fit_output.npz) through the capture's own
camera: the exact stored intrinsics (fx fy cx cy at the photo's size) and the exact pose the pipeline
fitted in (the rigid alignment pipeline/merge_views.py runs for the primary view). The render is
perspective, as the phone lens is; an orthographic render of the same geometry is drawn too, because
that is how a viewport usually shows a mesh and it makes the same face look rounder and its features
sit differently. Both are composited over the raw rgb.jpg.

Measured, in photo pixels and mm at the face:
  - key landmarks (nose tip, mouth, chin, brow, eye and mouth corners, face edges): where the fit puts
    them against where MediaPipe found them in the photo;
  - the eye and mouth openings: the centre of each hole in the render against the centre of the matching
    MediaPipe contour (this is what would show "mouth and nose too high");
  - the nose tip and mouth as fractions of the forehead-to-chin height, render vs photo;
  - the render's silhouette against the face-oval landmarks;
  - lens distortion: the capture's saved table (`lens_distortion_lookup`) applied to the projected points,
    reporting the largest shift on the face. Distortion is measured, not assumed away.

Writes runs/<id>/reproject/<run>/: metrics.json, views/overlay.png (photo | perspective | orthographic,
upright), views/blink_perspective.gif, views/blink_orthographic.gif (photo vs photo with the render laid
over it), views/photo.png. Same capture, same output.
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                               # noqa: E402
from PIL import Image                                            # noqa: E402
from scipy.ndimage import binary_erosion, distance_transform_edt  # noqa: E402

import config                                                    # noqa: E402
import blink                                                     # noqa: E402
from core import geometry as geo                                 # noqa: E402
from core import io as cio                                       # noqa: E402
from flame.raster import Camera, zbuffer                         # noqa: E402
from pipeline import canonical as mp                             # noqa: E402
from pipeline import capture as cap                              # noqa: E402
from pipeline import fixture as fx                               # noqa: E402
from pipeline import mouth, rigid                                # noqa: E402

SKIN_RGB = np.array([0.80, 0.66, 0.58])
KEYPOINTS = {"nose tip": [1], "chin": [152], "forehead": [10], "brow, between": [9],
             "mouth centre": [13, 14], "mouth corner R": [61], "mouth corner L": [291],
             "eye corner R outer": [33], "eye corner R inner": [133], "eye corner L inner": [362],
             "eye corner L outer": [263], "face edge R": [234], "face edge L": [454]}
EYE_R = mp.RIGHT_EYE_UPPER + mp.RIGHT_EYE_LOWER
EYE_L = mp.LEFT_EYE_UPPER + mp.LEFT_EYE_LOWER
MOUTH_INNER = mp.LIPS_INNER_UPPER + mp.LIPS_INNER_LOWER


def camera_from_alignment(R_align, t_align, K, width, height):
    """Camera mapping the fit frame into the photo. The fit frame is `to_fit_frame` of the template-axes
    capture: fit = (q - t) @ R for q = R_cam_to_template @ p_cam, so p_cam = Rc2t^T (R fit + t)."""
    Rc2t = cap.R_CAM_TO_TEMPLATE
    return Camera(K=np.asarray(K, dtype=np.float64), R=Rc2t.T @ R_align, t=Rc2t.T @ np.asarray(t_align),
                  width=int(width), height=int(height))


def photo_K(meta, width):
    """Intrinsics for a photo `width` px wide: the stored fx fy cx cy, which are given at the
    intrinsics_ref size, scaled by width / intrinsics_ref_width."""
    s = float(width) / float(meta["intrinsics_ref_width"])
    return np.array([[meta["fx"] * s, 0, meta["cx"] * s], [0, meta["fy"] * s, meta["cy"] * s], [0, 0, 1.0]])


def orthographic_vertices(V_cam, z0):
    """Camera-frame vertices flattened so a perspective camera at identity draws them orthographically
    at scale f / z0: x' = x z / z0, so x'/z = x / z0; depth z is kept for the z-buffer."""
    z = V_cam[:, 2:3]
    return np.concatenate([V_cam[:, :2] * z / z0, z], axis=1)


class Distortion(object):
    """The capture's saved lens-distortion table (Apple's radial model). `lookup[i]` is the relative
    magnification at radius i / (n - 1) * r_max from the distortion centre, r_max the farthest image
    corner, in the intrinsics reference pixels; ideal -> distorted: p = c + (p - c) (1 + m(r))."""

    def __init__(self, meta):
        self.lookup = np.asarray(meta["lens_distortion_lookup"], dtype=np.float64)
        self.centre = np.array([meta["lens_distortion_center_x"], meta["lens_distortion_center_y"]], dtype=np.float64)
        w, h = float(meta["intrinsics_ref_width"]), float(meta["intrinsics_ref_height"])
        self.r_max = float(np.hypot(max(self.centre[0], w - self.centre[0]), max(self.centre[1], h - self.centre[1])))
        self.ref_width = w

    def apply(self, uv_ref):
        p = np.asarray(uv_ref, dtype=np.float64) - self.centre
        r = np.linalg.norm(p, axis=1)
        m = np.interp(r / self.r_max * (len(self.lookup) - 1), np.arange(len(self.lookup)), self.lookup)
        return self.centre + p * (1.0 + m)[:, None]

    def shift_px(self, uv_ref):
        """Pixels each point moves, at the reference (full photo) resolution."""
        return np.linalg.norm(self.apply(uv_ref) - np.asarray(uv_ref), axis=1)


def render(V, F, cam, v_cam=None, smooth=False, light=(0.0, 0.0, 1.0)):
    """Shaded skin through `cam` (perspective). v_cam: camera-frame vertices, to override (orthographic).
    smooth=False shades each triangle by its own normal (flat: every triangle shows, and a lumpy surface
    reads as streaks); smooth=True interpolates per-vertex normals across each triangle (Gouraud-like, how a
    DCC viewport shows a mesh). light: direction toward the light in the camera frame (default: the camera).
    -> (rgb (H,W,3) uint8, mask (H,W) bool, depth)."""
    if v_cam is None:
        v_cam = cam.to_cam(V)
    flat = Camera(K=cam.K, R=np.eye(3), t=np.zeros(3), width=cam.width, height=cam.height)
    depth, fid, bary = zbuffer(v_cam, F, flat)
    mask = fid >= 0
    L = np.asarray(light, dtype=np.float64)
    L = L / np.linalg.norm(L)
    img = np.zeros((cam.height, cam.width, 3))
    if smooth:
        from flame.raster import vertex_normals as _vn
        vn = _vn(v_cam, F)
        n = np.einsum("nk,nkj->nj", bary[mask], vn[F[fid[mask]]])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        shade = 0.35 + 0.65 * np.abs(n @ L)
        img[mask] = SKIN_RGB * 255.0 * shade[:, None]
    else:
        tri = v_cam[F]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        shade = 0.35 + 0.65 * np.abs(n @ L)                      # light from the camera by default
        img[mask] = SKIN_RGB * 255.0 * shade[fid[mask]][:, None]
    return np.clip(img, 0, 255).astype(np.uint8), mask, depth


def outline(mask):
    return mask & ~binary_erosion(mask, iterations=2)


def centre_px(uv):
    return np.asarray(uv, dtype=np.float64).mean(axis=0)


def project(cam, P):
    """Perspective pixels of fit-frame points."""
    return cam.project(P)[0]


def project_ortho(cam, P, z0):
    """Orthographic pixels at scale f / z0 (the same geometry as an orthographic viewport shows it)."""
    Pc = cam.to_cam(P)
    return np.stack([cam.K[0, 0] * Pc[:, 0] / z0 + cam.K[0, 2], cam.K[1, 1] * Pc[:, 1] / z0 + cam.K[1, 2]], axis=1)


def measure(X, fixture, loops, lm_px, lm_valid, mask, uv_of, mm_per_px):
    """The numbers for one projection `uv_of(P)` (perspective or orthographic)."""
    out = {"keypoints": {}, "openings": {}, "fractions": {}}
    vert = np.array([v if v is not None else -1 for v in fixture["vertex"]])
    for name, idx in KEYPOINTS.items():
        ok = [i for i in idx if lm_valid[i] and vert[i] >= 0]
        if not ok:
            continue
        mine = centre_px(uv_of(X[vert[ok]]))
        photo = centre_px(lm_px[ok])
        d = mine - photo
        out["keypoints"][name] = {"dx_px": float(d[0]), "dy_px": float(d[1]), "offset_mm": float(np.linalg.norm(d) * mm_per_px)}
    for name, loop, contour in (("eye R", loops["eye_r"], EYE_R), ("eye L", loops["eye_l"], EYE_L),
                                ("mouth", loops["mouth"], MOUTH_INNER)):
        ok = [i for i in contour if lm_valid[i]]
        if not ok:
            continue
        d = centre_px(uv_of(X[np.asarray(loop)])) - centre_px(lm_px[ok])
        out["openings"][name] = {"dx_px": float(d[0]), "dy_px": float(d[1]), "offset_mm": float(np.linalg.norm(d) * mm_per_px)}
    f_i, c_i = mp.FOREHEAD, mp.CHIN
    if lm_valid[f_i] and lm_valid[c_i]:
        up, down = lm_px[f_i], lm_px[c_i]
        axis = down - up
        h = np.linalg.norm(axis)

        def frac(p):
            return float(((np.asarray(p) - up) @ axis) / (h * h))
        mine_nose = uv_of(X[[vert[mp.NOSE_TIP]]])[0]
        out["fractions"] = {
            "nose_tip_photo": frac(lm_px[mp.NOSE_TIP]), "nose_tip_render": frac(mine_nose),
            "mouth_photo": frac(centre_px(lm_px[[i for i in MOUTH_INNER if lm_valid[i]]])),
            "mouth_render": frac(centre_px(uv_of(X[np.asarray(loops["mouth"])]))),
            "forehead_to_chin_px": float(h)}
    oval = [i for i in mp.FACE_OVAL if lm_valid[i]]
    sd = distance_transform_edt(~mask) - distance_transform_edt(mask)          # + outside, - inside
    pts = np.round(lm_px[oval]).astype(int)
    inb = (pts[:, 0] >= 0) & (pts[:, 0] < mask.shape[1]) & (pts[:, 1] >= 0) & (pts[:, 1] < mask.shape[0])
    s = sd[pts[inb, 1], pts[inb, 0]]
    out["silhouette"] = {"oval_points_inside_render_frac": float((s <= 0).mean()),
                         "oval_signed_distance_median_mm": float(np.median(s) * mm_per_px),
                         "oval_signed_distance_p90_mm": float(np.percentile(s, 90) * mm_per_px)}
    return out


def upright(img):
    """The raw sensor-landscape photo turned 90 deg clockwise, so the face stands up."""
    return np.rot90(img, k=-1)


def run(capture_arg, view_name="front", scale=0.5):
    folder = cap.resolve_capture(capture_arg)
    cid = cap.capture_id(folder)
    manifest = cap.read_manifest(folder) or {}
    views = cap.load_capture(folder)
    view = views[view_name]
    lab, F = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    from pipeline import fit_subject as fs
    if manifest.get("labels") == "swapped":
        fs.relabel(views)
    sub = Path(config.template_export_dir()) / "subjects" / cid / "skin_fit_output.npz"
    with np.load(sub) as z:
        X = z["vertices"].astype(np.float64)
        F = z["faces"].astype(np.int64)
    with cio.RunDir(cid, "reproject", "tools/reproject.py") as run_:
        m = view.meta
        photo_path = folder / (view.prefix + "rgb.jpg")
        photo = Image.open(photo_path).convert("RGB")
        W0, H0 = photo.size
        W, H = int(round(W0 * scale)), int(round(H0 * scale))
        photo_s = np.asarray(photo.resize((W, H), Image.LANCZOS))
        al = rigid.align(lab, fixture, cap.to_template(view.landmarks), view.valid)
        K_full = photo_K(m, W0)
        cam_full = camera_from_alignment(al["R"], al["t"], K_full, W0, H0)
        cam = camera_from_alignment(al["R"], al["t"], photo_K(m, W), W, H)
        # the landmarks' own pixels: X/Z, Y/Z of the camera-frame landmarks (exact whatever depth they carry)
        lm_cam = view.landmarks
        lm_valid = np.isfinite(lm_cam).all(axis=1)
        lm_px = np.full((478, 2), np.nan)
        lm_px[lm_valid] = np.stack([cam.K[0, 0] * lm_cam[lm_valid, 0] / lm_cam[lm_valid, 2] + cam.K[0, 2],
                                    cam.K[1, 1] * lm_cam[lm_valid, 1] / lm_cam[lm_valid, 2] + cam.K[1, 2]], axis=1)
        # sanity: the fit-frame landmarks (which the skin was fitted to) project onto the same pixels
        lm_fit = rigid.to_fit_frame(cap.to_template(lm_cam[lm_valid]), al["R"], al["t"])
        back = project(cam, lm_fit)
        run_.metrics["camera_check_max_px"] = float(np.abs(back - lm_px[lm_valid]).max())
        Xc = cam.to_cam(X)
        z0 = float(np.median(cam.to_cam(X[np.asarray(fx.skin_regions(lab, F)[2]["loops"]["mouth"])])[:, 2]))
        mm_per_px = z0 / cam.K[0, 0]
        regions = fx.skin_regions(lab, F)
        loops = regions[2]["loops"]
        rgb_p, mask_p, _d = render(X, F, cam)
        v_ortho = orthographic_vertices(Xc, z0)
        rgb_o, mask_o, _d2 = render(X, F, cam, v_cam=v_ortho)
        dist = Distortion(m)
        # distortion: shift (full-resolution pixels) of the fit's projected points over the whole face
        uv_full = project(cam_full, X[np.unique(F)])
        face = np.isfinite(uv_full).all(axis=1) & (uv_full[:, 0] > 0) & (uv_full[:, 0] < W0) & (uv_full[:, 1] > 0) & (uv_full[:, 1] < H0)
        sh = dist.shift_px(uv_full[face])
        key_uv = lm_px[[i for i in (1, 13, 152, 10, 234, 454) if lm_valid[i]]] / scale
        sh_key = dist.shift_px(key_uv)
        run_.metrics["lens_distortion"] = {
            "table_entries": int(len(dist.lookup)), "magnification_range": [float(dist.lookup.min()), float(dist.lookup.max())],
            "face_max_shift_px_full_res": float(sh.max()), "face_p95_shift_px_full_res": float(np.percentile(sh, 95)),
            "key_landmarks_shift_px_full_res": {str(i): float(v) for i, v in zip([1, 13, 152, 10, 234, 454], sh_key)},
            "face_max_shift_mm": float(sh.max() * z0 / K_full[0, 0]),
            "direction_note": "ideal -> distorted via lens_distortion_lookup (Apple's radial model); magnitude is what matters here"}
        persp = measure(X, fixture, loops, lm_px, lm_valid, mask_p, lambda P: project(cam, P), mm_per_px)
        ortho = measure(X, fixture, loops, lm_px, lm_valid, mask_o, lambda P: project_ortho(cam, P, z0), mm_per_px)
        run_.metrics.update({"capture": cid, "view": view_name, "photo_px": [W0, H0], "render_scale": scale,
                             "face_distance_mm": z0, "mm_per_photo_px_at_face": mm_per_px,
                             "perspective": persp, "orthographic": ortho})
        views_dir = run_.path / "views"
        # crop around the face oval
        ov = lm_px[[i for i in mp.FACE_OVAL if lm_valid[i]]]
        lo, hi = ov.min(axis=0), ov.max(axis=0)
        pad = 0.18 * (hi - lo)
        x0, y0 = np.maximum(lo - pad, 0).astype(int)
        x1, y1 = np.minimum(hi + pad, [W, H]).astype(int)

        def crop(a):
            return upright(a[y0:y1, x0:x1])

        def blend(rgb, mask):
            out = photo_s.astype(np.float64)
            out[mask] = 0.5 * out[mask] + 0.5 * rgb[mask]
            edge = outline(mask)
            out[edge] = (255, 40, 40)
            return np.clip(out, 0, 255).astype(np.uint8)

        def opaque(rgb, mask):
            out = photo_s.copy()
            out[mask] = rgb[mask]
            return out

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 7.2))
        panels = (("Photo", photo_s.copy(), None), ("Perspective render, capture camera", blend(rgb_p, mask_p), "p"),
                  ("Orthographic render, same geometry", blend(rgb_o, mask_o), "o"))
        for ax, (title, img, kind) in zip(axes, panels):
            ax.imshow(crop(img))
            ax.axis("off")
            ax.set_title(title, fontsize=11)
            if kind:
                ax.text(0.01, 0.01, "red: render silhouette; blue: photo's face-oval landmarks", transform=ax.transAxes,
                        fontsize=8, color="#222", va="bottom")
            oval = lm_px[[i for i in mp.FACE_OVAL if lm_valid[i]]] - [x0, y0]
            h_crop = y1 - y0
            if kind:                                                      # upright: (x, y) -> (h_crop - y, x)
                ax.scatter(h_crop - oval[:, 1], oval[:, 0], s=10, c="#2a6fdb")
        fig.tight_layout()
        fig.savefig(views_dir / "overlay.png", dpi=90)
        plt.close(fig)
        Image.fromarray(crop(photo_s)).save(views_dir / "photo.png")
        for tag, rgb, mask in (("perspective", rgb_p, mask_p), ("orthographic", rgb_o, mask_o)):
            Image.fromarray(crop(opaque(rgb, mask))).save(views_dir / ("render_on_photo_{0}.png".format(tag)))
            blink.blink(views_dir / "photo.png", views_dir / ("render_on_photo_{0}.png".format(tag)),
                        views_dir / ("blink_{0}.gif".format(tag)), ms=800, labels=("photo", tag))
        print("camera check: fit-frame landmarks reproject within {0:.3f} px".format(run_.metrics["camera_check_max_px"]))
        ld = run_.metrics["lens_distortion"]
        print("lens distortion: face shifts at most {0:.1f} px (p95 {1:.1f}) of {2} at full resolution = {3:.2f} mm at the face".format(
            ld["face_max_shift_px_full_res"], ld["face_p95_shift_px_full_res"], W0, ld["face_max_shift_mm"]))
        for label, d in (("perspective", persp), ("orthographic", ortho)):
            f = d["fractions"]
            print("{0:<13} mouth opening at {1:.3f} of forehead->chin in the photo, render {2:.3f}; nose tip {3:.3f} vs {4:.3f}".format(
                label, f["mouth_photo"], f["mouth_render"], f["nose_tip_photo"], f["nose_tip_render"]))
            print("   openings (render minus photo, mm): " + ", ".join(
                "{0} {1:+.1f},{2:+.1f}".format(k, v["dx_px"] * mm_per_px, v["dy_px"] * mm_per_px) for k, v in d["openings"].items()))
            print("   silhouette: {0:.0%} of the photo's face-oval points inside the render, median signed distance {1:+.1f} mm".format(
                d["silhouette"]["oval_points_inside_render_frac"], d["silhouette"]["oval_signed_distance_median_mm"]))
        print("pictures:", views_dir)
        return run_.metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture")
    ap.add_argument("--view", default="front")
    ap.add_argument("--scale", type=float, default=0.5, help="render at this fraction of the photo's size")
    args = ap.parse_args(argv)
    run(args.capture, args.view, args.scale)


if __name__ == "__main__":
    main()
