"""The fitted skin with the capture's photos painted on it. (mayapy or any Python with numpy, scipy, matplotlib, Pillow)

    $MP tools/textured_render.py <capture id> [--fit SUBJECT_FOLDER] [--views front,left,right]

What it does: every output pixel of a free-camera render is a point on the fitted skin. That point is projected into each
capture photo (front, left, right), whose camera is a rigid fit of the fitted skin's landmark vertices to that view's
MediaPipe landmarks (camera frame, mm). A photo counts where the point is visible from it (not behind the fitted skin in
that view's z-buffer, 3 mm tolerance), inside the face oval (so hair, hoodie and background never paint the face), and
facing the camera: weight cos^2 of the angle, zero below cos 0.2, feathered over 40 px at the oval's edge. Views are
averaged by weight; skin no photo reached takes the average skin colour of the ones that did, blended in as the weight
falls. Photos are sampled at half resolution.

What it is not: a texture map. The lab skin's UVs are not exported (CLAUDE.md), so this is screen-space projection from
three photos, drawn straight onto the mesh. The photos carry the capture's own lighting (shading, a specular forehead, a
shadow under the nose), and that lighting is baked into the colour: it is right for the capture's light and wrong under any
other. Eyes and mouth are holes in the skin mesh and show the background. Skin beyond the photos' reach (the unseen, tethered
skin, see the coverage map) is a flat average colour, not a measurement.

Writes runs/<id>/textured_render/<run>/: views/sheet.png (five angles), views/<angle>.png, metrics.json (camera fit
residuals per photo, share of skin vertices a photo reached).
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                               # noqa: E402
from PIL import Image, ImageDraw, ImageFont                      # noqa: E402
from scipy.ndimage import distance_transform_edt, minimum_filter  # noqa: E402

import config                                                    # noqa: E402
from core import io as cio                                       # noqa: E402
from flame.raster import Camera, vertex_normals, zbuffer         # noqa: E402
from flame.texture import _rigid                                 # noqa: E402
from pipeline import canonical as mp                             # noqa: E402
from pipeline import capture as cap                              # noqa: E402
from pipeline import fixture as fx                               # noqa: E402

PHOTO_SCALE = 0.5          # photos are sampled at this fraction of full size
DEPTH_TOL_MM = 3.0
MIN_COS = 0.2
FEATHER_PX = 40.0
MIN_WSUM = 0.15
OUT_W, OUT_H = 900, 1200
FOCAL_PX, DISTANCE_MM = 1900.0, 550.0
ANGLES = [(-75, "subject's left 75"), (-35, "subject's left 35"), (0, "front"), (35, "subject's right 35"), (75, "subject's right 75")]
BACKGROUND = np.array([46, 48, 52], dtype=np.float64)


def lookat(pos, target):
    """Camera (x right, y down, z forward) at `pos` looking at `target`, world Y up."""
    z = target - pos
    z = z / np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 1.0, 0.0]))
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ pos


def fit_view_camera(X, vert, view, width, height, run_metrics, name):
    """Rigid camera: the fitted skin's landmark vertices onto this view's camera-frame landmarks, trimmed twice."""
    lm = np.asarray(view.landmarks, dtype=np.float64)
    ok = np.asarray(view.valid, dtype=bool) & np.isfinite(lm).all(axis=1) & (vert >= 0)
    idx = np.nonzero(ok)[0]
    src, dst = X[vert[idx]], lm[idx]
    keep = np.ones(len(idx), dtype=bool)
    for _ in range(3):
        R, t = _rigid(src[keep], dst[keep])
        res = np.linalg.norm(src @ R.T + t - dst, axis=1)
        keep = res <= np.percentile(res[keep], 85)
    R, t = _rigid(src[keep], dst[keep])
    res = np.linalg.norm(src @ R.T + t - dst, axis=1)
    run_metrics[name + "_camera_fit_mm"] = {"landmarks_used": int(keep.sum()), "of": int(len(idx)),
                                              "median": float(np.median(res[keep])), "p90": float(np.percentile(res[keep], 90))}
    m = view.meta
    s = float(width) / float(m["intrinsics_ref_width"])
    K = np.array([[m["fx"] * s, 0, m["cx"] * s], [0, m["fy"] * s, m["cy"] * s], [0, 0, 1.0]])
    return Camera(K=K, R=R, t=t, width=int(width), height=int(height)), lm


class Source(object):
    """One photo with its camera, visibility z-buffer and face-oval feather, for sampling colour at fit-frame points."""

    def __init__(self, name, view, folder, X, F, vert, metrics):
        img = Image.open(folder / (view.prefix + "rgb.jpg")).convert("RGB")
        W0, H0 = img.size
        W, H = int(round(W0 * PHOTO_SCALE)), int(round(H0 * PHOTO_SCALE))
        self.name = name
        self.img = np.asarray(img.resize((W, H), Image.LANCZOS)).astype(np.float32)
        self.cam, lm = fit_view_camera(X, vert, view, W, H, metrics, name)
        self.centre = -self.cam.R.T @ self.cam.t                   # camera position in the fit frame
        depth, _fid, _b = zbuffer(X, F, self.cam)
        self.depth = minimum_filter(depth, size=3)
        # face oval in photo pixels, from the view's own landmarks (x/z, y/z: exact whatever depth they carry)
        ok = np.isfinite(lm).all(axis=1)
        poly = [(self.cam.K[0, 0] * lm[i, 0] / lm[i, 2] + self.cam.K[0, 2], self.cam.K[1, 1] * lm[i, 1] / lm[i, 2] + self.cam.K[1, 2])
                for i in mp.FACE_OVAL if ok[i]]
        mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mask).polygon(poly, fill=255)
        self.feather = np.clip(distance_transform_edt(np.asarray(mask) > 0) / FEATHER_PX, 0, 1)

    def sample(self, P, N):
        """-> (weight (n,), colour (n,3)) for fit-frame points and unit normals."""
        uv, z = self.cam.project(P)
        H, W = self.img.shape[:2]
        inside = np.isfinite(uv).all(axis=1) & (z > 1) & (uv[:, 0] >= 0) & (uv[:, 0] <= W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= H - 1)
        w = np.zeros(len(P))
        col = np.zeros((len(P), 3))
        i = np.nonzero(inside)[0]
        if not len(i):
            return w, col
        xi = np.clip(np.round(uv[i, 0]).astype(int), 0, W - 1)
        yi = np.clip(np.round(uv[i, 1]).astype(int), 0, H - 1)
        d = self.depth[yi, xi]
        vis = ~np.isfinite(d) | (z[i] <= d + DEPTH_TOL_MM)
        to_cam = self.centre - P[i]
        cos = np.einsum("ij,ij->i", N[i], to_cam) / (np.linalg.norm(to_cam, axis=1) + 1e-12)
        wt = np.where(cos > MIN_COS, cos ** 2, 0.0) * self.feather[yi, xi] * vis
        x, y = uv[i, 0], uv[i, 1]
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
        fx_, fy_ = (x - x0)[:, None], (y - y0)[:, None]
        t = self.img
        c = (t[y0, x0] * (1 - fx_) * (1 - fy_) + t[y0, x1] * fx_ * (1 - fy_) + t[y1, x0] * (1 - fx_) * fy_ + t[y1, x1] * fx_ * fy_)
        w[i], col[i] = wt, c
        return w, col


def blend(sources, P, N, fill=None):
    """Weighted mean colour over the sources; where the summed weight is low, blend toward `fill`.
    -> (colour (n,3), summed weight (n,))"""
    wsum = np.zeros(len(P))
    acc = np.zeros((len(P), 3))
    for s in sources:
        w, c = s.sample(P, N)
        wsum += w
        acc += w[:, None] * c
    col = acc / np.maximum(wsum, 1e-9)[:, None]
    if fill is not None:
        a = np.clip(wsum / MIN_WSUM, 0, 1)[:, None]
        col = a * col + (1 - a) * fill
    return col, wsum


def render_angle(sources, X, F, VN, fill, yaw_deg, target):
    th = np.deg2rad(yaw_deg)
    pos = target + DISTANCE_MM * np.array([np.sin(th), 0.0, -np.cos(th)])
    R, t = lookat(pos, target)
    cam = Camera(K=np.array([[FOCAL_PX, 0, OUT_W / 2.0], [0, FOCAL_PX, OUT_H / 2.0], [0, 0, 1.0]]), R=R, t=t, width=OUT_W, height=OUT_H)
    depth, fid, bary = zbuffer(X, F, cam)
    mask = fid >= 0
    P = np.einsum("nk,nkj->nj", bary[mask], X[F[fid[mask]]])
    N = np.einsum("nk,nkj->nj", bary[mask], VN[F[fid[mask]]])
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    col, _w = blend(sources, P, N, fill)
    view_dir = pos - P
    view_dir /= np.linalg.norm(view_dir, axis=1, keepdims=True)
    shade = 0.78 + 0.22 * np.clip(np.einsum("ij,ij->i", N, view_dir), 0, 1)      # a hint of form; the photos hold the light
    img = np.tile(BACKGROUND, (OUT_H, OUT_W, 1))
    img[mask] = col * shade[:, None]
    return np.clip(img, 0, 255).astype(np.uint8)


def label(img, text):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("arial.ttf", 30)
    except OSError:
        font = ImageFont.load_default()
    d.text((18, 14), text, fill=(235, 235, 235), font=font)
    return np.asarray(im)


def run(capture_arg, fit_name=None, view_names=("front", "left", "right")):
    folder = cap.resolve_capture(capture_arg)
    cid = cap.capture_id(folder)
    manifest = cap.read_manifest(folder) or {}
    views = cap.load_capture(folder)
    if manifest.get("labels") == "swapped":
        from pipeline import fit_subject as fs
        fs.relabel(views)
    subjects = Path(config.template_export_dir()) / "subjects"
    name = fit_name or (cid + "_k16t40" if (subjects / (cid + "_k16t40")).exists() else cid)
    with np.load(subjects / name / "skin_fit_output.npz") as z:
        X = z["vertices"].astype(np.float64)
        F = z["faces"].astype(np.int64)
    fixture = fx.load_fixture()
    vert = np.array([v if v is not None else -1 for v in fixture["vertex"]], dtype=np.int64)
    with cio.RunDir(cid, "textured_render", "tools/textured_render.py") as run_:
        run_.metrics.update({"capture": cid, "fit": name})
        sources = [Source(n, views[n], folder, X, F, vert, run_.metrics) for n in view_names if n in views]
        VN = vertex_normals(X, F)
        if VN[vert[1]] @ np.array([0.0, 0.0, -1.0]) < 0:             # winding sets the side: the nose must face -Z
            VN = -VN
        # share of skin vertices a photo reached, and the colour of the skin that none did
        col_v, wsum_v = blend(sources, X, VN)
        reached = wsum_v >= MIN_WSUM
        run_.metrics["vertices_reached_by_a_photo"] = float(reached.mean())
        for s in sources:
            w, _c = s.sample(X, VN)
            run_.metrics[s.name + "_vertices_reached"] = float((w >= MIN_WSUM).mean())
        fill = np.median(col_v[reached], axis=0)
        run_.metrics["fill_rgb"] = [float(v) for v in fill]
        target = np.median(X, axis=0)
        tiles = []
        for yaw, text in ANGLES:
            img = label(render_angle(sources, X, F, VN, fill, yaw, target), text)
            Image.fromarray(img).save(run_.path / "views" / (text.replace("'", "").replace(" ", "_") + ".png"))
            tiles.append(img)
        Image.fromarray(np.concatenate(tiles, axis=1)).resize((OUT_W * 5 // 2, OUT_H // 2), Image.LANCZOS).save(run_.path / "views" / "sheet.png")
        print("wrote", run_.path / "views")
        return run_.path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture")
    ap.add_argument("--fit", default=None, help="folder name under template_export/subjects (default <id>_k16t40, else <id>)")
    ap.add_argument("--views", default="front,left,right")
    args = ap.parse_args(argv)
    run(args.capture, args.fit, tuple(args.views.split(",")))


if __name__ == "__main__":
    main()
