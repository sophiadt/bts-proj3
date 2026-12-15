"""Pictures of a fitted subject: before/after, scan match, inside, animation.

Also the phone's photos (front, left, right) above the fitted skin turned
to about the same angles (photo_compare.png), when the capture is on disk.

Reads template_export/subjects/<id>/ (written by pipeline/fit_subject.py, and
anim_*.npz by rig/sim_check.py and rig/ui_smoke_test.py) and writes PNGs and
GIFs to template_export/subjects/<id>/views/. Matplotlib painter's-algorithm
shading, no Maya needed.

    mayapy tools/render_fit.py capture_01
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                        # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.lines import Line2D                    # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config                                          # noqa: E402
from core import geometry as geo                       # noqa: E402
from pipeline import fixture as fx                     # noqa: E402

BG = "#f7f8f9"
SKIN_RGB = np.array([0.80, 0.66, 0.58])
COLOUR = {"bone": "#8a8170", "tissue": "#b03a3a", "cloth": "#c98b62"}


def project(P, view, distance_mm=None):
    """Image coordinates and depth of fit-frame points. Orthographic by default. With distance_mm a
    pinhole camera sits that far in front of the mesh's nearest point (the phone was ~350 mm from the
    face), centred on the mesh, with image units kept in mm at that distance: close-range perspective
    narrows and lengthens the face compared with an orthographic view of the same geometry."""
    if view == "front":       # viewer at -Z: the subject's right (+X) on the viewer's left
        xy, depth = np.c_[-P[:, 0], P[:, 1]], P[:, 2]
        if distance_mm:
            d = P[:, 2] - (P[:, 2].min() - distance_mm)
    else:                      # from the subject's right side, face to the right
        xy, depth = np.c_[-P[:, 2], P[:, 1]], -P[:, 0]
        if distance_mm:
            d = (P[:, 0].max() + distance_mm) - P[:, 0]
    if distance_mm:
        c = (xy.max(axis=0) + xy.min(axis=0)) / 2
        xy = c + (xy - c) * (distance_mm / d)[:, None]
    return xy, depth


def raster_screen(xy, depth, F, width, height, lo, hi):
    """Z-buffer a projected mesh on a (height, width) grid covering the image box lo..hi (image units, y up,
    row 0 at the bottom). -> (face id (H,W), -1 where empty; barycentric weights (H,W,3)). Nearer = smaller depth.
    Screen-space barycentrics: the points are already perspective-projected, so attribute interpolation is correct
    to well under a pixel at these triangle sizes."""
    sx = (width - 1) / max(hi[0] - lo[0], 1e-9)
    sy = (height - 1) / max(hi[1] - lo[1], 1e-9)
    px = (xy[:, 0] - lo[0]) * sx
    py = (xy[:, 1] - lo[1]) * sy
    zbuf = np.full((height, width), np.inf)
    fid = np.full((height, width), -1, dtype=np.int64)
    bary = np.zeros((height, width, 3))
    F = np.asarray(F)
    tx, ty, tz = px[F], py[F], depth[F]
    x0 = np.maximum(np.floor(tx.min(axis=1)).astype(int), 0)
    x1 = np.minimum(np.ceil(tx.max(axis=1)).astype(int), width - 1)
    y0 = np.maximum(np.floor(ty.min(axis=1)).astype(int), 0)
    y1 = np.minimum(np.ceil(ty.max(axis=1)).astype(int), height - 1)
    for f in np.flatnonzero((x1 >= x0) & (y1 >= y0)):
        xs, ys = np.meshgrid(np.arange(x0[f], x1[f] + 1), np.arange(y0[f], y1[f] + 1))
        ax_, ay_ = tx[f, 0], ty[f, 0]
        bx_, by_ = tx[f, 1], ty[f, 1]
        cx_, cy_ = tx[f, 2], ty[f, 2]
        den = (by_ - cy_) * (ax_ - cx_) + (cx_ - bx_) * (ay_ - cy_)
        if abs(den) < 1e-12:
            continue
        w0 = ((by_ - cy_) * (xs - cx_) + (cx_ - bx_) * (ys - cy_)) / den
        w1 = ((cy_ - ay_) * (xs - cx_) + (ax_ - cx_) * (ys - cy_)) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue
        z = w0 * tz[f, 0] + w1 * tz[f, 1] + w2 * tz[f, 2]
        yy, xx = ys[inside], xs[inside]
        win = z[inside] < zbuf[yy, xx]
        yy, xx = yy[win], xx[win]
        zbuf[yy, xx] = z[inside][win]
        fid[yy, xx] = f
        bary[yy, xx] = np.stack([w0[inside][win], w1[inside][win], w2[inside][win]], axis=1)
    return fid, bary


SMOOTH_PX = 760            # pixels along the longer side of a smooth render


def draw(ax, P, F, view, rgb=SKIN_RGB, values=None, vmax=None, cmap="viridis", distance_mm=None, smooth=True, light=None):
    """Shaded mesh on `ax`. smooth=True (default) rasterises with a z-buffer and interpolates per-vertex normals
    (and, for `values`, per-vertex values) across each triangle, as a DCC viewport shows a mesh. smooth=False is the
    old per-triangle flat shading: every triangle by its own normal, which adds ~0.9 grey levels of visible mesh
    texture that is not geometry (tools/shading_check.py), kept so older pictures regenerate."""
    xy, depth = project(P, view, distance_mm)
    if light is None:
        light = np.array([-0.3, 0.4, -1.0]) if view == "front" else np.array([1.0, 0.4, -0.3])
    light = np.asarray(light, dtype=np.float64)
    light = light / np.linalg.norm(light)
    if not smooth:
        return _draw_flat(ax, P, F, xy, depth, light, rgb, values, vmax, cmap)
    F = np.asarray(F)
    lo, hi = xy.min(axis=0) - 5.0, xy.max(axis=0) + 5.0
    ext = hi - lo
    scale = SMOOTH_PX / ext.max()
    W, H = int(round(ext[0] * scale)) + 1, int(round(ext[1] * scale)) + 1
    fid, bary = raster_screen(xy, depth, F, W, H, lo, hi)
    hit = fid >= 0
    vn = geo.vertex_normals(P, F)
    n = np.einsum("nk,nkj->nj", bary[hit], vn[F[fid[hit]]])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    shade = 0.35 + 0.65 * np.abs(n @ light)
    if values is not None:
        v = np.einsum("nk,nk->n", bary[hit], np.asarray(values, dtype=np.float64)[F[fid[hit]]])
        base = plt.get_cmap(cmap)(np.clip(v / max(vmax, 1e-9), 0, 1))[:, :3]
    else:
        base = np.tile(rgb, (int(hit.sum()), 1))
    img = np.ones((H, W, 4))
    img[..., 3] = 0.0
    img[hit, :3] = np.clip(base * shade[:, None], 0, 1)
    img[hit, 3] = 1.0
    ax.imshow(img, extent=(lo[0], hi[0], lo[1], hi[1]), origin="lower", interpolation="nearest", zorder=1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(lo[0] + 0.0, hi[0])
    ax.set_ylim(lo[1], hi[1])


def _draw_flat(ax, P, F, xy, depth, light, rgb, values, vmax, cmap):
    n = geo.face_normals(P, F)
    shade = 0.35 + 0.65 * np.abs(n @ light)
    order = np.argsort(-depth[F].mean(axis=1))
    if values is not None:
        base = plt.get_cmap(cmap)(np.clip(values[F].mean(axis=1) / max(vmax, 1e-9), 0, 1))[:, :3]
    else:
        base = np.tile(rgb, (len(F), 1))
    cols = np.clip(base * shade[:, None], 0, 1)
    ax.add_collection(PolyCollection(xy[F[order]], facecolors=cols[order], edgecolors="none", antialiased=False))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(xy[:, 0].min() - 5, xy[:, 0].max() + 5)
    ax.set_ylim(xy[:, 1].min() - 5, xy[:, 1].max() + 5)


def draw_parts(ax, parts, view):
    """Several meshes depth-sorted together, so whatever sits in front shows."""
    polys, cols, depths = [], [], []
    light = np.array([-0.3, 0.4, -1.0]) if view == "front" else np.array([1.0, 0.4, -0.3])
    light = light / np.linalg.norm(light)
    for P, F, rgb in parts:
        xy, depth = project(P, view)
        shade = 0.35 + 0.65 * np.abs(geo.face_normals(P, F) @ light)
        polys.append(xy[F]); depths.append(depth[F].mean(axis=1))
        cols.append(np.clip(np.tile(rgb, (len(F), 1)) * shade[:, None], 0, 1))
    polys, cols, depths = np.concatenate(polys), np.concatenate(cols), np.concatenate(depths)
    order = np.argsort(-depths)
    ax.add_collection(PolyCollection(polys[order], facecolors=cols[order], edgecolors="none", antialiased=False))
    allxy = polys.reshape(-1, 2)
    ax.set_xlim(allxy[:, 0].min() - 5, allxy[:, 0].max() + 5); ax.set_ylim(allxy[:, 1].min() - 5, allxy[:, 1].max() + 5)
    ax.set_aspect("equal"); ax.axis("off")


def share_limits(axes):
    lo_x = min(a.get_xlim()[0] for a in axes); hi_x = max(a.get_xlim()[1] for a in axes)
    lo_y = min(a.get_ylim()[0] for a in axes); hi_y = max(a.get_ylim()[1] for a in axes)
    for a in axes:
        a.set_xlim(lo_x, hi_x); a.set_ylim(lo_y, hi_y)


def section(P, F, x0=0.0):
    d = P[:, 0] - x0
    segs = []
    for a, b, c in F:
        pts = []
        for i, j in ((a, b), (b, c), (c, a)):
            if (d[i] < 0) != (d[j] < 0):
                q = P[i] + d[i] / (d[i] - d[j]) * (P[j] - P[i])
                pts.append((-q[2], q[1]))
        if len(pts) == 2:
            segs.append(pts)
    return segs


def render(subject, out=None):
    tpl = config.template_export_dir()
    sub = tpl / "subjects" / subject
    out = Path(out) if out else sub / "views"
    out.mkdir(parents=True, exist_ok=True)
    rep = json.load(open(sub / "report.json"))["metrics"]
    s = rep["scale"]
    _V, F, _ = fx.load_skin()
    # The head the fit started from (the human base head, or the lab head), at subject scale.
    from pipeline import fit_subject as fs
    start_name = rep.get("start_head", "lab head")
    start_bodies = (fs.load_base_bodies(start_name) if start_name != "lab head" else fs.load_template_bodies())[0]
    V = start_bodies[fx.SKIN]["out"]
    fit = np.load(sub / "skin_fit_output.npz")
    X, cloud = fit["vertices"], fit["cloud"]
    written = []

    # 1. before / scan / after, front and side, true size
    fig, axes = plt.subplots(2, 3, figsize=(15, 11), facecolor=BG)
    for row, view in enumerate(["front", "side"]):
        draw(axes[row, 0], V, F, view)
        xy, depth = project(cloud, view)
        order = np.argsort(-depth)
        axes[row, 1].scatter(xy[order, 0], xy[order, 1], s=0.6, c=-depth[order], cmap="Blues")
        axes[row, 1].set_aspect("equal"); axes[row, 1].axis("off")
        draw(axes[row, 2], X, F, view)
        share_limits(axes[row])
    for col, t in enumerate(["Start head ({0}), original size".format(start_name), "Phone scan (face only)",
                             "Lab skin fitted ({0:.1f}% size)".format(100 * s)]):
        axes[0, col].set_title(t, fontsize=13)
    plt.tight_layout(); plt.savefig(out / "fit_compare.png", dpi=80, facecolor=BG); plt.close()
    written.append("fit_compare.png")

    # 2. scan on skin, reshaping, folds
    fig, axes = plt.subplots(1, 3, figsize=(16, 7), facecolor=BG)
    draw(axes[0], X, F, "side")
    xy, _ = project(cloud[::3], "side")
    axes[0].scatter(xy[:, 0], xy[:, 1], s=0.4, c="#1f5fa8", alpha=0.6)
    axes[0].set_title("Fitted skin (side), scan points in blue", fontsize=12)
    d = np.linalg.norm(X - s * V, axis=1)
    vm = float(np.percentile(d, 99))
    draw(axes[1], X, F, "front", values=d, vmax=vm)
    axes[1].set_title("Reshaping after the uniform scale (0 to {0:.0f} mm)".format(vm), fontsize=12)
    fl = geo.flipped_faces(s * V, X, F, min_area_ratio=0.05)
    draw(axes[2], X, F, "front")
    xy, _ = project(X[F[fl]].mean(axis=1), "front")
    axes[2].scatter(xy[:, 0], xy[:, 1], s=3, c="#c0392b")
    axes[2].set_title("Folded triangles in red ({0:,} of {1:,})".format(int(fl.sum()), len(F)), fontsize=12)
    plt.tight_layout(); plt.savefig(out / "fit_detail.png", dpi=80, facecolor=BG); plt.close()
    written.append("fit_detail.png")

    # 3. inside the head: midline cut, before dashed, after solid
    man = json.load(open(tpl / "manifest.json"))["bodies"]
    fig, ax = plt.subplots(figsize=(10, 10), facecolor=BG)
    for key, info in man.items():
        if key.startswith("jack01") or key == "skin_cloth" or not (sub / (key + ".npz")).exists():
            continue
        zb = np.load(tpl / (key + ".npz"))
        Fb = zb["faces"].reshape(-1, 3)
        before = s * (start_bodies[key]["out"] if key == fx.SKIN else start_bodies[key]["rest"])
        after = X if key == fx.SKIN else np.load(sub / (key + ".npz"))["rest_vertices"]
        lw = 2.2 if key == fx.SKIN else 1.4
        ax.add_collection(LineCollection(section(before, Fb), colors=COLOUR[info["role"]], linewidths=lw * 0.7,
                                         linestyles=(0, (3, 2)), alpha=0.55))
        ax.add_collection(LineCollection(section(after, Fb), colors=COLOUR[info["role"]], linewidths=lw))
    ax.set_aspect("equal"); ax.set_xlim(-170, 60); ax.set_ylim(-125, 120); ax.axis("off")
    ax.legend(handles=[Line2D([], [], color=COLOUR["cloth"], lw=2.2, label="skin"),
                       Line2D([], [], color=COLOUR["tissue"], lw=1.4, label="muscle and fat"),
                       Line2D([], [], color=COLOUR["bone"], lw=1.4, label="skull, jaw, teeth"),
                       Line2D([], [], color="#555", lw=1, ls=(0, (3, 2)), label="before fit (start head, scaled)"),
                       Line2D([], [], color="#555", lw=1.6, label="after fit")],
              loc="lower left", frameon=False, fontsize=11)
    plt.tight_layout(); plt.savefig(out / "inside.png", dpi=80, facecolor=BG); plt.close()
    written.append("inside.png")

    # 4. skin, eyeballs and teeth together, as Maya shows them: anything poking
    # through the skin (eyeballs, teeth) shows in front of it
    parts = [(X, F, SKIN_RGB)]
    for key, rgb in (("middleres_Eyes_l_simple", (0.93, 0.93, 0.9)), ("middleres_Eyes_r_simple", (0.93, 0.93, 0.9)),
                     ("middleres_TeethUp", (0.95, 0.92, 0.82)), ("middleres_TeethDown", (0.95, 0.92, 0.82))):
        if (sub / (key + ".npz")).exists():
            z = np.load(sub / (key + ".npz"))
            parts.append((z["rest_vertices"], z["faces"].reshape(-1, 3), np.array(rgb)))
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), facecolor=BG)
    for ax, view in zip(axes, ("front", "side")):
        draw_parts(ax, parts, view)
    axes[0].set_title("Skin, eyeballs and teeth together", fontsize=12)
    plt.tight_layout(); plt.savefig(out / "parts.png", dpi=80, facecolor=BG); plt.close()
    written.append("parts.png")

    # 5. animations (if simulated): the fitted skin, and how far it has moved
    for name, label in (("anim_fit", "Lab scene frames 0-50: the tissue settling (no speech)"),
                        ("anim_ui_fit", '"not even you" from the keyboard UI')):
        f = sub / (name + ".npz")
        if not f.exists():
            continue
        frames = np.load(f)["skin"]
        written += animate(frames, F, out / (name + ".gif"), out / (name + "_sheet.png"), label)

    # 6. the phone's photos above the fitted skin, from about the same angles
    cap = capture_folder(json.load(open(sub / "report.json")).get("capture"))
    if cap is not None and photo_compare(cap, X, F, out / "photo_compare.png"):
        written.append("photo_compare.png")
    return out, written


TURN_DEG = 35.0      # the guided capture asks for turns of roughly this much


def capture_folder(capture):
    """The capture's folder on this machine, from the report's capture path
    or id (the path is machine-specific, so it falls back to the id)."""
    if not capture:
        return None
    p = Path(capture)
    if p.is_dir():
        return p
    try:
        from pipeline.capture import resolve_capture
        d = Path(resolve_capture(p.name))
        return d if d.is_dir() else None
    except Exception:
        return None


def capture_photo(cap, view):
    """A capture's colour photo, upright, cropped to the face's middle."""
    from PIL import Image
    up = cap / "{0}_rgb_upright.jpg".format(view)
    raw = cap / "{0}_rgb.jpg".format(view)
    if up.exists():
        im = Image.open(up)
    elif raw.exists():
        im = Image.open(raw).rotate(-90, expand=True)     # sensor landscape -> upright
    else:
        return None
    w, h = im.size
    im = im.crop((int(0.22 * w), int(0.20 * h), int(0.78 * w), int(0.80 * h)))
    im.thumbnail((700, 700))
    return im


def yawed(P, deg):
    """P turned about the vertical axis through its centre (positive: the face
    turns toward the viewer's right)."""
    a = np.radians(deg)
    c = P.mean(axis=0)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return (P - c) @ R.T + c


def photo_compare(cap, X, F, path):
    """Photos (left_, front_, right_) above the fitted skin at about the same
    angles. -> True if written (needs at least the front photo)."""
    views = [v for v in ("left", "front", "right") if capture_photo(cap, v) is not None]
    if "front" not in views:
        return False
    yaw = {"left": TURN_DEG, "front": 0.0, "right": -TURN_DEG}
    titles = {"front": "Front photo", "left": "Turned photo (left_)", "right": "Turned photo (right_)"}
    fig, axes = plt.subplots(2, len(views), figsize=(4.5 * len(views), 10), facecolor=BG, squeeze=False)
    for col, view in enumerate(views):
        axes[0, col].imshow(capture_photo(cap, view)); axes[0, col].axis("off")
        axes[0, col].set_title(titles[view], fontsize=12)
        draw(axes[1, col], yawed(X, yaw[view]), F, "front")
    axes[1, views.index("front")].set_title("Fitted lab skin, same angles", fontsize=12)
    fig.suptitle(cap.name, fontsize=13)
    plt.tight_layout(); plt.savefig(path, dpi=70, facecolor=BG); plt.close()
    return True


def animate(frames, F, gif, sheet, label, step=2):
    from PIL import Image
    move = np.linalg.norm(frames - frames[:1], axis=2)
    vmax = max(float(np.percentile(move, 99.5)), 0.5)
    imgs = []
    idx = list(range(0, len(frames), step))
    for t in idx:
        fig, axes = plt.subplots(1, 2, figsize=(9, 5.4), facecolor=BG)
        draw(axes[0], frames[t], F, "front")
        draw(axes[1], frames[t], F, "front", values=move[t], vmax=vmax, cmap="magma")
        share_limits(axes)
        axes[0].set_title("frame {0}".format(t), fontsize=11)
        axes[1].set_title("moved from frame 0 (0 to {0:.1f} mm)".format(vmax), fontsize=11)
        fig.suptitle(label, fontsize=12)
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]))
        plt.close(fig)
    imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=int(1000 * step / 30), loop=0)
    picks = [imgs[i] for i in np.linspace(0, len(imgs) - 1, 6).astype(int)]
    w, h = picks[0].size
    sheet_img = Image.new("RGB", (w * 3, h * 2), BG)
    for k, im in enumerate(picks):
        sheet_img.paste(im, ((k % 3) * w, (k // 3) * h))
    sheet_img.save(sheet)
    return [gif.name, sheet.name]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subject")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out, written = render(args.subject, args.out)
    print("wrote", out, written)


if __name__ == "__main__":
    main()
