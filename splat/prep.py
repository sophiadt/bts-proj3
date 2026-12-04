"""A record capture (RAW on) -> a masked, posed image set for Gaussian splatting.

    python splat/prep.py <capture id> [--scale 0.5] [--out splat_data/<id>]

The phone stays still and the head turns, so the head is the "object" and the camera
moves around it: each frame's pose is the head's pose in that frame.
1. Head pose per frame: from the face landmarks (rigid fit on the stable ones: nose,
   brow, eye corners, cheekbones) where the tracker found the face, then refined by ICP
   of the frame's depth points onto a head model built up frame by frame; frames past
   the tracker's reach (ears, side of the head) start from the previous frame's pose.
   Then every frame is re-fitted against the head fused from the trusted frames (posed
   from landmarks, fitting tightly), so a stretch the chain slipped on comes back.
2. Mask per frame: depth pixels whose points lie in the head region (a ball around the
   head, cut below the chin), so the background, neck and shoulders (which don't turn
   with the head) are dropped. Dark hair returns little depth, so the head model's
   points are also splatted into each frame and the holes closed.
3. Frames with a puckered or open mouth are left out (the splat is one expression).
Writes <out>/images/*.png (RGBA, alpha = mask) and <out>/sparse/0/{cameras,images,
points3D}.txt (COLMAP text, metres, world = head frame, initial points = fused depth),
read as-is by the Inria gaussian-splatting and gsplat trainers. Lens distortion is
ignored (small near the image centre, where the head is).
"""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np                                               # noqa: E402
from scipy.spatial import cKDTree                                # noqa: E402

from pipeline import rigid                                       # noqa: E402

STABLE_LM = (1, 4, 5, 6, 8, 9, 10, 151, 195, 197, 33, 133, 362, 263, 107, 336,
             116, 345, 50, 280, 234, 454, 127, 356, 98, 327)
CHIN, MOUTH_R, MOUTH_L, LIP_UP, LIP_LO = 152, 61, 291, 13, 14
HEAD_RADIUS_MM = 150.0
CENTRE_BACK_MM = 75.0          # head centre behind the face landmarks' mean
CHIN_CUT_MM = 12.0             # keep down to this far below the chin
ICP_TRIM_MM = 5.0
VOXEL_MM = 1.5
EDGE_JUMP_MM = 25.0            # a 3x3 depth range above this is an edge (mixed head/wall readings)
MODEL_REACH_PX = 3             # how far past a frame's own depth outline the fused model may fill
JOIN_RMS_MM = 2.5              # a frame joins the head model only if it fits this well
MASK_ERODE_PX = 2              # trim the mask's edge (depth resolution) so no background rim stays
MAX_DEPTH_M = 1.0
TRUST_RMS_MM = 1.3             # frames posed from landmarks and fitting this well anchor the refine pass
TRUST_OVERLAP = 0.97


def unproject(depth, K):
    """depth (h,w) in metres -> (points (h,w,3) in mm, camera frame; valid (h,w))."""
    h, w = depth.shape
    ys, xs = np.mgrid[0:h, 0:w]
    z = np.asarray(depth, dtype=np.float64) * 1000.0
    ok = np.isfinite(z) & (z > 100.0) & (z < MAX_DEPTH_M * 1000.0)
    z = np.where(ok, z, 0.0)
    P = np.stack([(xs - K[0, 2]) * z / K[0, 0], (ys - K[1, 2]) * z / K[1, 1], z], axis=-1)
    return P, ok


def head_region(P, centre, radius=HEAD_RADIUS_MM, cut_y=None, down=(0.0, 1.0, 0.0)):
    """Points (head frame) within radius of centre and, with cut_y, not further than
    cut_y along the head's `down` direction (unit; the phone stores frames sideways, so
    this is not the camera's y)."""
    P = np.asarray(P, dtype=np.float64)
    keep = np.linalg.norm(P - centre, axis=1) < radius
    if cut_y is not None:
        keep &= P @ np.asarray(down, dtype=np.float64) <= cut_y
    return keep


def _to_head(P, R, t):
    return (np.asarray(P) - t) @ R                                 # inverse of P_cam = R P_head + t


def _voxel(P, size=VOXEL_MM):
    if not len(P):
        return P
    _, i = np.unique(np.floor(P / size).astype(np.int64), axis=0, return_index=True)
    return P[np.sort(i)]


def _normals(P, k=16):
    from pipeline import nonrigid
    return nonrigid.cloud_normals(P, k=k)


def _icp(src, tree, dst, R, t, iters=40, dst_n=None):
    """Refine head->camera pose (R, t) so src (camera frame) lands on dst (head frame),
    point-to-plane (dst_n: dst's normals) with trimming. -> (R, t, rms_mm, overlap)."""
    if dst_n is None:
        dst_n = _normals(dst)
    rms, frac = np.inf, 0.0
    for k in range(iters):
        cur = _to_head(src, R, t)
        d, j = tree.query(cur)
        thr = max(ICP_TRIM_MM, np.percentile(d, 60)) if k < 4 else ICP_TRIM_MM
        ok = d < thr
        if ok.sum() < 100:
            break
        p, q, n = cur[ok], dst[j[ok]], dst_n[j[ok]]
        A = np.hstack([np.cross(p, n), n])                          # r = (p-q).n + w.(p x n) + tau.n
        b = -((p - q) * n).sum(axis=1)
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        w, tau = x[:3], x[3:]
        th = np.linalg.norm(w)
        if th > 1e-12:
            kx = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]) / th
            dR = np.eye(3) + np.sin(th) * kx + (1 - np.cos(th)) * kx @ kx
        else:
            dR = np.eye(3)
        # head points move by p' = dR p + tau; fold into head->camera
        R, t = R @ dR.T, t - R @ dR.T @ tau
        rms, frac = float(np.sqrt(np.mean(d[ok] ** 2))), float(ok.mean())
        if th < 1e-5 and np.linalg.norm(tau) < 1e-3:
            break
    return R, t, rms, frac


def chain_icp(clouds, init, centre, radius=HEAD_RADIUS_MM, cut_y=None, down=(0.0, 1.0, 0.0)):
    """Poses (head -> camera) for every frame. clouds: per frame (n,3) camera-frame mm;
    init: per frame (R, t) or None (then the previous frame's pose). Frame 0's pose
    defines the head frame and seeds the model; each aligned frame then joins it.
    -> (poses, stats)."""
    R0, t0 = init[0]
    model = _voxel(_to_head(clouds[0], R0, t0))
    model = model[head_region(model, centre, radius, cut_y, down)]
    poses, stats = [(R0, t0)], [{"rms_mm": 0.0, "overlap": 1.0, "from": "reference"}]
    for k in range(1, len(clouds)):
        R, t = init[k] if init[k] is not None else poses[-1]
        src = clouds[k]
        near = head_region(_to_head(src, R, t), centre, radius * 1.15, cut_y, down)
        src = src[near]
        tree = cKDTree(model)
        R, t, rms, frac = _icp(src, tree, model, R, t, dst_n=_normals(model))
        poses.append((R, t))
        good = rms < JOIN_RMS_MM and frac > 0.4
        stats.append({"rms_mm": rms, "overlap": frac, "from": "landmarks" if init[k] is not None else "previous",
                      "joined_model": bool(good)})
        if good:
            P = _to_head(src, R, t)
            model = _voxel(np.vstack([model, P[head_region(P, centre, radius, cut_y, down)]]))
    return poses, stats


def refine_poses(clouds, poses, centre, radius=HEAD_RADIUS_MM, cut_y=None, down=(0.0, 1.0, 0.0), passes=2,
                 ref=0, use=None):
    """Re-fit every frame (except `ref`, which defines the head frame) against the head fused from
    the frames in `use` (default all), `passes` times. The chain only checks each frame against the
    frames before it, so a stretch it slipped on stays off; this checks it against the trusted head.
    -> (poses, stats)."""
    poses = list(poses)
    use = range(len(clouds)) if use is None else use
    stats = [{"rms_mm": 0.0, "overlap": 1.0}] * len(clouds)
    for _ in range(passes):
        parts = []
        for k in use:
            P = _voxel(_to_head(clouds[k], *poses[k]))
            parts.append(P[head_region(P, centre, radius, cut_y, down)])
        model = _voxel(np.vstack(parts))
        tree, normals = cKDTree(model), _normals(model)
        new, stats = list(poses), [{"rms_mm": 0.0, "overlap": 1.0}] * len(clouds)
        for k in range(len(clouds)):
            if k == ref:
                continue
            R, t = poses[k]
            src = clouds[k][head_region(_to_head(clouds[k], R, t), centre, radius * 1.15, cut_y, down)]
            R, t, rms, frac = _icp(src, tree, model, R, t, dst_n=normals)
            new[k] = (R, t)
            stats[k] = {"rms_mm": rms, "overlap": frac}
        poses = new
    return poses, stats


def depth_mask(depth, K, R, t, centre, radius=HEAD_RADIUS_MM, cut_y=None, down=(0.0, 1.0, 0.0)):
    """(h,w) bool: depth pixels whose point lies in the head region."""
    from scipy import ndimage
    P, ok = unproject(depth, K)
    z = np.where(ok, P[..., 2], np.nan)
    zmax = ndimage.maximum_filter(np.nan_to_num(z, nan=0.0), size=3)
    zmin = -ndimage.maximum_filter(-np.nan_to_num(z, nan=1e9), size=3)
    ok &= (zmax - zmin) < EDGE_JUMP_MM                              # no "flying pixels" between head and wall
    keep = np.zeros(ok.shape, dtype=bool)
    idx = np.nonzero(ok.ravel())[0]
    keep.ravel()[idx] = head_region(_to_head(P.reshape(-1, 3)[idx], R, t), centre, radius, cut_y, down)
    return keep


def model_mask(model, K, R, t, shape, depth=None, radius_px=2):
    """Pixels covered by the head model's projection (fills dark-hair depth holes),
    closed and with holes filled; where the frame has depth clearly behind the model
    (background seen past the head), not covered."""
    from scipy import ndimage
    h, w = shape
    Pc = model @ R.T + t
    z = Pc[:, 2]
    u = np.rint(K[0, 0] * Pc[:, 0] / z + K[0, 2]).astype(int)
    v = np.rint(K[1, 1] * Pc[:, 1] / z + K[1, 2]).astype(int)
    ok = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    m = np.zeros((h, w), dtype=bool)
    zbuf = np.full((h, w), np.inf)
    np.minimum.at(zbuf, (v[ok], u[ok]), z[ok])
    m[v[ok], u[ok]] = True
    m = ndimage.binary_dilation(m, iterations=radius_px)
    m = ndimage.binary_closing(m, iterations=3)
    m = ndimage.binary_fill_holes(m)
    if depth is not None:
        zb = ndimage.grey_erosion(np.where(np.isfinite(zbuf), zbuf, np.inf), size=7)
        dz = np.asarray(depth) * 1000.0
        behind = np.isfinite(dz) & (dz > 100) & np.isfinite(zb) & (dz > zb + 60.0)
        far = np.isfinite(dz) & (dz > 100) & ~np.isfinite(zb)
        m &= ~(behind | far)
    return m


def write_colmap(out, K, W, H, names, poses, pts, cols):
    """COLMAP text model. poses: (R, t) world -> camera, t in the points' units."""
    from scipy.spatial.transform import Rotation
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "cameras.txt").write_text("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n1 PINHOLE {0} {1} {2:.6f} {3:.6f} {4:.6f} {5:.6f}\n"
                                     .format(W, H, K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    lines = ["# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME", "# (empty 2D point lines)"]
    for i, (name, (R, t)) in enumerate(zip(names, poses), start=1):
        x, y, z, w = Rotation.from_matrix(R).as_quat()
        lines.append("{0} {1:.9f} {2:.9f} {3:.9f} {4:.9f} {5:.9f} {6:.9f} {7:.9f} 1 {8}".format(
            i, w, x, y, z, t[0], t[1], t[2], name))
        lines.append("")
    (out / "images.txt").write_text("\n".join(lines) + "\n")
    pl = ["# POINT3D_ID X Y Z R G B ERROR TRACK[]"]
    for i, (p, c) in enumerate(zip(pts, cols), start=1):
        pl.append("{0} {1:.6f} {2:.6f} {3:.6f} {4} {5} {6} 0".format(i, p[0], p[1], p[2], int(c[0]), int(c[1]), int(c[2])))
    (out / "points3D.txt").write_text("\n".join(pl) + "\n")


def load_record(folder):
    """-> dict(K_rgb, rgb_wh, depth_wh, frames=[{"t", "rgb", "depth", "lm" (478,3) mm or None}])."""
    folder = Path(folder)
    seq = json.loads((folder / "landmarks_sequence_mm.json").read_text())
    meta = json.loads((folder / "recording_meta.json").read_text())
    K = np.array([[meta["fx"], 0, meta["cx"]], [0, meta["fy"], meta["cy"]], [0, 0, 1.0]])
    K[:2] *= meta["rgb_width"] / meta["intrinsics_ref_width"]
    dw, dh = meta["depth_width"], meta["depth_height"]
    frames = []
    for f in seq["frames"]:
        if "raw" not in f:
            continue
        name = "frame_{0:05d}".format(f["raw"])
        rgb = folder / "raw" / (name + "_rgb.jpg")
        dep = folder / "raw" / "{0}_depth_{1}x{2}_float32_m.bin".format(name, dw, dh)
        if not (rgb.exists() and dep.exists()):
            continue
        lm = None
        if f["pts"]:
            lm = np.array([p if p is not None else [np.nan] * 3 for p in f["pts"]], dtype=np.float64)
        frames.append({"t": f["t"], "name": name, "rgb": rgb, "depth": dep, "lm": lm})
    return {"K_rgb": K, "rgb_wh": (meta["rgb_width"], meta["rgb_height"]), "depth_wh": (dw, dh), "frames": frames}


def _read_depth(path, wh):
    w, h = wh
    return np.fromfile(path, dtype=np.float32).reshape(h, w)


def _mouth(lm):
    """(width mm, lip gap mm) from the landmarks."""
    return float(np.linalg.norm(lm[MOUTH_R] - lm[MOUTH_L])), float(np.linalg.norm(lm[LIP_UP] - lm[LIP_LO]))


def prepare(capture, out=None, scale=0.5, mouth_width_min=0.9, lip_gap_max_mm=4.0, refine=True):
    from PIL import Image
    from scipy import ndimage
    from pipeline import capture as cap
    folder = cap.resolve_capture(capture)
    rec = load_record(folder)
    frames = rec["frames"]
    Kd = rec["K_rgb"].copy()
    Kd[:2] *= rec["depth_wh"][0] / rec["rgb_wh"][0]

    # reference: the first frame with a full set of stable landmarks
    def stable(lm):
        return lm is not None and np.isfinite(lm[list(STABLE_LM)]).all()
    ref = next(i for i, f in enumerate(frames) if stable(f["lm"]))
    lm_ref = frames[ref]["lm"]
    centre = np.nanmean(lm_ref[list(STABLE_LM)], axis=0) + [0, 0, CENTRE_BACK_MM]
    down = lm_ref[CHIN] - lm_ref[10]                                  # forehead -> chin
    down = down / np.linalg.norm(down)
    cut_y = float(lm_ref[CHIN] @ down + CHIN_CUT_MM)
    w_ref, _ = _mouth(lm_ref)

    order = list(range(ref, len(frames))) + list(range(ref - 1, -1, -1))   # forward, then back from ref
    clouds, init, keep_reason = [], [], {}
    for n, i in enumerate(order):
        f = frames[i]
        P, ok = unproject(_read_depth(f["depth"], rec["depth_wh"]), Kd)
        clouds.append(P[ok])
        pose = None
        if f["lm"] is not None:
            sel = [k for k in STABLE_LM if np.isfinite(f["lm"][k]).all() and np.isfinite(lm_ref[k]).all()]
            if len(sel) >= 8:
                pose = rigid.rigid_transform(lm_ref[sel], f["lm"][sel])     # head (= ref camera) -> this camera
            width, gap = _mouth(f["lm"])
            if width < mouth_width_min * w_ref or gap > lip_gap_max_mm:
                keep_reason[i] = "mouth (width {0:.0f}/{1:.0f} mm, gap {2:.1f} mm)".format(width, w_ref, gap)
        if n == 0:
            pose = (np.eye(3), np.zeros(3))
        if i == ref - 1:                                            # going back: restart from the reference
            pose = pose or (np.eye(3), np.zeros(3))
        init.append(pose)
    poses_o, stats_o = chain_icp(clouds, init, centre, HEAD_RADIUS_MM, cut_y, down)
    if refine:
        # frames the chain could slip on (no face found, or a loose fit) are re-fitted against the
        # head fused from the trusted ones: posed from landmarks, fitting tightly, mouth at rest
        trusted = [n for n, i in enumerate(order) if n == 0 or (
            init[n] is not None and i not in keep_reason
            and stats_o[n]["rms_mm"] < TRUST_RMS_MM and stats_o[n]["overlap"] > TRUST_OVERLAP)]
        poses_o, fine = refine_poses(clouds, poses_o, centre, HEAD_RADIUS_MM, cut_y, down, use=trusted)
        for n, s in enumerate(stats_o):
            if n:
                s.update(rms_mm=fine[n]["rms_mm"], overlap=fine[n]["overlap"], refined=True,
                         joined_model=fine[n]["rms_mm"] < JOIN_RMS_MM and fine[n]["overlap"] > 0.4)
    poses = {i: p for i, p in zip(order, poses_o)}
    stats = {i: s for i, s in zip(order, stats_o)}

    # fused head model (head frame) with colours, for masks and the initial points
    model, cols = [], []
    W, H = rec["rgb_wh"]
    for i in order:
        s = stats[i]
        if i != ref and not s.get("joined_model"):
            continue
        dep = _read_depth(frames[i]["depth"], rec["depth_wh"])
        P, ok = unproject(dep, Kd)
        R, t = poses[i]
        Ph = _to_head(P[ok], R, t)
        inside = head_region(Ph, centre, HEAD_RADIUS_MM, cut_y, down)
        img = np.asarray(Image.open(frames[i]["rgb"]).convert("RGB"))
        ys, xs = np.nonzero(ok)
        u = np.clip(np.rint(xs[inside] * W / rec["depth_wh"][0]).astype(int), 0, W - 1)
        v = np.clip(np.rint(ys[inside] * H / rec["depth_wh"][1]).astype(int), 0, H - 1)
        model.append(Ph[inside])
        cols.append(img[v, u])
    model = np.vstack(model)
    cols = np.vstack(cols)
    _, pick = np.unique(np.floor(model / VOXEL_MM).astype(np.int64), axis=0, return_index=True)
    model, cols = model[pick], cols[pick]

    out = Path(out or Path("splat_data") / folder.name)
    (out / "images").mkdir(parents=True, exist_ok=True)
    Ws, Hs = int(round(W * scale)), int(round(H * scale))
    Ks = rec["K_rgb"].copy()
    Ks[:2] *= scale
    names, kept_poses, report = [], [], []
    for i, f in enumerate(frames):
        s = stats[i]
        row = {"frame": f["name"], "t": f["t"], "rms_mm": s["rms_mm"], "overlap": s["overlap"],
               "pose_from": s["from"], "has_face": f["lm"] is not None}
        bad = keep_reason.get(i) or (None if (i == ref or (s["rms_mm"] < 2.5 and s["overlap"] > 0.4))
                                     else "pose (rms {0:.1f} mm, overlap {1:.2f})".format(s["rms_mm"], s["overlap"]))
        row["dropped"] = bad
        report.append(row)
        if bad:
            continue
        R, t = poses[i]
        dep = _read_depth(f["depth"], rec["depth_wh"])
        dmask = depth_mask(dep, Kd, R, t, centre, HEAD_RADIUS_MM, cut_y, down)
        # the fused model only fills holes near the frame's own head outline (dark hair
        # returns little depth); it may not widen the outline (small pose errors would
        # put a background rim on one side)
        near = ndimage.binary_dilation(dmask, iterations=MODEL_REACH_PX)
        m = ndimage.binary_fill_holes(ndimage.binary_closing(
            dmask | (model_mask(model, Kd, R, t, dep.shape, dep) & near), iterations=2))
        m = ndimage.binary_opening(m, iterations=1)
        m = ndimage.binary_erosion(m, iterations=MASK_ERODE_PX)
        lab, n = ndimage.label(m)
        if n > 1:                                                   # keep the largest piece (the head)
            m = lab == (1 + np.argmax(ndimage.sum(m, lab, range(1, n + 1))))
        alpha = Image.fromarray((m * 255).astype(np.uint8)).resize((Ws, Hs), Image.BILINEAR)
        alpha = Image.fromarray(np.asarray(alpha.filter(__import__("PIL.ImageFilter", fromlist=["x"]).GaussianBlur(1.5))))
        rgb = Image.open(f["rgb"]).convert("RGB").resize((Ws, Hs), Image.LANCZOS)
        rgba = rgb.copy()
        rgba.putalpha(alpha)
        name = f["name"] + ".png"
        rgba.save(out / "images" / name)
        names.append(name)
        kept_poses.append((R, t / 1000.0))                         # metres
    write_colmap(out / "sparse" / "0", Ks, Ws, Hs, names, kept_poses, model / 1000.0, cols)
    summary = {"capture": folder.name, "frames": len(frames), "kept": len(names), "reference": frames[ref]["name"],
               "points": int(len(model)), "image_size": [Ws, Hs], "frames_report": report}
    (out / "prep_report.json").write_text(json.dumps(summary, indent=1))
    return out, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("capture")
    ap.add_argument("--out")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--no-refine", action="store_true", help="keep the chained poses (no re-fit against the trusted frames)")
    a = ap.parse_args(argv)
    out, s = prepare(a.capture, a.out, a.scale, refine=not a.no_refine)
    drops = [r for r in s["frames_report"] if r["dropped"]]
    print("kept {0}/{1} frames, {2} initial points -> {3}".format(s["kept"], s["frames"], s["points"], out))
    for r in drops:
        print("  dropped {0}: {1}".format(r["frame"], r["dropped"]))


if __name__ == "__main__":
    main()
