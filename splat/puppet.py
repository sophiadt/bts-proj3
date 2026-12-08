"""The head splat as a puppet of a recording: FLAME tracked per frame (head pose, jaw, expression;
the person's shape held fixed), the splat bound to FLAME carried along, rendered next to the frame.

The phone stays still in a record capture, so every frame's camera frame is the splat's world (the
reference frame's camera), and the tracked FLAME is already where the head was in that frame.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from flame.assets import embed
from flame.fit import F_SCALE_MM, MAX_CLOUD, TRIM_MM, W_EXPR, W_POSE, FlameFit, _correspond

OUTER_ITERS = 3
MAX_NFEV = 60
W_STEADY = 0.05         # pull toward the previous frame (rotation, shift, expression), times sqrt(n)
FACE_REACH_MM = 12.0


def track_frame(model, emb, base, lm, cloud, prev=None, n_expr=50):
    """FlameFit for one frame: base's scale and shape, head pose, jaw and expression solved from
    the frame's landmarks (478,3) mm and depth cloud (N,3) mm, starting from prev (else base)."""
    E = min(n_expr, model.n_expr)
    start = prev if prev is not None else base
    R0, t0 = np.asarray(start.R), np.asarray(start.t, float)
    e0 = np.zeros(E)
    e0[:min(E, len(start.expr))] = np.asarray(start.expr)[:E]
    j0 = np.asarray(start.pose)[2].copy()
    F = model.faces
    lm = np.asarray(lm, float)
    ok = np.isfinite(lm[emb.mp_index]).all(axis=1)
    lm_dst = lm[emb.mp_index][ok]
    cloud = np.asarray(cloud, float)
    if len(cloud) > MAX_CLOUD:
        cloud = cloud[np.random.default_rng(0).choice(len(cloud), MAX_CLOUD, replace=False)]

    def unpack(x):
        pose = np.zeros((5, 3))
        pose[2] = x[6:9]
        return Rotation.from_rotvec(x[:3]).as_matrix() @ R0, t0 + x[3:6], pose, x[9:]

    def mesh(x):
        R, t, pose, expr = unpack(x)
        return base.scale * model.vertices(shape=base.shape, expr=expr, pose=pose) @ R.T + t

    x = np.r_[np.zeros(6), j0, e0]
    # landmarks alone first (their matches are exact), then the depth with ICP matches
    for it in range((OUTER_ITERS if prev is None else OUTER_ITERS - 1) + 1):
        if it == 0 or len(cloud) == 0:
            tri, bary, cl = np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 3))
        else:
            tri, bary, dist = _correspond(mesh(x), F, cloud)
            keep = dist < TRIM_MM
            tri, bary, cl = tri[keep], bary[keep], cloud[keep]
        n_scan = 3 * len(cl)
        w_lm = np.sqrt(n_scan / lm_dst.size) if n_scan else 1.0
        w = np.sqrt(lm_dst.size + n_scan)

        def res(xx):
            V = mesh(xx)
            parts = [w_lm * (embed(V, F, emb)[ok] - lm_dst).ravel(),
                     (np.einsum("nk,nkj->nj", bary, V[F[tri]]) - cl).ravel(),
                     W_EXPR * w * xx[9:], W_POSE * w * xx[6:9]]
            if prev is not None:
                parts.append(W_STEADY * w * np.r_[xx[:3] * 100.0, xx[3:6], xx[9:] - e0])
            return np.concatenate(parts)

        x = least_squares(res, x, loss="soft_l1", f_scale=F_SCALE_MM, x_scale="jac", max_nfev=MAX_NFEV).x
        if len(cloud) == 0:
            break
    x[6:9] = Rotation.from_rotvec(x[6:9]).as_rotvec()                 # the same jaw, angle within 180 deg
    R, t, pose, expr = unpack(x)
    return FlameFit(scale=base.scale, R=R, t=t, shape=np.asarray(base.shape), expr=expr, pose=pose, verts=mesh(x))


def frame_cloud(depth, K, lm, reach=FACE_REACH_MM):
    """Face depth (N,3) mm: depth points within reach of the frame's landmarks."""
    from scipy.spatial import cKDTree
    from splat import prep
    P, ok = prep.unproject(depth, K)
    good = lm[np.isfinite(lm).all(axis=1)]
    d, _ = cKDTree(good).query(P[ok], distance_upper_bound=reach)
    return P[ok][np.isfinite(d)]


def track_record(capture, model, emb, base, every=1, log=print):
    """[(frame name, FlameFit)] over a record capture, each frame started from the last."""
    from pipeline import capture as cap
    from splat import prep
    rec = prep.load_record(cap.resolve_capture(capture))
    Kd = rec["K_rgb"].copy()
    Kd[:2] *= rec["depth_wh"][0] / rec["rgb_wh"][0]
    out, prev = [], None
    for f in rec["frames"][::every]:
        if f["lm"] is None or np.isfinite(f["lm"]).all(axis=1).sum() < 100:
            continue
        cloud = frame_cloud(prep._read_depth(f["depth"], rec["depth_wh"]), Kd, f["lm"])
        prev = track_frame(model, emb, base, f["lm"], cloud, prev=prev)
        out.append((f["name"], prev, f["rgb"]))
        log("tracked {} jaw {:.1f} deg".format(f["name"], np.degrees(np.linalg.norm(prev.pose[2]))))
    return out


def main(argv=None):
    from PIL import Image
    from flame import assets
    from flame.model import find_flame_files, load_flame
    from flame.raster import Camera
    from splat import bind, body, persona, render
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ply")
    ap.add_argument("placed_fit", help="FLAME placed on the splat (splat/avatar.py)")
    ap.add_argument("capture", help="record capture id to copy")
    ap.add_argument("dataset", help="splat dataset of the capture the splat was trained on (camera, body)")
    ap.add_argument("out")
    ap.add_argument("--every", type=int, default=1, help="use every n-th frame")
    ap.add_argument("--height", type=int, default=640, help="output height per panel (upright)")
    a = ap.parse_args(argv)
    files = find_flame_files()
    model = load_flame(files["model"])
    emb = assets.load_mp_embedding(files["mp_embedding"])
    base = FlameFit.from_npz(a.placed_fit)
    F = np.asarray(model.faces)
    V0 = base.scale * model.vertices(shape=base.shape, expr=base.expr, pose=base.pose) @ np.asarray(base.R).T + base.t
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    tracks = track_record(a.capture, model, emb, base, every=a.every, log=lambda m: print(m, flush=True))
    np.savez(out / "tracks.npz", names=[n for n, _, _ in tracks], verts=np.stack([f.verts for _, f, _ in tracks]),
             expr=np.stack([f.expr for _, f, _ in tracks]), pose=np.stack([f.pose for _, f, _ in tracks]))

    s = persona.clean(render.load_ply(a.ply), V0 * persona.M_PER_MM, F)
    b = bind.bind(s, V0 * persona.M_PER_MM, F)
    K, W, H, _ = render.read_colmap(a.dataset)
    k = a.height / W                                             # frames are sideways: width becomes height
    K = K.copy()
    K[:2] *= k
    w, h = round(W * k), round(H * k)
    I, z = np.eye(3), np.zeros(3)
    Vb, Fb, uv, photo = body.from_capture(a.capture, a.dataset)
    b_rgb, b_a = body.render_body(Vb, Fb, uv, photo, Camera(K=K, R=I, t=z, width=w, height=h))
    ph, person = body.reference_photo(a.capture, a.dataset)
    room = np.asarray(Image.fromarray(
        (persona.room_fill(ph / 255.0, person, blur_px=max(ph.shape) / 300.0) * 255).astype(np.uint8)).resize((w, h))) / 255.0
    behind = b_a[..., None] * b_rgb + (1 - b_a[..., None]) * room
    tiles = []
    for name, fit, rgb in tracks:
        si = bind.deform(b, s, fit.verts * persona.M_PER_MM)
        s_rgb, s_a = render.render(si, K, I, z, w, h, background=(0, 0, 0))
        img = s_rgb + (1 - s_a)[..., None] * behind
        real = np.asarray(Image.open(rgb).convert("RGB").resize((w, h))) / 255.0
        pair = np.rot90(np.concatenate([np.clip(img, 0, 1), real], axis=0), k=-1)   # upright: real | splat
        im = Image.fromarray((pair * 255).round().astype(np.uint8))
        im.save(out / (name + ".png"))
        tiles.append(im)
        print("rendered", name, flush=True)
    tiles[0].save(out / "puppet.gif", save_all=True, append_images=tiles[1:],
                  duration=int(1000 * a.every / 7.5), loop=0)


if __name__ == "__main__":
    main()
