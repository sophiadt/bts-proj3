"""Draw a trained Gaussian splat (.ply, the 3DGS layout Brush and Inria write) from a COLMAP camera.

Plain numpy (no GPU): splats are sorted front to back and composited one patch at a time.
Colour includes the view-dependent SH terms (up to degree 3) when the file has them.

    python splat/render.py <splat.ply> <dataset folder> <out folder> [--frames 0 40 80] [--width 900]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

C0 = 0.28209479177387814
MIN_ALPHA = 1.0 / 255
BLUR_PX = 0.3

_PLY_TYPES = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1", "uint8": "u1",
              "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "short": "i2", "ushort": "u2"}


def load_ply(path):
    """-> dict(means (N,3), dc (N,3), opacity (N,) in 0..1, scales (N,3) linear, quats (N,4) wxyz unit)."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    head = raw[:end].decode("ascii").split("\n")
    if not any(ln.startswith("format binary_little_endian") for ln in head):
        raise ValueError("only binary little-endian .ply is supported")
    n, props, in_vertex = 0, [], False
    for ln in head:
        p = ln.split()
        if p[:2] == ["element", "vertex"]:
            n, in_vertex = int(p[2]), True
        elif p[:1] == ["element"]:
            in_vertex = False
        elif p[:1] == ["property"] and in_vertex:
            props.append((p[2], "<" + _PLY_TYPES[p[1]]))
    v = np.frombuffer(raw, dtype=np.dtype(props), count=n, offset=end)
    col = lambda *names: np.stack([v[k].astype(float) for k in names], axis=1)  # noqa: E731
    q = col("rot_0", "rot_1", "rot_2", "rot_3")
    n_rest = sum(1 for name, _ in props if name.startswith("f_rest_"))
    extra = {}
    if n_rest:
        k = n_rest // 3
        extra["rest"] = col(*[f"f_rest_{i}" for i in range(n_rest)]).reshape(-1, 3, k)
    return dict(**extra,
        means=col("x", "y", "z"),
        dc=col("f_dc_0", "f_dc_1", "f_dc_2"),
        opacity=1.0 / (1.0 + np.exp(-v["opacity"].astype(float))),
        scales=np.exp(col("scale_0", "scale_1", "scale_2")),
        quats=q / np.linalg.norm(q, axis=1, keepdims=True),
    )


def save_ply(path, s):
    """Write the dict from load_ply back out in the same layout (no higher SH)."""
    op = np.clip(s["opacity"], 1e-6, 1 - 1e-6)
    fields = dict(x=s["means"][:, 0], y=s["means"][:, 1], z=s["means"][:, 2],
                  f_dc_0=s["dc"][:, 0], f_dc_1=s["dc"][:, 1], f_dc_2=s["dc"][:, 2],
                  opacity=np.log(op / (1 - op)),
                  scale_0=np.log(s["scales"][:, 0]), scale_1=np.log(s["scales"][:, 1]),
                  scale_2=np.log(s["scales"][:, 2]),
                  rot_0=s["quats"][:, 0], rot_1=s["quats"][:, 1], rot_2=s["quats"][:, 2], rot_3=s["quats"][:, 3])
    arr = np.zeros(len(op), dtype=[(k, "<f4") for k in fields])
    for k, x in fields.items():
        arr[k] = x
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(arr)}"]
    head += [f"property float {k}" for k in fields] + ["end_header", ""]
    Path(path).write_bytes("\n".join(head).encode("ascii") + arr.tobytes())


def _rotations(q):
    w, x, y, z = q.T
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], axis=1)


_C1 = 0.4886025119029199
_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658,
       1.445305721320277, -0.5900435899266435)


def colours(s, cam_pos):
    """(N,3) colour 0..1 seen from cam_pos (world): base term plus any SH terms in s["rest"] (N,3,K)."""
    c = C0 * s["dc"]
    rest = s.get("rest")
    if rest is not None and rest.shape[2] >= 3:
        d = s["means"] - cam_pos
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        x, y, z = d.T
        basis = [-_C1 * y, _C1 * z, -_C1 * x]
        if rest.shape[2] >= 8:
            xx, yy, zz = x * x, y * y, z * z
            basis += [_C2[0] * x * y, _C2[1] * y * z, _C2[2] * (2 * zz - xx - yy), _C2[3] * x * z, _C2[4] * (xx - yy)]
            if rest.shape[2] >= 15:
                basis += [_C3[0] * y * (3 * xx - yy), _C3[1] * x * y * z, _C3[2] * y * (4 * zz - xx - yy),
                          _C3[3] * z * (2 * zz - 3 * xx - 3 * yy), _C3[4] * x * (4 * zz - xx - yy),
                          _C3[5] * z * (xx - yy), _C3[6] * x * (xx - 3 * yy)]
        B = np.stack(basis, axis=1)                                     # (N, K)
        c = c + np.einsum("nck,nk->nc", rest[:, :, :B.shape[1]], B)
    return np.clip(c + 0.5, 0, 1)


CLAY = np.array([0.80, 0.78, 0.75])


def depth_image(s, K, R, t, width, height):
    """-> (D (H,W) camera depth in the splat's units, alpha (H,W)), depth blended like colour."""
    z = s["means"] @ R[2] + t[2]
    C, alpha = render(s, K, R, t, width, height, background=(0, 0, 0), rgb=np.repeat(z[:, None], 3, 1), clip=False)
    return C[..., 0] / np.maximum(alpha, 1e-6), alpha


def shade_depth(D, alpha, K, light_cam=(-0.45, -0.55, -0.7), ambient=0.12, smooth_px=1.0,
                background=(0.16, 0.16, 0.17)):
    """Grey clay picture of the surface in a depth map: normals from the unprojected depth's gradients."""
    from scipy.ndimage import gaussian_filter
    m = (alpha > 0.5).astype(float)
    if smooth_px > 0:
        D = gaussian_filter(D * m, smooth_px) / np.maximum(gaussian_filter(m, smooth_px), 1e-6)
    h, w = D.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(float)
    P = np.stack([(xs - K[0, 2]) / K[0, 0] * D, (ys - K[1, 2]) / K[1, 1] * D, D], -1)
    n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    n = np.where(n[..., 2:3] > 0, -n, n)                                   # face the camera
    L = np.asarray(light_cam, float) / np.linalg.norm(light_cam)
    shade = ambient + (1 - ambient) * np.clip(n @ L, 0, 1)
    a = np.clip(alpha, 0, 1)[..., None]
    return np.clip(a * shade[..., None] * CLAY + (1 - a) * np.asarray(background, float), 0, 1)


def cloud_depth(P, K, R, t, width, height, radius_px=2):
    """Z-buffer a point cloud: -> (D (H,W) nearest depth, covered (H,W) bool). Each point covers a
    (2r+1)^2 square, so a cloud a few px apart closes into a surface."""
    pc = np.asarray(P, float) @ R.T + t
    ok = pc[:, 2] > 1e-6
    pc = pc[ok]
    u = np.round(K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]).astype(int)
    D = np.full(height * width, np.inf)
    for dy in range(-radius_px, radius_px + 1):
        for dx in range(-radius_px, radius_px + 1):
            uu, vv = u + dx, v + dy
            k = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
            np.minimum.at(D, vv[k] * width + uu[k], pc[k, 2])
    D = D.reshape(height, width)
    cover = np.isfinite(D)
    return np.where(cover, D, 0.0), cover


def read_points(folder):
    """(N,3) points from a dataset's sparse/0/points3D.txt."""
    rows = [ln.split()[1:4] for ln in (Path(folder) / "sparse" / "0" / "points3D.txt").read_text().split("\n")
            if ln and not ln.startswith("#")]
    return np.array(rows, float)


def depth_picture(D, alpha, background=(0.16, 0.16, 0.17)):
    """Depth map as grey: near white, far dark (1st-99th percentile of the covered pixels)."""
    on = alpha > 0.5
    lo, hi = np.percentile(D[on], [1, 99]) if on.any() else (0.0, 1.0)
    g = 0.15 + 0.85 * np.clip((hi - D) / max(hi - lo, 1e-9), 0, 1)
    a = np.clip(alpha, 0, 1)[..., None]
    return np.clip(a * g[..., None] + (1 - a) * np.asarray(background, float), 0, 1)


def render(s, K, R, t, width, height, background=(1.0, 1.0, 1.0), rgb=None, clip=True):
    """Camera x_cam = R @ x_world + t (COLMAP), pixels by K. rgb: (N,3) per-splat colour to use instead of
    the splat's own. -> (rgb (H,W,3) 0..1, alpha (H,W))."""
    pc = s["means"] @ R.T + t
    z = pc[:, 2]
    ok = (z > 1e-3) & (s["opacity"] > MIN_ALPHA)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = fx * pc[:, 0] / np.where(ok, z, 1) + cx
    v = fy * pc[:, 1] / np.where(ok, z, 1) + cy
    Rg = _rotations(s["quats"])
    M = Rg * s["scales"][:, None, :]
    cov = R @ (M @ M.transpose(0, 2, 1)) @ R.T
    zz = np.where(ok, z, 1)
    J = np.zeros((len(z), 2, 3))
    J[:, 0, 0] = fx / zz
    J[:, 0, 2] = -fx * pc[:, 0] / zz ** 2
    J[:, 1, 1] = fy / zz
    J[:, 1, 2] = -fy * pc[:, 1] / zz ** 2
    c2 = J @ cov @ J.transpose(0, 2, 1)
    a, b, c = c2[:, 0, 0] + BLUR_PX, c2[:, 0, 1], c2[:, 1, 1] + BLUR_PX
    det = a * c - b * b
    ok &= det > 0
    mid = 0.5 * (a + c)
    lam = mid + np.sqrt(np.maximum(mid * mid - det, 0))
    r = np.ceil(3 * np.sqrt(lam))
    ok &= (u + r >= 0) & (u - r < width) & (v + r >= 0) & (v - r < height) & (r < max(width, height))
    rgb = colours(s, -R.T @ t) if rgb is None else rgb
    ia, ib, ic = c / det, -b / det, a / det

    C = np.zeros((height, width, 3))
    T = np.ones((height, width))
    for i in np.nonzero(ok)[0][np.argsort(z[ok])]:
        x0, x1 = int(max(u[i] - r[i], 0)), int(min(u[i] + r[i] + 1, width))
        y0, y1 = int(max(v[i] - r[i], 0)), int(min(v[i] + r[i] + 1, height))
        dx = np.arange(x0, x1) - u[i]
        dy = (np.arange(y0, y1) - v[i])[:, None]
        al = s["opacity"][i] * np.exp(-0.5 * (ia[i] * dx * dx + 2 * ib[i] * dx * dy + ic[i] * dy * dy))
        al = np.minimum(al, 0.99)
        al[al < MIN_ALPHA] = 0
        Tp = T[y0:y1, x0:x1]
        C[y0:y1, x0:x1] += (Tp * al)[..., None] * rgb[i]
        Tp *= 1 - al
    alpha = 1 - T
    out = C + T[..., None] * np.asarray(background, float)
    return (np.clip(out, 0, 1) if clip else out), alpha


def read_colmap(folder):
    """-> (K, W, H, {name: (R, t)}) from a dataset's sparse/0 text files."""
    sp = Path(folder) / "sparse" / "0"
    cam = [ln.split() for ln in (sp / "cameras.txt").read_text().split("\n") if ln and not ln.startswith("#")][0]
    W, H = int(cam[2]), int(cam[3])
    fx, fy, cx, cy = map(float, cam[4:8])
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    poses = {}
    for ln in (sp / "images.txt").read_text().split("\n"):
        p = ln.split()
        if len(p) >= 10 and not ln.startswith("#"):
            q = np.array(p[1:5], float)
            poses[p[9]] = (_rotations(q[None] / np.linalg.norm(q))[0], np.array(p[5:8], float))
    return K, W, H, poses


def main(argv=None):
    from PIL import Image
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ply")
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--frames", nargs="*", help="image names (default: five spread over the orbit)")
    ap.add_argument("--width", type=int, default=900)
    ap.add_argument("--rotate", type=int, default=-90, help="degrees to turn the result upright")
    ap.add_argument("--background", type=float, nargs=3, default=(0.16, 0.16, 0.17))
    ap.add_argument("--mode", choices=("colour", "clay", "depth", "sculpt"), default="colour",
                    help="sculpt: grey clay of the fused TrueDepth cloud (not the splat)")
    ap.add_argument("--smooth", type=float, default=None, help="depth smoothing in px for clay/sculpt")
    a = ap.parse_args(argv)
    s = None if a.mode == "sculpt" else load_ply(a.ply)
    K, W, H, poses = read_colmap(a.dataset)
    names = a.frames or [sorted(poses)[i] for i in np.linspace(0, len(poses) - 1, 5).round().astype(int)]
    f = a.width / W
    Ks = K.copy()
    Ks[:2] *= f
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for name in names:
        R, t = poses[name]
        h = round(H * f)
        if a.mode == "sculpt":
            if "cloud" not in locals():
                cloud = read_points(a.dataset)
            D, cover = cloud_depth(cloud, Ks, R, t, a.width, h, radius_px=2)
            from scipy.ndimage import binary_closing, binary_fill_holes, binary_opening
            from scipy.ndimage import gaussian_filter
            m = binary_opening(binary_fill_holes(binary_closing(cover, iterations=3)), iterations=2)
            c = cover.astype(float)
            D = np.where(cover, D, gaussian_filter(D * c, 4) / np.maximum(gaussian_filter(c, 4), 1e-6))
            img = shade_depth(D, m.astype(float), Ks, background=a.background,
                              smooth_px=3.0 if a.smooth is None else a.smooth)
        elif a.mode == "colour":
            img, _ = render(s, Ks, R, t, a.width, h, background=a.background)
        else:
            D, alpha = depth_image(s, Ks, R, t, a.width, h)
            img = shade_depth(D, alpha, Ks, background=a.background,
                              smooth_px=1.0 if a.smooth is None else a.smooth) if a.mode == "clay" else \
                depth_picture(D, alpha, background=a.background)
        im = Image.fromarray((img * 255).round().astype(np.uint8)).rotate(a.rotate, expand=True)
        im.save(out / f"{a.mode}_{Path(name).stem}.png")
        tiles.append(np.asarray(im))
        print("rendered", name, flush=True)
    Image.fromarray(np.concatenate(tiles, axis=1)).save(out / f"{a.mode}_strip.png")


if __name__ == "__main__":
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()
