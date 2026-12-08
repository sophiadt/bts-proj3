"""Persona-style portraits of a head splat sitting on FLAME: upright portrait cameras from FLAME's
head frame, floaters removed, a skin-toned FLAME neck fading out under the splat, a soft grade.

    python splat/persona.py <splat.ply> <placed flame_fit.npz> <out folder> [--yaws -25 0 25]

The fit comes from splat/avatar.py --shape-from (flame_placed_fit.npz): FLAME in the splat's world, mm.
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np                                               # noqa: E402
from scipy.ndimage import gaussian_filter                        # noqa: E402

M_PER_MM = 1e-3
CAM_DIST_M = 0.6
PITCH_DEG = -12.0            # camera elevation; the phone was held ~16 deg below the eyes, so stay near that
CENTRE_BEHIND_EYES_MM = 80.0
SMOOTH_PX = 1.4
SMOOTH_MIX = 0.35
MAX_DIST_M = 0.045           # splats further than this from FLAME are floaters (hair stays within ~35 mm)
MIN_OPACITY = 0.04
FADE = (0.58, 0.80)
BODY_AIM_DOWN_M = 0.07       # with the body: frame head and shoulders
BODY_F_FRAC = 0.85
BODY_FADE = (0.74, 0.93)
ROOM_EXPOSURE = 0.9
GLOW = 0.12                  # faint light around the subject, as Persona's edges have
GLOW_PX = 10.0          # neck fades into the backdrop between these fractions of the height


def portrait_camera(centre, Rh, yaw_deg, width, height, dist=CAM_DIST_M, pitch_deg=PITCH_DEG, f_frac=1.05):
    """(K, R, t) of an upright camera orbiting the head: Rh turns FLAME's frame (y up, face +z) into
    the world; yaw turns about the head's up axis, pitch is the camera's elevation (negative = below).
    Camera follows COLMAP: x_cam = R x + t."""
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    d = np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)])
    c = np.asarray(centre, float) + Rh @ d * dist
    z = np.asarray(centre, float) - c
    z /= np.linalg.norm(z)
    up = Rh @ [0.0, 1.0, 0.0]
    yv = -(up - (up @ z) * z)
    yv /= np.linalg.norm(yv)
    R = np.stack([np.cross(yv, z), yv, z])
    f = f_frac * height
    K = np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]])
    return K, R, -R @ c


def head_frame(V, F, emb):
    """(Rh, centre) from landmarks on the mesh: x across the eyes, y from mouth to eyes, z out of the
    face (toward the nose); centre 80 mm behind the eyes. Columns of Rh are the axes in the world."""
    from flame.assets import embed
    L = embed(V, F, emb)
    at = {m: i for i, m in enumerate(emb.mp_index)}
    g = lambda m: L[at[m]]                                                  # noqa: E731
    eyes = (g(33) + g(263)) / 2
    x = g(263) - g(33)
    x /= np.linalg.norm(x)
    y = eyes - (g(13) + g(14)) / 2
    y -= (y @ x) * x
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    if (g(4) - eyes) @ z < 0:
        x, z = -x, -z
    return np.stack([x, y, z], axis=1), eyes - CENTRE_BEHIND_EYES_MM * z


def clean(s, V, F, max_dist=MAX_DIST_M, min_opacity=MIN_OPACITY):
    """Drop nearly transparent splats and those far from the mesh (floaters)."""
    import trimesh
    _, dist, _ = trimesh.proximity.closest_point(trimesh.Trimesh(V, F, process=False), s["means"])
    keep = (s["opacity"] >= min_opacity) & (dist <= max_dist)
    return {k: v[keep] for k, v in s.items()}


def grade(img, alpha, background, smooth_mix=SMOOTH_MIX):
    """Composite a black-background render (rgb, alpha) over `background` with Persona's softness:
    fine noise smoothed on the subject, a gentle tone curve, warm cast."""
    a = np.clip(alpha, 0, 1)[..., None]
    col = np.where(a > 1e-3, img / np.maximum(a, 1e-3), 0.0)                # un-premultiply
    blur = np.stack([gaussian_filter(col[..., c] * a[..., 0], SMOOTH_PX) for c in range(3)], -1)
    blur /= np.maximum(gaussian_filter(a[..., 0], SMOOTH_PX), 1e-3)[..., None]
    col = (1 - smooth_mix) * col + smooth_mix * blur
    col = col + 0.06 * col * (1 - col)                                    # soft lift in the mids
    col = col * np.array([1.02, 1.0, 0.97])
    return np.clip(a * col + (1 - a) * np.asarray(background, float), 0, 1)


def room_fill(img, person, blur_px=6.0):
    """The room behind a person: their pixels filled from the room around them (blurred
    normalised averaging, widening until every hole is covered), then the whole frame
    defocused by blur_px like a shallow depth of field. img (h,w,3) 0..1, person (h,w) bool."""
    room = np.asarray(img, float).copy()
    w = (~np.asarray(person, bool)).astype(float)
    hole = ~w.astype(bool)
    sigma = max(img.shape[:2]) / 40.0
    while hole.any() and sigma < max(img.shape[:2]):
        den = gaussian_filter(w, sigma)
        fill = np.stack([gaussian_filter(room[..., c] * w, sigma) for c in range(3)], -1) / np.maximum(den, 1e-9)[..., None]
        ok = hole & (den > 1e-3)
        room[ok] = fill[ok]
        w[ok], hole = 1.0, hole & ~ok
        sigma *= 2
    return np.stack([gaussian_filter(room[..., c], blur_px) for c in range(3)], -1)


def dissolve(alpha, fade=(0.62, 0.95), edge_px=4.0):
    """Persona's edge: the subject's alpha softened at its outline and fading to nothing towards
    the bottom of the frame (between the fractions `fade` of the height)."""
    from scipy.ndimage import minimum_filter
    a = minimum_filter(np.asarray(alpha, float), size=int(2 * edge_px) | 1, mode="nearest")
    a = gaussian_filter(a, edge_px, mode="nearest")
    h = a.shape[0]
    y = np.clip((np.linspace(0, 1, h) - fade[0]) / (fade[1] - fade[0]), 0, 1)
    ramp = 1 - y * y * (3 - 2 * y)                                        # smoothstep down to 0
    return a * ramp[:, None]


def backdrop(h, w):
    """Soft warm-grey studio backdrop, lighter behind the head."""
    ys, xs = np.mgrid[0:h, 0:w]
    r = np.hypot((xs - w / 2) / w, (ys - 0.4 * h) / h)
    g = 0.42 - 0.30 * np.clip(r / 0.75, 0, 1) ** 1.4
    return np.clip(g[..., None] * np.array([1.0, 0.97, 0.94]), 0, 1)


def skin_tone(s, V, centre, Rh, reach=0.035):
    """Median base colour (0..1) of splats on the cheeks/forehead: near the mesh, in front of centre."""
    from splat.render import C0
    front = (s["means"] - centre) @ (Rh @ [0, 0, 1.0]) > 0.02
    up = np.abs((s["means"] - centre) @ (Rh @ [0, 1.0, 0])) < reach
    sel = front & up & (s["opacity"] > 0.5)
    rgb = np.clip(0.5 + C0 * s["dc"][sel], 0, 1)
    return np.median(rgb, axis=0) if len(rgb) else np.array([0.8, 0.65, 0.55])


def portrait_with_body(s, body_mesh, Rh, centre, yaw, width=720, height=900, smooth_mix=None):
    """Head splat over the still body (splat/body.py mesh: V mm, F, uv, photo) over the backdrop,
    framed to the shoulders."""
    from flame.raster import Camera
    from splat import body, render
    K, R, t = portrait_camera(centre - Rh @ [0, BODY_AIM_DOWN_M, 0], Rh, yaw, width, height, f_frac=BODY_F_FRAC)
    bg = backdrop(height, width)
    V, Fb, uv, photo = body_mesh
    b_rgb, b_alpha = body.render_body(V, Fb, uv, photo, Camera(K=K, R=R, t=t / M_PER_MM, width=width, height=height))
    under = b_alpha[..., None] * b_rgb + (1 - b_alpha[..., None]) * bg
    rgb, alpha = render.render(s, K, R, t, width, height, background=(0, 0, 0))
    out = grade(rgb, alpha, under, SMOOTH_MIX if smooth_mix is None else smooth_mix)
    ys = np.linspace(0, 1, height)[:, None, None]
    fade = np.clip((ys - BODY_FADE[0]) / (BODY_FADE[1] - BODY_FADE[0]), 0, 1) ** 1.5
    return np.clip((1 - fade) * out + fade * bg, 0, 1)


def cover(img, width, height):
    """Resize img (h,w,3) 0..1 to cover width x height, centre-cropped."""
    from PIL import Image
    h, w = img.shape[:2]
    k = max(width / w, height / h)
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((round(w * k), round(h * k)), Image.LANCZOS)
    x0, y0 = (im.width - width) // 2, (im.height - height) // 2
    return np.asarray(im.crop((x0, y0, x0 + width, y0 + height))) / 255.0


def portrait_in_room(s, body_mesh, Rh, centre, yaw, room, width=720, height=900, smooth_mix=0.2):
    """Persona in a room: head splat over the still body, edges softened and the body dissolving
    toward the bottom, with a faint glow, over the (defocused) room."""
    from flame.raster import Camera
    from splat import body, render
    K, R, t = portrait_camera(centre - Rh @ [0, BODY_AIM_DOWN_M, 0], Rh, yaw, width, height, f_frac=BODY_F_FRAC)
    V, Fb, uv, photo = body_mesh
    b_rgb, b_a = body.render_body(V, Fb, uv, photo, Camera(K=K, R=R, t=t / M_PER_MM, width=width, height=height))
    s_rgb, s_a = render.render(s, K, R, t, width, height, background=(0, 0, 0))
    C = s_rgb + (1 - s_a)[..., None] * b_a[..., None] * b_rgb
    A = s_a + (1 - s_a) * b_a
    col = grade(C, A, np.zeros(3), smooth_mix) / np.maximum(A, 1e-3)[..., None]
    A = dissolve(A)
    bg = cover(room, width, height) * ROOM_EXPOSURE
    glow = gaussian_filter(A, GLOW_PX)[..., None] * np.array([1.0, 0.97, 0.92])
    return np.clip(A[..., None] * col + (1 - A[..., None]) * (bg + GLOW * glow), 0, 1)


def portrait(s, V_mm, F, Rh, centre, yaw, width=720, height=900):
    from flame import shade
    from flame.raster import Camera
    from splat import render
    K, R, t = portrait_camera(centre - Rh @ [0, 0.035, 0], Rh, yaw, width, height)   # aim a little low
    bg = backdrop(height, width)
    tone = skin_tone(s, V_mm * M_PER_MM, centre, Rh)
    tone = 0.75 * tone + 0.25 * tone.mean()                                # the shader adds warmth itself
    tex = np.full((8, 8, 3), np.round(255 * tone), np.uint8)
    cam = Camera(K=K, R=R, t=t / M_PER_MM, width=width, height=height)
    neck = shade.render_skin(V_mm, F, np.zeros((len(V_mm), 2)), tex, cam, (bg * 255).astype(np.uint8),
                             pores=False) / 255.0
    rgb, alpha = render.render(s, K, R, t, width, height, background=(0, 0, 0))
    out = grade(rgb, alpha, neck)
    ys = np.linspace(0, 1, height)[:, None, None]
    fade = np.clip((ys - FADE[0]) / (FADE[1] - FADE[0]), 0, 1) ** 1.5
    return np.clip((1 - fade) * out + fade * bg, 0, 1)


def main(argv=None):
    from PIL import Image
    from flame.fit import FlameFit
    from flame.model import find_flame_files, load_flame
    from splat import render
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ply")
    ap.add_argument("fit")
    ap.add_argument("out")
    ap.add_argument("--yaws", type=float, nargs="*", default=[-20.0, 0.0, 20.0])
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--capture", help="record capture id: draw its still body (neck, shirt, shoulders) "
                                      "under the head instead of FLAME's neck; needs --dataset")
    ap.add_argument("--dataset", help="the splat dataset folder made from that capture")
    ap.add_argument("--room", action="store_true", help="put the person in their own (defocused) room "
                                                         "from the capture, body dissolving (needs --capture)")
    ap.add_argument("--smooth", type=float, default=None, help="skin softening 0..1 (default %.2f)" % SMOOTH_MIX)
    a = ap.parse_args(argv)
    fit = FlameFit.from_npz(a.fit)
    model = load_flame(find_flame_files()["model"])
    F = np.asarray(model.faces)
    V_mm = fit.scale * model.vertices(shape=fit.shape, expr=fit.expr, pose=fit.pose) @ np.asarray(fit.R).T + fit.t
    from flame import assets
    Rh, centre = head_frame(V_mm, F, assets.load_mp_embedding(find_flame_files()["mp_embedding"]))
    centre = centre * M_PER_MM
    s = clean(render.load_ply(a.ply), V_mm * M_PER_MM, F)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    h = round(a.width * 1.25)
    body_mesh = room = None
    if a.capture:
        from splat import body
        body_mesh = body.from_capture(a.capture, a.dataset)
        if a.room:
            photo, person = body.reference_photo(a.capture, a.dataset)
            upright = np.rot90(photo / 255.0, k=-1)                      # frames are stored sideways
            room = room_fill(upright, np.rot90(person, k=-1), blur_px=max(photo.shape) / 300.0)
    tiles = []
    for yaw in a.yaws:
        if room is not None:
            img = portrait_in_room(s, body_mesh, Rh, centre, yaw, room, a.width, h,
                                   0.2 if a.smooth is None else a.smooth)
        elif body_mesh is not None:
            img = portrait_with_body(s, body_mesh, Rh, centre, yaw, a.width, h, smooth_mix=a.smooth)
        else:
            img = portrait(s, V_mm, F, Rh, centre, yaw, a.width, h)
        im = (img * 255).round().astype(np.uint8)
        Image.fromarray(im).save(out / "persona_yaw{0:+.0f}.png".format(yaw))
        tiles.append(im)
        print("rendered yaw", yaw, flush=True)
    Image.fromarray(np.concatenate(tiles, 1)).save(out / "persona_strip.png")


if __name__ == "__main__":
    main()
