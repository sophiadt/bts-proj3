"""Skin look for the hybrid renders: a delit photo texture, crease darkening, a soft
mask edge and a lit skin shader (numpy, no GPU).

The photo already carries the room's light; `delight` takes its low-frequency shading
out so the shader's lights don't double it. `render_skin` shades in linear light:
- diffuse with wrap and a red terminator (light passing through skin),
- a soft skin gloss (Blinn-Phong, Fresnel) broken up by procedural pores,
- a sharp wet gloss where `gloss` is 1 (the eye caps: the cornea's glint),
- ambient darkened in creases (`cavity`), an alpha that fades the mask's cut edge,
then a filmic tone curve back to sRGB.

Fit frame as everywhere: Y up, face toward -Z, the subject's right +X.
"""
import numpy as np

from flame.raster import vertex_normals, zbuffer

# Lights: (direction toward the light, linear RGB colour, intensity). Key from the
# viewer's upper left (the subject's right, +X), a cool fill, a rim from behind.
STUDIO = (((0.55, 0.55, -0.65), (1.00, 0.95, 0.88), 2.6),
          ((-0.70, 0.05, -0.55), (0.75, 0.85, 1.00), 0.25),
          ((-0.35, 0.45, 0.85), (1.00, 1.00, 1.00), 1.0))
AMBIENT = 0.12
WRAP = 0.25
SSS_TINT = np.array([1.0, 0.6, 0.5])
SKIN_SPEC = (24.0, 0.55)       # Blinn-Phong exponent, strength
EYE_SPEC = (900.0, 6.0)
F0 = 0.028                     # skin and cornea reflectance at normal incidence
PORE_MM = (0.45, 1.6)          # pore and fine-bump scales
PORE_AMP = (0.10, 0.05)
EXPOSURE = 0.45
CHROMA_DELIGHT = 0.7       # how much of a slow colour cast (warm lamp) the texture loses


def srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055) * 255.0


def _tonemap(x):
    """ACES-style filmic curve (Narkowicz fit)."""
    x = np.maximum(x, 0.0)
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


def _blur(img, sigma):
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(img, sigma=(sigma, sigma) + (0,) * (img.ndim - 2), mode="nearest")


def delight(tex, strength=0.8, sigma_px=None, chroma=CHROMA_DELIGHT):
    """Divide out the texture's low-frequency brightness (the room's light) and put back
    its median, keeping fine detail. strength 0 = unchanged, 1 = flat. chroma does the
    same for slow colour casts (a warm lamp on one side): each channel's low band is
    pulled toward the texture's median skin colour."""
    t = srgb_to_linear(tex)
    lum = t @ np.array([0.2126, 0.7152, 0.0722])
    sigma = sigma_px or max(tex.shape[:2]) / 40.0
    low = _blur(lum[..., None], sigma)[..., 0]
    mean = float(np.median(lum))
    gain = (mean / np.maximum(low, 1e-4)) ** strength
    t = t * gain[..., None]
    if chroma > 0:
        lum2 = np.maximum(t @ np.array([0.2126, 0.7152, 0.0722]), 1e-4)
        ratio = _blur(t / lum2[..., None], sigma)                   # slow colour, brightness removed
        target = np.median(ratio.reshape(-1, 3), axis=0)
        t = t * (target / np.maximum(ratio, 1e-4)) ** chroma
    return np.clip(np.round(linear_to_srgb(t)), 0, 255).astype(np.uint8)


def _neighbour_mean(V, F):
    n = len(V)
    acc = np.zeros_like(V)
    cnt = np.zeros(n)
    for a, b in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)):
        np.add.at(acc, F[:, a], V[F[:, b]])
        np.add.at(cnt, F[:, a], 1.0)
    return acc / np.maximum(cnt, 1)[:, None]


def outward_normals(V, F):
    """Vertex normals flipped, as a whole, to point away from the mesh's centre."""
    n = vertex_normals(V, F)
    if ((V - V.mean(axis=0)) * n).sum() < 0:
        n = -n
    return n


def cavity(V, F, strength=0.6, spread=4):
    """(N,) ambient factor in [0, 1]: 1 on open skin, lower in creases (eye sockets,
    nasolabial folds, under the lip) from how far each vertex sits below its neighbours."""
    V, F = np.asarray(V, dtype=np.float64), np.asarray(F)
    n = outward_normals(V, F)
    depth = np.maximum(0.0, -((V - _neighbour_mean(V, F)) * n).sum(axis=1))
    for _ in range(spread):                                       # widen the crease a little
        depth = 0.5 * depth + 0.5 * _neighbour_mean(depth[:, None], F)[:, 0]
    ref = np.percentile(depth, 97) + 1e-9
    return np.clip(1.0 - strength * np.clip(depth / ref, 0.0, 1.0), 0.0, 1.0)


def edge_alpha(V, F, width_mm=6.0):
    """(N,) opacity: 0 on the mesh's longest boundary loop (the mask's cut edge), rising
    to 1 at width_mm from it, so the edge dissolves into the background."""
    from scipy.spatial import cKDTree
    from flame.hybrid import _boundary_loops
    loops = _boundary_loops(F)
    if not loops:
        return np.ones(len(V))
    border = max(loops, key=len)
    d = cKDTree(np.asarray(V)[border]).query(V)[0]
    t = np.clip(d / width_mm, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _value_noise(P, scale, seed):
    """Smooth 3D value noise at P (n,3) with features of `scale` mm, and its gradient."""
    rng = np.random.default_rng(seed)
    table = rng.random(64 ** 3)
    q = P / scale

    def val(x):
        i = np.floor(x).astype(np.int64)
        f = x - i
        f = f * f * (3 - 2 * f)
        out = 0.0
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    idx = ((i[:, 0] + dx) % 64) * 4096 + ((i[:, 1] + dy) % 64) * 64 + (i[:, 2] + dz) % 64
                    w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * \
                        (f[:, 2] if dz else 1 - f[:, 2])
                    out = out + w * table[idx]
        return out

    e = 0.25
    g = np.stack([(val(q + e * np.eye(3)[k]) - val(q - e * np.eye(3)[k])) / (2 * e) for k in range(3)], axis=1)
    return g


def _pore_normals(n, P, seed=7):
    for (scale, amp), s in zip(zip(PORE_MM, PORE_AMP), (seed, seed + 1)):
        g = _value_noise(P, scale, s)
        g -= (g * n).sum(axis=1, keepdims=True) * n                 # keep it in the tangent plane
        n = n - amp * g
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return n


def render_skin(V, F, uv, tex, cam, background, lights=STUDIO, gloss=None, ao=None, alpha=None,
                pores=True, ssaa=2):
    """(H,W,3) uint8 lit render. gloss: per face 0..1 (1 = wet eye gloss); ao, alpha: per
    vertex in [0,1]; background: (H,W,3) uint8 at the camera's size."""
    from flame.raster import sample
    V, F = np.asarray(V, dtype=np.float64), np.asarray(F)
    bg = np.asarray(background)
    if ssaa > 1:
        big = cam.scaled(ssaa)
        bgb = np.repeat(np.repeat(bg, ssaa, axis=0), ssaa, axis=1)
        img = render_skin(V, F, uv, tex, big, bgb, lights, gloss, ao, alpha, pores, 1).astype(np.float64)
        H, W = cam.height, cam.width
        img = img[:H * ssaa, :W * ssaa].reshape(H, ssaa, W, ssaa, 3).mean(axis=(1, 3))
        return np.clip(np.round(img), 0, 255).astype(np.uint8)

    out = srgb_to_linear(bg[:cam.height, :cam.width])
    _, fid, bary = zbuffer(V, F, cam)
    hit = fid >= 0
    if not hit.any():
        return np.clip(np.round(linear_to_srgb(out)), 0, 255).astype(np.uint8)
    f, b = fid[hit], bary[hit]
    tri = F[f]
    P = np.einsum("nk,nkj->nj", b, V[tri])
    vn = outward_normals(V, F)
    n = np.einsum("nk,nkj->nj", b, vn[tri])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    eye = -np.asarray(cam.R).T @ np.asarray(cam.t)                  # camera centre, fit frame
    v = eye - P
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    back = (n * v).sum(axis=1) < 0
    n[back] *= -1                                                  # seen from inside: shade the side we see
    g = np.zeros(len(f)) if gloss is None else np.asarray(gloss, dtype=np.float64)[f]
    if pores:
        n = np.where((g > 0.5)[:, None], n, _pore_normals(n, P))

    tuv = np.einsum("nk,nkj->nj", b, np.asarray(uv)[tri])
    alb = srgb_to_linear(sample(tex, tuv)[:, :3])
    occ = np.ones(len(f)) if ao is None else np.einsum("nk,nk->n", b, np.asarray(ao)[tri])
    col = AMBIENT * alb * occ[:, None] * (0.6 + 0.4 * np.clip(n[:, 1:2] * 0.5 + 0.5, 0, 1))
    for d, c, k in lights:
        L = np.asarray(d, dtype=np.float64) / np.linalg.norm(d)
        c = np.asarray(c, dtype=np.float64) * k
        ndl = n @ L
        lam = np.clip(ndl, 0.0, 1.0)
        wrap = np.clip((ndl + WRAP) / (1 + WRAP), 0.0, 1.0)
        diff = alb * (lam[:, None] + SSS_TINT * (wrap - lam)[:, None])
        h = L + v
        h /= np.linalg.norm(h, axis=1, keepdims=True)
        ndh = np.clip((n * h).sum(axis=1), 0.0, 1.0)
        fres = F0 + (1 - F0) * (1 - np.clip((v * h).sum(axis=1), 0, 1)) ** 5
        e_s, k_s = SKIN_SPEC
        e_e, k_e = EYE_SPEC
        spec = (1 - g) * k_s * (e_s + 2) / (8 * np.pi) * ndh ** e_s + g * k_e * (e_e + 2) / (8 * np.pi) * ndh ** e_e
        spec = spec * fres * lam / 0.05                             # Fresnel normalised to ~1 at 0.05
        col = col + c * (diff * occ[:, None] ** 0.5 + (spec * occ)[:, None] * 0.05)
    col = _tonemap(col * EXPOSURE)
    a = np.ones(len(f)) if alpha is None else np.einsum("nk,nk->n", b, np.asarray(alpha)[tri])
    pix = out[hit]
    out[hit] = col * a[:, None] + pix * (1 - a[:, None])
    return np.clip(np.round(linear_to_srgb(out)), 0, 255).astype(np.uint8)
