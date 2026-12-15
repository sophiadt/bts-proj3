"""Skin-scale detail from the photo, as shading only. (mayapy or any Python with numpy, scipy, matplotlib, Pillow)

    $MP tools/skin_detail.py <capture id> [--strength 1.0] [--sigma-fine 1.5] [--sigma-broad 6.0]

The fitted mesh keeps about half of a feature at 9 mm wide and under 10% below 4 mm, so pores, fine wrinkles and
blemishes cannot live in it. Film and game faces get that realism from normal maps, not geometry. This is the first,
screen-space version: the saved fit is rendered through the capture's own camera (tools/reproject.py), a bump field is
taken from the photo's fine-scale luminance (a difference of Gaussians, the broad lighting gradient left out), and the
render's normals are perturbed by it before shading. Shown under the capture's light direction and under a different one.

THIS IS SHADING, NOT MEASUREMENT. Nothing here adds accuracy to the asset. And the field is derived from the photo's own
lighting: a pore reads dark because of occlusion and the capture's light, and perturbing the normals from that darkens it a
second time. It therefore looks right under the light the photo was taken in and is wrong by construction under any other
(the detail does not move with the light, as a real pore's shadow would). The second-light panels show that failure on
purpose. A UV-space map for the lab skin waits on a UV export (the lab skin's UVs live in the Maya scene).

Writes runs/<id>/skin_detail/<run>/: views/skin_detail.png and metrics.json.
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                               # noqa: E402
from PIL import Image                                            # noqa: E402
from scipy.ndimage import gaussian_filter                        # noqa: E402

import config                                                    # noqa: E402
import reproject as rp                                           # noqa: E402
import widths as wd                                              # noqa: E402
from core import io as cio                                       # noqa: E402
from flame.raster import Camera, zbuffer, vertex_normals          # noqa: E402
from pipeline import canonical as mp                             # noqa: E402

SKIN = np.array([0.80, 0.66, 0.58])


def render_normals(X, F, cam):
    """Smooth per-pixel normals (camera frame, facing the camera) and the coverage mask."""
    Xc = cam.to_cam(X)
    flat = Camera(K=cam.K, R=np.eye(3), t=np.zeros(3), width=cam.width, height=cam.height)
    _d, fid, bary = zbuffer(Xc, F, flat)
    mask = fid >= 0
    vn = vertex_normals(Xc, F)
    n = np.zeros((cam.height, cam.width, 3))
    nn = np.einsum("nk,nkj->nj", bary[mask], vn[F[fid[mask]]])
    nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12
    nn[nn[:, 2] > 0] *= -1.0                                           # face the camera (z points away from it)
    n[mask] = nn
    return n, mask


def fine_bump(photo_rgb, sigma_fine, sigma_broad):
    """Fine-scale luminance, difference of Gaussians, scaled by the local contrast so a dark patch of skin does not exaggerate it.
    Positive = brighter than its surroundings. The broad lighting gradient (everything coarser than sigma_broad) is removed."""
    lum = photo_rgb.astype(np.float64).mean(axis=2) / 255.0
    dog = gaussian_filter(lum, sigma_fine) - gaussian_filter(lum, sigma_broad)
    local = np.sqrt(gaussian_filter(dog ** 2, 3.0 * sigma_broad)) + 1e-3
    return dog / local


def perturb(n, bump, strength):
    """Tilt the normals by the bump field: dark fine detail becomes a dent (the surface falls away where it reads dark)."""
    gy, gx = np.gradient(gaussian_filter(-bump, 0.7))                  # height = -bump; image rows go down
    m = np.stack([-gx * strength, -gy * strength, np.zeros_like(gx)], axis=2)
    out = n + m * 0.5
    out /= np.linalg.norm(out, axis=2, keepdims=True) + 1e-12
    return out


def shade(n, mask, light):
    L = np.asarray(light, dtype=np.float64)
    L = L / np.linalg.norm(L)
    img = np.zeros(n.shape)
    s = 0.30 + 0.70 * np.clip(-(n @ L), 0, 1)                          # normals face -z; the light points toward the surface
    img[mask] = (SKIN[None, :] * 255.0 * s[mask][:, None])
    return np.clip(img, 0, 255).astype(np.uint8)


def run(capture_arg, strength=2.0, sigma_fine=1.5, sigma_broad=6.0, scale=0.5):
    setup = wd.capture_setup(capture_arg, scale=scale)
    cid, cam, F = setup["cid"], setup["cam"], setup["F"]
    with np.load(Path(config.template_export_dir()) / "subjects" / cid / "skin_fit_output.npz") as z:
        X = z["vertices"].astype(np.float64)
    with cio.RunDir(cid, "skin_detail", "tools/skin_detail.py") as run_:
        n, mask = render_normals(X, F, cam)
        photo = np.asarray(setup["photo"].resize((cam.width, cam.height), Image.LANCZOS))
        from scipy.ndimage import distance_transform_edt
        bump = fine_bump(photo, sigma_fine, sigma_broad) * np.clip(distance_transform_edt(mask) / 12.0, 0.0, 1.0)   # none at the silhouette
        n2 = perturb(n, bump, strength)
        lights = {"the capture's light (from the camera)": (0.0, 0.0, 1.0), "a different light (from the upper left, raking)": (0.7, 0.6, 0.5)}
        lm_px = setup["lm_px"]
        ov = lm_px[[i for i in mp.FACE_OVAL if setup["lm_valid"][i]]]
        lo, hi = ov.min(axis=0), ov.max(axis=0)
        pad = 0.12 * (hi - lo)
        x0, y0 = np.maximum(lo - pad, 0).astype(int)
        x1, y1 = np.minimum(hi + pad, [cam.width, cam.height]).astype(int)

        def crop(a):
            return rp.upright(a[y0:y1, x0:x1])

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 5, figsize=(20, 6.4))
        axes[0].imshow(crop(photo))
        axes[0].set_title("the photo", fontsize=11)
        k = 1
        for name, light in lights.items():
            for label, nn in (("mesh shading only", n), ("+ photo-derived detail", n2)):
                axes[k].imshow(crop(shade(nn, mask, light)))
                axes[k].set_title("{0}\n{1}".format(name, label), fontsize=9)
                k += 1
        for a in axes:
            a.axis("off")
        fig.suptitle("Shading only, not measurement: the detail is taken from the photo's own lighting, so it is right under the capture's light and wrong under another", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(run_.path / "views" / "skin_detail.png", dpi=75)
        plt.close(fig)
        run_.metrics.update({"capture": cid, "strength": strength, "sigma_fine_px": sigma_fine, "sigma_broad_px": sigma_broad,
                             "render_px": [cam.width, cam.height], "bump_rms": float(np.sqrt(np.mean(bump[mask] ** 2))),
                             "note": "shading only; derived from the photo's lighting; wrong under any other light"})
        print("figure:", run_.path / "views" / "skin_detail.png")
        return run_.metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture")
    ap.add_argument("--strength", type=float, default=2.0)
    ap.add_argument("--sigma-fine", type=float, default=1.5)
    ap.add_argument("--sigma-broad", type=float, default=6.0)
    args = ap.parse_args(argv)
    run(args.capture, args.strength, args.sigma_fine, args.sigma_broad)


if __name__ == "__main__":
    main()
