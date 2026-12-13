"""Is the streaky look the mesh or the viewer? (mayapy or any Python with numpy, scipy, matplotlib, Pillow)

    $MP tools/shading_check.py <capture id> [--fit NAME.npz ...]

Renders the untouched lab skin (at the person's size) and the saved fit with the same renderer, camera and
lighting as tools/reproject.py, each shaded two ways: flat (every triangle by its own normal, which makes a
mesh read as brush strokes) and smooth (per-vertex normals interpolated across triangles, as a viewport
shows a mesh), and under the camera light and a raking light. If the lab skin shows the same streaks as the
fit, the cause is the shading, not the geometry. The numbers are the image's high-pass energy inside the
face (luminance minus its 3 px blur, RMS in grey levels): the visible mesh texture, one figure per image.

Written to runs/<id>/shading/<run>/: metrics.json, views/shading.png.
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                               # noqa: E402
from scipy.ndimage import gaussian_filter                        # noqa: E402

import config                                                    # noqa: E402
import reproject as rp                                           # noqa: E402
from core import io as cio                                       # noqa: E402
from pipeline import capture as cap                              # noqa: E402
from pipeline import fixture as fx                               # noqa: E402
from pipeline import mouth, rigid                                # noqa: E402

LIGHTS = {"camera light": (0.0, 0.0, 1.0), "raking light": (-0.6, -0.5, 1.0)}


def texture_energy(img, mask, sigma=3.0):
    """RMS of the luminance high-pass (grey levels) over the interior of the mask."""
    from scipy.ndimage import binary_erosion
    lum = img.astype(np.float64).mean(axis=2)
    hp = lum - gaussian_filter(lum, sigma)
    inner = binary_erosion(mask, iterations=8)
    return float(np.sqrt(np.mean(hp[inner] ** 2))) if inner.any() else None


def run(capture_arg, fits=None, view_name="front", scale=0.5, flat=True):
    folder = cap.resolve_capture(capture_arg)
    cid = cap.capture_id(folder)
    views = cap.load_capture(folder)
    view = views[view_name]
    lab, F0 = mouth.load_lab_mesh(fx.SKIN)
    fixture = fx.load_fixture()
    sub = Path(config.template_export_dir()) / "subjects" / cid / "skin_fit_output.npz"
    skins = {}
    with np.load(sub) as z:
        skins["fit"] = (z["vertices"].astype(np.float64), z["faces"].astype(np.int64))
    for p in fits or []:
        with np.load(p) as z:
            skins[Path(p).stem] = (z["vertices"].astype(np.float64), np.asarray(z["faces"], dtype=np.int64))
    with cio.RunDir(cid, "shading", "tools/shading_check.py") as run_:
        from PIL import Image
        W0, H0 = Image.open(folder / (view.prefix + "rgb.jpg")).size
        W, H = int(round(W0 * scale)), int(round(H0 * scale))
        al = rigid.align(lab, fixture, cap.to_template(view.landmarks), view.valid)
        cam = rp.camera_from_alignment(al["R"], al["t"], rp.photo_K(view.meta, W), W, H)
        # the lab skin at the person's size, in the fit frame: scale about the origin (as X0 = s * V)
        from pipeline import merge_views
        s = merge_views.merge(views, fixture, lab)["scale"]
        meshes = {"lab skin (untouched, at this size)": (s * lab, F0)}
        meshes.update({"fitted skin" if k == "fit" else k: v for k, v in skins.items()})
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = [(sm, lt) for lt in LIGHTS for sm in ((False, True) if flat else (True,))]
        fig, axes = plt.subplots(len(meshes), len(cols), figsize=(3.4 * len(cols), 4.6 * len(meshes)), squeeze=False)
        energy = {}
        crop = None
        for r, (name, (V, F)) in enumerate(meshes.items()):
            for c, (sm, lt) in enumerate(cols):
                img, mask, _d = rp.render(V, F, cam, smooth=sm, light=LIGHTS[lt])
                if crop is None:
                    ys, xs = np.nonzero(mask)
                    crop = (ys.min(), ys.max(), xs.min(), xs.max())
                y0, y1, x0, x1 = crop
                e = texture_energy(img, mask)
                energy.setdefault(name, {})["{0}, {1}".format("smooth" if sm else "flat", lt)] = e
                axes[r, c].imshow(rp.upright(img[y0:y1, x0:x1]))
                axes[r, c].axis("off")
                axes[r, c].set_title("{0}\n{1} shading, {2}\nmesh texture {3:.2f}".format(name, "smooth" if sm else "flat", lt, e), fontsize=7.5)
        fig.tight_layout()
        fig.savefig(run_.path / "views" / "shading.png", dpi=75)
        plt.close(fig)
        run_.metrics.update({"capture": cid, "scale": float(s), "mesh_texture_rms_grey_levels": energy})
        for name, d in energy.items():
            print("{0}".format(name))
            for k, v in d.items():
                print("   {0:<24} {1:.2f}".format(k, v))
        print("figure:", run_.path / "views" / "shading.png")
        return energy


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture")
    ap.add_argument("--fit", nargs="*", help="more .npz skins with 'vertices' and 'faces' (e.g. ablation outputs)")
    ap.add_argument("--smooth-only", action="store_true", help="skip the flat-shaded columns")
    args = ap.parse_args(argv)
    run(args.capture, args.fit, flat=not args.smooth_only)


if __name__ == "__main__":
    main()
