"""Re-render a finished hybrid run with the skin shader (no refit; seconds).

    python flame/beauty.py runs/s01/hybrid/<run> [--delight 0.8] [--no-pores]

Reads outputs/skin_display.obj + skin_texture.png, writes views/beauty_turntable.png
and views/beauty_front.png.
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np                                               # noqa: E402
from PIL import Image                                            # noqa: E402
from scipy.sparse import coo_matrix                              # noqa: E402
from scipy.sparse.csgraph import connected_components            # noqa: E402

from flame import assets, shade                                  # noqa: E402
from flame.fit_head import _orbit_camera                         # noqa: E402

LAB_SKIN_VERTS = 15905
YAWS = (-60, -30, 0, 30, 60)


def load_display(path):
    """-> (V, F, uv per vertex) from a skin_display.obj written by flame/hybrid.py."""
    V = np.array([[float(x) for x in ln.split()[1:4]] for ln in open(path) if ln.startswith("v ")])
    uv_t, uvf, F = assets.load_uv(path)
    uv = np.zeros((len(V), 2))
    uv[F.ravel()] = uv_t[uvf.ravel()]
    return V, F, uv


def eye_gloss(V, F, n_lab=LAB_SKIN_VERTS):
    """(len(F),) 1 on the eye caps, else 0. Caps are the faces using appended vertices;
    of their connected pieces the lowest (the mouth) stays matte."""
    cap = np.nonzero((F >= n_lab).any(axis=1))[0]
    g = np.zeros(len(F))
    if not len(cap):
        return g
    Fc = F[cap]
    e = np.vstack([Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V)))
    _, lab = connected_components(A, directed=False)
    piece = lab[Fc[:, 0]]
    ids = np.unique(piece)
    heights = {i: V[Fc[piece == i]].reshape(-1, 3)[:, 1].mean() for i in ids}
    mouth = min(heights, key=heights.get)
    g[cap[piece != mouth]] = 1.0
    return g


def backdrop(h, w):
    t = np.linspace(0.0, 1.0, h)[:, None]
    x = np.linspace(-1.0, 1.0, w)[None, :]
    g = 70 - 38 * t ** 1.1 - 10 * x ** 2
    return np.ascontiguousarray(np.broadcast_to(np.clip(g, 0, 255)[..., None], (h, w, 3))).astype(np.uint8)


def render(V, F, uv, tex, delight=0.8, pores=True, yaws=YAWS, size=(600, 800)):
    tex = shade.delight(tex, strength=delight) if delight > 0 else tex
    ao = shade.cavity(V, F)
    alpha = shade.edge_alpha(V, F)
    gloss = eye_gloss(V, F)
    centre = V[:LAB_SKIN_VERTS].mean(axis=0)
    frames = []
    for y in yaws:
        cam = _orbit_camera(centre, y, size=size)
        frames.append(shade.render_skin(V, F, uv, tex, cam, backdrop(cam.height, cam.width), gloss=gloss, ao=ao,
                                        alpha=alpha, pores=pores))
    return frames


def rebake(run, tex_size=2048, **bake_kw):
    """Bake the run's display mesh again from its capture's photos (cameras from its saved
    FLAME fit), with flame/hybrid.py's bake settings unless bake_kw overrides them.
    -> (texture uint8, report)."""
    import json
    from flame import hybrid, texture
    from flame.fit import FlameFit
    from flame.model import find_flame_files, load_flame
    from pipeline import capture as cap
    run = Path(run)
    cid = json.loads((run / "metrics.json").read_text())["metrics"]["capture"]
    views = cap.load_capture(cap.resolve_capture(cid))
    V, F, uv = load_display(run / "outputs" / "skin_display.obj")
    files = find_flame_files()
    model = load_flame(files["model"])
    emb = assets.load_mp_embedding(files["mp_embedding"])
    fit = FlameFit.from_npz(run / "outputs" / "flame_fit.npz")
    cams, regions = {}, {}
    for name, view in views.items():
        img = texture.load_rgb(view)
        cams[name] = (texture.rgb_camera(view, fit.verts, model.faces, emb, width=img.shape[1],
                                         height=img.shape[0]), img)
        regions[name] = texture.face_region_px(view, cams[name][0])
    kw = dict(select="best", priority=hybrid.VIEW_PRIORITY, match_colour=True)
    kw.update(bake_kw)
    return texture.bake(V, F, uv, F, cams, size=tex_size, regions=regions, **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="a runs/<subject>/hybrid/<stamp> folder")
    ap.add_argument("--delight", type=float, default=0.8)
    ap.add_argument("--no-pores", action="store_true")
    ap.add_argument("--rebake", action="store_true",
                    help="bake the texture again with the current settings first (outputs/skin_texture_rebake.png)")
    a = ap.parse_args(argv)
    run = Path(a.run)
    V, F, uv = load_display(run / "outputs" / "skin_display.obj")
    if a.rebake:
        tex, rep = rebake(run)
        Image.fromarray(tex).save(run / "outputs" / "skin_texture_rebake.png")
        print("rebaked; colour gains", rep.get("colour_gains"))
    else:
        tex = np.asarray(Image.open(run / "outputs" / "skin_texture.png").convert("RGB"))
    frames = render(V, F, uv, tex, delight=a.delight, pores=not a.no_pores)
    (run / "views").mkdir(exist_ok=True)
    Image.fromarray(np.concatenate(frames, axis=1)).save(run / "views" / "beauty_turntable.png")
    Image.fromarray(frames[len(frames) // 2]).save(run / "views" / "beauty_front.png")
    print("written to", run / "views")


if __name__ == "__main__":
    main()
