"""A trained head splat put on FLAME: fit FLAME to the recording's reference frame (the splat's
world frame), bind every splat to its nearest FLAME triangle, then pose FLAME and the splats follow.

    python splat/avatar.py <splat.ply> <capture id or folder> <dataset folder> <out folder>

Writes flame_record_fit.npz (cached), combined_*.png (clay FLAME under the splat, from recorded
angles) and jaw_*.png (FLAME's jaw opened, splats following).
"""
import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np                                               # noqa: E402

from splat import bind, render                                   # noqa: E402

FACE_REACH_MM = 12.0        # depth points used for the FLAME fit: within this of a face landmark
JAW_RAD = (0.0, 0.12, 0.25)
M_PER_MM = 1e-3


def fit_flame_to_record(capture):
    """FLAME fitted to the reference frame of a record capture alone, in that frame's camera
    coordinates (mm) -- the splat dataset's world frame times 1000. -> (fit, model)."""
    from flame import assets
    from flame.fit import fit_flame
    from flame.model import find_flame_files, load_flame
    lm, cloud = _reference(capture)
    files = find_flame_files()
    model = load_flame(files["model"])
    emb = assets.load_mp_embedding(files["mp_embedding"])
    return fit_flame(model, emb, lm, np.isfinite(lm).all(axis=1), cloud), model


def align(V, F, src_lm, dst_lm, cloud, iters=300):
    """Similarity (s, R, t) putting mesh (V, F) on a recording: start from its landmarks, then
    match the depth cloud to its closest points on the mesh (trimmed), ICP style."""
    import trimesh
    from core.similarity import similarity_transform
    s, R, t = similarity_transform(np.asarray(src_lm, float), np.asarray(dst_lm, float))
    tm = trimesh.Trimesh(V, F, process=False)
    for _ in range(iters):
        back = (np.asarray(cloud, float) - t) @ R / s                   # cloud in the mesh's frame
        on, dist, _ = trimesh.proximity.closest_point(tm, back)
        keep = dist * s < max(3.0 * np.median(dist * s), 2.0)
        s2, R2, t2 = similarity_transform(on[keep], np.asarray(cloud, float)[keep])
        done = np.abs(s2 - s) < 1e-6 and np.linalg.norm(t2 - t) < 1e-4
        s, R, t = s2, np.asarray(R2), t2
        if done:
            break
    return s, R, t


def place_fit(fit, model, capture):
    """An existing FlameFit (e.g. from a multi-view capture) moved onto a record capture's reference
    frame: shape and expression kept, similarity re-solved from landmarks and depth."""
    from flame import assets
    from flame.fit import FlameFit
    from flame.model import find_flame_files
    emb = assets.load_mp_embedding(find_flame_files()["mp_embedding"])
    lm, cloud = _reference(capture)
    V = fit.scale * model.vertices(shape=fit.shape, expr=fit.expr, pose=fit.pose) @ np.asarray(fit.R).T + fit.t
    ok = np.isfinite(lm[emb.mp_index]).all(axis=1)
    src = assets.embed(V, model.faces, emb)[ok]
    s, R, t = align(V, np.asarray(model.faces), src, lm[emb.mp_index][ok], cloud)
    return FlameFit(scale=fit.scale * s, R=R @ np.asarray(fit.R), t=s * R @ fit.t + t, shape=fit.shape,
                    expr=fit.expr, pose=fit.pose, verts=s * V @ R.T + t)


def _reference(capture):
    """(landmarks (478,3) mm, face depth cloud (N,3) mm) of a record capture's reference frame."""
    from scipy.spatial import cKDTree
    from pipeline import capture as cap
    from splat import prep
    rec = prep.load_record(cap.resolve_capture(capture))
    ref = next(f for f in rec["frames"] if f["lm"] is not None and np.isfinite(f["lm"][list(prep.STABLE_LM)]).all())
    Kd = rec["K_rgb"].copy()
    Kd[:2] *= rec["depth_wh"][0] / rec["rgb_wh"][0]
    P, ok = prep.unproject(prep._read_depth(ref["depth"], rec["depth_wh"]), Kd)
    lm = ref["lm"]
    near, _ = cKDTree(lm[np.isfinite(lm).all(axis=1)]).query(P[ok], distance_upper_bound=FACE_REACH_MM)
    return lm, P[ok][np.isfinite(near)]


def flame_vertices(fit, model, jaw=0.0):
    """The fitted mesh (mm) with FLAME's jaw opened by `jaw` radians."""
    pose = np.array(fit.pose, float).copy()
    pose[2, 0] += jaw
    return fit.scale * model.vertices(shape=fit.shape, expr=fit.expr, pose=pose) @ np.asarray(fit.R).T + fit.t


def clay(V_mm, F, K, R, t, width, height, background):
    """(H,W,3) uint8 grey FLAME, camera given for metres (as the splat's)."""
    from flame import shade
    from flame.raster import Camera
    cam = Camera(K=K, R=R, t=np.asarray(t) / M_PER_MM, width=width, height=height)
    uv = np.zeros((len(V_mm), 2))
    tex = np.full((8, 8, 3), 200, np.uint8)
    return shade.render_skin(V_mm, F, uv, tex, cam, background, pores=False)


def main(argv=None):
    from PIL import Image
    from flame.fit import FlameFit
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ply")
    ap.add_argument("capture")
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--width", type=int, default=600)
    ap.add_argument("--shape-from", help="a flame_fit.npz to take shape and expression from (e.g. a hybrid "
                                          "run on a multi-view capture); default: fit this recording alone")
    ap.add_argument("--frames", nargs="*", default=["frame_00000.png", "frame_00025.png", "frame_00082.png"])
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from flame.model import find_flame_files, load_flame
    cache = out / ("flame_placed_fit.npz" if a.shape_from else "flame_record_fit.npz")
    if cache.exists():
        fit, model = FlameFit.from_npz(cache), load_flame(find_flame_files()["model"])
    elif a.shape_from:
        model = load_flame(find_flame_files()["model"])
        fit = place_fit(FlameFit.from_npz(a.shape_from), model, a.capture)
        fit.to_npz(cache)
    else:
        fit, model = fit_flame_to_record(a.capture)
        fit.to_npz(cache)
    F = np.asarray(model.faces)
    V0 = flame_vertices(fit, model)

    s = render.load_ply(a.ply)
    b = bind.bind(s, V0 * M_PER_MM, F)
    d = np.linalg.norm(s["means"] - bind._frames(V0 * M_PER_MM, F)[0][b.tri], axis=1) / M_PER_MM
    print("splats", len(d), "distance to their triangle (mm) median %.1f, 90%% %.1f" % tuple(np.percentile(d, [50, 90])))

    K, W, H, poses = render.read_colmap(a.dataset)
    f = a.width / W
    Ks = K.copy()
    Ks[:2] *= f
    w, h = a.width, round(H * f)
    bg = np.full((h, w, 3), 41, np.uint8)

    def shot(name, V_mm, splats):
        R, t = poses[name]
        under = clay(V_mm, F, Ks, R, t, w, h, bg)
        img, _ = render.render(splats, Ks, R, t, w, h, background=under / 255.0)
        mesh_only = Image.fromarray(under).rotate(-90, expand=True)
        both = Image.fromarray((img * 255).round().astype(np.uint8)).rotate(-90, expand=True)
        return np.asarray(mesh_only), np.asarray(both)

    tiles = [shot(n, V0, s) for n in a.frames]
    Image.fromarray(np.concatenate([np.concatenate([m for m, _ in tiles], 1),
                                    np.concatenate([c for _, c in tiles], 1)], 0)).save(out / "combined.png")
    print("wrote combined.png", flush=True)

    jaw = []
    for ang in JAW_RAD:
        Vj = flame_vertices(fit, model, jaw=ang)
        jaw.append(shot(a.frames[0], Vj, bind.deform(b, s, Vj * M_PER_MM)))
    Image.fromarray(np.concatenate([np.concatenate([m for m, _ in jaw], 1),
                                    np.concatenate([c for _, c in jaw], 1)], 0)).save(out / "jaw.png")
    print("wrote jaw.png")


if __name__ == "__main__":
    main()
