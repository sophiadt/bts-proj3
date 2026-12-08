"""The still body under a head splat: in a record capture the head turns but the neck base, shirt
and shoulders stay put, so they can't be part of the (rigid) head splat. They are taken from the
reference frame alone, as a depth mesh textured with that frame's photo, in the splat's world frame
(the reference camera's), and drawn under the splat.
"""
import numpy as np
from scipy import ndimage

from splat import prep

HEAD_OVERLAP_PX = 3          # depth pixels the body reaches under the head mask
BODY_JUMP_MM = 45.0          # inside the body the only big jump is jaw to neck, which must stay closed


def body_mask(depth, head, near_m, reach_m=0.35):
    """(h,w) bool: the largest piece of depth within reach_m behind near_m (the face's depth),
    outside the head mask."""
    d = np.asarray(depth, float)
    m = np.isfinite(d) & (d > 0.1) & (d < near_m + reach_m) & ~head
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    if n == 0:
        return m
    return lab == (1 + np.argmax(ndimage.sum(m, lab, range(1, n + 1))))


def smooth_depth(depth, keep, sigma_px=2.0):
    """Depth averaged over kept pixels only (no bleeding across the outline): the phone's depth
    has row-wise noise that shows as ripples on a flat shirt."""
    d = np.where(keep, np.nan_to_num(np.asarray(depth, float)), 0.0)
    w = keep.astype(float)
    sm = ndimage.gaussian_filter(d, sigma_px) / np.maximum(ndimage.gaussian_filter(w, sigma_px), 1e-6)
    return np.where(keep, sm, depth)


def depth_mesh(depth, K, keep, step=2, max_jump_mm=15.0):
    """Grid mesh of the kept depth pixels (every `step`): -> (V (n,3) mm camera frame, F, uv (n,2)
    in [0,1], v up, i.e. the photo's coordinates). No triangle spans a depth jump."""
    P, ok = prep.unproject(depth, K)
    ok &= np.asarray(keep, bool)
    h, w = ok.shape
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    g = ok[ys, xs]
    idx = -np.ones(g.shape, np.int64)
    idx[g] = np.arange(g.sum())
    V = P[ys, xs][g]
    uv = np.stack([xs[g] / (w - 1), 1.0 - ys[g] / (h - 1)], axis=1)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    F = np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])
    F = F[(F >= 0).all(axis=1)]
    z = V[F][:, :, 2]
    return V, F[(z.max(axis=1) - z.min(axis=1)) < max_jump_mm], uv


def render_body(V, F, uv, photo, cam, feather_px=3.0):
    """-> (rgb (H,W,3) 0..1, alpha (H,W)) of the body mesh, unlit (the photo carries the light)."""
    from flame.raster import render_textured, zbuffer
    img = render_textured(V, F, uv, F, photo, cam, background=(0, 0, 0)) / 255.0
    _, fid, _ = zbuffer(V, F, cam)
    inside = ndimage.binary_erosion(fid >= 0, iterations=int(round(feather_px)))
    alpha = ndimage.gaussian_filter(inside.astype(float), feather_px)
    return img, alpha


def _reference(capture, dataset):
    import json
    from pathlib import Path
    from PIL import Image
    from pipeline import capture as cap
    rec = prep.load_record(cap.resolve_capture(capture))
    ref_name = json.loads((Path(dataset) / "prep_report.json").read_text())["reference"]
    f = next(fr for fr in rec["frames"] if fr["name"] == ref_name)
    Kd = rec["K_rgb"].copy()
    Kd[:2] *= rec["depth_wh"][0] / rec["rgb_wh"][0]
    depth = prep._read_depth(f["depth"], rec["depth_wh"])
    a = Image.open(Path(dataset) / "images" / (ref_name + ".png")).getchannel("A")
    head = np.asarray(a.resize(rec["depth_wh"], Image.BILINEAR)) > 40
    near = float(np.nanmedian(depth[head & np.isfinite(depth) & (depth > 0.1)]))
    return f, Kd, depth, head, near, np.asarray(Image.open(f["rgb"]).convert("RGB"))


def from_capture(capture, dataset, step=2):
    """Body mesh of a record capture's reference frame, cut against that frame's head mask in the
    splat dataset. -> (V mm, F, uv, photo uint8)."""
    f, Kd, depth, head, near, photo = _reference(capture, dataset)
    # the body runs a little under the head's outline, so no gap opens at the chin
    keep = body_mask(depth, ndimage.binary_erosion(head, iterations=HEAD_OVERLAP_PX), near)
    V, F, uv = depth_mesh(smooth_depth(depth, keep), Kd, keep, step=step, max_jump_mm=BODY_JUMP_MM)
    return V, F, uv, photo


def reference_photo(capture, dataset, grow_frac=0.025):
    """-> (photo uint8 (H,W,3), person (H,W) bool): the reference frame and where the person is
    (head and body, grown a little), for taking the room out of it."""
    from PIL import Image
    f, Kd, depth, head, near, photo = _reference(capture, dataset)
    d = np.asarray(depth, float)
    near_all = np.isfinite(d) & (d > 0.05) & (d < near + 0.45)            # anything as near as the person
    person = ndimage.binary_fill_holes(head | body_mask(depth, np.zeros_like(head), near) | near_all)
    grow = max(1, int(grow_frac * max(person.shape)))
    person = ndimage.binary_dilation(person, iterations=grow)
    big = Image.fromarray((person * 255).astype(np.uint8)).resize(photo.shape[1::-1], Image.BILINEAR)
    return photo, np.asarray(big) > 60
