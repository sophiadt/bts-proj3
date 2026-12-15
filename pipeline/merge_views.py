"""Bring every view of a capture into one fit frame.

Each view is rotated into template axes (capture.to_template) and rigidly
aligned to the template on its own landmarks (rigid.align); the template's
uniform scale comes from the primary (front) view. Turned views are then
refined against the front's dense cloud by trimmed point-to-point ICP, since
the subject cannot be trusted to hold still between shots.

Landmark targets come from the primary view only. Slots it lacks (null or
unreliable depth, mostly the silhouette) stay empty; the turned views' dense
depth covers those parts of the face instead. Filling them from turned views
was tried on the first capture: most fills came from one view with nothing to
check them against, they differed with which views were taken, and they
dragged the cheek skin by up to 45 mm into a crease.
"""

import numpy as np
from scipy.spatial import cKDTree

from pipeline import capture as cap
from pipeline import nonrigid, rigid

ICP_ITERS = 30
ICP_TRIM_MM = 4.0
FRONT_COVER_MM = 4.0       # turned-view points this close to the front view's are dropped
BEND_OVERLAP_MM = 6.0      # a turned point this close to the front counts as overlap
BEND_CENTRES = 400
BEND_SMOOTHING = 50.0      # heavy: the bend follows the view's smooth drift, not its noise


def icp(src, dst, iters=ICP_ITERS, trim_mm=ICP_TRIM_MM):
    """Rigid ICP of src onto dst. -> (R, t, rms_mm, overlap_fraction)."""
    tree = cKDTree(dst)
    R, t = np.eye(3), np.zeros(3)
    cur = src.copy()
    rms, frac = np.inf, 0.0
    for k in range(iters):
        d, j = tree.query(cur)
        thr = max(trim_mm, np.percentile(d, 50)) if k < 3 else trim_mm
        ok = d < thr
        if ok.sum() < 100:
            break
        dR, dt = rigid.rigid_transform(cur[ok], dst[j[ok]])
        cur = cur @ dR.T + dt
        R, t = dR @ R, dR @ t + dt
        rms, frac = float(np.sqrt(np.mean(d[ok] ** 2))), float(ok.mean())
    return R, t, rms, frac


def bend_onto(pts, front, front_n, front_tree=None, seed=0):
    """Smoothly bend a turned view's points onto the front view's surface.

    At overlap points the offset to the front, along the front's normal, is
    sampled; a heavily smoothed thin-plate field of it (affine away from the
    overlap) moves every point. -> (points, info)"""
    from scipy.interpolate import RBFInterpolator
    tree = front_tree if front_tree is not None else cKDTree(front)
    d, j = tree.query(pts)
    ov = np.flatnonzero(d < BEND_OVERLAP_MM)
    if len(ov) < 50:
        return pts, {"n_overlap": int(len(ov)), "applied": False}
    off = ((front[j[ov]] - pts[ov]) * front_n[j[ov]]).sum(axis=1)[:, None] * front_n[j[ov]]
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(ov), min(BEND_CENTRES, len(ov)), replace=False)
    field = RBFInterpolator(pts[ov[pick]], off[pick], kernel="thin_plate_spline",
                            smoothing=BEND_SMOOTHING, degree=1)
    shift = field(pts)
    after, _ = tree.query(pts[ov] + shift[ov])
    return pts + shift, {"n_overlap": int(len(ov)), "applied": True,
                         "overlap_median_before_mm": float(np.median(d[ov])),
                         "overlap_median_after_mm": float(np.median(after)),
                         "shift_max_mm": float(np.linalg.norm(shift, axis=1).max())}


def merge(views, fixture, template_skin, stride=2, icp_above_mouth=False):
    """-> dict(scale, landmarks (478,3) fit frame, valid (478,), cloud (M,3),
    cloud_view (M,), per_view {...}).

    icp_above_mouth: register the turned views onto the front using only points above the mouth line (landmark 13),
    so an opening jaw (a different expression, as between two capture sessions) cannot bias the rigid fit. The offset
    of each view to the front at the overlap is reported separately above and below the mouth
    (per_view[name]["overlap_offset_upper_mm"], ["overlap_offset_lower_mm"]): their difference is the jaw mismatch."""
    prim = cap.primary(views)
    per = {}
    clouds, labels = [], []
    lm_fit = {}
    for name, v in views.items():
        lm_t = cap.to_template(v.landmarks)
        cap.check_upright(lm_t)
        al = rigid.align(template_skin, fixture, lm_t, v.valid)
        lm_fit[name] = rigid.to_fit_frame(lm_t, al["R"], al["t"])
        cl = rigid.to_fit_frame(cap.to_template(v.cloud(stride=stride)), al["R"], al["t"])
        per[name] = {"scale": al["scale"], "rms_used_mm": al["rms_used_mm"], "median_used_mm": al["median_used_mm"],
                     "max_used_mm": al["max_used_mm"], "n_used": len(al["used"]), "rejected": al["rejected"],
                     "residual_mm": al["residual_mm"], "n_cloud": len(cl),
                     # the camera (origin of its own frame) in the fit frame
                     "camera_centre": rigid.to_fit_frame(np.zeros((1, 3)), al["R"], al["t"])[0]}
        clouds.append(cl)
        labels.append(name)

    base = clouds[labels.index(prim.name)]
    for k, name in enumerate(labels):
        if name == prim.name or not len(clouds[k]) or not len(base):
            continue
        if icp_above_mouth and np.isfinite(lm_fit[prim.name][13]).all():
            y_cut = lm_fit[prim.name][13][1]
            src_sel = clouds[k][:, 1] > y_cut
            dst_sel = base[:, 1] > y_cut
            R, t, rms, frac = icp(clouds[k][src_sel], base[dst_sel]) if src_sel.sum() > 100 and dst_sel.sum() > 100 else icp(clouds[k], base)
        else:
            R, t, rms, frac = icp(clouds[k], base)
        clouds[k] = clouds[k] @ R.T + t
        lm_fit[name] = lm_fit[name] @ R.T + t
        per[name]["camera_centre"] = per[name]["camera_centre"] @ R.T + t
        per[name]["icp_rms_mm"], per[name]["icp_overlap"] = rms, frac

    lm = lm_fit[prim.name].copy()
    valid = prim.valid.copy()
    # One surface, not two: where the front view already covers the face, the
    # turned views' points are dropped. They agree with the front only to ~1.7
    # mm, and the skin stepping between the two copies left a crease down the
    # cheek where the front view's coverage ends.
    # Rigid ICP leaves each turned view 1.75 mm (median) off the front, the
    # same for both turns, and smoothly varying, so the kept points beyond the
    # front's coverage started off a step from it. Each turned view is bent
    # onto the front first: its offset along the front's normal is measured
    # where the two overlap and spread smoothly over the whole view.
    kp = labels.index(prim.name)
    if len(clouds[kp]):
        front_tree = cKDTree(clouds[kp])
        front_n = nonrigid.orient_toward(clouds[kp], nonrigid.cloud_normals(clouds[kp]),
                                         per[prim.name]["camera_centre"])
        y_mouth = lm_fit[prim.name][13][1] if np.isfinite(lm_fit[prim.name][13]).all() else None
        for k, name in enumerate(labels):
            if k != kp and len(clouds[k]):
                if y_mouth is not None:           # the offset to the front where the two overlap, above and below the mouth
                    d0, j0 = front_tree.query(clouds[k])
                    ov = d0 < BEND_OVERLAP_MM
                    off0 = ((clouds[kp][j0] - clouds[k]) * front_n[j0]).sum(axis=1)
                    for tag, sel in (("upper", ov & (clouds[k][:, 1] > y_mouth)), ("lower", ov & (clouds[k][:, 1] <= y_mouth))):
                        per[name]["overlap_offset_{0}_mm".format(tag)] = float(np.median(off0[sel])) if sel.sum() >= 30 else None
                        per[name]["overlap_n_{0}".format(tag)] = int(sel.sum())
                clouds[k], per[name]["bend"] = bend_onto(clouds[k], clouds[kp], front_n, front_tree)
        for k in range(len(clouds)):
            if k != kp and len(clouds[k]):
                d, _ = front_tree.query(clouds[k])
                per[labels[k]]["n_cloud_beyond_front"] = int((d > FRONT_COVER_MM).sum())
                clouds[k] = clouds[k][d > FRONT_COVER_MM]
    cloud = np.concatenate(clouds) if clouds else np.zeros((0, 3))
    view_of = np.concatenate([np.full(len(c), k) for k, c in enumerate(clouds)]) if clouds else np.zeros(0, int)
    # Normals per view (a view's points only), each oriented toward its camera.
    normals = np.zeros_like(cloud)
    for k, name in enumerate(labels):
        sel = view_of == k
        if sel.sum() >= 3:
            normals[sel] = nonrigid.orient_toward(cloud[sel], nonrigid.cloud_normals(cloud[sel]),
                                                  per[name]["camera_centre"])
    return {"scale": per[prim.name]["scale"], "landmarks": lm, "valid": valid, "cloud": cloud,
            "cloud_normals": normals, "cloud_view": view_of, "view_names": labels, "per_view": per,
            "primary": prim.name}
