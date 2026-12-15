"""How healthy are the tetrahedra Ziva builds from a written rest? (mayapy, Ziva licence; one Maya job at a time)

    mayapy rig/tet_health.py [SCENE.mb] [--label NAME]

pipeline/verify.py counts inverted surface triangles per body, a proxy: Ziva rebuilds each tissue's tets from its rest
mesh (cacheTetMesh False). This reads the tets themselves. zQuery has no tet flag, but each zTet's `oMesh` plug holds
the tet mesh as mesh data after a frame is evaluated (rig/tet_probe.py found 70 vertices and 696 polygons on zTet1, i.e.
174 tets of 4 triangles each). The polygons are grouped back into tets (4 faces sharing 4 vertices), then per body:

  tets, vertices          the size of the tet mesh (tetSize decides it)
  inverted                tets whose outward-wound faces give a negative volume (a tet turned inside out)
  slivers                 tets whose volume is under 2% of that of a regular tet with the same mean edge
  quality                 median and 5th percentile of 6*sqrt(2)*V / l_rms^3 (1 = regular, 0 = flat)

Run it on the untouched lab scene for the baseline and on each written scene (rig/write_rest.py --save ID), then
compare the bodies. Written to runs/<label>/tet_health/<run>/metrics.json.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import io as cio                             # noqa: E402
from rig import _maya as M                             # noqa: E402

SLIVER_FRAC = 0.02


def tets_from_mesh(points, polys):
    """polys: (P,3) vertex triples. -> (T,4,3) face triples, four per tet, or None if the faces do not group into
    tets (4 consecutive faces sharing exactly 4 vertices). The face winding is kept: it carries the orientation."""
    polys = np.asarray(polys).reshape(-1, 3)
    if len(polys) % 4:
        return None
    groups = polys.reshape(-1, 4, 3)
    for g in groups:
        if len(np.unique(g)) != 4:
            return None
    return groups


def tet_stats(points, groups):
    """Signed volume of a tet from its four outward-wound faces (divergence theorem: the sum of det(a, b, c) / 6 about
    the tet's own centroid); negative = turned inside out. Quality 6*sqrt(2)*V / l_rms^3 (1 regular, 0 flat)."""
    pts = np.asarray(points, dtype=np.float64)
    fv = pts[groups]                                                      # (T,4,3,3)
    centre = fv.reshape(len(groups), -1, 3).mean(axis=1)[:, None, None, :]
    a, b, c = (fv - centre)[:, :, 0], (fv - centre)[:, :, 1], (fv - centre)[:, :, 2]
    v = np.einsum("tfj,tfj->t", a, np.cross(b, c)) / 6.0
    uniq = np.stack([np.unique(g) for g in groups])                       # (T,4)
    p = pts[uniq]
    edges = np.stack([p[:, i] - p[:, j] for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))], axis=1)
    l_rms = np.sqrt((edges ** 2).sum(axis=2).mean(axis=1))
    regular = l_rms ** 3 / (6.0 * np.sqrt(2.0))
    quality = v / np.maximum(regular, 1e-12)
    return {"tets": int(len(v)), "vertices": int(len(pts)), "inverted": int((v < 0).sum()),
            "slivers": int(((v >= 0) & (v < SLIVER_FRAC * regular)).sum()),
            "quality_median": float(np.median(quality)), "quality_p05": float(np.percentile(quality, 5)),
            "volume_sum": float(v[v > 0].sum()), "volume_inverted": float(-v[v < 0].sum())}


def body_of(t):
    cmds = M.cmds
    src = cmds.listConnections(t + ".input[0].inputGeometry") or []
    return M.short(src[0]).replace("ShapeOrig", "") if src else t


def read_tets(t):
    import maya.api.OpenMaya as om
    sel = om.MSelectionList()
    sel.add(t)
    plug = om.MFnDependencyNode(sel.getDependNode(0)).findPlug("oMesh", False)
    fn = om.MFnMesh(plug.asMObject())
    # the mesh is plug data, not a DAG node: no space argument, and per-polygon queries rather than getVertices()
    pts, polys = None, []
    for attempt_ in ("getPoints", "getRawPoints"):
        try:
            if attempt_ == "getPoints":
                pts = np.array([(p.x, p.y, p.z) for p in fn.getPoints()])
            else:
                raw = fn.getRawPoints()
                pts = np.array([[raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]] for i in range(fn.numVertices)])
            break
        except Exception:
            continue
    if pts is None:
        raise RuntimeError("points of the tet mesh unreadable")
    for i in range(fn.numPolygons):
        polys.append(list(fn.getPolygonVertices(i)))
    ok = all(len(p) == 3 for p in polys)
    return pts, np.asarray(polys, dtype=np.int64) if ok else None


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    label = "template"
    if "--label" in args:
        i = args.index("--label")
        label = args[i + 1]
        del args[i:i + 2]
    scene = args[0] if args else None
    with cio.RunDir(label, "tet_health", "rig/tet_health.py") as run:
        M.boot()
        M.check_licence()
        M.open_scene(scene)
        cmds = M.cmds
        tets_nodes = M.ziva_nodes("zTet")
        for t in tets_nodes:                                           # touch the plug first, as rig/tet_probe.py did: that is
            try:                                                        # what makes the solver build its tets
                cmds.getAttr(t + ".oMesh")
            except Exception:
                pass
        cmds.currentTime(1)
        bodies = {}
        for t in M.ziva_nodes("zTet"):
            try:
                cmds.dgeval(t + ".oMesh")
                pts, polys = read_tets(t)
                tets = tets_from_mesh(pts, polys) if polys is not None else None
                bodies[body_of(t)] = tet_stats(pts, tets) if tets is not None else {"error": "faces do not group into tets",
                                                                                   "vertices": int(len(pts))}
            except Exception as exc:                                       # a body that cannot be read is data
                import traceback
                bodies[body_of(t)] = {"error": repr(exc), "traceback": traceback.format_exc()}
        run.metrics.update({"scene": scene or "lab scene", "label": label, "bodies": bodies,
                            "total_tets": int(sum(b.get("tets", 0) for b in bodies.values())),
                            "total_inverted": int(sum(b.get("inverted", 0) for b in bodies.values())),
                            "total_slivers": int(sum(b.get("slivers", 0) for b in bodies.values()))})
        print("{0:<42} {1:>6} {2:>9} {3:>8} {4:>9} {5:>8}".format("body", "tets", "inverted", "slivers", "q median", "q p05"))
        for k, b in sorted(bodies.items(), key=lambda kv: -kv[1].get("inverted", 0)):
            if "error" in b:
                print("{0:<42} {1}".format(k, b["error"]))
            else:
                print("{0:<42} {1:>6} {2:>9} {3:>8} {4:>9.3f} {5:>8.3f}".format(k, b["tets"], b["inverted"], b["slivers"], b["quality_median"], b["quality_p05"]))
        print("total: {0} tets, {1} inverted, {2} slivers".format(run.metrics["total_tets"], run.metrics["total_inverted"], run.metrics["total_slivers"]))
        print("run folder:", run.path)


if __name__ == "__main__":
    main()
