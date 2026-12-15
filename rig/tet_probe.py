"""Read-only: what can Maya tell us about a zTet's tetrahedra? (mayapy, Ziva licence; one Maya job at a time)

    mayapy rig/tet_probe.py [SCENE.mb]

Ziva rebuilds every tissue's tets from its rest mesh (cacheTetMesh False), so the surface-triangle fold counts in
pipeline/verify.py are a proxy. This asks the scene for the tets themselves: which commands exist (zQuery and its
flags), what each zTet node exposes (outputs, connected zGeo/zTissue), and whether a tet mesh or tet counts can be
read for one tissue. Nothing is saved to the scene. The answer decides how rig/tet_health.py counts inverted tets.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import io as cio                             # noqa: E402
from rig import _maya as M                             # noqa: E402


def attempt(label, fn):
    try:
        v = fn()
        print("  OK  {0}: {1}".format(label, str(v)[:300]))
        return v
    except Exception as exc:
        print("  --  {0}: {1}".format(label, str(exc).strip().splitlines()[0][:200] if str(exc).strip() else repr(exc)))
        return None


def main(argv=None):
    scene = (argv or sys.argv[1:] or [None])[0]
    with cio.RunDir("template", "tet_probe", "rig/tet_probe.py") as run:
        M.boot()
        M.check_licence()
        M.open_scene(scene)
        cmds = M.cmds
        report = {}
        zq = [c for c in dir(cmds) if c.lower().startswith("zq") or "tet" in c.lower()]
        print("commands with zq/tet in the name:", zq)
        report["commands"] = zq
        tets = M.ziva_nodes("zTet")
        print("zTet nodes:", len(tets))
        t = tets[0]
        report["first_tet_node"] = t
        print("attributes of", t, ":", cmds.listAttr(t) and [a for a in cmds.listAttr(t) if a.startswith(("o", "i")) or "tet" in a.lower()])
        print("connections:", cmds.listConnections(t, connections=True, plugs=True))
        if hasattr(cmds, "zQuery"):
            attempt("zQuery -h", lambda: cmds.help("zQuery"))
            for flag in ("tetrahedra", "tetMesh", "tetCount", "numTets", "tetVolume", "tetVolumes"):
                attempt("zQuery {0}".format(flag), lambda f=flag: cmds.zQuery(t, **{f: True}))
        tissues = M.ziva_nodes("zTissue")
        geo = tissues[0] if tissues else None
        attempt("getAttr zTet.oMesh", lambda: cmds.getAttr(t + ".oMesh"))
        attempt("connections of oMesh", lambda: cmds.listConnections(t + ".oMesh", plugs=True))
        attempt("zTet.oGeo type", lambda: cmds.nodeType(cmds.listConnections(t + ".oGeo")[0]))
        # the zGeo node: does it hold tets?
        zg = cmds.listConnections(t + ".iGeo") or []
        if zg:
            print("iGeo source:", zg[0], cmds.nodeType(zg[0]))
            print("its attributes with tet in the name:", [a for a in (cmds.listAttr(zg[0]) or []) if "tet" in a.lower()])
        # evaluate: a mesh plugged to the zTet output may hold tets as polygons
        out = cmds.listConnections(t + ".outputGeometry[0]", plugs=True) or []
        print("outputGeometry[0] ->", out)
        # the API route: a plug's data object, after the solver has evaluated a frame
        def plug_data(attr):
            import maya.api.OpenMaya as om
            sel = om.MSelectionList()
            sel.add(t)
            plug = om.MFnDependencyNode(sel.getDependNode(0)).findPlug(attr, False)
            obj = plug.asMObject()
            info = {"apiType": obj.apiTypeStr}
            if obj.hasFn(om.MFn.kMesh) or obj.hasFn(om.MFn.kMeshData):
                fn = om.MFnMesh(obj)
                info.update(vertices=fn.numVertices, polygons=fn.numPolygons)
            return info
        cmds.currentTime(1)
        cmds.dgeval(t + ".oMesh")
        report["oMesh"] = attempt("API zTet.oMesh data", lambda: plug_data("oMesh"))
        report["iTet"] = attempt("API zTet.iTet data", lambda: plug_data("iTet"))
        run.metrics.update(report)
        print("run folder:", run.path)


if __name__ == "__main__":
    main()
