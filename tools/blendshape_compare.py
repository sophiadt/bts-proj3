"""Are two capture sessions the same expression? (numpy only)

    python tools/blendshape_compare.py <capture id A> <capture id B>

Before two sessions are merged (tools/merge_captures.py), this says whether the union would be measuring two
anatomies or two expressions. MediaPipe's blendshape scores are saved in every meta.json. Per CLAUDE.md they are
biased for this subject (hooded eyes read as squinting, mouthPucker is high on both), so only the DIFFERENCE between
sessions of the same subject is read, never an absolute score. The jaw and lips are also measured in mm from the
landmarks themselves (as pipeline/neutral_check.py does): inner-lip gap (13-14), nose-to-chin (1-152), outer-eye
width (33-263) for scale. Reported per pose and between the two front views.

Writes runs/<A>/blendshape_compare/<run>/metrics.json.
"""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np                                               # noqa: E402

from core import io as cio                                       # noqa: E402
from pipeline import capture as cap                              # noqa: E402

THRESH = 0.10


def vector(meta):
    b = meta.get("blendshapes") or {}
    names = sorted(b)
    return names, np.array([float(b[n]) for n in names])


def landmark_measures(view):
    """Distances only between landmarks whose depth passed capture.py's checks (view.valid): the chin point (152) sits on
    a depth edge and reads the neck on most poses (nose-to-chin 110-120 mm here, a real face is ~65-70), so it is None
    rather than a wrong number."""
    p = view.landmarks
    ok = view.valid
    d = lambda a, b: float(np.linalg.norm(p[a] - p[b])) if (ok[a] and ok[b]) else None   # noqa: E731
    return {"inner_lip_gap_mm": d(13, 14), "nose_to_chin_mm": d(1, 152), "outer_eye_width_mm": d(33, 263)}


def compare(a_views, b_views, pose="front"):
    na, va = vector(a_views[pose].meta)
    nb, vb = vector(b_views[pose].meta)
    names = [n for n in na if n in nb]
    ia = {n: v for n, v in zip(na, va)}
    ib = {n: v for n, v in zip(nb, vb)}
    diff = {n: ib[n] - ia[n] for n in names}
    big = sorted(diff.items(), key=lambda kv: -abs(kv[1]))
    la, lb = landmark_measures(a_views[pose]), landmark_measures(b_views[pose])
    return {"pose": pose, "n_scores": len(names), "l2_distance": float(np.linalg.norm([diff[n] for n in names])),
            "max_abs": float(max(abs(v) for v in diff.values())), "n_over_threshold": int(sum(abs(v) > THRESH for v in diff.values())),
            "threshold": THRESH, "jawOpen": [ia.get("jawOpen"), ib.get("jawOpen")], "mouthClose": [ia.get("mouthClose"), ib.get("mouthClose")],
            "largest": [{"name": n, "a": ia[n], "b": ib[n], "diff": v} for n, v in big[:12]],
            "landmarks_a": la, "landmarks_b": lb,
            "nose_to_chin_diff_mm": None if None in (la["nose_to_chin_mm"], lb["nose_to_chin_mm"]) else lb["nose_to_chin_mm"] - la["nose_to_chin_mm"],
            "inner_lip_gap_diff_mm": None if None in (la["inner_lip_gap_mm"], lb["inner_lip_gap_mm"]) else lb["inner_lip_gap_mm"] - la["inner_lip_gap_mm"]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args(argv)
    fa, fb = cap.resolve_capture(args.a), cap.resolve_capture(args.b)
    va, vb = cap.load_capture(fa), cap.load_capture(fb)
    with cio.RunDir(cap.capture_id(fa), "blendshape_compare", "tools/blendshape_compare.py") as run:
        res = {pose: compare(va, vb, pose) for pose in ("front", "left", "right") if pose in va and pose in vb}
        run.metrics.update({"a": cap.capture_id(fa), "b": cap.capture_id(fb), "poses": res})
        r = res["front"]
        print("{0} vs {1}, front: L2 distance {2:.2f}, {3} of {4} scores differ by more than {5}".format(
            run.metrics["a"][-14:], run.metrics["b"][-14:], r["l2_distance"], r["n_over_threshold"], r["n_scores"], THRESH))
        fmt = lambda v: "n/a (chin landmark unreliable)" if v is None else "{0:+.1f} mm".format(v)   # noqa: E731
        print("  jawOpen {0:.3f} -> {1:.3f}, mouthClose {2:.3f} -> {3:.3f}; nose-to-chin {4}, inner-lip gap {5}".format(
            r["jawOpen"][0], r["jawOpen"][1], r["mouthClose"][0], r["mouthClose"][1], fmt(r["nose_to_chin_diff_mm"]), fmt(r["inner_lip_gap_diff_mm"])))
        for it in r["largest"][:8]:
            print("  {0:<22} {1:.3f} -> {2:.3f} ({3:+.3f})".format(it["name"], it["a"], it["b"], it["diff"]))
        print("run:", run.path)


if __name__ == "__main__":
    main()
