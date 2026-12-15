"""Does the fit leave the rig in a state that can simulate? Side-by-side tier-1 numbers for the bodies that warn.

    python tools/rig_health.py ID [ID ...]            # fitted subject ids under template_export/subjects/

Reads each subject's report.json["verify"] (pipeline/verify.py, written by fit_subject) and tabulates the three
findings that decide whether the rig is healthy under a setting, against each other:

  DepressorLabiiInferioris l/r   share of surface triangles inverted or collapsed (a proxy for inverted tets: Ziva
                                 rebuilds its tets from the rest mesh), and the closed volume against the lab head's x scale^3
  Mentalis                       tissue vertices inside bone, against the lab head's own count
  zAttachment39                  share of its attached vertices off the lab head's rest distance (x scale), and far off

plus the overall verdict, the warn / fail list and the mouth (a secondary line: its gate is `mouth.SPEECH_OK`, which it
passes). A regression is any figure worse than the reference (first id) by more than 10% relative. The direct measure of
inverted tets needs Maya (rig/probe_scene.py --tets, rig/tet_health.py).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BODIES = ("middleres_DepressorLabiiInferioris_l", "middleres_DepressorLabiiInferioris_r", "middleres_Mentalis")
ATTACH = "zAttachment39"
REGRESSION = 0.10


def load(subject):
    path = ROOT / "template_export" / "subjects" / subject / "report.json"
    with open(path, encoding="utf-8") as fh:
        rep = json.load(fh)
    return rep


def checks(rep):
    return {c["name"]: c for c in rep["verify"]["checks"].values()} if isinstance(rep["verify"]["checks"], dict) else \
        {c["name"]: c for c in rep["verify"]["checks"]}


def figures(subject):
    """-> {label: number} for the table, and the extras."""
    rep = load(subject)
    c = checks(rep)
    out = {}
    el = c["elements"].get("per_body", {})
    for b in BODIES[:2]:
        out["{0} folded triangles".format(b.split("_", 1)[1])] = el.get(b, {}).get("frac", 0.0)
    vol = c["volume"].get("ratio", {})
    for b in BODIES[:2]:
        v = vol.get(b)
        out["{0} volume change".format(b.split("_", 1)[1])] = None if v is None else abs(v - 1.0)
    pen = c["penetration"].get("per_body", {})
    m = pen.get("middleres_Mentalis", {})
    out["Mentalis vertices in bone, over the lab head"] = max(m.get("inside", 0) - m.get("lab_inside", 0), 0)
    att = c["attachments"].get("per_attachment", {}).get(ATTACH, {})
    n = max(att.get("of", 0), 1)
    out["zAttachment39 off"] = att.get("off", 0) / n if att else 0.0
    out["zAttachment39 far"] = att.get("far", 0) / n if att else 0.0
    out["zAttachment39 worst mm"] = att.get("worst_mm", 0.0)
    extras = {"verdict": rep["verify"]["verdict"], "warned": rep["verify"].get("warned"), "failed": rep["verify"].get("failed"),
              "attachment_bodies": (att.get("source"), att.get("target")),
              "mouth_speech_ratio": rep["metrics"].get("mouth", {}).get("speech_ratio"),
              "mouth_status": c["mouth"]["status"]}
    return out, extras


def table(ids):
    data = {i: figures(i) for i in ids}
    labels = list(next(iter(data.values()))[0])
    ref = ids[0]
    print("{0:<46}".format("") + "".join("{0:>38}".format(i[-34:]) for i in ids))
    regress = []
    for lab in labels:
        row = "{0:<46}".format(lab)
        for i in ids:
            v = data[i][0][lab]
            r = data[ref][0][lab]
            worse = i != ref and v is not None and r is not None and v > r * (1 + REGRESSION) + 1e-9 and (v - r) > 1e-3
            if worse:
                regress.append((i, lab, r, v))
            row += "{0:>38}".format("n/a" if v is None else ("%.4f" % v if isinstance(v, float) else str(v)) + ("  <-- worse" if worse else ""))
        print(row)
    for i in ids:
        ex = data[i][1]
        print("{0}: verdict {1}; warned {2}; failed {3}; zAttachment39 joins {4}; mouth {5}, speech ratio {6}".format(
            i, ex["verdict"], ex["warned"], ex["failed"], ex["attachment_bodies"], ex["mouth_status"], ex["mouth_speech_ratio"]))
    return data, regress


def main(argv=None):
    ids = sys.argv[1:] if argv is None else argv
    if not ids:
        raise SystemExit(__doc__)
    _data, regress = table(ids)
    print("regressions against {0} (worse by more than {1:.0%}): {2}".format(ids[0], REGRESSION, regress or "none"))


if __name__ == "__main__":
    main()
