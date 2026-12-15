"""The 'what changed and what it bought' table for the findings page, built from run folders, not typed. (any Python)

    python tools/journey_table.py [--sources docs/journey_sources.json] [--out DIR]

docs/journey_sources.json lists rows; each row has a change, a status (adopted / available, not default / not adopted / rejected),
and cells. A cell names where its number lives:

    {"name": "nose to scan, burst", "file": "runs/<capture>/ablation/<run>/metrics.json", "row": "default",
     "path": "region_median_mm.nose", "fmt": "%.2f", "unit": " mm"}

`file` is a metrics.json (the run record's "metrics" block is read) or any other JSON; `row` (optional) selects
metrics["rows"][row]; `path` is a dotted path through dicts (a number segment indexes a list); a path with a slash in it is split on slashes
instead, for keys that contain a dot ("cross_validation/16.0/error_mm/tether/median"). A cell may also be a ratio
({"ratio": [cellA, cellB]}) or a difference ({"diff": [cellA, cellB]}) of two cells. A path that does not resolve is an error, never a
blank: a table cell that cannot be traced is not printed.

Writes DIR/journey_table.html (table rows for the page), DIR/journey_table.json (every cell's value and the file it came from) and
prints the plain text.
"""
import argparse
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS_CLASS = {"adopted": "good", "available, not default": "warn", "not adopted": "warn", "rejected": "bad", "measured only": "warn"}


def load_json(path):
    with open(ROOT / path, encoding="utf-8") as fh:
        doc = json.load(fh)
    return doc.get("metrics", doc) if isinstance(doc, dict) else doc


def resolve_path(obj, path):
    path = str(path)
    for seg in (path.split("/") if "/" in path else path.split(".")):
        if isinstance(obj, list):
            obj = obj[int(seg)]
        elif isinstance(obj, dict):
            if seg not in obj:
                raise KeyError("{0!r} not in {1}".format(seg, sorted(obj)[:12]))
            obj = obj[seg]
        else:
            raise KeyError("cannot step into {0!r} at {1!r}".format(type(obj).__name__, seg))
    return obj


def _raw(cell):
    doc = load_json(cell["file"])
    if cell.get("row"):
        doc = doc["rows"][cell["row"]]
    return resolve_path(doc, cell["path"])


def value_of(cell):
    """-> (number, [source files]). Raises with the cell's name when it cannot be traced."""
    try:
        if "ratio" in cell or "diff" in cell:
            key = "ratio" if "ratio" in cell else "diff"
            (a, fa), (b, fb) = (value_of(c) for c in cell[key])
            return (a / b if key == "ratio" else a - b), fa + fb
        v = _raw(cell)
        if isinstance(v, dict) and "value" in v:                      # a region entry: the value is read, its coverage goes beside it
            v = v["value"]
        return float(v) * cell.get("scale", 1.0), [cell["file"]]
    except (KeyError, IndexError, ValueError, OSError, TypeError) as exc:
        raise ValueError("cell {0!r}: {1}".format(cell.get("name", cell), exc)) from exc


def coverage_note(cell):
    """' (72% seen, ok)' when the cell is a region entry, so a region value is never printed without its coverage and status."""
    if "ratio" in cell or "diff" in cell:
        return ""
    v = _raw(cell)
    if isinstance(v, dict) and "coverage" in v and "status" in v:
        return " ({0:.0%} seen, {1})".format(v["coverage"], v["status"])
    return ""


def render(cell):
    v, files = value_of(cell)
    text = (cell.get("fmt") or "%.2f") % v + cell.get("unit", "") + coverage_note(cell)
    return {"name": cell.get("name", ""), "value": v, "text": text, "files": files}


def build(sources):
    rows = []
    for r in sources["rows"]:
        cells = [render(c) for c in r["cells"]]
        rows.append({"change": r["change"], "status": r["status"], "why": r.get("why", ""), "cells": cells})
    return rows


def to_html(rows):
    out = []
    for r in rows:
        cls = STATUS_CLASS.get(r["status"], "warn")
        bought = "".join("<div>{0} <span class=\"mono\">{1}</span></div>".format(html.escape(c["name"]), html.escape(c["text"])) for c in r["cells"])
        out.append("<tr><td>{0}</td><td><span class=\"pill {1}\">{2}</span></td><td>{3}{4}</td></tr>".format(
            html.escape(r["change"]), cls, html.escape(r["status"]), bought, "" if not r["why"] else "<div class=\"sub\">{0}</div>".format(html.escape(r["why"]))))
    return "\n".join(out)


def to_text(rows):
    lines = []
    for r in rows:
        lines.append("{0} [{1}]".format(r["change"], r["status"]))
        for c in r["cells"]:
            lines.append("    {0}: {1}".format(c["name"], c["text"]))
        if r["why"]:
            lines.append("    " + r["why"])
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", default=str(ROOT / "docs" / "journey_sources.json"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "journey"))
    args = ap.parse_args(argv)
    with open(args.sources, encoding="utf-8") as fh:
        sources = json.load(fh)
    rows = build(sources)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "journey_table.html").write_text(to_html(rows), encoding="utf-8")
    with open(out / "journey_table.json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    print(to_text(rows))
    print("\n->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
