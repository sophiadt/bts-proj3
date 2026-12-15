"""tools/journey_table.py: every cell comes from a named file and path, and a cell that cannot be traced is an error."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import journey_table as jt                                                      # noqa: E402


def _metrics(tmp_path, name, metrics):
    path = tmp_path / name
    path.write_text(json.dumps({"status": "ok", "metrics": metrics}), encoding="utf-8")
    return str(path)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(jt, "ROOT", Path("/"))                                   # absolute paths below resolve as given
    return tmp_path


def test_cell_reads_a_row_and_a_dotted_path_and_a_region_entry(root):
    f = _metrics(root, "a.json", {"rows": {"default": {"region_median_mm": {"nose": 0.42}, "regions": {"nose": {"v": {"value": 1.5, "coverage": 1.0}}},
                                                       "history": [{"x": 3}]}}})
    f = f.lstrip("/\\")
    assert jt.value_of({"file": f, "row": "default", "path": "region_median_mm.nose"})[0] == 0.42
    assert jt.value_of({"file": f, "row": "default", "path": "regions.nose.v"})[0] == 1.5           # an entry gives its value
    assert jt.value_of({"file": f, "row": "default", "path": "history.0.x"})[0] == 3.0


def test_ratio_and_difference_cells_keep_both_sources(root):
    a = _metrics(root, "a.json", {"x": 6.0}).lstrip("/\\")
    b = _metrics(root, "b.json", {"x": 4.0}).lstrip("/\\")
    ca, cb = {"file": a, "path": "x"}, {"file": b, "path": "x"}
    v, files = jt.value_of({"ratio": [ca, cb]})
    assert v == 1.5 and files == [a, b]
    assert jt.value_of({"diff": [ca, cb]})[0] == 2.0


def test_a_path_that_does_not_resolve_is_an_error_naming_the_cell(root):
    f = _metrics(root, "a.json", {"x": 1.0}).lstrip("/\\")
    with pytest.raises(ValueError, match="nose to scan"):
        jt.value_of({"name": "nose to scan", "file": f, "path": "region_median_mm.nose"})
    with pytest.raises(ValueError, match="gone"):
        jt.value_of({"name": "gone", "file": "no/such/file.json", "path": "x"})


def test_rows_render_with_status_class_and_text(root):
    f = _metrics(root, "a.json", {"x": 0.4234}).lstrip("/\\")
    rows = jt.build({"rows": [{"change": "c", "status": "rejected", "why": "because",
                               "cells": [{"name": "n", "file": f, "path": "x", "fmt": "%.1f", "unit": " mm"}]}]})
    html_ = jt.to_html(rows)
    assert "pill bad" in html_ and "0.4 mm" in html_ and "because" in html_


def test_a_region_entry_is_printed_with_its_coverage_and_status(root):
    f = _metrics(root, "a.json", {"regions": {"jaw": {"v": {"value": 4.4, "coverage": 0.14, "status": "insufficient"}}, "nose": {"v": {"value": 1.5}}}}).lstrip("/\\")
    assert jt.render({"file": f, "path": "regions.jaw.v", "unit": "x"})["text"] == "4.40x (14% seen, insufficient)"
    assert jt.render({"file": f, "path": "regions.nose.v", "unit": "x"})["text"] == "1.50x"                 # not an entry: no coverage to show
