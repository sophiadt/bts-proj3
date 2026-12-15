"""Capture specs (`ID:front,left`) and the N-session union, with stand-in views (no capture needed)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import merge_captures as mc                                                    # noqa: E402


class _View:
    def __init__(self, name):
        self.name = name


def _fake(monkeypatch, sessions):
    """sessions: {capture id: [view names]}."""
    monkeypatch.setattr(mc.cap, "resolve_capture", lambda ident: ident)
    monkeypatch.setattr(mc.cap, "load_capture", lambda folder: {n: _View(n) for n in sessions[folder]})
    monkeypatch.setattr(mc.cap, "read_manifest", lambda folder: {})
    monkeypatch.setattr(mc.cap, "capture_id", lambda folder: folder)


def test_a_spec_names_a_capture_and_optionally_its_views():
    assert mc.parse_spec("s01_20261110T212937Z_burst") == ("s01_20261110T212937Z_burst", None)
    assert mc.parse_spec("s01_20261110T212937Z_burst:front,left") == ("s01_20261110T212937Z_burst", ["front", "left"])
    assert mc.parse_spec("C:\\data\\captures\\s01_x") == ("C:\\data\\captures\\s01_x", None)       # a drive letter is not a pose list
    assert mc.parse_spec("C:\\data\\s01_x:right") == ("C:\\data\\s01_x", ["right"])


def test_a_spec_keeps_only_the_views_asked_for_and_says_what_exists_when_one_is_missing(monkeypatch):
    _fake(monkeypatch, {"a": ["front", "left", "right"]})
    assert sorted(mc.load_session("a:front,left")[1]) == ["front", "left"]
    with pytest.raises(ValueError, match="has views"):
        mc.load_session("a:front,up")


def test_union_keeps_names_and_prefixes_the_capture_id_only_on_a_collision(monkeypatch):
    _fake(monkeypatch, {"a": ["front", "left"], "b": ["front", "right"], "c": ["front", "left", "right"]})
    views, names = mc.load_union(["a", "b", "c"])
    assert set(views) == {"front", "left", "b__front", "right", "c__front", "c__left", "c__right"}
    assert views["front"].name == "front" and views["b__front"].name == "b__front"          # View.name follows: merge_views indexes by it
    assert names == {"a": ["front", "left"], "b": ["b__front", "right"], "c": ["c__front", "c__left", "c__right"]}


def test_the_same_view_twice_is_an_error_not_a_silent_overwrite(monkeypatch):
    _fake(monkeypatch, {"a": ["front"]})
    with pytest.raises(ValueError, match="twice"):
        mc.load_union(["a", "a"])
