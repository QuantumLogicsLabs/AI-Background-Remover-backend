from __future__ import annotations

import sys

import services.ai_path as ai_path


def test_returns_first_existing_candidate(tmp_path, monkeypatch):
    first = tmp_path / "AI"
    first.mkdir()
    monkeypatch.setattr(ai_path, "_candidates", lambda: [tmp_path / "missing", first])
    monkeypatch.setattr(sys, "path", list(sys.path))

    assert ai_path.ensure_ai_on_path() == first
    assert str(first) in sys.path


def test_does_not_duplicate_sys_path_entries(tmp_path, monkeypatch):
    folder = tmp_path / "AI"
    folder.mkdir()
    monkeypatch.setattr(ai_path, "_candidates", lambda: [folder])
    monkeypatch.setattr(sys, "path", list(sys.path))

    ai_path.ensure_ai_on_path()
    ai_path.ensure_ai_on_path()

    assert sys.path.count(str(folder)) == 1


def test_returns_none_when_nothing_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(ai_path, "_candidates", lambda: [tmp_path / "nope"])
    assert ai_path.ensure_ai_on_path() is None