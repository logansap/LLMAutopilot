from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from llmautopilot.env import safe_which

EXE = "fakeprobe.exe" if sys.platform == "win32" else "fakeprobe"


def _make_exe(directory: Path) -> Path:
    directory.mkdir(exist_ok=True)
    path = directory / EXE
    path.write_text("")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_finds_executable_on_absolute_path_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exe = _make_exe(tmp_path / "bin")
    monkeypatch.setenv("PATH", str(exe.parent))
    assert safe_which("fakeprobe") == str(exe)


def test_never_resolves_from_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _make_exe(tmp_path / "cwd")
    (tmp_path / "empty").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path / "empty"), "", "."]))
    assert safe_which("fakeprobe") is None


def test_relative_path_entries_are_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _make_exe(tmp_path / "rel")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "rel")
    assert safe_which("fakeprobe") is None


def test_missing_returns_none(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    assert safe_which("definitely-not-installed-xyz") is None
