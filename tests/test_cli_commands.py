from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from llmautopilot.cli import main
from tests.gguf_builder import write_tiny_llama
from tests.hw import machine

FAKE = Path(__file__).with_name("fake_llama_server.py")


@pytest.fixture(autouse=True)
def _fake_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    hw = machine(vram_free_mib=4000, llama_cpp=True)
    monkeypatch.setattr("llmautopilot.plan.discover", lambda *a, **k: hw)
    monkeypatch.setattr("llmautopilot.cli.discover", lambda *a, **k: hw)
    monkeypatch.setattr("llmautopilot.cli.list_display_adapters", lambda env: None)


@pytest.fixture(autouse=True)
def _no_real_gpu_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake server's log is not backed by real GPU memory: keep tests machine-independent."""
    monkeypatch.setattr("llmautopilot.llamacpp._gpu_used_mib", lambda env, index: None)


@pytest.fixture
def model(tmp_path: Path) -> Path:
    return write_tiny_llama(tmp_path / "tiny.gguf")


@pytest.fixture
def server(tmp_path: Path) -> str:
    if sys.platform == "win32":
        path = tmp_path / "llama-server.cmd"
        path.write_text(f'@echo off\r\n"{sys.executable}" "{FAKE}" %*\r\n')
    else:
        path = tmp_path / "llama-server"
        path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def test_plan_json(model: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plan", "--model", str(model), "--ctx", "256", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["estimated_fit"] == "full_gpu" and data["verified"] is False


def test_plan_text_is_honest(model: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plan", "--model", str(model), "--ctx", "256"]) == 0
    out = capsys.readouterr().out
    assert "UNVERIFIED ESTIMATE" in out and "Assumptions and uncertainty" in out
    assert "will run" not in out.lower().replace("does not prove the model will load or run", "")


def test_plan_bad_file_text_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"junk" * 100)
    assert main(["plan", "--model", str(bad)]) == 2
    assert "error:" in capsys.readouterr().err
    assert main(["plan", "--model", str(bad), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["kind"] == "invalid_model"


def test_plan_missing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plan", "--model", str(tmp_path / "nope.gguf")]) == 2


def test_run_validated(model: Path, server: str, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["run", "--model", str(model), "--ctx", "256", "--llama-server", server,
                 "--startup-timeout", "30", "--json"])  # fmt: skip
    data = json.loads(capsys.readouterr().out)
    assert code == 0 and data["status"] == "validated", data["reason"]


def test_run_degraded_returns_nonzero(
    model: Path, server: str, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_LLAMA_SCENARIO", "cpu")
    code = main(["run", "--model", str(model), "--ctx", "256", "--llama-server", server,
                 "--startup-timeout", "30"])  # fmt: skip
    out = capsys.readouterr().out
    assert code == 1
    assert "DEGRADED" in out and "running on the CPU" in out


def test_run_refuses_when_plan_says_no_fit(
    model: Path,
    server: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tiny_machine = machine(vram_free_mib=100, ram_mib=300, llama_cpp=True)
    monkeypatch.setattr("llmautopilot.plan.discover", lambda *a, **k: tiny_machine)
    code = main(["run", "--model", str(model), "--ctx", "100000", "--llama-server", server])
    assert code == 3
    err = capsys.readouterr().err
    assert "refusing to start" in err and "Nothing was changed" in err


def test_run_refuses_when_ngl_override_does_not_fit(
    model: Path,
    server: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1.6: the refusal check uses the layers actually requested, not the plan's."""
    low_vram = machine(vram_free_mib=300, ram_mib=4000, llama_cpp=True)
    monkeypatch.setattr("llmautopilot.plan.discover", lambda *a, **k: low_vram)
    code = main(
        ["run", "--model", str(model), "--ctx", "256", "--llama-server", server, "--ngl", "5"]
    )
    assert code == 3
    assert "-ngl 5" in capsys.readouterr().err


def test_run_negative_ngl_is_input_error(
    model: Path, server: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["run", "--model", str(model), "--ctx", "256", "--llama-server", server,
                 "--ngl", "-3"])  # fmt: skip
    assert code == 2 and "n_gpu_layers" in capsys.readouterr().err


def test_run_without_llama_server(
    model: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("llmautopilot.cli.safe_which", lambda name: None)
    assert main(["run", "--model", str(model), "--ctx", "256"]) == 2
    assert "llama-server not found" in capsys.readouterr().err


def test_doctor_reports_and_exit_codes(
    model: Path, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert main(["doctor", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    log = tmp_path / "server.log"
    log.write_text("cudaMalloc failed: out of memory\n")
    assert main(["doctor", "--log", str(log), "--json"]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is False and "gpu_out_of_memory" in {f["id"] for f in data["findings"]}
    assert main(["doctor", "--model", str(model)]) == 0
    assert main(["doctor", "--log", str(tmp_path / "missing.log")]) == 2


def test_doctor_bad_model_is_an_error_finding(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"x" * 64)
    assert main(["doctor", "--model", str(bad)]) == 1
    assert "model check failed" in capsys.readouterr().out


@pytest.mark.skipif(not os.environ.get("LLMAUTOPILOT_TEST_MODELS"), reason="no real models given")
def test_real_models_parse_and_plan(capsys: pytest.CaptureFixture[str]) -> None:
    """Optional: LLMAUTOPILOT_TEST_MODELS=path1;path2 points at real .gguf files."""
    for path in os.environ["LLMAUTOPILOT_TEST_MODELS"].split(os.pathsep):
        assert main(["plan", "--model", path, "--ctx", "2048", "--json"]) == 0
        data = json.loads(capsys.readouterr().out)
        assert data["model"]["n_layers"] > 0 and data["verified"] is False
