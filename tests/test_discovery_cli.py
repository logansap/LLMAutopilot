from __future__ import annotations

import json
import subprocess
import sys

import pytest

from llmautopilot import ProbeStatus, discover
from llmautopilot.cli import format_report, main
from llmautopilot.env import Environment
from llmautopilot.models import SCHEMA_VERSION
from tests.fakes import make_env, ok
from tests.test_nvidia import BANNER, QUERY, TWO_GPUS
from tests.test_system import CPUINFO_X86, MEMINFO


def _linux_gpu_box() -> Environment:
    return make_env(
        files={"/proc/cpuinfo": CPUINFO_X86, "/proc/meminfo": MEMINFO},
        executables=["nvidia-smi", "ollama"],
        commands={
            QUERY: ok(TWO_GPUS),
            ("nvidia-smi",): ok(BANNER),
            ("ollama", "--version"): ok("ollama version is 0.6.0"),
        },
    )


def test_full_report_for_mocked_linux_gpu_box() -> None:
    report = discover(_linux_gpu_box())
    assert report.schema_version == SCHEMA_VERSION
    assert report.os.is_ok
    assert report.cpu.is_ok
    assert report.memory.is_ok
    assert report.nvidia.is_ok
    assert report.apple_silicon.status is ProbeStatus.UNSUPPORTED
    assert report.runtimes["ollama"].is_ok
    assert report.runtimes["vllm"].status is ProbeStatus.UNAVAILABLE


def test_json_round_trip_has_plain_types() -> None:
    data = json.loads(discover(_linux_gpu_box()).to_json())
    assert data["nvidia"]["status"] == "ok"
    assert data["nvidia"]["value"]["gpus"][0]["name"] == "NVIDIA GeForce RTX 4060"
    assert isinstance(data["cpu"]["value"]["features"], list)
    assert data["apple_silicon"] == {
        "status": "unsupported",
        "value": None,
        "reason": "Apple Silicon probe only applies to macOS",
    }
    assert data["runtimes"]["ollama"]["value"]["version"] == "0.6.0"


def test_one_crashing_probe_does_not_hide_the_rest() -> None:
    def explode(path: str) -> str:
        raise RuntimeError("kaboom")  # not an OSError: simulates a bug in a probe

    env = _linux_gpu_box()
    from dataclasses import replace

    report = discover(replace(env, read_text=explode))
    assert report.cpu.status is ProbeStatus.FAILED
    assert "kaboom" in (report.cpu.reason or "")
    assert report.nvidia.is_ok


def test_text_format_mentions_every_section() -> None:
    text = format_report(discover(_linux_gpu_box()))
    for needle in ("OS ", "CPU ", "RAM ", "NVIDIA ", "GPU 0", "RTX 4060", "Apple ", "ollama"):
        assert needle in text
    assert "unsupported" in text  # Apple probe on Linux
    assert "unavailable" in text  # runtimes that are not installed


def test_cli_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["discover", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["schema_version"] == SCHEMA_VERSION
    assert set(data) >= {"os", "cpu", "memory", "nvidia", "apple_silicon", "runtimes"}


def test_cli_text_output(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["discover"]) == 0
    assert "hardware report" in capsys.readouterr().out


def test_cli_requires_subcommand() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 2


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert capsys.readouterr().out.startswith("llmautopilot ")


def test_real_machine_smoke_via_module_entrypoint() -> None:
    """Runs on the real host in CI on Windows, macOS and Linux: structure only, no values."""
    proc = subprocess.run(
        [sys.executable, "-m", "llmautopilot", "discover", "--json"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["os"]["status"] == "ok"
    assert data["memory"]["status"] in {"ok", "failed", "unsupported"}
    assert data["memory"]["status"] == "ok", data["memory"]  # all CI platforms are supported
    for key in ("nvidia", "apple_silicon"):
        assert data[key]["status"] in {"ok", "unavailable", "unsupported", "failed"}
