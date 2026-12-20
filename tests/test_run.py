from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from llmautopilot.diagnose import Severity
from llmautopilot.llamacpp import (
    RunResult,
    RunStatus,
    hint_for_failure,
    parse_startup_log,
    redact,
    run_validation,
)
from llmautopilot.plan import ExecutionPlan, plan_model
from tests.fakes import make_env
from tests.gguf_builder import write_tiny_llama
from tests.hw import machine

FAKE = [sys.executable, str(Path(__file__).with_name("fake_llama_server.py"))]


@pytest.fixture
def plan(tmp_path: Path) -> tuple[Path, ExecutionPlan]:
    model = write_tiny_llama(tmp_path / "tiny.gguf")
    return model, plan_model(model, hardware=machine(vram_free_mib=4000), n_ctx=256)


def _run(
    plan: tuple[Path, ExecutionPlan], scenario: str, monkeypatch: pytest.MonkeyPatch, **kw: Any
) -> RunResult:
    monkeypatch.setenv("FAKE_LLAMA_SCENARIO", scenario)
    model, p = plan
    return run_validation(model, p, server_command=FAKE, env=make_env(), **kw)


def test_validated_run(plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch) -> None:
    r = _run(plan, "ok", monkeypatch, startup_timeout=30)
    assert r.status is RunStatus.VALIDATED, r.reason
    assert r.tokens_generated == 3 and r.tokens_per_second == 42.5
    assert r.output_preview == "Paris."
    assert r.log_facts is not None and r.log_facts.offloaded_layers == 5
    assert r.requested_gpu_layers == 5
    assert r.log_tail == ()  # kept only for failures
    assert "<model>" in r.command and "<api-key>" in r.command
    assert "--fit" in r.command and r.command[r.command.index("--fit") + 1] == "off"
    assert "--host" in r.command and r.command[r.command.index("--host") + 1] == "127.0.0.1"


def test_silent_cpu_fallback_is_degraded_not_validated(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _run(plan, "cpu", monkeypatch, startup_timeout=30)
    assert r.status is RunStatus.DEGRADED
    assert "CPU" in r.reason
    assert "silent_cpu_fallback" in {f.id for f in r.findings}
    assert r.log_tail  # kept to explain


def test_cpu_request_on_cpu_is_validated(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _run(plan, "cpu", monkeypatch, n_gpu_layers=0, startup_timeout=30)
    assert r.status is RunStatus.VALIDATED
    assert r.requested_gpu_layers == 0


def test_crash_during_load_is_failed_with_diagnosis(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _run(plan, "oom", monkeypatch, startup_timeout=30)
    assert r.status is RunStatus.FAILED and r.stage == "load"
    assert "gpu_out_of_memory" in {f.id for f in r.findings}
    assert any("cudaMalloc" in line for line in r.log_tail)


def test_load_timeout_stops_the_process(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _run(plan, "hang", monkeypatch, startup_timeout=1.5)
    assert r.status is RunStatus.FAILED and "did not finish loading" in r.reason


def test_empty_generation_is_not_validated(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _run(plan, "empty", monkeypatch, startup_timeout=30)
    assert r.status is RunStatus.FAILED and r.stage == "inference"


def test_missing_binary_is_failed_launch(plan: tuple[Path, ExecutionPlan]) -> None:
    model, p = plan
    r = run_validation(
        model, p, server_command=["definitely-not-a-real-binary-xyz"], env=make_env()
    )
    assert r.status is RunStatus.FAILED and r.stage == "launch"


def test_unrecognized_failure_still_gets_a_finding(plan: tuple[Path, ExecutionPlan]) -> None:
    model, p = plan
    r = run_validation(
        model, p, server_command=["definitely-not-a-real-binary-xyz"], env=make_env()
    )
    findings = hint_for_failure(r)
    assert findings and findings[-1].id == "unrecognized_failure"
    assert findings[-1].severity is Severity.WARNING


def test_parse_startup_log_extracts_buffers() -> None:
    facts = parse_startup_log(
        "ggml_cuda_init: found 2 CUDA devices:\n"
        "load_tensors: offloaded 33/37 layers to GPU\n"
        "load_tensors:        CUDA0 model buffer size =  4157.00 MiB\n"
        "load_tensors:   CPU_Mapped model buffer size =   820.50 MiB\n"
        "llama_kv_cache:      CUDA0 KV buffer size =   512.00 MiB\n"
    )
    assert (facts.cuda_devices_found, facts.offloaded_layers, facts.total_layers) == (2, 33, 37)
    assert [(b.device, b.kind, b.mib) for b in facts.buffers] == [
        ("CUDA0", "model", 4157.0), ("CPU_Mapped", "model", 820.5), ("CUDA0", "KV", 512.0),
    ]  # fmt: skip
    empty = parse_startup_log("nothing here")
    assert empty.offloaded_layers is None and empty.buffers == ()


def test_redact_hides_home_and_secrets() -> None:
    import os

    home = os.path.expanduser("~")
    text = redact(f"loading {home}/models/x.gguf key=SECRETTOKEN123", ["SECRETTOKEN123"])
    assert home not in text and "SECRETTOKEN123" not in text


def test_oversubscribed_gpu_memory_is_degraded(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real-machine finding: buffers larger than VRAM silently spill into system memory."""
    monkeypatch.setenv("FAKE_LLAMA_SCENARIO", "ok")
    reads = iter([1000, 1000 + 1200])  # nvidia memory.used before launch / after load (MiB)
    monkeypatch.setattr("llmautopilot.llamacpp._gpu_used_mib", lambda env, index: next(reads))
    model, p = plan
    r = run_validation(model, p, server_command=FAKE, env=make_env(), startup_timeout=30)
    # fake log reports 4157 + 512 + 300 = 4969 MiB of CUDA buffers; memory grew 1200 MiB
    assert r.status is RunStatus.DEGRADED
    assert "gpu_memory_oversubscribed" in {f.id for f in r.findings}
    assert r.gpu_memory_delta_mib == 1200


def test_memory_growth_alone_confirms_gpu_use_when_log_lacks_offload_line(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real-machine finding: default llama.cpp verbosity omits the offload line."""
    monkeypatch.setenv("FAKE_LLAMA_SCENARIO", "quiet")
    estimate_mib = plan[1].placement.gpu_bytes // 2**20
    reads = iter([500, 500 + max(300, estimate_mib)])
    monkeypatch.setattr("llmautopilot.llamacpp._gpu_used_mib", lambda env, index: next(reads))
    r = run_validation(plan[0], plan[1], server_command=FAKE, env=make_env(), startup_timeout=30)
    assert r.status is RunStatus.VALIDATED
    assert r.gpu_evidence == "memory"
    assert "no_gpu_evidence" not in {f.id for f in r.findings}


def test_failure_output_hides_model_path_and_server_location(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_LLAMA_SCENARIO", "oom")
    model, p = plan
    r = run_validation(model, p, server_command=FAKE, env=make_env(), startup_timeout=30)
    blob = "\n".join([*r.log_tail, *r.command])
    assert str(model) not in blob and str(model.parent) not in blob
    assert all(not Path(a).is_absolute() for a in r.command)
