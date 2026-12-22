from __future__ import annotations

import json
import socketserver
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from llmautopilot.diagnose import Severity
from llmautopilot.llamacpp import (
    MAX_LOG_LINE_BYTES,
    MAX_RESPONSE_BYTES,
    RunRefusedError,
    RunResult,
    RunStatus,
    _http,
    _Process,
    hint_for_failure,
    parse_startup_log,
    redact,
    run_validation,
)
from llmautopilot.plan import (
    EstimatedFit,
    ExecutionPlan,
    PlanError,
    estimate_for_layers,
    plan_model,
)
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


def test_memory_growth_alone_is_not_validation(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1.2: without an offload line in the server log, GPU memory growth must not validate."""
    monkeypatch.setenv("FAKE_LLAMA_SCENARIO", "quiet")
    estimate_mib = plan[1].placement.gpu_bytes // 2**20
    reads = iter([500, 500 + max(300, estimate_mib)])
    monkeypatch.setattr("llmautopilot.llamacpp._gpu_used_mib", lambda env, index: next(reads))
    r = run_validation(plan[0], plan[1], server_command=FAKE, env=make_env(), startup_timeout=30)
    assert r.status is RunStatus.DEGRADED
    assert "cannot be verified" in r.reason
    assert r.gpu_evidence == "none"


def test_fewer_layers_offloaded_than_requested_is_degraded(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _run(plan, "partial", monkeypatch, startup_timeout=30)
    assert r.status is RunStatus.DEGRADED and "only 4 of 5" in r.reason


def test_log_evidence_alone_validates_and_memory_agreement_is_reported(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _run(plan, "ok", monkeypatch, startup_timeout=30)  # real nvidia probe absent in fake env
    assert r.status is RunStatus.VALIDATED and r.gpu_evidence == "log"
    reads = iter([100, 100 + 5000])
    monkeypatch.setattr("llmautopilot.llamacpp._gpu_used_mib", lambda e, i: next(reads))
    r2 = _run(plan, "ok", monkeypatch, startup_timeout=30)
    assert r2.status is RunStatus.VALIDATED and r2.gpu_evidence == "log+memory"


def test_multi_gpu_machine_is_refused_before_launch(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1.1: GPU selection cannot be verified, so v0.1.0 refuses instead of guessing."""
    monkeypatch.setattr("llmautopilot.llamacpp._gpu_count", lambda env: 2)
    launched: list[object] = []

    def refuse_launch(argv: object) -> None:
        launched.append(argv)
        pytest.fail("llama-server must not be started")

    monkeypatch.setattr("llmautopilot.llamacpp._Process", refuse_launch)
    r = _run(plan, "ok", monkeypatch, startup_timeout=30)
    assert r.status is RunStatus.FAILED and r.stage == "launch"
    assert "2 NVIDIA GPUs" in r.reason and not launched


def test_multi_gpu_cpu_only_run_is_still_allowed(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("llmautopilot.llamacpp._gpu_count", lambda env: 2)
    model, p = plan
    monkeypatch.setenv("FAKE_LLAMA_SCENARIO", "ok")
    r = run_validation(
        model, p, server_command=FAKE, env=make_env(), n_gpu_layers=0, startup_timeout=30
    )
    assert r.status is RunStatus.VALIDATED and "CPU" in r.reason


def test_log_reporting_several_cuda_devices_is_not_validated(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _run(plan, "multigpu", monkeypatch, startup_timeout=30)
    assert r.status is RunStatus.DEGRADED and "multi-GPU" in r.reason


def test_ngl_override_recomputes_estimate_and_fit(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1.6: the result describes the layers actually used, not the plan's."""
    model, p = plan
    assert p.placement.n_gpu_layers == 5  # tiny model: everything fits
    monkeypatch.setenv("FAKE_LLAMA_SCENARIO", "ok")
    r = run_validation(
        model, p, server_command=FAKE, env=make_env(), n_gpu_layers=2, startup_timeout=30
    )
    expected = estimate_for_layers(p, 2)[0].gpu_bytes // 2**20
    assert r.estimated_gpu_mib == expected  # tiny model: differs from the plan only in bytes
    assert estimate_for_layers(p, 2)[0].gpu_bytes < p.placement.gpu_bytes
    assert r.estimated_fit == "partial_gpu"
    assert r.requested_gpu_layers == 2


def test_estimate_for_layers_matches_plan_and_flags_overcommit(
    plan: tuple[Path, ExecutionPlan],
) -> None:
    _, p = plan
    same, fit = estimate_for_layers(p, p.placement.n_gpu_layers)
    assert same == p.placement and fit is p.estimated_fit
    zero, fit0 = estimate_for_layers(p, 0)
    assert zero.gpu_bytes == 0 and fit0 is EstimatedFit.CPU_ONLY
    assert zero.host_bytes > p.placement.host_bytes
    with pytest.raises(PlanError):
        estimate_for_layers(p, -1)
    tight = plan_model(plan[0], hardware=machine(vram_free_mib=300), n_ctx=256)
    forced, forced_fit = estimate_for_layers(tight, 5)
    assert forced_fit is EstimatedFit.DOES_NOT_FIT and not forced.fits_gpu


def test_negative_layers_rejected(plan: tuple[Path, ExecutionPlan]) -> None:
    with pytest.raises(PlanError):
        run_validation(plan[0], plan[1], server_command=FAKE, env=make_env(), n_gpu_layers=-1)


def test_bad_token_counts_are_failures(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _run(plan, "badtokens", monkeypatch, startup_timeout=30, max_tokens=16)
    assert r.status is RunStatus.FAILED and "token count" in r.reason


def test_invalid_timing_is_dropped_not_reported(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _run(plan, "badtps", monkeypatch, startup_timeout=30)
    assert r.status is RunStatus.VALIDATED and r.tokens_per_second is None


def test_malformed_http_response_is_a_failure_not_a_crash(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    r = _run(plan, "garbage", monkeypatch, startup_timeout=30)
    assert r.status is RunStatus.FAILED and r.stage == "inference"


def test_log_is_bounded_and_keeps_the_start(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("llmautopilot.llamacpp.LOG_HEAD_BYTES", 20_000)
    monkeypatch.setattr("llmautopilot.llamacpp.LOG_TAIL_BYTES", 20_000)
    r = _run(plan, "flood", monkeypatch, startup_timeout=60)
    assert r.status is RunStatus.VALIDATED  # the offload line was still found
    assert r.log_facts is not None and r.log_facts.offloaded_layers == 5


def test_process_buffers_are_bounded_and_thread_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("llmautopilot.llamacpp.LOG_HEAD_BYTES", 20_000)
    monkeypatch.setattr("llmautopilot.llamacpp.LOG_TAIL_BYTES", 20_000)
    code = (
        "import sys\nprint('first')\nprint('y' * 100000)\n"
        "for i in range(6000): print('z' * 200)\nprint('last')\n"
    )
    proc = _Process([sys.executable, "-c", code])
    texts = []
    while proc.proc.poll() is None:  # read concurrently while the pump thread appends
        texts.append(len(proc.text()))
    proc.stop()
    text = proc.text()
    assert text.startswith("first") and text.endswith("last")
    assert "[line truncated]" in text and "log lines omitted" in text
    assert len(text) < 20_000 + 20_000 + 100_000
    assert max(len(line) for line in text.splitlines()) < MAX_LOG_LINE_BYTES + 50


def test_children_are_stopped_on_timeout(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[_Process] = []
    real = _Process

    def spy(argv: list[str]) -> _Process:
        proc = real(argv)
        started.append(proc)
        return proc

    monkeypatch.setattr("llmautopilot.llamacpp._Process", spy)
    r = _run(plan, "hang", monkeypatch, startup_timeout=3)
    assert r.status is RunStatus.FAILED and "did not finish loading" in r.reason
    assert started[0].proc.poll() is not None  # not left running


def test_children_are_stopped_on_unexpected_exception(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[_Process] = []
    real = _Process

    def spy(argv: list[str]) -> _Process:
        proc = real(argv)
        started.append(proc)
        return proc

    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr("llmautopilot.llamacpp._Process", spy)
    monkeypatch.setattr("llmautopilot.llamacpp._http", boom)
    r = _run(plan, "ok", monkeypatch, startup_timeout=30)
    assert r.status is RunStatus.FAILED and "RuntimeError" in r.reason
    assert started[0].proc.poll() is not None


def test_children_are_stopped_on_cancellation(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[_Process] = []
    real = _Process

    def spy(argv: list[str]) -> _Process:
        proc = real(argv)
        started.append(proc)
        return proc

    def cancel(*a: Any, **k: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr("llmautopilot.llamacpp._Process", spy)
    monkeypatch.setattr("llmautopilot.llamacpp._http", cancel)
    with pytest.raises(KeyboardInterrupt):
        _run(plan, "ok", monkeypatch, startup_timeout=30)
    assert started[0].proc.poll() is not None


# --- localhost HTTP hardening (P1.5) -------------------------------------------------------


class _LoopbackServer(ThreadingHTTPServer):
    """Skip HTTPServer.server_bind's getfqdn() reverse-DNS lookup (very slow on macOS runners)."""

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name = "127.0.0.1"
        self.server_port = self.server_address[1]


class _Quirky(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header(
                "Location", f"http://127.0.0.1:{self.headers['Host'].rpartition(':')[2]}/final"
            )
            self.end_headers()
        elif self.path == "/final":
            body = b'{"leaked": true}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/huge":
            body = b'{"a": "' + b"x" * (MAX_RESPONSE_BYTES + 10) + b'"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/notjson":
            body = b"<html>nope</html>"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/ok":
            body = json.dumps({"auth": self.headers.get("Authorization")}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


@pytest.fixture
def quirky() -> Iterator[int]:
    server = _LoopbackServer(("127.0.0.1", 0), _Quirky)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield int(server.server_address[1])
    server.shutdown()
    server.server_close()


def test_redirects_are_not_followed(quirky: int) -> None:
    code, body = _http("GET", quirky, "/redirect", "secret", None, 5)
    assert code == 302 and body == {}  # the 3xx is reported, /final was never fetched


def test_oversized_response_rejected(quirky: int) -> None:
    with pytest.raises(ValueError, match="larger than"):
        _http("GET", quirky, "/huge", "secret", None, 5)


def test_non_json_body_is_empty_object(quirky: int) -> None:
    assert _http("GET", quirky, "/notjson", "secret", None, 5) == (200, {})


def test_proxy_environment_is_ignored(quirky: int, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")  # nothing listens there
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    code, body = _http("GET", quirky, "/ok", "tok", None, 5)
    assert code == 200 and body["auth"] == "Bearer tok"


def test_failure_output_hides_model_path_and_server_location(
    plan: tuple[Path, ExecutionPlan], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_LLAMA_SCENARIO", "oom")
    model, p = plan
    r = run_validation(model, p, server_command=FAKE, env=make_env(), startup_timeout=30)
    blob = "\n".join([*r.log_tail, *r.command])
    assert str(model) not in blob and str(model.parent) not in blob
    assert all(not Path(a).is_absolute() for a in r.command)


# --- final review: public API enforces the fit refusal -------------------------------------


def test_run_validation_refuses_non_fitting_plan_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = write_tiny_llama(tmp_path / "tiny.gguf")
    tight = plan_model(model, hardware=machine(vram_free_mib=300), n_ctx=256)
    launched: list[object] = []

    def refuse_launch(argv: object) -> None:
        launched.append(argv)
        pytest.fail("must not launch")

    monkeypatch.setattr("llmautopilot.llamacpp._Process", refuse_launch)
    # tight plan itself fits (CPU only) but forcing all layers onto the 300 MiB GPU does not
    with pytest.raises(RunRefusedError, match="does NOT fit"):
        run_validation(
            model, tight, server_command=FAKE, env=make_env(), n_gpu_layers=5, startup_timeout=5
        )
    assert not launched


def test_run_validation_force_overrides_the_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = write_tiny_llama(tmp_path / "tiny.gguf")
    tight = plan_model(model, hardware=machine(vram_free_mib=300), n_ctx=256)
    monkeypatch.setenv("FAKE_LLAMA_SCENARIO", "ok")
    r = run_validation(
        model, tight, server_command=FAKE, env=make_env(), n_gpu_layers=5, force=True,
        startup_timeout=30,
    )  # fmt: skip
    assert r.status is RunStatus.VALIDATED and r.estimated_fit == "does_not_fit"
