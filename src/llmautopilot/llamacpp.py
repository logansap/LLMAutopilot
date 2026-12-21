"""Start llama.cpp's ``llama-server`` on loopback, validate real inference, then stop it.

Safety properties:
* Only a process this module started is ever signalled, and it is always stopped on exit.
* The server binds ``127.0.0.1`` on a random port and requires a random API key.
* The command is an argv list (no shell). Nothing is installed or downloaded.
* Validation is claimed only after a real completion request returned generated tokens AND the
  server's own log confirmed the requested number of GPU layers.
* Only single-GPU machines are supported: with several NVIDIA GPUs ``run`` refuses to start,
  because the device mapping between nvidia-smi and llama.cpp is not verified.
* HTTP to the child uses no proxy, follows no redirects, and reads bounded responses.
"""

from __future__ import annotations

import collections
import enum
import http.client
import json
import math
import os
import re
import secrets
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from llmautopilot.diagnose import Finding, Severity, diagnose_log
from llmautopilot.env import Environment
from llmautopilot.plan import EstimatedFit, ExecutionPlan, PlanError, estimate_for_layers
from llmautopilot.probes.nvidia import probe_nvidia

LOG_HEAD_BYTES = 2 * 1024 * 1024  # start of the log: offload and buffer lines live here
LOG_TAIL_BYTES = 2 * 1024 * 1024  # end of the log: the most recent output
MAX_LOG_LINE_BYTES = 8192  # longer lines are truncated
MAX_RESPONSE_BYTES = 1024 * 1024
DEFAULT_PROMPT = "The capital of France is"


class RunStatus(enum.StrEnum):
    VALIDATED = "validated"  # loaded, generated tokens, and GPU use matched the request
    DEGRADED = "degraded"  # generated tokens, but GPU offload did not match the request
    FAILED = "failed"


@dataclass(frozen=True)
class BufferSize:
    device: str
    kind: str
    mib: float


@dataclass(frozen=True)
class LogFacts:
    cuda_devices_found: int | None
    offloaded_layers: int | None
    total_layers: int | None
    buffers: tuple[BufferSize, ...]

    def device_mib(self, prefix: str) -> float | None:
        """Total buffer MiB on devices whose name starts with ``prefix`` (None if no lines)."""
        values = [
            b.mib for b in self.buffers if b.device.startswith(prefix) and "Host" not in b.device
        ]
        return sum(values) if values else None


_BUFFER_RE = re.compile(
    r"(?P<dev>[A-Za-z_]+\d*)\s+(?:(?P<kind>model|KV|compute|output|RS)\s+)?"
    r"buffer size\s*=\s*(?P<mib>[\d.]+)\s*MiB"
)


def parse_startup_log(text: str) -> LogFacts:
    cuda = re.search(r"ggml_cuda_init: found (\d+) CUDA devices?", text)
    if cuda is None:  # newer builds list devices as "- CUDA0 : NVIDIA ... (8187 MiB, ...)"
        listed = set(re.findall(r"^\S*\s*\w*\s*\w*\s*\w*:\s*-\s+(CUDA\d+)\s*:", text, re.MULTILINE))
        listed |= set(re.findall(r"\bcommon_param:\s+-\s+(CUDA\d+)\s*:", text))
        cuda_devices = len(listed) or None
    else:
        cuda_devices = int(cuda.group(1))
    off = re.search(r"offloaded (\d+)/(\d+) layers to GPU", text)
    buffers = tuple(
        BufferSize(m["dev"], m["kind"] or "model", float(m["mib"]))
        for m in _BUFFER_RE.finditer(text)
    )
    return LogFacts(
        cuda_devices_found=cuda_devices,
        offloaded_layers=int(off.group(1)) if off else None,
        total_layers=int(off.group(2)) if off else None,
        buffers=buffers,
    )


@dataclass(frozen=True)
class RunResult:
    status: RunStatus
    stage: str  # last stage reached: launch, load, inference, done
    reason: str
    command: tuple[str, ...]  # arguments with the model path and API key masked
    requested_gpu_layers: int
    startup_seconds: float | None
    tokens_generated: int | None
    tokens_per_second: float | None
    output_preview: str | None
    log_facts: LogFacts | None
    gpu_memory_delta_mib: int | None  # NVIDIA memory.used after load minus before launch
    estimated_gpu_mib: int | None  # estimate for the layers actually requested (re-computed)
    estimated_fit: str  # fit verdict for the layers actually requested
    actual_gpu_buffers_mib: float | None  # CUDA model + KV + compute buffers from the log
    gpu_evidence: str  # "log+memory", "log" or "none": what showed the requested GPU offload
    findings: tuple[Finding, ...]
    log_tail: tuple[str, ...]  # last log lines (paths redacted), kept for failures


def redact(text: str, extra: Sequence[str] = ()) -> str:
    """Hide the home directory (and any given strings) from text meant to be shared."""
    for secret in (os.path.expanduser("~"), *extra):
        if secret and len(secret) > 3:
            text = text.replace(secret, "~" if secret == os.path.expanduser("~") else "<redacted>")
    return text


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects: the API key must never be forwarded anywhere else."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


# No proxies (environment proxy settings must not capture loopback traffic), no redirects.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
_NET_ERRORS = (urllib.error.URLError, OSError, http.client.HTTPException, ValueError)


def _read_bounded(response: Any) -> bytes:
    data: bytes = response.read(MAX_RESPONSE_BYTES + 1)
    if len(data) > MAX_RESPONSE_BYTES:
        raise ValueError(f"response larger than {MAX_RESPONSE_BYTES} bytes")
    return data


def _http(
    method: str, port: int, path: str, token: str, body: dict[str, Any] | None, timeout: float
) -> tuple[int, dict[str, Any]]:
    """One loopback request. Raises one of ``_NET_ERRORS`` for transport/protocol problems."""
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            return response.status, _json(_read_bounded(response))
    except urllib.error.HTTPError as exc:  # includes refused redirects (3xx)
        try:
            return exc.code, _json(_read_bounded(exc))
        finally:
            exc.close()


def _json(raw: bytes) -> dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8", errors="replace"))
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


class _Process:
    """A child process whose combined output is captured in bounded, lock-protected buffers.

    Memory is bounded at about LOG_HEAD_BYTES + LOG_TAIL_BYTES regardless of how much the child
    prints, and no single line is kept longer than MAX_LOG_LINE_BYTES.
    """

    def __init__(self, argv: Sequence[str]) -> None:
        self._lock = threading.Lock()
        self._head: list[str] = []
        self._head_bytes = 0
        self._tail: collections.deque[str] = collections.deque()
        self._tail_bytes = 0
        self._omitted = 0
        self.proc = subprocess.Popen(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            self._thread = threading.Thread(target=self._pump, daemon=True)
            self._thread.start()
        except BaseException:
            self.stop()  # never leave a child running if we could not start reading it
            raise

    def _add(self, line: str) -> None:
        size = len(line) + 1
        with self._lock:
            if self._head_bytes < LOG_HEAD_BYTES:
                self._head.append(line)
                self._head_bytes += size
                return
            self._tail.append(line)
            self._tail_bytes += size
            while self._tail_bytes > LOG_TAIL_BYTES and self._tail:
                self._tail_bytes -= len(self._tail.popleft()) + 1
                self._omitted += 1

    def _pump(self) -> None:
        stream = self.proc.stdout
        assert stream is not None
        try:
            while True:
                chunk = stream.readline(MAX_LOG_LINE_BYTES + 1)
                if not chunk:
                    return
                if len(chunk) > MAX_LOG_LINE_BYTES and not chunk.endswith(b"\n"):
                    while True:  # drop the rest of an overlong line
                        rest = stream.readline(MAX_LOG_LINE_BYTES)
                        if not rest or rest.endswith(b"\n"):
                            break
                    chunk = chunk[:MAX_LOG_LINE_BYTES] + b" [line truncated]"
                self._add(chunk.rstrip(b"\r\n").decode("utf-8", errors="replace"))
        except (OSError, ValueError):  # pipe closed while stopping
            return

    def text(self) -> str:
        with self._lock:
            parts = list(self._head)
            if self._omitted:
                parts.append(f"[... {self._omitted} log lines omitted ...]")
            parts.extend(self._tail)
        return "\n".join(parts)

    def stop(self) -> None:
        """Terminate then kill the child; safe to call repeatedly and never raises OSError."""
        try:
            if self.proc.poll() is None:
                try:
                    self.proc.terminate()
                    self.proc.wait(timeout=15)
                except (subprocess.TimeoutExpired, OSError):
                    self.proc.kill()
                    self.proc.wait(timeout=15)
        except (subprocess.TimeoutExpired, OSError):
            pass  # nothing more we can do; the OS reaps it when we exit
        finally:
            thread = getattr(self, "_thread", None)
            if thread is not None:
                thread.join(timeout=5)
            # Closing a pipe another thread is blocked reading can deadlock: close it only when
            # the reader has finished (otherwise the daemon thread ends with the process).
            if self.proc.stdout is not None and (thread is None or not thread.is_alive()):
                self.proc.stdout.close()


def _gpu_used_mib(env: Environment, index: int | None) -> int | None:
    result = probe_nvidia(env)
    if result.value is None:
        return None
    for gpu in result.value.gpus:
        if (index is None or gpu.index == index) and gpu.memory_used_mib is not None:
            return gpu.memory_used_mib
    return None


def supports_flag(server_command: Sequence[str], flag: str, timeout: float = 30.0) -> bool:
    """True if ``llama-server --help`` mentions ``flag`` (False if help cannot be read)."""
    try:
        proc = subprocess.run(
            [*server_command, "--help"], capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout, stdin=subprocess.DEVNULL, check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return False
    return flag in f"{proc.stdout}\n{proc.stderr}"


def _gpu_count(env: Environment) -> int | None:
    """Number of NVIDIA GPUs nvidia-smi reports (None if it cannot be determined)."""
    result = probe_nvidia(env)
    return len(result.value.gpus) if result.value is not None else None


def _valid_tps(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and 0 < value < 1e6 else None


class RunRefusedError(PlanError):
    """The estimate says the requested configuration does not fit; pass ``force=True`` to try."""


def refusal_message(plan: ExecutionPlan, n_gpu_layers: int) -> str | None:
    """Why ``run`` should not start (estimated not to fit), or None if it may proceed."""
    _, fit = estimate_for_layers(plan, n_gpu_layers)
    if fit is not EstimatedFit.DOES_NOT_FIT:
        return None
    return (
        "refusing to start: the estimate says the model does NOT fit the memory budget at "
        f"context {plan.request.n_ctx} with -ngl {n_gpu_layers}. Nothing was changed. See "
        "`llmautopilot plan --model ...` for alternatives, or pass force=True / --force to try "
        "anyway."
    )


class _Result(Protocol):
    def __call__(
        self, status: RunStatus, stage: str, reason: str, proc: _Process | None, **kw: Any
    ) -> RunResult: ...


def run_validation(
    model_path: str | os.PathLike[str],
    plan: ExecutionPlan,
    *,
    server_command: Sequence[str],
    n_gpu_layers: int | None = None,
    prompt: str = DEFAULT_PROMPT,
    max_tokens: int = 16,
    startup_timeout: float = 600.0,
    request_timeout: float = 120.0,
    env: Environment | None = None,
    force: bool = False,
) -> RunResult:
    """Load the model with llama-server and generate a few tokens, then stop the server.

    Raises :class:`RunRefusedError` before starting anything if the estimate for the layers
    actually requested says the model does not fit, unless ``force=True``.

    ``n_gpu_layers`` defaults to the plan's suggestion; if it differs, the memory estimate and fit
    verdict in the result are recomputed for the layers actually used. The plan's context and KV
    type are used unchanged. ``server_command`` is the llama-server argv prefix.
    """
    env = env or Environment.real()
    ngl = plan.placement.n_gpu_layers if n_gpu_layers is None else n_gpu_layers
    if ngl < 0:
        raise PlanError("n_gpu_layers must be >= 0")
    refusal = refusal_message(plan, ngl)
    if refusal is not None and not force:
        raise RunRefusedError(refusal)
    placement, fit = estimate_for_layers(plan, ngl)
    estimated_gpu = placement.gpu_bytes // (1024**2) if ngl > 0 else None
    port = _free_port()
    token = secrets.token_urlsafe(24)
    model_str = os.fspath(model_path)
    argv = [
        *server_command, "-m", model_str, "-c", str(plan.request.n_ctx),
        "-ngl", str(ngl), "--host", "127.0.0.1", "--port", str(port), "--api-key", token,
    ]  # fmt: skip
    if supports_flag(server_command, "--verbosity"):
        argv += ["--verbosity", "4"]  # the offload and buffer-size lines are only logged at 4
    if supports_flag(server_command, "--fit"):
        # Newer llama.cpp adjusts unset settings to fit memory by default. Context and GPU
        # layers are always set explicitly above; --fit off guarantees nothing else is
        # silently changed either.
        argv += ["--fit", "off"]
    if plan.request.kv_type != "f16":
        argv += ["--cache-type-k", plan.request.kv_type, "--cache-type-v", plan.request.kv_type]
        argv += ["-fa", "on"]

    def mask(arg: str) -> str:
        if arg == model_str:
            return "<model>"
        if arg == token:
            return "<api-key>"
        return os.path.basename(arg) if os.path.isabs(arg) else arg

    shown = tuple(mask(a) for a in argv)
    gpu_index = plan.budget.gpu_index

    def result(
        status: RunStatus, stage: str, reason: str, proc: _Process | None, **kw: Any
    ) -> RunResult:
        log = redact(proc.text(), [token]) if proc else ""
        for variant in {model_str, model_str.replace("\\", "/"), os.path.abspath(model_str)}:
            log = log.replace(variant, "<model>")
        facts = parse_startup_log(log) if log else None
        delta = kw.get("delta")
        findings = diagnose_log(log, requested_gpu_layers=ngl) if log else []
        findings += kw.get("extra_findings", [])
        tail = tuple(log.splitlines()[-40:]) if status is not RunStatus.VALIDATED else ()
        return RunResult(
            status=status, stage=stage, reason=reason, command=shown, requested_gpu_layers=ngl,
            startup_seconds=kw.get("startup_seconds"), tokens_generated=kw.get("tokens"),
            tokens_per_second=kw.get("tps"), output_preview=kw.get("preview"), log_facts=facts,
            gpu_memory_delta_mib=delta, estimated_gpu_mib=estimated_gpu,
            estimated_fit=fit.value,
            actual_gpu_buffers_mib=facts.device_mib("CUDA") if facts else None,
            gpu_evidence=kw.get("evidence", "none"),
            findings=tuple(findings), log_tail=tail,
        )  # fmt: skip

    before: int | None = None
    if ngl > 0:
        gpus = _gpu_count(env)
        if gpus is not None and gpus > 1:
            return result(
                RunStatus.FAILED, "launch",
                f"refusing to run: {gpus} NVIDIA GPUs detected. v0.1.0 supports single-GPU "
                "machines only because the mapping between nvidia-smi and llama.cpp devices "
                "is not verified. Run on one GPU yourself (for example CUDA_VISIBLE_DEVICES) "
                "and use plain llama-server, or use -ngl 0.", None,
            )  # fmt: skip
        before = _gpu_used_mib(env, gpu_index)

    try:
        proc = _Process(argv)
    except OSError as exc:
        return result(RunStatus.FAILED, "launch", f"could not start llama-server: {exc}", None)

    started = time.monotonic()
    try:
        return _validate(
            proc, port, token, ngl, plan, prompt, max_tokens, startup_timeout, request_timeout,
            started, before, estimated_gpu, env, gpu_index, result,
        )  # fmt: skip
    except Exception as exc:  # never leak an exception past cleanup; report it instead
        return result(
            RunStatus.FAILED, "inference", f"unexpected {type(exc).__name__}: {exc}", proc
        )
    finally:
        proc.stop()  # also runs for KeyboardInterrupt / cancellation


def _validate(
    proc: _Process, port: int, token: str, ngl: int, plan: ExecutionPlan, prompt: str,
    max_tokens: int, startup_timeout: float, request_timeout: float, started: float,
    before: int | None, estimated_gpu: int | None, env: Environment, gpu_index: int | None,
    result: _Result,
) -> RunResult:  # fmt: skip
    # Stage 1: wait until the model is loaded and the server reports healthy.
    while True:
        if proc.proc.poll() is not None:
            return result(
                RunStatus.FAILED, "load",
                f"llama-server exited with code {proc.proc.returncode} before becoming ready",
                proc,
            )  # fmt: skip
        remaining = startup_timeout - (time.monotonic() - started)
        if remaining <= 0:
            return result(
                RunStatus.FAILED, "load",
                f"model did not finish loading within {startup_timeout:g}s", proc,
            )  # fmt: skip
        try:
            status, _ = _http("GET", port, "/health", token, None, min(5.0, remaining))
        except _NET_ERRORS:
            status = 0
        if status == 200:
            break
        time.sleep(0.5)
    startup = time.monotonic() - started
    after = _gpu_used_mib(env, gpu_index) if ngl > 0 else None
    delta = after - before if after is not None and before is not None else None

    # Stage 2: real inference.
    try:
        code, body = _http(
            "POST", port, "/completion", token,
            {"prompt": prompt, "n_predict": max_tokens, "temperature": 0, "stream": False},
            request_timeout,
        )  # fmt: skip
    except _NET_ERRORS as exc:
        return result(
            RunStatus.FAILED, "inference", f"completion request failed: {exc}", proc,
            startup_seconds=startup, delta=delta,
        )  # fmt: skip
    content = body.get("content")
    raw_timings = body.get("timings")
    timings: dict[str, Any] = raw_timings if isinstance(raw_timings, dict) else {}
    tokens = body.get("tokens_predicted", timings.get("predicted_n"))
    valid_tokens = (
        isinstance(tokens, int) and not isinstance(tokens, bool) and 1 <= tokens <= max_tokens
    )
    if code != 200 or not isinstance(content, str) or not content.strip() or not valid_tokens:
        return result(
            RunStatus.FAILED, "inference",
            f"completion returned HTTP {code} without valid generated text or token count "
            f"(tokens_predicted={tokens!r}, requested at most {max_tokens})", proc,
            startup_seconds=startup, delta=delta,
        )  # fmt: skip
    assert isinstance(tokens, int)
    tps = _valid_tps(timings.get("predicted_per_second"))
    extras: dict[str, Any] = {
        "startup_seconds": startup, "tokens": tokens, "preview": content.strip()[:120],
        "tps": tps, "delta": delta,
    }  # fmt: skip

    # Stage 3: did the GPU do what was requested? Inference working is not enough, and global
    # GPU memory growth alone is not enough either (other programs can change it): the server's
    # own log must confirm the requested number of offloaded layers.
    if ngl == 0:
        return result(
            RunStatus.VALIDATED, "done", f"model loaded and generated {tokens} tokens on the CPU",
            proc, **extras,
        )  # fmt: skip
    facts = parse_startup_log(proc.text())
    expected = min(ngl, facts.total_layers) if facts.total_layers else ngl
    offloaded = facts.offloaded_layers

    def degraded(reason: str, **more: Any) -> RunResult:
        return result(RunStatus.DEGRADED, "done", f"inference works, but {reason}", proc,
                      **{**extras, **more})  # fmt: skip

    if facts.cuda_devices_found is not None and facts.cuda_devices_found > 1:
        return degraded(
            f"llama.cpp reports {facts.cuda_devices_found} CUDA devices; multi-GPU runs are not "
            "supported or verified in v0.1.0"
        )
    if offloaded is None:
        return degraded(
            f"{ngl} GPU layers were requested and the log has no offload line, so offload cannot "
            "be verified (is this llama.cpp build old? global GPU memory growth is not accepted "
            "as proof)"
        )
    if offloaded == 0:
        return degraded(
            f"{ngl} GPU layers were requested and the log shows 0 offloaded: running on the CPU"
        )
    if offloaded < expected:
        return degraded(f"only {offloaded} of {expected} requested GPU layers were offloaded")
    actual = facts.device_mib("CUDA")
    if not actual:
        return degraded(
            f"the log reports {offloaded} layers offloaded but no CUDA buffer sizes, so the "
            "offload is only partly confirmed"
        )
    if delta is not None and actual - delta > max(512, 0.15 * actual):
        spill = Finding(
            "gpu_memory_oversubscribed",
            Severity.WARNING,
            f"llama.cpp allocated {actual:.0f} MiB of GPU buffers but nvidia-smi memory grew "
            f"by only {delta} MiB: the driver is probably spilling GPU allocations into "
            "system memory (Windows 'sysmem fallback'), which makes generation much slower.",
            None,
            "Use fewer GPU layers (-ngl), a smaller context (-c) or a quantized KV cache so "
            "everything fits in VRAM. Plans use free VRAM for this reason.",
        )
        return degraded(
            f"GPU allocations ({actual:.0f} MiB) exceed what fit in VRAM (memory grew "
            f"{delta} MiB): expect much lower speed", extra_findings=[spill], evidence="log",
        )  # fmt: skip
    corroborated = estimated_gpu is not None and delta is not None and delta >= 0.5 * actual
    return result(
        RunStatus.VALIDATED, "done",
        f"model loaded and generated {tokens} tokens; {offloaded}/{facts.total_layers} layers "
        f"offloaded to GPU (log, {actual:.0f} MiB of CUDA buffers)"
        + ("; GPU memory growth agrees" if corroborated else ""),
        proc, **{**extras, "evidence": "log+memory" if corroborated else "log"},
    )  # fmt: skip


def hint_for_failure(result: RunResult) -> list[Finding]:
    """Findings for a failed run, always including a generic one so failures are never silent."""
    findings = list(result.findings)
    if result.status is RunStatus.FAILED and not any(
        f.severity is Severity.ERROR for f in findings
    ):
        findings.append(
            Finding(
                "unrecognized_failure",
                Severity.WARNING,
                "The failure did not match any known signature.",
                result.reason,
                "Read the log tail below and try `llmautopilot doctor --log <file>`.",
            )
        )
    return findings
