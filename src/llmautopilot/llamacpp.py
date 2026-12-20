"""Start llama.cpp's ``llama-server`` on loopback, validate real inference, then stop it.

Safety properties:
* Only a process this module started is ever signalled, and it is always stopped on exit.
* The server binds ``127.0.0.1`` on a random port and requires a random API key.
* The command is an argv list (no shell). Nothing is installed or downloaded.
* Validation is claimed only after a real completion request returned generated tokens.
"""

from __future__ import annotations

import collections
import enum
import json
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
from typing import Any

from llmautopilot.diagnose import Finding, Severity, diagnose_log
from llmautopilot.env import Environment
from llmautopilot.plan import ExecutionPlan
from llmautopilot.probes.nvidia import probe_nvidia

LOG_LINE_LIMIT = 20000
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
    estimated_gpu_mib: int | None
    actual_gpu_buffers_mib: float | None  # CUDA model + KV + compute buffers from the log
    gpu_evidence: str  # "log", "memory", "both" or "none": what showed the GPU was used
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


def _http(
    method: str, port: int, path: str, token: str, body: dict[str, Any] | None, timeout: float
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method=method,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, _json(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, _json(exc.read())


def _json(raw: bytes) -> dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


class _Process:
    """A child process whose combined output is captured in a bounded buffer."""

    def __init__(self, argv: Sequence[str]) -> None:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=flags,
        )
        self.lines: collections.deque[str] = collections.deque(maxlen=LOG_LINE_LIMIT)
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.append(line.rstrip("\n"))

    def text(self) -> str:
        return "\n".join(self.lines)

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=15)
        self._thread.join(timeout=5)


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


def _memory_shows_gpu_use(delta_mib: int | None, estimated_mib: int | None) -> bool:
    """nvidia-smi memory.used grew by a meaningful fraction of the plan's GPU estimate."""
    if delta_mib is None or not estimated_mib:
        return False
    return delta_mib >= max(256, 0.25 * estimated_mib)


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
) -> RunResult:
    """Load the model with llama-server and generate a few tokens.

    ``n_gpu_layers`` defaults to the plan's suggestion. The plan's context and KV type are used
    unchanged. ``server_command`` is the llama-server argv prefix (normally ``[path]``).
    """
    env = env or Environment.real()
    ngl = plan.placement.n_gpu_layers if n_gpu_layers is None else n_gpu_layers
    port = _free_port()
    token = secrets.token_urlsafe(24)
    argv = [
        *server_command, "-m", os.fspath(model_path), "-c", str(plan.request.n_ctx),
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
    model_str = os.fspath(model_path)

    def mask(arg: str) -> str:
        if arg == model_str:
            return "<model>"
        if arg == token:
            return "<api-key>"
        return os.path.basename(arg) if os.path.isabs(arg) else arg

    shown = tuple(mask(a) for a in argv)
    gpu_index = plan.budget.gpu_index
    before = _gpu_used_mib(env, gpu_index) if ngl > 0 else None
    estimated_gpu = plan.placement.gpu_bytes // (1024**2) if ngl > 0 else None

    def result(
        status: RunStatus, stage: str, reason: str, proc: _Process | None, **kw: Any
    ) -> RunResult:
        log = redact(proc.text(), [token]) if proc else ""
        for variant in {model_str, model_str.replace("\\", "/"), os.path.abspath(model_str)}:
            log = log.replace(variant, "<model>")
        facts = parse_startup_log(log) if log else None
        delta = kw.get("delta")
        memory_evidence = ngl > 0 and _memory_shows_gpu_use(delta, estimated_gpu)
        findings = diagnose_log(log, requested_gpu_layers=ngl) if log else []
        findings += kw.get("extra_findings", [])
        if memory_evidence:  # GPU memory grew: a missing log line is not evidence of CPU use
            findings = [f for f in findings if f.id != "no_gpu_evidence"]
        log_evidence = bool(facts and (facts.offloaded_layers or 0) > 0)
        evidence = (
            "both" if log_evidence and memory_evidence
            else "log" if log_evidence else "memory" if memory_evidence else "none"
        )  # fmt: skip
        tail = tuple(log.splitlines()[-40:]) if status is not RunStatus.VALIDATED else ()
        return RunResult(
            status=status, stage=stage, reason=reason, command=shown, requested_gpu_layers=ngl,
            startup_seconds=kw.get("startup_seconds"), tokens_generated=kw.get("tokens"),
            tokens_per_second=kw.get("tps"), output_preview=kw.get("preview"), log_facts=facts,
            gpu_memory_delta_mib=delta, estimated_gpu_mib=estimated_gpu,
            actual_gpu_buffers_mib=facts.device_mib("CUDA") if facts else None,
            gpu_evidence=evidence,
            findings=tuple(findings), log_tail=tail,
        )  # fmt: skip

    try:
        proc = _Process(argv)
    except OSError as exc:
        return result(RunStatus.FAILED, "launch", f"could not start llama-server: {exc}", None)

    started = time.monotonic()
    try:
        # Stage 1: wait until the model is loaded and the server reports healthy.
        while True:
            if proc.proc.poll() is not None:
                return result(
                    RunStatus.FAILED, "load",
                    f"llama-server exited with code {proc.proc.returncode} before becoming ready",
                    proc,
                )  # fmt: skip
            if time.monotonic() - started > startup_timeout:
                return result(
                    RunStatus.FAILED, "load",
                    f"model did not finish loading within {startup_timeout:g}s", proc,
                )  # fmt: skip
            try:
                status, _ = _http("GET", port, "/health", token, None, 5.0)
            except (urllib.error.URLError, OSError, TimeoutError):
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
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            return result(
                RunStatus.FAILED, "inference", f"completion request failed: {exc}", proc,
                startup_seconds=startup, delta=delta,
            )  # fmt: skip
        content = body.get("content")
        raw_timings = body.get("timings")
        timings: dict[str, Any] = raw_timings if isinstance(raw_timings, dict) else {}
        tokens = body.get("tokens_predicted", timings.get("predicted_n"))
        tps = timings.get("predicted_per_second")
        if code != 200 or not isinstance(content, str) or not content.strip() or not tokens:
            return result(
                RunStatus.FAILED, "inference",
                f"completion returned HTTP {code} without generated text", proc,
                startup_seconds=startup, delta=delta,
            )  # fmt: skip
        extras: dict[str, Any] = {
            "startup_seconds": startup, "tokens": int(tokens), "preview": content.strip()[:120],
            "tps": float(tps) if isinstance(tps, (int, float)) else None, "delta": delta,
        }  # fmt: skip

        # Stage 3: did the GPU do what was requested? (Inference working is not enough.)
        facts = parse_startup_log(proc.text())
        memory_evidence = ngl > 0 and _memory_shows_gpu_use(delta, estimated_gpu)
        offloaded = facts.offloaded_layers
        if ngl > 0 and offloaded is not None and offloaded == 0:
            return result(
                RunStatus.DEGRADED, "done",
                f"inference works, but {ngl} GPU layers were requested and the log shows "
                "0 offloaded: running on the CPU", proc, **extras,
            )  # fmt: skip
        if ngl > 0 and offloaded is not None and offloaded < ngl:
            return result(
                RunStatus.DEGRADED, "done",
                f"inference works, but only {offloaded} of {ngl} requested GPU layers were "
                "offloaded", proc, **extras,
            )  # fmt: skip
        if ngl > 0 and offloaded is None and not memory_evidence:
            return result(
                RunStatus.DEGRADED, "done",
                f"inference works, but {ngl} GPU layers were requested and there is no evidence "
                "the GPU was used (no offload line in the log, no GPU memory growth)",
                proc, **extras,
            )  # fmt: skip
        actual = facts.device_mib("CUDA")
        if ngl > 0 and actual and delta is not None and actual - delta > max(512, 0.15 * actual):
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
            return result(
                RunStatus.DEGRADED, "done",
                f"inference works, but GPU allocations ({actual:.0f} MiB) exceed what fit in "
                f"VRAM (memory grew {delta} MiB): expect much lower speed",
                proc, extra_findings=[spill], **extras,
            )  # fmt: skip
        how = (
            f"{offloaded} layers offloaded to GPU (log)"
            if offloaded is not None
            else "GPU use confirmed by GPU memory growth (log had no offload line)"
        )
        return result(
            RunStatus.VALIDATED, "done",
            f"model loaded and generated {int(tokens)} tokens; " + (how if ngl > 0 else "on CPU"),
            proc, **extras,
        )  # fmt: skip
    finally:
        proc.stop()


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
