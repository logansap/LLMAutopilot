"""Rule-based diagnosis. Findings only describe and suggest; nothing here changes the system.

The log signatures below are patterns llama.cpp is known to print for these failure classes.
They are matched case-insensitively and loosely because wording changes between builds. They are
unit-tested against *representative* lines, not against logs captured from every llama.cpp
version, so treat an unmatched failure as "unknown" rather than "healthy".
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass

from llmautopilot.env import Environment
from llmautopilot.models import HardwareReport, ProbeStatus

MIB = 1024**2


class Severity(enum.StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class Finding:
    id: str
    severity: Severity
    summary: str
    evidence: str | None = None
    suggested_action: str | None = None  # for the human to do; LLMAutopilot never executes it


@dataclass(frozen=True)
class _LogRule:
    id: str
    pattern: str
    severity: Severity
    summary: str
    action: str


_LOG_RULES: tuple[_LogRule, ...] = (
    _LogRule(
        "gpu_out_of_memory",
        r"cudamalloc failed: out of memory|failed to allocate cuda\d* buffer|out of memory",
        Severity.ERROR,
        "The GPU ran out of memory while loading or allocating buffers.",
        "Use fewer GPU layers (-ngl), a smaller context (-c), a quantized KV cache, or close "
        "programs that hold VRAM. Run `llmautopilot plan` to see the estimated budget.",
    ),
    _LogRule(
        "unknown_architecture",
        r"unknown model architecture|unsupported model architecture",
        Severity.ERROR,
        "This llama.cpp build does not know the model's architecture.",
        "Update llama.cpp to a newer build, or use a model with a supported architecture.",
    ),
    _LogRule(
        "model_file_corrupt",
        r"invalid magic|failed to read magic|data is not within the file bounds|"
        r"model is corrupted or incomplete",
        Severity.ERROR,
        "The model file could not be read as a complete GGUF file.",
        "Re-download the model and compare its size/checksum with the source. "
        "`llmautopilot plan --model` checks the file structure.",
    ),
    _LogRule(
        "cuda_driver_too_old",
        r"driver version is insufficient|cuda driver version|"
        r"ptx was compiled with an unsupported toolchain",
        Severity.ERROR,
        "The installed NVIDIA driver is older than this llama.cpp build's CUDA runtime needs.",
        "Use a llama.cpp build for an older CUDA version, or update the NVIDIA driver yourself.",
    ),
    _LogRule(
        "cuda_arch_unsupported",
        r"no kernel image is available for execution on the device",
        Severity.ERROR,
        "This llama.cpp build has no CUDA kernels for your GPU's architecture.",
        "Use a llama.cpp build that targets your GPU's compute capability.",
    ),
    _LogRule(
        "cuda_init_failed",
        r"ggml_cuda_init: failed|no cuda-capable device|cuda error: .*initialization",
        Severity.ERROR,
        "CUDA could not be initialized.",
        "Check `nvidia-smi` works, and that the driver and llama.cpp CUDA build are compatible.",
    ),
    _LogRule(
        "port_in_use",
        r"couldn't bind|address already in use|bind failed",
        Severity.ERROR,
        "The server could not bind its port.",
        "Choose another port or stop the program using it.",
    ),
)


def diagnose_log(
    text: str, *, requested_gpu_layers: int | None = None, max_findings: int = 8
) -> list[Finding]:
    """Match known llama.cpp failure signatures in startup/server output."""
    findings: list[Finding] = []
    lowered = text.lower()
    for rule in _LOG_RULES:
        match = re.search(rule.pattern, lowered)
        if match:
            line = next((ln for ln in text.splitlines() if re.search(rule.pattern, ln.lower())), "")
            findings.append(
                Finding(rule.id, rule.severity, rule.summary, line.strip()[:300], rule.action)
            )
    offloaded = re.search(r"offloaded (\d+)/(\d+) layers to gpu", lowered)
    cuda_found = re.search(r"ggml_cuda_init: found (\d+) cuda device", lowered)
    if requested_gpu_layers and requested_gpu_layers > 0:
        if offloaded and int(offloaded.group(1)) == 0:
            findings.append(
                Finding(
                    "silent_cpu_fallback",
                    Severity.ERROR,
                    f"GPU offload was requested ({requested_gpu_layers} layers) but llama.cpp "
                    "offloaded 0 layers: the model is running entirely on the CPU.",
                    offloaded.group(0),
                    "This llama.cpp build is probably CPU-only, or no usable GPU was found. "
                    "Install a GPU build of llama.cpp that matches your driver.",
                )
            )
        elif not offloaded and not cuda_found:
            findings.append(
                Finding(
                    "no_gpu_evidence",
                    Severity.WARNING,
                    "GPU offload was requested but the log shows no CUDA device and no offload "
                    "line; the GPU was probably not used.",
                    None,
                    "Check the build includes your GPU backend (CUDA, Vulkan, Metal).",
                )
            )
    return findings[:max_findings]


def list_display_adapters(env: Environment) -> list[str] | None:
    """Names of video adapters the OS knows about (None if this cannot be queried)."""
    try:
        if env.system == "Windows":
            exe = env.which("powershell")
            if exe is None:
                return None
            result = env.run(
                [exe, "-NoProfile", "-NonInteractive", "-Command",
                 "(Get-CimInstance Win32_VideoController).Name"],
                20.0,
            )  # fmt: skip
            names = [ln.strip() for ln in result.stdout.splitlines() if ln.strip()]
            return names if result.returncode == 0 else None
        if env.system == "Linux":
            exe = env.which("lspci")
            if exe is None:
                return None
            result = env.run([exe, "-nn"], 10.0)
            if result.returncode != 0:
                return None
            return [
                ln.strip()
                for ln in result.stdout.splitlines()
                if re.search(r"VGA|3D controller|Display controller", ln)
            ]
    except (OSError, TimeoutError):
        return None
    return None


def diagnose_system(report: HardwareReport, adapters: list[str] | None = None) -> list[Finding]:
    """Rules over a hardware report (plus optional OS adapter list) for common setup problems."""
    findings: list[Finding] = []
    nvidia = report.nvidia
    has_nvidia_adapter = any("nvidia" in a.lower() for a in adapters or [])

    if nvidia.status is ProbeStatus.FAILED:
        findings.append(
            Finding(
                "nvidia_probe_failed",
                Severity.ERROR,
                "An NVIDIA GPU may be present but the driver tools failed. GPU inference will "
                "not work, and some runtimes will silently use the CPU instead.",
                nvidia.reason,
                "Fix the NVIDIA driver installation yourself (reinstall or reboot after an "
                "update). LLMAutopilot never changes drivers.",
            )
        )
    elif nvidia.status is ProbeStatus.UNAVAILABLE and has_nvidia_adapter:
        findings.append(
            Finding(
                "nvidia_adapter_without_driver",
                Severity.ERROR,
                "The OS lists an NVIDIA adapter but nvidia-smi is unavailable: the driver is "
                "missing or broken. Inference would silently run on the CPU.",
                "; ".join(a for a in adapters or [] if "nvidia" in a.lower()),
                "Install or repair the NVIDIA driver yourself.",
            )
        )
    elif nvidia.is_ok and nvidia.value is not None:
        for gpu in nvidia.value.gpus:
            total, free = gpu.memory_total_mib, gpu.memory_free_mib
            if total and free is not None and free < total * 0.5:
                findings.append(
                    Finding(
                        "vram_held_by_other_programs",
                        Severity.WARNING,
                        f"GPU {gpu.index} has only {free} of {total} MiB free; other programs "
                        "(for example the desktop, browsers or other models) are using the rest.",
                        None,
                        "Close GPU-heavy programs for more headroom. Plans use free memory.",
                    )
                )

    runtime = report.runtimes.get("llama.cpp")
    if runtime is None or runtime.status is ProbeStatus.UNAVAILABLE:
        findings.append(
            Finding(
                "llama_cpp_missing",
                Severity.ERROR,
                "No llama.cpp server (llama-server) was found on PATH.",
                runtime.reason if runtime else None,
                "Install a llama.cpp release for your hardware yourself and put llama-server "
                "on PATH (or pass --llama-server).",
            )
        )
    elif runtime.status is ProbeStatus.FAILED:
        findings.append(
            Finding(
                "llama_cpp_unusable",
                Severity.WARNING,
                "llama.cpp was found but its version could not be read.",
                runtime.reason,
                "Run the binary manually with --version to see why it fails.",
            )
        )

    mem = report.memory.value
    if mem is not None and mem.available_bytes is not None and mem.available_bytes < 2048 * MIB:
        findings.append(
            Finding(
                "low_available_ram",
                Severity.WARNING,
                f"Only {mem.available_bytes // MIB} MiB of RAM is available.",
                None,
                "Close other programs before loading models.",
            )
        )
    if report.apple_silicon.is_ok:
        findings.append(
            Finding(
                "metal_not_modelled",
                Severity.INFO,
                "Apple Silicon detected; Metal memory planning is not implemented in this "
                "release and has not been validated.",
            )
        )
    return findings
