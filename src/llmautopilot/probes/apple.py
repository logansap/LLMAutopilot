"""Apple Silicon probe."""

from __future__ import annotations

from llmautopilot.env import Environment
from llmautopilot.models import AppleSiliconInfo, ProbeResult
from llmautopilot.probes.system import normalize_arch, sysctl


def probe_apple_silicon(env: Environment) -> ProbeResult[AppleSiliconInfo]:
    if env.system != "Darwin":
        return ProbeResult.unsupported("Apple Silicon probe only applies to macOS")

    translated = False
    if normalize_arch(env.machine) != "arm64":
        # An x86_64 interpreter on Apple Silicon runs under Rosetta and reports x86_64.
        try:
            translated = sysctl(env, "sysctl.proc_translated") == "1"
        except (OSError, TimeoutError, RuntimeError):
            translated = False
        if not translated:
            return ProbeResult.unavailable("Intel Mac (not Apple Silicon)")

    try:
        chip = sysctl(env, "machdep.cpu.brand_string") or None
        memory = int(sysctl(env, "hw.memsize"))
    except (OSError, TimeoutError, RuntimeError, ValueError) as exc:
        return ProbeResult.failed(f"sysctl query failed: {exc}")
    reason = (
        "Python is running under Rosetta; native arm64 Python is needed for MLX"
        if translated
        else None
    )
    return ProbeResult.ok(AppleSiliconInfo(chip, memory, translated), reason)
