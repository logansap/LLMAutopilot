"""OS, CPU and RAM probes."""

from __future__ import annotations

import re

from llmautopilot.env import Environment
from llmautopilot.models import CpuInfo, MemoryInfo, OsInfo, ProbeResult

_ARCH_ALIASES = {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64"}

# SIMD flags that matter for CPU inference builds (llama.cpp and friends).
_INTERESTING_FLAGS = (
    "sse4_2", "avx", "avx2", "fma", "f16c", "avx512f", "avx512_vnni", "avx512_bf16",
    "amx_tile", "amx_int8", "amx_bf16", "neon", "asimd", "sve", "i8mm", "asimddp",
)  # fmt: skip


def normalize_arch(machine: str) -> str:
    lowered = machine.lower()
    return _ARCH_ALIASES.get(lowered, lowered)


def _windows_release(release: str, version: str) -> str:
    """platform.release() still says "10" on Windows 11; builds >= 22000 are Windows 11."""
    build = version.split(".")[-1]
    if release == "10" and build.isdigit() and int(build) >= 22000:
        return "11"
    return release


def probe_os(env: Environment) -> ProbeResult[OsInfo]:
    release = _windows_release(env.release, env.version) if env.system == "Windows" else env.release
    is_wsl = env.system == "Linux" and "microsoft" in env.release.lower()
    return ProbeResult.ok(
        OsInfo(
            system=env.system,
            release=release,
            version=env.version,
            machine=normalize_arch(env.machine),
            python_version=env.python_version,
            is_wsl=is_wsl,
        )
    )


def sysctl(env: Environment, key: str) -> str:
    exe = env.which("sysctl") or "sysctl"
    result = env.run([exe, "-n", key], 5.0)
    if result.returncode != 0:
        raise RuntimeError(f"sysctl -n {key} exited with {result.returncode}")
    return result.stdout.strip()


def probe_cpu(env: Environment) -> ProbeResult[CpuInfo]:
    arch = normalize_arch(env.machine)
    if env.system == "Windows":
        try:
            name: str | None = env.windows_cpu_name()
        except (OSError, ImportError) as exc:
            return ProbeResult.failed(f"could not read CPU name from registry: {exc}")
        return ProbeResult.ok(
            CpuInfo(name=name, architecture=arch, logical_cores=env.cpu_count),
            reason="physical core count and SIMD features are not probed on Windows yet",
        )
    if env.system == "Linux":
        try:
            text = env.read_text("/proc/cpuinfo")
        except OSError as exc:
            return ProbeResult.failed(f"cannot read /proc/cpuinfo: {exc}")
        return ProbeResult.ok(_parse_linux_cpuinfo(text, arch, env.cpu_count))
    if env.system == "Darwin":
        try:
            name = sysctl(env, "machdep.cpu.brand_string") or None
            physical = int(sysctl(env, "hw.physicalcpu"))
            logical = int(sysctl(env, "hw.logicalcpu"))
        except (OSError, TimeoutError, RuntimeError, ValueError) as exc:
            return ProbeResult.failed(f"sysctl CPU query failed: {exc}")
        return ProbeResult.ok(
            CpuInfo(name=name, architecture=arch, logical_cores=logical, physical_cores=physical)
        )
    return ProbeResult.unsupported(f"CPU probe not implemented for {env.system!r}")


def _parse_linux_cpuinfo(text: str, arch: str, cpu_count: int | None) -> CpuInfo:
    name: str | None = None
    flags: set[str] = set()
    cores: set[tuple[str, str]] = set()
    processors = 0
    physical_id = ""
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "processor":
            processors += 1
        elif key in ("model name", "Model", "Hardware") and name is None and value:
            name = value
        elif key in ("flags", "Features") and not flags:
            flags = set(value.split())
        elif key == "physical id":
            physical_id = value
        elif key == "core id":
            cores.add((physical_id, value))
    features = tuple(f for f in _INTERESTING_FLAGS if f in flags)
    return CpuInfo(
        name=name,
        architecture=arch,
        logical_cores=cpu_count or processors or None,
        physical_cores=len(cores) or None,
        features=features,
    )


def probe_memory(env: Environment) -> ProbeResult[MemoryInfo]:
    if env.system == "Windows":
        try:
            win_total, win_available = env.windows_memory()
        except (OSError, ImportError, AttributeError) as exc:
            return ProbeResult.failed(f"GlobalMemoryStatusEx failed: {exc}")
        return ProbeResult.ok(MemoryInfo(win_total, win_available))
    if env.system == "Linux":
        try:
            text = env.read_text("/proc/meminfo")
        except OSError as exc:
            return ProbeResult.failed(f"cannot read /proc/meminfo: {exc}")
        fields = {
            m.group(1): int(m.group(2)) * 1024
            for m in re.finditer(r"^(\w+):\s+(\d+)\s*kB", text, re.MULTILINE)
        }
        if "MemTotal" not in fields:
            return ProbeResult.failed("MemTotal missing from /proc/meminfo")
        available = fields.get("MemAvailable")
        reason = None if available is not None else "MemAvailable not reported by this kernel"
        return ProbeResult.ok(MemoryInfo(fields["MemTotal"], available), reason)
    if env.system == "Darwin":
        try:
            total = int(sysctl(env, "hw.memsize"))
        except (OSError, TimeoutError, RuntimeError, ValueError) as exc:
            return ProbeResult.failed(f"sysctl hw.memsize failed: {exc}")
        return ProbeResult.ok(MemoryInfo(total, _darwin_available(env)))
    return ProbeResult.unsupported(f"memory probe not implemented for {env.system!r}")


def _darwin_available(env: Environment) -> int | None:
    """Approximate available RAM as free + inactive + speculative pages (best effort)."""
    try:
        result = env.run([env.which("vm_stat") or "vm_stat"], 5.0)
    except (OSError, TimeoutError):
        return None
    if result.returncode != 0:
        return None
    page = re.search(r"page size of (\d+) bytes", result.stdout)
    if not page:
        return None
    pages = 0
    for label in ("Pages free", "Pages inactive", "Pages speculative"):
        match = re.search(rf"{label}:\s+(\d+)", result.stdout)
        if match:
            pages += int(match.group(1))
    return pages * int(page.group(1)) or None
