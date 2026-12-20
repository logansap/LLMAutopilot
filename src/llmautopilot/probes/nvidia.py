"""NVIDIA GPU probe based on ``nvidia-smi`` (read-only; never touches drivers)."""

from __future__ import annotations

import csv
import re

from llmautopilot.env import Environment
from llmautopilot.models import NvidiaGpu, NvidiaInfo, ProbeResult

_WINDOWS_FALLBACK = r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
_FIELDS = "index,name,memory.total,memory.used,memory.free,driver_version,compute_cap"
_FIELDS_NO_CC = "index,name,memory.total,memory.used,memory.free,driver_version"
_NOT_AVAILABLE = {"", "n/a", "[n/a]", "[not supported]", "not supported"}


def _find_nvidia_smi(env: Environment) -> str | None:
    found = env.which("nvidia-smi")
    if found is None and env.system == "Windows":
        found = env.which(_WINDOWS_FALLBACK)
    return found


def probe_nvidia(env: Environment) -> ProbeResult[NvidiaInfo]:
    if env.system == "Darwin":
        return ProbeResult.unsupported("NVIDIA GPUs are not supported by current macOS")
    exe = _find_nvidia_smi(env)
    if exe is None:
        return ProbeResult.unavailable("nvidia-smi not found (no NVIDIA driver installed?)")
    try:
        result = env.run([exe, f"--query-gpu={_FIELDS}", "--format=csv,noheader,nounits"], 10.0)
        with_cc = True
        if result.returncode != 0 and "compute_cap" in result.output.lower():
            # Older drivers do not know the compute_cap field; retry without it.
            result = env.run(
                [exe, f"--query-gpu={_FIELDS_NO_CC}", "--format=csv,noheader,nounits"], 10.0
            )
            with_cc = False
    except TimeoutError as exc:
        return ProbeResult.failed(f"nvidia-smi timed out: {exc}")
    except OSError as exc:
        return ProbeResult.failed(f"could not execute nvidia-smi: {exc}")

    if result.returncode != 0:
        message = _first_line(result.output)
        if "no devices were found" in result.output.lower():
            return ProbeResult.unavailable(f"driver present but no NVIDIA GPU visible: {message}")
        return ProbeResult.failed(f"nvidia-smi exited with {result.returncode}: {message}")

    try:
        gpus, driver = _parse_gpus(result.stdout, with_cc)
    except ValueError as exc:
        return ProbeResult.failed(f"could not parse nvidia-smi output: {exc}")
    if not gpus:
        return ProbeResult.unavailable("nvidia-smi reported no GPUs")
    return ProbeResult.ok(
        NvidiaInfo(driver_version=driver, cuda_version=_cuda_version(env, exe), gpus=gpus)
    )


def _first_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return "(no output)"


def _opt_int(value: str) -> int | None:
    value = value.strip()
    if value.lower() in _NOT_AVAILABLE:
        return None
    return int(float(value))


def _opt_str(value: str) -> str | None:
    value = value.strip()
    return None if value.lower() in _NOT_AVAILABLE else value


def _parse_gpus(stdout: str, with_cc: bool) -> tuple[tuple[NvidiaGpu, ...], str | None]:
    expected = 7 if with_cc else 6
    gpus: list[NvidiaGpu] = []
    driver: str | None = None
    for row in csv.reader(stdout.splitlines(), skipinitialspace=True):
        if not row:
            continue
        if len(row) != expected:
            raise ValueError(f"expected {expected} columns, got {len(row)}: {row!r}")
        index = _opt_int(row[0])
        if index is None:
            raise ValueError(f"missing GPU index in {row!r}")
        driver = driver or _opt_str(row[5])
        gpus.append(
            NvidiaGpu(
                index=index,
                name=row[1].strip(),
                memory_total_mib=_opt_int(row[2]),
                memory_used_mib=_opt_int(row[3]),
                memory_free_mib=_opt_int(row[4]),
                compute_capability=_opt_str(row[6]) if with_cc else None,
            )
        )
    return tuple(gpus), driver


def _cuda_version(env: Environment, exe: str) -> str | None:
    """Highest CUDA version the driver supports, from the nvidia-smi banner (best effort)."""
    try:
        result = env.run([exe], 10.0)
    except (OSError, TimeoutError):
        return None
    match = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", result.stdout)
    return match.group(1) if match else None
