"""Build HardwareReports for fake machines."""

from __future__ import annotations

from llmautopilot import discover
from llmautopilot.models import HardwareReport
from tests.fakes import fail, make_env, ok
from tests.test_nvidia import QUERY

CPUINFO = "processor\t: 0\nmodel name\t: Fake CPU\nflags\t\t: avx2\n"


def meminfo(available_mib: int, total_mib: int | None = None) -> str:
    total = total_mib or max(available_mib * 2, 1024)
    return f"MemTotal: {total * 1024} kB\nMemAvailable: {available_mib * 1024} kB\n"


def machine(
    *,
    vram_free_mib: int | None = None,
    vram_total_mib: int = 8188,
    ram_mib: int = 16000,
    gpus: int = 1,
    llama_cpp: bool = False,
    nvidia_broken: bool = False,
) -> HardwareReport:
    commands: dict[tuple[str, ...], object] = {}
    executables: list[str] = []
    if vram_free_mib is not None or nvidia_broken:
        executables.append("nvidia-smi")
        if nvidia_broken:
            commands[QUERY] = fail(9, stdout="NVIDIA-SMI has failed: couldn't communicate")
        else:
            rows = "".join(
                f"{i}, NVIDIA Test GPU {i}, {vram_total_mib}, "
                f"{vram_total_mib - (vram_free_mib or 0)}, "
                f"{vram_free_mib}, 560.94, 8.9\n"
                for i in range(gpus)
            )
            commands[QUERY] = ok(rows)
            commands[("nvidia-smi",)] = ok("CUDA Version: 12.6")
    if llama_cpp:
        executables.append("llama-server")
        commands[("llama-server", "--version")] = ok(stderr="version: 4567 (abcdef0)")
    env = make_env(
        files={"/proc/cpuinfo": CPUINFO, "/proc/meminfo": meminfo(ram_mib)},
        executables=executables,
        commands=commands,  # type: ignore[arg-type]
    )
    return discover(env)
