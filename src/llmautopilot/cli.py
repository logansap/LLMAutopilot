"""Command line interface: ``llmautopilot discover [--json]``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import Any

from llmautopilot import __version__
from llmautopilot.discovery import discover
from llmautopilot.models import HardwareReport, ProbeResult, ProbeStatus

GIB = 1024**3


def _gib(n: int | None) -> str:
    return "unknown" if n is None else f"{n / GIB:.1f} GiB"


def _mib_as_gib(n: int | None) -> str:
    return "unknown" if n is None else f"{n / 1024:.1f} GiB"


def _status(result: ProbeResult[Any]) -> str:
    text = result.status.value
    return f"{text} ({result.reason})" if result.reason else text


def format_report(report: HardwareReport) -> str:
    lines = [f"LLMAutopilot {report.llmautopilot_version} - hardware report", ""]

    if (os_info := report.os.value) is not None:
        wsl = " (WSL)" if os_info.is_wsl else ""
        lines.append(f"OS       {os_info.system} {os_info.release}{wsl}, {os_info.machine}")
    else:
        lines.append(f"OS       {_status(report.os)}")

    if (cpu := report.cpu.value) is not None:
        cores = f"{cpu.logical_cores} logical"
        if cpu.physical_cores:
            cores += f" / {cpu.physical_cores} physical"
        lines.append(f"CPU      {cpu.name or 'unknown'} - {cores} cores")
        if cpu.features:
            lines.append(f"         SIMD: {', '.join(cpu.features)}")
    else:
        lines.append(f"CPU      {_status(report.cpu)}")

    if (mem := report.memory.value) is not None:
        lines.append(
            f"RAM      {_gib(mem.total_bytes)} total, {_gib(mem.available_bytes)} available"
        )
    else:
        lines.append(f"RAM      {_status(report.memory)}")

    if (nv := report.nvidia.value) is not None:
        lines.append(
            f"NVIDIA   driver {nv.driver_version or 'unknown'}, "
            f"max CUDA {nv.cuda_version or 'unknown'}"
        )
        for gpu in nv.gpus:
            lines.append(
                f"  GPU {gpu.index}  {gpu.name} - {_mib_as_gib(gpu.memory_total_mib)} VRAM "
                f"({_mib_as_gib(gpu.memory_free_mib)} free), "
                f"compute capability {gpu.compute_capability or 'unknown'}"
            )
    else:
        lines.append(f"NVIDIA   {_status(report.nvidia)}")

    if (apple := report.apple_silicon.value) is not None:
        lines.append(
            f"Apple    {apple.chip or 'Apple Silicon'}, {_gib(apple.unified_memory_bytes)} unified"
        )
        if report.apple_silicon.reason:
            lines.append(f"         note: {report.apple_silicon.reason}")
    else:
        lines.append(f"Apple    {_status(report.apple_silicon)}")

    lines.extend(["", "Runtimes"])
    for name, result in report.runtimes.items():
        if result.status is ProbeStatus.OK and result.value is not None:
            where = result.value.path or "python package"
            lines.append(f"  {name:<18} {result.value.version or '?'}  [{where}]")
        else:
            lines.append(f"  {name:<18} {_status(result)}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llmautopilot",
        description="Hardware-aware local LLM execution. Read-only: changes nothing.",
    )
    parser.add_argument("--version", action="version", version=f"llmautopilot {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    disc = sub.add_parser("discover", help="detect hardware and installed inference runtimes")
    disc.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "discover":
        report = discover()
        print(report.to_json() if args.json else format_report(report))
        return 0
    return 2  # pragma: no cover - argparse enforces a valid subcommand


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
