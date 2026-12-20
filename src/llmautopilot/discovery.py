"""Top-level discovery: run every probe and assemble a :class:`HardwareReport`."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from llmautopilot import __version__
from llmautopilot.env import Environment
from llmautopilot.models import SCHEMA_VERSION, HardwareReport, ProbeResult
from llmautopilot.probes.apple import probe_apple_silicon
from llmautopilot.probes.nvidia import probe_nvidia
from llmautopilot.probes.runtimes import probe_runtimes
from llmautopilot.probes.system import probe_cpu, probe_memory, probe_os

T = TypeVar("T")


def _guard(probe: Callable[[Environment], ProbeResult[T]], env: Environment) -> ProbeResult[T]:
    """Turn an unexpected exception inside a probe into a FAILED result."""
    try:
        return probe(env)
    except Exception as exc:
        return ProbeResult.failed(f"unexpected {type(exc).__name__}: {exc}")


def discover(env: Environment | None = None) -> HardwareReport:
    """Probe the machine (read-only) and return a structured report.

    Pass a custom :class:`Environment` to describe a different (or fake) machine.
    """
    env = env or Environment.real()
    return HardwareReport(
        schema_version=SCHEMA_VERSION,
        llmautopilot_version=__version__,
        os=_guard(probe_os, env),
        cpu=_guard(probe_cpu, env),
        memory=_guard(probe_memory, env),
        nvidia=_guard(probe_nvidia, env),
        apple_silicon=_guard(probe_apple_silicon, env),
        runtimes=probe_runtimes(env),
    )
