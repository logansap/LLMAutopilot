"""LLMAutopilot: hardware-aware local LLM execution (Phase 1: hardware discovery)."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("llmautopilot")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"

from llmautopilot.discovery import discover
from llmautopilot.env import Environment
from llmautopilot.models import HardwareReport, ProbeResult, ProbeStatus

__all__ = ["Environment", "HardwareReport", "ProbeResult", "ProbeStatus", "__version__", "discover"]
