"""LLMAutopilot: hardware-aware local LLM execution with llama.cpp."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("llmautopilot")
except PackageNotFoundError:  # running from a source tree that was never installed
    __version__ = "0+unknown"

from llmautopilot.discovery import discover
from llmautopilot.env import Environment
from llmautopilot.gguf import GgufError, read_gguf
from llmautopilot.llamacpp import RunRefusedError, RunResult, RunStatus, run_validation
from llmautopilot.models import HardwareReport, ProbeResult, ProbeStatus
from llmautopilot.plan import EstimatedFit, ExecutionPlan, PlanError, plan_model

__all__ = [
    "Environment",
    "EstimatedFit",
    "ExecutionPlan",
    "GgufError",
    "HardwareReport",
    "PlanError",
    "ProbeResult",
    "ProbeStatus",
    "RunRefusedError",
    "RunResult",
    "RunStatus",
    "__version__",
    "discover",
    "plan_model",
    "read_gguf",
    "run_validation",
]
