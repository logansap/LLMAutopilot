"""Hardware-aware execution planning for local GGUF models on llama.cpp.

A plan is an *unverified estimate*: it never states that a model will run. Only actually loading
the model (the ``run`` command) can validate it.
"""

from __future__ import annotations

import enum
import json
import os
from dataclasses import dataclass
from typing import Any

from llmautopilot import __version__
from llmautopilot.discovery import discover
from llmautopilot.estimate import (
    ASSUMPTIONS,
    DEFAULT_UBATCH,
    KV_TYPE_BYTES,
    MIB,
    ModelInfo,
    Placement,
    describe_model,
    max_context,
    place,
)
from llmautopilot.gguf import GgufError, GgufFile, read_gguf
from llmautopilot.models import HardwareReport, ProbeStatus, to_jsonable

PLAN_SCHEMA_VERSION = 1
DEFAULT_CONTEXT = 4096
DEFAULT_MARGIN = 0.10

DISCLAIMER = (
    "UNVERIFIED ESTIMATE. This plan is computed from the model file and a hardware snapshot. "
    "It does not prove the model will load or run; only starting it can show that."
)

# Architectures that llama.cpp has supported for a long time. Recognition here does not prove
# that *your* installed build supports the model; only loading it does.
KNOWN_ARCHITECTURES = frozenset(
    {
        "llama", "falcon", "gpt2", "gptneox", "mpt", "starcoder", "starcoder2", "bloom",
        "stablelm", "qwen", "qwen2", "qwen2moe", "qwen3", "qwen3moe", "phi2", "phi3", "gemma",
        "gemma2", "gemma3", "internlm2", "minicpm", "orion", "olmo", "olmo2", "command-r",
        "dbrx", "deepseek", "deepseek2", "granite", "granitemoe", "mamba", "chatglm", "glm4",
        "exaone", "nemotron", "openelm", "refact", "codeshell", "xverse", "plamo", "jais",
    }
)  # fmt: skip


class EstimatedFit(enum.StrEnum):
    FULL_GPU = "full_gpu"
    PARTIAL_GPU = "partial_gpu"
    CPU_ONLY = "cpu_only"
    DOES_NOT_FIT = "does_not_fit"


class CheckStatus(enum.StrEnum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Check:
    name: str
    status: CheckStatus
    detail: str


@dataclass(frozen=True)
class PlanRequest:
    n_ctx: int
    n_ctx_is_default: bool
    kv_type: str
    margin: float
    n_ubatch: int
    gpu_index: int | None  # explicit user choice, if any
    max_gpu_layers: int | None


@dataclass(frozen=True)
class MemoryBudget:
    source: str  # "detected" or "override"
    gpu_index: int | None
    gpu_name: str | None
    gpu_free_bytes: int | None
    gpu_usable_bytes: int | None  # free x (1 - margin); None means no GPU is used for planning
    ram_available_bytes: int
    ram_usable_bytes: int


@dataclass(frozen=True)
class ContextLimits:
    n_ctx_train: int | None
    max_ctx_full_gpu: int | None
    max_ctx_any: int | None  # largest context that fits at all (possibly CPU/partial)


@dataclass(frozen=True)
class Alternative:
    """An option the user could choose. Never applied automatically."""

    description: str
    n_ctx: int
    kv_type: str
    n_gpu_layers: int
    estimated_fit: EstimatedFit
    tradeoff: str


@dataclass(frozen=True)
class ExecutionPlan:
    schema_version: int
    llmautopilot_version: str
    verified: bool  # always False for a plan; only a validated run can say otherwise
    disclaimer: str
    model: ModelInfo
    request: PlanRequest
    budget: MemoryBudget
    placement: Placement
    estimated_fit: EstimatedFit
    limits: ContextLimits
    llama_cpp_args: tuple[str, ...]  # arguments (without the model path) matching this plan
    checks: tuple[Check, ...]
    alternatives: tuple[Alternative, ...]
    warnings: tuple[str, ...]
    assumptions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        data = to_jsonable(self)
        assert isinstance(data, dict)
        # Per-layer arrays are working data, not part of the user-facing report.
        model = data["model"]
        model.pop("layer_bytes", None)
        model.pop("layer_kv_values", None)
        return data

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def _classify(p: Placement) -> EstimatedFit:
    if not p.fits_host or not p.fits_gpu:
        return EstimatedFit.DOES_NOT_FIT
    if p.n_gpu_layers == 0:
        return EstimatedFit.CPU_ONLY
    if p.n_gpu_layers == p.total_offload_units:
        return EstimatedFit.FULL_GPU
    return EstimatedFit.PARTIAL_GPU


def estimate_for_layers(plan: ExecutionPlan, n_gpu_layers: int) -> tuple[Placement, EstimatedFit]:
    """Re-estimate ``plan`` for an explicit ``-ngl``: same context, KV type and memory budget.

    Use this whenever the layers actually used differ from ``plan.placement.n_gpu_layers``, so the
    reported memory estimate and fit verdict describe what is really being run.
    """
    if n_gpu_layers < 0:
        raise PlanError("n_gpu_layers must be >= 0")
    if n_gpu_layers == plan.placement.n_gpu_layers:
        return plan.placement, plan.estimated_fit
    placement = place(
        plan.model, plan.request.n_ctx, plan.request.kv_type, plan.budget.gpu_usable_bytes,
        plan.budget.ram_usable_bytes, plan.request.n_ubatch, exact_gpu_layers=n_gpu_layers,
    )  # fmt: skip
    return placement, _classify(placement)


def _select_budget(
    hardware: HardwareReport,
    gpu_index: int | None,
    margin: float,
    gpu_free_mib: int | None,
    ram_available_mib: int | None,
    warnings: list[str],
) -> MemoryBudget:
    source = "override" if gpu_free_mib is not None or ram_available_mib is not None else "detected"

    if ram_available_mib is not None:
        ram = ram_available_mib * MIB
    elif hardware.memory.value is not None and hardware.memory.value.available_bytes is not None:
        ram = hardware.memory.value.available_bytes
    elif hardware.memory.value is not None:
        ram = hardware.memory.value.total_bytes // 2
        warnings.append("available RAM is not reported by this OS; assuming half of total RAM")
    else:
        raise PlanError(
            f"cannot determine available RAM ({hardware.memory.status.value}: "
            f"{hardware.memory.reason}); pass --ram-mib to plan for a stated amount"
        )

    gpu_name: str | None = None
    gpu_idx: int | None = None
    gpu_free: int | None = None
    if gpu_free_mib is not None:
        gpu_free, gpu_name, gpu_idx = gpu_free_mib * MIB, "user-specified", gpu_index
    elif hardware.nvidia.value is not None and hardware.nvidia.value.gpus:
        gpus = [g for g in hardware.nvidia.value.gpus if g.memory_free_mib is not None]
        if gpu_index is not None:
            gpus = [g for g in gpus if g.index == gpu_index]
            if not gpus:
                raise PlanError(f"no NVIDIA GPU with index {gpu_index} and known free memory")
        if len(hardware.nvidia.value.gpus) > 1:
            warnings.append(
                f"{len(hardware.nvidia.value.gpus)} NVIDIA GPUs detected; multi-GPU splitting is "
                "not modelled, so the plan uses a single GPU (choose it with --gpu)"
            )
        if gpus:
            best = max(gpus, key=lambda g: g.memory_free_mib or 0)
            gpu_idx, gpu_name = best.index, best.name
            gpu_free = (best.memory_free_mib or 0) * MIB
        else:
            warnings.append("NVIDIA GPU found but its free memory is unknown; planning CPU-only")
    elif hardware.nvidia.status is ProbeStatus.FAILED:
        warnings.append(
            f"NVIDIA probe FAILED ({hardware.nvidia.reason}); planning CPU-only. A GPU may be "
            "present but unusable: run `llmautopilot doctor`"
        )
    if hardware.apple_silicon.is_ok:
        warnings.append(
            "Apple Silicon detected, but Metal memory budgeting is not modelled yet; "
            "this plan covers CPU-only placement"
        )

    return MemoryBudget(
        source=source,
        gpu_index=gpu_idx,
        gpu_name=gpu_name,
        gpu_free_bytes=gpu_free,
        gpu_usable_bytes=int(gpu_free * (1 - margin)) if gpu_free is not None else None,
        ram_available_bytes=ram,
        ram_usable_bytes=int(ram * (1 - margin)),
    )


class PlanError(ValueError):
    """The plan cannot be computed (bad request or missing hardware information)."""


def _checks(
    gguf: GgufFile, model: ModelInfo, request: PlanRequest, hardware: HardwareReport
) -> list[Check]:
    checks = [
        Check("gguf_file", CheckStatus.PASS, f"valid GGUF v{gguf.version}, tensor data complete")
    ]
    if model.architecture in KNOWN_ARCHITECTURES:
        checks.append(
            Check(
                "architecture",
                CheckStatus.PASS,
                f"'{model.architecture}' is recognized; whether your llama.cpp build supports it "
                "is only proven by loading the model",
            )
        )
    else:
        checks.append(
            Check(
                "architecture",
                CheckStatus.WARN,
                f"'{model.architecture}' is not in LLMAutopilot's table of known architectures; "
                "support depends on the llama.cpp build and cannot be checked without loading",
            )
        )
    runtime = hardware.runtimes.get("llama.cpp")
    if runtime is not None and runtime.is_ok and runtime.value is not None:
        checks.append(
            Check("llama_cpp_installed", CheckStatus.PASS, f"found {runtime.value.version}")
        )
        if hardware.nvidia.is_ok:
            checks.append(
                Check(
                    "llama_cpp_gpu_backend",
                    CheckStatus.UNKNOWN,
                    "an NVIDIA GPU is present but a llama.cpp binary's CUDA support cannot be "
                    "read from --version; `run` checks the startup log",
                )
            )
    else:
        reason = runtime.reason if runtime is not None else "not probed"
        checks.append(
            Check(
                "llama_cpp_installed",
                CheckStatus.WARN,
                f"llama.cpp not usable ({reason}); needed by `run`",
            )
        )
    if model.n_ctx_train is not None and request.n_ctx > model.n_ctx_train:
        checks.append(
            Check(
                "context_vs_training",
                CheckStatus.WARN,
                f"requested context {request.n_ctx} exceeds the trained context "
                f"{model.n_ctx_train}; output quality may degrade",
            )
        )
    elif model.n_ctx_train is None:
        checks.append(
            Check("context_vs_training", CheckStatus.UNKNOWN, "trained context length not in file")
        )
    if request.kv_type != "f16":
        checks.append(
            Check(
                "kv_cache_type",
                CheckStatus.WARN,
                f"--cache-type-k/v {request.kv_type} lowers KV memory but can slightly reduce "
                "output quality, and quantized V cache needs flash attention in llama.cpp",
            )
        )
    if model.n_experts:
        checks.append(
            Check(
                "mixture_of_experts",
                CheckStatus.WARN,
                f"{model.n_experts} experts: all expert weights are counted; keeping experts in "
                "host memory is not modelled",
            )
        )
    if not model.kv_exact:
        checks.append(
            Check("kv_estimate", CheckStatus.WARN, "; ".join(model.kv_notes) or "upper bound")
        )
    return checks


def _alternatives(
    model: ModelInfo,
    request: PlanRequest,
    budget: MemoryBudget,
    current: EstimatedFit,
    limits: ContextLimits,
) -> list[Alternative]:
    rank = {
        EstimatedFit.DOES_NOT_FIT: 0,
        EstimatedFit.CPU_ONLY: 1,
        EstimatedFit.PARTIAL_GPU: 2,
        EstimatedFit.FULL_GPU: 3,
    }
    out: list[Alternative] = []

    def add(description: str, n_ctx: int, kv_type: str, tradeoff: str) -> None:
        p = place(
            model, n_ctx, kv_type, budget.gpu_usable_bytes, budget.ram_usable_bytes,
            request.n_ubatch, request.max_gpu_layers,
        )  # fmt: skip
        fit = _classify(p)
        if rank[fit] > rank[current] or (
            current is EstimatedFit.FULL_GPU and n_ctx > request.n_ctx
        ):
            out.append(Alternative(description, n_ctx, kv_type, p.n_gpu_layers, fit, tradeoff))

    if limits.max_ctx_full_gpu and limits.max_ctx_full_gpu < request.n_ctx:
        add(
            f"context {limits.max_ctx_full_gpu} with f16 KV cache",
            limits.max_ctx_full_gpu,
            request.kv_type,
            "less text fits in the model's working memory; quality of answers is unchanged",
        )
    if request.kv_type == "f16":
        for kv_type, note in (
            ("q8_0", "small, usually minor quality loss from compressing the KV cache"),
            ("q4_0", "larger quality loss risk from compressing the KV cache"),
        ):
            add(f"KV cache type {kv_type}", request.n_ctx, kv_type, note)
    return out


def _llama_args(request: PlanRequest, placement: Placement) -> tuple[str, ...]:
    args = ["-c", str(request.n_ctx), "-ngl", str(placement.n_gpu_layers)]
    if request.kv_type != "f16":
        args += ["--cache-type-k", request.kv_type, "--cache-type-v", request.kv_type, "-fa", "on"]
    return tuple(args)


def plan_model(
    model_path: str | os.PathLike[str],
    *,
    n_ctx: int | None = None,
    kv_type: str = "f16",
    margin: float = DEFAULT_MARGIN,
    gpu_index: int | None = None,
    max_gpu_layers: int | None = None,
    hardware: HardwareReport | None = None,
    gpu_free_mib: int | None = None,
    ram_available_mib: int | None = None,
) -> ExecutionPlan:
    """Estimate how ``model_path`` would be placed on this machine under llama.cpp.

    The requested ``n_ctx`` and ``kv_type`` are never changed: if they do not fit, the plan says
    so and lists alternatives separately. Raises :class:`GgufError` for malformed model files and
    :class:`PlanError` for invalid requests.
    """
    if kv_type not in KV_TYPE_BYTES:
        raise PlanError(f"unsupported kv_type {kv_type!r}; choose from {sorted(KV_TYPE_BYTES)}")
    if not 0 <= margin < 0.5:
        raise PlanError("margin must be in [0, 0.5)")
    if n_ctx is not None and not 1 <= n_ctx <= 16_000_000:
        raise PlanError("n_ctx must be between 1 and 16,000,000")
    if max_gpu_layers is not None and max_gpu_layers < 0:
        raise PlanError("max_gpu_layers must be >= 0")

    gguf = read_gguf(model_path)
    split_count = gguf.metadata.get("split.count")
    if isinstance(split_count, int) and split_count > 1:
        raise GgufError(
            f"split GGUF ({split_count} shards) is not supported yet; merge it with "
            "llama-gguf-split --merge first"
        )
    if gguf.metadata.get("general.architecture") == "clip":
        raise GgufError("this is a vision/audio projector (mmproj), not a language model")
    model = describe_model(gguf)

    hardware = hardware or discover()
    request = PlanRequest(
        n_ctx=n_ctx or DEFAULT_CONTEXT,
        n_ctx_is_default=n_ctx is None,
        kv_type=kv_type,
        margin=margin,
        n_ubatch=DEFAULT_UBATCH,
        gpu_index=gpu_index,
        max_gpu_layers=max_gpu_layers,
    )
    warnings: list[str] = []
    if request.n_ctx_is_default:
        warnings.append(
            f"no --ctx given: planning for a default context of {DEFAULT_CONTEXT} tokens "
            f"(model trained for {model.n_ctx_train or 'unknown'})"
        )
    if gguf.has_unknown_tensor_types:
        warnings.append(
            "some tensors have a type unknown to this version of LLMAutopilot; their sizes are "
            "approximated from file offsets, so the weight estimate is NOT exact for this model"
        )
    budget = _select_budget(hardware, gpu_index, margin, gpu_free_mib, ram_available_mib, warnings)

    placement = place(
        model, request.n_ctx, kv_type, budget.gpu_usable_bytes, budget.ram_usable_bytes,
        request.n_ubatch, max_gpu_layers,
    )  # fmt: skip
    fit = _classify(placement)

    limits = ContextLimits(
        n_ctx_train=model.n_ctx_train,
        max_ctx_full_gpu=max_context(
            model, kv_type, budget.gpu_usable_bytes, budget.ram_usable_bytes,
            require_full_gpu=True, n_ubatch=request.n_ubatch,
        ),
        max_ctx_any=max_context(
            model, kv_type, budget.gpu_usable_bytes, budget.ram_usable_bytes,
            require_full_gpu=False, n_ubatch=request.n_ubatch,
        ),
    )  # fmt: skip
    if fit is EstimatedFit.DOES_NOT_FIT:
        warnings.append(
            "the requested configuration does not fit the memory budget; nothing was changed. "
            "See alternatives (each one is a trade-off you must choose)"
        )
    elif fit in (EstimatedFit.PARTIAL_GPU, EstimatedFit.CPU_ONLY) and budget.gpu_usable_bytes:
        warnings.append(
            "not all layers fit on the GPU; generation will be slower than full offload"
        )

    return ExecutionPlan(
        schema_version=PLAN_SCHEMA_VERSION,
        llmautopilot_version=__version__,
        verified=False,
        disclaimer=DISCLAIMER,
        model=model,
        request=request,
        budget=budget,
        placement=placement,
        estimated_fit=fit,
        limits=limits,
        llama_cpp_args=_llama_args(request, placement),
        checks=tuple(_checks(gguf, model, request, hardware)),
        alternatives=tuple(_alternatives(model, request, budget, fit, limits)),
        warnings=tuple(warnings),
        assumptions=ASSUMPTIONS,
    )
