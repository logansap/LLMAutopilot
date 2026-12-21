"""Command line interface: ``llmautopilot discover [--json]``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from llmautopilot import __version__
from llmautopilot.diagnose import (
    Finding,
    Severity,
    diagnose_log,
    diagnose_system,
    list_display_adapters,
)
from llmautopilot.discovery import discover
from llmautopilot.env import Environment, safe_which
from llmautopilot.estimate import KV_TYPE_BYTES
from llmautopilot.gguf import GgufError
from llmautopilot.llamacpp import (
    DEFAULT_PROMPT,
    RunResult,
    RunStatus,
    hint_for_failure,
    run_validation,
)
from llmautopilot.models import HardwareReport, ProbeResult, ProbeStatus, to_jsonable
from llmautopilot.plan import (
    DEFAULT_MARGIN,
    EstimatedFit,
    ExecutionPlan,
    PlanError,
    estimate_for_layers,
    plan_model,
)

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


def _mib(n: int) -> str:
    return f"{n / 1024**2:,.0f} MiB"


_FIT_TEXT = {
    "full_gpu": "all layers estimated to fit on the GPU",
    "partial_gpu": "estimated to fit with partial GPU offload",
    "cpu_only": "estimated to fit in system RAM only (no GPU layers)",
    "does_not_fit": "estimated NOT to fit the memory budget",
}


def format_plan(plan: ExecutionPlan) -> str:
    m, req, b, p = plan.model, plan.request, plan.budget, plan.placement
    lines = [f"LLMAutopilot {plan.llmautopilot_version} - execution plan (llama.cpp)", ""]
    lines.append(f"!! {plan.disclaimer}")
    lines += ["", f"Model     {m.name or m.file_name} ({m.architecture}, {m.size_label or '?'})"]
    lines.append(
        f"          {m.parameter_count / 1e9:.2f} B params, {m.quantization or 'unknown quant'}, "
        f"{_mib(m.file_size_bytes)} file, {m.n_layers} layers, "
        f"trained context {m.n_ctx_train or '?'}"
    )
    ctx_note = " (default)" if req.n_ctx_is_default else ""
    lines.append(f"Request   context {req.n_ctx}{ctx_note}, KV cache {req.kv_type}")
    gpu = (
        f"GPU {b.gpu_index} {b.gpu_name}: {_mib(b.gpu_free_bytes or 0)} free, "
        f"{_mib(b.gpu_usable_bytes or 0)} usable"
        if b.gpu_free_bytes is not None
        else "no GPU used for planning"
    )
    lines.append(f"Budget    {gpu}")
    lines.append(
        f"          RAM {_mib(b.ram_available_bytes)} available, {_mib(b.ram_usable_bytes)} usable "
        f"(margin {req.margin:.0%}, source: {b.source})"
    )
    lines += ["", f"Estimate  {_FIT_TEXT[plan.estimated_fit.value]}"]
    lines.append(
        f"          GPU layers {p.n_gpu_layers}/{p.total_offload_units}; "
        f"GPU ~{_mib(p.gpu_bytes)} (weights {_mib(p.gpu_weights_bytes)}, "
        f"KV {_mib(p.gpu_kv_bytes)}, fixed {_mib(p.gpu_fixed_bytes)})"
    )
    lines.append(
        f"          host ~{_mib(p.host_bytes)} (weights {_mib(p.host_weights_bytes)}, "
        f"KV {_mib(p.host_kv_bytes)}, fixed {_mib(p.host_fixed_bytes)})"
    )
    lim = plan.limits
    lines.append(
        f"Context   max fully on GPU ~{lim.max_ctx_full_gpu or 'none'}, "
        f"max in any placement ~{lim.max_ctx_any or 'none'}, trained {lim.n_ctx_train or '?'}"
    )
    lines.append(f"Suggested llama.cpp args (not applied): {' '.join(plan.llama_cpp_args)}")
    if plan.warnings:
        lines += ["", "Warnings"] + [f"  - {w}" for w in plan.warnings]
    lines += ["", "Compatibility checks"]
    lines += [f"  [{c.status.value:<7}] {c.name}: {c.detail}" for c in plan.checks]
    if plan.alternatives:
        lines += ["", "Alternatives (nothing was changed; each is your choice)"]
        for alt in plan.alternatives:
            lines.append(
                f"  - {alt.description}: {_FIT_TEXT[alt.estimated_fit.value]}, "
                f"-ngl {alt.n_gpu_layers}. Trade-off: {alt.tradeoff}"
            )
    lines += ["", "Assumptions and uncertainty"] + [f"  - {a}" for a in plan.assumptions]
    return "\n".join(lines)


def format_findings(findings: Sequence[Finding]) -> list[str]:
    lines: list[str] = []
    for f in findings:
        lines.append(f"  [{f.severity.value.upper():<7}] {f.summary}")
        if f.evidence:
            lines.append(f"            evidence: {f.evidence}")
        if f.suggested_action:
            lines.append(f"            suggestion (manual): {f.suggested_action}")
    return lines


def format_run(result: RunResult, findings: Sequence[Finding]) -> str:
    lines = [
        f"Result    {result.status.value.upper()} (stage: {result.stage})",
        f"          {result.reason}",
    ]
    if result.status is not RunStatus.FAILED:
        lines.append(f"Output    {result.output_preview!r}")
        speed = f", {result.tokens_per_second:.1f} tokens/s" if result.tokens_per_second else ""
        lines.append(
            f"Speed     {result.tokens_generated} tokens generated{speed}, "
            f"started in {result.startup_seconds or 0:.1f}s"
        )
    facts = result.log_facts
    if facts is not None:
        gpu = (
            f"{facts.offloaded_layers}/{facts.total_layers}"
            if facts.offloaded_layers is not None
            else "not reported"
        )
        lines.append(
            f"Evidence  GPU layers offloaded (log): {gpu}; CUDA devices: {facts.cuda_devices_found}"
        )
        if result.gpu_memory_delta_mib is not None:
            lines.append(
                f"          GPU memory (nvidia-smi) rose by {result.gpu_memory_delta_mib} MiB; "
                f"plan estimated ~{result.estimated_gpu_mib} MiB"
            )
        if result.actual_gpu_buffers_mib is not None:
            lines.append(
                f"          llama.cpp GPU buffers (model+KV+compute): "
                f"{result.actual_gpu_buffers_mib:.0f} MiB; GPU evidence: {result.gpu_evidence}"
            )
    if findings:
        lines += ["", "Findings", *format_findings(findings)]
    if result.log_tail:
        lines += ["", "Log tail (paths redacted)", *[f"  | {ln}" for ln in result.log_tail]]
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
    plan = sub.add_parser(
        "plan", help="estimate how a local GGUF model would be placed on this machine"
    )
    plan.add_argument("--model", required=True, help="path to a .gguf file")
    plan.add_argument("--ctx", type=int, help="context length in tokens (default: 4096)")
    plan.add_argument("--kv-type", choices=sorted(KV_TYPE_BYTES), default="f16")
    plan.add_argument("--gpu", type=int, help="NVIDIA GPU index to plan for (default: most free)")
    plan.add_argument("--max-gpu-layers", type=int, help="never offload more than this many layers")
    plan.add_argument("--margin", type=float, default=DEFAULT_MARGIN, help="safety margin (0-0.5)")
    plan.add_argument("--gpu-mib", type=int, help="pretend this much GPU memory is free")
    plan.add_argument("--ram-mib", type=int, help="pretend this much RAM is available")
    plan.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    run = sub.add_parser(
        "run",
        help="load a model with llama.cpp, generate a few tokens and verify GPU use, then stop",
    )
    run.add_argument("--model", required=True, help="path to a .gguf file")
    run.add_argument("--ctx", type=int, help="context length in tokens (default: 4096)")
    run.add_argument("--kv-type", choices=sorted(KV_TYPE_BYTES), default="f16")
    run.add_argument("--ngl", type=int, help="GPU layers (default: the plan's estimate)")
    run.add_argument("--llama-server", help="path to llama-server (default: found on PATH)")
    run.add_argument("--prompt", default=DEFAULT_PROMPT)
    run.add_argument("--max-tokens", type=int, default=16)
    run.add_argument(
        "--startup-timeout", type=float, default=600.0, help="seconds to wait for load"
    )
    run.add_argument("--force", action="store_true", help="run even if the plan says it won't fit")
    run.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    doctor = sub.add_parser("doctor", help="diagnose setup problems and analyze llama.cpp logs")
    doctor.add_argument("--model", help="also check this GGUF model against this machine")
    doctor.add_argument("--log", help="analyze a llama.cpp log file for known failure signatures")
    doctor.add_argument("--ngl", type=int, help="GPU layers that were requested (for --log)")
    doctor.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    return parser


def _run_plan(args: argparse.Namespace) -> int:
    try:
        plan = plan_model(
            args.model,
            n_ctx=args.ctx,
            kv_type=args.kv_type,
            margin=args.margin,
            gpu_index=args.gpu,
            max_gpu_layers=args.max_gpu_layers,
            gpu_free_mib=args.gpu_mib,
            ram_available_mib=args.ram_mib,
        )
    except (GgufError, PlanError, OSError) as exc:
        kind = "invalid_model" if isinstance(exc, GgufError) else "error"
        if args.json:
            print(json.dumps({"error": {"kind": kind, "message": str(exc)}}, indent=2))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
    print(plan.to_json() if args.json else format_plan(plan))
    return 0


def _emit_error(args: argparse.Namespace, kind: str, message: str) -> int:
    if args.json:
        print(json.dumps({"error": {"kind": kind, "message": message}}, indent=2))
    else:
        print(f"error: {message}", file=sys.stderr)
    return 2


def _run_run(args: argparse.Namespace) -> int:
    try:
        plan = plan_model(
            args.model, n_ctx=args.ctx, kv_type=args.kv_type,
        )  # fmt: skip
    except (GgufError, PlanError, OSError) as exc:
        return _emit_error(
            args, "invalid_model" if isinstance(exc, GgufError) else "error", str(exc)
        )
    ngl = plan.placement.n_gpu_layers if args.ngl is None else args.ngl
    try:
        _, fit = estimate_for_layers(plan, ngl)  # the estimate for the layers actually used
    except PlanError as exc:
        return _emit_error(args, "error", str(exc))
    if fit is EstimatedFit.DOES_NOT_FIT and not args.force:
        msg = (
            f"refusing to start: the estimate says the model does NOT fit the memory budget at "
            f"context {plan.request.n_ctx} with -ngl {ngl}. Nothing was changed. See "
            "`llmautopilot plan --model ...` for alternatives, or pass --force to try anyway."
        )
        if args.json:
            print(json.dumps({"refused": True, "reason": msg, "plan": plan.to_dict()}, indent=2))
        else:
            print(msg, file=sys.stderr)
        return 3
    server = args.llama_server or safe_which("llama-server")
    if server is None:
        return _emit_error(
            args, "llama_cpp_missing",
            "llama-server not found on PATH. Install llama.cpp yourself or pass --llama-server.",
        )  # fmt: skip
    if not args.json:
        print(
            f"Starting llama-server (estimate: {fit.value}, -ngl {ngl}) ...",
            flush=True,
        )
    result = run_validation(
        args.model, plan, server_command=[server], n_gpu_layers=args.ngl, prompt=args.prompt,
        max_tokens=args.max_tokens, startup_timeout=args.startup_timeout,
    )  # fmt: skip
    findings = (
        hint_for_failure(result) if result.status is RunStatus.FAILED else list(result.findings)
    )
    if args.json:
        data = to_jsonable(result)
        data["findings"] = to_jsonable(findings)
        print(json.dumps(data, indent=2))
    else:
        print(format_run(result, findings))
    return 0 if result.status is RunStatus.VALIDATED else 1


def _run_doctor(args: argparse.Namespace) -> int:
    env = Environment.real()
    report = discover(env)
    findings = diagnose_system(report, list_display_adapters(env))
    plan_dict = None
    if args.model:
        try:
            plan = plan_model(args.model, hardware=report)
        except (GgufError, PlanError, OSError) as exc:
            findings.append(Finding("model_unusable", Severity.ERROR, f"model check failed: {exc}"))
        else:
            plan_dict = plan.to_dict()
            if plan.estimated_fit is EstimatedFit.DOES_NOT_FIT:
                findings.append(Finding(
                    "model_does_not_fit", Severity.ERROR,
                    f"estimated NOT to fit at context {plan.request.n_ctx}.",
                    None, "See `llmautopilot plan --model ...` for alternatives.",
                ))  # fmt: skip
    if args.log:
        try:
            with open(args.log, encoding="utf-8", errors="replace") as handle:
                text = handle.read(5 * 1024 * 1024)
        except OSError as exc:
            return _emit_error(args, "log_unreadable", str(exc))
        findings += diagnose_log(text, requested_gpu_layers=args.ngl)
    has_error = any(f.severity is Severity.ERROR for f in findings)
    if args.json:
        print(
            json.dumps(
                {"findings": to_jsonable(findings), "plan": plan_dict, "ok": not has_error},
                indent=2,
            )
        )
    else:
        print("LLMAutopilot doctor (read-only: it suggests, you decide)\n")
        lines = format_findings(findings)
        print("\n".join(lines) if lines else "  No problems found by the current rules.")
        print(
            "\nNo problems found is not proof that inference works: use `llmautopilot run`."
            if not has_error
            else ""
        )
    return 1 if has_error else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "discover":
        report = discover()
        print(report.to_json() if args.json else format_report(report))
        return 0
    if args.command == "plan":
        return _run_plan(args)
    if args.command == "run":
        return _run_run(args)
    if args.command == "doctor":
        return _run_doctor(args)
    return 2  # pragma: no cover - argparse enforces a valid subcommand


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
