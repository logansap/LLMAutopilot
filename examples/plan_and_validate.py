"""Plan a GGUF model for this machine, then (optionally) validate it with a real llama-server.

    uv run python examples/plan_and_validate.py path/to/model.gguf [path/to/llama-server]

Planning is read-only. Validation starts llama-server on 127.0.0.1, generates a few tokens and
stops it again. Nothing is installed or downloaded.
"""

from __future__ import annotations

import sys

from llmautopilot import GgufError, plan_model, run_validation


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    model = sys.argv[1]
    try:
        plan = plan_model(model, n_ctx=4096)
    except (GgufError, OSError) as exc:
        print(f"cannot plan: {exc}")
        return 2

    print(f"estimate : {plan.estimated_fit.value} (verified={plan.verified})")
    print(f"-ngl     : {plan.placement.n_gpu_layers}/{plan.placement.total_offload_units}")
    print(f"max ctx  : {plan.limits.max_ctx_full_gpu} tokens fully on GPU")
    for warning in plan.warnings:
        print(f"warning  : {warning}")

    if len(sys.argv) > 2:
        result = run_validation(model, plan, server_command=[sys.argv[2]])
        print(f"run      : {result.status.value} - {result.reason}")
        if result.tokens_per_second:
            print(f"speed    : {result.tokens_per_second:.1f} tokens/s")
        return 0 if result.status.value == "validated" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
