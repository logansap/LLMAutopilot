from __future__ import annotations

import json
from pathlib import Path

import pytest

from llmautopilot.estimate import gpu_fixed_bytes
from llmautopilot.gguf import GgufError
from llmautopilot.plan import CheckStatus, EstimatedFit, PlanError, plan_model
from tests.gguf_builder import (
    build_gguf,
    kv_str,
    kv_u32,
    tiny_llama_kvs,
    tiny_llama_tensors,
    write_tiny_llama,
)
from tests.hw import machine

MIB = 1024**2


@pytest.fixture
def model(tmp_path: Path) -> Path:
    return write_tiny_llama(tmp_path / "tiny.gguf")


def test_unknown_tensor_type_is_disclosed_not_called_exact(tmp_path: Path) -> None:
    from tests.gguf_builder import build_gguf, tiny_llama_kvs, tiny_llama_tensors

    tensors = tiny_llama_tensors()
    tensors[1] = (tensors[1][0], tensors[1][1], 99)  # unknown ggml type id
    path = build_gguf(tmp_path / "u.gguf", tiny_llama_kvs(), tensors)
    plan = plan_model(path, hardware=machine(), n_ctx=256)
    assert any("approximated" in w and "NOT exact" in w for w in plan.warnings)
    assert any("approximated from the gap" in a for a in plan.assumptions)
    assert not any(
        "approximated" in w
        for w in plan_model(
            write_tiny_llama(tmp_path / "k.gguf"), hardware=machine(), n_ctx=256
        ).warnings
    )


def test_full_gpu_plan(model: Path) -> None:
    plan = plan_model(model, hardware=machine(vram_free_mib=4000), n_ctx=256)
    assert plan.estimated_fit is EstimatedFit.FULL_GPU
    assert plan.placement.n_gpu_layers == 5
    assert plan.llama_cpp_args == ("-c", "256", "-ngl", "5")
    assert plan.budget.gpu_name == "NVIDIA Test GPU 0"
    assert plan.verified is False
    assert "UNVERIFIED" in plan.disclaimer


def test_cpu_only_when_no_gpu(model: Path) -> None:
    plan = plan_model(model, hardware=machine(), n_ctx=256)
    assert plan.estimated_fit is EstimatedFit.CPU_ONLY
    assert plan.placement.n_gpu_layers == 0
    assert plan.budget.gpu_usable_bytes is None


def test_partial_offload(model: Path, tmp_path: Path) -> None:
    # Free VRAM just above the fixed overhead: some but not all layers fit.
    big = write_tiny_llama(tmp_path / "big.gguf", embd=512, n_layers=8, vocab=200)
    fixed = gpu_fixed_bytes(plan_model(big, hardware=machine(), n_ctx=256).model)
    free_mib = int((fixed + 2.5 * 1024**2) / 0.9 / MIB) + 1
    plan = plan_model(big, hardware=machine(vram_free_mib=free_mib), n_ctx=256)
    assert plan.estimated_fit is EstimatedFit.PARTIAL_GPU
    assert 0 < plan.placement.n_gpu_layers < plan.placement.total_offload_units


def test_does_not_fit_never_changes_the_request(model: Path) -> None:
    plan = plan_model(model, hardware=machine(ram_mib=300), n_ctx=100_000, kv_type="f16")
    assert plan.estimated_fit is EstimatedFit.DOES_NOT_FIT
    assert plan.request.n_ctx == 100_000
    assert plan.request.kv_type == "f16"
    assert any("nothing was changed" in w for w in plan.warnings)
    assert plan.llama_cpp_args[:2] == ("-c", "100000")


def test_alternatives_are_listed_separately_with_tradeoffs(tmp_path: Path) -> None:
    m = write_tiny_llama(tmp_path / "m.gguf", ctx=1_000_000)
    hw = machine(vram_free_mib=600, ram_mib=4000)
    plan = plan_model(m, hardware=hw, n_ctx=400_000)
    assert plan.request.n_ctx == 400_000
    for alt in plan.alternatives:
        assert alt.tradeoff
        assert alt.n_ctx <= plan.request.n_ctx


def test_default_context_is_disclosed(model: Path) -> None:
    plan = plan_model(model, hardware=machine())
    assert plan.request.n_ctx == 4096 and plan.request.n_ctx_is_default
    assert any("no --ctx given" in w for w in plan.warnings)


def test_context_above_training_warns(model: Path) -> None:
    plan = plan_model(model, hardware=machine(), n_ctx=4096)  # trained 2048
    check = next(c for c in plan.checks if c.name == "context_vs_training")
    assert check.status is CheckStatus.WARN


def test_context_limits(tmp_path: Path) -> None:
    m = write_tiny_llama(tmp_path / "m.gguf", ctx=1_000_000)
    plan = plan_model(m, hardware=machine(vram_free_mib=1500), n_ctx=256)
    assert plan.limits.n_ctx_train == 1_000_000
    assert plan.limits.max_ctx_full_gpu is not None
    assert plan.limits.max_ctx_any is not None
    assert plan.limits.max_ctx_any >= plan.limits.max_ctx_full_gpu


def test_llama_cpp_missing_is_a_warning_not_a_pass(model: Path) -> None:
    plan = plan_model(model, hardware=machine(), n_ctx=256)
    check = next(c for c in plan.checks if c.name == "llama_cpp_installed")
    assert check.status is CheckStatus.WARN
    ok_plan = plan_model(model, hardware=machine(llama_cpp=True), n_ctx=256)
    assert (
        next(c for c in ok_plan.checks if c.name == "llama_cpp_installed").status
        is CheckStatus.PASS
    )


def test_gpu_backend_is_never_claimed_known(model: Path) -> None:
    plan = plan_model(model, hardware=machine(vram_free_mib=4000, llama_cpp=True), n_ctx=256)
    check = next(c for c in plan.checks if c.name == "llama_cpp_gpu_backend")
    assert check.status is CheckStatus.UNKNOWN


def test_unknown_architecture_warns(tmp_path: Path) -> None:
    p = (
        write_tiny_llama(tmp_path / "x.gguf", arch="brandnewarch")
        if False
        else build_gguf(
            tmp_path / "x.gguf", tiny_llama_kvs(arch="brandnewarch"), tiny_llama_tensors()
        )
    )
    plan = plan_model(p, hardware=machine(), n_ctx=256)
    assert next(c for c in plan.checks if c.name == "architecture").status is CheckStatus.WARN


def test_failed_nvidia_probe_is_reported_not_silently_cpu(model: Path) -> None:
    plan = plan_model(model, hardware=machine(nvidia_broken=True), n_ctx=256)
    assert plan.estimated_fit is EstimatedFit.CPU_ONLY
    assert any("NVIDIA probe FAILED" in w for w in plan.warnings)


def test_multi_gpu_warns_and_picks_most_free(model: Path) -> None:
    plan = plan_model(model, hardware=machine(vram_free_mib=4000, gpus=2), n_ctx=256, gpu_index=1)
    assert plan.budget.gpu_index == 1
    assert any("multi-GPU" in w for w in plan.warnings)
    with pytest.raises(PlanError, match="index 7"):
        plan_model(model, hardware=machine(vram_free_mib=4000, gpus=2), n_ctx=256, gpu_index=7)


def test_overrides_and_margin(model: Path) -> None:
    plan = plan_model(
        model, hardware=machine(), n_ctx=256, gpu_free_mib=2000, ram_available_mib=3000, margin=0.2
    )
    assert plan.budget.source == "override"
    assert plan.budget.gpu_usable_bytes == int(2000 * MIB * 0.8)
    assert plan.budget.ram_usable_bytes == int(3000 * MIB * 0.8)


def test_max_gpu_layers_cap(model: Path) -> None:
    plan = plan_model(model, hardware=machine(vram_free_mib=4000), n_ctx=256, max_gpu_layers=2)
    assert plan.placement.n_gpu_layers == 2
    assert plan.estimated_fit is EstimatedFit.PARTIAL_GPU


def test_quantized_kv_changes_args_and_warns(model: Path) -> None:
    plan = plan_model(model, hardware=machine(vram_free_mib=4000), n_ctx=256, kv_type="q8_0")
    assert "--cache-type-k" in plan.llama_cpp_args and "q8_0" in plan.llama_cpp_args
    assert next(c for c in plan.checks if c.name == "kv_cache_type").status is CheckStatus.WARN


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"kv_type": "q5_0"}, "kv_type"),
        ({"margin": 0.9}, "margin"),
        ({"n_ctx": 0}, "n_ctx"),
        ({"max_gpu_layers": -1}, "max_gpu_layers"),
    ],
)
def test_invalid_requests(model: Path, kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(PlanError, match=message):
        plan_model(model, hardware=machine(), **kwargs)  # type: ignore[arg-type]


def test_split_and_projector_files_rejected(tmp_path: Path) -> None:
    split = build_gguf(
        tmp_path / "s.gguf", [*tiny_llama_kvs(), kv_u32("split.count", 3)], tiny_llama_tensors()
    )
    with pytest.raises(GgufError, match="split"):
        plan_model(split, hardware=machine())
    clip = build_gguf(
        tmp_path / "c.gguf", [kv_str("general.architecture", "clip")], tiny_llama_tensors()
    )
    with pytest.raises(GgufError, match="projector"):
        plan_model(clip, hardware=machine())


def test_malformed_files_raise_clean_errors(tmp_path: Path) -> None:
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"this is not a model")
    with pytest.raises(GgufError):
        plan_model(bad, hardware=machine())
    with pytest.raises(OSError):
        plan_model(tmp_path / "missing.gguf", hardware=machine())


def test_json_output_is_complete_and_plain(model: Path) -> None:
    plan = plan_model(model, hardware=machine(vram_free_mib=4000), n_ctx=256)
    data = json.loads(plan.to_json())
    assert data["verified"] is False
    assert data["estimated_fit"] == "full_gpu"
    assert "layer_bytes" not in data["model"]
    assert data["assumptions"] and data["disclaimer"]
    assert data["model"]["file_name"] == "tiny.gguf"
    assert str(model.parent) not in plan.to_json()  # no personal/absolute paths in output
