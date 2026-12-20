from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from llmautopilot.estimate import (
    GPU_COMPUTE_BASE,
    GPU_CONTEXT_OVERHEAD,
    HOST_RUNTIME_OVERHEAD,
    ModelInfo,
    describe_model,
    gpu_fixed_bytes,
    kv_bytes_per_layer,
    max_context,
    padded_context,
    place,
)
from llmautopilot.gguf import GgufError, read_gguf
from tests.gguf_builder import (
    T_I32,
    build_gguf,
    kv_arr,
    kv_str,
    kv_u32,
    tiny_llama_kvs,
    tiny_llama_tensors,
    write_tiny_llama,
)

GIB = 1024**3


def _model(tmp_path: Path, **kwargs: Any) -> ModelInfo:
    return describe_model(read_gguf(write_tiny_llama(tmp_path / "m.gguf", **kwargs)))


def test_describe_basic_fields(tmp_path: Path) -> None:
    m = _model(tmp_path)
    assert (m.architecture, m.n_layers, m.n_embd, m.n_vocab, m.n_ctx_train) == (
        "llama", 4, 64, 100, 2048,
    )  # fmt: skip
    assert m.quantization == "F16"
    assert m.kv_exact is True
    assert len(m.layer_bytes) == 4
    assert all(b == (64 * 64 + 64 * 128) * 2 for b in m.layer_bytes)
    assert m.embedding_bytes == 64 * 100 * 2
    assert m.output_stage_bytes == 64 * 4 + 64 * 100 * 2  # output_norm (F32) + output.weight


def test_tied_embeddings_duplicate_into_output_stage(tmp_path: Path) -> None:
    m = _model(tmp_path, tied=True)
    assert m.output_stage_bytes == 64 * 4 + m.embedding_bytes
    assert any("tied" in n for n in m.notes)


def test_padded_context() -> None:
    assert [padded_context(n) for n in (1, 256, 257, 4096)] == [256, 256, 512, 4096]


def test_kv_math_gqa(tmp_path: Path) -> None:
    m = _model(tmp_path)  # 8 heads, 2 kv heads, head dim 8 -> 2 * (8 + 8) = 32 values per layer
    assert m.kv_values_per_token == 4 * 32
    per_layer = kv_bytes_per_layer(m, 256, "f16")
    assert per_layer == [256 * 32 * 2] * 4
    assert kv_bytes_per_layer(m, 256, "q8_0")[0] == int(256 * 32 * 34 / 32)
    assert sum(kv_bytes_per_layer(m, 300, "f16")) == sum(per_layer) * 2  # padded to 512


def test_explicit_key_value_length_and_per_layer_kv_heads(tmp_path: Path) -> None:
    kvs = [k for k in tiny_llama_kvs() if "head_count_kv" not in k[0]]
    kvs += [
        kv_u32("llama.attention.key_length", 16),
        kv_u32("llama.attention.value_length", 8),
        kv_arr("llama.attention.head_count_kv", T_I32, [2, 0, 2, 0]),  # hybrid-style: some zero
    ]
    path = build_gguf(tmp_path / "h.gguf", kvs, tiny_llama_tensors())
    m = describe_model(read_gguf(path))
    assert m.layer_kv_values == (2 * 24, 0, 2 * 24, 0)


def test_special_architectures_flag_upper_bound(tmp_path: Path) -> None:
    kvs = [*tiny_llama_kvs(), kv_u32("llama.attention.sliding_window", 512)]
    m = describe_model(read_gguf(build_gguf(tmp_path / "s.gguf", kvs, tiny_llama_tensors())))
    assert m.kv_exact is False
    assert any("upper bound" in n for n in m.kv_notes)


def test_missing_architecture_or_blocks_rejected(tmp_path: Path) -> None:
    p = build_gguf(tmp_path / "a.gguf", [kv_u32("x", 1)], tiny_llama_tensors())
    with pytest.raises(GgufError, match="architecture"):
        describe_model(read_gguf(p))
    p = build_gguf(
        tmp_path / "b.gguf", [kv_str("general.architecture", "llama")], tiny_llama_tensors()
    )
    with pytest.raises(GgufError, match="block_count"):
        describe_model(read_gguf(p))


def test_tensor_outside_block_count_rejected(tmp_path: Path) -> None:
    tensors = [*tiny_llama_tensors(), ("blk.9.attn_q.weight", (64, 64), 1)]
    p = build_gguf(tmp_path / "o.gguf", tiny_llama_kvs(), tensors)
    with pytest.raises(GgufError, match="outside block_count"):
        describe_model(read_gguf(p))


def test_non_language_model_rejected(tmp_path: Path) -> None:
    p = build_gguf(tmp_path / "c.gguf", tiny_llama_kvs(), [("token_embd.weight", (64, 100), 1)])
    with pytest.raises(GgufError, match="blk"):
        describe_model(read_gguf(p))


def test_place_cpu_only_when_no_gpu(tmp_path: Path) -> None:
    m = _model(tmp_path)
    p = place(m, 256, "f16", None, 10 * GIB)
    assert p.n_gpu_layers == 0
    assert p.gpu_bytes == 0
    assert p.host_weights_bytes == sum(m.layer_bytes) + m.embedding_bytes + m.output_stage_bytes
    assert p.host_bytes == p.host_weights_bytes + p.host_kv_bytes + HOST_RUNTIME_OVERHEAD
    assert p.fits_host


def test_place_full_offload(tmp_path: Path) -> None:
    m = _model(tmp_path)
    p = place(m, 256, "f16", 10 * GIB, 10 * GIB)
    assert p.n_gpu_layers == p.total_offload_units == 5
    assert p.gpu_weights_bytes == sum(m.layer_bytes) + m.output_stage_bytes
    assert p.host_weights_bytes == m.embedding_bytes
    assert p.gpu_bytes == p.gpu_weights_bytes + p.gpu_kv_bytes + gpu_fixed_bytes(m)
    assert gpu_fixed_bytes(m) == GPU_CONTEXT_OVERHEAD + GPU_COMPUTE_BASE


def test_place_partial_offload_takes_output_stage_then_last_blocks(tmp_path: Path) -> None:
    m = _model(tmp_path)
    per_block = m.layer_bytes[0] + kv_bytes_per_layer(m, 256, "f16")[0]
    budget = gpu_fixed_bytes(m) + m.output_stage_bytes + 2 * per_block + 10
    p = place(m, 256, "f16", budget, 10 * GIB)
    assert p.n_gpu_layers == 3  # output stage + last two blocks
    assert p.gpu_weights_bytes == m.output_stage_bytes + 2 * m.layer_bytes[0]
    assert p.host_weights_bytes == m.embedding_bytes + 2 * m.layer_bytes[0]
    assert p.fits_gpu


def test_place_gpu_too_small_even_for_fixed_overhead(tmp_path: Path) -> None:
    m = _model(tmp_path)
    p = place(m, 256, "f16", 1024, 10 * GIB)
    assert p.n_gpu_layers == 0 and p.gpu_bytes == 0


def test_place_respects_user_cap_on_gpu_layers(tmp_path: Path) -> None:
    m = _model(tmp_path)
    assert place(m, 256, "f16", 10 * GIB, 10 * GIB, max_gpu_layers=2).n_gpu_layers == 2
    assert place(m, 256, "f16", 10 * GIB, 10 * GIB, max_gpu_layers=0).n_gpu_layers == 0


def test_host_budget_exceeded_flagged(tmp_path: Path) -> None:
    m = _model(tmp_path)
    assert not place(m, 256, "f16", None, 1024).fits_host


def test_max_context_is_monotonic_and_exact(tmp_path: Path) -> None:
    m = _model(tmp_path, ctx=1_000_000)
    gpu = gpu_fixed_bytes(m) + sum(m.layer_bytes) + m.output_stage_bytes + 40 * 1024**2
    best = max_context(m, "f16", gpu, 10 * GIB, require_full_gpu=True, limit=1_000_000)
    assert best is not None and best % 256 == 0
    assert place(m, best, "f16", gpu, 10 * GIB).n_gpu_layers == 5
    assert place(m, best + 256, "f16", gpu, 10 * GIB).n_gpu_layers < 5
    # quantizing the KV cache must never reduce the achievable context
    q = max_context(m, "q8_0", gpu, 10 * GIB, require_full_gpu=True, limit=1_000_000)
    assert q is not None and q >= best


def test_max_context_none_when_nothing_fits(tmp_path: Path) -> None:
    m = _model(tmp_path)
    assert max_context(m, "f16", None, 1024, require_full_gpu=False) is None
    assert max_context(m, "f16", 1024, 10 * GIB, require_full_gpu=True) is None
