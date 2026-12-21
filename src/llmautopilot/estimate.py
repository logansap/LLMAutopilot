"""Model description and memory arithmetic for llama.cpp (pure functions, no I/O).

Everything here is an *estimate* of what llama.cpp will allocate. The constants that are not
derived from the GGUF file are listed in :data:`ASSUMPTIONS` and echoed in every plan.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from llmautopilot.gguf import FILE_TYPES, GgufError, GgufFile, SkippedArray

MIB = 1024**2
KV_PAD_TOKENS = 256

# bytes per cache element for each supported --cache-type-k/--cache-type-v value
KV_TYPE_BYTES: dict[str, float] = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}

# Fixed allowances, in bytes. These are heuristics, not measurements: see ASSUMPTIONS.
# Calibrated against llama.cpp b13550 (CUDA 13.5, RTX 4060) on two ~8B Q4_K_M models: the
# compute buffer measured 112-140 MiB and the CUDA context ~100-120 MiB. The allowances below are
# about 1.5x those measurements; other models, GPUs and builds can differ.
GPU_CONTEXT_OVERHEAD = 150 * MIB  # CUDA context, cuBLAS workspaces, kernels
GPU_COMPUTE_BASE = 200 * MIB  # compute/scratch buffer at the default micro-batch of 512
HOST_RUNTIME_OVERHEAD = 256 * MIB  # process, tokenizer, output buffers, mmap bookkeeping
DEFAULT_UBATCH = 512

ASSUMPTIONS: tuple[str, ...] = (
    "Weight sizes come from the GGUF tensor directory and are exact for tensor types this version "
    "knows. A tensor of an unknown type is approximated from the gap to the next tensor offset; "
    "when that happens the plan says so in its warnings.",
    "KV cache = padded context x sum over layers of (kv heads x (key dim + value dim)) x "
    "bytes per element; context is padded up to a multiple of 256.",
    f"GPU fixed overhead = {GPU_CONTEXT_OVERHEAD // MIB} MiB CUDA context + "
    f"{GPU_COMPUTE_BASE // MIB} MiB compute buffer (scaled by micro-batch / 512). Calibrated on "
    "two ~8B models, one GPU and one llama.cpp build; other setups may need more.",
    "UNCERTAINTY: on the single machine used to tune these constants (two ~8B Q4_K_M models, one "
    "RTX 4060, llama.cpp b13550), estimates landed between -5% and +7% of the measured GPU memory "
    "growth over 14 runs; 6 of those runs were used for tuning and the other 8 only vary context, "
    "KV type and layers on the same models and GPU. The range is therefore optimistic, and nothing "
    "is known for other GPUs, drivers, llama.cpp builds, quantizations or architectures. Treat "
    "every estimate as +-10% at best and keep the safety margin.",
    f"Host fixed overhead = {HOST_RUNTIME_OVERHEAD // MIB} MiB.",
    "Layers are offloaded output-stage first, then transformer blocks from the last to the first "
    "(llama.cpp's --n-gpu-layers order). The token embedding table stays in host memory.",
    "If the model has no separate output weight (tied embeddings), the output stage is assumed to "
    "hold a GPU copy of the embedding table.",
    "KV cache for each layer is assumed to live on the same device as that layer's weights.",
    "Only one GPU is modelled. Budgets use currently *free* memory, which changes while other "
    "programs run.",
)


@dataclass(frozen=True)
class ModelInfo:
    file_name: str
    file_size_bytes: int
    architecture: str
    name: str | None
    size_label: str | None
    quantization: str | None  # from general.file_type; informational
    parameter_count: int
    n_layers: int
    n_ctx_train: int | None
    n_embd: int | None
    n_vocab: int | None
    n_experts: int | None
    kv_values_per_token: int  # sum over layers of kv_heads x (key_dim + value_dim)
    kv_exact: bool  # False when the architecture may need less KV than this (upper bound)
    kv_notes: tuple[str, ...]
    layer_bytes: tuple[int, ...]  # weight bytes of each transformer block
    layer_kv_values: tuple[int, ...]  # per-token KV values of each block
    embedding_bytes: int  # token embedding table (kept on host)
    output_stage_bytes: int  # output norm + output weight (or a copy of the embedding if tied)
    notes: tuple[str, ...] = ()


def _int(meta: GgufFile, key: str) -> int | None:
    value = meta.metadata.get(key)
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def _per_layer(meta: GgufFile, key: str, n_layers: int) -> list[int] | None:
    """Read an int-or-array metadata value as one int per layer."""
    value = meta.metadata.get(key)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return [value] * n_layers
    if (
        isinstance(value, list)
        and len(value) == n_layers
        and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
    ):
        return [int(v) for v in value]
    return None


def describe_model(gguf: GgufFile) -> ModelInfo:
    """Extract the architecture facts needed for planning. Raises GgufError if essential
    metadata is missing or inconsistent."""
    md = gguf.metadata
    arch = md.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise GgufError("missing general.architecture")
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", arch):
        raise GgufError("general.architecture contains unexpected characters")

    n_layers = _int(gguf, f"{arch}.block_count")
    n_embd = _int(gguf, f"{arch}.embedding_length")
    if not n_layers or not 0 < n_layers <= 4096:
        raise GgufError(f"missing or implausible {arch}.block_count: {n_layers!r}")

    notes: list[str] = []
    kv_notes: list[str] = []
    kv_exact = True

    heads = _per_layer(gguf, f"{arch}.attention.head_count", n_layers)
    kv_heads = _per_layer(gguf, f"{arch}.attention.head_count_kv", n_layers) or heads
    key_len = _int(gguf, f"{arch}.attention.key_length")
    val_len = _int(gguf, f"{arch}.attention.value_length")
    layer_kv: list[int]
    if heads is None or kv_heads is None:
        # No attention head metadata (pure recurrent models, for example).
        layer_kv = [0] * n_layers
        kv_notes.append("no attention head metadata: KV cache estimated as zero (unverified)")
        kv_exact = False
    else:
        if key_len is None and n_embd and heads[0]:
            key_len = n_embd // heads[0]
        if val_len is None:
            val_len = key_len
        if not key_len or not val_len:
            raise GgufError("cannot determine attention key/value dimensions")
        layer_kv = [h * (key_len + val_len) for h in kv_heads]

    special = {
        f"{arch}.attention.sliding_window": "sliding-window attention: llama.cpp may allocate "
        "less KV for some layers",
        f"{arch}.full_attention_interval": "hybrid attention/recurrent layers: only some layers "
        "need a KV cache",
        f"{arch}.attention.kv_lora_rank": "multi-head latent attention: KV layout differs",
    }
    for key, message in special.items():
        if key in md:
            kv_exact = False
            kv_notes.append(f"{message}; the estimate is an upper bound")
    if any(k.startswith(f"{arch}.ssm.") for k in md):
        kv_exact = False
        kv_notes.append("recurrent/state-space layers present; KV estimate is an upper bound")

    vocab_meta = md.get("tokenizer.ggml.tokens")
    n_vocab = vocab_meta.length if isinstance(vocab_meta, SkippedArray) else None
    if n_vocab is None and isinstance(vocab_meta, list):
        n_vocab = len(vocab_meta)
    if n_vocab is None:
        n_vocab = _int(gguf, f"{arch}.vocab_size")

    layer_bytes = [0] * n_layers
    embedding = 0
    output_stage = 0
    has_output_weight = False
    for tensor in gguf.tensors:
        match = re.match(r"blk\.(\d+)\.", tensor.name)
        if match:
            index = int(match.group(1))
            if index >= n_layers:
                raise GgufError(f"tensor {tensor.name!r} is outside block_count={n_layers}")
            layer_bytes[index] += tensor.size_bytes
        elif tensor.name == "token_embd.weight":
            embedding += tensor.size_bytes
        else:
            output_stage += tensor.size_bytes
            has_output_weight = has_output_weight or tensor.name == "output.weight"
    if not has_output_weight:
        output_stage += embedding
        notes.append("no output.weight tensor: tied embeddings assumed")
    if gguf.has_unknown_tensor_types:
        notes.append("some tensor types are unknown to this version; their sizes are approximate")
    if not any(layer_bytes):
        raise GgufError("no transformer block tensors (blk.N.*) found; not a language model?")

    file_type = _int(gguf, "general.file_type")
    name = md.get("general.name")
    label = md.get("general.size_label")
    return ModelInfo(
        file_name=gguf.file_name,
        file_size_bytes=gguf.file_size,
        architecture=arch,
        name=name if isinstance(name, str) else None,
        size_label=label if isinstance(label, str) else None,
        quantization=FILE_TYPES.get(file_type, f"ftype {file_type}")
        if file_type is not None
        else None,
        parameter_count=gguf.parameter_count,
        n_layers=n_layers,
        n_ctx_train=_int(gguf, f"{arch}.context_length"),
        n_embd=n_embd,
        n_vocab=n_vocab,
        n_experts=_int(gguf, f"{arch}.expert_count"),
        kv_values_per_token=sum(layer_kv),
        kv_exact=kv_exact,
        kv_notes=tuple(kv_notes),
        layer_bytes=tuple(layer_bytes),
        layer_kv_values=tuple(layer_kv),
        embedding_bytes=embedding,
        output_stage_bytes=output_stage,
        notes=tuple(notes),
    )


def padded_context(n_ctx: int) -> int:
    return -(-n_ctx // KV_PAD_TOKENS) * KV_PAD_TOKENS


def kv_bytes_per_layer(model: ModelInfo, n_ctx: int, kv_type: str) -> list[int]:
    per_value = KV_TYPE_BYTES[kv_type]
    ctx = padded_context(n_ctx)
    return [int(ctx * values * per_value) for values in model.layer_kv_values]


def gpu_fixed_bytes(_model: ModelInfo, n_ubatch: int = DEFAULT_UBATCH) -> int:
    return GPU_CONTEXT_OVERHEAD + GPU_COMPUTE_BASE * n_ubatch // DEFAULT_UBATCH


@dataclass(frozen=True)
class Placement:
    """How a given context length would be placed, given budgets (all values in bytes)."""

    n_gpu_layers: int  # llama.cpp --n-gpu-layers value; n_layers + 1 means everything
    total_offload_units: int  # n_layers + 1 (output stage counts as one unit)
    gpu_bytes: int
    host_bytes: int
    gpu_weights_bytes: int
    gpu_kv_bytes: int
    host_weights_bytes: int
    host_kv_bytes: int
    gpu_fixed_bytes: int
    host_fixed_bytes: int
    fits_host: bool
    fits_gpu: bool  # True if the GPU part fits its budget (trivially True with no GPU layers)


def place(
    model: ModelInfo,
    n_ctx: int,
    kv_type: str,
    gpu_budget: int | None,
    host_budget: int,
    n_ubatch: int = DEFAULT_UBATCH,
    max_gpu_layers: int | None = None,
    exact_gpu_layers: int | None = None,
) -> Placement:
    """Offload as many units as fit the GPU budget (output stage first, then last blocks).

    ``gpu_budget=None`` means no usable GPU. ``max_gpu_layers`` caps offloading at a user choice.
    ``exact_gpu_layers`` instead evaluates exactly that many offloaded units whether or not they
    fit (used to re-estimate a run whose ``-ngl`` differs from the plan); ``fits_gpu`` then says.
    """
    kv = kv_bytes_per_layer(model, n_ctx, kv_type)
    units_total = model.n_layers + 1
    # Offload order: unit 0 = output stage, then blocks n-1 ... 0.
    unit_cost = [model.output_stage_bytes] + [
        model.layer_bytes[i] + kv[i] for i in range(model.n_layers - 1, -1, -1)
    ]
    n_off = 0
    fixed = gpu_fixed_bytes(model, n_ubatch)
    if exact_gpu_layers is not None:
        n_off = min(max(exact_gpu_layers, 0), units_total)
    elif gpu_budget is not None:
        limit = units_total if max_gpu_layers is None else min(max_gpu_layers, units_total)
        used = fixed
        for cost in unit_cost[:limit]:
            if used + cost > gpu_budget:
                break
            used += cost
            n_off += 1
    gpu_fixed = fixed if n_off else 0
    off_blocks = set(range(model.n_layers - (n_off - 1), model.n_layers)) if n_off else set()
    gpu_w = (model.output_stage_bytes if n_off else 0) + sum(
        model.layer_bytes[i] for i in off_blocks
    )
    gpu_kv = sum(kv[i] for i in off_blocks)
    host_blocks = [i for i in range(model.n_layers) if i not in off_blocks]
    host_w = model.embedding_bytes + sum(model.layer_bytes[i] for i in host_blocks)
    if not n_off:
        host_w += model.output_stage_bytes
    host_kv = sum(kv[i] for i in host_blocks)
    gpu_bytes = gpu_w + gpu_kv + gpu_fixed
    host_bytes = host_w + host_kv + HOST_RUNTIME_OVERHEAD
    return Placement(
        n_gpu_layers=n_off,
        total_offload_units=units_total,
        gpu_bytes=gpu_bytes,
        host_bytes=host_bytes,
        gpu_weights_bytes=gpu_w,
        gpu_kv_bytes=gpu_kv,
        host_weights_bytes=host_w,
        host_kv_bytes=host_kv,
        gpu_fixed_bytes=gpu_fixed,
        host_fixed_bytes=HOST_RUNTIME_OVERHEAD,
        fits_host=host_bytes <= host_budget,
        fits_gpu=gpu_bytes == 0 or (gpu_budget is not None and gpu_bytes <= gpu_budget),
    )


def max_context(
    model: ModelInfo,
    kv_type: str,
    gpu_budget: int | None,
    host_budget: int,
    *,
    require_full_gpu: bool,
    n_ubatch: int = DEFAULT_UBATCH,
    limit: int | None = None,
) -> int | None:
    """Largest context (multiple of 256, <= limit) whose placement fits; None if even 256 fails.

    ``limit`` defaults to the model's trained context. Fitting is monotonic in context length,
    so a binary search is exact for this model.
    """
    cap = limit or model.n_ctx_train or 4096
    hi = max(cap // KV_PAD_TOKENS, 1)

    def ok(blocks: int) -> bool:
        p = place(model, blocks * KV_PAD_TOKENS, kv_type, gpu_budget, host_budget, n_ubatch)
        if require_full_gpu:
            return p.n_gpu_layers == p.total_offload_units and p.fits_host
        return p.fits_host and p.fits_gpu

    if not ok(1):
        return None
    lo = 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if ok(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo * KV_PAD_TOKENS
