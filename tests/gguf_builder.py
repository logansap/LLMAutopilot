"""Writes tiny synthetic GGUF files for tests (no real model weights involved)."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

T_U32, T_F32, T_BOOL, T_STRING, T_ARRAY, T_U64 = 4, 6, 7, 8, 9, 10
T_I32 = 5
F16, F32 = 1, 0

KV = tuple[str, int, object]


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _value(type_id: int, value: Any) -> bytes:
    if type_id == T_U32:
        return struct.pack("<I", value)
    if type_id == T_I32:
        return struct.pack("<i", value)
    if type_id == T_U64:
        return struct.pack("<Q", value)
    if type_id == T_F32:
        return struct.pack("<f", value)
    if type_id == T_BOOL:
        return struct.pack("<?", value)
    if type_id == T_STRING:
        return _s(str(value))
    if type_id == T_ARRAY:
        elem_type, items = value
        return struct.pack("<IQ", elem_type, len(items)) + b"".join(
            _value(elem_type, i) for i in items
        )
    raise AssertionError(type_id)


def kv_u32(key: str, value: int) -> KV:
    return (key, T_U32, value)


def kv_str(key: str, value: str) -> KV:
    return (key, T_STRING, value)


def kv_arr(key: str, elem_type: int, items: list[object]) -> KV:
    return (key, T_ARRAY, (elem_type, items))


def tensor_size(dims: tuple[int, ...], type_id: int) -> int:
    n = 1
    for d in dims:
        n *= d
    return n * (2 if type_id == F16 else 4)


def build_gguf(
    path: Path,
    kvs: list[KV],
    tensors: list[tuple[str, tuple[int, ...], int]],
    *,
    version: int = 3,
    alignment: int = 32,
    cut_data_by: int = 0,
    offsets: list[int] | None = None,
) -> Path:
    header = b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(kvs))
    for key, type_id, value in kvs:
        header += _s(key) + struct.pack("<I", type_id) + _value(type_id, value)
    offset = 0
    infos = b""
    for n, (name, dims, type_id) in enumerate(tensors):
        if offsets is not None:
            offset = offsets[n]
        infos += _s(name) + struct.pack("<I", len(dims))
        infos += b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", type_id, offset)
        size = tensor_size(dims, type_id)
        offset += -(-size // alignment) * alignment
    header += infos
    pad = (-len(header)) % alignment
    data = bytes(max(offset, *(offsets or [0])) + 4096 if offsets is not None else offset)
    if cut_data_by:
        data = data[:-cut_data_by]
    path.write_bytes(header + bytes(pad) + data)
    return path


def tiny_llama_kvs(
    *, n_layers: int = 4, embd: int = 64, heads: int = 8, kv_heads: int = 2, ctx: int = 2048,
    vocab: int = 100, arch: str = "llama",
) -> list[KV]:  # fmt: skip
    return [
        kv_str("general.architecture", arch),
        kv_str("general.name", "tiny"),
        kv_u32(f"{arch}.block_count", n_layers),
        kv_u32(f"{arch}.context_length", ctx),
        kv_u32(f"{arch}.embedding_length", embd),
        kv_u32(f"{arch}.attention.head_count", heads),
        kv_u32(f"{arch}.attention.head_count_kv", kv_heads),
        kv_u32("general.file_type", 1),
        kv_arr("tokenizer.ggml.tokens", T_STRING, [f"t{i}" for i in range(vocab)]),
    ]


def tiny_llama_tensors(
    *, n_layers: int = 4, embd: int = 64, vocab: int = 100, tied: bool = False
) -> list[tuple[str, tuple[int, ...], int]]:
    tensors: list[tuple[str, tuple[int, ...], int]] = [("token_embd.weight", (embd, vocab), F16)]
    for i in range(n_layers):
        tensors.append((f"blk.{i}.attn_q.weight", (embd, embd), F16))
        tensors.append((f"blk.{i}.ffn_up.weight", (embd, embd * 2), F16))
    tensors.append(("output_norm.weight", (embd,), F32))
    if not tied:
        tensors.append(("output.weight", (embd, vocab), F16))
    return tensors


def write_tiny_llama(
    path: Path,
    *,
    n_layers: int = 4,
    embd: int = 64,
    heads: int = 8,
    kv_heads: int = 2,
    ctx: int = 2048,
    vocab: int = 100,
    arch: str = "llama",
    tied: bool = False,
) -> Path:
    kvs = tiny_llama_kvs(
        n_layers=n_layers,
        embd=embd,
        heads=heads,
        kv_heads=kv_heads,
        ctx=ctx,
        vocab=vocab,
        arch=arch,
    )
    tensors = tiny_llama_tensors(n_layers=n_layers, embd=embd, vocab=vocab, tied=tied)
    return build_gguf(path, kvs, tensors)
