from __future__ import annotations

import contextlib
import random
import struct
from pathlib import Path

import pytest

from llmautopilot.gguf import MAX_INLINE_ARRAY, GgufError, SkippedArray, read_gguf
from tests.gguf_builder import (
    F16,
    T_I32,
    T_STRING,
    build_gguf,
    kv_arr,
    kv_str,
    kv_u32,
    write_tiny_llama,
)


def test_parses_synthetic_model(tmp_path: Path) -> None:
    g = read_gguf(write_tiny_llama(tmp_path / "m.gguf"))
    assert g.version == 3
    assert g.metadata["general.architecture"] == "llama"
    assert g.metadata["llama.block_count"] == 4
    assert len(g.tensors) == 4 * 2 + 3
    assert g.parameter_count == 64 * 100 * 2 + 4 * (64 * 64 + 64 * 128) + 64
    assert not g.has_unknown_tensor_types
    assert g.data_offset % 32 == 0
    assert g.data_offset + max(t.offset + t.size_bytes for t in g.tensors) <= g.file_size


def test_large_arrays_are_skipped_not_materialized(tmp_path: Path) -> None:
    n = MAX_INLINE_ARRAY + 10
    path = build_gguf(
        tmp_path / "a.gguf",
        [kv_arr("tokenizer.ggml.tokens", T_STRING, [f"t{i}" for i in range(n)]),
         kv_arr("small", T_I32, [1, 2, 3])],
        [("x", (4,), F16)],
    )  # fmt: skip
    g = read_gguf(path)
    assert g.metadata["tokenizer.ggml.tokens"] == SkippedArray(n, T_STRING)
    assert g.metadata["small"] == [1, 2, 3]


def test_missing_file_raises_oserror(tmp_path: Path) -> None:
    with pytest.raises(OSError):
        read_gguf(tmp_path / "nope.gguf")


def test_empty_and_tiny_files(tmp_path: Path) -> None:
    for content in (b"", b"GG", b"GGUF", b"GGUF\x03\x00\x00\x00"):
        p = tmp_path / "bad.gguf"
        p.write_bytes(content)
        with pytest.raises(GgufError):
            read_gguf(p)


def test_wrong_magic(tmp_path: Path) -> None:
    p = tmp_path / "x.gguf"
    p.write_bytes(b"NOTGGUF" + bytes(100))
    with pytest.raises(GgufError, match="magic"):
        read_gguf(p)


@pytest.mark.parametrize("version", [0, 1, 4, 2**24])
def test_unsupported_version(tmp_path: Path, version: int) -> None:
    p = build_gguf(tmp_path / "v.gguf", [kv_str("a", "b")], [("x", (4,), F16)], version=version)
    with pytest.raises(GgufError, match="version"):
        read_gguf(p)


def test_implausible_counts_rejected_without_allocating(tmp_path: Path) -> None:
    p = tmp_path / "c.gguf"
    p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 2**62, 2**62) + bytes(64))
    with pytest.raises(GgufError, match="implausible"):
        read_gguf(p)


def test_gigantic_string_length_rejected(tmp_path: Path) -> None:
    body = struct.pack("<Q", 2**60) + b"x"
    p = tmp_path / "s.gguf"
    p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + body + bytes(32))
    with pytest.raises(GgufError):
        read_gguf(p)


def test_array_longer_than_file_rejected(tmp_path: Path) -> None:
    key = struct.pack("<Q", 1) + b"k"
    value = struct.pack("<IIQ", 9, T_I32, 10**12)
    p = tmp_path / "arr.gguf"
    p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + key + value + bytes(64))
    with pytest.raises(GgufError, match="past end"):
        read_gguf(p)


def test_nested_arrays_rejected(tmp_path: Path) -> None:
    key = struct.pack("<Q", 1) + b"k"
    value = struct.pack("<IIQ", 9, 9, 1) + bytes(64)
    p = tmp_path / "n.gguf"
    p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + key + value)
    with pytest.raises(GgufError, match="nested"):
        read_gguf(p)


def test_unknown_value_type_rejected(tmp_path: Path) -> None:
    key = struct.pack("<Q", 1) + b"k"
    p = tmp_path / "t.gguf"
    p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + key + struct.pack("<I", 99) + bytes(64))
    with pytest.raises(GgufError, match="unknown metadata value type"):
        read_gguf(p)


def test_truncated_tensor_data_detected(tmp_path: Path) -> None:
    p = build_gguf(
        tmp_path / "t.gguf", [kv_str("general.architecture", "llama")],
        [("a", (64, 64), F16), ("b", (64, 64), F16)], cut_data_by=100,
    )  # fmt: skip
    with pytest.raises(GgufError, match="truncated"):
        read_gguf(p)


@pytest.mark.parametrize("alignment", [0, 3, 2**21])
def test_invalid_alignment_rejected(tmp_path: Path, alignment: int) -> None:
    p = build_gguf(
        tmp_path / "al.gguf", [kv_u32("general.alignment", alignment)], [("x", (4,), F16)]
    )
    with pytest.raises(GgufError, match="alignment"):
        read_gguf(p)


def test_zero_dimension_rejected(tmp_path: Path) -> None:
    p = build_gguf(tmp_path / "z.gguf", [kv_str("a", "b")], [("x", (0, 4), F16)])
    with pytest.raises(GgufError, match="dimensions"):
        read_gguf(p)


def test_unknown_tensor_type_uses_offset_gaps(tmp_path: Path) -> None:
    p = build_gguf(tmp_path / "u.gguf", [kv_str("a", "b")], [("x", (64,), 77), ("y", (64,), F16)])
    g = read_gguf(p)
    assert g.has_unknown_tensor_types
    assert next(t for t in g.tensors if t.name == "x").size_bytes > 0


def test_random_corruption_never_hangs_or_raises_other_errors(tmp_path: Path) -> None:
    base = write_tiny_llama(tmp_path / "base.gguf").read_bytes()
    rng = random.Random(1234)
    target = tmp_path / "fuzz.gguf"
    for _ in range(400):
        data = bytearray(base)
        for _ in range(rng.randint(1, 8)):
            data[rng.randrange(0, min(len(data), 600))] = rng.randrange(256)
        if rng.random() < 0.3:
            data = data[: rng.randrange(0, len(data))]
        target.write_bytes(bytes(data))
        with contextlib.suppress(GgufError):
            read_gguf(target)


# --- hardening regression tests (independent review, P1.3) ---------------------------------


def _raw(kv_count: int, body: bytes, tensors: int = 0) -> bytes:
    return b"GGUF" + struct.pack("<IQQ", 3, tensors, kv_count) + body + bytes(64)


def test_duplicate_metadata_key_rejected(tmp_path: Path) -> None:
    p = build_gguf(
        tmp_path / "d.gguf",
        [kv_str("general.architecture", "llama"), kv_str("general.architecture", "qwen2")],
        [("x", (4,), F16)],
    )
    with pytest.raises(GgufError, match="duplicate metadata key"):
        read_gguf(p)


def test_duplicate_tensor_name_rejected(tmp_path: Path) -> None:
    p = build_gguf(tmp_path / "d.gguf", [kv_str("a", "b")], [("x", (32,), F16), ("x", (32,), F16)])
    with pytest.raises(GgufError, match="duplicate tensor name"):
        read_gguf(p)


def test_misaligned_tensor_offset_rejected(tmp_path: Path) -> None:
    p = build_gguf(
        tmp_path / "m.gguf", [kv_str("a", "b")], [("x", (32,), F16), ("y", (32,), F16)],
        offsets=[0, 33],
    )  # fmt: skip
    with pytest.raises(GgufError, match="not a multiple"):
        read_gguf(p)


def test_overlapping_tensors_rejected(tmp_path: Path) -> None:
    # x is 64 x F16 = 128 bytes; y starts at 64, inside x
    p = build_gguf(
        tmp_path / "o.gguf", [kv_str("a", "b")], [("x", (64,), F16), ("y", (32,), F16)],
        offsets=[0, 64],
    )  # fmt: skip
    with pytest.raises(GgufError, match="overlaps"):
        read_gguf(p)


def test_tensors_sharing_an_offset_rejected(tmp_path: Path) -> None:
    p = build_gguf(
        tmp_path / "s.gguf", [kv_str("a", "b")], [("x", (32,), F16), ("y", (32,), F16)],
        offsets=[0, 0],
    )  # fmt: skip
    with pytest.raises(GgufError, match="share offset"):
        read_gguf(p)


def test_overlong_key_rejected(tmp_path: Path) -> None:
    p = build_gguf(tmp_path / "k.gguf", [kv_str("k" * 2000, "v")], [("x", (4,), F16)])
    with pytest.raises(GgufError, match="byte limit"):
        read_gguf(p)


def test_aggregate_retained_text_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("llmautopilot.gguf.MAX_RETAINED_BYTES", 1000)
    kvs = [kv_str(f"k{i}", "x" * 400) for i in range(5)]
    p = build_gguf(tmp_path / "r.gguf", kvs, [("x", (4,), F16)])
    with pytest.raises(GgufError, match="metadata text exceeds"):
        read_gguf(p)


def test_aggregate_array_element_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("llmautopilot.gguf.MAX_ARRAY_ELEMENTS", 150)
    kvs = [kv_arr(f"a{i}", T_STRING, ["s"] * 100) for i in range(2)]
    p = build_gguf(tmp_path / "e.gguf", kvs, [("x", (4,), F16)])
    with pytest.raises(GgufError, match="element limit"):
        read_gguf(p)


def test_header_size_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("llmautopilot.gguf.MAX_HEADER_BYTES", 200)
    kvs = [kv_str(f"k{i}", "v" * 50) for i in range(10)]
    p = build_gguf(tmp_path / "h.gguf", kvs, [("x", (4,), F16)])
    with pytest.raises(GgufError, match="header exceeds"):
        read_gguf(p)


def test_string_array_with_oversized_element_rejected(tmp_path: Path) -> None:
    key = struct.pack("<Q", 1) + b"k"
    value = struct.pack("<IIQ", 9, T_STRING, 2) + struct.pack("<Q", 2**40) + bytes(64)
    p = tmp_path / "big.gguf"
    p.write_bytes(_raw(1, key + value))
    with pytest.raises(GgufError, match="byte limit"):
        read_gguf(p)


def test_large_string_text_array_is_skipped_not_kept(tmp_path: Path) -> None:
    """A short array whose text exceeds the inline byte budget is walked, not retained."""
    items: list[object] = ["y" * 400_000 for _ in range(4)]  # 1.6 MB > MAX_INLINE_ARRAY_BYTES
    p = build_gguf(tmp_path / "t.gguf", [kv_arr("big", T_STRING, items)], [("x", (4,), F16)])
    assert read_gguf(p).metadata["big"] == SkippedArray(4, T_STRING)


def test_hostile_random_mutations_never_crash_with_other_errors(tmp_path: Path) -> None:
    good = write_tiny_llama(tmp_path / "g.gguf").read_bytes()
    rng = random.Random(7)
    for i in range(300):
        data = bytearray(good)
        for _ in range(rng.randint(1, 8)):
            data[rng.randrange(0, 400)] = rng.randrange(256)
        p = tmp_path / f"f{i}.gguf"
        p.write_bytes(bytes(data))
        with contextlib.suppress(GgufError):
            read_gguf(p)


# --- final review: header budget before every read/skip, retained numeric elements ---------


def test_header_budget_applies_to_skips_of_large_numeric_arrays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A skipped (not retained) array must still be inside the header budget."""
    monkeypatch.setattr("llmautopilot.gguf.MAX_HEADER_BYTES", 1000)
    n = MAX_INLINE_ARRAY + 10  # larger than the inline limit, so it is skipped, not read
    p = build_gguf(
        tmp_path / "skip.gguf", [kv_arr("big", T_I32, [0] * n)], [("x", (4,), F16)]
    )  # 4 bytes x 4106 elements, far above the patched 1000-byte budget
    with pytest.raises(GgufError, match="header exceeds"):
        read_gguf(p)


def test_header_budget_applies_to_single_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("llmautopilot.gguf.MAX_HEADER_BYTES", 300)
    p = build_gguf(tmp_path / "read.gguf", [kv_str("k", "v" * 1000)], [("x", (4,), F16)])
    with pytest.raises(GgufError, match="header exceeds"):
        read_gguf(p)


def test_aggregate_retained_numeric_elements_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("llmautopilot.gguf.MAX_RETAINED_ELEMENTS", 100)
    kvs = [kv_arr(f"a{i}", T_I32, list(range(60))) for i in range(2)]
    p = build_gguf(tmp_path / "n.gguf", kvs, [("x", (4,), F16)])
    with pytest.raises(GgufError, match="inline arrays exceed"):
        read_gguf(p)


def test_numeric_arrays_under_the_limit_still_parse(tmp_path: Path) -> None:
    kvs = [kv_arr(f"a{i}", T_I32, list(range(60))) for i in range(5)]
    g = read_gguf(build_gguf(tmp_path / "ok.gguf", kvs, [("x", (4,), F16)]))
    assert g.metadata["a4"] == list(range(60))
