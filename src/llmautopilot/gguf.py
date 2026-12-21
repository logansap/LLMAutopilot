"""Safe, dependency-free GGUF header reader.

Only the header (metadata + tensor directory) is read; tensor data is never loaded. The file is
treated as hostile input: every count, length and offset is bounded by the real file size, and
any inconsistency raises :class:`GgufError` instead of allocating memory or looping.

Format reference: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
"""

from __future__ import annotations

import os
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from typing import BinaryIO

MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
DEFAULT_ALIGNMENT = 32

MAX_KV_COUNT = 100_000
MAX_TENSOR_COUNT = 200_000
MAX_STRING_BYTES = 8 * 1024 * 1024  # one string value
MAX_NAME_BYTES = 1024  # metadata keys and tensor names
MAX_DIMS = 8
MAX_INLINE_ARRAY = 4096  # larger arrays (tokenizer vocab, merges) are skipped, not materialized
MAX_INLINE_ARRAY_BYTES = 1024 * 1024  # a string array kept inline may hold at most this much text
# Aggregate limits: a hostile file must not be able to make us do unbounded work or hold unbounded
# memory by combining many individually-legal pieces.
MAX_HEADER_BYTES = 128 * 1024 * 1024  # metadata + tensor directory (real files: under ~20 MiB)
MAX_RETAINED_BYTES = 16 * 1024 * 1024  # total text kept in the returned metadata
MAX_ARRAY_ELEMENTS = 20_000_000  # total string-array elements walked (real vocabularies: ~1M)
MAX_RETAINED_ELEMENTS = 1_000_000  # total numeric array elements kept inline in the metadata

# ggml tensor type id -> (name, elements per block, bytes per block)
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}

# general.file_type (llama_ftype) -> label. Informational only.
FILE_TYPES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K",
    11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S",
    17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS",
    23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S",
    29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0",
    38: "MXFP4_MOE",
}  # fmt: skip

# metadata value type ids
_T_U8, _T_I8, _T_U16, _T_I16, _T_U32, _T_I32, _T_F32, _T_BOOL = range(8)
_T_STRING, _T_ARRAY, _T_U64, _T_I64, _T_F64 = 8, 9, 10, 11, 12
_SCALARS: dict[int, tuple[str, int]] = {
    _T_U8: ("<B", 1), _T_I8: ("<b", 1), _T_U16: ("<H", 2), _T_I16: ("<h", 2),
    _T_U32: ("<I", 4), _T_I32: ("<i", 4), _T_F32: ("<f", 4), _T_BOOL: ("<?", 1),
    _T_U64: ("<Q", 8), _T_I64: ("<q", 8), _T_F64: ("<d", 8),
}  # fmt: skip


class GgufError(ValueError):
    """The file is not a valid, complete GGUF file (message says why)."""


@dataclass(frozen=True)
class SkippedArray:
    """A metadata array that was too large to keep (for example the tokenizer vocabulary)."""

    length: int
    element_type: int


MetadataValue = int | float | bool | str | list[int | float | bool | str] | SkippedArray


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    type_id: int
    offset: int  # relative to the start of the tensor data section
    size_bytes: int
    size_is_exact: bool  # False when the tensor type is unknown and size came from offset gaps

    @property
    def elements(self) -> int:
        total = 1
        for d in self.dims:
            total *= d
        return total

    @property
    def type_name(self) -> str:
        return GGML_TYPES.get(self.type_id, (f"type_{self.type_id}", 1, 1))[0]


@dataclass(frozen=True)
class GgufFile:
    file_name: str
    file_size: int
    version: int
    data_offset: int
    metadata: Mapping[str, MetadataValue]
    tensors: tuple[TensorInfo, ...]

    @property
    def tensor_bytes(self) -> int:
        return sum(t.size_bytes for t in self.tensors)

    @property
    def parameter_count(self) -> int:
        return sum(t.elements for t in self.tensors)

    @property
    def has_unknown_tensor_types(self) -> bool:
        return any(not t.size_is_exact for t in self.tensors)


class _Reader:
    def __init__(self, handle: BinaryIO, file_size: int) -> None:
        self._f = handle
        self.size = file_size
        self.retained = 0  # bytes of text kept in metadata so far
        self.elements = 0  # string-array elements walked so far
        self.retained_elements = 0  # numeric array elements kept so far

    def retain(self, n: int) -> None:
        self.retained += n
        if self.retained > MAX_RETAINED_BYTES:
            raise GgufError(f"metadata text exceeds the {MAX_RETAINED_BYTES} byte limit")

    def count_elements(self, n: int) -> None:
        self.elements += n
        if self.elements > MAX_ARRAY_ELEMENTS:
            raise GgufError(f"metadata arrays exceed the {MAX_ARRAY_ELEMENTS} element limit")

    def retain_elements(self, n: int) -> None:
        self.retained_elements += n
        if self.retained_elements > MAX_RETAINED_ELEMENTS:
            raise GgufError(f"inline arrays exceed the {MAX_RETAINED_ELEMENTS} element limit")

    def _check_budget(self, n: int) -> None:
        """Every read or skip happens inside the header, so one budget covers all of them."""
        if n < 0 or n > self.remaining():
            raise GgufError(f"file truncated: needed {n} bytes at offset {self.tell()}")
        if self.tell() + n > MAX_HEADER_BYTES:
            raise GgufError(f"header exceeds the {MAX_HEADER_BYTES} byte limit")

    def tell(self) -> int:
        return self._f.tell()

    def remaining(self) -> int:
        return self.size - self._f.tell()

    def read(self, n: int) -> bytes:
        self._check_budget(n)
        data = self._f.read(n)
        if len(data) != n:
            raise GgufError(f"file truncated: short read at offset {self.tell()}")
        return data

    def skip(self, n: int) -> None:
        self._check_budget(n)
        self._f.seek(n, os.SEEK_CUR)

    def unpack(self, fmt: str, size: int) -> int | float | bool:
        value: int | float | bool = struct.unpack(fmt, self.read(size))[0]
        return value

    def u32(self) -> int:
        return int(self.unpack("<I", 4))

    def u64(self) -> int:
        return int(self.unpack("<Q", 8))

    def string(self, limit: int = MAX_STRING_BYTES) -> str:
        length = self.u64()
        if length > limit:
            raise GgufError(f"string of {length} bytes exceeds the {limit} byte limit")
        self.retain(length)
        return self.read(length).decode("utf-8", errors="replace")


def _read_value(r: _Reader, type_id: int) -> MetadataValue:
    if type_id in _SCALARS:
        fmt, size = _SCALARS[type_id]
        return r.unpack(fmt, size)
    if type_id == _T_STRING:
        return r.string()
    if type_id == _T_ARRAY:
        element_type = r.u32()
        length = r.u64()
        return _read_array(r, element_type, length)
    raise GgufError(f"unknown metadata value type {type_id}")


def _read_array(r: _Reader, element_type: int, length: int) -> MetadataValue:
    if element_type == _T_ARRAY:
        raise GgufError("nested arrays are not supported")
    if element_type in _SCALARS:
        fmt, size = _SCALARS[element_type]
        if length * size > r.remaining():
            raise GgufError(f"array of {length} elements runs past end of file")
        if length > MAX_INLINE_ARRAY:
            r.skip(length * size)
            return SkippedArray(length, element_type)
        r.retain_elements(length)
        values: list[int | float | bool | str] = [r.unpack(fmt, size) for _ in range(length)]
        return values
    if element_type == _T_STRING:
        if length * 8 > r.remaining():  # every string costs at least its 8-byte length prefix
            raise GgufError(f"string array of {length} elements runs past end of file")
        r.count_elements(length)
        return _read_string_array(r, length)
    raise GgufError(f"unknown array element type {element_type}")


def _read_string_array(r: _Reader, length: int) -> MetadataValue:
    """Keep a small string array; walk a large one without holding it (bounded text and work)."""
    keep = length <= MAX_INLINE_ARRAY
    kept: list[int | float | bool | str] = []
    kept_bytes = 0
    for _ in range(length):
        n = r.u64()
        if n > MAX_STRING_BYTES:
            raise GgufError(f"string of {n} bytes exceeds the {MAX_STRING_BYTES} byte limit")
        if keep and kept_bytes + n <= MAX_INLINE_ARRAY_BYTES:
            kept.append(r.read(n).decode("utf-8", errors="replace"))
            kept_bytes += n
        else:
            keep = False
            kept = []
            r.skip(n)
    if not keep:
        return SkippedArray(length, _T_STRING)
    r.retain(kept_bytes)
    return kept


def _tensor_size(dims: tuple[int, ...], type_id: int) -> int | None:
    spec = GGML_TYPES.get(type_id)
    if spec is None or not dims:
        return None
    _, block, block_bytes = spec
    elements = 1
    for d in dims:
        elements *= d
    if dims[0] % block != 0:
        return None
    return elements // block * block_bytes


def read_gguf(path: str | os.PathLike[str]) -> GgufFile:
    """Parse a GGUF header. Raises :class:`GgufError` for anything malformed or truncated."""
    try:
        with open(path, "rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            return _parse(_Reader(handle, size), os.path.basename(os.fspath(path)), size)
    except (struct.error, OverflowError, MemoryError) as exc:
        raise GgufError(f"corrupt header: {exc}") from exc


def _parse(r: _Reader, file_name: str, file_size: int) -> GgufFile:
    if r.read(4) != MAGIC:
        raise GgufError("not a GGUF file (bad magic bytes)")
    version = r.u32()
    if version not in SUPPORTED_VERSIONS:
        raise GgufError(
            f"unsupported GGUF version {version} (supported: 2, 3; big-endian is not supported)"
        )
    tensor_count = r.u64()
    kv_count = r.u64()
    if kv_count > MAX_KV_COUNT or kv_count * 12 > r.remaining():
        raise GgufError(f"implausible metadata entry count {kv_count}")
    if tensor_count > MAX_TENSOR_COUNT or tensor_count * 24 > r.remaining():
        raise GgufError(f"implausible tensor count {tensor_count}")

    metadata: dict[str, MetadataValue] = {}
    for _ in range(kv_count):
        key = r.string(MAX_NAME_BYTES)
        if key in metadata:
            raise GgufError(f"duplicate metadata key {key!r}")
        metadata[key] = _read_value(r, r.u32())

    alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    if (
        not isinstance(alignment, int)
        or isinstance(alignment, bool)
        or not (0 < alignment <= 1 << 20 and alignment & (alignment - 1) == 0)
    ):
        raise GgufError(f"invalid general.alignment {alignment!r}")

    raw: list[tuple[str, tuple[int, ...], int, int]] = []
    seen_names: set[str] = set()
    for _ in range(tensor_count):
        name = r.string(MAX_NAME_BYTES)
        if name in seen_names:
            raise GgufError(f"duplicate tensor name {name!r}")
        seen_names.add(name)
        n_dims = r.u32()
        if not 1 <= n_dims <= MAX_DIMS:
            raise GgufError(f"tensor {name!r} has invalid dimension count {n_dims}")
        dims = tuple(r.u64() for _ in range(n_dims))
        if any(d == 0 or d > 1 << 40 for d in dims):
            raise GgufError(f"tensor {name!r} has implausible dimensions {dims}")
        type_id = r.u32()
        offset = r.u64()
        if offset % alignment:
            raise GgufError(f"tensor {name!r} offset {offset} is not a multiple of {alignment}")
        raw.append((name, dims, type_id, offset))

    header_end = r.tell()
    data_offset = -(-header_end // alignment) * alignment
    data_len = file_size - data_offset
    if data_len < 0:
        raise GgufError("file truncated: ends inside the header padding")

    tensors = _resolve_tensors(raw, data_len)
    return GgufFile(file_name, file_size, version, data_offset, metadata, tensors)


def _resolve_tensors(
    raw: list[tuple[str, tuple[int, ...], int, int]], data_len: int
) -> tuple[TensorInfo, ...]:
    order = sorted(range(len(raw)), key=lambda i: raw[i][3])
    sizes: dict[int, tuple[int, bool]] = {}
    for rank, i in enumerate(order):
        name, dims, type_id, offset = raw[i]
        if offset > data_len:
            raise GgufError(f"tensor {name!r} starts past end of file (file truncated?)")
        exact = _tensor_size(dims, type_id)
        if exact is not None:
            if offset + exact > data_len:
                raise GgufError(
                    f"tensor {name!r} extends {offset + exact - data_len} bytes past end of file "
                    "(file truncated or incompletely downloaded?)"
                )
            sizes[i] = (exact, True)
        else:
            next_offset = raw[order[rank + 1]][3] if rank + 1 < len(order) else data_len
            sizes[i] = (max(next_offset - offset, 0), False)
        if rank + 1 < len(order):
            next_name, _, _, next_offset = raw[order[rank + 1]]
            if next_offset == offset:
                raise GgufError(f"tensors {name!r} and {next_name!r} share offset {offset}")
            if offset + sizes[i][0] > next_offset:
                raise GgufError(f"tensor {name!r} overlaps tensor {next_name!r}")
    return tuple(
        TensorInfo(name, dims, type_id, offset, sizes[i][0], sizes[i][1])
        for i, (name, dims, type_id, offset) in enumerate(raw)
    )
