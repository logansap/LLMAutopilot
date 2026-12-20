"""Typed result models for hardware discovery.

Every probe returns a :class:`ProbeResult` so callers can tell apart four very different
situations that most tools collapse into "no GPU found":

* ``OK``          - the probe ran and produced a value.
* ``UNAVAILABLE`` - the probe ran and the thing is not there (no NVIDIA GPU, runtime not installed).
* ``UNSUPPORTED`` - the probe cannot meaningfully run on this platform (Apple probe on Windows).
* ``FAILED``      - the thing may exist but the probe broke (driver mismatch, timeout, bad output).
"""

from __future__ import annotations

import dataclasses
import enum
import json
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

SCHEMA_VERSION = 1

T = TypeVar("T")


class ProbeStatus(enum.StrEnum):
    OK = "ok"
    UNAVAILABLE = "unavailable"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"


@dataclass(frozen=True)
class ProbeResult(Generic[T]):
    status: ProbeStatus
    value: T | None = None
    reason: str | None = None

    @classmethod
    def ok(cls, value: T, reason: str | None = None) -> ProbeResult[T]:
        return cls(ProbeStatus.OK, value, reason)

    @classmethod
    def unavailable(cls, reason: str, value: T | None = None) -> ProbeResult[T]:
        return cls(ProbeStatus.UNAVAILABLE, value, reason)

    @classmethod
    def unsupported(cls, reason: str) -> ProbeResult[T]:
        return cls(ProbeStatus.UNSUPPORTED, None, reason)

    @classmethod
    def failed(cls, reason: str, value: T | None = None) -> ProbeResult[T]:
        return cls(ProbeStatus.FAILED, value, reason)

    @property
    def is_ok(self) -> bool:
        return self.status is ProbeStatus.OK


@dataclass(frozen=True)
class OsInfo:
    system: str  # "Windows", "Linux", "Darwin" (as reported by platform.system())
    release: str
    version: str
    machine: str  # normalized: "x86_64", "arm64", ...
    python_version: str
    is_wsl: bool = False


@dataclass(frozen=True)
class CpuInfo:
    name: str | None
    architecture: str
    logical_cores: int | None
    physical_cores: int | None = None  # None when the platform probe cannot determine it
    features: tuple[str, ...] = ()  # SIMD features relevant to CPU inference (Linux only today)


@dataclass(frozen=True)
class MemoryInfo:
    total_bytes: int
    available_bytes: int | None  # None when the OS does not expose it


@dataclass(frozen=True)
class NvidiaGpu:
    index: int
    name: str
    memory_total_mib: int | None  # None for GPUs that report N/A (shared/unified memory systems)
    memory_used_mib: int | None
    memory_free_mib: int | None
    compute_capability: str | None


@dataclass(frozen=True)
class NvidiaInfo:
    driver_version: str | None
    cuda_version: str | None  # highest CUDA version the *driver* supports, not an installed toolkit
    gpus: tuple[NvidiaGpu, ...]


@dataclass(frozen=True)
class AppleSiliconInfo:
    chip: str | None
    unified_memory_bytes: int | None
    translated_by_rosetta: bool = False


@dataclass(frozen=True)
class RuntimeInfo:
    name: str
    version: str | None
    path: str | None  # executable path, when found as an executable
    kind: str  # "executable" or "python-package"


@dataclass(frozen=True)
class HardwareReport:
    schema_version: int
    llmautopilot_version: str
    os: ProbeResult[OsInfo]
    cpu: ProbeResult[CpuInfo]
    memory: ProbeResult[MemoryInfo]
    nvidia: ProbeResult[NvidiaInfo]
    apple_silicon: ProbeResult[AppleSiliconInfo]
    runtimes: dict[str, ProbeResult[RuntimeInfo]]

    def to_dict(self) -> dict[str, Any]:
        result = to_jsonable(self)
        assert isinstance(result, dict)
        return result

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)


def to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj
