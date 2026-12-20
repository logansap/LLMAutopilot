"""The only module that touches the real machine.

Probes receive an :class:`Environment` instead of calling ``subprocess``/``platform`` directly,
so tests can substitute a fake machine. Everything here is read-only: LLMAutopilot runs fixed
version/query commands and never installs, configures or modifies anything.
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
DEFAULT_TIMEOUT_S = 10.0


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str

    @property
    def output(self) -> str:
        return f"{self.stdout}\n{self.stderr}".strip()


def _run_command(argv: Sequence[str], timeout: float) -> CommandResult:
    """Run a command; OSError if it cannot start, TimeoutError if it takes too long."""
    try:
        cp = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            check=False,
            creationflags=_CREATE_NO_WINDOW,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"{argv[0]} did not finish within {timeout:g}s") from exc
    return CommandResult(cp.returncode, cp.stdout or "", cp.stderr or "")


def safe_which(name: str) -> str | None:
    """Resolve an executable from absolute ``PATH`` entries only.

    ``shutil.which`` can pick up a binary from the *current directory* on Windows, which would let
    a planted ``ollama.exe`` in whatever folder the user runs LLMAutopilot from be executed.
    An absolute ``name`` is only checked for existence, never searched for.
    """
    if os.path.isabs(name):
        return shutil.which(name)
    if sys.platform == "win32":
        exts = [e.lower() for e in os.environ.get("PATHEXT", ".EXE;.CMD;.BAT").split(";") if e]
        candidates = [name] if name.lower().endswith(tuple(exts)) else [name + e for e in exts]
    else:
        candidates = [name]
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if not directory or not os.path.isabs(directory):
            continue  # skip "" and relative entries, which both mean "current directory"
        for candidate in candidates:
            full = os.path.join(directory, candidate)
            if os.path.isfile(full) and os.access(full, os.X_OK):
                return full
    return None


def _read_text(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as handle:
        return handle.read()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _windows_memory() -> tuple[int, int]:
    """Return (total, available) physical bytes via GlobalMemoryStatusEx."""
    if sys.platform != "win32":
        raise OSError("GlobalMemoryStatusEx is only available on Windows")
    import ctypes

    class MemoryStatusEx(ctypes.Structure):
        _fields_ = (
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        )

    status = MemoryStatusEx()
    status.dwLength = ctypes.sizeof(MemoryStatusEx)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def _windows_cpu_name() -> str:
    if sys.platform != "win32":
        raise OSError("registry CPU name is only available on Windows")
    import winreg

    key = winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    )
    try:
        value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
    finally:
        winreg.CloseKey(key)
    return str(value).strip()


@dataclass(frozen=True)
class Environment:
    """A (possibly fake) machine. Construct the real one with :meth:`real`."""

    system: str
    release: str
    version: str
    machine: str
    python_version: str
    cpu_count: int | None
    which: Callable[[str], str | None]
    run: Callable[[Sequence[str], float], CommandResult]
    read_text: Callable[[str], str]
    package_version: Callable[[str], str | None]
    windows_memory: Callable[[], tuple[int, int]]
    windows_cpu_name: Callable[[], str]

    @classmethod
    def real(cls) -> Environment:
        uname = platform.uname()
        return cls(
            system=uname.system,
            release=uname.release,
            version=uname.version,
            machine=uname.machine,
            python_version=platform.python_version(),
            cpu_count=os.cpu_count(),
            which=safe_which,
            run=_run_command,
            read_text=_read_text,
            package_version=_package_version,
            windows_memory=_windows_memory,
            windows_cpu_name=_windows_cpu_name,
        )
