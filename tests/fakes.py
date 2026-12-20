"""A fake machine for tests: no subprocess, no filesystem, no registry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from llmautopilot.env import CommandResult, Environment

Commands = Mapping[tuple[str, ...], CommandResult | Exception]


def _basename(path: str) -> str:
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def make_env(
    *,
    system: str = "Linux",
    machine: str = "x86_64",
    release: str = "6.1.0",
    cpu_count: int | None = 8,
    files: Mapping[str, str] | None = None,
    executables: Sequence[str] = (),
    commands: Commands | None = None,
    packages: Mapping[str, str] | None = None,
    windows_memory: tuple[int, int] | Exception = (16 * 1024**3, 8 * 1024**3),
    windows_cpu_name: str | Exception = "Fake CPU @ 3.0GHz",
) -> Environment:
    """Build an Environment.

    ``commands`` maps ``(executable_basename, *args)`` to a result or an exception to raise.
    Unlisted commands raise FileNotFoundError, like a missing binary would.
    """
    files = files or {}
    commands = commands or {}
    packages = packages or {}
    known = {_basename(e) for e in executables}

    def which(name: str) -> str | None:
        base = _basename(name)
        return f"/fake/bin/{base}" if base in known else None

    def run(argv: Sequence[str], timeout: float) -> CommandResult:
        key = (_basename(argv[0]), *argv[1:])
        if key not in commands:
            raise FileNotFoundError(f"fake env: no such command {key!r}")
        outcome = commands[key]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def read_text(path: str) -> str:
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]

    def win_mem() -> tuple[int, int]:
        if isinstance(windows_memory, Exception):
            raise windows_memory
        return windows_memory

    def win_cpu() -> str:
        if isinstance(windows_cpu_name, Exception):
            raise windows_cpu_name
        return windows_cpu_name

    return Environment(
        system=system,
        release=release,
        version="fake",
        machine=machine,
        python_version="3.11.0",
        cpu_count=cpu_count,
        which=which,
        run=run,
        read_text=read_text,
        package_version=lambda name: packages.get(name),
        windows_memory=win_mem,
        windows_cpu_name=win_cpu,
    )


def ok(stdout: str = "", stderr: str = "") -> CommandResult:
    return CommandResult(0, stdout, stderr)


def fail(code: int, stdout: str = "", stderr: str = "") -> CommandResult:
    return CommandResult(code, stdout, stderr)
