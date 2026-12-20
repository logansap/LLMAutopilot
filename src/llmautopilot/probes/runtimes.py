"""Inference-runtime detection.

Detection is deliberately conservative: it only runs ``<exe> --version`` for executables found
on ``PATH`` and reads installed-package metadata for Python runtimes. It never imports a runtime
(importing vLLM or MLX can be slow or crash) and never contacts a running server.

Limitation: Python packages are only visible in the interpreter that runs LLMAutopilot.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from llmautopilot.env import Environment
from llmautopilot.models import ProbeResult, RuntimeInfo


@dataclass(frozen=True)
class RuntimeSpec:
    name: str
    executables: tuple[str, ...] = ()
    packages: tuple[str, ...] = ()
    version_args: tuple[str, ...] = ("--version",)
    version_regex: str = r"(\d+(?:\.\d+)+[\w.+-]*)"


RUNTIMES: tuple[RuntimeSpec, ...] = (
    RuntimeSpec("ollama", executables=("ollama",)),
    # llama.cpp prints "version: 4567 (abc1234)" (older) or "version: 1.2.0-dev (build 13550, ...)".
    RuntimeSpec(
        "llama.cpp",
        executables=("llama-server", "llama-cli"),
        version_regex=r"version:\s*([^\r\n]+)",
    ),
    RuntimeSpec("llama-cpp-python", packages=("llama-cpp-python",)),
    RuntimeSpec("vllm", packages=("vllm",), executables=("vllm",)),
    RuntimeSpec("mlx", packages=("mlx",)),
    RuntimeSpec("mlx-lm", packages=("mlx-lm",)),
    RuntimeSpec("xinference", packages=("xinference",), executables=("xinference",)),
)


def probe_runtime(env: Environment, spec: RuntimeSpec) -> ProbeResult[RuntimeInfo]:
    # Package metadata is cheap and side-effect free, so check it first.
    for package in spec.packages:
        version = env.package_version(package)
        if version is not None:
            return ProbeResult.ok(RuntimeInfo(spec.name, version, None, "python-package"))

    for exe_name in spec.executables:
        path = env.which(exe_name)
        if path is None:
            continue
        info = RuntimeInfo(spec.name, None, path, "executable")
        try:
            result = env.run([path, *spec.version_args], 20.0)
        except TimeoutError as exc:
            return ProbeResult.failed(f"found {path} but version check timed out: {exc}", info)
        except OSError as exc:
            return ProbeResult.failed(f"found {path} but could not execute it: {exc}", info)
        match = re.search(spec.version_regex, result.output)
        if result.returncode != 0 or not match:
            return ProbeResult.failed(
                f"found {path} but could not determine its version (exit {result.returncode})",
                info,
            )
        return ProbeResult.ok(RuntimeInfo(spec.name, match.group(1).strip(), path, "executable"))

    where = []
    if spec.executables:
        where.append("PATH: " + ", ".join(spec.executables))
    if spec.packages:
        where.append("Python packages: " + ", ".join(spec.packages))
    return ProbeResult.unavailable("not found (" + "; ".join(where) + ")")


def probe_runtimes(env: Environment) -> dict[str, ProbeResult[RuntimeInfo]]:
    results: dict[str, ProbeResult[RuntimeInfo]] = {}
    for spec in RUNTIMES:
        try:
            results[spec.name] = probe_runtime(env, spec)
        except Exception as exc:
            results[spec.name] = ProbeResult.failed(f"{type(exc).__name__}: {exc}")
    return results
