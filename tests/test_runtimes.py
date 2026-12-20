from __future__ import annotations

from llmautopilot.models import ProbeStatus
from llmautopilot.probes.runtimes import RUNTIMES, probe_runtimes
from tests.fakes import fail, make_env, ok


def test_nothing_installed_everything_unavailable() -> None:
    results = probe_runtimes(make_env())
    assert set(results) == {spec.name for spec in RUNTIMES}
    assert all(r.status is ProbeStatus.UNAVAILABLE for r in results.values())


def test_ollama_version_ignores_warning_lines() -> None:
    env = make_env(
        executables=["ollama"],
        commands={
            ("ollama", "--version"): ok(
                "Warning: could not connect to a running Ollama instance\n"
                "Warning: client version is 0.5.7\n"
            )
        },
    )
    info = probe_runtimes(env)["ollama"].value
    assert info is not None
    assert info.version == "0.5.7"
    assert info.path == "/fake/bin/ollama"
    assert info.kind == "executable"


def test_llama_cpp_build_number_from_stderr() -> None:
    env = make_env(
        executables=["llama-server"],
        commands={
            ("llama-server", "--version"): ok(
                stderr="ggml_cuda_init: found 1 CUDA devices\nversion: 4567 (a1b2c3d)\n"
            )
        },
    )
    result = probe_runtimes(env)["llama.cpp"]
    assert result.status is ProbeStatus.OK
    assert result.value is not None
    assert result.value.version == "4567 (a1b2c3d)"


def test_llama_cpp_newer_version_format() -> None:
    """Regression: real b13550 prints 'version: 1.2.0-dev (build 13550, commit ...)'."""
    env = make_env(
        executables=["llama-server"],
        commands={
            ("llama-server", "--version"): ok(
                "version: 1.2.0-dev (build 13550, commit 60623daf3)\nbuilt with Clang 22.1.8\n"
            )
        },
    )
    info = probe_runtimes(env)["llama.cpp"].value
    assert info is not None
    assert info.version == "1.2.0-dev (build 13550, commit 60623daf3)"


def test_llama_cpp_falls_back_to_llama_cli() -> None:
    env = make_env(
        executables=["llama-cli"],
        commands={("llama-cli", "--version"): ok(stdout="version: 100 (abcdef0)\n")},
    )
    info = probe_runtimes(env)["llama.cpp"].value
    assert info is not None
    assert info.path == "/fake/bin/llama-cli"


def test_python_packages_detected_without_running_anything() -> None:
    env = make_env(packages={"vllm": "0.9.1", "mlx": "0.25.0", "llama-cpp-python": "0.3.2"})
    results = probe_runtimes(env)
    assert results["vllm"].value is not None
    assert results["vllm"].value.version == "0.9.1"
    assert results["vllm"].value.kind == "python-package"
    assert results["mlx"].value is not None
    assert results["llama-cpp-python"].value is not None
    assert results["mlx-lm"].status is ProbeStatus.UNAVAILABLE


def test_executable_found_but_version_unparseable_is_failed_with_path() -> None:
    env = make_env(executables=["ollama"], commands={("ollama", "--version"): ok("no digits here")})
    result = probe_runtimes(env)["ollama"]
    assert result.status is ProbeStatus.FAILED
    assert result.value is not None
    assert result.value.version is None
    assert result.value.path == "/fake/bin/ollama"


def test_executable_nonzero_exit_is_failed() -> None:
    env = make_env(
        executables=["ollama"], commands={("ollama", "--version"): fail(1, stderr="0.1.2")}
    )
    assert probe_runtimes(env)["ollama"].status is ProbeStatus.FAILED


def test_version_timeout_is_failed() -> None:
    env = make_env(
        executables=["vllm"], commands={("vllm", "--version"): TimeoutError("slow import")}
    )
    assert probe_runtimes(env)["vllm"].status is ProbeStatus.FAILED


def test_package_wins_over_executable() -> None:
    env = make_env(packages={"xinference": "1.2.0"}, executables=["xinference"])
    info = probe_runtimes(env)["xinference"].value
    assert info is not None
    assert info.kind == "python-package"
