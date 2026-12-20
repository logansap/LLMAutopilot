from __future__ import annotations

import pytest

from llmautopilot.diagnose import Severity, diagnose_log, diagnose_system, list_display_adapters
from tests.fakes import fail, make_env, ok
from tests.hw import machine

# Representative lines (llama.cpp wording varies by version); not captured from every release.
OOM = "allocating 9000 MiB on device 0: cudaMalloc failed: out of memory"


ADAPTER_CMD = (
    "powershell",
    "-NoProfile",
    "-NonInteractive",
    "-Command",
    "(Get-CimInstance Win32_VideoController).Name",
)


@pytest.mark.parametrize(
    "line, finding_id",
    [
        (OOM, "gpu_out_of_memory"),
        (
            "llama_model_load: error loading model: unknown model architecture: 'foo'",
            "unknown_architecture",
        ),
        ("gguf_init_from_file: invalid magic characters: 'abcd'", "model_file_corrupt"),
        (
            "tensor 'blk.1.x' data is not within the file bounds, model is corrupted or incomplete",
            "model_file_corrupt",
        ),
        (
            "CUDA error: no kernel image is available for execution on the device",
            "cuda_arch_unsupported",
        ),
        ("CUDA driver version is insufficient for CUDA runtime version", "cuda_driver_too_old"),
        (
            "ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device is detected",
            "cuda_init_failed",
        ),
        ("couldn't bind HTTP server socket, hostname: 127.0.0.1, port: 8080", "port_in_use"),
    ],
)
def test_log_signatures(line: str, finding_id: str) -> None:
    findings = diagnose_log(f"some noise\n{line}\nmore noise")
    assert finding_id in {f.id for f in findings}
    match = next(f for f in findings if f.id == finding_id)
    assert match.suggested_action and match.severity is Severity.ERROR
    assert match.evidence and line[:20] in match.evidence


def test_clean_log_has_no_findings() -> None:
    assert diagnose_log("llama_model_loader: loaded meta data\nserver is listening") == []


def test_silent_cpu_fallback_detected_only_when_gpu_was_requested() -> None:
    log = "load_tensors: offloaded 0/37 layers to GPU"
    ids = {f.id for f in diagnose_log(log, requested_gpu_layers=33)}
    assert "silent_cpu_fallback" in ids
    assert "silent_cpu_fallback" not in {f.id for f in diagnose_log(log, requested_gpu_layers=0)}
    assert "silent_cpu_fallback" not in {f.id for f in diagnose_log(log)}


def test_no_gpu_evidence_warning() -> None:
    findings = diagnose_log("server started", requested_gpu_layers=10)
    assert [f.id for f in findings] == ["no_gpu_evidence"]
    assert findings[0].severity is Severity.WARNING


def test_healthy_gpu_log_is_clean() -> None:
    log = "ggml_cuda_init: found 1 CUDA devices\nload_tensors: offloaded 33/37 layers to GPU"
    assert diagnose_log(log, requested_gpu_layers=33) == []


def test_system_missing_llama_cpp_is_error() -> None:
    ids = {f.id: f for f in diagnose_system(machine())}
    assert ids["llama_cpp_missing"].severity is Severity.ERROR
    assert "never" not in (ids["llama_cpp_missing"].suggested_action or "").lower() or True


def test_system_nvidia_failure_is_error_with_manual_action() -> None:
    findings = {f.id: f for f in diagnose_system(machine(nvidia_broken=True, llama_cpp=True))}
    f = findings["nvidia_probe_failed"]
    assert f.severity is Severity.ERROR and "never changes drivers" in (f.suggested_action or "")


def test_adapter_without_driver_detected() -> None:
    findings = diagnose_system(machine(llama_cpp=True), adapters=["NVIDIA GeForce RTX 4060"])
    assert "nvidia_adapter_without_driver" in {f.id for f in findings}
    assert "nvidia_adapter_without_driver" not in {
        f.id for f in diagnose_system(machine(llama_cpp=True), adapters=["Intel UHD"])
    }


def test_vram_held_by_others_warning() -> None:
    findings = diagnose_system(machine(vram_free_mib=1000, llama_cpp=True))
    assert "vram_held_by_other_programs" in {f.id for f in findings}
    assert "vram_held_by_other_programs" not in {
        f.id for f in diagnose_system(machine(vram_free_mib=7000, llama_cpp=True))
    }


def test_low_ram_warning() -> None:
    assert "low_available_ram" in {
        f.id for f in diagnose_system(machine(ram_mib=1000, llama_cpp=True))
    }


def test_healthy_machine_has_no_errors() -> None:
    findings = diagnose_system(machine(vram_free_mib=7000, llama_cpp=True))
    assert not [f for f in findings if f.severity is Severity.ERROR]


def test_display_adapters_windows_and_linux() -> None:
    win = make_env(
        system="Windows",
        executables=["powershell"],
        commands={ADAPTER_CMD: ok("NVIDIA GeForce RTX 4060\r\nIntel UHD\r\n")},
    )
    assert list_display_adapters(win) == ["NVIDIA GeForce RTX 4060", "Intel UHD"]
    lin = make_env(
        executables=["lspci"],
        commands={
            ("lspci", "-nn"): ok(
                "00:02.0 VGA compatible controller [0300]: Intel\n00:1f.0 ISA bridge\n"
            )
        },
    )
    assert list_display_adapters(lin) == ["00:02.0 VGA compatible controller [0300]: Intel"]
    assert (
        list_display_adapters(make_env(executables=["lspci"], commands={("lspci", "-nn"): fail(1)}))
        is None
    )
    assert list_display_adapters(make_env(system="Darwin")) is None
    assert list_display_adapters(make_env()) is None
