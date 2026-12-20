from __future__ import annotations

from llmautopilot.env import Environment
from llmautopilot.models import ProbeStatus
from llmautopilot.probes.nvidia import probe_nvidia
from tests.fakes import Commands, fail, make_env, ok

QUERY = (
    "nvidia-smi",
    "--query-gpu=index,name,memory.total,memory.used,memory.free,driver_version,compute_cap",
    "--format=csv,noheader,nounits",
)
QUERY_NO_CC = (
    "nvidia-smi",
    "--query-gpu=index,name,memory.total,memory.used,memory.free,driver_version",
    "--format=csv,noheader,nounits",
)
BANNER = "| NVIDIA-SMI 560.94   Driver Version: 560.94   CUDA Version: 12.6 |"
BANNER_NEW = "| NVIDIA-SMI 621.47   KMD Version: 621.47   CUDA UMD Version: 13.5 |"

TWO_GPUS = (
    "0, NVIDIA GeForce RTX 4060, 8188, 1024, 7000, 560.94, 8.9\n"
    "1, NVIDIA GeForce RTX 3090, 24576, 100, 24000, 560.94, 8.6\n"
)


def _env(commands: Commands, system: str = "Linux") -> Environment:
    return make_env(system=system, executables=["nvidia-smi"], commands=commands)


def test_two_gpus_parsed() -> None:
    env = _env({QUERY: ok(TWO_GPUS), ("nvidia-smi",): ok(BANNER)})
    result = probe_nvidia(env)
    assert result.status is ProbeStatus.OK
    info = result.value
    assert info is not None
    assert info.driver_version == "560.94"
    assert info.cuda_version == "12.6"
    assert [g.name for g in info.gpus] == ["NVIDIA GeForce RTX 4060", "NVIDIA GeForce RTX 3090"]
    assert info.gpus[0].memory_total_mib == 8188
    assert info.gpus[0].memory_free_mib == 7000
    assert info.gpus[1].compute_capability == "8.6"


def test_cuda_version_missing_is_not_fatal() -> None:
    env = _env({QUERY: ok(TWO_GPUS), ("nvidia-smi",): fail(1)})
    result = probe_nvidia(env)
    assert result.status is ProbeStatus.OK
    assert result.value is not None
    assert result.value.cuda_version is None


def test_not_available_memory_becomes_none() -> None:
    row = "0, NVIDIA GB10, [N/A], [N/A], [N/A], 580.1, 12.1\n"
    result = probe_nvidia(_env({QUERY: ok(row), ("nvidia-smi",): ok(BANNER)}))
    assert result.status is ProbeStatus.OK
    assert result.value is not None
    assert result.value.gpus[0].memory_total_mib is None


def test_old_driver_without_compute_cap_retries() -> None:
    env = _env(
        {
            QUERY: fail(2, stderr='Field "compute_cap" is not a valid field to query.'),
            QUERY_NO_CC: ok("0, Tesla K80, 11441, 0, 11441, 470.1\n"),
            ("nvidia-smi",): ok(""),
        }
    )
    result = probe_nvidia(env)
    assert result.status is ProbeStatus.OK
    assert result.value is not None
    assert result.value.gpus[0].compute_capability is None
    assert result.value.driver_version == "470.1"


def test_missing_nvidia_smi_is_unavailable() -> None:
    result = probe_nvidia(make_env(system="Linux"))
    assert result.status is ProbeStatus.UNAVAILABLE
    assert result.value is None


def test_macos_is_unsupported() -> None:
    assert probe_nvidia(make_env(system="Darwin")).status is ProbeStatus.UNSUPPORTED


def test_driver_communication_failure_is_failed_not_unavailable() -> None:
    msg = "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver."
    result = probe_nvidia(_env({QUERY: fail(9, stdout=msg)}))
    assert result.status is ProbeStatus.FAILED
    assert "communicate" in (result.reason or "")


def test_version_mismatch_is_failed() -> None:
    msg = "Failed to initialize NVML: Driver/library version mismatch"
    assert probe_nvidia(_env({QUERY: fail(18, stdout=msg)})).status is ProbeStatus.FAILED


def test_no_devices_found_is_unavailable() -> None:
    result = probe_nvidia(_env({QUERY: fail(6, stdout="No devices were found")}))
    assert result.status is ProbeStatus.UNAVAILABLE


def test_timeout_is_failed() -> None:
    assert probe_nvidia(_env({QUERY: TimeoutError("hung")})).status is ProbeStatus.FAILED


def test_exec_error_is_failed() -> None:
    assert probe_nvidia(_env({QUERY: PermissionError("denied")})).status is ProbeStatus.FAILED


def test_garbage_output_is_failed() -> None:
    assert probe_nvidia(_env({QUERY: ok("this is not csv")})).status is ProbeStatus.FAILED


def test_empty_output_is_unavailable() -> None:
    assert probe_nvidia(_env({QUERY: ok("")})).status is ProbeStatus.UNAVAILABLE


def test_windows_fallback_install_path() -> None:
    env = make_env(
        system="Windows",
        executables=[r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"],
        commands={},
    )
    # which("nvidia-smi") fails but the fallback path resolves; the command itself is then
    # unknown to the fake and raises FileNotFoundError -> FAILED (not UNAVAILABLE).
    assert probe_nvidia(env).status is ProbeStatus.FAILED


def test_newer_banner_with_cuda_umd_version() -> None:
    """Regression: driver 621.x prints 'CUDA UMD Version', found on a real RTX 4060 machine."""
    result = probe_nvidia(_env({QUERY: ok(TWO_GPUS), ("nvidia-smi",): ok(BANNER_NEW)}))
    assert result.value is not None
    assert result.value.cuda_version == "13.5"
