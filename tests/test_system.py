from __future__ import annotations

from dataclasses import replace

from llmautopilot.models import ProbeStatus
from llmautopilot.probes.apple import probe_apple_silicon
from llmautopilot.probes.system import probe_cpu, probe_memory, probe_os
from tests.fakes import fail, make_env, ok

CPUINFO_X86 = """\
processor\t: 0
model name\t: AMD Ryzen 5 3500 6-Core Processor
physical id\t: 0
core id\t\t: 0
flags\t\t: fpu sse4_2 avx avx2 fma f16c bmi1 avx512f

processor\t: 1
model name\t: AMD Ryzen 5 3500 6-Core Processor
physical id\t: 0
core id\t\t: 0
flags\t\t: fpu sse4_2 avx avx2 fma f16c bmi1 avx512f

processor\t: 2
model name\t: AMD Ryzen 5 3500 6-Core Processor
physical id\t: 0
core id\t\t: 1
flags\t\t: fpu sse4_2 avx avx2 fma f16c bmi1 avx512f
"""

CPUINFO_ARM = (
    "processor\t: 0\nFeatures\t: fp asimd evtstrm asimddp i8mm\nModel\t\t: Raspberry Pi 5\n"
)

MEMINFO = "MemTotal:       16384000 kB\nMemFree:         1000000 kB\nMemAvailable:    8192000 kB\n"

VM_STAT = """\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               1000.
Pages inactive:                           2000.
Pages speculative:                         500.
"""


def test_os_normalizes_arch_and_detects_wsl() -> None:
    env = make_env(system="Linux", machine="aarch64", release="5.15.0-microsoft-standard-WSL2")
    info = probe_os(env).value
    assert info is not None
    assert info.machine == "arm64"
    assert info.is_wsl is True
    plain = probe_os(make_env(system="Windows", machine="AMD64")).value
    assert plain is not None
    assert plain.machine == "x86_64"
    assert plain.is_wsl is False


def test_windows_11_detected_from_build_number() -> None:
    win11 = make_env(system="Windows", release="10")
    win11 = replace(win11, version="10.0.26300")
    win10 = replace(make_env(system="Windows", release="10"), version="10.0.19045")
    assert probe_os(win11).value is not None
    assert probe_os(win11).value.release == "11"  # type: ignore[union-attr]
    assert probe_os(win10).value.release == "10"  # type: ignore[union-attr]


def test_cpu_linux_x86() -> None:
    env = make_env(files={"/proc/cpuinfo": CPUINFO_X86}, cpu_count=3)
    result = probe_cpu(env)
    assert result.status is ProbeStatus.OK
    cpu = result.value
    assert cpu is not None
    assert cpu.name == "AMD Ryzen 5 3500 6-Core Processor"
    assert cpu.logical_cores == 3
    assert cpu.physical_cores == 2
    assert cpu.features == ("sse4_2", "avx", "avx2", "fma", "f16c", "avx512f")


def test_cpu_linux_arm_uses_model_and_features() -> None:
    env = make_env(machine="aarch64", files={"/proc/cpuinfo": CPUINFO_ARM})
    cpu = probe_cpu(env).value
    assert cpu is not None
    assert cpu.name == "Raspberry Pi 5"
    assert cpu.architecture == "arm64"
    assert cpu.features == ("asimd", "i8mm", "asimddp")
    assert cpu.physical_cores is None


def test_cpu_linux_missing_proc_is_failed() -> None:
    result = probe_cpu(make_env())
    assert result.status is ProbeStatus.FAILED
    assert result.value is None


def test_cpu_windows() -> None:
    result = probe_cpu(make_env(system="Windows", machine="AMD64", cpu_count=12))
    assert result.status is ProbeStatus.OK
    assert result.value is not None
    assert result.value.name == "Fake CPU @ 3.0GHz"
    assert result.value.logical_cores == 12


def test_cpu_windows_registry_failure() -> None:
    env = make_env(system="Windows", windows_cpu_name=OSError("denied"))
    assert probe_cpu(env).status is ProbeStatus.FAILED


def test_cpu_macos() -> None:
    env = make_env(
        system="Darwin",
        machine="arm64",
        executables=["sysctl"],
        commands={
            ("sysctl", "-n", "machdep.cpu.brand_string"): ok("Apple M2 Pro\n"),
            ("sysctl", "-n", "hw.physicalcpu"): ok("10\n"),
            ("sysctl", "-n", "hw.logicalcpu"): ok("10\n"),
        },
    )
    cpu = probe_cpu(env).value
    assert cpu is not None
    assert (cpu.name, cpu.physical_cores, cpu.logical_cores) == ("Apple M2 Pro", 10, 10)


def test_cpu_unknown_os_is_unsupported() -> None:
    assert probe_cpu(make_env(system="FreeBSD")).status is ProbeStatus.UNSUPPORTED


def test_memory_linux() -> None:
    env = make_env(files={"/proc/meminfo": MEMINFO})
    mem = probe_memory(env).value
    assert mem is not None
    assert mem.total_bytes == 16384000 * 1024
    assert mem.available_bytes == 8192000 * 1024


def test_memory_linux_without_memavailable() -> None:
    env = make_env(files={"/proc/meminfo": "MemTotal: 1000 kB\n"})
    result = probe_memory(env)
    assert result.status is ProbeStatus.OK
    assert result.value is not None
    assert result.value.available_bytes is None
    assert result.reason is not None


def test_memory_linux_garbage_is_failed() -> None:
    assert probe_memory(make_env(files={"/proc/meminfo": "nonsense"})).status is ProbeStatus.FAILED


def test_memory_windows() -> None:
    env = make_env(system="Windows", windows_memory=(32 * 1024**3, 20 * 1024**3))
    mem = probe_memory(env).value
    assert mem is not None
    assert (mem.total_bytes, mem.available_bytes) == (32 * 1024**3, 20 * 1024**3)


def test_memory_windows_failure() -> None:
    env = make_env(system="Windows", windows_memory=OSError("boom"))
    assert probe_memory(env).status is ProbeStatus.FAILED


def test_memory_macos_available_from_vm_stat() -> None:
    env = make_env(
        system="Darwin",
        machine="arm64",
        executables=["sysctl", "vm_stat"],
        commands={
            ("sysctl", "-n", "hw.memsize"): ok("17179869184\n"),
            ("vm_stat",): ok(VM_STAT),
        },
    )
    mem = probe_memory(env).value
    assert mem is not None
    assert mem.total_bytes == 17179869184
    assert mem.available_bytes == (1000 + 2000 + 500) * 16384


def test_memory_macos_vm_stat_missing_keeps_total() -> None:
    env = make_env(
        system="Darwin",
        executables=["sysctl"],
        commands={("sysctl", "-n", "hw.memsize"): ok("8589934592\n")},
    )
    mem = probe_memory(env).value
    assert mem is not None
    assert mem.available_bytes is None


def test_apple_unsupported_off_macos() -> None:
    for system in ("Windows", "Linux"):
        assert probe_apple_silicon(make_env(system=system)).status is ProbeStatus.UNSUPPORTED


def test_apple_silicon_native() -> None:
    env = make_env(
        system="Darwin",
        machine="arm64",
        executables=["sysctl"],
        commands={
            ("sysctl", "-n", "machdep.cpu.brand_string"): ok("Apple M3 Max\n"),
            ("sysctl", "-n", "hw.memsize"): ok("68719476736\n"),
        },
    )
    result = probe_apple_silicon(env)
    assert result.status is ProbeStatus.OK
    assert result.value is not None
    assert result.value.chip == "Apple M3 Max"
    assert result.value.unified_memory_bytes == 64 * 1024**3
    assert result.value.translated_by_rosetta is False


def test_apple_intel_mac_is_unavailable() -> None:
    env = make_env(
        system="Darwin",
        machine="x86_64",
        executables=["sysctl"],
        commands={("sysctl", "-n", "sysctl.proc_translated"): ok("0\n")},
    )
    assert probe_apple_silicon(env).status is ProbeStatus.UNAVAILABLE


def test_apple_silicon_under_rosetta_is_flagged() -> None:
    env = make_env(
        system="Darwin",
        machine="x86_64",
        executables=["sysctl"],
        commands={
            ("sysctl", "-n", "sysctl.proc_translated"): ok("1\n"),
            ("sysctl", "-n", "machdep.cpu.brand_string"): ok("Apple M1\n"),
            ("sysctl", "-n", "hw.memsize"): ok("8589934592\n"),
        },
    )
    result = probe_apple_silicon(env)
    assert result.status is ProbeStatus.OK
    assert result.value is not None
    assert result.value.translated_by_rosetta is True
    assert result.reason is not None


def test_apple_sysctl_failure_is_failed() -> None:
    env = make_env(
        system="Darwin",
        machine="arm64",
        executables=["sysctl"],
        commands={("sysctl", "-n", "machdep.cpu.brand_string"): fail(1)},
    )
    assert probe_apple_silicon(env).status is ProbeStatus.FAILED
