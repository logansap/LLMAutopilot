# LLMAutopilot

Hardware-aware local LLM execution across existing inference engines: detect the hardware,
configure inference automatically, optimize GPU use and recover from failures. **Phase 1 (hardware
discovery) is implemented; everything else is roadmap.** Pre-alpha, not published anywhere.

LLMAutopilot does not replace Ollama, llama.cpp, vLLM, MLX or Xinference. The long-term goal is a thin
layer that discovers the machine, plans a run, launches an existing runtime, *validates that it
really used the hardware you expected*, diagnoses failures and recovers safely.
See [docs/roadmap.md](docs/roadmap.md) and [docs/architecture.md](docs/architecture.md).

## What works today

```powershell
uv run llmautopilot discover          # human-readable
uv run llmautopilot discover --json   # structured, schema-versioned
```

```python
from llmautopilot import discover

report = discover()
if report.nvidia.is_ok:
    for gpu in report.nvidia.value.gpus:
        print(gpu.name, gpu.memory_free_mib, "MiB free")
print(report.runtimes["ollama"].status)  # ok / unavailable / failed
```

Detected: OS (incl. WSL and Windows 11), CPU (name, cores, SIMD flags on Linux), RAM total and
available, NVIDIA GPUs (name, VRAM total/used/free, compute capability, driver, max CUDA the driver
supports), Apple Silicon (chip, unified memory, Rosetta), and the versions of Ollama, llama.cpp,
llama-cpp-python, vLLM, MLX, mlx-lm and Xinference.

### Four outcomes, not two

Every probe returns a status so "no GPU" is never ambiguous:

| status | meaning | example |
|---|---|---|
| `ok` | probe ran, value present | RTX 4060 found |
| `unavailable` | probe ran, thing is absent | no `nvidia-smi`; runtime not installed |
| `unsupported` | probe cannot apply on this platform | Apple Silicon probe on Windows |
| `failed` | thing may exist, probe broke | driver/library mismatch, timeout, unparseable output |

A `failed` NVIDIA probe on a machine with an NVIDIA card is exactly the situation where other tools
silently fall back to CPU. LLMAutopilot reports it as such.

## Safety and privacy

* Read-only. Runs only `nvidia-smi` queries, `sysctl`/`vm_stat` (macOS) and `<runtime> --version`.
* Never installs drivers, changes settings, imports runtimes, or contacts a server.
* No telemetry, no network access of any kind. Output is only printed to your terminal.
* GPU UUIDs and serial numbers are intentionally not collected so reports are safe to paste.
* Zero runtime dependencies (standard library only); no PyTorch, no AI APIs.

## Development

Requires [uv](https://docs.astral.sh/uv/). Python 3.11+.

```powershell
uv sync
uv run pytest
uv run ruff check . ; uv run ruff format --check .
uv run mypy
```

Tests use a fake `Environment` (see `tests/fakes.py`), so any OS/GPU combination can be simulated.

## Known limitations (Phase 1)

* Windows: physical core count and SIMD flags are not probed.
* Python-package runtimes are only seen in the interpreter running LLMAutopilot. A tool-installed
  `llmautopilot` will not see vLLM in another virtualenv.
* AMD (ROCm), Intel and Vulkan GPUs are not detected yet. Apple GPU working-set limits are not read.
* Probes were exercised on real hardware only on Windows 11 + NVIDIA. Linux, macOS, WSL, Apple
  Silicon and multi-GPU paths are covered by mocked tests only.

## License

Apache-2.0. See [LICENSE](LICENSE). Name checks: [docs/research/04-naming.md](docs/research/04-naming.md).
