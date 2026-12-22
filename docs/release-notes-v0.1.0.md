# LLMAutopilot v0.1.0 (alpha)

**First public release. Alpha quality.** LLMAutopilot is a small, zero-dependency Python library
and CLI that plans and validates local GGUF model runs with llama.cpp and explains failures.

## What it does

* `discover`: detects OS, CPU, RAM, NVIDIA GPUs and VRAM, Apple Silicon (detection only) and
  installed runtimes; every probe reports ok / unavailable / unsupported / failed.
* `plan`: reads GGUF headers safely and estimates weights, KV cache, GPU offload and the largest
  context that fits. Always labelled an unverified estimate, with its assumptions and uncertainty.
  Never changes your requested context or KV type; alternatives are listed separately.
* `run`: starts `llama-server` on loopback, generates a few tokens, checks the server log for the
  requested GPU offload, measures tokens/s, **then stops the server** (it is a validation step, not
  persistent serving). Silent CPU fallback and VRAM over-subscription are reported as *degraded*.
* `doctor`: rule-based diagnosis of the machine and of llama.cpp logs. It only suggests manual
  actions; it never changes your system.

## Verified hardware: very limited

Tested against real inference on **one configuration only: Windows 11, one NVIDIA RTX 4060 (8 GiB),
official llama.cpp build b13550 (CUDA 13.5), two ~8B Q4_K_M models.** Estimates were within -5 % to
+7 % of measured GPU memory over 14 runs on that setup (6 of them used for calibration).

**macOS (Apple Silicon), CPU only:** independently tested on a MacBook Pro M4 Pro (48 GiB): test suite on Python 3.11-3.13, packaging, all four commands and real CPU inference (Qwen3.5-35B-A3B Q4_K_M, llama-server b9967, `-ngl 0`, 19.4 tokens/s). It needed `--force`: the memory-fit estimate is conservative there (known limitation). **Metal/GPU is not supported.**

**Not verified on real hardware:** Linux, Metal/GPU on macOS, WSL, AMD/Intel GPUs,
multiple GPUs (`run` refuses them), other GPUs, other llama.cpp builds, MoE, sliding-window and
hybrid architectures, split GGUFs (rejected). These paths have unit tests with fakes only.

## Known limitations

See [docs/compatibility.md](compatibility.md) and [docs/validation-report.md](validation-report.md).
Estimates are heuristics, roughly +-10 % at best, and not a promise that a model will run.
The macOS memory-fit estimate is conservative and may require `--force` (investigation deferred). Remote CI covers Linux, Windows and macOS with mocks but cannot exercise GPUs.

## Install

From source today (`uv sync`); `pip install llmautopilot` once it is published. Python 3.11+.
Licensed under Apache-2.0. No telemetry; no network access beyond loopback.
