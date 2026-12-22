# LLMAutopilot

**Know whether a local GGUF model will fit your machine, then prove it actually ran on the hardware
you expected.** LLMAutopilot is a small Python library and CLI for [llama.cpp](https://github.com/ggml-org/llama.cpp):
it detects your hardware, estimates memory and GPU offload, starts `llama-server` to validate real
inference, and diagnoses failures such as a silent fall-back to the CPU.

* Zero runtime dependencies. No PyTorch, no AI APIs, no telemetry, no network access beyond
  `127.0.0.1`.
* Read-only by default. It never installs drivers or software and never changes system settings.
  `run` starts `llama-server` only for the length of one validation request and then stops it.
* Honest about uncertainty: a plan is labelled an *unverified estimate* until `run` has loaded the
  model and generated tokens.

> **Status: 0.1.0 (alpha).** GPU planning and validation are verified end to end on **one
> configuration only**: Windows 11, NVIDIA RTX 4060, llama.cpp b13550 CUDA 13.5. On macOS
> (Apple Silicon, independently tested by the project owner) the tests, packaging, all four
> commands and **CPU-only** inference passed; Metal/GPU planning and validation are **not
> supported**. Linux has only passed CI with mocks, with no real-hardware run. Read
> [Compatibility](docs/compatibility.md) before relying on it elsewhere.

## Install

Not on PyPI yet. From a source checkout (Python 3.11+):

```powershell
uv sync
uv run llmautopilot --help
```

You also need a llama.cpp `llama-server`, installed by you
(see [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases)). LLMAutopilot finds it on
`PATH` or via `--llama-server`. It never downloads it for you. **Only build b13550 (Windows, CUDA
13.5) has been run**; other builds may work but are untested, and log wording that LLMAutopilot
parses can differ.

## Four commands

```powershell
uv run llmautopilot discover                        # what hardware and runtimes are here?
uv run llmautopilot plan --model model.gguf --ctx 8192   # what do we estimate?
uv run llmautopilot run  --model model.gguf --ctx 8192   # load it, generate tokens, verify GPU use
uv run llmautopilot doctor --model model.gguf       # what is wrong with this setup?
```

Every command accepts `--json`. Exit codes: `0` ok, `1` failed or degraded run / doctor errors,
`2` bad input, `3` `run` refused because the plan says the model does not fit.

### `plan` (real output, trimmed)

```text
Model     Qwen3 8B (qwen3, 8B)
          8.19 B params, Q4_K_M, 4,983 MiB file, 36 layers, trained context 40960
Request   context 8192, KV cache f16
Budget    GPU 0 NVIDIA GeForce RTX 4060: 6,786 MiB free, 6,107 MiB usable
Estimate  estimated to fit with partial GPU offload
          GPU layers 36/37; GPU ~5,992 MiB (weights 4,522 MiB, KV 1,120 MiB, fixed 350 MiB)
Context   max fully on GPU ~7680, max in any placement ~40960, trained 40960
Suggested llama.cpp args (not applied): -c 8192 -ngl 36
Alternatives (nothing was changed; each is your choice)
  - context 7680 with f16 KV cache: all layers estimated to fit on the GPU, -ngl 37 ...
  - KV cache type q8_0: all layers estimated to fit on the GPU, -ngl 37 ...
!! UNVERIFIED ESTIMATE. ... only starting it can show that.
```

The plan never changes what you asked for. If your context or KV type does not fit, it says so and
lists *alternatives* with their trade-offs; you choose.

### `run` (real output, same machine)

```text
Result    VALIDATED (stage: done)
          model loaded and generated 48 tokens; 37 layers offloaded to GPU (log, 5320 MiB of CUDA buffers)
Speed     48 tokens generated, 46.2 tokens/s, started in 3.6s
Evidence  GPU layers offloaded (log): 37/37; CUDA devices: 1
          GPU memory (nvidia-smi) rose by 5423 MiB; plan estimated ~5569 MiB
```

Starts `llama-server` on `127.0.0.1` with a random port and API key, waits for the model to load,
generates a few tokens and stops the server. It reports `validated`, `degraded` or `failed`. `run` refuses to start on machines with more than
one NVIDIA GPU (device mapping is not verified in v0.1.0; `-ngl 0` is still allowed).

* `validated`: tokens were generated and GPU use matched what was requested.
* `degraded`: tokens were generated but the GPU was not used as requested (silent CPU fall-back,
  fewer layers offloaded than asked, or GPU buffers larger than VRAM spilling into system memory).
* `failed`: the model did not load or did not generate; the log tail and a diagnosis are included.

It evidences GPU use two ways: llama.cpp's own offload log lines and the growth of GPU memory
reported by `nvidia-smi`. It refuses to start when the plan says the model does not fit (use
`--force` to try anyway).

**`run` is a validation tool, not a server.** In v0.1.0 it loads the model, sends one short
completion request, reports what happened, and then **stops the server it started**. Nothing keeps
running afterwards, there is no persistent or shared serving, and the random port and API key are
discarded. To actually use a model, start `llama-server` yourself with the settings the plan and
the validated run suggest (for example `-c 8192 -ngl 36`). Starting a long-lived server is not a
feature of this release.

### `doctor`

Rule-based diagnosis of the machine (missing or broken NVIDIA driver, no llama.cpp, VRAM held by
other programs, low RAM), of a model file, and of a llama.cpp log (`--log server.log`: CUDA
out-of-memory, unknown architecture, corrupt file, driver too old, CPU-only build...). Findings
always include a *manual* suggestion; LLMAutopilot executes none of them.

## Python API

```python
from llmautopilot import discover, plan_model, run_validation

hardware = discover()  # typed, every probe is ok/unavailable/unsupported/failed
plan = plan_model("model.gguf", n_ctx=8192, hardware=hardware)
print(plan.estimated_fit, plan.placement.n_gpu_layers, plan.verified)  # verified is always False

result = run_validation("model.gguf", plan, server_command=["llama-server"])
print(result.status, result.tokens_per_second, result.gpu_evidence)
```

See [examples/](examples/).

## What was measured

Everything below is from one RTX 4060 with two ~8B Q4_K_M models and llama.cpp b13550.

* Weight and KV-cache sizes in the plan equal llama.cpp's own log, to the MiB.
* The plan's GPU total was within -5 % to +7 % of the memory growth seen in `nvidia-smi`. Of the 14
  runs, 6 were used to tune the fixed overheads (**calibration, not independent**); the other 8
  were run afterwards (**held-out**, but the same models, GPU and build) and were all 1.5 % to
  6.9 % *over* the measurement.
* Treat estimates as roughly +-10 % at best, and keep the default 10 % margin. Nothing is known
  for other GPUs, drivers, llama.cpp builds, quantizations or architectures.

Full tables and caveats: [docs/validation-report.md](docs/validation-report.md).

## Safety and privacy

* GGUF files are treated as hostile input (bounded reads, no allocation from untrusted counts,
  truncated or inconsistent files are rejected with a clear error). See [SECURITY.md](SECURITY.md).
* The server it launches listens on loopback only, with a per-run random API key and an argv list
  (no shell). Only the process it started is ever stopped.
* GPU UUIDs and serial numbers are not collected; failure output replaces your home folder, the
  model path and the API key.
* No telemetry. Nothing is sent anywhere.

## Limitations (summary)

NVIDIA GPUs and llama.cpp only; single-GPU machines only for `run` (plans warn for several GPUs); Apple Silicon, AMD, Intel and Vulkan are not
planned or validated; split (multi-file) GGUFs and vision projectors are rejected; MoE expert
offload, sliding-window and hybrid architectures are upper-bound estimates; Windows is the only
OS exercised against real hardware. Details: [docs/compatibility.md](docs/compatibility.md).

## How it relates to other tools

llama.cpp itself now has `--fit`, `llama-fit-params` and `-ngl auto`; `llmfit` recommends models
from a database; `gguf-parser` estimates GGUF memory. LLMAutopilot's niche is the combination of
a transparent, assumption-listing plan with **post-launch verification and diagnosis**. See
[docs/research/03-differentiation.md](docs/research/03-differentiation.md).

## Development

```powershell
uv sync
uv run pytest
uv run ruff check . ; uv run ruff format --check .
uv run mypy
uv build
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/releasing.md](docs/releasing.md).
Licensed under Apache-2.0.
