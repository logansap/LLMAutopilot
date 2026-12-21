# Compatibility and limitations

| Area | Status |
|---|---|
| Windows 11 + NVIDIA GPU + llama.cpp b13550 (CUDA 13.5) | **Verified** on one RTX 4060 (see validation-report.md) |
| Linux + NVIDIA | Unit-tested with mocks only; not run on real hardware |
| macOS / Apple Silicon | `discover` detects it (mocked tests). `plan`/`run` do not model Metal: plans report CPU/host numbers only and say so |
| AMD, Intel, Vulkan, ROCm, SYCL | Not supported; `plan` treats the machine as having no usable GPU |
| Multi-GPU | `plan` models one GPU (`--gpu`) and warns. `run` **refuses** to start with `-ngl > 0` when several NVIDIA GPUs are detected, because the mapping between nvidia-smi and llama.cpp device indices is not verified; if llama.cpp reports several CUDA devices the run is never *validated* |
| Python | 3.11, 3.13 tested locally; 3.12 expected; CI matrix (not yet run remotely) covers 3.11-3.13 on Linux, Windows, macOS |
| llama.cpp | **Only build b13550 (Windows, CUDA 13.5) was run.** Other builds are untested: the parsed log wording and flags can differ. `--fit` and `--verbosity` are used only if `--help` lists them; if the offload line is missing from the log, `run` reports *degraded* (unverifiable), never *validated* |
| Ollama / vLLM / MLX | `discover` detects them. No planning, running or diagnosis |

## Model support

* GGUF v2/v3, single file. Split GGUFs (`*-00001-of-0000N.gguf`) and multimodal projector files
  are rejected with a clear message.
* KV estimates are exact for plain attention architectures. For sliding-window, hybrid/SSM and MLA
  architectures they are upper bounds and flagged.
* MoE: weights are exact; expert offload options (`--cpu-moe`, `--n-cpu-moe`) are not modelled.
* Speculative decoding, LoRA, multiple parallel slots and non-default batch sizes are not modelled.
  `run` uses one request, llama.cpp's default slots.

## Estimates

* Weights and KV cache are computed from file metadata. Fixed GPU/host overheads are heuristics
  calibrated on two models, one GPU and one build. Observed error was -5 % to +7 % in 14 runs on
  that one setup, 6 of which were used for calibration. Treat estimates as +-10 % at best; nothing
  is known elsewhere.
* When `run -ngl N` differs from the plan, the memory estimate and fit verdict are recomputed for
  N layers (same context, KV type and budget). The recomputed estimate has the same uncertainty.
* Free VRAM is read at plan time; other programs can change it. A 10 % margin of free memory is
  kept by default (`--margin`).
* A plan is never a promise. Only `run` produces evidence, and only for that machine, model,
  settings and moment.

## Validation semantics

`run` reports VALIDATED only when the model loaded, a completion returned 1..max_tokens tokens,
and the server's **own log** reports the requested number of offloaded layers with CUDA buffer
sizes. GPU memory growth from nvidia-smi is global (other programs affect it) and is used only as
corroboration and to detect VRAM over-subscription. Missing or inconsistent evidence gives
*degraded*.

## Diagnosis

`doctor` matches known log signatures (CUDA OOM, unknown architecture, corrupt file, driver too
old, unsupported GPU architecture, port in use, CPU-only build). They are written from llama.cpp's
public messages and a few real logs, not from every release; unknown failures are shown as raw
(redacted) log tails without a diagnosis.

## Platform notes

* Windows can silently use system memory when VRAM is full. `run` detects this by comparing
  llama.cpp buffer sizes with GPU memory growth, but only while nvidia-smi is available.
* Memory growth can be polluted by other programs using the GPU at the same moment.
