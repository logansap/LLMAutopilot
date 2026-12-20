# Compatibility and limitations

| Area | Status |
|---|---|
| Windows 11 + NVIDIA GPU + llama.cpp b13550 (CUDA 13.5) | **Verified** on one RTX 4060 (see validation-report.md) |
| Linux + NVIDIA | Unit-tested with mocks only; not run on real hardware |
| macOS / Apple Silicon | `discover` detects it (mocked tests). `plan`/`run` do not model Metal: plans report CPU/host numbers only and say so |
| AMD, Intel, Vulkan, ROCm, SYCL | Not supported; `plan` treats the machine as having no usable GPU |
| Multi-GPU | Only one GPU (chosen with `--gpu`) is modelled |
| Python | 3.11, 3.13 tested locally; 3.12 expected; CI matrix (not yet run remotely) covers 3.11-3.13 on Linux, Windows, macOS |
| llama.cpp | Any build providing `llama-server`. Flags `--fit` and `--verbosity` are used only if `--help` lists them. Only b13550 was run |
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
  calibrated on two models, one GPU and one build. Expect a few percent of error at best.
* Free VRAM is read at plan time; other programs can change it. A 10 % margin of free memory is
  kept by default (`--margin`).
* A plan is never a promise. Only `run` produces evidence, and only for that machine, model,
  settings and moment.

## Diagnosis

`doctor` matches known log signatures (CUDA OOM, unknown architecture, corrupt file, driver too
old, unsupported GPU architecture, port in use, CPU-only build). They are written from llama.cpp's
public messages and a few real logs, not from every release; unknown failures are shown as raw
(redacted) log tails without a diagnosis.

## Platform notes

* Windows can silently use system memory when VRAM is full. `run` detects this by comparing
  llama.cpp buffer sizes with GPU memory growth, but only while nvidia-smi is available.
* Memory growth can be polluted by other programs using the GPU at the same moment.
