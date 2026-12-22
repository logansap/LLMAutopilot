# Real-machine validation report (v0.1.0 candidate)

All numbers below were measured on **one machine**. Raw rows are kept outside the repository in a
local log folder; sanitized copies are in the review archive.

| Item | Value |
|---|---|
| OS | Windows 11 Pro (build 26300), x86_64 |
| CPU / RAM | AMD Ryzen 5 3500 (6 cores), 15.9 GiB (about 3-5 GiB free during tests) |
| GPU | NVIDIA GeForce RTX 4060, 8 GiB, driver 621.47 (CUDA 13.5); the only GPU |
| llama.cpp | official release b13550, Windows CUDA 13.5 build; zips verified against the SHA-256 digests published by the GitHub release API (transfer integrity only, no independent signature) |
| Models | Qwen3 8B Q4_K_M (36 blocks, 37 offload units) and Qwen2.5-Coder 7B Q4_K_M (28 blocks, 29 units), both already on disk |
| Binaries | stored outside the repository; not part of any distribution |

Error = (estimate - nvidia-smi memory rise) / rise. Positive means the estimate was too high.
"nvidia-smi rise" is global GPU memory before launch vs. after load, so other programs using the
GPU at the same time would distort it.

## A. Calibration set (used to choose the overhead constants - NOT independent)

The fixed GPU overheads (150 MiB context + 200 MiB compute buffer) were tuned on these runs. Their
small error says only that the constants fit this data.

| Model | ctx | layers on GPU | estimate MiB | nvidia-smi rise MiB | error | tokens/s |
|---|---|---|---|---|---|---|
| Qwen2.5-Coder 7B | 4096 | 29/29 | 4742 | 4634 | +2.3 % | 51.2 |
| Qwen2.5-Coder 7B | 18688 | 29/29 | 5540 | 5441 | +1.8 % | 30.6 |
| Qwen2.5-Coder 7B | 32768 (forced; plan said partial) | 29/29 | 5691 | 5994 | -5.1 % | 49.7 |
| Qwen3 8B | 4096 | 37/37 | 5570 | 5369-5457 | +2.1 to +3.7 % | 41.8-45.5 |
| Qwen3 8B | 8192 | 36/37 | 5992 | 5861 | +2.2 % | 35.8 |
| Qwen3 8B | 16384 | 30/37 | 6023 | 5927 | +1.6 % | 16.4 |

## B. Held-out set (run after the constants were fixed; not used for tuning)

Still the same two models, the same GPU and the same llama.cpp build, so this is a check of the
formula on other settings, **not** validation on other hardware, models or builds.

| Model | ctx | KV | layers on GPU | estimate MiB | llama.cpp CUDA buffers MiB | nvidia-smi rise MiB | error | tokens/s |
|---|---|---|---|---|---|---|---|---|
| Qwen3 8B | 2048 | f16 | 37/37 | 5281 | 5030 | 5102 | +3.5 % | 45.3 |
| Qwen3 8B | 12288 | f16 | 33/37 (plan) | 6043 | 5834 | 5654 | +6.9 % | 21.9 |
| Qwen3 8B | 8192 | q8_0 | 37/37 | 5605 | 5360 | 5468 | +2.5 % | 43.8 |
| Qwen3 8B | 4096 | f16 | 20/37 (forced `-ngl 20`) | 3340 | 3103 | 3200 | +4.4 % | 5.5 |
| Qwen3 8B | 4096 | f16 | 0/37 (CPU) | - | 112 | - | - | 1.4 |
| Qwen2.5-Coder 7B | 6000 | f16 | 29/29 | 4854 | 4642 | 4748 | +2.2 % | 51.5 |
| Qwen2.5-Coder 7B | 24576 | f16 | 29/29 | 5862 | 5668 | 5774 | +1.5 % | 51.8 |
| Qwen2.5-Coder 7B | 4096 | q4_0 | 29/29 | 4581 | 4367 | 4478 | +2.3 % | 49.4 |

* Held-out errors: +1.5 % to +6.9 %, all over-estimates. Combined with set A the observed range is
  -5.1 % to +6.9 %. Do not read this as a guarantee: it is 14 runs on one GPU.
* Weights and KV-cache sizes in the estimate equal llama.cpp's reported buffer sizes in every run;
  the error comes from the fixed overheads and from how much of the context compute buffers grow.
* The CPU run (`-ngl 0`) took 1.4 tokens/s because the machine had little free RAM at the time.
* The 20-layer run replaces an earlier statement in this report: with `-ngl 20` generation ran at
  5.5 tokens/s versus 42-46 tokens/s with all 37 layers on the GPU (first measurement of the same
  configuration with the older constants: 4.6 tokens/s; run-to-run noise on a shared machine).
  The earlier text calling this a "4-layer-short" run was wrong and has been removed.
* Quantized KV cache (`q8_0`, `q4_0`) with flash attention was exercised on real hardware for the
  first time in set B. Output quality was not evaluated.

## Behaviour confirmed on real hardware

* Offload evidence: for every GPU run the server log reported `offloaded N/M layers to GPU`
  matching the request. `run` now requires that log evidence to report VALIDATED. GPU memory
  growth is shown as corroboration only and never validates a run by itself.
* Over-subscription: Qwen3 8B at context 40960 with all layers on the GPU makes llama.cpp allocate
  about 10.5 GiB of buffers on an 8 GiB card. Windows silently spilled the excess into system
  memory, the run still produced tokens at 17 tokens/s, and LLMAutopilot reported it as
  **degraded** (`gpu_memory_oversubscribed`). The plan had correctly said the request does not fit.

## Issues found by real testing and fixed

1. llama.cpp b13550 prints `version: 1.2.0-dev (build 13550, ...)`; the Phase 1 regex returned `1`.
2. Default log verbosity omits the offload and buffer lines, so `run` initially reported a false
   "CPU fallback". It now requests `--verbosity 4` when the help text lists it.
3. New builds list devices as `- CUDA0 : ...` instead of `ggml_cuda_init: found N CUDA devices`.
4. New builds enable `--fit` by default; `run` passes `--fit off` when supported so nothing the
   user requested is silently adjusted.
5. Fixed-overhead constants were too high (+13 %); recalibrated (set A). The logits term was removed.
6. VRAM over-subscription was not detected; it is now.
7. Failure output exposed the model path and server location; both are now redacted.

## Independent macOS validation (CPU path only)

Reported by the project owner on physical hardware, for commit `96e4b2a` (this section records
their results; it was not run in the assistant's own session):

| Item | Result |
|---|---|
| Machine | MacBook Pro, Apple M4 Pro, 48 GiB unified memory |
| Test suite | Python 3.11, 3.12, 3.13: 203 passed, 1 optional skipped, each |
| Ruff, format check, strict mypy | passed |
| Wheel build and clean install | passed |
| Apple Silicon detection | accurate |
| CLI | `discover`, `plan`, `run`, `doctor` all exercised successfully |
| Real inference | Qwen3.5-35B-A3B Q4_K_M with Jan's `llama-server` build b9967, `--ngl 0 --force`, context 256: **19.4 tokens/s**, CPU only |

Limits of this evidence: one machine and one model; `--force` was required because the memory-fit
estimate was conservative (see compatibility.md); Metal offload, Metal memory modelling and GPU
validation were not exercised and are unsupported; llama.cpp b9967 was exercised on CPU only.

## Not validated

Linux, WSL, Apple Silicon/Metal (only the macOS CPU path above), AMD/Intel/Vulkan, multiple GPUs (`run` refuses them),
MoE offload modelling (a MoE model ran on CPU on macOS), sliding-window or hybrid architectures, other GPUs, other llama.cpp builds (the
`--fit` and `--verbosity` handling is feature-detected from `--help`, but only b13550 was run),
older llama.cpp versions, split GGUFs. Those code paths are covered by unit tests with fakes only.
