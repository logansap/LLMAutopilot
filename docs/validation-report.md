# Real-machine validation report (v0.1.0 candidate)

Everything below was measured on one machine on 2026-12-20. Raw rows are kept outside the repo, in a local log folder

| Item | Value |
|---|---|
| OS | Windows 11 Pro (build 26300), x86_64 |
| CPU / RAM | AMD Ryzen 5 3500 (6 cores), 15.9 GiB (about 3-5 GiB free during tests) |
| GPU | NVIDIA GeForce RTX 4060, 8 GiB, driver 621.47 (CUDA 13.5) |
| llama.cpp | official release b13550, Windows CUDA 13.5 build; zips verified against the SHA-256 digests published by the GitHub release API (transfer integrity only, no independent signature) |
| Models | Qwen3 8B Q4_K_M (36 layers), Qwen2.5-Coder 7B Q4_K_M (28 layers), both already on disk |
| Binaries | stored outside the repository; not part of any distribution |

## Predicted vs. actual GPU memory

"Estimate" = `plan` GPU total with the shipped constants. "Actual" = rise in `nvidia-smi`
memory.used between before launch and after load/inference. Positive error = estimate too high.

| Model | ctx | layers on GPU | estimate MiB | llama.cpp GPU buffers MiB | nvidia-smi rise MiB | error vs rise | tokens/s |
|---|---|---|---|---|---|---|---|
| Qwen2.5-Coder 7B | 4096 | 29/29 | 4742 | 4528 | 4634 | +2.3 % | 51.2 |
| Qwen2.5-Coder 7B | 18688 | 29/29 | 5540 | 5341 | 5441 | +1.8 % | 30.6 |
| Qwen2.5-Coder 7B | 32768 (forced, plan said partial) | 29/29 | 5691 | 6125 | 5994 | -5.1 % | 49.7 |
| Qwen3 8B | 4096 | 37/37 | 5570 | 5320 | 5369-5457 | +2.1 to +3.7 % | 41.8-45.5 |
| Qwen3 8B | 8192 | 36/37 (plan) | 5992 | 5758 | 5861 | +2.2 % | 35.8 |
| Qwen3 8B | 16384 | 30/37 (plan) | 6023 | 5825 | 5927 | +1.6 % | 16.4 |
| Qwen3 8B | 40960 (forced) | 37/37 | 5808 | 10540 | 6073 | see below | 16.9 |
| Qwen2.5-Coder 7B | 4096 | 0 (CPU) | - | 193 | - | - | 4.1 |

Notes:

* Weights and KV-cache sizes in the estimate equal llama.cpp's reported buffer sizes to the MiB in
  every run. The error comes from the fixed overheads (CUDA context, compute buffer).
* The fixed overheads were calibrated on these runs (the first batch used larger constants and
  over-estimated by 13-14 %; this table is the shipped model). The same data fits them, so these are
  **not** independent test results; treat the +-5 % as optimistic for other models and GPUs.
* Qwen3 8B at 40960 context with all layers requested: llama.cpp allocated 10.5 GiB of GPU buffers
  on an 8 GiB card. Windows silently spilled the excess into system memory, the run still produced
  tokens, and speed fell to 17 tokens/s. LLMAutopilot reports this as **degraded**
  (`gpu_memory_oversubscribed`) instead of "validated". The plan correctly said the request did not
  fit.
* A 4-layer-short offload (20 of 37 layers) ran at 4.6 tokens/s versus 41-45 fully offloaded:
  partial offload is expensive on this hardware.

## GPU offload verification

For every GPU run the log reported `offloaded N/M layers to GPU` matching the request, and
nvidia-smi memory rose accordingly (`gpu_evidence: both`). The CPU run (`-ngl 0`) correctly showed
no GPU use.

## Issues found by real testing and fixed

1. llama.cpp b13550 prints `version: 1.2.0-dev (build 13550, ...)`; the Phase 1 regex returned `1`.
2. Default log verbosity omits the offload and buffer lines, so `run` initially reported a false
   "CPU fallback". It now requests `--verbosity 4` when supported and treats nvidia-smi memory
   growth as independent evidence.
3. New builds list devices as `- CUDA0 : ...` instead of `ggml_cuda_init: found N CUDA devices`.
4. New builds enable `--fit` by default; `run` passes `--fit off` (when supported) so nothing the
   user requested is silently adjusted.
5. Fixed-overhead constants were too high (+13 %); recalibrated. The logits term was removed (it
   is part of the output buffer, not GPU compute).
6. VRAM over-subscription was not detected; it is now.
7. Failure output exposed the model path and the server location; both are now redacted.

## Not validated

Linux, macOS, WSL, Apple Silicon/Metal, AMD/Intel/Vulkan, multiple GPUs, MoE models, sliding-window
or hybrid architectures, quantized KV cache on real hardware, other llama.cpp builds, older
llama.cpp versions (the `--fit`/`--verbosity` handling is feature-detected, but only b13550 was
run), split GGUFs. Those code paths are covered by unit tests with fakes only.
