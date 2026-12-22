# Changelog

## 0.1.0 (alpha, unreleased)

First public release candidate.

* `discover`: OS, CPU, RAM, NVIDIA GPUs/VRAM, Apple Silicon and runtime detection with
  ok/unavailable/unsupported/failed statuses.
* `plan`: GGUF header parsing, exact weight sizes, KV-cache estimation, memory budgeting, GPU
  offload estimation, context recommendations, llama.cpp compatibility checks. Estimates list
  their assumptions and are always marked unverified.
* `run`: real llama.cpp inference validation (loopback server, tokens/s, GPU offload evidence,
  silent CPU fallback and VRAM over-subscription detection).
* `doctor`: system and log diagnosis with manual suggestions.
* `run` refuses to start with GPU offload when several NVIDIA GPUs are detected (device mapping is
  not verified), never validates on GPU memory growth alone, and re-estimates memory when `--ngl`
  differs from the plan.
* GGUF parser limits: header size, retained text, total array elements; duplicate keys/tensors,
  misaligned and overlapping tensors rejected.
* macOS Apple Silicon: CPU path verified on one machine; Metal unsupported; fit estimate conservative.
* GPU validation verified on Windows 11 + RTX 4060 + llama.cpp b13550 only; see docs/compatibility.md.
