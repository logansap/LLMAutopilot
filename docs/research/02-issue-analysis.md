# Issue analysis

Metadata (title, state, date) was verified through the GitHub API on 2026-12-20. Causes below
are those stated in the issue titles and in search-result summaries of the threads; **I did not
read every thread in full**, so treat root causes as reported, not independently confirmed.

## A. Silent CPU fallback / wrong device

| Issue | Pattern |
|---|---|
| [ollama/ollama#11849](https://github.com/ollama/ollama/issues/11849) "NVIDIA GPU (RTX 5080) falls back to CPU when AMD iGPU is present, while RTX 4060 with Intel iGPU works" (closed) | A second, irrelevant GPU in the machine changes discovery outcome. |
| [ollama/ollama#4008](https://github.com/ollama/ollama/issues/4008) "Compute Capability Misidentification with PhysX cudart library" (closed, 24 comments) | A stray library on `PATH` makes a working GPU look unsupported. |
| [ollama/ollama#4563](https://github.com/ollama/ollama/issues/4563) "Nvidia 555 driver does not work with Ollama" (closed) | A driver upgrade silently demotes to CPU. |
| [abetlen/llama-cpp-python#2079](https://github.com/abetlen/llama-cpp-python/issues/2079) "CUDA wheel installs, but GPU is never used on Windows 11 ... torch finds GPU" (open) | Everything "looks installed"; every layer runs on CPU; no error. |
| [ggml-org/llama.cpp#22561](https://github.com/ggml-org/llama.cpp/issues/22561) "server-cuda13 Docker image fails to run on supported GPU" (closed) | Image/driver CUDA mismatch; reported symptom is CPU execution. |
| [ggml-org/llama.cpp#10560](https://github.com/ggml-org/llama.cpp/issues/10560) "KV cache loads only into CPU RAM" (closed) | Part of the model state quietly lives on the wrong device. |

**Shared shape:** the machine has a GPU, the user asked for it, the tool "succeeded", and
performance is 10-50x worse. The signal exists (log line, `ollama ps`) but only if you know to look.

## B. Memory exhaustion

| Issue | Pattern |
|---|---|
| [vllm-project/vllm#20305](https://github.com/vllm-project/vllm/issues/20305) "Free Memory on device on startup is less than desired GPU memory utilization" (closed) | Requested budget > free memory because something else holds VRAM. The error is accurate but arrives only after a slow startup. |
| [vllm-project/vllm#15617](https://github.com/vllm-project/vllm/issues/15617) "Upgrading from 0.7.3 to 0.8.2, required GPU memory significantly increases" (closed) | Same config, new version, now OOM. Compatibility is a *version x hardware x config* matrix. |
| [ml-explore/mlx-lm#883](https://github.com/ml-explore/mlx-lm/issues/883) "mlx_lm.server causes macOS kernel panic (IOGPUMemory crash) due to unbounded memory growth" (closed) | On unified memory the failure is not an OOM exception but a machine crash. |
| [ml-explore/mlx#3346](https://github.com/ml-explore/mlx/issues/3346) "Kernel panic ... IOGPUMemory.cpp on macOS 26.4 M3 Ultra" (closed) | Reporter attributes it to the OS driver; shows OS-version sensitivity. |

**Shared shape:** "does it fit" depends on *current free* memory, other processes, context
length, KV cache, runtime version and OS version, not just model size versus total VRAM.

## C. Runtime/version incompatibility

* Xinference docs ([troubleshooting](https://inference.readthedocs.io/en/latest/getting_started/troubleshooting.html)): a driver too old for the installed PyTorch; vLLM below 0.12.0 segfaults after upgrading Xinference alone because of binary incompatibility with PyTorch 2.9; a required new `model_engine` parameter since v0.11.0.
* [xorbitsai/inference#1515](https://github.com/xorbitsai/inference/issues/1515) model fails to launch on a new release in Docker (closed).

**Shared shape:** crashes at import/launch with errors that describe the symptom (segfault,
symbol error) rather than the cause (version pair is incompatible).

## Takeaways used to shape Phase 1

* "GPU exists" and "GPU is usable" are different facts; probe results need a **failed** state
  separate from **unavailable** (done).
* Report *free* memory, not only total (done for NVIDIA and RAM).
* Record driver version and the max CUDA the driver supports so later phases can match builds (done).
* Capture runtime versions as data, since many failures are version-pair problems (done).
