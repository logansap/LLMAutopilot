# Landscape (researched 2026-12-20)

**Method and honesty note.** Findings come from web search results and GitHub/PyPI API metadata.
I did not read full issue threads or source code for every project, so claims about project
internals are marked *(background knowledge, verify)* where they are not backed by something I saw.

| Project | What it is | Relevance to LLMAutopilot |
|---|---|---|
| **llmfit** ([AlexsJones/llmfit](https://github.com/AlexsJones/llmfit), Rust, MIT, ~41.7k stars, pushed 2026-12-20; also on PyPI as `llmfit` 1.1.26) | Terminal tool that inspects CPU/RAM/GPU/VRAM and recommends which models and quantizations fit; TUI plus `recommend --json`; a "plan" mode that estimates hardware needed for a model; estimates speed from memory bandwidth | Closest neighbour and the main thing to differentiate from. It answers *"what should fit?"* from a model database and formulas. Per its own descriptions it **estimates rather than runs models**. |
| **Ollama** | Local model manager/server over a llama.cpp-derived engine; auto-detects GPUs and silently splits layers between GPU and CPU | The runtime most users actually use; its GPU discovery failures are the biggest source of "silent CPU" reports (see issue analysis). Exposes `ollama ps` for the CPU/GPU split. |
| **llama.cpp** | C/C++ engine, backends for CUDA, Metal, Vulkan, ROCm, CPU; `-ngl` controls offloaded layers | Offload count is printed in the startup log; backend choice is decided at *build* time, so a CPU-only binary accepts GPU flags without error. |
| **llama-cpp-python** | Python bindings that compile llama.cpp at install time | Default wheels can be CPU-only; `n_gpu_layers` is accepted and ignored. |
| **MLX / mlx-lm** | Apple's array framework and LLM tooling for Apple Silicon unified memory | Memory is wired/shared with the OS; limits are set via `mx.set_wired_limit`/memory limit; the failure mode is a machine-level crash, not a clean OOM. |
| **vLLM** | High-throughput GPU serving engine | Pre-allocates a fraction (`--gpu-memory-utilization`) of GPU memory at startup and fails if free memory is lower; memory needs shift between versions. |
| **Xinference** | Model serving platform that selects among engines (vLLM, llama.cpp, transformers, ...) | Already does engine selection; since v0.11.0 launch needs an explicit `model_engine`; its docs list driver/PyTorch/vLLM version incompatibilities as common launch failures. |

## Observations

1. **Fit tools predict; runtimes fail at launch time.** Nobody sits between "this should fit"
   and "it is running correctly on the hardware I intended".
2. **Every runtime has its own diagnostic idiom** (log lines, `ollama ps`, offload counts).
   There is no shared, machine-readable statement of "what hardware did this run actually use?"
3. **Detection is duplicated everywhere** and each copy fails differently (see issue analysis).
4. Xinference is the only one here that makes engine-choice decisions, but inside its own platform.
