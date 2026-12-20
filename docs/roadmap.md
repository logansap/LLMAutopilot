# Roadmap

Target: public v0.1.0 (discover, plan, run, doctor with llama.cpp). Phases 6+ are intent only.

| Phase | Goal | Exit criteria | Status |
|---|---|---|---|
| 0 | Research, naming, architecture | docs in `docs/`, name decision | Done (name: LLMAutopilot) |
| 1 | Hardware discovery | typed Python API, JSON CLI, mocked tests, lint, types, CI file | Done locally; CI not yet run remotely |
| 2 | Model/plan layer | `plan(report, model)` returns fit verdict with live headroom (free VRAM/RAM, context, KV cache); explains why; interoperates with llmfit-style estimates | Done: `plan` for local GGUF + llama.cpp; estimates +-5 % on one machine |
| 3 | llama.cpp runtime adapter | `run` launches llama-server on loopback, parses log, measures tokens/s | Done: Windows/NVIDIA verified |
| 4 | Launch and validate | canary prompt; offload verification; silent CPU fallback and VRAM over-subscription detection | Done in `run` (llama.cpp only) |
| 5 | Diagnose | Rule table for logs and system state | Basic `doctor` done; rules are representative, not exhaustive |
| 6 | Safe recovery | Opt-in retries with lower context/quantization/offload; never installs or reconfigures the system | Not started |
| 7 | Optimize | Measured tuning (batch, offload split) stored locally | Not started |
| 8 | Hardening | AMD/Intel/Vulkan probes, Linux/macOS real-hardware CI, docs site, release process | Not started |

## Phase 1 follow-ups worth doing next

1. Verify on Linux, WSL, macOS Apple Silicon and a multi-GPU box (currently mocked only).
2. Windows physical cores and SIMD flags.
3. `--python PATH` to inspect packages in another interpreter.
4. Review arthjean/velollm (similar goal) and do a trademark search before the first public push.
