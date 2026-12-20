# Roadmap

Only Phases 0 and 1 are implemented. Later phases are intent, not commitment.

| Phase | Goal | Exit criteria | Status |
|---|---|---|---|
| 0 | Research, naming, architecture | docs in `docs/`, name decision | Done (name: LLMAutopilot) |
| 1 | Hardware discovery | typed Python API, JSON CLI, mocked tests, lint, types, CI file | Done locally; CI not yet run remotely |
| 2 | Model/plan layer | `plan(report, model)` returns fit verdict with live headroom (free VRAM/RAM, context, KV cache); explains why; interoperates with llmfit-style estimates | Not started |
| 3 | Runtime adapters (read-only) | Query Ollama (`ps`, API), llama.cpp (startup log parse) for device actually used | Not started |
| 4 | Launch and validate | Start a runtime process the user approved; run a canary prompt; verify device/offload; detect silent CPU fallback | Not started |
| 5 | Diagnose | Rule table mapping logs/exit codes/version pairs to causes (driver too old, CPU-only build, VRAM held by another process) | Not started |
| 6 | Safe recovery | Opt-in retries with lower context/quantization/offload; never installs or reconfigures the system | Not started |
| 7 | Optimize | Measured tuning (batch, offload split) stored locally | Not started |
| 8 | Hardening | AMD/Intel/Vulkan probes, Linux/macOS real-hardware CI, docs site, release process | Not started |

## Phase 1 follow-ups worth doing next

1. Verify on Linux, WSL, macOS Apple Silicon and a multi-GPU box (currently mocked only).
2. Windows physical cores and SIMD flags.
3. `--python PATH` to inspect packages in another interpreter.
4. Review arthjean/velollm (similar goal) and do a trademark search before the first public push.
