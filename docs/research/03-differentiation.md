# Underserved problems and differentiation

## Underserved problems (from the issue analysis)

1. **Post-launch verification.** Nobody checks, in a runtime-neutral way, that the model is
   actually running on the intended device after launch.
2. **Failure vs absence.** Tools conflate "no GPU", "GPU present but driver broken" and "probe
   crashed", and then proceed on CPU without saying so.
3. **Live headroom.** Fit decisions use total VRAM/RAM; failures come from *free* memory and
   from unified-memory behaviour on Apple Silicon.
4. **Version-pair compatibility** (driver x CUDA build x runtime x OS) is only discoverable by
   crashing.
5. **Diagnosis in plain terms.** Segfaults and CUDA errors are not mapped to "your driver is
   older than this build needs".

## Positioning

| | llmfit | Ollama / llama.cpp / vLLM / MLX | Xinference | LLMAutopilot (target) |
|---|---|---|---|---|
| Question answered | What *should* fit? | Run this model | Serve many models | Will it run *correctly here*, and did it? |
| Runs the model to confirm | No (estimates) | Yes, but each reports differently | Yes | Yes (Phase 4+) |
| Cross-runtime | n/a | Single runtime | Multiple engines, inside its platform | Wraps existing runtimes, installs none |
| Failure taxonomy | n/a | Free-text logs | Troubleshooting docs | Typed statuses and diagnoses |
| Changes the system | No | May | May | **Never** without explicit user action |

**Differentiation in one sentence:** LLMAutopilot is a library that *proves* what happened (device
used, memory headroom, version compatibility) and explains failures, rather than another
launcher or another recommendation engine. It should interoperate with llmfit-style estimators
rather than compete with their model databases.

## Explicit non-goals

Not a model registry, not a serving platform, not an inference engine, not a driver installer.
No telemetry. No mandatory heavy dependencies.

## Risks to the thesis

* Runtimes may add their own verification, shrinking the gap. Mitigation: stay runtime-neutral.
* Validation needs running models, which is slow and resource-hungry. Mitigation: tiny
  canary models and opt-in deep checks.
* A similarly goaled project exists (`arthjean/velollm`, see `04-naming.md`).

## Phase 2 review of close competitors (2026-12-20)

| Project | What it does | Overlap with LLMAutopilot |
|---|---|---|
| arthjean/velollm (Rust, MIT, 0 stars) | Request-level proxy: caching, tool-call repair, routing | Different layer; does not plan memory or verify device use |
| gpustack/gguf-parser-go | GGUF metadata and memory/offload estimation | **Overlaps the plan feature.** Estimation alone is not our differentiator |
| ggufit (PyPI) | GGUF fit estimation | Overlaps the plan feature |
| llama.cpp `--fit`, `llama-fit-params`, `-ngl auto` | Built-in adjustment of unset settings to fit memory | Reduces the value of an auto-configurator; it *changes* settings silently, and does not verify or explain |
| acruz6421-bot/autopilot-local-llm | Launcher/tuner (17 stars) | Overlaps goal wording; not a verified-run library |

Conclusion: do not compete on estimation. The defensible scope is (a) a transparent plan that
lists its assumptions and never changes the user's request, (b) post-launch verification of what
actually ran (offload layers, GPU memory growth, VRAM over-subscription, silent CPU fallback,
tokens/s) and (c) rule-based diagnosis. Real testing found a failure mode none of the above
report: Windows silently spilling GPU buffers into system memory while inference still "works".
