# Architecture

## Principles

* Simple and testable over abstract. Plain functions and frozen dataclasses; no plugin framework,
  no base classes until a second implementation demands one.
* The machine is an **input**. Probes take an `Environment` and never call `subprocess`,
  `platform` or the filesystem directly, so any machine can be faked in tests.
* **Read-only** and offline. No telemetry, no driver installs, no config changes.
* Standard library only at runtime.

## Target shape (all phases)

```
discover  ->  plan  ->  launch  ->  validate  ->  diagnose  ->  recover  ->  optimize
(hardware    (fit,      (adapter    (is it on     (map signals   (safe,       (tune with
 + runtimes)  choose     per          the right     to causes)     opt-in       measured data)
              runtime)   runtime)     device?)                     actions)
```

Each stage consumes the typed output of the previous one. Only `discover` exists today.

## Phase 1 layout

```
src/llmautopilot/
  models.py      ProbeStatus, ProbeResult[T], result dataclasses, HardwareReport, JSON conversion
  env.py         Environment: the sole boundary to the real machine (subprocess, files, registry)
  probes/
    system.py    OS, CPU, RAM            (Windows / Linux / macOS)
    nvidia.py    NVIDIA GPUs via nvidia-smi
    apple.py     Apple Silicon via sysctl
    runtimes.py  Ollama, llama.cpp, llama-cpp-python, vLLM, MLX, mlx-lm, Xinference
  discovery.py   discover(env=None) -> HardwareReport; isolates probe crashes
  cli.py         `llmautopilot discover [--json]`
```

### Data flow

`discover()` builds `Environment.real()`, calls each probe through a guard that converts
unexpected exceptions into `FAILED`, and returns an immutable `HardwareReport`.
`report.to_json()` is the stable machine interface (`schema_version` = 1).

### Status semantics

`ProbeResult.status` is one of `ok`, `unavailable` (ran, absent), `unsupported` (not applicable
on this platform) or `failed` (broken or unparseable). A `failed` result may still carry a partial
value, for example a runtime path whose version could not be read.

### Why `nvidia-smi` and not NVML bindings

It is a read-only, already-installed tool that works without Python bindings, which keeps
dependencies at zero. Cost: output parsing and a process spawn. Revisit if NVML (`pynvml`)
becomes an optional extra. Windows/WSL/Jetson differences are handled by treating `[N/A]` fields as unknown.

### Decisions deferred on purpose

* No ROCm/Intel/Vulkan probes until there is hardware to verify them on.
* No `Probe` protocol or registry. Adding a probe means adding a function and one line in `discover()`.
* No caching or async. Whole discovery takes about a second.

## Extension points planned for later phases

* `plan`: pure function from `(HardwareReport, ModelSpec)` to `ExecutionPlan`; no I/O.
* `launch`/`validate`: one adapter module per runtime, behind a small protocol introduced when the
  second adapter is written.
* `diagnose`: rule table from `(runtime, signal)` to cause and suggested manual action.

## Phase 2/3 layout (plan, run, doctor)

| Module | Role |
|---|---|
| `gguf.py` | Hostile-input-safe GGUF header and tensor-table parser (never reads tensor data) |
| `estimate.py` | Pure functions: weights, KV cache, fixed overhead, greedy offload placement, max-context search |
| `plan.py` | `plan_model()` -> typed `ExecutionPlan` (fit, budget, checks, alternatives, assumptions, llama.cpp args); always `verified=False` |
| `llamacpp.py` | `run_validation()`: loopback `llama-server`, log parser, nvidia-smi memory delta, tokens/s, degraded detection |
| `diagnose.py` | Rule tables over logs and system state; findings suggest manual actions only |
| `cli.py` | `discover`, `plan`, `run`, `doctor`, all with `--json` |

Data flow: `discover()` -> `plan_model(hardware)` -> `run_validation(plan)` -> `RunResult` +
`Finding`s. Each stage is a pure function of its inputs plus an injected `Environment`, so tests
fake hardware and processes (`tests/fake_llama_server.py` stands in for llama-server).
