# Contributing

* Python 3.11+, [uv](https://docs.astral.sh/uv/). `uv sync`, then `uv run pytest`,
  `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy` must pass.
* Keep it simple: plain functions and frozen dataclasses; no new runtime dependencies without a
  strong reason; no network access; nothing that changes the user's system.
* Probes and estimators take an `Environment`/data, not the real machine, so tests can fake any
  hardware (`tests/fakes.py`, `tests/hw.py`, `tests/gguf_builder.py`).
* Never claim a hardware or runtime combination works unless it was run for real. Add real-machine
  evidence to `docs/validation-report.md` when you verify a new platform.
* Do not commit models, llama.cpp binaries or logs.
