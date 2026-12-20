# Release checklist (v0.1.0)

Releasing is a manual, human-approved step. Nothing in this repository publishes automatically.

1. `git status` clean on the release branch; CHANGELOG and version (`pyproject.toml`) correct.
2. `uv sync`, then `uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`,
   `uv run mypy`. All pass on Python 3.11 and 3.13.
3. Remote CI green on Linux, Windows and macOS (never run yet at the time of writing).
4. `uv build`; inspect: `python -m zipfile -l dist/*.whl` and `tar tzf dist/*.tar.gz`. The files
   must be only source, docs, tests, license. No `.gguf`, binaries, logs, `.env`.
5. Optional real-hardware run: `LLMAUTOPILOT_TEST_MODELS=<model paths> uv run pytest`.
6. Check the author/placeholder identity in git history and in `pyproject.toml` metadata.
7. Upload to TestPyPI first; install in a clean venv; run `llmautopilot discover`.
8. Publish to PyPI with a trusted publisher or a scoped token, tag `v0.1.0`, create the GitHub
   release from the CHANGELOG. Do not reuse a version number.
