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

## PyPI publication procedure (do not run before CI is green and the owner approves)

1. On PyPI create a **pending trusted publisher** for project `llmautopilot`: owner `logansap`,
   repository `LLMAutopilot`, workflow `publish.yml`, environment `pypi`. (Or use a project-scoped
   API token; never a global one.) PyPI needs a verified email on the account.
2. Tag after the final CI run on `main` is green: `git tag -a v0.1.0 -m "LLMAutopilot v0.1.0 (alpha)"`.
3. Build from the tag in a clean checkout: `uv build`; verify with `python -m zipfile -l dist/*.whl`
   and `tar tzf dist/*.tar.gz` (sources, docs, tests, license only).
4. Upload to TestPyPI first (`uv publish --publish-url https://test.pypi.org/legacy/`), install in
   a clean venv (`pip install -i https://test.pypi.org/simple/ llmautopilot`) and run
   `llmautopilot --version` and `llmautopilot discover`.
5. `uv publish` to PyPI (token via `UV_PUBLISH_TOKEN` or trusted publishing), then create the GitHub
   release `v0.1.0` marked **pre-release**, using docs/release-notes-v0.1.0.md.
6. A PyPI version can never be re-uploaded or reused; fix problems with 0.1.1.
