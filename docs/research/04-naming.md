# Name decision (checked 2026-12-20)

## History

The project started as `LLMReady`. `llmready` is **taken on PyPI** (v0.1.0, uploaded 2026-02-26,
"A CLI tool to check if your local hardware can run a Hugging Face LLM", repo `shubham/llmready`),
with an overlapping purpose, so it was dropped before any publication.

## Chosen: LLMAutopilot

Branding and repository: `LLMAutopilot`. PyPI distribution, import package and CLI: `llmautopilot`.

| Check | Result |
|---|---|
| PyPI `llmautopilot` (JSON API and simple index) | 404, free |
| PyPI `llm-autopilot`, `llmautopilot-cli` | 404, free |
| GitHub user/org `LLMAutopilot` / `llmautopilot` | not found, free |
| GitHub repos named `llmautopilot` | 2, both 0 stars: `anusky95/LLMAutoPilot` (AI sustainability monitoring framework), `SLOJosh/LLMautopilot` (no description). Neither is a hardware/inference tool. |

## Nearby projects (descriptive overlap, not name conflicts)

* `arthjean/velollm`, 0 stars: "Autopilot for Local LLM Inference", zero-config performance
  optimization for Ollama and llama.cpp. Closest in purpose; worth reviewing before Phase 2.
* `acruz6421-bot/autopilot-local-llm`, 17 stars: installs a suitable local AI for the user's computer.
* A cluster of `llm-cost-autopilot` repos (LLM API cost routing): different problem space.
* `AlexsJones/llmfit` (~41.7k stars): the main hardware-fit neighbour; see `01-landscape.md`.

## Preliminary checks before the v0.1.0 release (2026-12-21, PyPI names re-checked 2026-12-22)

Not legal advice; nothing here replaces a professional clearance search.

* **PyPI:** `llmautopilot` and `llm-autopilot` both returned 404 (unregistered) on 2026-12-21.
* **GitHub:** the only other repositories named like it are `anusky95/LLMAutoPilot` (0 stars,
  unrelated sustainability framework) and `SLOJosh/LLMautopilot` (0 stars, no description).
* **Trademarks (web search of public sources only; USPTO/EUIPO databases were not queried
  directly):** no record for "LLMAutopilot" or "LLM Autopilot" was found. "Autopilot" alone is a
  common word with several registered or pending marks in classes 9 and 42, for example a
  registered AI-platform-as-a-service mark, and UiPath sells a product called "Autopilot" (an AI
  assistant) in software automation. Using "LLMAutopilot" for a free open-source library carries
  some residual risk of an objection from an "Autopilot" mark owner; the risk was judged low but
  not zero. Before any commercial use, a clearance search in the USPTO and EUIPO databases is
  recommended. The project makes no endorsement or affiliation claim with any other product.

## Not checked

Domain names, npm/crates names, and non-US trademark registries.
