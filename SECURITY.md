# Security

## Reporting a vulnerability

Please report suspected vulnerabilities privately through GitHub's "Report a vulnerability"
feature on the repository's Security tab (private vulnerability reporting), not in a public issue.
Include the LLMAutopilot version, OS, and a minimal reproduction (a crafted file is fine).

## Threat model

LLMAutopilot is a local developer tool. Its security-relevant behaviour:

| Surface | Handling |
|---|---|
| Untrusted GGUF files | Header-only parser; never loads tensor data. Bounds on counts, string sizes, header size (128 MiB), total retained text (16 MiB) and total string-array elements walked; duplicate metadata keys or tensor names, misaligned, overlapping or past-the-end tensors are rejected with `GgufError`. Regression and random-mutation tests are included. |
| Process launching | Fixed argv lists, no shell. Executables resolved from absolute `PATH` entries only (never the current directory). Only `--version`/`--help` and `llama-server` are run, plus read-only queries (`nvidia-smi`, `sysctl`, `vm_stat`, `lspci`, PowerShell CIM adapter listing). |
| Launched server | Bound to `127.0.0.1`, random port, random per-run API key (visible to same-user processes in the command line). Always stopped when `run` ends, including on timeout, unexpected errors and Ctrl-C. Child output is held in bounded, lock-protected buffers (head + tail, per-line cap). |
| Loopback HTTP | No proxy (environment proxy settings are ignored), redirects refused, responses capped at 1 MiB, malformed or oversized responses are failures, token counts and timings are validated. |
| Output sharing | Reports omit GPU UUIDs; failure logs have the home directory, model path and API key redacted. |
| Network | No outbound connections. Loopback HTTP to the server it started. |
| System changes | None. It never installs drivers/software or edits configuration. Diagnoses suggest manual actions only. |

Out of scope: a malicious `llama-server` binary (you choose which binary to run), other users on
the same machine reading process arguments, and vulnerabilities in llama.cpp itself.
