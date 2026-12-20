# Security

## Reporting a vulnerability

Please report suspected vulnerabilities privately through GitHub's "Report a vulnerability"
feature on the repository's Security tab (private vulnerability reporting), not in a public issue.
Include the LLMAutopilot version, OS, and a minimal reproduction (a crafted file is fine).

## Threat model

LLMAutopilot is a local developer tool. Its security-relevant behaviour:

| Surface | Handling |
|---|---|
| Untrusted GGUF files | Header-only parser with bounds on counts, string and array sizes, tensor offsets and file size; never loads tensor data; malformed input raises `GgufError`. Fuzz-style tests are included. |
| Process launching | Fixed argv lists, no shell. Executables resolved from absolute `PATH` entries only (never the current directory). Only `--version`/`--help` and `llama-server` are run, plus read-only queries (`nvidia-smi`, `sysctl`, `vm_stat`, `lspci`, PowerShell CIM adapter listing). |
| Launched server | Bound to `127.0.0.1`, random port, random per-run API key (visible to same-user processes in the command line). Always stopped when `run` ends. |
| Output sharing | Reports omit GPU UUIDs; failure logs have the home directory, model path and API key redacted. |
| Network | No outbound connections. Loopback HTTP to the server it started. |
| System changes | None. It never installs drivers/software or edits configuration. Diagnoses suggest manual actions only. |

Out of scope: a malicious `llama-server` binary (you choose which binary to run), other users on
the same machine reading process arguments, and vulnerabilities in llama.cpp itself.
