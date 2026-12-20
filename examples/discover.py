"""Print what LLMAutopilot can see on this machine (read-only)."""

from llmautopilot import discover

report = discover()
print("NVIDIA probe:", report.nvidia.status.value, report.nvidia.reason or "")
if report.nvidia.value:
    for gpu in report.nvidia.value.gpus:
        print(f"  GPU {gpu.index}: {gpu.name}, {gpu.memory_free_mib} MiB free")
print("llama.cpp   :", report.runtimes["llama.cpp"].status.value)
