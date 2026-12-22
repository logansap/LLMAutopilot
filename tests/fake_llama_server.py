"""A stand-in for llama-server used by tests: same CLI flags, loopback HTTP API, llama.cpp-style
log lines. Behaviour is selected with the FAKE_LLAMA_SCENARIO environment variable.

The log wording imitates llama.cpp's; it is representative, not captured from a real run.
"""

from __future__ import annotations

import json
import os
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

if "--help" in sys.argv:
    print("  -fit, --fit [on|off]   whether to adjust unset arguments to fit in device memory")
    print("  -lv, --verbosity, --log-verbosity N   Set the verbosity threshold")
    sys.exit(0)


def arg(name: str) -> str:
    return sys.argv[sys.argv.index(name) + 1]


scenario = os.environ.get("FAKE_LLAMA_SCENARIO", "ok")
port, token, ngl = int(arg("--port")), arg("--api-key"), int(arg("-ngl"))
started = time.monotonic()


def log(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


log(f"build: 1 (fake) with fake compiler; model path {arg('-m')}")
if scenario == "flood":  # lots of output, including one absurdly long line
    log("first line must survive in the head of the log")
    log("y" * 200_000)
    for _ in range(3_000):
        log("z" * 300)
if scenario == "oom":
    log("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000.00 MiB on device 0:")
    log("cudaMalloc failed: out of memory")
    log("llama_model_load: error loading model: unable to allocate CUDA0 buffer")
    sys.exit(1)
if scenario == "quiet":  # default llama.cpp verbosity: no offload or buffer lines
    log("srv load_model: loading model")
elif scenario == "cpu":
    log("load_tensors: offloaded 0/37 layers to GPU")
    log("load_tensors:   CPU_Mapped model buffer size =  4983.00 MiB")
else:
    if ngl > 0:
        log(f"ggml_cuda_init: found {2 if scenario == 'multigpu' else 1} CUDA devices:")
        log(f"load_tensors: offloaded {ngl - 1 if scenario == 'partial' else ngl}/37 layers to GPU")
        log("load_tensors:        CUDA0 model buffer size =  4157.00 MiB")
    log("load_tensors:   CPU_Mapped model buffer size =   820.00 MiB")
    log("llama_kv_cache:      CUDA0 KV buffer size =   512.00 MiB")
    log("llama_context:      CUDA0 compute buffer size =   300.00 MiB")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:  # silence default stderr logging
        pass

    def _send(self, code: int, body: dict[str, object]) -> None:
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path == "/health":
            ready = scenario != "hang" and time.monotonic() - started > 0.4
            self._send(200 if ready else 503, {"status": "ok" if ready else "loading"})
        else:
            self._send(404, {})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        if self.headers.get("Authorization") != f"Bearer {token}":
            self._send(401, {"error": "unauthorized"})
        elif scenario == "empty":
            self._send(200, {"content": "", "tokens_predicted": 0})
        elif scenario == "badtokens":
            self._send(
                200,
                {
                    "content": "x",
                    "tokens_predicted": 10**9,
                    "timings": {"predicted_per_second": 1e30},
                },
            )
        elif scenario == "badtps":
            self._send(
                200,
                {"content": "x", "tokens_predicted": 2, "timings": {"predicted_per_second": -5}},
            )
        elif scenario == "garbage":
            self.wfile.write(b"this is not http\r\n\r\n")
            self.close_connection = True
        else:
            self._send(
                200,
                {
                    "content": " Paris.",
                    "tokens_predicted": 3,
                    "timings": {"predicted_per_second": 42.5, "predicted_n": 3},
                },
            )


class LoopbackServer(ThreadingHTTPServer):
    """HTTPServer.server_bind calls socket.getfqdn(), a reverse-DNS lookup that can stall for
    tens of seconds on some CI hosts (macOS runners); we only ever bind 127.0.0.1."""

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name = "127.0.0.1"
        self.server_port = self.server_address[1]


server = LoopbackServer(("127.0.0.1", port), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
MAX_LIFETIME_SECONDS = 120  # safety net: a test shim can orphan this process on Windows
while time.monotonic() - started < MAX_LIFETIME_SECONDS:
    time.sleep(0.2)
