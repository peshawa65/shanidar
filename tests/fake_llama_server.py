"""A stand-in for llama.cpp's llama-server, for tests: same command-line flags, same OpenAI-style endpoints.
Writes every request body it gets to $FAKE_LLAMA_LOG (one JSON per line) so tests can check what was sent."""
import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

p = argparse.ArgumentParser()
p.add_argument("-m"); p.add_argument("--host"); p.add_argument("--port", type=int); p.add_argument("-c")
p.add_argument("-t"); p.add_argument("--cache-ram", type=int); p.add_argument("--api-key")
p.add_argument("-np"); p.add_argument("-ngl"); p.add_argument("--mmproj"); p.add_argument("--jinja", action="store_true")
p.add_argument("--no-webui", action="store_true"); p.add_argument("--embeddings", action="store_true")
a = p.parse_args()
a.api_key = a.api_key or os.environ.get("LLAMA_API_KEY")
MODEL = os.path.basename(a.m)
if "broken" in MODEL:
    print("error: failed to load model (fake)", file=sys.stderr, flush=True)
    sys.exit(1)
if os.environ.get("FAKE_LLAMA_GPU_FAIL") == "1" and a.ngl not in (None, "0"):
    print("error: ggml_vulkan: failed to allocate device memory (fake)", file=sys.stderr, flush=True)
    sys.exit(1)


class H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"status": "ok"})
        self._json(404, {"error": "not found"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        if a.api_key and self.headers.get("Authorization") != f"Bearer {a.api_key}":        # as the real one does
            return self._json(401, {"error": {"message": "Invalid API Key"}})
        if os.environ.get("FAKE_LLAMA_LOG"):
            with open(os.environ["FAKE_LLAMA_LOG"], "a", encoding="utf-8") as f:
                f.write(json.dumps({"path": self.path, "argv": sys.argv[1:], "body": body}) + "\n")
        if self.path == "/v1/embeddings":
            if not a.embeddings:
                return self._json(501, {"error": {"message": "this server does not support embeddings"}})
            inputs = body["input"] if isinstance(body["input"], list) else [body["input"]]
            return self._json(200, {"data": [{"index": i, "embedding": [0.1 * (i + 1), 0.2, 0.3]} for i in range(len(inputs))],
                                    "usage": {"prompt_tokens": 4 * len(inputs)}})
        msgs = body.get("messages") or []
        has_image = any(isinstance(m.get("content"), list) and any(pt.get("type") == "image_url" for pt in m["content"])
                        for m in msgs)
        if has_image and not a.mmproj:
            return self._json(400, {"error": {"message": "image input is not supported by this model"}})
        last = msgs[-1].get("content") if msgs else ""
        last = last if isinstance(last, str) else " ".join(pt.get("text", "") for pt in last)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        if body.get("tools") and "weather" in last:
            send({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "x", "type": "function",
                   "function": {"name": "get_weather", "arguments": '{"city": '}}]}}]})
            send({"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"Erbil"}'}}]}}]})
            send({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})
        else:
            for piece in ("Hello ", "from ", MODEL):
                send({"choices": [{"index": 0, "delta": {"content": piece}}]})
            send({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        send({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 3},
              "timings": {"predicted_per_second": 42.5, "predicted_n": 3, "prompt_n": 11}})
        self.wfile.write(b"data: [DONE]\n\n")


ThreadingHTTPServer((a.host, a.port), H).serve_forever()
