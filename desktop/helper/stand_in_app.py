"""Used by test_helper.py: the real helper.py, with a stand-in for llama-server, to test how it ends.
    python stand_in_app.py <folder> <ready|loading>
The stand-in writes its process id to <folder>/engines. "loading" never gets ready, like a big model on a slow disk."""
import os
import sys
import threading
from pathlib import Path

import helper

home, kind = Path(sys.argv[1]), sys.argv[2]

ENGINE = '''
import http.server, os, signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_DFL)
with open(r"%s", "a") as f:
    f.write(f"{os.getpid()}\\n")
if "%s" == "loading":
    time.sleep(120)
class Ok(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers()
    def log_message(self, *a): pass
s = http.server.HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Ok)
s.timeout, end = 1, time.time() + 120
while time.time() < end:
    s.handle_request()
'''
prepare = helper.prepare


def prepare_with_engine(folder: Path) -> None:
    prepare(folder)
    from shanidar.runner import engine, store
    (home / "engine.py").write_text(ENGINE % (home / "engines", kind), encoding="utf-8")
    (home / "model.gguf").write_bytes(b"x")
    os.environ["SHANIDAR_LLAMA_SERVER"] = str(home / "engine.py")
    installed, folder_of = store.installed, store.model_path
    store.installed = lambda n: {"name": n, "caps": [], "files": [{"path": "model.gguf", "role": "model"}]} if n == "test" else installed(n)
    store.model_path = lambda n: home if n == "test" else folder_of(n)
    store.is_pinned = lambda meta: True
    engine.gguf_metadata, engine.gpu_free_mb = lambda path: {}, lambda backend: None
    e = engine.engine()
    e.backend = "vulkan"                                   # so that a failed start would be tried again on the CPU

    def load():
        with e.lock:
            e._start("test")
        (home / "ready").touch()
    threading.Thread(target=load, daemon=True).start()


helper.prepare = prepare_with_engine
helper.Helper._check_sandbox = staticmethod(lambda: None)
if os.name == "nt":                                        # a Python started with the pipe we're reading would wait for it
    sys.stdin = open(os.dup(0), encoding="utf-8")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
sys.argv = ["helper.py", str(home)]
helper.main()
