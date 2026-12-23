"""The runner engine, with llama-server inside this OS's sandbox (see __init__.py). Same interface as Engine."""
import collections
import subprocess
import threading
from pathlib import Path

from shanidar.runner import engine as eng
from shanidar.runner import ossandbox, store, together
from shanidar.runner.gguf import plain
from shanidar.runner.ossandbox import relay
from shanidar.runner.ossandbox.broker import DEVICE_WORDS


class _Proc:
    """The sandboxed process plus the relay, as one Popen-like thing for Engine (poll/terminate/wait/kill)."""

    def __init__(self, proc, tunnel: relay.Tunnel | None):
        self.proc, self.tunnel = proc, tunnel

    def poll(self):
        rc = self.proc.poll()
        if rc is None and self.tunnel is not None and self.tunnel.exit_code is not None:
            return self.tunnel.exit_code          # llama-server stopped inside, the broker may still be closing
        return rc

    def terminate(self):
        if self.tunnel:
            self.tunnel.close()
        (getattr(self.proc, "close", None) or self.proc.terminate)()

    kill = terminate

    def wait(self, timeout=None):
        try:
            return self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            raise


class OsSandboxEngine(eng.Engine):
    """llama-server with the full GPU, inside an OS-level sandbox; only after the fail-closed self-test passed."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.device_lines: collections.deque[str] = collections.deque(maxlen=20)

    ISOLATED = True
    WHERE = "inside the sandbox"
    FAILURES = eng.SANDBOX_FAILURES
    RETRY = "shanidar sandbox check --retry-gpu"

    def _list_devices(self, exe: Path) -> str:
        proc = ossandbox.launch([str(exe), "--list-devices"], [exe.parent], exe.parent)
        out: list[bytes] = []
        t = threading.Thread(target=lambda: out.append(b"".join(iter(proc.stdout.readline, b""))), daemon=True)
        t.start()
        t.join(30)
        (getattr(proc, "close", None) or proc.kill)()
        return b"".join(out).decode("utf-8", "replace")

    def _start(self, name: str) -> None:
        st = ossandbox.status()
        if not st.get("ok"):
            raise eng.EngineError(f"the AI sandbox isn't ready on this PC: {st.get('reason', 'self-test failed')}")
        super()._start(name)

    def _spawn(self, args: list[str], exe: Path, port: int, model_dirs: list[Path]):
        read_only = [exe.parent, *model_dirs, *ossandbox.own_folders()]
        if ossandbox.SYSTEM == "darwin":
            # macOS: the profile lets llama-server accept the worker's connection on localhost and nothing else
            proc = ossandbox.launch(args, read_only, exe.parent, stderr=subprocess.PIPE)
            together.end_with_this_process(proc)      # (elsewhere the broker ends with its pipe, or Windows ends everything)
            threading.Thread(target=self._drain_bytes, args=(proc,), daemon=True).start()
            return _Proc(proc, None), f"http://127.0.0.1:{port}"
        # Windows/Linux: unreachable over the network, so through the broker over pipes
        llama = _strip_host_port(args)
        proc = ossandbox.launch([str(ossandbox.python_exe()), "-I", "-S", str(ossandbox.PKG / "broker.py"), *llama],
                                read_only, exe.parent)
        tunnel = relay.Tunnel(proc.stdin, proc.stdout)
        self.errors, self.device_lines = tunnel.errors, tunnel.device_lines   # they arrive through the relay
        return _Proc(proc, tunnel), tunnel.url

    def _drain_bytes(self, proc) -> None:
        """llama-server's stderr, kept in memory only: error lines (as the plain engine does) and the GPU device lines
        (e.g. Metal's), which say whether the GPU really works inside the sandbox. Never message content."""
        for raw in proc.stderr:
            line = plain(raw.decode("utf-8", "replace").rstrip())
            low = line.lower()
            if any(w in low for w in ("error", "failed", "out of memory", "unable")):
                self.errors.append(line[:300])
            # Metal's device lines and "offloaded N/N layers to GPU" (bounded: last 20). llama-server prints them only
            # at log level 4, which we never use for real jobs: it could put message text in the log.
            if "metal" in low or any(w in low for w in DEVICE_WORDS):
                self.device_lines.append(line[:300])

    def stop(self) -> None:
        with self.lock:
            if self.proc is not None:
                self.proc.terminate()
            self.proc, self.model, self.url, self.ctx = None, None, None, None


def _strip_host_port(args: list[str]) -> list[str]:
    """The broker picks llama-server's port inside the sandbox; drop the engine's own --host/--port."""
    out, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a in ("--host", "--port"):
            skip = True
            continue
        out.append(a)
    return out


_ENGINE: OsSandboxEngine | None = None
_LOCK = threading.Lock()


def engine_for(model: str) -> eng.Engine:
    """The engine for this PC's owner's own use: the plain one for models from our catalogue, the sandboxed one for any
    other. The one not used is stopped, so only one model is ever in memory."""
    pinned = store.is_pinned(store.installed(model))
    other = _ENGINE if pinned else eng._ENGINE
    if other is not None:
        other.stop()
    return eng.engine() if pinned else engine()


def engine() -> OsSandboxEngine:
    global _ENGINE
    with _LOCK:
        if _ENGINE is None:
            _ENGINE = OsSandboxEngine()
        return _ENGINE
