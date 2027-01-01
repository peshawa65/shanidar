"""Runs models with llama.cpp's llama-server: started on demand, one model at a time, unloaded when idle.

llama-server speaks the OpenAI API (chat with tools and images, embeddings), so everything above it can talk
to it directly. We pick the context length that fits in free memory unless SHANIDAR_CTX says otherwise.
"""
import collections
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

from shanidar.runner import gguf, msvc, store, together

IDLE_S = float(os.environ.get("SHANIDAR_RUNNER_IDLE_S", "300"))   # unload a model unused for this long
START_TIMEOUT_S = float(os.environ.get("SHANIDAR_RUNNER_START_S", "300"))
MAX_CTX = 32768
MIN_CTX = 2048


LOW_RAM_MB = 1000             # under this a failed start says nothing about the graphics card
_NO_RAM = ("bad allocation", "bad_alloc", "mem_buffer != null", "std::bad_alloc")      # how llama.cpp says that normal memory ran out


class EngineError(Exception):
    pass


class CantBegin(EngineError):
    """Windows can't start the program at all (msvc.py). Not the graphics card's fault, and the CPU build couldn't start either."""


class OutOfMemory(EngineError):
    """The PC has too little free memory for this model now. Nothing is wrong with the model, nor with the graphics card."""


def low_ram_mb() -> int:
    """A PC with little memory in all is always near the edge: there, a broken graphics card must still be recognised."""
    import psutil
    return min(LOW_RAM_MB, int(psutil.virtual_memory().total / 2**20) // 8)


_KEYS: dict[str, str] = {}      # address of a llama-server of ours -> its key


def auth(url: str) -> dict:
    """The header a llama-server of ours wants. Without it a web page open in the browser, or another program, could use the model."""
    return {"Authorization": f"Bearer {_KEYS[url]}"} if url in _KEYS else {}


def free_ram_mb() -> int:
    import psutil
    return int(psutil.virtual_memory().available / 2**20)


# ---------- GGUF header (only the few numbers we need) ----------
def gguf_metadata(path: Path, want: tuple[str, ...] = ()) -> dict:
    """Key/values from a GGUF file's header (see gguf.py: the file may be hostile)."""
    try:
        return gguf.read(path, want)
    except gguf.GgufError as e:
        raise EngineError(str(e)) from e


def kv_bytes_per_token(meta: dict) -> int:
    """Memory one token of context takes (keys + values, f16), from the model's own shape."""
    arch = meta.get("general.architecture", "")
    g = lambda k, d=0: gguf.count(meta, f"{arch}.{k}", d)  # noqa: E731
    layers, heads = g("block_count"), g("attention.head_count", 1) or 1
    head_kv = g("attention.head_count_kv", heads) or heads
    embd = g("embedding_length")
    k_len, v_len = g("attention.key_length", embd // heads), g("attention.value_length", embd // heads)
    return int(layers * head_kv * (k_len + v_len) * 2)


GPU_BACKENDS = ("cuda", "vulkan", "metal", "rocm")
VULKAN_HEADROOM = 0.85   # Vulkan/Metal can't tell us what's free right now: leave room for the desktop and other apps


def gpu_free_mb(backend: str) -> int | None:
    """Memory the model may use on the GPU: measured free VRAM for NVIDIA (with CUDA or Vulkan); for AMD/Intel and Apple
    Silicon the detected size with headroom. None if unknown (then a modest context is chosen)."""
    if backend == "cuda":
        return free_vram_mb()
    from shanidar.runner import gpu
    found = gpu.detect()
    if found["vendor"] == "nvidia" and not os.environ.get("SHANIDAR_GPU_MEMORY_MB"):
        free = free_vram_mb()
        if free is not None:
            return free
    mb = gpu.usable_mb(found)
    return int(mb * VULKAN_HEADROOM) if mb else None


def parse_devices(out: str) -> list[str] | None:
    """GPU device names from `llama-server --list-devices`; [] = it sees none; None = not that program's output."""
    _, found, rest = out.partition("Available devices:")
    if not found:
        return None
    lines = [ln.strip() for ln in rest.splitlines()]
    return [ln.split(":", 1)[0] for ln in lines if ":" in ln and not ln.startswith("(none)")]


# Two records of "this model wouldn't start on the GPU", never mixed: a problem only inside the sandbox must not move
# the owner's own chats to the CPU, nor the other way round.
OWN_FAILURES = "runner-gpu-failures.json"
SANDBOX_FAILURES = "runner-gpu-failures-sandbox.json"


def gpu_failures(record: str = OWN_FAILURES) -> dict:
    """Models that failed to start on this PC's GPU before: {model: {backend, error, at}}."""
    try:
        import json
        return json.loads((store.HOME / record).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def remember_gpu_failure(model: str, backend: str, error: str, record: str = OWN_FAILURES) -> None:
    import json
    data = gpu_failures(record)
    data[model] = {"backend": backend, "error": error[:300], "at": time.time()}
    store.HOME.mkdir(parents=True, exist_ok=True)
    (store.HOME / record).write_text(json.dumps(data, indent=1), encoding="utf-8")


def forget_gpu_failure(model: str | None = None, record: str = OWN_FAILURES) -> None:
    """Try the GPU again (for one model, or all)."""
    import json
    data = {} if model is None else {k: v for k, v in gpu_failures(record).items() if k != model}
    if (store.HOME / record).exists():
        (store.HOME / record).write_text(json.dumps(data, indent=1), encoding="utf-8")


def free_vram_mb() -> int | None:
    try:
        import pynvml
        pynvml.nvmlInit()
        free = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).free
        pynvml.nvmlShutdown()
        return int(free / 2**20)
    except Exception:
        return None


def choose_ctx(model_bytes: int, extra_bytes: int, meta: dict, free_mb: int | None, on_gpu: bool) -> int:
    """The largest context (multiple of 256) whose KV cache fits next to the weights, with room to spare.
    Without a measurement it stays modest. SHANIDAR_CTX overrides everything."""
    forced = os.environ.get("SHANIDAR_CTX")
    if forced:
        return int(forced)
    trained = gguf.count(meta, f"{meta.get('general.architecture', '')}.context_length") or MAX_CTX
    per_tok = kv_bytes_per_token(meta) or 1
    if free_mb is None:
        return int(min(trained, 4096 if on_gpu else 8192))
    room = free_mb * 2**20 - model_bytes - extra_bytes - 768 * 2**20  # ~768 MB for compute buffers, display
    ctx = room // per_tok if room > 0 else MIN_CTX
    ctx = max(MIN_CTX, min(int(ctx), int(trained), MAX_CTX))
    return ctx // 256 * 256


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------- the engine ----------
DEVICES_TTL_S = 3600


class Engine:
    """One llama-server at a time. ensure(model) -> base URL; `use()` marks it busy so it isn't unloaded."""

    def __init__(self, backend: str | None = None, idle_s: float = IDLE_S):
        self.backend, self.idle_s = backend, idle_s
        self.proc: subprocess.Popen | None = None
        self.model: str | None = None
        self.url: str | None = None
        self.ctx: int | None = None
        self.last_used, self.busy = 0.0, 0
        self.use_gpu, self.threads = True, None          # the PC owner's limits, see set_limits
        self.lock = threading.RLock()
        self._devices: dict[Path, tuple[float, list[str] | None]] = {}
        self.errors: collections.deque[str] = collections.deque(maxlen=40)  # last stderr lines (never prompts)
        self._watch = threading.Thread(target=self._idle_loop, daemon=True)
        self._watch.start()

    def set_limits(self, use_gpu: bool = True, max_cpus: float | None = None) -> None:
        """The owner's limits.json. A model already loaded under other limits is stopped, so a change really applies."""
        new = bool(use_gpu), (max(1, int(max_cpus)) if max_cpus else None)
        with self.lock:
            if new != (self.use_gpu, self.threads):
                self.stop()
                self.use_gpu, self.threads = new

    # -- lifecycle --
    def ensure(self, model: str) -> str:
        name = store.canonical(model)
        with self.lock:
            if self.model == name and self.proc and self.proc.poll() is None:
                self.last_used = time.monotonic()
                return self.url
            self.ended = False
            self.stop()
            try:
                self._start(name)
            except BaseException:                          # also Ctrl+C while it loads: nothing half started stays behind
                self.stop()
                raise
            return self.url

    def _start(self, name: str) -> None:
        meta = store.installed(name)
        if not meta:
            raise EngineError(f"{name} is not downloaded on this PC (shanidar pull {name})")
        if not self.ISOLATED and not store.is_pinned(meta):
            raise EngineError(f"{name} is from outside Shanidar's own list, so it only runs inside the sandbox")
        if why := msvc.problem():
            raise CantBegin(why)
        d = store.model_path(name)
        model_file = next(d / f["path"] for f in meta["files"] if f["role"] == "model")
        mmproj = next((d / f["path"] for f in meta["files"] if f["role"] == "mmproj"), None)
        backend = self.backend or store.pick_backend()
        if backend == "vulkan" and not self.backend and self.use_gpu and store.cuda_works() and self.gpu_devices(backend) == []:
            # an NVIDIA card with a good driver, but no Vulkan on this PC (some Linux systems): CUDA doesn't need it
            print("[runner] llama.cpp sees no graphics card through Vulkan here: using NVIDIA's CUDA engine instead (a bigger download)")
            backend = "cuda"
        gpu_backend = backend in GPU_BACKENDS and os.environ.get("SHANIDAR_RUNNER_CPU") != "1"
        failed = gpu_failures(self.FAILURES).get(name)
        if gpu_backend and not self.use_gpu:
            gpu_backend = False
            self.note = f"{name} runs on the CPU: this PC's owner keeps work off the graphics card (use_gpu: false)"
        elif gpu_backend and failed and failed.get("backend") == backend:
            gpu_backend = False
            self.note = (f"{name} runs on the CPU: it failed to start on the {backend} GPU {self.WHERE} before "
                         f"({failed.get('error', '')[:120]}). Run `{self.RETRY.format(name=name)}` to try again.")
        else:
            self.note = None
        if gpu_backend and self.gpu_devices(backend) == []:
            # llama.cpp doesn't fail without a GPU: it quietly uses the CPU, and still logs "offloaded N/N layers to
            # GPU". So ask it first. Not remembered as a failure: a driver update fixes it.
            gpu_backend = False
            self.note = f"{name} runs on the CPU (slower): llama.cpp sees no {backend} GPU {self.WHERE}"
        if not gpu_backend:
            self._launch(name, meta, model_file, mmproj, "cpu", on_gpu=False)
            return
        free = free_vram_mb()
        try:
            self._launch(name, meta, model_file, mmproj, backend, on_gpu=True)
        except (OutOfMemory, CantBegin):
            raise                                          # on the CPU it would need even more, or can't start either
        except EngineError as e:
            # One honest retry on the CPU: slower, but it answers. The failure is remembered for this model, unless something else (a game, another
            # model) had taken the graphics memory: that passes.
            if free is None or free > sum(f.get("size") or 0 for f in meta["files"]) / 2**20 * 1.1:
                remember_gpu_failure(name, backend, str(e), self.FAILURES)
            self.note = f"{name} failed to start on the {backend} GPU {self.WHERE}, so it runs on the CPU (slower). Reason: {str(e)[:160]}"
            print(f"[runner] {self.note}")
            self._launch(name, meta, model_file, mmproj, "cpu", on_gpu=False)

    ISOLATED = False             # True only for the engines that run llama-server inside a sandbox
    # llama-server keeps the state of earlier conversations in normal memory, 8 GB of it if it isn't told otherwise: measured, each long
    # conversation took 680 MB more until the PC had none left (2026-12-28). Good for one person switching between chats, so a little here.
    # In a sandbox it is other people's text on someone's PC, so none: switching costs reading the conversation again.
    CACHE_RAM_MB = 1024
    key = ""                     # of the llama-server that is running
    ended = False                # by end_now
    WHERE = "on this PC"
    FAILURES = OWN_FAILURES
    RETRY = "shanidar run {name} --retry-gpu"

    def gpu_devices(self, backend: str, download: bool = True) -> list[str] | None:
        """The GPUs llama.cpp itself sees where this engine runs it ([] = none, None = can't tell). Kept for an hour."""
        if os.environ.get("SHANIDAR_LLAMA_SERVER"):
            return None                                   # your own build: not asked
        if not download and not store.server_installed(backend):
            return None
        if backend == "metal":
            # Asking means compiling all of Metal's shaders, and the real start compiles them again: 30 s twice on a small Mac
            # (measured 2026-12-23). Every Apple Silicon Mac has this GPU. Inside the sandbox it is asked once: OsSandboxEngine.
            return None
        exe = store.server_binary(backend)
        at, devices = self._devices.get(exe, (-DEVICES_TTL_S, None))
        if time.monotonic() - at > DEVICES_TTL_S:
            try:
                devices = parse_devices(self._list_devices(exe))
            except Exception:                             # can't tell: the normal start decides
                devices = None
            self._devices[exe] = (time.monotonic(), devices)
        return devices

    def _list_devices(self, exe: Path) -> str:
        """The OS-sandbox engine overrides this: a GPU visible outside may not be visible inside."""
        return subprocess.run([str(exe), "--list-devices"], capture_output=True, text=True, encoding="utf-8",
                              errors="replace", cwd=str(exe.parent), timeout=30,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout

    def _launch(self, name: str, meta: dict, model_file: Path, mmproj: Path | None, backend: str, on_gpu: bool) -> None:
        own = os.environ.get("SHANIDAR_LLAMA_SERVER")  # your own llama-server build (or a test double)
        exe = Path(own) if own else store.server_binary(backend)
        hdr = gguf_metadata(model_file)
        ctx = choose_ctx(model_file.stat().st_size, mmproj.stat().st_size if mmproj else 0, hdr,
                         gpu_free_mb(backend) if on_gpu else None, on_gpu)
        port = _free_port()
        cmd = [sys.executable, str(exe)] if exe.suffix == ".py" else [str(exe)]
        args = [*cmd, "-m", str(model_file), "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx),
                "-np", "1",          # one request at a time: the whole context is for it
                "--jinja",           # the model's own chat template: tool calls work as the model expects
                "--no-webui",
                "--cache-ram", str(self.CACHE_RAM_MB)]
        args += ["-ngl", "999"] if on_gpu else ["-ngl", "0"]   # every layer on the GPU, or none
        if self.threads:
            args += ["-t", str(self.threads)]
        if mmproj:
            args += ["--mmproj", str(mmproj)]
        if "embedding" in meta["caps"]:
            args += ["--embeddings"]
        key = secrets.token_hex(24)                         # never begins with a minus: that would look like an option
        if self.ISOLATED:
            args += ["--api-key", key]                         # a sandbox starts with an environment of its own
        self.key = key
        self.errors.clear()
        self.proc, url = self._spawn(args, exe, port, [model_file.parent] + ([mmproj.parent] if mmproj else []))
        self.model, self.url, self.ctx = name, url, ctx
        _KEYS.clear()                                      # only one model of ours runs at a time
        _KEYS[url] = key
        self.running_backend = backend if on_gpu else "cpu"
        deadline, least = time.monotonic() + START_TIMEOUT_S, free_ram_mb()
        while time.monotonic() < deadline:
            least = min(least, free_ram_mb())
            if (ended := self.proc.poll()) is not None:
                err = "\n".join(list(self.errors)[-8:])
                self.proc, self.model = None, None
                if self.ended or least < low_ram_mb() or any(w in err.lower() for w in _NO_RAM):
                    raise OutOfMemory(f"this PC ran out of memory while loading {name} ({least} MB were free)")
                if why := msvc.explain(ended):
                    raise (CantBegin(why) if msvc.missing() else EngineError(f"llama-server can't start: {why}"))
                raise EngineError(f"llama-server stopped while loading {name}:\n{err}")
            try:
                if httpx.get(f"{self.url}/health", timeout=2).status_code == 200:
                    self.last_used = time.monotonic()
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        self.stop()
        raise EngineError(f"{name} did not load within {START_TIMEOUT_S:.0f}s")
    def _spawn(self, args: list[str], exe: Path, port: int, model_dirs: list[Path]):
        """Start llama-server; returns (process, base URL). The OS-sandbox engine overrides this."""
        # stdout is discarded and stderr is only kept in memory (errors to report): no prompt is ever written
        # to disk by us. llama-server logs request metadata, not message content, at its default level.
        env = {**os.environ, "LLAMA_API_KEY": self.key}        # not in the command line: other users of this PC can read that
        proc = subprocess.Popen(args, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                encoding="utf-8", errors="replace", cwd=str(exe.parent),
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                **({} if os.name == "nt" else {"process_group": 0}))        # Ctrl+C is for us, not for the model
        together.end_with_this_process(proc)
        threading.Thread(target=self._drain, args=(proc,), daemon=True).start()
        return proc, f"http://127.0.0.1:{port}"

    def _drain(self, proc) -> None:
        for line in proc.stderr:
            line = line.rstrip()
            if any(w in line.lower() for w in ("error", "failed", "out of memory", "unable")):
                self.errors.append(line[:300])

    def stop(self) -> None:
        with self.lock:
            if self.proc and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(5)
            self.proc, self.model, self.url, self.ctx = None, None, None, None

    def end_now(self) -> None:
        """End the model from another thread, also while it is loading (then the lock is taken): the PC is running out of memory."""
        self.ended = True
        proc = self.proc
        if proc is not None:
            getattr(proc, "end", proc.terminate)()

    def _idle_loop(self) -> None:
        while True:
            time.sleep(5)
            self.unload_if_idle()

    def unload_if_idle(self) -> bool:
        """Free the GPU/RAM when the model hasn't been used for idle_s (never while a request is running)."""
        with self.lock:
            if (self.proc and self.busy == 0 and self.idle_s > 0
                    and time.monotonic() - self.last_used > self.idle_s):
                self.stop()
                return True
        return False

    # -- use --
    def use(self, model: str):
        """with engine.use(model) as url: ...  (kept loaded while in use)"""
        engine = self

        class _Use:
            def __enter__(self_):
                with engine.lock:
                    url = engine.ensure(model)
                    engine.busy += 1
                return url

            def __exit__(self_, *exc):
                with engine.lock:
                    engine.busy -= 1
                    engine.last_used = time.monotonic()
                return False
        return _Use()

    def status(self) -> dict:
        return {"model": self.model, "ctx": self.ctx, "url": self.url, "backend": getattr(self, "running_backend", None),
                "note": getattr(self, "note", None), "running": bool(self.proc and self.proc.poll() is None)}


_ENGINE: Engine | None = None
_ENGINE_LOCK = threading.Lock()


def engine() -> Engine:
    """The process-wide engine (one model at a time across everything in this process)."""
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            _ENGINE = Engine()
        return _ENGINE
