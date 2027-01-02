"""The desktop app's helper: Shanidar's own Python gateway and worker, controlled by the Rust app over pipes.

The app writes one JSON line per command to stdin ({"id": 1, "cmd": "start_local", "args": {...}}) and reads one line per
answer from stdout. Keys and passwords travel only through these pipes: never in an address, a log or a command line.

When the app goes away for any reason, stdin closes, and the helper stops everything and exits. On Windows the app also
holds it (and the model engine it starts) in a job object, so even a killed helper leaves nothing running.
"""
import ipaddress
import json
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit


SPEED_LIB = {"win32": "shanidar_speed.dll", "darwin": "libshanidar_speed.dylib"}.get(sys.platform, "libshanidar_speed.so")


def prepare(home: Path) -> None:
    """Point Shanidar at the app's own folders. Call before importing anything else from `shanidar`: it reads its
    settings on import. Set outright, so a SHANIDAR_* variable from a terminal can't aim the app at another gateway."""
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name in [k for k in os.environ if k.startswith("SHANIDAR_")]:
        del os.environ[name]
    os.environ.update(SHANIDAR_DATA=str(home / "gateway"), SHANIDAR_RUNNER_HOME=str(home / "runner"),
                      SHANIDAR_WORKER_HOME=str(home / "worker"), SHANIDAR_OPEN_SIGNUP="0",
                      SHANIDAR_MODEL_BACKEND="shanidar")   # prototype: our own engine only, so closing the app frees it
    if os.name == "nt":
        _no_console_windows()
    from shanidar.runner import store
    from shanidar.worker import probe
    if store.pick_backend() == "cuda":        # Vulkan: a 39 MB engine instead of about 760 MB, and it works on NVIDIA too
        os.environ["SHANIDAR_LLAMA_BACKEND"] = "vulkan"
    speed = Path(getattr(sys, "_MEIPASS", "")) / SPEED_LIB
    if speed.is_file():                       # faster Knowledge search; without it Python does the same, slower
        os.environ["SHANIDAR_SPEED_LIB"] = str(speed)
    # Prototype limits: no Docker jobs and no Ollama. Containers and Ollama's models would outlive the app.
    probe.docker_info = lambda: None
    probe._ollama_tags = lambda: None


def _no_console_windows() -> None:
    """A windowed app has no console, so each helper it starts (nvidia-smi, ...) would flash one up."""
    start = subprocess.Popen.__init__

    def quiet(self, *a, **kw):
        kw["creationflags"] = kw.get("creationflags", 0) | subprocess.CREATE_NO_WINDOW
        start(self, *a, **kw)
    subprocess.Popen.__init__ = quiet


# ---------- "Use AI on this PC" ----------
# The page may load and contact only the gateway it came from, so it can't fetch anything (fonts, say) from outside.
PAGE_RULES = ("default-src 'self' 'unsafe-inline' data: blob:; connect-src 'self'; object-src 'none'; "
              "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")


class Gateway:
    """A Shanidar gateway for this PC only: 127.0.0.1, on a free port."""

    def __init__(self, home: Path):
        self.home, self.server, self.url, self.thread = home / "gateway", None, None, None

    def start(self, port: int | None = None, timeout: float = 30) -> int:
        import uvicorn
        from shanidar.coordinator.app import create_app
        os.environ["SHANIDAR_PLACE"] = "this_pc"        # the page then says "Saved on this PC", not "on this group's server"
        app = create_app(self.home)

        @app.middleware("http")
        async def rules(request, call_next):
            r = await call_next(request)
            r.headers["Content-Security-Policy"] = PAGE_RULES
            return r
        sock = _listen(port)
        port = sock.getsockname()[1]
        # The worker's open request for work would hold the server for up to 20 s when we close it, so it gets one second.
        self.server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False, timeout_graceful_shutdown=1))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [sock]}, daemon=True)
        self.thread.start()
        until = time.monotonic() + timeout
        while not self.server.started:
            if not self.thread.is_alive() or time.monotonic() > until:
                raise RuntimeError("Shanidar's gateway did not start. The app's log has the details.")
            time.sleep(0.05)
        from shanidar.coordinator import training
        training.switch_group(app.state.db.conn, on=False, remove_marks=True)      # only this person and their own PC: nothing to share or ask
        self.url = f"http://127.0.0.1:{port}"
        return port

    def key(self) -> str:
        return (self.home / "admin.key").read_text(encoding="utf-8").strip()

    def stop(self) -> None:
        if self.server:
            self.server.should_exit = True
            self.thread.join(3)
            print("[gateway] " + ("still busy" if self.thread.is_alive() else "closed"))
        self.server = self.url = None


def _listen(port: int | None) -> socket.socket:
    """Last time's port if it's free (the page keeps its settings per address), otherwise any free one. The socket is
    handed over open, so nothing else can take the port in between."""
    for p in (port, 0) if port else (0,):
        s = socket.socket()
        if os.name == "nt":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            s.bind(("127.0.0.1", p))
            return s
        except OSError:
            s.close()
    raise RuntimeError("no free port on this PC")


# ---------- the worker ----------
class MemoryStops:
    """When, in the last 24 hours, this PC ran out of memory and which model was closed for it. Only that is kept, in one small file,
    for the note to the PC's owner. Whatever is wrong with the file, the helper works on: then there is just no note."""
    DAY = 86400

    def __init__(self, file: Path):
        self.file, self.lock, self.list = file, threading.Lock(), []
        try:
            for at, model in json.loads(file.read_text(encoding="utf-8")):
                self.list.append((float(at), str(model)[:200] if model else None))
        except (OSError, ValueError, TypeError, RecursionError):
            self.list = []

    def _save(self) -> None:
        try:
            if self.list:
                self.file.parent.mkdir(parents=True, exist_ok=True)
                self.file.write_text(json.dumps(self.list), encoding="utf-8")
            else:
                self.file.unlink(missing_ok=True)
        except OSError as e:
            print(f"[memory] note not saved: {e}")

    def _drop_old(self) -> bool:
        t = time.time()
        fresh = [s for s in self.list if t - self.DAY < s[0] <= t + 60]      # not from the future either: the clock may have been set back
        changed, self.list = len(fresh) != len(self.list), fresh[-100:]
        return changed

    def add(self, model: str | None) -> None:
        with self.lock:
            self.list.append((time.time(), model))
            self._drop_old()
            self._save()

    def forget(self) -> None:
        with self.lock:
            self.list = []
            self._save()

    def view(self) -> dict:
        with self.lock:
            if self._drop_old():
                self._save()
            at, model = self.list[-1] if self.list else (None, None)
            return {"memory_stops_24h": len(self.list), "last_memory_stop_at": at, "last_memory_stop_model": model}


PERSONAL = "Personal PC"      # every member can read the list of computers, and a PC's own name often holds a person's name


class PC:
    """This PC as a worker. In a group it works for its owner alone ("own") until they choose to share it ("share")."""

    def __init__(self, home: Path):
        self.home, self.worker, self.thread, self.error, self.starting, self.use = home, None, None, None, False, None
        self.cancelled = threading.Event()
        self.memory_stops = MemoryStops(home / "memory-stops.json")

    def start(self, url: str, name: str, key: str, code: str | None = None, use: str = "own") -> None:
        if self.starting or self.running:
            return
        self.error, self.starting, self.use = None, True, use
        self.cancelled = threading.Event()              # each start has its own, so stopping one can't be undone by the next
        self.thread = threading.Thread(target=self._run, args=(url, name, key, code, use == "share", self.cancelled), daemon=True)
        self.thread.start()

    def _run(self, url, name, key, code, share, cancelled) -> None:
        import httpx
        from shanidar.worker import agent
        from shanidar.worker.limits import LiveLimits

        class OnlyMine(LiveLimits):
            """Not left to limits.json: a missing or broken file there would mean "share"."""

            def get(self):
                return replace(super().get(), only_my_jobs=True)
        agent.LiveLimits = LiveLimits if share else OnlyMine

        pc = self

        class AppWorker(agent.Worker):
            def cleanup_orphans(self):
                """No Docker here: another worker's containers on this PC could have the same name."""

            def run(self):
                # Tell the group what this PC does now before asking for work. Otherwise, after "share" becomes "own", it would
                # go on offering us other people's questions for some seconds, only for us to hand them back.
                try:
                    self.latest_caps, self.caps_unsent = self.caps(), True
                    self.heartbeat_once()
                except Exception as e:
                    print(f"[caps] {e}")
                super().run()

            def run_job(self, job):
                if self.stop.is_set():      # stopped while it was asking for work: hand it straight back
                    self.http.post(f"/worker/jobs/{job['id']}/release", json={"error": "the PC stopped sharing"})
                    return
                spec = job.get("spec")
                self.asked_for = str(spec.get("model") or "")[:200] or None if isinstance(spec, dict) else None
                super().run_job(job)

            def rest(self, ctx):
                """The worker calls this each time it has closed a model because memory ran out."""
                super().rest(ctx)
                try:                            # only a note for the owner: the worker goes on without it
                    if pc.worker is self:
                        pc.memory_stops.add(self.asked_for)
                except Exception as e:
                    print(f"[memory] no note: {type(e).__name__}: {e}")
        try:
            w = AppWorker(url, self.home, name, key, None, ["echo", "chat", "embed", "pull"], share, join_code=code)
            if cancelled.is_set():
                return                      # "stop" was pressed while it was starting: it never asks for work
            self.worker = w
            self._remember_name(w.id, name)
        except SystemExit as e:             # e.g. a wrong or used join code
            self.error = str(e)
        except httpx.HTTPError as e:
            self.error = f"Could not reach {url}: {type(e).__name__}"
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.starting = False
        if self.error:
            return
        try:
            w.run()
        finally:
            if self.worker is w:
                self.worker = None

    @property
    def running(self) -> bool:
        return bool(self.worker and not self.worker.stop.is_set())

    def _registered(self, url: str) -> dict:
        try:
            cfg = json.loads((self.home / "worker.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return cfg if cfg.get("token") and cfg.get("url") == url.rstrip("/") else {}

    def _remember_name(self, worker_id: int, name: str) -> None:
        """The group learns a PC's name once, when it joins. Kept here, so the settings show what the group really sees."""
        file = self.home / "name.json"
        try:
            if json.loads(file.read_text(encoding="utf-8"))["id"] == worker_id:
                return
        except (OSError, ValueError, KeyError, TypeError):
            pass
        try:
            file.write_text(json.dumps({"id": worker_id, "name": name}), encoding="utf-8")
        except OSError as e:
            print(f"[name] not saved: {e}")

    def name(self, url: str) -> str | None:
        """What the group calls this PC. None: it hasn't joined."""
        cfg = self._registered(url)
        if not cfg:
            return None
        try:
            kept = json.loads((self.home / "name.json").read_text(encoding="utf-8"))
            if kept["id"] == cfg.get("worker_id"):
                return str(kept["name"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return platform.node()[:64]

    def joined(self, url: str) -> bool:
        """With a join code, so the person who runs the group agreed to it. (Own use needs only an account.)"""
        cfg = self._registered(url)
        return bool(cfg.get("user") or cfg.get("trusted")) or bool(cfg) and self.approved()

    def approved(self) -> bool | None:
        """Does the group's host agree that this PC works for others? None: the group hasn't said."""
        return self._answer()[0]

    def _answer(self) -> tuple[bool | None, bool]:
        """(approved, said no). Not approved is either "not answered yet" or the host's no."""
        if self.worker and self.worker.approved is not None:
            return self.worker.approved, self.worker.said_no
        try:
            told = json.loads((self.home / "approval.json").read_text(encoding="utf-8"))
            return told.get("approved"), bool(told.get("said_no"))
        except (OSError, ValueError, AttributeError):
            return None, False

    def leave(self, url: str) -> None:
        """Take this PC out of the group's list before it joins again with a code."""
        import httpx
        cfg = self._registered(url)
        if cfg:
            try:
                httpx.post(f"{url}/worker/leave", headers={"Authorization": f"Bearer {cfg['token']}"}, timeout=10)
            except httpx.HTTPError:
                pass
            for name in ("worker.json", "approval.json", "name.json"):
                (self.home / name).unlink(missing_ok=True)
        self.memory_stops.forget()

    def pause(self, on: bool) -> None:
        from shanidar.worker.agent import paused_flag
        self.home.mkdir(parents=True, exist_ok=True)
        flag = paused_flag(self.home)
        flag.touch() if on else flag.unlink(missing_ok=True)

    def paused(self) -> bool:
        return (self.home / "paused").exists()

    def view(self) -> dict:
        w = self.worker
        caps = (w.latest_caps or {}) if w else {}
        approved, said_no = self._answer()
        return {"use": self.use, "approved": approved, "said_no": said_no, "starting": self.starting, "on": self.running,
                "paused": self.paused(), "error": self.error,
                "busy": bool(w and w.current_job), "in_use": bool(w and w.auto_reason),
                "low_memory": bool(w and w.low_memory_reason), "sandbox": caps.get("isolation_ai"), **self.memory_stops.view()}

    def models_changed(self) -> None:
        if self.worker:
            self.worker.caps_dirty = True

    def stop(self) -> None:
        """At once, also in the middle of starting. Then nothing of the old start is left to disturb the next one."""
        self.cancelled.set()
        until = time.monotonic() + 30
        while self.starting and time.monotonic() < until:       # it ends by itself, or has become the worker stopped below
            time.sleep(0.05)
        w = self.worker
        if w:
            w.lost_jobs.add(w.current_job)  # makes a running job stop at its next check
            w.stop.set()
        self.worker = None
        self.error = None
        stop_engines()


def stop_engines() -> None:
    from shanidar.runner import engine
    from shanidar.runner.ossandbox import engine as os_engine
    for e in (engine._ENGINE, os_engine._ENGINE):
        if e:
            e.stop()


# ---------- models ----------
RUNTIME = "microsoft-runtime"      # not a model: the page with the part of Windows that models need (shanidar/runner/msvc.py)


class Cancelled(Exception):
    pass


class Models:
    """The catalogue: what's here, what fits, and one download at a time. A stopped download carries on later."""

    def __init__(self, changed=lambda: None):
        self.changed, self.job, self.cancel = changed, None, threading.Event()

    def list(self) -> list[dict]:
        import psutil
        from shanidar.runner import catalog, store
        ram, free = psutil.virtual_memory().total, self.free_disk()
        out = []
        for name, m in catalog.MODELS.items():
            size = sum(f["size"] for f in m["files"])
            out.append({"name": name, "size": size, "license": m["license"], "caps": m["caps"],
                        "installed": bool(store.installed(name)), "roomy": size * 1.2 < ram - 3 * 2**30,
                        "disk_ok": free > size + 2 * 2**30, "source": "catalogue", "shared": True, "sandboxed": False})
        out += [{**store.view(m), "installed": True, "roomy": True, "disk_ok": True}
                for m in store.list_models() if m["name"] not in catalog.MODELS]
        return out

    @staticmethod
    def look_up(text: str, a_file: bool = False) -> dict:
        """What a model is, before anything is downloaded. A file only ever comes from the app's own file picker."""
        from shanidar.runner import sources
        try:
            found = sources.look_up(text, allow_file=a_file)
        except sources.SourceError as e:
            return {"error": str(e)}
        if a_file and found["source"] != "file":
            return {"error": "That is not a file on this PC."}
        keep = ("name", "source", "size", "license", "caps", "quant", "why", "fits", "choices", "warnings", "problem", "lookup_id",
                "will_verify", "will_sandbox", "repo", "architecture", "context_length")
        return {k: found.get(k) for k in keep}         # not the links: they can hold a secret

    @staticmethod
    def can_chat() -> bool:
        from shanidar.runner import store
        return any("completion" in m["caps"] for m in store.list_models())

    @staticmethod
    def free_disk() -> int:
        from shanidar.runner import store
        store.HOME.mkdir(parents=True, exist_ok=True)
        return shutil.disk_usage(store.HOME).free

    @staticmethod
    def page(name: str) -> str | None:
        """Where a model comes from, with its licence. Never an address the page made up."""
        from shanidar.runner import catalog, msvc, sources
        if name == RUNTIME:
            return msvc.INSTALLER
        m = catalog.MODELS.get(name)
        if not m and sources.REPO.fullmatch(repo := name.removeprefix("hf.co/").split(":")[0]) and name.startswith("hf.co/"):
            m = {"repo": repo}
        return f"{catalog.HF}{m['repo']}" if m else None

    @staticmethod
    def engine_size() -> int:
        """What the first download adds for the engine itself (0 once it's here)."""
        from shanidar.runner import catalog, store
        backend = store.pick_backend()
        if store.server_installed(backend):
            return 0
        return sum(size for _, size, _ in catalog.LLAMA_BUILDS.get((store.host_key(), backend), []))

    def download(self, name: str, lookup_id: str | None = None) -> str | None:
        """A model from our catalogue, or exactly what was looked up."""
        from shanidar.runner import catalog, sources
        found = None
        if lookup_id:
            try:
                found = sources.looked_up(lookup_id)
            except sources.SourceError as e:
                return str(e)
            name = found["name"]
        elif name not in catalog.MODELS:
            return "Look that model up first."
        if self.job and self.job["state"] == "downloading":
            return "Another download is still running."
        self.cancel.clear()
        self.job = {"model": name, "state": "downloading", "what": "engine", "done": 0, "total": 0, "error": None}
        threading.Thread(target=self._download, args=(name, self.job, found), daemon=True).start()
        return None

    def _download(self, name: str, job: dict, found: dict | None) -> None:
        from shanidar.runner import store

        def progress(done, total):
            if self.cancel.is_set():
                raise Cancelled
            job.update(done=done, total=total)
        try:
            store.server_binary(progress=progress)
            job.update(what="model", done=0, total=0)
            store.pull(name, progress, found)
            job["state"] = "done"
            self.changed()
        except Cancelled:
            job["state"] = "stopped"
        except Exception as e:
            job.update(state="failed", error=str(e)[:300])

    def remove(self, name: str) -> None:
        from shanidar.runner import store
        stop_engines()
        store.remove(name)
        self.changed()


# ---------- "Join a group" ----------
def group_url(text: str) -> tuple[str | None, str | None]:
    """(address, problem). Accepts what people type: 'lab.example.org', 'http://10.0.0.5:8000/'."""
    text = text.strip()
    if "://" not in text:
        text = "https://" + text
    try:
        u = urlsplit(text)
        port = "" if u.port in (None, {"http": 80, "https": 443}.get(u.scheme)) else f":{u.port}"
    except ValueError:
        return None, "That address doesn't look right."
    if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password or " " in text:
        return None, "That address doesn't look right. It should look like https://lab.example.org"
    host = f"[{u.hostname}]" if ":" in u.hostname else u.hostname
    return f"{u.scheme}://{host.lower()}{port}", None


SYSTEM = {"Darwin": "macOS"}.get(platform.system(), platform.system())      # for the list of logins. Not the computer's name: a group's server would keep it


def sign_in(url: str, name: str, password: str, invite: str | None = None, new: bool = False, client: str = "program") -> tuple[str | None, str | None]:
    """(key, problem). The password goes to the group's gateway only, and is never stored."""
    import httpx
    body = {"name": name, "password": password, "client": client, "label": f"Shanidar app on {SYSTEM}", **({"invite": invite} if new and invite else {})}
    try:
        r = httpx.post(f"{url}/auth/{'signup' if new else 'login'}", json=body, timeout=20)
    except httpx.HTTPError:
        return None, f"Nothing answered at {url}. Check the address and that you're on the right network."
    try:
        out = r.json()
        if r.status_code == 200 and isinstance(out.get("api_key"), str):
            return out["api_key"], None
        detail = out.get("detail")
    except (ValueError, AttributeError):
        return None, f"{url} answered, but it isn't a Shanidar group."
    if r.status_code == 401:
        return None, "Wrong name or password."
    if isinstance(detail, str):
        return None, detail[:200]
    return None, "Use 2 to 32 letters or digits for the name, without spaces, and 8 or more characters for the password."


HTTP_WARNING = ("This address starts with http://, not https://. Your password and your chats would travel unprotected, so other people "
                "on the network between you and the group could read or change them. Continue only if you trust that network.")
TAILSCALE = (ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48"))


def private_way(url: str) -> bool:
    """Is what we send protected on the way? With https, inside this PC, or through Tailscale, which encrypts by itself."""
    u = urlsplit(url)
    if u.scheme == "https":
        return True
    try:
        found = {ipaddress.ip_address(a[4][0].split("%")[0]) for a in socket.getaddrinfo(u.hostname, u.port or 80, type=socket.SOCK_STREAM)}
    except (OSError, ValueError):
        return False
    return bool(found) and all(a.is_loopback or _through_tailscale(a) for a in found)


def _through_tailscale(to) -> bool:
    """Would this PC really send to `to` through Tailscale? Other networks use 100.64.0.0/10 too, so its address proves nothing.
    The system says which of our own addresses it would send from (nothing is sent), and that must be on Tailscale's adapter."""
    import psutil
    if not any(to in n for n in TAILSCALE):
        return False
    try:
        with socket.socket(socket.AF_INET6 if to.version == 6 else socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((str(to), 9))
            ours = ipaddress.ip_address(s.getsockname()[0].split("%")[0])
    except (OSError, ValueError):
        return False
    if not any(ours in n for n in TAILSCALE):
        return False
    for name, addresses in psutil.net_if_addrs().items():
        if name.lower().startswith("tailscale") or (sys.platform == "darwin" and name.startswith("utun")):
            if any(a.address.split("%")[0] == str(ours) for a in addresses):
                return True
    return False


def reachable(url: str) -> bool:
    import httpx
    try:
        return httpx.get(f"{url}/health", timeout=6).json().get("ok") is True
    except (httpx.HTTPError, ValueError, AttributeError):
        return False


# ---------- commands ----------
class Helper:
    """Public methods are the commands. Each returns something JSON can hold; an exception becomes {"error": ...}."""

    def __init__(self, home: Path):
        self._home, self._gateway, self._pc = home, Gateway(home), None
        self._models = Models(lambda: self._pc and self._pc.models_changed())
        self._ready = threading.Lock()
        self._runtime = (-9.0, "")                      # when we last looked for that part of Windows, and the sentence if it's missing (None: it's there)
        self._prepared = False

    def _need_shanidar(self) -> None:
        """Load Shanidar's code only when it's used: someone who only opens a group's page never pays for it."""
        with self._ready:
            if not self._prepared:
                prepare(self._home)
                self._prepared = True

    def start_local(self, port: int | None = None) -> dict:
        self._need_shanidar()
        if not self._gateway.url:
            self._gateway.start(port)
        key = self._gateway.key()
        if not self._pc:
            self._pc = PC(self._home / "worker" / "local")
        self._pc.pause(False)
        self._pc.start(self._gateway.url, "This PC", key)
        self._check_sandbox()
        if self._models.can_chat():
            self._wait_for_model(key)
        return {"url": self._gateway.url, "key": key, "can_chat": self._models.can_chat()}

    def _wait_for_model(self, key: str, timeout: float = 12) -> None:
        """This PC tells its gateway about a new model some seconds after the download. Opened before that, the page says there is none."""
        import httpx
        until = time.monotonic() + timeout
        while time.monotonic() < until and not self._pc.error:
            try:
                r = httpx.get(f"{self._gateway.url}/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=3).json()
                if any(m["id"].startswith("local/") for m in r["data"]):
                    return
            except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
                pass
            time.sleep(0.2)

    @staticmethod
    def _check_sandbox() -> None:
        """Models from outside the catalogue need the sandbox, and its first check is slow (the antivirus reads this program
        first). Do it in the background now, not when someone is waiting for an answer."""
        from shanidar.runner import ossandbox
        threading.Thread(target=ossandbox.status, daemon=True).start()

    def sign_in(self, address: str, name: str, password: str, invite: str = "", new: bool = False,
                accept_http: bool = False) -> dict:
        url, problem = group_url(address)
        if not problem and not accept_http and not private_way(url):
            return {"ask": HTTP_WARNING}               # nothing has been sent yet
        if not problem:
            key, problem = sign_in(url, name.strip(), password, invite.strip(), new)
        if problem:
            return {"error": problem}
        # The page gets a login of its own, so "Sign out" there ends only the page and not this PC's place in the group.
        # Without one (the server is slow, say) the page simply asks for name and password.
        return {"url": url, "key": key, "page_key": sign_in(url, name.strip(), password, client="browser")[0] or ""}

    def reachable(self, url: str) -> bool:
        return reachable(url)

    def use_pc(self, url: str, key: str, use: str, code: str = "", name: str = "") -> dict:
        """In a group: "off", "own" (only the owner's jobs) or "share"."""
        self._need_shanidar()
        pc = self._pc or PC(self._home / "worker" / "group")
        code, name = code.strip(), name.strip()[:64]
        called = pc.name(url)
        rename = use == "share" and bool(name) and called not in (None, name)
        if pc.use == use and not code and not rename and (pc.running or pc.starting):
            return {}
        if rename and not code and pc.approved() is False and pc._answer()[1]:       # joining again would ask the host a second time
            return {"error": f"The host said no to this PC, so its name in the group stays {called}."}
        self._pc = pc
        pc.stop()                                       # at once: someone else's question must not go on after "own" or "off"
        if use not in ("own", "share"):
            pc.use = None
            return {}
        if rename or use == "share" and code and not pc.joined(url):
            pc.leave(url)                               # it joins again, with the name or code. Without a code, the host has to approve it
        pc.pause(False)
        pc.start(url, name if use == "share" and name else PERSONAL, key, code or None if use == "share" else None, use)
        self._check_sandbox()
        return {}

    def pause(self, on: bool) -> None:
        if self._pc:
            self._pc.pause(bool(on))

    def state(self, url: str = "") -> dict:
        self._need_shanidar()
        group = PC(self._home / "worker" / "group")
        called, joined = (group.name(url), group.joined(url)) if url else (None, False)
        return {"models": self._models.list(), "engine_size": self._models.engine_size(),
                "free_disk": self._models.free_disk(), "download": self._models.job, "pc_name": platform.node()[:64] if called is None or called == PERSONAL and not joined else called,
                "pc": self._pc.view() if self._pc else None, "can_chat": self._models.can_chat(),
                "joined": joined, "cant_run": self._cant_run()}

    def _cant_run(self) -> dict | None:
        """Why no model can run on this PC, with the address that helps. Once the part is there, nobody looks again."""
        from shanidar.runner import msvc
        at, why = self._runtime
        if why is not None and time.monotonic() - at > 3:       # the page asks every second; PATH may lead to slow folders
            why = msvc.problem()
            self._runtime = (time.monotonic(), why)
        return {"text": why, "url": msvc.INSTALLER} if why else None

    def look_up(self, text: str) -> dict:
        self._need_shanidar()
        return self._models.look_up(text)

    def look_up_file(self, path: str) -> dict:
        """Only the app sends this, with the path its file picker gave. The settings page has no way to name a path."""
        self._need_shanidar()
        return self._models.look_up(path, a_file=True)

    def download(self, name: str = "", lookup_id: str = "") -> dict:
        self._need_shanidar()
        return {"error": self._models.download(name, lookup_id or None)}

    def share_model(self, name: str, on: bool) -> None:
        """May a model from outside the catalogue answer other people? Its owner decides here, not the group's page."""
        from shanidar.runner import store
        store.set_shared(name, bool(on))
        self._models.changed()

    def stop_download(self) -> None:
        self._models.cancel.set()

    def remove_model(self, name: str) -> None:
        self._models.remove(name)

    def model_page(self, name: str) -> str | None:
        return self._models.page(name)

    def stop(self) -> None:
        """For "Change how I use Shanidar": nothing runs any more, and this PC is out of its group."""
        pc = self._pc or PC(self._home / "worker" / "group")
        self._end()
        pc.memory_stops.forget()

    def _end(self) -> None:
        """Back to nothing running."""
        self._models.cancel.set()
        self._gateway.stop()                            # first: stopping the worker waits for a model that is still loading
        if self._pc:
            self._pc.stop()
            self._pc = None


def main() -> None:
    from shanidar import frozen
    frozen.start()                          # first: in the packaged app this program is also the Python inside the sandbox
    if len(sys.argv) != 2:
        raise SystemExit("This is a part of the Shanidar app. Open Shanidar instead.")
    home = Path(sys.argv[1]).resolve()
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    commands, answers = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr = open(home / "helper.log", "w", encoding="utf-8", errors="replace", buffering=1)
    helper, writing = Helper(home), threading.Lock()

    def answer(msg: dict) -> None:
        out = {"id": msg.get("id")}
        try:
            cmd = str(msg.get("cmd"))
            if cmd.startswith("_") or not hasattr(Helper, cmd):
                raise ValueError("no such command")
            out["ok"] = getattr(helper, cmd)(**(msg.get("args") or {}))
        except Exception as e:
            out["error"] = str(e)[:300] or type(e).__name__
            print(f"[{msg.get('cmd')}] {type(e).__name__}: {e}")
        with writing:
            try:
                answers.write(json.dumps(out).encode() + b"\n")
                answers.flush()
            except OSError:
                pass                                    # the app is gone; the closed stdin ends us
    leaving = threading.Lock()

    def leave() -> None:
        with leaving:                                   # never given back: a signal and the closed pipe often come together
            threading.Timer(5, os._exit, (0,)).start()  # never hang on the way out
            try:
                helper._end()
            finally:
                os._exit(0)                             # threads still waiting for work must not keep us alive
    # On a thread of its own, because Python runs this in the middle of whatever the main thread is doing.
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=leave, daemon=True).start())
    for line in commands:                               # ends when the app quits, crashes or is killed
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        threading.Thread(target=answer, args=(msg,), daemon=True).start()
    leave()


if __name__ == "__main__":
    main()
