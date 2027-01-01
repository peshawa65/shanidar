"""Worker agent: registers this machine, keeps a heartbeat, pulls jobs and runs them.

First run:  uv run python -m shanidar.worker.agent --name laptop --api-key <your key>
Later runs: uv run python -m shanidar.worker.agent        (token is remembered in the worker home dir)
Pause:      uv run shanidar worker pause   (stops taking new jobs; batch jobs checkpoint and go back to the queue)
Auto-pause: add --auto-pause to yield whenever the owner uses keyboard/mouse or another program uses the GPU
"""
import argparse
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import httpx

from shanidar import config, plain
from shanidar.worker import idle, memguard, probe, window
from shanidar.worker.limits import Limits, LiveLimits, apply_to_caps, within_hours
from shanidar.worker.runners import RUNNERS, JobError, Released, close_model, warm_up
from shanidar.worker.window import say

HOME = Path(os.environ.get("SHANIDAR_WORKER_HOME", Path.home() / ".shanidar" / "worker"))
CAPS_REFRESH_S = 60.0
MODEL_JOB_TYPES = ("chat", "embed")   # same list as the coordinator's scheduler.MODEL_JOB_TYPES
# well inside the lease TTL, so a slow coordinator leaves room for retries before the lease expires
HEARTBEAT_TIMEOUT_S = max(2.0, config.LEASE_TTL_S / 3)


def write_private(path: Path, text: str) -> None:
    """Write a secret (worker token, API key) readable by the owner only (0600 on Linux/macOS; on Windows
    the file inherits the user profile's private permissions). Created with that mode, so it's never
    briefly readable by others."""
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    if os.name != "nt":
        os.chmod(path, 0o600)  # an existing file keeps its old mode with O_CREAT: tighten it too


def remove_workdir(d: Path, tries: int = 5) -> bool:
    """Delete a job's folder (its input, checkpoint and output). On Windows Docker Desktop can hold a bind
    mount for a moment after the container exits, so retry briefly. True if it is gone."""
    for i in range(tries):
        shutil.rmtree(d, ignore_errors=True)
        if not d.exists():
            return True
        time.sleep(0.2 * (i + 1))
    print(f"[cleanup] could not delete {d} yet; it is retried when the worker next starts")
    return False


def home_tag(home: Path) -> str:
    """Marks what belongs to the worker in this folder. Worker ids don't: each coordinator counts from 1, and one PC can be
    in two groups."""
    return hashlib.sha256(os.path.normcase(str(Path(home).resolve())).encode()).hexdigest()[:12]


def paused_flag(home: Path = HOME) -> Path:
    return home / "paused"


KINDS = {"chat": "an AI answer", "embed": "preparing texts for a search", "batch": "a program in the sandbox", "pull": "a model on this PC", "echo": "a test"}


class JobContext:
    def __init__(self, worker: "Worker", job: dict):
        self.w, self.job_id, self.worker_id, self.attempt = worker, job["id"], worker.id, job["attempts"]
        self.requirements = job.get("requirements") or {}
        caps = getattr(worker, "latest_caps", None) or {}
        self.isolation, self.vm_runtime = caps.get("isolation"), caps.get("vm_runtime")
        self.caps = caps                                   # the sandboxed engine reads isolation / GPU support
        self.limits = worker.limits() if hasattr(worker, "limits") else None
        # someone else's job on a PC the platform doesn't trust: agent code must stay inside a VM sandbox
        self.tag = home_tag(worker.home)
        # Who asked is only the coordinator's word, so its host could ask in the owner's name. The PC's own setting decides.
        self.may_manage_models = bool(getattr(worker, "trusted", False) or getattr(self.limits, "manage_models_from_group", False))
        self.owner_job = bool(job.get("owner_job"))
        self.needs_vm_here = not (getattr(worker, "trusted", False) or job.get("owner_job"))
        self.wants_gpu = bool((job.get("spec") or {}).get("gpu")) if isinstance(job.get("spec"), dict) else False
        self.cpu_score = (worker.bench or {}).get("cpu_score", 1.0)
        self.workdir = worker.home / "jobs" / str(job["id"])
        self.workdir.mkdir(parents=True, exist_ok=True)

    def log(self, text: str) -> None:
        """A job log line (may be job content, e.g. a program's output): sent to the coordinator only. It is
        never printed or written here, so nothing about the job stays on this PC (see docs/isolation.md)."""
        try:
            self.w.http.post(f"/worker/jobs/{self.job_id}/log", json={"text": text}, timeout=10)
        except Exception:
            pass

    def stream(self, delta: str) -> None:
        """Live partial output (chat tokens) so the user sees the answer being written."""
        try:
            self.w.http.post(f"/worker/jobs/{self.job_id}/stream",
                             json={"attempt": self.attempt, "delta": delta}, timeout=10)
        except Exception:
            pass

    def progress(self, info: dict) -> None:
        """Structured progress (e.g. a model download) shown to the user while the job runs."""
        try:
            self.w.http.post(f"/worker/jobs/{self.job_id}/progress", json=info, timeout=10)
        except Exception:
            pass

    def models_changed(self) -> None:
        """A model was added: re-advertise capabilities on the next heartbeat instead of within a minute."""
        self.w.caps_dirty = True

    def may_use_gpu(self) -> bool:
        """For any program in a container: only if this PC's owner allows it at this moment (limits.json). Also for the owner's own, because who asked is
        only the server's word. `trusted` was written down when this PC registered, and nothing the server says later changes it."""
        lim = self.w.limits() if hasattr(self.w, "limits") else Limits()
        return lim.use_gpu and (bool(getattr(self.w, "trusted", False)) or lim.gpu_for_programs)

    def should_stop(self) -> bool:
        if self.wants_gpu and not self.may_use_gpu():        # taken back while it runs: save, and back to the queue
            return True
        # the owner is back: other people's long jobs save and go back to the queue; the owner's own carry on
        return (self.w.paused or self.job_id in self.w.lost_jobs or self.job_id in getattr(self.w, "memory_stops", ())
                or (getattr(self.w, "auto_reason", None) is not None and not self.owner_job))

    def upload_checkpoint(self, data: bytes) -> None:
        r = self.w.http.put(f"/worker/jobs/{self.job_id}/checkpoint", content=data,
                            headers={"Content-Type": "application/octet-stream"}, timeout=120)
        r.raise_for_status()

    def download_checkpoint(self) -> bytes | None:
        r = self.w.http.get(f"/worker/jobs/{self.job_id}/checkpoint", timeout=120)
        return r.content if r.status_code == 200 else None


WAITING = ("waiting for the host's approval: until then this PC works only for you. Ask the person who runs the group, or leave and "
           "join again with a join code")
NO_GPU = "programs may not use this PC's graphics card"
SAID_NO = "the host said no: this PC works only for you. Only the person who runs the group can change that"


class Worker:
    approved: bool | None = None     # does the group's host agree that this PC works for others? None: not told yet
    said_no: bool = False            # it doesn't, and that is the host's answer: nothing to wait for
    auto_reason: str | None = None   # why only the owner's own jobs run right now (they are using the PC), or None

    def __init__(self, url: str, home: Path, name: str | None, api_key: str | None,
                 use_gpu: bool | None, job_types: list[str] | None, auto_pause: bool, join_code: str | None = None):
        self.url, self.home = url.rstrip("/"), home.resolve()  # docker bind mounts need absolute paths
        self.live_limits = LiveLimits(self.home)   # the owner's limits.json (CPUs, RAM, GPU, hours)
        self.use_gpu, self.job_types, self.auto_pause = use_gpu, job_types, auto_pause
        self.http = httpx.Client(base_url=self.url, timeout=httpx.Timeout(70, connect=5))
        self.stop = threading.Event()
        self.current_job: int | None = None
        self.lost_jobs: set[int] = set()
        self.auto_reason: str | None = None
        self.caps_dirty = False
        self.guard: memguard.Guard | None = memguard.Guard(idle.total_ram_mb())
        self.running: JobContext | None = None      # the model job that works now
        self.memory_stops: set[int] = set()         # jobs whose model was closed because memory ran out
        self.low_memory_reason: str | None = None  # set while free RAM is under SHANIDAR_MIN_FREE_RAM_MB
        self.latest_caps: dict | None = None   # last probe result; sent with the next heartbeat when new
        self.caps_unsent = False
        self._caps_lock = threading.Lock()
        self.home.mkdir(parents=True, exist_ok=True, mode=0o700)  # settings + secrets: owner only
        cfg_path = self.home / "worker.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        if cfg.get("url") != self.url:
            cfg = {}  # different coordinator: register again
        # Owner's choices persist across restarts unless overridden on the command line.
        if use_gpu is None:
            self.use_gpu = cfg.get("use_gpu", True)
        if job_types is None:
            self.job_types = cfg.get("job_types")
        # Speed benchmark: measured on first start and re-measured weekly (hardware rarely changes).
        self.bench = cfg.get("bench")
        if not self.bench or time.time() - self.bench.get("measured_at", 0) > 7 * 86400:
            say("Measuring how fast this PC is (2 seconds)…")
            self.bench = probe.benchmark()
        if not cfg.get("token"):
            if join_code:
                cfg = self._join(join_code, name or ask_name(), api_key)
            else:
                if not (name and api_key):
                    raise SystemExit("First run needs --join CODE (volunteers), or --name and --api-key "
                                     "(or SHANIDAR_API_KEY) to register.")
                r = self.http.post("/workers/register", json={"name": name, "caps": self.caps()},
                                   headers={"Authorization": f"Bearer {api_key}"})
                r.raise_for_status()
                cfg = {"url": self.url, **r.json()}
                say("This PC is in the group now" + ("." if cfg["trusted"] else ", as a volunteer's PC."))
        cfg.update(use_gpu=self.use_gpu, job_types=self.job_types, bench=self.bench)
        write_private(cfg_path, json.dumps(cfg, indent=2))  # holds this PC's worker token
        self.id, self.token = cfg["worker_id"], cfg["token"]
        self.trusted = bool(cfg.get("trusted"))
        self.http.headers["Authorization"] = f"Bearer {self.token}"
        # Heartbeats get their own connection pool and a short timeout: a long lease poll or a checkpoint
        # upload on self.http can't hold them up, and a slow coordinator is retried well inside the lease TTL.
        self.hb_http = httpx.Client(base_url=self.url, headers={"Authorization": f"Bearer {self.token}"},
                                    timeout=httpx.Timeout(HEARTBEAT_TIMEOUT_S, connect=3))

    def _join(self, code: str, name: str, api_key: str | None) -> dict:
        """Volunteer path: exchange a one-time join code for this PC's worker token. If no account was given,
        the coordinator makes one; its API key is saved next to the worker settings (shown once)."""
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        r = self.http.post("/workers/join", json={"code": code, "name": name, "caps": self.caps()}, headers=headers)
        if r.status_code == 403:
            raise SystemExit(f"Could not join: {r.json().get('detail')}")
        r.raise_for_status()
        out = r.json()
        say(f"This PC has joined the group as {plain.exact(name)}. It belongs to the account {plain.exact(out['user'])}.")
        if out.get("api_key"):
            key_file = self.home / "account.key"
            write_private(key_file, out["api_key"] + "\n")
            say(f"Your key for the group is saved in {key_file}. Keep it private.")
        return {"url": self.url, "worker_id": out["worker_id"], "token": out["token"], "trusted": False,
                "user": out["user"]}

    def caps(self) -> dict:
        lim = self.live_limits.get()
        caps = apply_to_caps(probe.capabilities(bool(self.use_gpu and lim.use_gpu), self.job_types, self.bench), lim)
        # Two questions: can Docker reach the card at all (our own AI engine uses it), and may programs that come through the group?
        caps["docker_gpu_own"] = bool(caps.get("docker_gpu"))
        caps["docker_gpu"] = caps["docker_gpu_own"] and bool(getattr(self, "trusted", False) or caps["gpu_for_programs"])
        caps["models_from_group"] = bool(getattr(self, "trusted", False) or lim.manage_models_from_group)
        return caps

    def limits(self) -> Limits:
        live = getattr(self, "live_limits", None)
        return live.get() if live else Limits()

    def outside_hours(self) -> str | None:
        lim = self.limits()
        return None if within_hours(lim.hours) else f"outside the owner's hours ({lim.hours})"

    @property
    def paused(self) -> bool:
        """Takes nothing at all, not even the owner's jobs: the owner said so. (auto_reason is different: while the
        owner uses the PC, only their own jobs run.)"""
        return paused_flag(self.home).exists() or self.outside_hours() is not None

    def watch_owner(self) -> None:
        while not self.stop.is_set():
            reason = (None if self.limits().share_while_in_use
                      else idle.owner_busy(running_job=self.current_job is not None))
            if reason != self.auto_reason:
                say(f"You need this PC ({window.why(reason)}), so only your own jobs run now." if reason else "You are away: working for others again.")
                self.auto_reason = reason
                self.note_now()
            self.stop.wait(2)

    def check_memory(self) -> str | None:
        """Re-measure free memory; remembers (and prints changes of) the low-memory reason."""
        try:
            m = self.limits().min_free_ram_mb   # the owner's own threshold, if set in limits.json
            reason = idle.low_memory(**({"min_ram_mb": m} if m is not None else {}))
            guard = getattr(self, "guard", None)
            if reason is None and guard is not None and guard.enough_mb is not None:
                reason = guard.resting(time.monotonic(), idle.free_ram_mb(), idle.MIN_FREE_RAM_MB if m is None else m)
        except Exception as e:  # never let a probe failure stop the worker
            say(f"Couldn't check the free memory: {e}")
            reason = None
        if reason != self.low_memory_reason and (reason is None) != (self.low_memory_reason is None):
            say(f"No new AI jobs for now: {reason}." if reason else "Enough free memory again.")
        self.low_memory_reason = reason
        return reason

    def memory_loop(self) -> None:
        """Keeps the low-memory state fresh for heartbeats (cheap: one psutil call every 2 s)."""
        while not self.stop.is_set():
            self.check_memory()
            try:
                self.guard_memory()
            except Exception as e:                  # this thread protects the owner: it must go on
                say(f"Couldn't protect the free memory: {e}")
            self.stop.wait(2)

    def guard_memory(self) -> None:
        """While a model works: nearly no free memory for some seconds, and it is closed. Also the owner's own: a PC without memory helps nobody."""
        ctx = self.running
        if ctx is None:
            self.guard.low = 0
        elif ctx.job_id in self.memory_stops or self.guard.must_stop(idle.free_ram_mb()):
            self.memory_stops.add(ctx.job_id)       # first this, so that the job's thread knows why its model is gone
            if self.running is not ctx:             # it ended this very moment
                self.memory_stops.discard(ctx.job_id)
                return
            close_model(ctx)                        # again every 2 seconds, until the job's thread has ended

    def rest(self, ctx) -> None:
        m = self.limits().min_free_ram_mb
        self.guard.stopped(time.monotonic(), idle.MIN_FREE_RAM_MB if m is None else m, ctx.free_before)
        self.check_memory()

    def caps_loop(self) -> None:
        """Re-probes capabilities (Ollama models, Docker, GPU) once a minute or right after a model pull.
        Runs on its OWN thread: those probes can take many seconds when Ollama is busy generating or Docker
        is slow under memory pressure, and they must never delay a heartbeat."""
        last = time.monotonic() if self.latest_caps is not None else -1e9
        seen_limits = self.limits()
        while not self.stop.is_set():
            if self.limits() != seen_limits:   # the owner edited limits.json: advertise the change now
                seen_limits, self.caps_dirty = self.limits(), True
            if self.caps_dirty or time.monotonic() - last > CAPS_REFRESH_S:
                self.caps_dirty = False
                try:
                    caps = self.caps()
                    with self._caps_lock:
                        self.latest_caps, self.caps_unsent = caps, True
                except Exception as e:
                    say(f"Couldn't look up what this PC can do: {e}")
                last = time.monotonic()
            self.stop.wait(1)

    def heartbeat_once(self) -> bool:
        """One heartbeat. Only reads in-memory state (no Ollama/Docker calls), on its own HTTP client with a
        short timeout. Returns True if the coordinator answered."""
        body = {"paused": self.paused, "in_use": self.auto_reason is not None, "low_memory": self.low_memory_reason is not None,
                "memory_note": self.low_memory_reason}
        with self._caps_lock:
            sending_caps = self.caps_unsent and self.latest_caps is not None
            if sending_caps:
                body["caps"] = self.latest_caps
        try:
            r = self.hb_http.post("/worker/heartbeat", json=body)
            r.raise_for_status()
        except Exception as e:
            self.reached(False, e)
            return False
        self.reached(True)
        if sending_caps:
            with self._caps_lock:
                if self.latest_caps is body["caps"]:
                    self.caps_unsent = False
        self.note_approval(r.json().get("approved"), bool(r.json().get("said_no")))
        job = self.current_job
        if job is not None and job not in r.json()["jobs"]:
            say(f"Job {job} was cancelled, or another PC has it now. Stopping it.")
            self.lost_jobs.add(job)
        return True

    def reached(self, ok: bool, why: Exception | None = None) -> None:
        """Said once when the connection goes and once when it is back, not at every try."""
        before, self.connected = getattr(self, "connected", True), ok
        if before != ok:
            say("The group can be reached again." if ok else f"The group can't be reached ({type(why).__name__}). Trying again until it works…")
        self.note_now()

    def note_now(self) -> None:
        """For `worker status`."""
        if not hasattr(self, "home"):
            return
        ctx = getattr(self, "doing", None)
        state = {"connected": getattr(self, "connected", True), "job": ctx.job_id if ctx else None, "for_owner": bool(ctx and ctx.owner_job),
                 "owner": self.auto_reason, "low_memory": getattr(self, "low_memory_reason", None)}
        if state != getattr(self, "noted", None) and window.note(self.home, state):
            self.noted = state

    def note_approval(self, approved: bool | None, said_no: bool = False) -> None:
        """Keep what the coordinator says about this PC for `worker status`, which is a program of its own."""
        if approved is None or (approved, said_no) == (self.approved, self.said_no):       # None: an older coordinator
            return
        self.approved, self.said_no = approved, said_no
        say("This PC works for other members too now: the person who runs the group agreed." if approved else window.sentence(SAID_NO if said_no else WAITING))
        try:
            (self.home / "approval.json").write_text(json.dumps({"approved": approved, "said_no": said_no}), encoding="utf-8")
        except OSError:
            pass

    def heartbeat_loop(self) -> None:
        """Renews job leases on a fixed beat (a slow request doesn't push the next one later); retries
        quickly after a failure. If this stops (crash, unplugged, PC off) the coordinator requeues the job."""
        next_at = time.monotonic()
        while not self.stop.is_set():
            ok = self.heartbeat_once()
            t = time.monotonic()
            next_at = max(next_at + config.HEARTBEAT_S, t) if ok else t + min(1.0, config.HEARTBEAT_S)
            self.stop.wait(max(0.0, next_at - t))

    def run_job(self, job: dict) -> None:
        jid = job["id"]
        ctx = JobContext(self, job)
        say(f"Job {jid}: {KINDS.get(job['type'], 'working')}, {'for you' if ctx.owner_job else 'for someone in the group'}…")
        self.current_job, self.doing = jid, ctx
        self.note_now()
        guard = getattr(self, "guard", None)
        if guard is not None and job["type"] in MODEL_JOB_TYPES:
            ctx.free_before = idle.free_ram_mb()
            self.running = ctx
        try:
            result = RUNNERS[job["type"]](job["spec"], ctx)
        except Exception as e:
            if guard is None or jid in self.lost_jobs or not (jid in self.memory_stops or getattr(e, "memory", False)):
                self.not_finished(jid, e)
                return
            self.running = None
            close_model(ctx)                        # Ollama gives the memory back only when the request has ended
            self.rest(ctx)
            say("This PC was running out of memory, so the AI model was closed and its job handed back.")
            self.http.post(f"/worker/jobs/{jid}/release", json={"error": self.low_memory_reason or "low memory: a model was closed",
                                                                "code": "out_of_memory", "memory_stop": True})
            return
        finally:
            self.current_job = self.running = self.doing = None
            self.note_now()
            getattr(self, "memory_stops", set()).discard(jid)
            remove_workdir(ctx.workdir)  # inputs, checkpoints and outputs never stay on this PC
        r = self.http.post(f"/worker/jobs/{jid}/complete", json={"result": result})
        if r.status_code == 409:
            say(f"Job {jid} was cancelled, or another PC has it now. The result isn't needed.")
        else:
            r.raise_for_status()
            say(f"Job {jid} is done.")

    def not_finished(self, jid: int, e: Exception) -> None:
        if isinstance(e, Released):
            if jid not in self.lost_jobs:
                self.http.post(f"/worker/jobs/{jid}/release", json={"error": str(e), "code": "owner_needs_pc"})
                say(f"Job {jid} was handed back to the group ({e}).")
        else:
            say(f"Job {jid} didn't work: {type(e).__name__}: {str(e)[:200]}")
            self.http.post(f"/worker/jobs/{jid}/fail", json={"error": f"{type(e).__name__}: {e}",
                                                             "retryable": not isinstance(e, JobError)})

    def cleanup_orphans(self) -> None:
        """Containers from a previous crashed run of this worker are no longer supervised (their lease
        is gone and their checkpoints aren't uploaded): remove them, and any job folders left behind."""
        jobs_dir = self.home / "jobs"
        if jobs_dir.exists():
            for d in jobs_dir.iterdir():
                remove_workdir(d)
        try:
            r = subprocess.run(["docker", "ps", "-aq", "--filter", f"label=shanidar.worker={home_tag(self.home)}"],
                               capture_output=True, text=True, timeout=15)
            ids = r.stdout.split()
            if ids:
                subprocess.run(["docker", "rm", "-f", *ids], capture_output=True, timeout=60)
                say("Cleared up after an earlier run that didn't end properly.")
        except Exception:
            pass

    def card_refused(self, job: dict) -> str | None:
        """Also for a job that is said to be the owner's own."""
        lim = self.limits()
        wants = job["type"] == "batch" and isinstance(job.get("spec"), dict) and job["spec"].get("gpu")
        return NO_GPU if wants and not (lim.use_gpu and (getattr(self, "trusted", False) or lim.gpu_for_programs)) else None

    def not_for_others(self, job: dict) -> str | None:
        """This PC's own check of what the coordinator also checks: why someone else's job may not run here."""
        if why := self.card_refused(job):
            return why
        if self.limits().only_my_jobs:                            # also on a trusted PC
            return "the PC's owner keeps it for their own jobs"
        if self.auto_reason:                                      # the owner came back during the long poll
            return "the PC's owner is using it"
        if job["type"] in MODEL_JOB_TYPES:
            from shanidar.runner import store
            meta = store.installed(str((job.get("spec") or {}).get("model") or ""))
            if meta and not store.is_shared(meta):
                return "the PC's owner keeps that model for themselves"
        return None

    def poll_once(self) -> None:
        """Ask for one job and run it. Free memory is measured right before asking and sent along, so the
        coordinator won't hand out a model job to a PC that has just run short."""
        low = self.check_memory() is not None
        r = self.http.post("/worker/lease", params={"wait": config.LONG_POLL_S, "low_memory": low,
                                                         "in_use": self.auto_reason is not None})
        if r.status_code == 204:
            return
        if r.status_code == 401:  # this PC left (shanidar worker leave) or was removed: stop for good
            say("This PC isn't in the group any more (it left or was removed). Stopping.")
            self.stop.set()
            return
        r.raise_for_status()
        job = r.json()
        why = self.card_refused(job) if job.get("owner_job") else self.not_for_others(job)
        if why:
            self.http.post(f"/worker/jobs/{job['id']}/release", json={"error": why, "code": "owner_needs_pc"})
            say(f"Job {job['id']} was handed back: {why}.")
            return
        # Memory can drop during the long poll: re-check before starting a STRANGER's model job and hand it
        # straight back (not counted as an attempt). The owner's own jobs always run; work that is already
        # running is never stopped for this.
        if job["type"] in MODEL_JOB_TYPES and not job.get("owner_job") and self.check_memory():
            self.http.post(f"/worker/jobs/{job['id']}/release", json={"error": f"worker {self.low_memory_reason}", "code": "out_of_memory"})
            say(f"Job {job['id']} was handed back: {self.low_memory_reason}.")
            return  # the next lease request carries low_memory=True, so no model job is offered again
        self.run_job(job)

    def run(self) -> None:
        lower_priority()
        self.cleanup_orphans()
        self.check_memory()
        threading.Thread(target=self.memory_loop, daemon=True).start()
        threading.Thread(target=self.caps_loop, daemon=True).start()
        threading.Thread(target=self.heartbeat_loop, daemon=True).start()
        if self.auto_pause:
            threading.Thread(target=self.watch_owner, daemon=True).start()
        caps = self.caps()
        if self.low_memory_reason:  # don't fill the owner's RAM with a model nobody asked for yet
            say("The AI model is loaded later, when there is enough memory.")
        elif "chat" not in caps.get("job_types", []):
            pass  # this worker takes no chat jobs (e.g. --types echo,batch): no model to keep warm
        elif config.DEFAULT_CHAT_MODEL in caps.get("models", []):
            say(f"Loading {config.DEFAULT_CHAT_MODEL}, so that answers start quickly…")
            warm_up(config.DEFAULT_CHAT_MODEL)
        say(f"Ready for work from {self.url}. To stop: close this window, or press Ctrl+C.")
        while not self.stop.is_set():
            if self.paused:
                time.sleep(2)
                continue
            try:
                self.poll_once()
            except httpx.HTTPError as e:
                self.reached(False, e)
                time.sleep(3)
            except Exception:
                traceback.print_exc()
                time.sleep(3)


def lower_priority() -> str | None:
    """Run this worker (and the processes it starts) below normal priority, so the owner's own programs
    always come first for the CPU. Returns what was set, or None if the OS refused."""
    try:
        import psutil
        p = psutil.Process()
        if os.name == "nt":
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            return "below normal"
        p.nice(max(p.nice(), 10))
        return "nice 10"
    except Exception:
        return None


def ask_name(ask=None) -> str:
    """What this PC is called in the group. Never the computer's own name by itself: that often has a person's name in it."""
    suggested = f"PC-{secrets.randbelow(9000) + 1000}"
    if ask is None:
        if not (sys.stdin and sys.stdin.isatty() and sys.stdout.isatty()):
            print(f"This PC is called {suggested} in the group (to choose a name yourself: --name).")
            return suggested
        ask = input
    try:
        said = ask(f"What should this PC be called in the group? The person who runs the group sees the name. [{suggested}] ")
    except EOFError:
        said = ""
    return " ".join(plain.visible(said).split())[:64] or suggested


def sign_in(url: str, name: str, ask=None, ask_name=None) -> str:
    """A key for an account that already exists (made on the web page), so a joining PC belongs to it. The password is
    asked for here, sent to the coordinator only, and never stored. After a wrong answer the name can be corrected too."""
    import getpass
    if ask is None:
        ask, ask_name = getpass.getpass, input
    for left in (2, 1, 0):
        r = httpx.post(f"{url.rstrip('/')}/auth/login", timeout=20,
                       json={"name": name, "client": "program", "label": "adding a PC",
                             "password": ask(f"Password for {name} (you won't see it while typing): ")})
        if r.status_code == 200:
            return r.json()["api_key"]
        if r.status_code not in (401, 422):       # 422: too short to be a password here, so also wrong
            break
        print("Wrong name or password." + (" Try again." if left else ""))
        if left and ask_name:
            name = ask_name(f"Your account name [{plain.exact(name)}] ").strip() or name
    raise SystemExit(f"Could not sign in as '{name}'. Check the name on the web page"
                     + ("" if r.status_code in (401, 422) else f" (the server said: {r.status_code})"))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="shanidar worker agent")
    p.add_argument("--url", default=config.SHANIDAR_URL)
    p.add_argument("--home", type=Path, default=HOME, help="separate dir per worker if running several on one PC")
    p.add_argument("--name")
    p.add_argument("--api-key", default=os.environ.get("SHANIDAR_API_KEY"))
    p.add_argument("--no-gpu", action="store_true", help="advertise as CPU-only")
    p.add_argument("--types", help="comma-separated job types to accept, e.g. echo,batch")
    p.add_argument("--auto-pause", action="store_true", help="yield to the owner automatically")
    p.add_argument("--join", metavar="CODE", help="volunteers: join this PC with a code from the coordinator admin")
    p.add_argument("--account", metavar="NAME", help="with --join: add this PC to the account you made on the web page "
                                                     "(asks for its password)")
    p.add_argument("--print-tag", action="store_true", help="print the label of this worker's containers, and exit")
    p.add_argument("--register-only", action="store_true", help="register/join, write settings, and exit")
    a = p.parse_args(argv)
    plain.protect_terminal()                         # a job's error text comes from someone else
    if a.print_tag:
        print(home_tag(a.home))
        return
    alone = window.Alone(a.home)
    if not a.register_only and not alone.take():
        raise SystemExit("Shanidar already runs for this PC, in another window. One is enough. What it is doing: " + window.command("worker status"))
    if a.join and a.account:
        a.api_key = sign_in(a.url, a.account)
    w = Worker(a.url, a.home, a.name, a.api_key, False if a.no_gpu else None,
               a.types.split(",") if a.types else None, a.auto_pause, join_code=a.join)
    if a.join and a.account:                         # this sign-in was only for joining: the PC has a key of its own now
        try:
            httpx.post(f"{a.url.rstrip('/')}/auth/logout", headers={"Authorization": f"Bearer {a.api_key}"}, timeout=10)
        except httpx.HTTPError:
            pass
    if a.register_only:
        say(f"Done. The settings are in {w.home}")
        return
    try:
        w.run()
    except KeyboardInterrupt:
        w.stop.set()
        say("Stopped.")
    finally:
        alone.free()


if __name__ == "__main__":
    main()
