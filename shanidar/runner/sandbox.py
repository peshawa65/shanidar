"""The sandboxed engine: how a volunteer's PC answers OTHER people's AI jobs.

llama.cpp's llama-server (the official image, pinned by digest) runs in a Docker container that
  * runs inside a VM-level sandbox: the PC must report isolation "vm" (Docker Desktop on Windows/macOS, or gVisor/
    Kata on Linux, used via --runtime). Otherwise this engine refuses to start;
  * sees the model folder read-only and nothing else of the PC; read-only system, no capabilities, no
    privilege escalation, a non-root user, memory/CPU/process limits;
  * has no network except one port published on 127.0.0.1 for the worker. It sits on its own Docker network with
    outbound NAT and container-to-container traffic switched off, and we CHECK that it can't reach the internet
    before first use (fail closed);
  * keeps no logs: Docker's log driver is "none", and the container is removed when it stops.

Honest limits: this protects the volunteer's PC from the job and keeps nothing on it afterwards. It does not hide
the job from the PC's owner while it runs (see docs/isolation.md). GPUs: NVIDIA only (CUDA image, Docker GPU
support needed). AMD GPUs on Windows and all Macs run CPU-only in the sandbox, so slowly.
"""
import os
import secrets
import socket
import subprocess
import threading
import time
from pathlib import Path

import httpx

from shanidar.runner import catalog, engine as eng, store

# ghcr.io/ggml-org/llama.cpp server images of the stable v1.1.0 release (2026-11-26), pinned by digest
IMAGES = {
    "cpu": "ghcr.io/ggml-org/llama.cpp:server-v1.1.0@sha256:ce3817b50dae557848c3a5b7df6264f25b08792c9fc39d35b4e67e1d19b15b20",
    "cuda": "ghcr.io/ggml-org/llama.cpp:server-cuda12-v1.1.0@sha256:207146b5b2f008987416fe51ea6e16a1cefb3d5385742ed03223f0f25fec09a2",
}
# download sizes (compressed, linux/amd64; the CPU image is also native arm64 for Apple Silicon), for asking first
IMAGE_MB = {"cpu": 282, "cuda": 2515}
NETWORK = "shanidar-llm"
NETWORK_OPTS = ["-o", "com.docker.network.bridge.enable_ip_masquerade=false",   # no way out to the internet
                "-o", "com.docker.network.bridge.enable_icc=false"]              # no talking to other containers
EGRESS_PROBES = [("1.1.1.1", 443), ("8.8.8.8", 53)]
DOCKER = os.environ.get("SHANIDAR_DOCKER", "docker")


class SandboxError(Exception):
    pass


def _docker(*args, timeout=120, check=True) -> subprocess.CompletedProcess:
    r = subprocess.run([DOCKER, *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                       timeout=timeout)
    if check and r.returncode != 0:
        raise SandboxError(f"docker {args[0]} failed: {(r.stderr or r.stdout).strip()[:300]}")
    return r


def backend_for(caps: dict) -> str:
    """CUDA only where Docker can give containers the NVIDIA GPU; everything else (AMD on Windows, Macs) CPU."""
    return "cuda" if caps.get("docker_gpu_own", caps.get("docker_gpu")) else "cpu"          # our own engine: not a stranger's program


def image_present(image: str) -> bool:
    try:
        return _docker("image", "inspect", image, "--format", "{{.Id}}", check=False, timeout=30).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def pull_image(backend: str) -> str:
    image = IMAGES[backend]
    _docker("pull", image, timeout=3600)
    return image


def ensure_network() -> None:
    r = _docker("network", "inspect", NETWORK, "--format", "{{json .Options}}", check=False, timeout=30)
    if r.returncode == 0:
        if '"com.docker.network.bridge.enable_ip_masquerade":"false"' not in r.stdout.replace(" ", ""):
            raise SandboxError(f"docker network {NETWORK} exists but allows outbound traffic; remove it "
                               f"(docker network rm {NETWORK}) and it will be recreated safely")
        return
    _docker("network", "create", "--driver", "bridge", *NETWORK_OPTS, "--label", "shanidar=llm", NETWORK, timeout=60)


def egress_blocked(image: str, runtime: list[str]) -> bool:
    """Try to open connections to the internet from a container on our network: they must all fail."""
    script = "; ".join(f"(timeout 3 bash -c 'exec 3<>/dev/tcp/{h}/{p}' 2>/dev/null && echo OPEN) || true"
                       for h, p in EGRESS_PROBES)
    r = _docker("run", "--rm", "--pull", "never", "--network", NETWORK, "--log-driver", "none", *runtime,
                "--entrypoint", "/bin/bash", image, "-c", script, check=False, timeout=120)
    if r.returncode != 0 and "OPEN" not in r.stdout:
        raise SandboxError(f"could not run the network check: {(r.stderr or '').strip()[:200]}")
    return "OPEN" not in r.stdout


def readiness(docker: dict | None, models: list[str], trusted: bool = False, image_check=None,
              os_sandbox: dict | None = None) -> dict:
    """Can this PC answer AI jobs from OTHER people, and if not, exactly what is missing (in order).
    os_sandbox: the OS sandbox's self-test result (ossandbox.status()); when it passed, Docker isn't needed."""
    image_check = image_check or image_present
    if os_sandbox and os_sandbox.get("ok") and not trusted:
        if models:
            return {"ready": True, "missing": None, "trusted": False, "models": models, "backend": None,
                    "image_mb": None, "isolation": "os-sandbox", "isolation_detail": "OS sandbox (self-test passed)",
                    "reason": f"ready: answers others' AI jobs in the OS sandbox, using "
                              f"{', '.join(models)}"}
        return {"ready": False, "missing": "model", "trusted": False, "models": [], "backend": None, "image_mb": None,
                "isolation": "os-sandbox", "isolation_detail": "OS sandbox (self-test passed)",
                "reason": "no model downloaded yet: shanidar pull gemma3:4b (3.3 GB)"}
    out = {"ready": False, "missing": None, "trusted": trusted, "models": models, "backend": None, "image_mb": None,
           "isolation": (docker or {}).get("isolation"), "isolation_detail": (docker or {}).get("isolation_detail")}
    if trusted:
        out.update(ready=bool(models) or None, reason="this PC is trusted by the platform: it answers others' AI "
                   "jobs with its normal engine" + ("" if models else " (download a model: shanidar pull gemma3:4b)"))
        return out
    if docker is None:
        out.update(missing="docker", reason="Docker isn't running, and AI jobs from others only run in a sandboxed container")
        return out
    if docker.get("isolation") != "vm":
        out.update(missing="vm", reason="this PC has no VM-level sandbox (plain containers only). On Linux install "
                   "gVisor (runsc) or Kata Containers; Docker Desktop on Windows/macOS has one built in")
        return out
    backend = backend_for(docker)
    out.update(backend=backend, image_mb=IMAGE_MB[backend])
    if not image_check(IMAGES[backend]):
        out.update(missing="image", reason=f"the AI sandbox isn't downloaded yet: shanidar sandbox pull "
                                           f"(about {IMAGE_MB[backend] / 1024:.1f} GB)")
        return out
    if not models:
        out.update(missing="model", reason="no model downloaded for the sandbox yet: shanidar pull gemma3:4b (3.3 GB)")
        return out
    out.update(ready=True, reason=f"ready: answers others' AI jobs in a {'GPU' if backend == 'cuda' else 'CPU-only'} "
                                  f"sandbox with {', '.join(models)}")
    return out


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_args(name: str, image: str, model_dir: Path, model_file: str, mmproj: str | None, ctx: int, port: int,
             gpu: bool, embeddings: bool, runtime: list[str], user: str, mem_mb: int, cpus: float | None) -> list[str]:
    args = ["run", "-d", "--rm", "--name", name, "--init",
            "--network", NETWORK, "-p", f"127.0.0.1:{port}:8080",       # reachable from this PC only
            "--read-only", "--tmpfs", "/tmp:size=64m",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "256",
            "--user", user, "--memory", f"{mem_mb}m", "--log-driver", "none",
            "-v", f"{model_dir}:/models:ro", *runtime]
    if cpus:
        args += ["--cpus", str(cpus)]
    if gpu:
        args += ["--gpus", "all"]
    args += [image, "-m", f"/models/{model_file}", "--host", "0.0.0.0", "--port", "8080", "-c", str(ctx),
             "-np", "1", "--jinja", "--no-webui", "--cache-ram", "0"]      # keeps no earlier conversations (engine.py)
    if gpu:
        args += ["-ngl", "999"]
    if mmproj:
        args += ["--mmproj", f"/models/{mmproj}"]
    if embeddings:
        args += ["--embeddings"]
    return args


class SandboxEngine(eng.Engine):
    """Same interface as Engine (ensure / use / stop / status), but llama-server runs in the sandbox."""

    def __init__(self, caps: dict, limits=None, idle_s: float = eng.IDLE_S):
        self.caps, self.limits = caps, limits
        self.name: str | None = None
        self._checked = False
        super().__init__(backend=backend_for(caps), idle_s=idle_s)

    def available(self) -> str | None:
        """None if this PC can run the sandboxed engine, else why not."""
        if self.caps.get("isolation") != "vm":
            return "this PC has no VM-level sandbox (see docs/isolation.md)"
        if not image_present(IMAGES[self.backend]):
            return f"the sandbox image isn't downloaded (shanidar sandbox pull)"
        return None

    def _runtime(self) -> list[str]:
        rt = self.caps.get("vm_runtime")
        return ["--runtime", rt] if rt else []

    def _start(self, name: str) -> None:
        why = self.available()
        if why:
            raise eng.EngineError(f"sandboxed engine unavailable: {why}")
        meta = store.installed(name)
        if not meta:
            raise eng.EngineError(f"{name} is not downloaded on this PC")
        image = IMAGES[self.backend]
        if not self._checked:
            ensure_network()
            if not egress_blocked(image, self._runtime()):
                raise eng.EngineError("refusing to start: a container on the sandbox network could reach the "
                                      "internet. The sandbox must have no network")
            self._checked = True
        d = store.model_path(name)
        model = next(f for f in meta["files"] if f["role"] == "model")
        mmproj = next((f for f in meta["files"] if f["role"] == "mmproj"), None)
        gpu = self.backend == "cuda" and not (self.caps.get("vm_runtime") or "").startswith("kata")
        hdr = eng.gguf_metadata(d / model["path"])
        weights = (d / model["path"]).stat().st_size + ((d / mmproj["path"]).stat().st_size if mmproj else 0)
        ctx = eng.choose_ctx(weights, 0, hdr, eng.free_vram_mb() if gpu else None, gpu)
        need_mb = int((weights if not gpu else 0) / 2**20 + eng.kv_bytes_per_token(hdr) * ctx / 2**20 + 1536)
        cap = getattr(self.limits, "max_ram_gb", None)
        mem = need_mb if cap is None else min(need_mb, int(cap * 1024))
        if cap is not None and cap * 1024 < need_mb * 0.6:
            raise eng.EngineError(f"{name} needs about {need_mb} MB; your limit is {cap} GB")
        from shanidar.worker.runners import container_user
        port, cname = _free_port(), f"shanidar-llm-{secrets.token_hex(4)}"
        _docker(*run_args(cname, image, d.resolve(), model["path"], mmproj["path"] if mmproj else None, ctx, port,
                          gpu, "embedding" in meta["caps"], self._runtime(), container_user(), max(mem, 1024),
                          getattr(self.limits, "max_cpus", None)), timeout=300)
        self.name, self.model, self.url, self.ctx = cname, name, f"http://127.0.0.1:{port}", ctx
        self.proc = _Container(cname)
        deadline = time.monotonic() + eng.START_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self.proc, self.model = None, None
                if self.ended:
                    raise eng.OutOfMemory(f"this PC ran out of memory while loading {name}")
                raise eng.EngineError(f"the sandboxed llama-server stopped while loading {name} (no logs are kept "
                                      "in the sandbox; try the same model with `shanidar run` to see the error)")
            try:
                if httpx.get(f"{self.url}/health", timeout=2).status_code == 200:
                    self.last_used = time.monotonic()
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        self.stop()
        raise eng.EngineError(f"{name} did not load in the sandbox within {eng.START_TIMEOUT_S:.0f}s")

    def stop(self) -> None:
        with self.lock:
            if self.name:
                _docker("rm", "-f", self.name, check=False, timeout=60)
            self.proc, self.model, self.url, self.ctx, self.name = None, None, None, None, None


class _Container:
    """Just enough of subprocess.Popen for Engine: poll() is None while the container runs."""

    def __init__(self, name: str):
        self.name = name

    def poll(self):
        r = _docker("inspect", "-f", "{{.State.Running}}", self.name, check=False, timeout=30)
        return None if r.stdout.strip() == "true" else 1

    def end(self):
        _docker("kill", self.name, check=False, timeout=30)

    terminate = end


_SANDBOX: SandboxEngine | None = None
_SANDBOX_LOCK = threading.Lock()


def sandbox(caps: dict, limits=None) -> SandboxEngine:
    global _SANDBOX
    with _SANDBOX_LOCK:
        if _SANDBOX is None:
            _SANDBOX = SandboxEngine(caps, limits)
        else:
            _SANDBOX.caps, _SANDBOX.limits = caps, limits
        return _SANDBOX
