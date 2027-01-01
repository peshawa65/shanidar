"""Detect what this machine can contribute. Only hardware facts are reported — no user activity.

Works on Windows, Linux and macOS. The scheduler matches jobs on these capabilities, never on the OS
name itself:
  os            windows | linux | darwin
  arch          x86_64 | arm64            (container images must exist for this architecture)
  accelerator   cuda | metal | rocm | none  (what Ollama / native code can use)
  docker_gpu    True only where containers can reach the GPU (NVIDIA on Linux/Windows; never on macOS)
  bench         {"cpu_score": ...}       measured speed, 1.0 = reference machine
"""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import threading
import time

import httpx
import psutil

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
# cpu_score = this machine's hashing throughput / the reference's. Reference: this dev laptop's first
# measurement rounded (Ryzen 9 5900HX, 8 cores). Only ratios matter, so the exact value is unimportant.
REFERENCE_MB_S = 20000.0  # dev laptop measured ~21 000 MB/s on 2026-12-07 -> score ≈ 1.0


def os_name() -> str:
    return {"Windows": "windows", "Linux": "linux", "Darwin": "darwin"}.get(platform.system(), platform.system().lower())


def arch() -> str:
    m = platform.machine().lower()
    return {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "arm64", "aarch64": "arm64"}.get(m, m)


def _nvidia() -> dict | None:
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(h)
        name = name.decode() if isinstance(name, bytes) else name
        vram = pynvml.nvmlDeviceGetMemoryInfo(h).total / 2**30
        pynvml.nvmlShutdown()
        return {"gpu_name": name, "vram_gb": round(vram, 1), "accelerator": "cuda"}
    except Exception:
        return None


def _other_gpu() -> dict | None:
    """AMD / Intel (Vulkan) and Apple Silicon (Metal), from the runner's vendor detection (shanidar/runner/gpu.py).
    gpu_memory_mb is what a model may use: VRAM, or for Apple Silicon a share of the unified memory."""
    from shanidar.runner import gpu as rgpu
    info = rgpu.detect()
    if info["vendor"] in ("none", "nvidia"):     # NVIDIA without a working NVML: treated as unknown here
        return None
    usable = rgpu.usable_mb(info)
    out = {"gpu_name": info["name"], "vram_gb": round((usable or 0) / 1024, 1), "gpu_vendor": info["vendor"],
           "accelerator": "metal" if info["vendor"] == "apple" else "vulkan", "gpu_memory_mb": usable}
    if info.get("unified"):
        out["unified_memory"] = True
    return out


def gpu() -> dict:
    n = _nvidia()
    if n:
        return {**n, "gpu_vendor": "nvidia", "gpu_memory_mb": int(n["vram_gb"] * 1024)}
    try:
        other = _other_gpu()
    except Exception:
        other = None
    return other or {"gpu_name": None, "vram_gb": 0, "accelerator": "none"}


_SHOW_CACHE: dict[str, list[str]] = {}  # model digest -> capabilities (a digest never changes meaning)


def _ollama_tags() -> list[dict] | None:
    try:
        r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        return [m for m in r.json().get("models", []) if not m["name"].endswith(":cloud") and m.get("size", 1) > 0]
    except Exception:
        return None


def ollama_models() -> list[str] | None:
    """Locally stored models, or None if Ollama isn't running. Ollama ':cloud' models are excluded:
    they forward prompts to a third-party service, which a worker must never do silently."""
    tags = _ollama_tags()
    return None if tags is None else sorted(m["name"] for m in tags)


def model_capabilities(tags: list[dict] | None = None) -> dict[str, list[str]]:
    """{model: ["completion", "vision", "tools", "embedding", ...]} from Ollama /api/show, cached per digest."""
    out = {}
    for m in tags if tags is not None else (_ollama_tags() or []):
        key = m.get("digest") or m["name"]
        if key not in _SHOW_CACHE:
            try:
                r = httpx.post(f"{OLLAMA_URL}/api/show", json={"model": m["name"]}, timeout=10)
                r.raise_for_status()
                _SHOW_CACHE[key] = sorted(r.json().get("capabilities") or [])
            except Exception:
                continue  # unknown capabilities: the gateway then treats the model as text-only
        out[m["name"]] = _SHOW_CACHE[key]
    return out


VM_RUNTIMES = ("runsc", "kata", "kata-runtime", "kata-qemu", "kata-fc", "kata-clh", "io.containerd.kata.v2")


def classify_isolation(host_os: str, info: dict) -> dict:
    """How strongly a job container is separated from this PC's own system, from `docker info` evidence only.

    "vm": the container runs inside a virtual machine or a sandbox kernel, so code in it can't reach the owner's
    own operating system even through a kernel bug. "container": plain Linux namespaces on the host kernel.
    Never assumed: without evidence the answer is "container"."""
    runtimes = set((info.get("Runtimes") or {}).keys())
    ostype = (info.get("OSType") or "").lower()
    system = info.get("OperatingSystem") or ""
    kernel = (info.get("KernelVersion") or "").lower()
    if host_os == "linux":
        # Plain Docker on Linux shares the host kernel. (Inside WSL2 the "host" is the owner's own Linux
        # environment, so a WSL2 kernel is no evidence of isolation here.) Only a sandbox runtime counts.
        for rt in ("runsc",) + tuple(r for r in VM_RUNTIMES if r.startswith(("kata", "io.containerd.kata"))):
            if rt in runtimes:
                kind = "gVisor sandbox kernel" if rt == "runsc" else "Kata Containers VM"
                return {"isolation": "vm", "isolation_detail": f"{kind} (docker runtime '{rt}')", "vm_runtime": rt}
        return {"isolation": "container", "isolation_detail": "Docker on the host kernel (no gVisor or Kata runtime)"}
    if host_os == "windows":
        if ostype == "windows":  # Windows containers: only Hyper-V isolation is a VM
            if (info.get("Isolation") or "").lower() == "hyperv":
                return {"isolation": "vm", "isolation_detail": "Windows container with Hyper-V isolation"}
            return {"isolation": "container", "isolation_detail": "Windows container with process isolation"}
        if ostype == "linux":
            if "wsl2" in kernel or "microsoft" in kernel:
                return {"isolation": "vm", "isolation_detail": "Docker Desktop, WSL2 virtual machine"}
            if "linuxkit" in kernel or "Docker Desktop" in system:
                return {"isolation": "vm", "isolation_detail": "Docker Desktop, Hyper-V virtual machine"}
        return {"isolation": "container", "isolation_detail": f"unrecognised Docker setup ({system or 'unknown'})"}
    if host_os == "darwin" and ostype == "linux":
        # macOS can't run Linux containers natively: Docker Desktop, Colima, OrbStack all run a Linux VM
        return {"isolation": "vm", "isolation_detail": f"{system or 'Docker'} Linux virtual machine on macOS"}
    return {"isolation": "container", "isolation_detail": f"unrecognised Docker setup ({system or 'unknown'})"}


def docker_info() -> dict | None:
    """Docker availability, GPU support and isolation level. None if Docker isn't running."""
    try:
        r = subprocess.run(["docker", "info", "--format", "{{json .}}"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=20)
        if r.returncode != 0:
            return None
        info = json.loads(r.stdout)
        runtimes = info.get("Runtimes") or {}
        # Docker on macOS runs a Linux VM with no access to the Apple GPU.
        return {"docker_gpu": "nvidia" in runtimes and os_name() != "darwin", "docker_os": info.get("OSType"),
                **classify_isolation(os_name(), info)}
    except Exception:
        return None


def docker_images(allowed: list[str]) -> list[str] | None:
    """Allowlisted images present locally, or None if Docker isn't running."""
    try:
        r = subprocess.run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
                           capture_output=True, text=True, timeout=15)
        if r.returncode != 0:
            return None
        local = set(r.stdout.split())
        return [i for i in allowed if i in local]
    except Exception:
        return None


def benchmark(seconds: float = 2.0) -> dict:
    """Quick multi-core CPU speed test: SHA-256 throughput on all logical cores at once (hashlib releases
    the GIL, so threads run in parallel). Returns cpu_score relative to the reference machine."""
    block = os.urandom(1 << 20)
    n = psutil.cpu_count(logical=True) or 1
    counts = [0] * n
    stop = time.perf_counter() + seconds

    def run(i):
        while time.perf_counter() < stop:
            hashlib.sha256(block).digest()
            counts[i] += 1

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    mb_s = sum(counts) / seconds
    return {"cpu_mb_s": round(mb_s), "cpu_score": round(mb_s / REFERENCE_MB_S, 3), "measured_at": int(time.time())}


def runner_caps(caps: dict) -> None:
    """Add what Shanidar's own runner offers: the models downloaded with `shanidar pull` (and their abilities
    from the catalogue). A PC without Ollama can still answer chats this way."""
    try:
        from shanidar.runner import catalog, msvc, sources, store
        if (store.host_key(), store.pick_backend(driver=None)) not in catalog.LLAMA_BUILDS or msvc.missing():     # no model could start here
            return
        mine = store.list_models()
    except Exception:
        return
    if os.environ.get("SHANIDAR_MODEL_BACKEND") == "ollama":
        return
    names = [m["name"] for m in mine]
    caps["models"] = sorted(set(caps.get("models") or []) | set(names))
    mc = caps.setdefault("model_caps", {})
    for m in mine:
        mc[m["name"]] = list(m["caps"])   # the runner is what answers for these (see runners.backend_for)
    caps["model_info"] = {m["name"]: store.view(m) for m in mine}       # sizes, licences: for the owner's list of models
    caps["private_models"] = [m["name"] for m in mine if not store.is_shared(m)]
    caps["model_sources"] = ["catalogue", "huggingface", "url"]          # this version can look models up and remove them
    try:
        sources.prune()
    except OSError:
        pass
    caps["free_disk_gb"] = round(shutil.disk_usage(store.HOME if store.HOME.exists() else os.path.expanduser("~")).free / 2**30, 1)
    for t in ("chat", "embed", "pull"):
        if t not in caps["job_types"]:
            caps["job_types"].append(t)
    caps["runtimes"].append("shanidar-runner")


def sandbox_caps(caps: dict) -> None:
    """The sandboxed engine (how a volunteer's PC may answer other people's AI jobs): only with a VM-level
    sandbox and the pinned image already downloaded. It can run the models downloaded with `shanidar pull`."""
    if caps.get("isolation") != "vm":
        return
    try:
        from shanidar.runner import sandbox, store
        backend = sandbox.backend_for(caps)
        if not sandbox.image_present(sandbox.IMAGES[backend]):
            return
        models = [m["name"] for m in store.list_models() if store.is_shared(m)]
    except Exception:
        return
    caps["sandbox_engine"] = {"backend": backend, "models": models}


def _gpu_in_sandbox(models: list[str]) -> bool:
    """False once we know the sandboxed engine can't use the GPU: llama.cpp sees none in there, or every model already
    failed on it. Before the engine is downloaded (at the first job) we can't know, and go by the detected GPU."""
    try:
        from shanidar.runner import engine, store
        from shanidar.runner.ossandbox import engine as os_engine
        backend = store.pick_backend()
        if backend not in engine.GPU_BACKENDS or os.environ.get("SHANIDAR_RUNNER_CPU") == "1":
            return False
        failed = {m for m, f in engine.gpu_failures(engine.SANDBOX_FAILURES).items() if f.get("backend") == backend}
        if models and set(models) <= failed:
            return False
        return os_engine.engine().gpu_devices(backend, download=False) != []
    except Exception:
        return True


def ai_sandbox_caps(caps: dict) -> None:
    """How this PC can answer OTHER people's AI jobs: "os-sandbox" (Shanidar's pinned llama-server in an OS sandbox
    with the full GPU; only after its self-test proved it closed), "vm" (the Docker VM sandbox), or "none".
    Code jobs never use the OS sandbox: they still need caps.isolation == "vm"."""
    if os.environ.get("SHANIDAR_AI_SANDBOX") == "off":
        kind, models = ("vm", caps["sandbox_engine"]["models"]) if caps.get("sandbox_engine") else ("none", [])
    else:
        try:
            from shanidar.runner import ossandbox, store
            models = [m["name"] for m in store.list_models() if store.is_shared(m)]
            ok = bool(models) and ossandbox.status().get("ok")
        except Exception:
            models, ok = [], False
        if ok:
            kind = "os-sandbox"
        elif caps.get("sandbox_engine"):
            kind, models = "vm", caps["sandbox_engine"]["models"]
        else:
            kind = "none"
    caps["isolation_ai"] = kind
    if kind != "none":
        caps["ai_sandbox"] = {"kind": kind, "models": models,
                              "gpu": (kind == "os-sandbox" and caps.get("accelerator", "none") != "none"
                                      and _gpu_in_sandbox(models))}


def capabilities(use_gpu: bool = True, job_types: list[str] | None = None, bench: dict | None = None) -> dict:
    caps = {
        "os": os_name(),
        "safe_job_files": 1,       # reads what a job wrote without following links (outfiles.py): else others' code jobs don't come here
        "arch": arch(),
        "cpu_cores": psutil.cpu_count(logical=False) or 1,
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        **(gpu() if use_gpu else {"gpu_name": None, "vram_gb": 0, "accelerator": "none"}),
        "models": [],
        "job_types": ["echo"],
        "runtimes": [],
    }
    tags = _ollama_tags()
    models = None if tags is None else sorted(m["name"] for m in tags)
    if models is not None:
        caps["models"] = models
        caps["model_caps"] = model_capabilities(tags)  # e.g. which models can see images or call tools
        caps["job_types"] += ["chat", "embed", "pull"]  # pull: the owner can ask this PC to download a model
        caps["runtimes"].append("ollama")
    runner_caps(caps)
    from shanidar.worker.runners import ALLOWED_IMAGES
    d = docker_info()
    images = docker_images(ALLOWED_IMAGES) if d else None
    if d:
        caps["runtimes"].append("docker")
        caps["docker_gpu"] = bool(d["docker_gpu"] and use_gpu)
        caps["isolation"] = d["isolation"]                     # "vm" or "container": see docs/isolation.md
        caps["isolation_detail"] = d["isolation_detail"]
        if d.get("vm_runtime"):
            caps["vm_runtime"] = d["vm_runtime"]
    if images:
        caps["images"] = images
        caps["job_types"].append("batch")
    sandbox_caps(caps)
    ai_sandbox_caps(caps)
    if bench:
        caps["bench"] = bench
    if job_types is not None:
        caps["job_types"] = [t for t in caps["job_types"] if t in job_types]
    return caps
