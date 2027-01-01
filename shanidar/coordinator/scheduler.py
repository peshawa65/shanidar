"""Placement rules. Pure functions over plain dicts so they are easy to test and reason about.

Step 1 (hard filter): can this worker technically and safely run this job at all?
Step 2 (rank): among feasible idle workers, who should get it first?
"""
from shanidar import config


def model_key(name: str) -> str:
    """Ollama treats an untagged name as ':latest' ('all-minilm' == 'all-minilm:latest')."""
    return name if ":" in name.rsplit("/", 1)[-1] else name + ":latest"


def has_model(caps: dict, model: str) -> bool:
    return model_key(model) in {model_key(m) for m in (caps or {}).get("models", [])}


def model_can(caps: dict, model: str, capability: str) -> bool:
    """Does this worker's copy of `model` report `capability` (e.g. "vision") via Ollama /api/show?"""
    want = model_key(model)
    return any(model_key(m) == want and capability in c for m, c in ((caps or {}).get("model_caps") or {}).items())


# Jobs that load a model into RAM/VRAM. A worker in state 'low_memory' (its owner's PC is short of memory)
# takes no new ones from OTHER people: owner first protects the owner from strangers' work, it never blocks
# the owner's own requests. Light work (echo, pulls, small batch jobs) is still taken from anyone.
MODEL_JOB_TYPES = ("chat", "embed")
# Worker states in which it takes (some) new work. 'paused' and 'offline' take none.
# 'in_use': the owner is at the keyboard (or a game uses the GPU). Nothing from other people starts, but the owner's own
# requests still run: someone chatting on the web page IS using their keyboard.
WORKING_STATES = ("online", "low_memory", "in_use")


def can_answer(job_type: str, model: str, caps: dict, trusted: bool, own_pc: bool) -> bool:
    """Can this PC answer a model job (chat/embed) with `model`? On a volunteer's PC (not trusted, not the
    requester's own) only its sandboxed engine may answer someone else's AI job: llama-server in a container
    inside a VM sandbox, the model mounted read-only, no network. So the model must be one that engine has."""
    if not own_pc and model_key(model) in {model_key(m) for m in caps.get("private_models") or []}:
        return False                               # from outside the catalogue, and its owner didn't choose to share it
    if job_type not in MODEL_JOB_TYPES or trusted or own_pc:
        return has_model(caps, model)
    # Either sandbox will do for AI jobs: the OS sandbox (pinned llama-server, full GPU, self-tested) or the VM one.
    ai = caps.get("ai_sandbox") or {}
    if caps.get("isolation_ai") in ("os-sandbox", "vm") and ai.get("kind") == caps.get("isolation_ai"):
        return model_key(model) in {model_key(m) for m in ai.get("models") or []}
    sb = caps.get("sandbox_engine") or {}           # workers from before isolation_ai existed
    return caps.get("isolation") == "vm" and model_key(model) in {model_key(m) for m in sb.get("models") or []}


def host_agreed(worker: dict) -> bool:
    """Did the host agree that this PC works for other people? Its owner could read what it is asked. Yes for trusted PCs, for
    those that joined with a join code, and for those the host approved. What the host said last wins over a join code."""
    if worker.get("trusted"):
        return True
    if worker.get("approved") is not None:
        return bool(worker["approved"])
    return worker.get("join_code_id") is not None


def host_refused(worker: dict) -> bool:
    """The host answered no (or took the approval back), so this PC isn't waiting for an answer."""
    return not worker.get("trusted") and worker.get("approved") is not None and not worker["approved"]


def open_to(worker: dict, caps: dict, user_id: int | None, may_use_volunteers: bool) -> tuple[bool, str]:
    """Whose work may this PC do at all? Its owner's always. "Only my jobs" shuts everyone else out, on trusted PCs too. A
    volunteer's PC works only for accounts that may use volunteers' computers (access.py); trusted ones for everyone."""
    if user_id is not None and user_id == worker.get("owner_user_id"):
        return True, "ok"
    if (caps or {}).get("only_my_jobs"):
        return False, "its owner keeps this PC for their own jobs"
    if not host_agreed(worker):
        return False, "it is waiting for the host's approval, and works only for its owner until then"
    if not worker.get("trusted") and config.VOLUNTEERS_FOR is not None and not may_use_volunteers:
        return False, "volunteers' computers only work for accounts marked as student or researcher"
    return True, "ok"


def owners_job(job: dict, worker: dict) -> bool:
    """Asked for by this PC's owner. A verification re-run isn't: it runs under the host's account, but checks someone
    else's work."""
    return (job.get("user_id") is not None and job.get("user_id") == worker.get("owner_user_id")
            and not job.get("verifies_job_id"))


def feasible(job: dict, worker: dict) -> tuple[bool, str]:
    caps = worker.get("caps") or {}
    req = job.get("requirements") or {}

    if worker.get("state") == "low_memory":
        if job["type"] in MODEL_JOB_TYPES and not owners_job(job, worker):
            return False, "worker is low on memory (only its owner's model jobs)"
    elif worker.get("state") == "in_use":
        if not owners_job(job, worker):
            return False, "its owner is using this PC (only the owner's jobs)"
    elif worker.get("state") != "online":
        return False, f"worker is {worker.get('state')}"
    ok, why = open_to(worker, caps, None if job.get("verifies_job_id") else job.get("user_id"), job.get("may_use_volunteers") is True)
    if not ok:                                     # may_use_volunteers comes from the database at this moment (leases.try_grant)
        return False, why
    if job["type"] not in caps.get("job_types", []):
        return False, f"worker does not run '{job['type']}' jobs"
    if req.get("owner_only") is not None and req["owner_only"] != worker.get("owner_user_id"):
        return False, "local model: runs only on the requester's own machines"
    # Anyone may run their own private work on their own machine, even if the platform doesn't trust it.
    own_machine = job.get("user_id") is not None and job.get("user_id") == worker.get("owner_user_id")
    if job.get("classification") == "private" and not (worker.get("trusted") or own_machine):
        return False, "private job needs a trusted worker"
    if req.get("trusted_only") and not worker.get("trusted"):
        return False, "verification re-runs need a trusted worker"
    # Agent code on someone else's volunteer PC only runs inside a VM-level sandbox, never in plain containers on
    # their own kernel. Trusted PCs and the requester's own PC keep the normal container rules.
    if (req.get("isolation") == "vm" and not (worker.get("trusted") or own_machine)
            and caps.get("isolation") != "vm"):
        return False, "agent code on a volunteer's PC needs a VM sandbox (this PC has none)"
    # No GPU for strangers' code on a volunteer's PC: every way a VM shares the owner's GPU (WSL2 GPU-PV, gVisor
    # nvproxy, Venus) hands the code the host GPU driver, and none is approved yet (docs/gpu-sandbox-research.md).
    if req.get("isolation") == "vm" and req.get("needs_gpu") and not (worker.get("trusted") or own_machine):
        return False, "code on a volunteer's PC runs CPU-only (no GPU in the VM sandbox yet)"
    # Before 30 December 2026 a worker opened the files a job had written like any other file, so a job could make it send one of the owner's own files
    # through a link. Linux and macOS PCs with such a version get code jobs only from their owner.
    if job["type"] == "batch" and not owners_job(job, worker) and caps.get("os") in ("linux", "macos", "darwin") and not caps.get("safe_job_files"):
        return False, "this PC's Shanidar is too old for other people's code (update it)"
    if req.get("target_worker") is not None and req["target_worker"] != worker.get("id"):
        return False, "job is for a specific machine"
    if req.get("exclude_worker") == worker.get("id"):
        return False, "a worker cannot verify its own result"
    if req.get("needs_gpu") and not caps.get("gpu_name"):
        return False, "needs a GPU"
    # Containers only reach the GPU where Docker has a GPU runtime (NVIDIA on Linux/Windows; never macOS).
    if job["type"] == "batch" and req.get("needs_gpu"):
        if not caps.get("docker_gpu_own", caps.get("docker_gpu")):
            return False, "GPU container jobs need Docker GPU support (not available on this machine)"
        # A program reaches the graphics driver, so only where the PC's owner said yes (user decision 2027-01-01). Also for the owner's own: the PC
        # can't check who asked, so it refuses them too. A worker that doesn't report it is from before that question: no.
        if not worker.get("trusted") and caps.get("gpu_for_programs") is not True:
            return False, "its owner hasn't allowed programs on the graphics card"
    if req.get("accelerator") and req["accelerator"] != caps.get("accelerator", "none"):
        return False, f"needs a {req['accelerator']} accelerator"
    if req.get("arch") and caps.get("arch") and caps["arch"] not in _as_list(req["arch"]):
        return False, f"image not built for {caps['arch']}"
    if req.get("os") and caps.get("os") and caps["os"] not in _as_list(req["os"]):
        return False, f"needs {req['os']}"
    if caps.get("vram_gb", 0) < req.get("min_vram_gb", 0):
        return False, "not enough VRAM"
    if caps.get("ram_gb", 0) < req.get("min_ram_gb", 0):
        return False, "not enough RAM"
    if caps.get("cpu_cores", 0) < req.get("min_cpus", 0):
        return False, "not enough CPU cores"
    model = req.get("model")
    if model and not has_model(caps, model):
        return False, f"model {model} not available"
    if model and not can_answer(job["type"], model, caps, bool(worker.get("trusted")), own_machine):
        if model_key(model) in {model_key(m) for m in caps.get("private_models") or []}:
            return False, f"the owner of this PC keeps {model} for themselves"
        return False, "a volunteer's PC answers other people's AI jobs only in its sandboxed engine"
    if req.get("needs_vision") and not model_can(caps, model, "vision"):
        return False, f"{model} on this machine can't see images"
    image = req.get("image")
    if image and image not in caps.get("images", []):
        return False, f"image {image} not available"
    return True, "ok"


def _as_list(v) -> list:
    return v if isinstance(v, list) else [v]


def uses_gpu(job: dict) -> bool:
    req = job.get("requirements") or {}
    return bool(req.get("needs_gpu") or req.get("model"))


HARDWARE_FIT_BONUS = 30  # worth a 0.3 reliability gap: right kind of machine beats a slightly more reliable one


def score(job: dict, worker: dict) -> float:
    """Higher is better. GPU jobs prefer GPU machines (more VRAM first); CPU-only jobs prefer machines
    *without* a GPU, so GPUs stay free for work that needs them. Then reliability. Latency/region come later."""
    caps = worker.get("caps") or {}
    vram = caps.get("vram_gb", 0)
    has_gpu = bool(caps.get("gpu_name"))
    fit = has_gpu == uses_gpu(job)
    # measured CPU speed (1.0 = reference laptop) breaks ties for CPU work: a 2x faster PC gets ~+5
    speed = min((caps.get("bench") or {}).get("cpu_score", 1.0), 4.0) * 5 if not uses_gpu(job) else 0
    return ((HARDWARE_FIT_BONUS if fit else 0) + worker.get("reliability", 1.0) * 100
            + (vram if uses_gpu(job) else 0) + speed)


def pick(job: dict, workers: list[dict]) -> dict | None:
    """Best feasible worker for a job, or None."""
    ok = [w for w in workers if feasible(job, w)[0]]
    return max(ok, key=lambda w: (score(job, w), -w["id"]), default=None)


def defer_to_others(job: dict, me: dict, online_others: list[dict]) -> bool:
    """A PC that already failed this job steps aside — but only if another online PC (that hasn't failed it)
    could run it. If it's the only capable PC, it may try again: max_attempts still bounds the total, and
    a job must never sit in the queue forever because its only possible worker had one hiccup."""
    avoid = (job.get("requirements") or {}).get("avoid_workers", [])
    if me["id"] not in avoid:
        return False
    return any(w["id"] not in avoid and feasible(job, w)[0] for w in online_others if w["id"] != me["id"])


def should_take(job: dict, me: dict, idle_workers: list[dict], waited_s: float, prefer_window_s: float) -> bool:
    """Pull model: worker `me` is asking for work. Take this job if I'm feasible and either I'm the
    best idle candidate, or the job has already waited long enough that anyone feasible may take it."""
    if not feasible(job, me)[0]:
        return False
    if waited_s >= prefer_window_s:
        return True
    candidates = [w for w in idle_workers if w["id"] != me["id"]] + [me]
    best = pick(job, candidates)
    return best is not None and best["id"] == me["id"]
