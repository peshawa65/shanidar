"""Job runners. Each takes (spec, ctx) and returns a JSON-able result dict, or raises.

ctx is a JobContext: ctx.log(text), ctx.should_stop() (owner paused / lease lost),
ctx.upload_checkpoint(bytes), ctx.download_checkpoint() -> bytes | None, ctx.workdir (Path).
"""
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import httpx

from shanidar.runner.chat import loaded, open_stream
from shanidar.worker import outfiles
from shanidar.worker.probe import OLLAMA_URL

# Keep the model loaded in VRAM between jobs: a cold load from disk can take minutes, a warm reply ~1s.
KEEP_ALIVE = "30m"

# A stalled Ollama (no bytes at all, e.g. stuck unloading another model) fails the attempt after this many
# seconds so the job can be retried, instead of holding it for 10 minutes. It must still cover a cold model
# load from disk (seen: ~160 s on this laptop the first time), so it is not tiny.
CHAT_READ_TIMEOUT = float(os.environ.get("SHANIDAR_OLLAMA_READ_TIMEOUT", "180"))
# Upper bound on generated tokens per chat job; a client's max_tokens can lower it, never raise it.
MAX_OUTPUT_TOKENS = int(os.environ.get("SHANIDAR_MAX_OUTPUT_TOKENS", "4096"))


def chat_options(spec: dict) -> dict:
    """Ollama options with the output cap applied (num_predict <= 0 means 'unlimited' to Ollama)."""
    opts = dict(spec.get("options") or {})
    n = opts.get("num_predict")
    opts["num_predict"] = MAX_OUTPUT_TOKENS if not isinstance(n, int) or n <= 0 else min(n, MAX_OUTPUT_TOKENS)
    return opts

# Images this worker's owner allows to run. A coordinator cannot make a worker run anything else.
ALLOWED_IMAGES = [i for i in os.environ.get("SHANIDAR_ALLOWED_IMAGES", "shanidar/py-numpy:1").split(",") if i]


class Released(Exception):
    """Job handed back to the queue (owner needs the PC, or the lease was lost) after checkpointing."""

    def __init__(self, why: str, memory: bool = False):
        super().__init__(why)
        self.memory = memory                     # this PC ran out of memory with it


def close_model(ctx) -> None:
    """The PC is running out of memory: end the model that works on this job. Only our own engine's programs, and in Ollama only a model that
    wasn't loaded before this job. Any other may be in use by the owner, so it is left alone."""
    from shanidar.runner import engine, sandbox
    from shanidar.runner.ossandbox import engine as os_engine
    model = getattr(ctx, "ollama_loaded", None)
    if model:
        try:                                     # Ollama lets a request that is still running finish first, so nobody's answer is cut off
            httpx.post(f"{OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": 0}, timeout=httpx.Timeout(10, connect=2))
        except httpx.HTTPError:
            pass
        return
    for e in (engine._ENGINE, os_engine._ENGINE, sandbox._SANDBOX):
        if e is not None:
            e.end_now()


def note_ollama(ctx, model: str) -> None:
    """Remember whether this job makes Ollama load the model. If that can't be found out, it counts as the owner's."""
    if hasattr(ctx, "ollama_loaded"):
        return
    try:
        loaded = {m["name"] for m in httpx.get(f"{OLLAMA_URL}/api/ps", timeout=5).json()["models"]}
        ctx.ollama_loaded = None if loaded & {model, f"{model}:latest"} else model
    except Exception:
        ctx.ollama_loaded = None


def warm_up(model: str) -> None:
    """Load a model into VRAM ahead of the first job, on the engine that will answer for it (loading it on the
    other one too would keep two copies in memory)."""
    if backend_for(model) == "shanidar":
        try:
            from shanidar.runner import engine
            engine.engine().ensure(model)
        except Exception as e:
            print(f"[warm-up] {model}: {e}")
        return
    try:  # Ollama: an empty generate request only loads the model
        httpx.post(f"{OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": KEEP_ALIVE},
                   timeout=httpx.Timeout(600, connect=5))
    except Exception as e:
        print(f"[warm-up] {model}: {e}")


def run_echo(spec: dict, ctx) -> dict:
    """Test job. `sleep` lets us kill a worker mid-job to demonstrate requeue."""
    secs = int(float(spec.get("sleep", 0)))
    for i in range(secs):
        if ctx.should_stop():
            raise Released("stopped")
        ctx.log(f"echo working {i + 1}/{secs}s")
        time.sleep(1)
    return {"echo": spec.get("message", ""), "slept": secs}


class JobError(Exception):
    """The job itself can't succeed anywhere (e.g. the model doesn't support tools): don't retry it."""


# In Ollama's template for qwen2.5 and others, an earlier step of the model that has text AND a tool call shows only the text
_HIDES_CALLS = re.compile(r"\{\{-?\s*if \.Content\s*-?\}\}.{0,60}?\{\{-?\s*else if \.ToolCalls", re.S)
_hides: dict[str, bool] = {}


def hides_calls(model: str) -> bool:
    """Does this model's template leave out tool calls that come with text? The model then sees itself say "now I'll change the file" and
    nothing after it, and learns to stop there (found 2026-12-26: half of qwen2.5-coder's coding sessions ended like that)."""
    if model not in _hides:
        try:
            r = httpx.post(f"{OLLAMA_URL}/api/show", json={"model": model}, timeout=5)
            _hides[model] = bool(_HIDES_CALLS.search(r.json().get("template") or ""))
        except Exception:
            return False                                   # asked again next time
    return _hides[model]


def calls_as_text(messages: list[dict]) -> list[dict]:
    """The same history with such calls written out in the text, the way these models write them."""
    out = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("content") and m.get("tool_calls"):
            calls = "\n".join(json.dumps({"name": c["function"]["name"], "arguments": c["function"]["arguments"]}, ensure_ascii=False) for c in m["tool_calls"])
            m = {**{k: v for k, v in m.items() if k != "tool_calls"}, "content": f"{m['content'].rstrip()}\n<tool_call>\n{calls}\n</tool_call>"}
        out.append(m)
    return out


def run_chat_ollama(spec: dict, ctx) -> dict:
    """Streams tokens from Ollama and forwards them to the coordinator in small batches (~150 ms).
    With `tools`, the model may answer with tool calls instead of (or as well as) text."""
    ctx.log(f"ollama chat model={spec['model']}" + (f" tools={len(spec['tools'])}" if spec.get("tools") else ""))
    text, pending, last_flush, final, tool_calls = [], [], time.monotonic(), {}, []
    note_ollama(ctx, spec["model"])
    messages = spec["messages"]
    if any(m.get("tool_calls") and m.get("content") for m in messages) and hides_calls(spec["model"]):
        messages = calls_as_text(messages)
    with open_stream(
        "POST", f"{OLLAMA_URL}/api/chat", ctx.should_stop,
        json={"model": spec["model"], "messages": messages, "stream": True, "keep_alive": KEEP_ALIVE,
              "options": chat_options(spec),
              **({"tools": spec["tools"]} if spec.get("tools") else {}),
              **({"think": spec["think"]} if isinstance(spec.get("think"), bool) else {})},
        timeout=httpx.Timeout(CHAT_READ_TIMEOUT, connect=5),
    ) as r:
        if r.status_code >= 400:
            r.read()
            try:
                msg = r.json().get("error", r.text)
            except Exception:
                msg = r.text
            if "think" in spec and r.status_code == 400 and "thinking" in str(msg):
                # an Ollama that rejects the think flag for this model: run it once more without the flag
                return run_chat_ollama({k: v for k, v in spec.items() if k != "think"}, ctx)
            # 4xx from Ollama = the request itself is wrong for this model (e.g. "does not support tools")
            raise (JobError if 400 <= r.status_code < 500 else RuntimeError)(f"ollama {r.status_code}: {msg}")
        for line in r.iter_lines():
            if not line:
                continue
            if ctx.should_stop():  # cancelled (e.g. its agent task was cancelled) or owner paused: free the GPU now
                raise Released("chat stopped")
            d = json.loads(line)
            if d.get("error"):
                raise RuntimeError(d["error"])
            msg = d.get("message", {})
            tool_calls.extend(msg.get("tool_calls") or [])
            piece = msg.get("content", "")
            if piece:
                text.append(piece)
                pending.append(piece)
            if pending and (d.get("done") or time.monotonic() - last_flush > 0.15):
                ctx.stream("".join(pending))
                pending, last_flush = [], time.monotonic()
            if d.get("done"):
                final = d
    ctx.log(f"done: {final.get('eval_count', 0)} tokens in {final.get('total_duration', 0) / 1e9:.1f}s"
            + (f", {len(tool_calls)} tool call(s)" if tool_calls else ""))
    return {
        "model": final.get("model", spec["model"]),
        "message": {"role": "assistant", "content": "".join(text),
                    **({"tool_calls": tool_calls} if tool_calls else {})},
        "eval_count": final.get("eval_count", 0),
        "prompt_eval_count": final.get("prompt_eval_count", 0),
        "total_duration_s": final.get("total_duration", 0) / 1e9,
        **({"done_reason": "length"} if final.get("done_reason") == "length" else {}),
        "ctx": ollama_context(spec["model"]),
    }


def ollama_context(model: str) -> int | None:
    """The context Ollama runs this model with now. It says nothing when a chat is longer: it drops the beginning."""
    try:
        for m in httpx.get(f"{OLLAMA_URL}/api/ps", timeout=2).json().get("models") or []:
            if model in (m.get("name"), m.get("model")) or f"{model}:latest" == m.get("name"):
                return m.get("context_length")
    except Exception:
        pass                                                # not worth failing an answer for
    return None


def run_embed_ollama(spec: dict, ctx) -> dict:
    """Embeddings for a list of texts via Ollama /api/embed (one call, all inputs)."""
    ctx.log(f"ollama embed model={spec['model']} inputs={len(spec['input'])}")
    note_ollama(ctx, spec["model"])
    r = httpx.post(f"{OLLAMA_URL}/api/embed", json={"model": spec["model"], "input": spec["input"],
                                                  "keep_alive": KEEP_ALIVE}, timeout=httpx.Timeout(600, connect=5))
    if r.status_code >= 400:
        try:
            msg = r.json().get("error", r.text)
        except Exception:
            msg = r.text
        raise (JobError if r.status_code < 500 else RuntimeError)(f"ollama {r.status_code}: {msg}")
    d = r.json()
    vecs = d.get("embeddings") or []
    if len(vecs) != len(spec["input"]):
        raise RuntimeError(f"expected {len(spec['input'])} embeddings, got {len(vecs)}")
    return {"model": spec["model"], "embeddings": vecs, "prompt_eval_count": d.get("prompt_eval_count", 0),
            "dimensions": len(vecs[0]) if vecs else 0}


def run_pull_ollama(spec: dict, ctx) -> dict:
    """Download an Ollama model onto this PC, reporting progress (bytes summed over all layers)."""
    model = spec["model"]
    ctx.log(f"ollama pull {model}")
    layers: dict[str, tuple[int, int]] = {}
    status, last = "starting", 0.0
    with httpx.stream("POST", f"{OLLAMA_URL}/api/pull", json={"model": model, "stream": True},
                      timeout=httpx.Timeout(None, connect=10)) as r:
        if r.status_code >= 400:
            r.read()
            raise (JobError if r.status_code < 500 else RuntimeError)(f"ollama {r.status_code}: {r.text[:300]}")
        for line in r.iter_lines():
            if not line:
                continue
            if ctx.should_stop():  # cancelled or owner paused: Ollama keeps the partial download for next time
                raise Released("pull stopped")
            d = json.loads(line)
            if d.get("error"):
                err = d["error"]
                # unknown model / bad name can't succeed anywhere; network trouble can be retried
                raise (JobError if any(s in err for s in ("not exist", "not found", "invalid")) else RuntimeError)(err)
            status = d.get("status", status)
            if d.get("digest") and d.get("total"):
                layers[d["digest"]] = (d.get("completed", 0), d["total"])
            if time.monotonic() - last > 1 or status == "success":
                done, total = sum(c for c, _ in layers.values()), sum(t for _, t in layers.values())
                ctx.progress({"status": status, "completed": done, "total": total})
                last = time.monotonic()
    if status != "success":
        raise RuntimeError(f"pull ended with status '{status}'")
    total = sum(t for _, t in layers.values())
    ctx.log(f"pulled {model} ({total / 2**30:.2f} GB)")
    ctx.models_changed()
    return {"model": model, "status": "success", "bytes": total}


# ---------- Shanidar's own runner (llama.cpp) ----------
# auto: a model downloaded with `shanidar pull` runs on the Shanidar runner, anything else on Ollama (if the
# owner has it). "shanidar" or "ollama" forces one engine for every model.
MODEL_BACKEND = os.environ.get("SHANIDAR_MODEL_BACKEND", "auto")


def backend_for(model: str, pulling: bool = False) -> str:
    from shanidar.runner import catalog, store
    if MODEL_BACKEND in ("shanidar", "ollama"):
        return MODEL_BACKEND
    if pulling:
        return "shanidar" if catalog.canonical(model) in catalog.MODELS else "ollama"
    return "shanidar" if store.installed(model) else "ollama"


def sandboxed(ctx) -> bool:
    """Someone else's AI job on a PC the platform doesn't trust: only the sandboxed engine may answer it."""
    return bool(getattr(ctx, "needs_vm_here", False))


def model_engine(ctx, ctx_model: str | None = None):
    """The engine for this job. Using one stops the other, so only one model is ever in memory."""
    from shanidar.runner import engine, sandbox, store
    from shanidar.runner.ossandbox import engine as os_engine
    caps = getattr(ctx, "caps", None) or {}
    engines = {"shanidar": lambda: engine.engine(),
               "os-sandbox": lambda: os_engine.engine(),
               "sandbox": lambda: sandbox.sandbox(caps, getattr(ctx, "limits", None))}
    if sandboxed(ctx):   # someone else's AI job on a volunteer's PC: a sandbox, never the plain engine
        want = "os-sandbox" if caps.get("isolation_ai") == "os-sandbox" else "sandbox"
    else:
        # the owner's own job, or a trusted PC: still a sandbox if the model isn't from our own catalogue
        meta = store.installed(ctx_model) if ctx_model else None
        want = "shanidar" if meta is None or store.is_pinned(meta) else "os-sandbox"
    for name, existing in (("shanidar", engine._ENGINE), ("os-sandbox", os_engine._ENGINE),
                           ("sandbox", sandbox._SANDBOX)):
        if name != want and existing is not None:
            existing.stop()                       # one model in memory at a time
    e = engines[want]()
    lim = getattr(ctx, "limits", None)
    if want != "sandbox" and lim is not None:     # (the Docker engine applies them itself)
        e.set_limits(lim.use_gpu and getattr(getattr(ctx, "w", None), "use_gpu", True) is not False, lim.max_cpus)
    return e, want


def run_chat(spec: dict, ctx) -> dict:
    if backend_for(spec["model"]) == "ollama" and not sandboxed(ctx):
        try:
            return run_chat_ollama(spec, ctx)
        except InterruptedError:
            raise Released("chat stopped")
    from shanidar.runner import chat, engine
    eng, where = model_engine(ctx, spec["model"])
    ctx.log(f"{where} chat model={spec['model']}" + (f" tools={len(spec['tools'])}" if spec.get("tools") else ""))
    pending, last = [], [time.monotonic()]

    def on_text(piece):
        pending.append(piece)
        if time.monotonic() - last[0] > 0.15:
            ctx.stream("".join(pending))
            pending.clear()
            last[0] = time.monotonic()

    opts = chat_options(spec)  # the same output cap as with Ollama
    try:
        with loaded(eng, spec["model"], ctx.should_stop) as url:
            res = chat.stream_chat(url, spec["model"], {**spec, "options": opts}, on_text, ctx.should_stop,
                                   CHAT_READ_TIMEOUT)
            res["ctx"] = getattr(eng, "ctx", None)          # how much fits: agents shorten their history to it
        res["engine"] = where
    except InterruptedError:
        raise Released("chat stopped")
    except chat.ChatError as e:
        raise JobError(str(e))
    except engine.OutOfMemory as e:
        raise Released(str(e), memory=True)
    except engine.EngineError as e:
        raise RuntimeError(str(e))
    if pending:
        ctx.stream("".join(pending))
    ctx.log(f"done: {res['eval_count']} tokens in {res['total_duration_s']:.1f}s"
            + (f" ({res['tokens_per_s']} tok/s)" if res.get("tokens_per_s") else ""))
    return res


def run_embed(spec: dict, ctx) -> dict:
    if backend_for(spec["model"]) == "ollama" and not sandboxed(ctx):
        return run_embed_ollama(spec, ctx)
    from shanidar.runner import chat, engine
    eng, where = model_engine(ctx, spec["model"])
    ctx.log(f"{where} embed model={spec['model']} inputs={len(spec['input'])}")
    try:
        with loaded(eng, spec["model"], ctx.should_stop) as url:
            d = chat.embed(url, spec["model"], spec["input"], should_stop=ctx.should_stop)
    except InterruptedError:
        raise Released("stopped")
    except chat.ChatError as e:
        raise JobError(str(e))
    except engine.OutOfMemory as e:
        raise Released(str(e), memory=True)
    except engine.EngineError as e:
        raise RuntimeError(str(e))
    vecs = d["embeddings"]
    if len(vecs) != len(spec["input"]):
        raise RuntimeError(f"expected {len(spec['input'])} embeddings, got {len(vecs)}")
    return {"model": spec["model"], "embeddings": vecs, "prompt_eval_count": d["prompt_eval_count"],
            "dimensions": len(vecs[0]) if vecs else 0, "engine": where}


MANAGE_HERE = ("this PC doesn't let the group's web page change its models. Do it on the PC itself (shanidar pull, share, rm), or "
               "set \"manage_models_from_group\": true in its limits.json")


def run_models(spec: dict, ctx) -> dict:
    """The owner looks a model up, removes it, or chooses whether it may help others, from the web page."""
    from shanidar.runner import engine, sources, store
    from shanidar.runner.ossandbox import engine as os_engine
    action, model = spec["action"], spec["model"]
    try:
        if action == "lookup":
            return sources.for_the_group(sources.look_up(model, spec.get("sha256")))       # no local files, no private addresses: not from the web
        if action == "remove":
            for e in (engine._ENGINE, os_engine._ENGINE):
                if e is not None and e.model == store.canonical(model):
                    e.stop()
            if not store.remove(model):
                raise JobError(f"{model} is not on this PC")
            return {"model": model, "status": "removed"}
        if action == "share":
            return store.view(store.set_shared(model, bool(spec.get("shared"))))
    except (sources.SourceError, store.StoreError) as e:
        raise JobError(str(e)) from e
    finally:
        ctx.models_changed()
    raise JobError(f"this version of Shanidar doesn't know {action!r}. Update it on this PC")


def run_pull(spec: dict, ctx) -> dict:
    if not getattr(ctx, "owner_job", True):
        raise JobError("only a PC's owner decides which models are on it")
    if not getattr(ctx, "may_manage_models", False):
        raise JobError(MANAGE_HERE)
    if spec.get("action"):
        return run_models(spec, ctx)
    if not spec.get("lookup_id") and backend_for(spec["model"], pulling=True) == "ollama":
        return run_pull_ollama(spec, ctx)
    from shanidar.runner import sources, store
    model = spec["model"]
    ctx.log(f"shanidar runner pull {model}")
    last = [0.0]

    def progress(done, total):
        if ctx.should_stop():  # the partial download is kept and resumed next time
            raise Released("pull stopped")
        if time.monotonic() - last[0] > 1 or done >= total:
            ctx.progress({"status": "downloading", "completed": done, "total": total})
            last[0] = time.monotonic()

    try:
        found = sources.looked_up(spec["lookup_id"]) if spec.get("lookup_id") else None
        if found and found["name"] != model:
            raise JobError("that lookup was for another model. Look it up again")
        meta = store.pull(model, progress, found)
    except sources.SourceError as e:
        raise JobError(str(e)) from e
    except store.StoreError as e:
        raise (JobError if "not in Shanidar's model catalogue" in str(e) else RuntimeError)(str(e))
    ctx.progress({"status": "success", "completed": meta["size"], "total": meta["size"]})
    ctx.log(f"pulled {model} ({meta['size'] / 2**30:.2f} GB)")
    ctx.models_changed()
    return {"model": model, "status": "success", "bytes": meta["size"], "engine": "shanidar"}


def container_user() -> str:
    """Non-root user the job runs as. On Linux/macOS bind-mounted folders keep the host's ownership, so
    the job runs as the worker's own (non-root) user to be able to write /ckpt and /out. Docker Desktop
    on Windows doesn't map ownership, so the image's unprivileged user 10001 is used there."""
    if hasattr(os, "getuid") and os.getuid() != 0:
        return f"{os.getuid()}:{os.getgid()}"
    return "10001:10001"


def vm_runtime_args(spec: dict, ctx) -> list[str]:
    """Extra docker flags for a job that must run in a VM-level sandbox (spec.isolation == "vm": agent code that
    may land on a volunteer's PC). On Linux that means the gVisor/Kata runtime; Docker Desktop (Windows/macOS)
    already runs every container in a VM. An untrusted PC without any VM sandbox refuses the job outright."""
    if spec.get("isolation") != "vm" and (getattr(ctx, "requirements", None) or {}).get("isolation") != "vm":
        return []
    if getattr(ctx, "vm_runtime", None):
        return ["--runtime", ctx.vm_runtime]
    if getattr(ctx, "isolation", None) == "vm":
        return []  # the whole Docker engine lives in a VM (Docker Desktop)
    if getattr(ctx, "needs_vm_here", True):
        raise RuntimeError("this job needs a VM sandbox and this PC has none (plain containers only)")
    return []      # trusted PC or the owner's own: normal container rules


def container_name(ctx) -> str:
    return f"shanidar-job-{ctx.job_id}-w{ctx.worker_id}-{ctx.tag}"


def container_labels(ctx) -> list[str]:
    """How this worker, and scripts/stop.ps1, find their own containers and nobody else's."""
    return ["--label", f"shanidar.worker={ctx.tag}"]


def sandbox_args(name: str, spec: dict, ckpt: Path, out: Path, extra: list[str] | None = None, gpu: bool = False) -> list[str]:
    """docker run flags. Untrusted job code gets: no network, read-only root, no Linux capabilities,
    no privilege escalation, a non-root user, CPU/memory/process limits, and only its own two folders. `gpu`: the graphics card too; what the job itself says about that isn't looked at here."""
    args = [
        "docker", "run", "--rm", "--init", "--name", name,  # --init: stop signals reach the job promptly
        "--network", "none",
        "--read-only", "--tmpfs", "/tmp:size=256m",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", "256",
        "--cpus", str(spec.get("cpus", 2)),
        "--cpu-shares", "256",  # 1/4 of the default weight: the owner's own programs win when they compete
        "--memory", f"{int(spec.get('memory_mb', 1024))}m",
        "--user", container_user(),
        "-v", f"{ckpt}:/ckpt", "-v", f"{out}:/out",
        *(extra or []),
    ]
    if gpu:
        args += ["--gpus", "all"]
    return args + [spec["image"], *spec.get("command", [])]


def run_batch(spec: dict, ctx) -> dict:
    image = spec["image"]
    if image not in ALLOWED_IMAGES:
        raise PermissionError(f"image {image} is not on this worker's allowlist")
    gpu = bool(spec.get("gpu"))
    if gpu and not (hasattr(ctx, "may_use_gpu") and ctx.may_use_gpu()):
        raise Released("programs may not use this PC's graphics card")
    isolation = vm_runtime_args(spec, ctx)  # before anything is downloaded: refuse early if no VM sandbox
    ckpt, out = ctx.workdir / "ckpt", ctx.workdir / "out"
    for d in (ckpt, out):
        outfiles.fresh_folder(d)
    prior = ctx.download_checkpoint()
    if prior:
        outfiles.write_new(ckpt, "state.npz", prior)
        ctx.log(f"downloaded checkpoint ({len(prior)} bytes) — resuming")

    name = container_name(ctx)
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)  # leftover from a crashed run
    proc = subprocess.Popen(sandbox_args(name, spec, ckpt, out, container_labels(ctx) + isolation, gpu), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    threading.Thread(target=outfiles.log_lines, args=(proc.stdout, ctx.log), daemon=True).start()

    started, last_mtime, stopped = time.monotonic(), -1.0, False

    def sync_checkpoint():
        nonlocal last_mtime
        got = outfiles.read(ckpt, "state.npz", outfiles.MAX_CHECKPOINT, newer_than=last_mtime)
        if got:
            data, last_mtime = got
            ctx.upload_checkpoint(data)

    try:
        while proc.poll() is None:
            time.sleep(1)
            sync_checkpoint()
            if ctx.should_stop() and not stopped:
                stopped = True
                ctx.log("owner needs this PC (or lease lost): stopping container, keeping last checkpoint")
                subprocess.run(["docker", "stop", "-t", "5", name], capture_output=True)
        sync_checkpoint()
        elapsed = time.monotonic() - started
        result = outfiles.result(out)
    except outfiles.Unsafe as e:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)       # it may still be running
        raise JobError(f"the job was stopped, because of a file it wrote: {e}")
    finished = proc.returncode == 0 and result is not None
    if stopped and not finished:  # if it finished anyway before the stop landed, submit the result
        raise Released("stopped by owner")
    if proc.returncode != 0:
        raise RuntimeError(f"container exited with code {proc.returncode}")
    if result is None:
        # The program ran to completion but never produced a result (e.g. a plugin that never calls output()).
        # It would do exactly the same on every PC, so fail once instead of burning all retries.
        raise JobError("the job finished without writing a result (/out/result.json); "
                       "plugin scripts must call output(...)")
    # Work = wall seconds x CPU limit x this PC's measured speed (1.0 = reference laptop), so a slow PC that
    # takes twice as long earns the same for the same piece. Still a first approximation, not final economics.
    score = float(getattr(ctx, "cpu_score", 1.0) or 1.0)
    result["normalized_seconds"] = round(elapsed * float(spec.get("cpus", 2)) * score, 2)
    result["cpu_score"] = score
    result["wall_seconds"] = round(elapsed, 2)
    return result


RUNNERS = {"echo": run_echo, "chat": run_chat, "batch": run_batch, "pull": run_pull, "embed": run_embed}
