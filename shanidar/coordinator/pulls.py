"""Models on your own PCs: look one up, download it, share it, remove it, and watch the progress.

  GET  /models/mine                               -> your PCs and the models on them
  POST /models/lookup  {model, worker_id, sha256?} -> {job_id}: that PC finds out what the model is and whether it fits
  GET  /models/lookup/{job_id}                    -> {state, error, result}
  POST /models/pull    {model, worker_ids?, lookup_id?} -> one 'pull' job per PC (default: all your online PCs)
  GET  /models/pulls                              -> your downloads with live progress
  POST /models/share   {model, worker_id, shared} -> may this model answer other people's questions?
  POST /models/remove  {model, worker_id}
  POST /worker/jobs/{id}/progress                 -> worker reports {status, completed, total} (bytes)

Only a PC's owner may do any of this: it is their disk and internet. The coordinator never follows a link itself; the
owner's PC does (shanidar/runner/sources.py), and it refuses links into private networks. ':cloud' models are refused
(they forward prompts to a third party, which a worker must never do).
"""
import re
import threading
import time

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from shanidar.coordinator import auth, jobs, leases, scheduler
from shanidar.coordinator.db import row
from shanidar.runner import sources

MODEL_RE = re.compile(r"^[a-z0-9][a-z0-9._\-/]{0,120}(:[a-z0-9._\-]{1,60})?$")


class PullRequest(BaseModel):
    model: str = Field(min_length=1, max_length=300)
    worker_ids: list[int] | None = None
    lookup_id: str | None = Field(None, max_length=40)


class LookupRequest(BaseModel):
    model: str = Field(min_length=1, max_length=1000)
    worker_id: int
    sha256: str | None = Field(None, max_length=80)


class OnePc(BaseModel):
    model: str = Field(min_length=1, max_length=300)
    worker_id: int


class Share(OnePc):
    shared: bool


# Links as the person pasted them, only in memory and only until the PC has taken the lookup or an hour has passed: what
# follows the '?' can be a secret key. The database, the backups and the logs only ever get the link without it.
_LINKS: dict[int, tuple[float, str]] = {}
_LINKS_LOCK = threading.Lock()          # so a PC can't take the job before its link is here


def link_for(job: dict) -> dict:
    """Give the PC that just took this job the whole link."""
    if job["type"] != "pull" or (job["spec"] or {}).get("action") != "lookup":
        return job
    with _LINKS_LOCK:
        held = _LINKS.get(job["id"])
    return {**job, "spec": {**job["spec"], "model": held[1]}} if held else job


NOT_FROM_HERE = ("this PC doesn't let the group's web page change its models. Do it on the PC itself, or set "
                 "\"manage_models_from_group\": true in its limits.json")
UPDATE_FIRST = "this PC runs an older Shanidar. Update it there first (docs/join-as-volunteer.md)"


class Progress(BaseModel):
    status: str = Field(max_length=200)
    completed: int = 0
    total: int = 0


def check_model_name(name: str) -> str:
    name = name.strip().lower()
    if not MODEL_RE.match(name):
        raise HTTPException(422, "not a valid Ollama model name (e.g. qwen2.5:7b or library/llama3.1:8b)")
    if name.endswith(":cloud") or "-cloud" in name.split(":")[-1]:
        raise HTTPException(422, "':cloud' models run on a third-party service, not on your PC; they can't be pulled")
    return name


def progress_view(state, job: dict) -> dict | None:
    p = state.progress.get(job["id"])
    if not p:
        return None
    pct = round(100 * p["completed"] / p["total"], 1) if p["total"] else None
    return {**p, "percent": pct}


def register(app: FastAPI) -> None:
    def db(request: Request):
        return request.app.state.db.conn

    def my_pc(conn, user: dict, worker_id: int) -> dict:
        w = row(conn.execute("SELECT * FROM workers WHERE id = ? AND owner_user_id = ? AND state != 'left'",
                             (worker_id, user["id"])).fetchone())
        if w is None:
            raise HTTPException(403, "that is not one of your own PCs")
        return w

    def ready_pc(conn, user: dict, worker_id: int) -> dict:
        w = my_pc(conn, user, worker_id)
        if not (w["caps"] or {}).get("model_sources"):
            raise HTTPException(409, UPDATE_FIRST)
        if not w["caps"].get("models_from_group"):
            raise HTTPException(409, NOT_FROM_HERE)
        if w["state"] not in scheduler.WORKING_STATES:
            raise HTTPException(409, f"{w['name']} is {w['state']}. Start Shanidar there first")
        return w

    def ask_pc(conn, user: dict, w: dict, spec: dict, name: str) -> dict:
        return {"job_id": jobs.create_job(conn, user, "pull", spec, {"target_worker": w["id"]}, "private", name[:200])["id"]}

    @app.get("/models/mine")
    def mine(user=Depends(auth.current_user), conn=Depends(db)):
        out = []
        for r in conn.execute("SELECT * FROM workers WHERE owner_user_id = ? AND state != 'left' ORDER BY id", (user["id"],)):
            w = row(r)
            caps = w["caps"] or {}
            info, abilities = caps.get("model_info") or {}, caps.get("model_caps") or {}
            models = [info.get(m) or {"name": m, "size": None, "source": "ollama", "verified": "no", "license": None, "quant": None,
                                      "caps": abilities.get(m) or [], "sandboxed": False, "shared": bool(w["trusted"])}
                      for m in caps.get("models") or []]
            why_not = (UPDATE_FIRST if not caps.get("model_sources") else NOT_FROM_HERE if not caps.get("models_from_group")
                       else None if w["state"] in scheduler.WORKING_STATES else f"{w['name']} is {w['state']}")
            out.append({"worker_id": w["id"], "worker": w["name"], "state": w["state"], "can_add": why_not is None, "why_not": why_not,
                        "approved": scheduler.host_agreed(w), "said_no": scheduler.host_refused(w),
                        "sources": caps.get("model_sources") or [], "free_disk_gb": caps.get("free_disk_gb"), "models": models})
        return out

    @app.post("/models/lookup")
    def lookup(body: LookupRequest, user=Depends(auth.current_user), conn=Depends(db)):
        try:
            sources.parse(body.model)              # only reads the text: tell the person at once if it can't work
        except sources.SourceError as e:
            raise HTTPException(422, str(e))
        w = ready_pc(conn, user, body.worker_id)
        whole = body.model.strip()
        kept = whole.split("?")[0].split("#")[0] if whole.lower().startswith("https://") else whole
        spec = {"action": "lookup", "model": kept, **({"sha256": body.sha256} if body.sha256 else {})}
        with _LINKS_LOCK:
            for k in [k for k, (at, _) in _LINKS.items() if time.time() - at > sources.LOOKUP_TTL_S]:
                _LINKS.pop(k, None)
            job = ask_pc(conn, user, w, spec, f"look up a model on {w['name']}")
            if kept != whole:
                _LINKS[job["job_id"]] = (time.time(), whole)
        return job

    @app.get("/models/lookup/{job_id}")
    def lookup_result(job_id: int, request: Request, user=Depends(auth.current_user), conn=Depends(db)):
        j = row(conn.execute("SELECT * FROM jobs WHERE id = ? AND user_id = ? AND type = 'pull'", (job_id, user["id"])).fetchone())
        if j is None or (j["spec"] or {}).get("action") != "lookup":
            raise HTTPException(404, "no such lookup")
        done = j["state"] == "succeeded"
        return {"job_id": job_id, "worker_id": (j["requirements"] or {}).get("target_worker"), "state": j["state"], "error": j["error"],
                "result": request.app.state.storage.load_result(job_id) if done else None}

    def looked_up_on(request: Request, conn, user: dict, worker_id: int, lookup_id: str) -> dict | None:
        """The result of a lookup THIS user made on THIS PC within the hour, or None. (The PC checks it once more.)"""
        for r in conn.execute("SELECT * FROM jobs WHERE type = 'pull' AND state = 'succeeded' AND user_id = ? AND created_at > ? "
                              "ORDER BY id DESC LIMIT 100", (user["id"], time.time() - sources.LOOKUP_TTL_S)):
            j = row(r)
            if (j["spec"] or {}).get("action") == "lookup" and (j["requirements"] or {}).get("target_worker") == worker_id:
                found = request.app.state.storage.load_result(j["id"]) or {}
                if found.get("lookup_id") == lookup_id:
                    return found
        return None

    @app.post("/models/share")
    def share(body: Share, user=Depends(auth.current_user), conn=Depends(db)):
        w = ready_pc(conn, user, body.worker_id)
        return ask_pc(conn, user, w, {"action": "share", "model": body.model, "shared": body.shared}, f"share a model on {w['name']}")

    @app.post("/models/remove")
    def remove(body: OnePc, user=Depends(auth.current_user), conn=Depends(db)):
        w = ready_pc(conn, user, body.worker_id)
        if body.model not in ((w["caps"] or {}).get("model_info") or {}):
            raise HTTPException(404, f"{body.model} is not a Shanidar model on {w['name']}. Models that belong to Ollama are removed "
                                     "with Ollama")
        return ask_pc(conn, user, w, {"action": "remove", "model": body.model}, f"remove {body.model} from {w['name']}")

    @app.post("/models/pull")
    def pull(body: PullRequest, request: Request, user=Depends(auth.current_user), conn=Depends(db)):
        try:
            outside = sources.parse(body.model).kind in ("huggingface", "url")
        except sources.SourceError as e:
            raise HTTPException(422, str(e))
        if outside:
            body.model = body.model.split("?")[0]
        if outside or body.lookup_id:
            if not body.lookup_id or len(body.worker_ids or []) != 1:
                raise HTTPException(409, "look this model up on one of your PCs first, so you can see what you get")
            w = ready_pc(conn, user, body.worker_ids[0])
            found = looked_up_on(request, conn, user, w["id"], body.lookup_id)
            if found is None:
                raise HTTPException(409, "that lookup is older than an hour, or not yours. Look the model up again")
            if found.get("problem"):
                raise HTTPException(409, found["problem"])
            job = ask_pc(conn, user, w, {"model": found["name"], "lookup_id": body.lookup_id}, f"pull {found['name']} on {w['name']}")
            return {"model": found["name"], "pulls": [{"worker_id": w["id"], "worker": w["name"], **job, "status": "queued"}]}
        model = check_model_name(body.model)
        mine = [row(w) for w in conn.execute("SELECT * FROM workers WHERE owner_user_id = ?", (user["id"],))]
        if body.worker_ids is not None:
            unknown = set(body.worker_ids) - {w["id"] for w in mine}
            if unknown:
                raise HTTPException(403, f"you can only pull models onto your own machines (not {sorted(unknown)})")
            targets = [w for w in mine if w["id"] in body.worker_ids]
        else:
            targets = [w for w in mine if w["state"] in scheduler.WORKING_STATES]  # a download needs little RAM
        targets = [w for w in targets if "pull" in (w["caps"] or {}).get("job_types", [])]
        willing = [w for w in targets if (w["caps"] or {}).get("models_from_group", True)]       # older PCs don't say: they accept
        if targets and not willing:
            raise HTTPException(409, NOT_FROM_HERE)
        targets = willing
        if not targets:
            raise HTTPException(409, "none of the chosen machines is online with Ollama running")
        out = []
        for w in targets:
            if scheduler.has_model(w["caps"], model):
                out.append({"worker_id": w["id"], "worker": w["name"], "job_id": None, "status": "already installed"})
                continue
            job = jobs.create_job(conn, user, "pull", {"model": model}, {"target_worker": w["id"]}, "private",
                                  f"pull {model} on {w['name']}")
            out.append({"worker_id": w["id"], "worker": w["name"], "job_id": job["id"], "status": "queued"})
        return {"model": model, "pulls": out}

    @app.get("/models/pulls")
    def pulls(request: Request, user=Depends(auth.current_user), conn=Depends(db), limit: int = 30):
        out = []
        for r in conn.execute("SELECT * FROM jobs WHERE type = 'pull' AND user_id = ? ORDER BY id DESC LIMIT ?",
                              (user["id"], limit)):
            j = row(r)
            if j["spec"].get("action"):
                continue                      # lookups and the like are not downloads
            w = conn.execute("SELECT name FROM workers WHERE id = ?",
                             ((j["requirements"] or {}).get("target_worker"),)).fetchone()
            out.append({"job_id": j["id"], "model": j["spec"]["model"], "worker": w["name"] if w else None,
                        "worker_id": (j["requirements"] or {}).get("target_worker"), "state": j["state"],
                        "error": j["error"], "progress": progress_view(request.app.state, j),
                        "created_at": j["created_at"], "finished_at": j["finished_at"]})
        return out

    @app.post("/worker/jobs/{job_id}/progress")
    def report(job_id: int, body: Progress, request: Request, w=Depends(auth.current_worker), conn=Depends(db)):
        if not leases.touch(conn, job_id, w["id"], time.time()):  # progress = alive: extends the lease
            raise HTTPException(409, "you do not hold this job")
        request.app.state.progress[job_id] = {**body.model_dump(), "at": time.time()}
        return {"ok": True}
