"""Coordinator HTTP API. Run: uv run uvicorn shanidar.coordinator.app:app --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 3
(without that last option it waits for every open question before it stops)."""
import asyncio
import json
import threading
import time
import unicodedata
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from shanidar import config
import httpx

from shanidar.coordinator import (agents, auth, files, gateway, groups, jobs, leases, ledger, plugins, providers,
                                  history, knowledge, onboarding, pilot, pulls)
from shanidar.coordinator import access, bodylimit, brief, chats, contexts, logins, names, scheduler, shown, training, waiting
from shanidar.coordinator.db import Database, log_event, now, row, tx
from shanidar.coordinator.storage import Storage

STATIC = Path(__file__).parent / "static"
# The browser itself refuses anything the page would load from, or send to, another address. A chat on someone's own PC stays unseen by others.
PAGE_RULES = ("default-src 'self' 'unsafe-inline' data: blob:; connect-src 'self'; object-src 'none'; "
              "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")


# ---------- request bodies ----------
class NewUser(BaseModel):
    name: str = Field(min_length=1, max_length=64)


class Credentials(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=200)
    client: Literal["browser", "program"] | None = None       # who keeps the key; without it: what the browser says about itself
    label: str | None = Field(None, max_length=80)


NewPassword = Annotated[str, Field(min_length=8, max_length=200)]


class Signup(Credentials):
    password: NewPassword
    invite: str | None = Field(None, max_length=40, description="a pilot invite code, if you have one")


class SetPassword(BaseModel):
    password: NewPassword
    old_password: str | None = Field(None, max_length=200)


class ResetToken(BaseModel):
    token: str = Field(min_length=8, max_length=200)


class ResetPassword(ResetToken):
    password: NewPassword


class NewJob(BaseModel):
    type: Literal["chat", "echo", "batch"]
    spec: dict[str, Any]
    requirements: dict[str, Any] = {}
    classification: Literal["public", "private"] = "public"
    name: str | None = Field(None, max_length=120)


class NewGroup(BaseModel):
    """One job split into many pieces: each grid combination / params entry becomes its own batch job."""
    name: str = Field(min_length=1, max_length=120)
    base: dict[str, Any]
    grid: dict[str, list[Any]] | None = None
    params: list[dict[str, Any]] | None = None
    reduce: str = "collect"
    classification: Literal["public", "private"] = "public"


class BatchSpec(BaseModel):
    """A sandboxed container job. Workers only run images on their own allowlist."""
    image: str
    command: list[str] = []
    cpus: float = Field(2, gt=0, le=64)
    memory_mb: int = Field(1024, ge=64, le=262144)
    gpu: bool = False


class ChatRequest(BaseModel):
    messages: list[dict[str, str]]
    model: str | None = None
    classification: Literal["public", "private"] = "public"


class RegisterWorker(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    caps: dict[str, Any]


class Heartbeat(BaseModel):
    caps: dict[str, Any] | None = None
    paused: bool = False
    low_memory: bool = False       # owner's PC is short of RAM: no new model jobs (running work continues)
    memory_note: str | None = Field(None, max_length=200)
    in_use: bool = False           # its owner is using the PC: only the owner's own jobs


def worker_state(paused: bool, low_memory: bool, in_use: bool = False) -> str:
    return "paused" if paused else "in_use" if in_use else "low_memory" if low_memory else "online"


class LogLine(BaseModel):
    text: str


class Result(BaseModel):
    result: dict[str, Any]


class Failure(BaseModel):
    error: str
    retryable: bool = True  # False: the job can't succeed on any worker (don't burn the other attempts)
    memory_stop: bool = False  # with a hand-back: the job had started, and this PC ran out of memory with it
    code: str | None = None  # with a hand-back: one of shown.CODES. The person who asked sees only this, never `error`


class StreamChunk(BaseModel):
    attempt: int            # not used any more: after a hand-back it is the same number again. The lease tells two runs apart
    delta: str


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


# ---------- app ----------
def create_app(data_dir: Path | None = None, sweep: bool = True) -> FastAPI:
    data_dir = data_dir or config.DATA_DIR

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.db = Database(data_dir / "shanidar.db")
        training.init(app.state.db.conn)
        chats.init(app.state.db.conn)
        app.state.storage = Storage(data_dir)
        app.state.streams = {}  # job_id -> {"run", "text"}: live partial output, memory only
        app.state.writers = {}  # chat id -> the task that reads a provider's answer for a saved chat (chats.follow)
        app.state.left = {}  # chat id -> until when we wait for a page that lost its connection (brief.py)
        brief.start(app.state.db.conn, app.state.storage)
        app.state.progress = {}  # job_id -> {"status", "completed", "total", "at"}: e.g. model download progress
        app.state.keybox = providers.KeyBox(data_dir)
        if not hasattr(app.state, "http"):  # tests may inject a mock transport before startup
            app.state.http = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10))
        _bootstrap_admin(app.state.db.conn, data_dir)
        stop = threading.Event()
        sweeper = threading.Thread(target=_sweeper, args=(app.state.db, app.state.storage, stop, app.state), daemon=True) if sweep else None
        if sweeper:
            sweeper.start()
        yield
        stop.set()
        if sweeper:
            await asyncio.to_thread(sweeper.join, 5)     # it may be in the middle of a write
        app.state.db.close()

    app = FastAPI(title="shanidar coordinator", lifespan=lifespan)
    app.add_middleware(bodylimit.BodyLimit)
    _routes(app)
    gateway.register(app)
    plugins.register(app)
    pulls.register(app)
    onboarding.register(app)  # join codes for volunteers, /workers/join, /worker/leave
    history.register(app)     # /history/agents, /history/chats: a user's own copy (shanidar agents sync)
    pilot.register(app)       # /admin/invites, /admin/stats: pilot invites and aggregate numbers
    knowledge.register(app)   # /knowledge: answers from your own documents, with citations
    agents.register(app)  # autonomous agents; resumes running agents after a restart
    files.register(app)   # workspaces and files on trusted storage
    training.register(app)  # sharing chats for training: the notice, the marks, taking back (nothing is exported)
    chats.register(app)     # saved chats
    return app


def _bootstrap_admin(conn, data_dir: Path) -> None:
    """First start: create an admin user and write its key to data/admin.key (keep that file private)."""
    if conn.execute("SELECT 1 FROM users").fetchone():
        return
    _, key = auth.create_user(conn, "admin", is_admin=True)
    (data_dir / "admin.key").write_text(key, encoding="utf-8")
    print(f"\n*** Created admin user. API key saved to {data_dir / 'admin.key'} ***\n")


WAL_EMPTY_S = 60.0


def _sweeper(db: Database, storage: Storage, stop: threading.Event, state) -> None:
    agents.init(db.conn)
    empty_at = 0.0
    while not stop.is_set():
        try:
            agents.clear_jobs(db.conn, storage)      # of deleted agent runs, once they have ended
            training.clear_deleted(db.conn, storage)  # the same for deleted chats
            chats.sweep(db.conn, storage, state.streams, state)    # finished answers go into their chat, and out of their job
            requeued = leases.expire(db.conn, now())
            if requeued:
                print(f"[sweeper] lease expired -> requeued/failed jobs {requeued}")
            groups.settle(db.conn, storage)  # backups for stragglers, finish split jobs
            if time.monotonic() >= empty_at:
                empty_at = time.monotonic() + (WAL_EMPTY_S if db.empty_wal() else 5)
        except Exception as e:  # keep sweeping even if one pass fails
            print(f"[sweeper] error: {e}")
        stop.wait(1.0)


_job_view = jobs.job_view


def _routes(app: FastAPI) -> None:
    def db(request: Request):
        return request.app.state.db.conn

    def storage(request: Request) -> Storage:
        return request.app.state.storage

    @app.get("/", include_in_schema=False)
    def index():
        # no-cache: browsers revalidate, so users never keep a stale UI after an update
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache", "Content-Security-Policy": PAGE_RULES})

    fonts = {p.name: p for p in (STATIC / "fonts").glob("*")}

    @app.get("/fonts/{name}", include_in_schema=False)
    def font(name: str):
        if name not in fonts:
            raise HTTPException(404, "no such font")
        # a changed font gets a new name, so browsers may keep it for good
        return FileResponse(fonts[name], media_type="font/woff2" if name.endswith(".woff2") else "text/plain; charset=utf-8",
                            headers={"Cache-Control": "public, max-age=31536000, immutable"})

    @app.get("/health")
    def health():
        return {"ok": True, "time": now()}

    # ----- users -----
    @app.post("/users")
    def create_user(body: NewUser, user=Depends(auth.current_user), conn=Depends(db)):
        if not user["is_admin"]:
            raise HTTPException(403, "admin only")
        try:
            u, key = auth.create_user(conn, body.name)
        except Exception:
            raise HTTPException(409, "name taken")
        return {"id": u["id"], "name": u["name"], "api_key": key}

    guard = app.state.login_guard = logins.Guard()

    def _slow_down(name: str, request: Request) -> tuple[str, str]:
        key = names.fold(name), logins.place(request)
        if wait := guard.wait(*key, now()):
            raise HTTPException(429, "too many attempts; wait a minute" if wait <= 60 else f"too many attempts; wait {wait // 60} minutes", headers={"Retry-After": str(wait)})
        return key

    @app.post("/auth/signup")
    def signup(body: Signup, request: Request, conn=Depends(db)):
        """Open sign-up, or with a pilot invite (which also works when open sign-up is closed, and tags the
        account with the pilot's name for its aggregate numbers)."""
        if body.invite:
            pilot._ready(request.app.state)
        if not config.OPEN_SIGNUP and not (body.invite and pilot.invite_valid(conn, body.invite)):
            raise HTTPException(403, "sign-up is closed; ask the admin for an account or an invite code")
        name = unicodedata.normalize("NFKC", body.name).strip()
        if why := names.problem(name):
            raise HTTPException(422, why)
        with tx(conn):
            logins.note_names(conn)
            taken = conn.execute("SELECT name_fold FROM users WHERE name_look = ? LIMIT 1", (names.look(name),)).fetchone()
            if taken:
                raise HTTPException(409, "that name is taken" if taken["name_fold"] == names.fold(name) else "that name looks too much like another one here")
            u, _ = auth.create_user(conn, name, password=body.password)
            tag = pilot.redeem(conn, body.invite, u["id"]) if body.invite else None  # 403 rolls the account back
            key = auth.issue_key(conn, u["id"], body.label or "signup", logins.kind_of(request.headers.get("user-agent"), body.client))
        return {"id": u["id"], "name": u["name"], "api_key": key, **({"pilot": tag} if tag else {})}

    @app.post("/auth/login")
    def login(body: Credentials, request: Request, conn=Depends(db)):
        """The same answer after the same time, whether the name or the password is wrong."""
        who = _slow_down(body.name, request)
        logins.note_names(conn)
        # exactly as it was made first: accounts from before may differ only in capitals
        u = conn.execute("SELECT * FROM users WHERE name = ? OR name_fold = ? ORDER BY name = ? DESC, id LIMIT 1", (body.name, who[0], body.name)).fetchone()
        if not logins.right_password(body.password, u["password_hash"] if u else None):
            guard.failed(*who, now())
            raise HTTPException(401, "wrong name or password")
        guard.worked(*who, now())
        with tx(conn):
            key = auth.issue_key(conn, u["id"], body.label or "login", logins.kind_of(request.headers.get("user-agent"), body.client))
        return {"id": u["id"], "name": u["name"], "api_key": key}

    @app.post("/auth/logout")
    def logout(request: Request, user=Depends(auth.current_user), conn=Depends(db)):
        """Ends the login that asks. The key an account was made with, such as the host's admin.key, stays."""
        with tx(conn):
            n = conn.execute("DELETE FROM api_keys WHERE key_hash = ?", (request.state.key_hash,)).rowcount
        return {"ended": bool(n)}

    @app.post("/auth/reset/check")
    def reset_check(body: ResetToken, request: Request, conn=Depends(db)):
        who = _slow_down(f"reset link {logins.place(request)}", request)          # by place only: links can't be guessed, and nobody shall block them for others
        u = logins.link_for(conn, body.token, now())
        if u is None:
            guard.failed(*who, now())
            raise HTTPException(404, "this link doesn't work any more. Ask the host for a new one")
        return {"name": u["name"]}

    @app.post("/auth/reset")
    def reset(body: ResetPassword, request: Request, conn=Depends(db)):
        """Ends every other login of the account, browsers and programs. PCs in the group go on."""
        who = _slow_down(f"reset link {logins.place(request)}", request)          # by place only: links can't be guessed, and nobody shall block them for others
        u = logins.use_link(conn, body.token, body.password, now())
        if u is None:
            guard.failed(*who, now())
            raise HTTPException(404, "this link doesn't work any more. Ask the host for a new one")
        with tx(conn):
            key = auth.issue_key(conn, u["id"], "reset", logins.kind_of(request.headers.get("user-agent")))
        return {"id": u["id"], "name": u["name"], "api_key": key}

    @app.post("/me/password")
    def set_password(body: SetPassword, request: Request, user=Depends(auth.current_user), conn=Depends(db)):
        """Asks for the old password, or a login somebody left open would be enough to take the account. Ends the other browser logins."""
        if user["password_hash"] is not None:
            who = _slow_down(user["name"], request)
            if not logins.right_password(body.old_password or "", user["password_hash"]):
                guard.failed(*who, now())
                raise HTTPException(403, "wrong current password")
        with tx(conn):
            n = logins.set_password(conn, user["id"], body.password, now(), keep=request.state.key_hash)
        return {"ok": True, "ended": n}

    @app.post("/me/sign-out-everywhere")
    def sign_out_everywhere(user=Depends(auth.current_user), conn=Depends(db)):
        """Every browser. Programs signed in with `shanidar login`, the desktop app and PCs in the group go on."""
        with tx(conn):
            return {"ended": logins.end_browsers(conn, user["id"])}

    @app.post("/me/reset-seen")
    def reset_seen(user=Depends(auth.current_user), conn=Depends(db)):
        with tx(conn):
            conn.execute("UPDATE password_resets SET seen = 1 WHERE user_id = ? AND used_at IS NOT NULL", (user["id"],))
        return {"ok": True}

    @app.get("/me/logins")
    def my_logins(request: Request, user=Depends(auth.current_user), conn=Depends(db)):
        return [{**{k: r[k] for k in ("id", "kind", "label", "created_at", "last_used")}, "this_one": r["key_hash"] == request.state.key_hash}
                for r in conn.execute("SELECT * FROM api_keys WHERE user_id = ? ORDER BY COALESCE(last_used, created_at) DESC", (user["id"],))]

    @app.delete("/me/logins/{login_id}")
    def end_login(login_id: int, user=Depends(auth.current_user), conn=Depends(db)):
        with tx(conn):
            if not conn.execute("DELETE FROM api_keys WHERE id = ? AND user_id = ?", (login_id, user["id"])).rowcount:
                raise HTTPException(404, "no such login")
        return {"ended": True}

    _chats_today = gateway.community_chats_today

    def _storage(state, user_id: int) -> dict:
        files._ready(state)
        u = files.usage(state.db.conn, user_id)
        return {k: u[k] for k in ("used_bytes", "quota_bytes", "files", "max_file_bytes")}

    @app.get("/me")
    def me(request: Request, user=Depends(auth.current_user), conn=Depends(db)):
        return {"id": user["id"], "name": user["name"], "is_admin": bool(user["is_admin"]), "mark": user["mark"], **logins.about(conn, user),
                "may_use_volunteers": access.may_use_volunteers(conn, user["id"]),
                "balance": ledger.balance(conn, user["id"]),
                "free_chats": {"used_24h": _chats_today(conn, user["id"]),
                               "limit": None if user["is_admin"] else config.FREE_CHATS_PER_DAY},
                "free_embeds": {"used_24h": gateway.community_embeds_today(conn, user["id"]),
                                "limit": None if user["is_admin"] or config.FREE_EMBEDS_PER_DAY <= 0
                                else config.FREE_EMBEDS_PER_DAY},
                "storage": _storage(request.app.state, user["id"])}

    # ----- jobs -----
    _create_job = jobs.create_job

    @app.post("/jobs")
    def submit(body: NewJob, user=Depends(auth.current_user), conn=Depends(db)):
        spec, req = body.spec, dict(body.requirements)
        if body.type == "batch":
            try:
                b = BatchSpec(**body.spec)
            except ValidationError as e:
                raise HTTPException(422, e.errors(include_url=False, include_context=False))
            spec = b.model_dump()
            # placement needs are derived from the spec so they can't disagree with what will run
            req.update(jobs.batch_requirements(spec))
        return _create_job(conn, user, body.type, spec, req, body.classification, body.name)

    # ----- split jobs (groups) -----
    @app.post("/groups")
    def create_group(body: NewGroup, user=Depends(auth.current_user), conn=Depends(db)):
        try:
            base = BatchSpec(**body.base).model_dump()
            param_sets = groups.expand(body.grid, body.params)
            groups.check_reducer(body.reduce)
        except ValidationError as e:
            raise HTTPException(422, e.errors(include_url=False, include_context=False))
        except ValueError as e:
            raise HTTPException(422, str(e))
        return groups.create(conn, user, body.name, base, param_sets, body.reduce, body.classification)

    @app.get("/groups")
    def list_groups(user=Depends(auth.current_user), conn=Depends(db), st=Depends(storage), limit: int = 30):
        q = "SELECT id FROM jobs WHERE type = 'group'" + ("" if user["is_admin"] else " AND user_id = ?") \
            + " ORDER BY id DESC LIMIT ?"
        args = (limit,) if user["is_admin"] else (user["id"], limit)
        out = []
        for r in conn.execute(q, args).fetchall():
            g = groups.view(conn, st, r["id"])
            g.pop("children"); g.pop("log", None); g.pop("events", None)
            out.append(g)
        return out

    @app.get("/groups/{gid}")
    def get_group(gid: int, user=Depends(auth.current_user), conn=Depends(db), st=Depends(storage)):
        g = groups.view(conn, st, gid)
        if g["type"] != "group" or (g["user_id"] != user["id"] and not user["is_admin"]):
            raise HTTPException(404, "group not found")
        return g

    @app.post("/jobs/{job_id}/cancel")
    def cancel_job(job_id: int, user=Depends(auth.current_user), conn=Depends(db), st=Depends(storage)):
        j = _job_view(conn, st, job_id)
        if j["user_id"] != user["id"] and not user["is_admin"]:
            raise HTTPException(404, "job not found")
        ids = groups.cancel(conn, job_id)
        if not ids:
            raise HTTPException(409, f"job is already {j['state']}")
        return {"cancelled": ids}

    @app.post("/chat")
    def chat(body: ChatRequest, user=Depends(auth.current_user), conn=Depends(db)):
        gateway.check_free_quota(conn, user)
        model = body.model or config.DEFAULT_CHAT_MODEL
        return _create_job(conn, user, "chat", {"model": model, "messages": body.messages},
                           {"model": model}, body.classification)

    @app.get("/jobs")
    def list_jobs(limit: int = 50, user=Depends(auth.current_user), conn=Depends(db), st=Depends(storage)):
        if user["is_admin"]:
            rows = conn.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,))
        else:
            rows = conn.execute("SELECT * FROM jobs WHERE user_id = ? ORDER BY id DESC LIMIT ?", (user["id"], limit))
        return waiting.add(conn, [row(r) for r in rows], st)

    @app.get("/jobs/{job_id}/stream")
    async def stream_job(job_id: int, request: Request, user=Depends(auth.current_user)):
        """Server-sent events: live text as a worker generates it, then the final job.
        Events: status {state, worker_id, attempts} | reset (job moved to another worker) | delta {text} | done {job}"""
        conn, st = request.app.state.db.conn, request.app.state.storage
        job = _job_view(conn, st, job_id)
        if job["user_id"] != user["id"] and not user["is_admin"]:
            raise HTTPException(404, "job not found")

        async def events():
            async for kind, data in jobs.follow(request.app.state, job_id, request.is_disconnected, user):
                yield _sse(kind, {"text": data} if kind == "delta" else data)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/jobs/{job_id}")
    def get_job(job_id: int, request: Request, user=Depends(auth.current_user), conn=Depends(db),
                st=Depends(storage)):
        job = _job_view(conn, st, job_id, with_detail=True, reader=user)
        if job["user_id"] != user["id"] and not user["is_admin"]:
            raise HTTPException(404, "job not found")
        job["progress"] = pulls.progress_view(request.app.state, job)
        return job

    # ----- read-only views -----
    @app.get("/workers")
    def list_workers(user=Depends(auth.current_user), conn=Depends(db)):
        """Your own PCs in full, and for the host all of them. Of other people's only those that share, and only what shown.pc() lists.
        `approved`: did the host agree that this PC works for others? `shares`: does this PC work for anyone but its owner? `for_you`: may YOUR jobs run on it?
        `memory_stops_24h`, `last_memory_stop_at`, `last_memory_stop_model` and `said_no` (only on your own PCs, and for the host): the host answered no, so it isn't waiting."""
        out, may = [], access.may_use_volunteers(conn, user["id"])
        for r in conn.execute("SELECT * FROM workers ORDER BY id"):
            w = row(r)
            w.pop("token_hash")
            in_full = w["owner_user_id"] == user["id"] or user["is_admin"]
            if in_full:
                w["said_no"] = scheduler.host_refused(w)
                w.update(waiting.of_pc(conn, w["id"]))
            w["approved"] = scheduler.host_agreed(w)
            w["shares"] = w["approved"] and not (w["caps"] or {}).get("only_my_jobs")
            w["for_you"] = scheduler.open_to(w, w["caps"], user["id"], may)[0]
            w["busy"] = conn.execute(
                "SELECT job_id FROM leases WHERE worker_id = ? AND status = 'active'", (w["id"],)).fetchone() is not None
            if w := w if in_full else shown.pc(w):
                out.append(w)
        return out

    @app.get("/ledger")
    def my_ledger(user=Depends(auth.current_user), conn=Depends(db)):
        return {"balance": ledger.balance(conn, user["id"]), "entries": ledger.entries(conn, user["id"])}

    # ----- worker protocol -----
    @app.post("/workers/register")
    def register(body: RegisterWorker, user=Depends(auth.current_user), conn=Depends(db)):
        token = auth.new_token("cw")
        # Prototype trust rule: machines registered by the platform admin are trusted (owned) nodes;
        # everyone else's are untrusted volunteers.
        trusted = 1 if user["is_admin"] else 0
        t = now()
        with tx(conn):
            cur = conn.execute(
                "INSERT INTO workers(owner_user_id, name, token_hash, trusted, caps, last_seen, created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                (user["id"], body.name, auth.hash_token(token), trusted, json.dumps(body.caps), t, t),
            )
            log_event(conn, "worker_registered", None, cur.lastrowid, body.name)
        return {"worker_id": cur.lastrowid, "token": token, "trusted": bool(trusted), "approved": bool(trusted)}

    @app.post("/worker/heartbeat")
    def heartbeat(body: Heartbeat, request: Request, w=Depends(auth.current_worker), conn=Depends(db)):
        state = worker_state(body.paused, body.low_memory, body.in_use)
        pilot._ready(request.app.state)
        pilot.record_online(conn, w["id"], now())   # one row per PC per online hour (aggregate stats only)
        if state != w["state"] and "low_memory" in (state, w["state"]) and "in_use" not in (state, w["state"]):
            log_event(conn, "low_memory" if state == "low_memory" else "memory_ok", None, w["id"],
                      (body.memory_note or "")[:200])
        with tx(conn):
            if body.caps is not None:
                conn.execute("UPDATE workers SET caps = ? WHERE id = ?", (json.dumps(body.caps), w["id"]))
            conn.execute("UPDATE workers SET state = ? WHERE id = ?", (state, w["id"]))
        held = leases.renew(conn, w["id"], now())
        return {"state": state, "jobs": held, "approved": scheduler.host_agreed(w), "said_no": scheduler.host_refused(w)}

    @app.post("/worker/lease")
    def lease(w=Depends(auth.current_worker), conn=Depends(db), wait: float = config.LONG_POLL_S,
              low_memory: bool = False, in_use: bool = False):
        """Long-poll: returns a job as soon as one fits this worker, or 204 after `wait` seconds.
        `low_memory` is measured by the worker right before asking, so it can't be handed a model job in
        the seconds between two heartbeats."""
        leases.drop_forgotten(conn, w["id"], now())
        want = worker_state(False, low_memory, in_use)
        if w["state"] in ("offline", *scheduler.WORKING_STATES) and w["state"] != want:
            with tx(conn):
                conn.execute("UPDATE workers SET state = ? WHERE id = ?", (want, w["id"]))
        deadline = time.monotonic() + min(wait, 60)
        while True:
            me = row(conn.execute("SELECT * FROM workers WHERE id = ?", (w["id"],)).fetchone())
            job = leases.try_grant(conn, me, now())
            if job:
                return pulls.link_for(job)
            if time.monotonic() >= deadline:
                return Response(status_code=204)
            time.sleep(0.5)

    @app.post("/worker/jobs/{job_id}/log")
    def job_log(job_id: int, body: LogLine, w=Depends(auth.current_worker), conn=Depends(db), st=Depends(storage)):
        _require_lease(conn, job_id, w["id"])
        st.append_log(job_id, f"[worker {w['id']}] {body.text[:bodylimit.MAX_LOG_TEXT]}")
        return {"ok": True}

    @app.post("/worker/jobs/{job_id}/complete")
    def job_complete(job_id: int, body: Result, request: Request, w=Depends(auth.current_worker), conn=Depends(db),
                     st=Depends(storage)):
        if not conn.execute("SELECT 1 FROM leases WHERE job_id = ? AND worker_id = ? AND status = 'active'",
                            (job_id, w["id"])).fetchone():
            raise HTTPException(409, "lease no longer held (expired or reassigned); result discarded")
        if bodylimit.too_deep(body.result):
            raise HTTPException(422, "the result is nested too deeply")
        request.app.state.streams.pop(job_id, None)  # final text now lives in the stored result
        st.save_result(job_id, body.result)  # store before marking succeeded, so readers never see a gap
        out = leases.complete(conn, w, job_id, body.result, now(), st)
        if out is None:
            raise HTTPException(409, "lease no longer held (expired or reassigned); result discarded")
        chats.settle(conn, st, request.app.state.streams, job_id=job_id)
        if body.result.get("ctx"):
            spec = row(conn.execute("SELECT type, spec FROM jobs WHERE id = ?", (job_id,)).fetchone())
            if spec["type"] == "chat":
                contexts.note(conn, w["id"], spec["spec"].get("model"), body.result["ctx"])
        return {"ok": True, "credit": out["credit"]}

    def _require_lease(conn, job_id: int, worker_id: int) -> None:
        """The worker must hold the job; its activity also counts as a sign of life (extends the lease)."""
        if not leases.touch(conn, job_id, worker_id, now()):
            raise HTTPException(409, "you do not hold this job")

    @app.put("/worker/jobs/{job_id}/checkpoint")
    async def put_checkpoint(job_id: int, request: Request, w=Depends(auth.current_worker)):
        conn, st = request.app.state.db.conn, request.app.state.storage
        _require_lease(conn, job_id, w["id"])
        data = await request.body()
        st.save_checkpoint(job_id, data)
        with tx(conn):
            log_event(conn, "checkpoint", job_id, w["id"], f"{len(data)} bytes")
        return {"ok": True, "bytes": len(data)}

    @app.get("/worker/jobs/{job_id}/checkpoint")
    def get_checkpoint(job_id: int, w=Depends(auth.current_worker), conn=Depends(db), st=Depends(storage)):
        _require_lease(conn, job_id, w["id"])
        data = st.load_checkpoint(job_id)
        if data is None:
            raise HTTPException(404, "no checkpoint yet")
        return Response(content=data, media_type="application/octet-stream")

    @app.post("/worker/jobs/{job_id}/stream")
    def job_stream(job_id: int, body: StreamChunk, request: Request, w=Depends(auth.current_worker), conn=Depends(db)):
        _require_lease(conn, job_id, w["id"])
        streams = request.app.state.streams
        buf = streams.get(job_id)
        run = leases.held(conn, job_id, w["id"])                  # goes up each time the job is handed out, whatever version the worker is
        if buf is None or buf["run"] != run:
            buf = streams[job_id] = {"run": run, "text": ""}
        buf["text"] += body.delta
        return {"ok": True}

    @app.post("/worker/jobs/{job_id}/release")
    def job_release(job_id: int, body: Failure, w=Depends(auth.current_worker), conn=Depends(db)):
        if not leases.release(conn, w, job_id, body.error, now(), body.code, body.memory_stop):
            raise HTTPException(409, "lease no longer held")
        return {"ok": True}

    @app.post("/worker/jobs/{job_id}/fail")
    def job_fail(job_id: int, body: Failure, w=Depends(auth.current_worker), conn=Depends(db), st=Depends(storage)):
        state = leases.fail(conn, w, job_id, body.error, now(), body.retryable)
        if state is None:
            raise HTTPException(409, "lease no longer held")
        st.append_log(job_id, f"[worker {w['id']}] ERROR {leases.for_asker(conn, w, job_id, body.error)}")
        return {"ok": True, "job_state": state}


app = create_app()
