"""Volunteer onboarding: admin-made join codes, joining a PC with one, and leaving.

  POST   /admin/join-codes        admin: make a code (single- or N-use, with expiry). The code is shown ONCE.
  GET    /admin/join-codes        admin: list codes (never the code itself) and what joined with each
  DELETE /admin/join-codes/{id}   admin: revoke a code
  POST   /workers/join            exchange a code for a worker token (no account needed; one is made)
  POST   /worker/leave            a worker deregisters itself: its token stops working, its jobs go back
  GET    /install/worker.ps1|worker.sh|guide.md|shanidar.zip   public: installers, guide, and the code installed

Volunteer PCs always join UNTRUSTED: they never get private jobs, and their results are spot-checked.
"""
import io
import json
import secrets
import time
import zipfile
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field

from shanidar.coordinator import auth, leases
from shanidar.coordinator.db import log_event, now, row, tx

SCHEMA = """
CREATE TABLE IF NOT EXISTS join_codes (
    id INTEGER PRIMARY KEY,
    code_hash TEXT UNIQUE NOT NULL,
    created_by INTEGER NOT NULL REFERENCES users(id),
    note TEXT,
    max_uses INTEGER NOT NULL,
    uses INTEGER NOT NULL DEFAULT 0,
    expires_at REAL NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
"""
# 12 characters from an alphabet without look-alikes (no 0/O, 1/I/L): ~59 bits, typed as xxxx-xxxx-xxxx
ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"
BAD_CODE = "this join code is not valid (wrong, expired, revoked or already used); ask for a new one"


def new_code() -> str:
    raw = "".join(secrets.choice(ALPHABET) for _ in range(12))
    return f"{raw[:4]}-{raw[4:8]}-{raw[8:]}"


def normalize(code: str) -> str:
    """People retype codes: ignore case, spaces and dashes."""
    c = "".join(ch for ch in code.upper() if ch.isalnum())
    return f"{c[:4]}-{c[4:8]}-{c[8:]}" if len(c) == 12 else c


def init(conn) -> None:
    conn.executescript(SCHEMA)
    from shanidar.coordinator.db import add_column
    add_column(conn, "workers", "join_code_id", "INTEGER REFERENCES join_codes(id)")
    add_column(conn, "join_codes", "pilot", "TEXT")      # counts PCs per pilot (aggregate stats)
    add_column(conn, "users", "pilot", "TEXT")


def code_status(c: dict, t: float) -> str:
    if c["revoked"]:
        return "revoked"
    if c["uses"] >= c["max_uses"]:
        return "used"
    if c["expires_at"] <= t:
        return "expired"
    return "active"


class NewJoinCode(BaseModel):
    uses: int = Field(1, ge=1, le=1000, description="how many PCs may join with it")
    expires_in_hours: float = Field(72, gt=0, le=24 * 90)
    note: str | None = Field(None, max_length=200, description="who it is for, e.g. 'Lab PCs, room 3'")
    pilot: str | None = Field(None, max_length=60, pattern=r"^[\w .\-]+$", description="count these PCs in a pilot")


class Join(BaseModel):
    code: str = Field(min_length=4, max_length=40)
    name: str = Field(min_length=1, max_length=64, description="a name for this PC")
    caps: dict = Field(default_factory=dict)


def _unique_user_name(conn, base: str) -> str:
    base = "".join(ch for ch in base if ch.isalnum() or ch in "-_.")[:40] or "volunteer"
    name, n = base, 1
    while conn.execute("SELECT 1 FROM users WHERE name = ?", (name,)).fetchone():
        n += 1
        name = f"{base}-{n}"
    return name


def _ready(state) -> None:
    """Create the table on first use (app.state.db only exists once the app's lifespan has started)."""
    if not getattr(state, "onboarding_ready", False):
        init(state.db.conn)
        state.onboarding_ready = True


REPO = Path(__file__).resolve().parents[2]
INSTALLERS = {"worker.ps1": "scripts/install-worker.ps1", "worker.sh": "scripts/install-worker.sh",
              "guide.md": "docs/join-as-volunteer.md"}
_PACKAGE_ZIP: dict = {}


# ALLOWLIST of what the public package may contain: Python source, and the web UI's own file types under
# coordinator/static. Anything else dropped into shanidar/ (a .env, an editor swap file, a local note) is
# never published.
STATIC_UI_SUFFIXES = (".html", ".css", ".js", ".svg", ".png", ".ico", ".woff2")


def publishable(p: Path) -> bool:
    if not p.is_file() or "__pycache__" in p.parts or p.name.startswith("."):
        return False
    rel = p.relative_to(REPO / "shanidar")
    if p.suffix == ".py":
        return True
    if rel.parts[:2] != ("coordinator", "static"):
        return False
    return p.suffix.lower() in STATIC_UI_SUFFIXES or (rel.parts[2] == "fonts" and p.name.startswith("OFL-"))     # their licences go with them


def package_zip() -> bytes:
    """This coordinator's own Shanidar code as an installable source archive, so volunteers install exactly
    the version the coordinator runs, from the coordinator, with no other download source. Only the Python
    package and pyproject.toml are included (never data/, keys, tests or git history). Cached per code mtime."""
    files = [REPO / "pyproject.toml"] + sorted(p for p in (REPO / "shanidar").rglob("*") if publishable(p))
    stamp = max(p.stat().st_mtime for p in files)
    if _PACKAGE_ZIP.get("stamp") != stamp:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                z.write(p, f"shanidar-src/{p.relative_to(REPO).as_posix()}")  # one top folder, as pip expects
        _PACKAGE_ZIP.update(stamp=stamp, data=buf.getvalue())
    return _PACKAGE_ZIP["data"]


def register(app: FastAPI) -> None:
    @app.get("/install/{name}")
    def installer(name: str):
        """Public download of the volunteer installers and the package they install (no secrets inside)."""
        if name == "shanidar.zip":
            return Response(package_zip(), media_type="application/zip",
                            headers={"Content-Disposition": 'attachment; filename="shanidar.zip"'})
        script = INSTALLERS.get(name)
        if script is None or not (REPO / script).exists():
            raise HTTPException(404, "no such installer")
        return PlainTextResponse((REPO / script).read_text(encoding="utf-8"))

    def db(request: Request):
        _ready(request.app.state)
        return request.app.state.db.conn

    def admin(user=Depends(auth.current_user)):
        if not user["is_admin"]:
            raise HTTPException(403, "admin only")
        return user

    @app.post("/admin/join-codes")
    def create_code(body: NewJoinCode, user=Depends(admin), conn=Depends(db)):
        code, t = new_code(), now()
        with tx(conn):
            cur = conn.execute(
                "INSERT INTO join_codes(code_hash, created_by, note, max_uses, expires_at, created_at, pilot)"
                " VALUES (?,?,?,?,?,?,?)",
                (auth.hash_token(code), user["id"], body.note, body.uses, t + body.expires_in_hours * 3600, t,
                 body.pilot))
            log_event(conn, "join_code_created", None, None, f"code {cur.lastrowid}: {body.uses} use(s)")
        return {"id": cur.lastrowid, "code": code, "uses": body.uses, "expires_at": t + body.expires_in_hours * 3600,
                "note": body.note, "pilot": body.pilot, "shown_once": True}

    @app.get("/admin/join-codes")
    def list_codes(user=Depends(admin), conn=Depends(db)):
        t, out = now(), []
        for r in conn.execute("SELECT * FROM join_codes ORDER BY id DESC"):
            c = dict(r)
            c.pop("code_hash")
            c["status"] = code_status(c, t)
            c["workers"] = [dict(w) for w in conn.execute(
                "SELECT id, name, state, created_at FROM workers WHERE join_code_id = ? ORDER BY id", (c["id"],))]
            out.append(c)
        return out

    @app.delete("/admin/join-codes/{code_id}")
    def revoke_code(code_id: int, user=Depends(admin), conn=Depends(db)):
        with tx(conn):
            if not conn.execute("UPDATE join_codes SET revoked = 1 WHERE id = ?", (code_id,)).rowcount:
                raise HTTPException(404, "no such join code")
            log_event(conn, "join_code_revoked", None, None, f"code {code_id}")
        return {"id": code_id, "status": "revoked"}

    @app.post("/workers/join")
    def join(body: Join, request: Request, conn=Depends(db), authorization: str | None = Header(None)):
        """Join a PC with a code. Without an account (no Authorization), one is made and its API key returned
        once, so the volunteer can use Shanidar too (e.g. their own PC's models for free). With a valid API
        key, the PC is added to that account."""
        owner = None
        if authorization:
            owner = auth.current_user(request, authorization, None)
        token, t = auth.new_token("cw"), now()
        api_key = None
        with tx(conn):   # BEGIN IMMEDIATE: two PCs can't both take the last use of a code
            c = conn.execute("SELECT * FROM join_codes WHERE code_hash = ?",
                             (auth.hash_token(normalize(body.code)),)).fetchone()
            if c is None or code_status(dict(c), t) != "active":
                time.sleep(0.2)  # slow down guessing a little
                raise HTTPException(403, BAD_CODE)
            conn.execute("UPDATE join_codes SET uses = uses + 1 WHERE id = ?", (c["id"],))
            if owner is None:
                name = _unique_user_name(conn, body.name)
                api_key = auth.new_token("sk")
                cur = conn.execute("INSERT INTO users(name, api_key_hash, is_admin, created_at, pilot) VALUES (?,?,0,?,?)",
                                   (name, auth.hash_token(api_key), t, c["pilot"]))  # a pilot's volunteers count in it
                owner = {"id": cur.lastrowid, "name": name}
            cur = conn.execute(
                "INSERT INTO workers(owner_user_id, name, token_hash, trusted, caps, last_seen, created_at, join_code_id)"
                " VALUES (?,?,?,0,?,?,?,?)",   # volunteers are never trusted on joining
                (owner["id"], body.name, auth.hash_token(token), json.dumps(body.caps), t, t, c["id"]))
            log_event(conn, "worker_joined", None, cur.lastrowid, f"{body.name} via join code {c['id']}")
        out = {"worker_id": cur.lastrowid, "token": token, "trusted": False, "user": owner["name"]}
        if api_key:
            out["api_key"] = api_key
        return out

    @app.post("/worker/leave")
    def leave(w=Depends(auth.current_worker), conn=Depends(db)):
        """The PC leaves: jobs it holds go back to the queue (not counted against them), its token stops
        working, and it is shown as 'left'. Its owner's account and earned credits are kept."""
        t = now()
        held = [r["job_id"] for r in conn.execute(
            "SELECT job_id FROM leases WHERE worker_id = ? AND status = 'active'", (w["id"],))]
        for jid in held:
            leases.release(conn, w, jid, "the PC left Shanidar", t, "pc_left")
        with tx(conn):
            conn.execute("UPDATE workers SET state = 'left', token_hash = ? WHERE id = ?",
                         (f"left:{w['id']}:{secrets.token_hex(16)}", w["id"]))  # old token no longer matches
            log_event(conn, "worker_left", None, w["id"], w["name"])
        return {"worker_id": w["id"], "state": "left", "released_jobs": held}
