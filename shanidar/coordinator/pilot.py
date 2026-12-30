"""Pilot kit: invite codes that tag new accounts with a pilot name (a class, a lab), and honest aggregate numbers.

  POST /admin/invites    admin: N one-time sign-up codes for a pilot (shown once)
  GET  /admin/invites    admin: per pilot, how many codes were made / used (never the codes)
  GET  /admin/stats      admin: aggregate numbers for a time window, optionally one pilot

The stats are COUNTS ONLY: no message text, no prompts, no names, no per-person rows. Admin accounts (the
operator's own testing) are left out unless include_admin=true. Definitions are part of every answer.
"""
import json
import secrets
import time
from datetime import datetime, timezone
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from shanidar import config
from shanidar.coordinator import access, auth, logins, onboarding, scheduler
from shanidar.coordinator.db import log_event, now, row, tx

SCHEMA = """
CREATE TABLE IF NOT EXISTS pilot_invites (
    id INTEGER PRIMARY KEY,
    code_hash TEXT UNIQUE NOT NULL,
    pilot TEXT NOT NULL,
    note TEXT,
    created_by INTEGER NOT NULL REFERENCES users(id),
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    used_by INTEGER REFERENCES users(id),
    used_at REAL
);
-- one row per PC per clock hour in which it sent at least one heartbeat ("online-hours")
CREATE TABLE IF NOT EXISTS worker_hours (
    worker_id INTEGER NOT NULL,
    hour INTEGER NOT NULL,
    PRIMARY KEY (worker_id, hour)
);
"""
DEFINITIONS = {
    "active_users": "accounts that made at least one AI request, agent run or job in the window",
    "ai_requests": "chat requests answered or attempted in the window (agent runs' model calls included); "
                   "provider requests count from the gateway log",
    "where": "local = the user's own PC, community = other people's PCs, provider = the user's own key "
             "with an outside AI company",
    "online_hours": "clock hours in which a volunteer PC sent at least one heartbeat",
    "jobs_moved_after_pc_failure": "jobs that went back to the queue because the PC running them failed or "
                                   "disappeared, then ran elsewhere",
    "jobs_handed_back_by_owner": "jobs a PC's owner took back (paused) that were continued elsewhere",
    "scope": "admin accounts are left out unless include_admin=true; with a pilot, only accounts that signed up "
             "with that pilot's invites and PCs that joined with its join codes count",
}


def has_ai_sandbox(caps: dict) -> bool:
    """Can this PC answer other people's AI jobs: in the OS sandbox or the VM one (isolation_ai), or, for workers
    from before isolation_ai existed, through the Docker sandbox engine."""
    return caps.get("isolation_ai") in ("os-sandbox", "vm") or bool(caps.get("sandbox_engine"))


def init(conn) -> None:
    conn.executescript(SCHEMA)
    from shanidar.coordinator.db import add_column
    for table, col in (("users", "pilot"), ("join_codes", "pilot")):
        add_column(conn, table, col, "TEXT")
    add_column(conn, "pilot_invites", "mark", "TEXT")


def _ready(state) -> None:
    if not getattr(state, "pilot_ready", False):
        onboarding._ready(state)          # join_codes must exist before we add its column
        init(state.db.conn)
        state.pilot_ready = True


def record_online(conn, worker_id: int, t: float) -> None:
    """Called on each heartbeat: marks this clock hour as one the PC was online in (idempotent, tiny)."""
    conn.execute("INSERT OR IGNORE INTO worker_hours(worker_id, hour) VALUES (?, ?)", (worker_id, int(t // 3600)))


class Approve(BaseModel):
    approved: bool


class SetMark(BaseModel):
    mark: Literal["student", "researcher"] | None


def redeem(conn, code: str, user_id: int) -> str:
    """Use an invite for a new account (inside the sign-up transaction). Returns the pilot name."""
    r = conn.execute("SELECT * FROM pilot_invites WHERE code_hash = ?",
                     (auth.hash_token(onboarding.normalize(code)),)).fetchone()
    if r is None or r["used_by"] is not None or r["expires_at"] <= now():
        raise HTTPException(403, "this invite code is not valid (wrong, expired or already used)")
    conn.execute("UPDATE pilot_invites SET used_by = ?, used_at = ? WHERE id = ?", (user_id, now(), r["id"]))
    conn.execute("UPDATE users SET pilot = ? WHERE id = ?", (r["pilot"], user_id))
    if r["mark"]:
        host = conn.execute("SELECT name FROM users WHERE id = ?", (r["created_by"],)).fetchone()
        access.set_mark(conn, user_id, r["mark"], f"{host['name']} (through invite {r['id']})")
    return r["pilot"]


def invite_valid(conn, code: str) -> bool:
    r = conn.execute("SELECT used_by, expires_at FROM pilot_invites WHERE code_hash = ?",
                     (auth.hash_token(onboarding.normalize(code)),)).fetchone()
    return r is not None and r["used_by"] is None and r["expires_at"] > now()


class NewInvites(BaseModel):
    count: int = Field(ge=1, le=500)
    pilot: str = Field(min_length=1, max_length=60, pattern=r"^[\w .\-]+$")
    mark: Literal["student", "researcher"] | None = Field(None, description="the accounts made with these codes get this mark")
    note: str | None = Field(None, max_length=200)
    expires_in_days: float = Field(30, gt=0, le=365)


def parse_since(since: str | None, default_days: float = 30) -> float:
    if not since:
        return now() - default_days * 86400
    try:
        return float(since)
    except ValueError:
        pass
    try:
        d = datetime.fromisoformat(since)
    except ValueError:
        raise HTTPException(422, "since must be a date like 2026-12-01 (or a unix time)")
    return d.timestamp() if d.tzinfo else d.replace(tzinfo=None).timestamp()


def stats(conn, since: float, until: float, pilot: str | None = None, include_admin: bool = False) -> dict:
    """The aggregate numbers. Every value is a count, a share or a window boundary."""
    ucond, uargs = ["1=1"], []
    if not include_admin:
        ucond.append("is_admin = 0")
    if pilot:
        ucond.append("pilot = ?")
        uargs.append(pilot)
    users_sql = f"SELECT id FROM users WHERE {' AND '.join(ucond)}"
    one = lambda sql, *a: conn.execute(sql, a).fetchone()[0] or 0  # noqa: E731
    win = (since, until)

    accounts = one(f"SELECT COUNT(*) FROM ({users_sql})", *uargs)
    new_accounts = one(f"SELECT COUNT(*) FROM users WHERE id IN ({users_sql}) AND created_at >= ? AND created_at < ?",
                       *uargs, *win)
    has_agents = conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'agent_runs'").fetchone() is not None
    active_sql = (f"SELECT user_id FROM jobs WHERE user_id IN ({users_sql}) AND created_at >= ? AND created_at < ? "
                  f"UNION SELECT user_id FROM usage WHERE user_id IN ({users_sql}) AND created_at >= ? AND created_at < ?")
    active_args = [*uargs, *win, *uargs, *win]
    if has_agents:
        active_sql += f" UNION SELECT user_id FROM agent_runs WHERE user_id IN ({users_sql}) AND created_at >= ? AND created_at < ?"
        active_args += [*uargs, *win]
    active = one(f"SELECT COUNT(*) FROM ({active_sql})", *active_args)

    jobs_in = f"FROM jobs WHERE user_id IN ({users_sql}) AND created_at >= ? AND created_at < ?"
    chats = one(f"SELECT COUNT(*) {jobs_in} AND type = 'chat'", *uargs, *win)
    chats_ok = one(f"SELECT COUNT(*) {jobs_in} AND type = 'chat' AND state = 'succeeded'", *uargs, *win)
    embeds = one(f"SELECT COUNT(*) {jobs_in} AND type = 'embed'", *uargs, *win)
    local = one(f"SELECT COUNT(*) {jobs_in} AND type IN ('chat','embed') "
                f"AND json_extract(requirements, '$.owner_only') IS NOT NULL", *uargs, *win)
    community = chats + embeds - local
    provider = one(f"SELECT COUNT(*) FROM usage WHERE user_id IN ({users_sql}) AND created_at >= ? AND created_at < ? "
                   f"AND route = 'provider'", *uargs, *win)
    total_where = local + community + provider
    runs = runs_ok = 0
    if has_agents:
        runs = one(f"SELECT COUNT(*) FROM agent_runs WHERE user_id IN ({users_sql}) AND created_at >= ? AND created_at < ?",
                   *uargs, *win)
        runs_ok = one(f"SELECT COUNT(*) FROM agent_runs WHERE user_id IN ({users_sql}) AND created_at >= ? "
                      f"AND created_at < ? AND state = 'succeeded'", *uargs, *win)

    # volunteer PCs: untrusted; with a pilot, those that joined with its join codes or belong to its accounts
    wcond, wargs = "trusted = 0 AND state != 'left'", []
    if pilot:
        wcond += f" AND (join_code_id IN (SELECT id FROM join_codes WHERE pilot = ?) OR owner_user_id IN ({users_sql}))"
        wargs = [pilot, *uargs]
    vol = f"SELECT * FROM workers WHERE {wcond}"
    pcs = [dict(r) for r in conn.execute(vol, wargs)]
    ids = [p["id"] for p in pcs]
    marks = ",".join("?" * len(ids)) or "NULL"
    online_hours = one(f"SELECT COUNT(*) FROM worker_hours WHERE worker_id IN ({marks}) AND hour >= ? AND hour < ?",
                       *ids, int(since // 3600), int(until // 3600) + 1)
    with_sandbox = sum(1 for p in pcs if has_ai_sandbox(c := json.loads(p["caps"] or "{}")) and not c.get("only_my_jobs") and scheduler.host_agreed(p))
    waiting = sum(1 for p in pcs if not scheduler.host_agreed(p) and p["approved"] is None)
    only_owner = sum(1 for p in pcs if json.loads(p["caps"] or "{}").get("only_my_jobs"))

    moved_sql = f"SELECT DISTINCT job_id FROM events WHERE kind = ? AND job_id IN (SELECT id {jobs_in})"
    moved = [r[0] for r in conn.execute(moved_sql, ("requeued", *uargs, *win))]
    handed = [r[0] for r in conn.execute(moved_sql, ("released", *uargs, *win))]
    handed = list(set(handed) | {r[0] for r in conn.execute(moved_sql, ("out_of_memory", *uargs, *win))})

    def done(job_ids):
        if not job_ids:
            return 0
        return one(f"SELECT COUNT(*) FROM jobs WHERE state = 'succeeded' AND id IN ({','.join('?' * len(job_ids))})",
                   *job_ids)

    pct = lambda n: round(100 * n / total_where, 1) if total_where else None  # noqa: E731
    return {
        "window": {"since": datetime.fromtimestamp(since, timezone.utc).isoformat(timespec="seconds"),
                   "until": datetime.fromtimestamp(until, timezone.utc).isoformat(timespec="seconds"),
                   "days": round((until - since) / 86400, 1)},
        "pilot": pilot, "include_admin": include_admin,
        "people": {"accounts": accounts, "new_accounts": new_accounts, "active_users": active},
        "ai": {"ai_requests": chats + provider, "chats_answered": chats_ok, "embedding_requests": embeds,
               "agent_runs": runs, "agent_runs_succeeded": runs_ok,
               "where": {"local": local, "community": community, "provider": provider},
               "where_percent": {"local": pct(local), "community": pct(community), "provider": pct(provider)}},
        "volunteers": {"pcs": len(pcs), "pcs_joined": sum(1 for p in pcs if since <= p["created_at"] < until),
                       "pcs_online_now": sum(1 for p in pcs if p["state"] in ("online", "low_memory", "in_use")),
                       "pcs_with_ai_sandbox": with_sandbox, "pcs_only_for_their_owner": only_owner, "pcs_waiting_for_approval": waiting, "online_hours": online_hours},
        "reliability": {"jobs": one(f"SELECT COUNT(*) {jobs_in}", *uargs, *win),
                        "jobs_moved_after_pc_failure": len(moved), "of_which_succeeded": done(moved),
                        "jobs_handed_back_by_owner": len(handed), "of_which_succeeded_elsewhere": done(handed)},
        "definitions": DEFINITIONS,
    }


def register(app: FastAPI) -> None:
    def db(request: Request):
        _ready(request.app.state)
        return request.app.state.db.conn

    def admin(user=Depends(auth.current_user)):
        if not user["is_admin"]:
            raise HTTPException(403, "admin only")
        return user

    @app.post("/admin/invites")
    def make_invites(body: NewInvites, user=Depends(admin), conn=Depends(db)):
        t, codes = now(), []
        with tx(conn):
            for _ in range(body.count):
                code = onboarding.new_code()
                conn.execute("INSERT INTO pilot_invites(code_hash, pilot, note, created_by, created_at, expires_at, mark)"
                             " VALUES (?,?,?,?,?,?,?)", (auth.hash_token(code), body.pilot.strip(), body.note, user["id"],
                                                         t, t + body.expires_in_days * 86400, body.mark))
                codes.append(code)
            log_event(conn, "invites_created", None, None, f"{body.count} for pilot '{body.pilot.strip()}', "
                      f"mark: {body.mark or 'none'}, by {user['name']}")
        return {"pilot": body.pilot.strip(), "mark": body.mark, "codes": codes, "expires_at": t + body.expires_in_days * 86400,
                "shown_once": True}

    @app.get("/admin/invites")
    def list_invites(user=Depends(admin), conn=Depends(db)):
        t = now()
        return [dict(r) for r in conn.execute(
            "SELECT pilot, COUNT(*) AS made, COUNT(used_by) AS used, "
            "SUM(CASE WHEN used_by IS NULL AND expires_at > ? THEN 1 ELSE 0 END) AS open "
            "FROM pilot_invites GROUP BY pilot ORDER BY MAX(created_at) DESC", (t,))]

    @app.get("/admin/users")
    def users(user=Depends(admin), conn=Depends(db)):
        """Every account and its mark. `rule`: who may use volunteers' computers now (null: everyone)."""
        return {"rule": sorted(config.VOLUNTEERS_FOR) if config.VOLUNTEERS_FOR is not None else None, "users": [{**dict(r), "can_reset": not r["is_admin"]} for r in conn.execute(
            "SELECT id, name, mark, pilot, is_admin, created_at, (SELECT COUNT(*) FROM workers w WHERE w.owner_user_id = u.id "
            "AND w.state != 'left') AS pcs FROM users u ORDER BY id")]}

    @app.post("/admin/users/{user_id}/mark")
    def mark(user_id: int, body: SetMark, user=Depends(admin), conn=Depends(db)):
        with tx(conn):
            if conn.execute("SELECT 1 FROM users WHERE id = ?", (user_id,)).fetchone() is None:
                raise HTTPException(404, "no such account")
            access.set_mark(conn, user_id, body.mark, user["name"])
        return dict(conn.execute("SELECT id, name, mark FROM users WHERE id = ?", (user_id,)).fetchone())

    @app.post("/admin/users/{user_id}/reset-link")
    def reset_link(user_id: int, user=Depends(admin), conn=Depends(db)):
        """For someone who forgot the password. It is shown once; the host passes it on."""
        u = row(conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())
        if u is None:
            raise HTTPException(404, "no such account")
        if u["is_admin"]:
            raise HTTPException(403, "a host's password can only be reset on the server's own PC: shanidar reset-password")
        return logins.make_link(conn, u, user, now())

    @app.get("/admin/pcs")
    def pcs(user=Depends(admin), conn=Depends(db)):
        """Every PC in the group, whose it is, and how the host agreed that it works for others (null: it doesn't). `said_no`: the host
        answered no, so it isn't waiting for an answer."""
        out = []
        for r in conn.execute("SELECT w.*, u.name AS owner FROM workers w JOIN users u ON u.id = w.owner_user_id "
                              "WHERE w.state != 'left' ORDER BY w.id"):
            w = row(r)
            how = ("your own trusted PC" if w["trusted"] else "approved by the host" if w["approved"] else
                   "joined with a join code" if w["approved"] is None and w["join_code_id"] else None)
            out.append({"id": w["id"], "name": w["name"], "owner": w["owner"], "state": w["state"], "approved": how is not None, "how": how,
                        "said_no": scheduler.host_refused(w),
                        "only_my_jobs": bool((w["caps"] or {}).get("only_my_jobs"))})
        return out

    @app.post("/admin/pcs/{worker_id}/approve")
    def approve(worker_id: int, body: Approve, user=Depends(admin), conn=Depends(db)):
        w = row(conn.execute("SELECT * FROM workers WHERE id = ? AND state != 'left'", (worker_id,)).fetchone())
        if w is None:
            raise HTTPException(404, "no such PC")
        if w["trusted"]:
            raise HTTPException(409, "that is one of the host's own trusted PCs. To keep it for yourself, set only_my_jobs in its limits.json")
        access.set_approved(conn, w, body.approved, user["name"])
        return {"id": worker_id, "name": w["name"], "approved": body.approved}

    @app.get("/admin/marks/history")
    def mark_history(user=Depends(admin), conn=Depends(db), limit: int = 100):
        return [dict(r) for r in conn.execute("SELECT at, kind, detail FROM events WHERE kind IN ('mark_set', 'invites_created', 'pc_approval', 'reset_link', 'password_reset') "
                                              "ORDER BY id DESC LIMIT ?", (min(max(limit, 1), 1000),))]

    @app.get("/admin/stats")
    def get_stats(since: str | None = None, pilot: str | None = None, include_admin: bool = False,
                  user=Depends(admin), conn=Depends(db)):
        return stats(conn, parse_since(since), now(), pilot or None, include_admin)
