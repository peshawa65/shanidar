"""Job creation and live following, shared by the jobs API and the model gateway."""
import asyncio
import json

from contextvars import ContextVar

from fastapi import HTTPException

from shanidar import config
from shanidar.coordinator import access, shown, waiting
from shanidar.coordinator.db import log_event, now, row, tx


def batch_requirements(spec: dict) -> dict:
    """Placement needs derived from a batch spec, so they can't disagree with what will actually run."""
    return {"image": spec["image"], "min_cpus": spec.get("cpus", 2),
            "min_ram_gb": spec.get("memory_mb", 1024) / 1024, "needs_gpu": bool(spec.get("gpu"))}


# Called with the number of every job made in this context. An agent run notes its own jobs this way, whoever makes them for it (the
# gateway, a plugin, Knowledge), so that deleting the run can clear exactly those.
on_created: ContextVar = ContextVar("on_created", default=None)


def create_job(conn, user: dict, type_: str, spec: dict, requirements: dict, classification: str,
               name: str | None = None) -> dict:
    access.refuse_if_only_volunteers(conn, user, {"type": type_, "spec": spec, "requirements": requirements,
                                                  "classification": classification, "user_id": user["id"]})
    t = now()
    with tx(conn):
        cur = conn.execute(
            "INSERT INTO jobs(user_id, type, spec, requirements, classification, max_attempts, created_at, queued_at,"
            " name) VALUES (?,?,?,?,?,?,?,?,?)",
            (user["id"], type_, json.dumps(spec), json.dumps(requirements), classification,
             config.MAX_ATTEMPTS, t, t, name),
        )
        log_event(conn, "submitted", cur.lastrowid, None, f"by {user['name']}")
        if note := on_created.get():
            note(cur.lastrowid)
    return row(conn.execute("SELECT * FROM jobs WHERE id = ?", (cur.lastrowid,)).fetchone())


def clear_content(conn, storage, job_id: int, keep_turn: bool = False) -> None:
    """Remove what was in an ended job: its input, result, log, checkpoint and messages. The bare row stays (type, model, times, PC),
    because credits and usage refer to it. `keep_turn`: its text lives on in a saved chat, and with it the mark "shared for training"."""
    with tx(conn):
        j = row(conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())
        spec = {"cleared": True, **({"model": j["spec"]["model"]} if (j["spec"] or {}).get("model") else {})}
        conn.execute("UPDATE jobs SET spec = ?, error = CASE WHEN error IS NULL THEN NULL ELSE 'removed' END WHERE id = ?", (json.dumps(spec), job_id))
        conn.execute("UPDATE events SET detail = NULL WHERE job_id = ? AND kind != 'submitted'", (job_id,))
        if not keep_turn:
            conn.execute("DELETE FROM chat_turns WHERE job_id = ?", (job_id,))    # and with it the mark "shared for training"
        storage.clear_job(job_id)


def job_view(conn, storage, job_id: int, with_detail: bool = False, reader: dict | None = None) -> dict:
    """`reader` is who gets to see it. Without one, texts about someone's PC are left out (shown.py)."""
    job = row(conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())
    if job is None:
        raise HTTPException(404, "job not found")
    if with_detail:
        waiting.add(conn, [job], storage)
        job["result"] = storage.load_result(job_id)
        job["log"] = storage.read_log(job_id)
        host, me = bool(reader and reader["is_admin"]), reader["id"] if reader else None
        job["events"] = [shown.event(dict(r), host or (me is not None and r["owner_user_id"] == me)) for r in conn.execute(
            "SELECT e.kind, e.worker_id, e.detail, e.code, e.at, w.owner_user_id FROM events e LEFT JOIN workers w ON w.id = e.worker_id"
            " WHERE e.job_id = ? ORDER BY e.id", (job_id,))]
    return job


async def follow(state, job_id: int, is_disconnected, reader: dict | None = None, tell_waiting: bool = False):
    """Yield ("status", {...}) | ("reset", {}) | ("delta", text) | ("done", job) until the job finishes.
    With `tell_waiting` also ("waiting", {...}): why it waits after a PC handed it back, each time something in it changes.
    'reset' means the answer starts again from the beginning: on another PC, or on the same one after it had handed the job back."""
    conn, st = state.db.conn, state.storage
    sent, run, last_status, streamed, told = 0, None, None, "", None
    while not await is_disconnected():
        j = job_view(conn, st, job_id)
        status = (j["state"], j["worker_id"], j["attempts"])
        if status != last_status:
            last_status = status
            yield "status", {"state": j["state"], "worker_id": j["worker_id"], "attempts": j["attempts"]}
        if tell_waiting and (j["waiting_reason"] or told):
            now_ = waiting.short(waiting.add(conn, [j])[0])
            if now_ != told:
                yield "waiting", now_
            told = now_ if now_["waiting_reason"] else None
        buf = state.streams.get(job_id)
        if buf:
            if buf["run"] != run:
                if run is not None:
                    yield "reset", {}
                run, sent, streamed = buf["run"], 0, ""
            if len(buf["text"]) > sent:
                yield "delta", buf["text"][sent:]
                streamed += buf["text"][sent:]
                sent = len(buf["text"])
        if j["state"] in ("succeeded", "failed", "cancelled"):
            final = job_view(conn, st, job_id, with_detail=True, reader=reader)
            # the live buffer is dropped on completion; deliver whatever text wasn't streamed yet
            full = ((final.get("result") or {}).get("message") or {}).get("content")
            last = conn.execute("SELECT MAX(id) FROM leases WHERE job_id = ?", (job_id,)).fetchone()[0]
            if isinstance(full, str) and run is not None and run != last:      # by another run, too quick to be seen above: maybe shorter than the old half
                yield "reset", {}
                streamed = ""
            if isinstance(full, str) and len(full) > len(streamed):
                if not full.startswith(streamed):
                    yield "reset", {}
                    streamed = ""
                yield "delta", full[len(streamed):]
            yield "done", final
            return
        await asyncio.sleep(0.1)
