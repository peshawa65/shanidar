"""Job leases: a worker holds a job only while it keeps renewing the lease (via heartbeat).
If a worker vanishes, its lease expires and the job goes back to the queue for another worker.
All functions take `t` (current time) so tests can control the clock."""
import json

from shanidar import config
from shanidar.coordinator import access, ledger, scheduler, shown, verify, waiting
from shanidar.coordinator.db import log_event, row, tx

IDLE_POLL_WINDOW_S = 3.0  # a worker that polled this recently and holds no lease counts as idle


def _for_worker(job: dict, its_owner_asked: bool, lease_id: int) -> dict:
    """What a PC gets to know about a job: what it needs to do it, and nothing about who asked. Every version of the worker uses only these; new fields of a
    job stay here until someone adds them on purpose. (`isolation`: what the sandbox must be.)"""
    need = {k: v for k, v in (job["requirements"] or {}).items() if k in ("isolation", "model")}
    return {"id": job["id"], "type": job["type"], "spec": job["spec"], "attempts": job["attempts"] + 1, "requirements": need, "owner_job": its_owner_asked, "lease_id": lease_id,
            "state": "leased"}


def try_grant(conn, me: dict, t: float) -> dict | None:
    """Worker `me` asks for work. Returns the job it now holds (with lease_id), or None."""
    with tx(conn):
        conn.execute("UPDATE workers SET last_poll = ?, last_seen = ? WHERE id = ?", (t, t, me["id"]))
        if me["state"] not in scheduler.WORKING_STATES:
            return None
        if conn.execute("SELECT 1 FROM leases WHERE worker_id = ? AND status = 'active'", (me["id"],)).fetchone():
            return None  # one job at a time per worker for now

        idle = [
            row(r) for r in conn.execute(
                "SELECT * FROM workers w WHERE state IN ('online', 'low_memory', 'in_use') AND id != ? AND last_poll >= ?"
                " AND NOT EXISTS (SELECT 1 FROM leases l WHERE l.worker_id = w.id AND l.status = 'active')",
                (me["id"], t - IDLE_POLL_WINDOW_S),
            )
        ]
        may: dict = {}
        online_others = None  # loaded only if a job this worker previously failed comes up
        for jr in conn.execute("SELECT * FROM jobs WHERE state = 'queued' ORDER BY queued_at, id LIMIT 100"):
            job = row(jr)
            if job["user_id"] not in may:
                may[job["user_id"]] = access.may_use_volunteers(conn, job["user_id"])
            job["may_use_volunteers"] = may[job["user_id"]]
            if not scheduler.should_take(job, me, idle, t - job["queued_at"], config.PREFER_WINDOW_S):
                continue
            if me["id"] in (job["requirements"] or {}).get("avoid_workers", []):
                if online_others is None:
                    online_others = [row(r) for r in conn.execute(
                        "SELECT * FROM workers WHERE state IN ('online', 'low_memory', 'in_use') AND id != ?", (me["id"],))]
                if scheduler.defer_to_others(job, me, online_others):
                    continue
            conn.execute(
                "UPDATE jobs SET state = 'leased', attempts = attempts + 1, worker_id = ?, waiting_reason = NULL WHERE id = ?",
                (me["id"], job["id"]),
            )
            cur = conn.execute(
                "INSERT INTO leases(job_id, worker_id, granted_at, expires_at) VALUES (?,?,?,?)",
                (job["id"], me["id"], t, t + config.LEASE_TTL_S),
            )
            log_event(conn, "leased", job["id"], me["id"], f"attempt {job['attempts'] + 1}")
            return _for_worker(job, scheduler.owners_job(job, me), cur.lastrowid)
    return None


def renew(conn, worker_id: int, t: float) -> list[int]:
    """Heartbeat: extend this worker's active leases. Returns job ids it still legitimately holds."""
    with tx(conn):
        conn.execute("UPDATE workers SET last_seen = ? WHERE id = ?", (t, worker_id))
        conn.execute(
            "UPDATE leases SET expires_at = ? WHERE worker_id = ? AND status = 'active'",
            (t + config.LEASE_TTL_S, worker_id),
        )
        return [r["job_id"] for r in conn.execute(
            "SELECT job_id FROM leases WHERE worker_id = ? AND status = 'active'", (worker_id,))]


FORGOTTEN_AFTER_S = 2      # a lease younger than this may belong to a request of this worker that is being answered right now


def drop_forgotten(conn, worker_id: int, t: float) -> None:
    """A worker does one job at a time, so when it asks for work it has none in hand. A lease it still holds then is from before it was
    restarted (or from an answer that never reached it). Its heartbeats would renew that lease for ever, and the PC would get no other
    job. So it ends now, like the lease of a PC that disappeared: the job is tried again, and the try counts."""
    with tx(conn):
        n = conn.execute("UPDATE leases SET expires_at = ? WHERE worker_id = ? AND status = 'active' AND granted_at < ?",
                         (t - 1, worker_id, t - FORGOTTEN_AFTER_S)).rowcount
    if n:
        expire(conn, t)


def touch(conn, job_id: int, worker_id: int, t: float) -> bool:
    """Job activity from the worker holding it (streamed tokens, log lines, progress, checkpoints) proves the
    worker is alive, so it extends that lease like a heartbeat would: a PC that is slow (low memory, a few
    tokens a second) but still producing output must not lose the job because a heartbeat came late.
    Returns False if the worker doesn't hold an active lease on the job."""
    cur = conn.execute(
        "UPDATE leases SET expires_at = MAX(expires_at, ?) WHERE job_id = ? AND worker_id = ? AND status = 'active'",
        (t + config.LEASE_TTL_S, job_id, worker_id))
    if cur.rowcount:
        conn.execute("UPDATE workers SET last_seen = ? WHERE id = ?", (t, worker_id))
    return cur.rowcount > 0


def _requeue_or_fail(conn, job_id: int, t: float, reason: str) -> str:
    j = conn.execute("SELECT attempts, max_attempts FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if j["attempts"] >= j["max_attempts"]:
        conn.execute(
            "UPDATE jobs SET state = 'failed', error = ?, finished_at = ? WHERE id = ?", (reason, t, job_id))
        log_event(conn, "failed", job_id, None, reason)
        return "failed"
    # keep the original queued_at so a retried job stays at the front of the queue
    conn.execute("UPDATE jobs SET state = 'queued', worker_id = NULL, waiting_reason = NULL WHERE id = ?", (job_id,))
    log_event(conn, "requeued", job_id, None, reason)
    return "queued"


def expire(conn, t: float) -> list[int]:
    """Background sweep: requeue jobs whose worker stopped renewing. Returns affected job ids."""
    with tx(conn):
        stale = conn.execute(
            "SELECT id, job_id, worker_id FROM leases WHERE status = 'active' AND expires_at < ?", (t,)
        ).fetchall()
        for lease in stale:
            conn.execute("UPDATE leases SET status = 'expired' WHERE id = ?", (lease["id"],))
            conn.execute(
                "UPDATE workers SET reliability = MAX(0, reliability * 0.8), state = 'offline' WHERE id = ?",
                (lease["worker_id"],),
            )
            log_event(conn, "lease_expired", lease["job_id"], lease["worker_id"])
            _requeue_or_fail(conn, lease["job_id"], t, "worker lease expired")
        # workers silent for a while are marked offline even without a lease
        conn.execute(
            "UPDATE workers SET state = 'offline' WHERE state IN ('online', 'low_memory', 'in_use') AND last_seen < ?",
            (t - 3 * config.LEASE_TTL_S,),
        )
    return [lease["job_id"] for lease in stale]


def _active_lease(conn, job_id: int, worker_id: int):
    return conn.execute(
        "SELECT id FROM leases WHERE job_id = ? AND worker_id = ? AND status = 'active'", (job_id, worker_id)
    ).fetchone()


def held(conn, job_id: int, worker_id: int) -> int | None:
    lease = _active_lease(conn, job_id, worker_id)
    return lease["id"] if lease else None


def for_asker(conn, worker: dict, job_id: int, error: str) -> str:
    """The error as the person who asked may read it: in full on their own PC, else without what is about the PC (shown.py)."""
    own = conn.execute("SELECT 1 FROM jobs WHERE id = ? AND user_id = ?", (job_id, worker["owner_user_id"])).fetchone()
    return error if own else shown.error(error)


def complete(conn, worker: dict, job_id: int, result: dict, t: float, storage=None) -> dict | None:
    """Accept a result only from the worker that currently holds the lease. A worker whose lease
    already expired (job handed to someone else) is rejected, so nobody is paid twice.
    Also triggers verification: volunteers' results may be queued for a trusted re-run, and a
    finished re-run settles the volunteer's held credit. `storage` must already hold the result."""
    with tx(conn):
        lease = _active_lease(conn, job_id, worker["id"])
        if lease is None:
            return None
        conn.execute("UPDATE leases SET status = 'completed' WHERE id = ?", (lease["id"],))
        conn.execute(
            "UPDATE jobs SET state = 'succeeded', finished_at = ?, error = NULL WHERE id = ?", (t, job_id))
        conn.execute(
            "UPDATE workers SET reliability = MIN(1, reliability + 0.02) WHERE id = ?", (worker["id"],))
        job = row(conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone())
        credit = ledger.reward(conn, job, worker, result)
        log_event(conn, "succeeded", job_id, worker["id"], f"credit {credit}")
        out = {"job": job, "credit": credit}
        if not worker["trusted"]:
            out["verification_job"] = verify.maybe_schedule(conn, job, worker)
        if job.get("verifies_job_id") and storage is not None:
            out["verification"] = verify.settle(conn, storage, job)
        return out


def _steps_aside(conn, job_id: int, worker_id: int) -> None:
    """The next try goes to another PC if one can do it (scheduler.defer_to_others), else back to this one."""
    req = json.loads(conn.execute("SELECT requirements FROM jobs WHERE id = ?", (job_id,)).fetchone()[0] or "{}")
    req["avoid_workers"] = sorted(set(req.get("avoid_workers", [])) | {worker_id})
    conn.execute("UPDATE jobs SET requirements = ? WHERE id = ?", (json.dumps(req), job_id))


def release(conn, worker: dict, job_id: int, reason: str, t: float, code: str | None = None, memory_stop: bool = False) -> bool:
    """Worker hands a job back voluntarily (owner needs the PC) after checkpointing.
    Not the job's fault and not the worker's: the attempt is not counted and reliability is unchanged.
    `memory_stop`: it had started, and the PC ran out of memory with it. That is counted on its own, or a job that needs more than any PC has
    would go round for ever."""
    with tx(conn):
        lease = _active_lease(conn, job_id, worker["id"])
        if lease is None:
            return False
        conn.execute("UPDATE leases SET status = 'released' WHERE id = ?", (lease["id"],))
        code = shown.OUT_OF_MEMORY if memory_stop else shown.reason(reason, code)
        conn.execute("UPDATE jobs SET state = 'queued', worker_id = NULL, attempts = MAX(0, attempts - 1), waiting_reason = ?, memory_stops = memory_stops + ?"
                     " WHERE id = ?", (code if code != shown.LEFT else None, int(memory_stop), job_id))
        log_event(conn, code if memory_stop else "released", job_id, worker["id"], reason[:200], code)
        if memory_stop:
            _steps_aside(conn, job_id, worker["id"])
            if conn.execute("SELECT memory_stops FROM jobs WHERE id = ?", (job_id,)).fetchone()[0] >= waiting.MAX_MEMORY_STOPS:
                conn.execute("UPDATE jobs SET state = 'failed', error = ?, error_code = ?, finished_at = ? WHERE id = ?",
                             (waiting.TOO_MUCH_MEMORY, code, t, job_id))
                log_event(conn, "failed", job_id, None, waiting.TOO_MUCH_MEMORY)
        return True


def fail(conn, worker: dict, job_id: int, error: str, t: float, retryable: bool = True) -> str | None:
    """Worker reports the job errored. Retry elsewhere until max_attempts, then mark failed."""
    with tx(conn):
        lease = _active_lease(conn, job_id, worker["id"])
        if lease is None:
            return None
        conn.execute("UPDATE leases SET status = 'released' WHERE id = ?", (lease["id"],))
        log_event(conn, "worker_error", job_id, worker["id"], error[:500])       # in full: the host and the PC's owner may read it
        error = for_asker(conn, worker, job_id, error)
        # Don't hand the retry back to the PC that just failed it: one broken machine must not burn
        # every attempt. The retry goes to a different PC (or waits for one).
        _steps_aside(conn, job_id, worker["id"])
        if not retryable:  # the job itself is wrong (e.g. model can't use tools): retrying elsewhere won't help
            conn.execute("UPDATE jobs SET state = 'failed', error = ?, finished_at = ? WHERE id = ?",
                         (error[:500], t, job_id))
            log_event(conn, "failed", job_id, worker["id"], "not retryable: " + error[:200])
            return "failed"
        return _requeue_or_fail(conn, job_id, t, error[:500])
