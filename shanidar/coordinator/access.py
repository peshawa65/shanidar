"""Who may use volunteers' computers (user decision 2026-12-22): for now, only accounts the host marked as student or
researcher. Everyone keeps their own PC, their own API keys and the group's trusted computers.

The mark is the host's word, not proof. The rule is enforced in scheduler.feasible, which every job of every kind passes
before a PC gets it; what is here only answers "may this account" and explains a refusal early.
SHANIDAR_VOLUNTEERS_FOR=everyone switches it off.
"""
from fastapi import HTTPException

from shanidar import config
from shanidar.coordinator import scheduler
from shanidar.coordinator.db import log_event, now, row, tx

MARKS = ("student", "researcher")
REFUSAL = ("For now, other volunteers' computers only work for students and researchers, and your account isn't marked as one; your "
           "own PC, your own API keys and the group's trusted computers still work for you.")


def may_use_volunteers(conn, user_id: int | None) -> bool:
    if config.VOLUNTEERS_FOR is None:                # the rule is off
        return True
    r = conn.execute("SELECT mark FROM users WHERE id = ?", (user_id,)).fetchone()
    return r is not None and r["mark"] in config.VOLUNTEERS_FOR


def set_mark(conn, user_id: int, mark: str | None, by: str) -> None:
    """Inside a transaction. The event is the record of who set which mark, and when."""
    u = conn.execute("SELECT name, mark FROM users WHERE id = ?", (user_id,)).fetchone()
    if u["mark"] == mark:
        return
    conn.execute("UPDATE users SET mark = ? WHERE id = ?", (mark, user_id))
    log_event(conn, "mark_set", None, None, f"account {user_id} ({u['name']}): {u['mark'] or 'none'} -> {mark or 'none'}, by {by}")


def set_approved(conn, worker: dict, yes: bool, by: str) -> None:
    """The host lets a PC work for other people, or takes that back. Other people's jobs that run on it now go back to the queue."""
    from shanidar.coordinator import leases          # leases uses this module
    with tx(conn):
        before = scheduler.host_agreed(worker)
        if before != yes or (not yes and worker["approved"] is None):            # a "no" to a PC that waits is an answer too
            conn.execute("UPDATE workers SET approved = ? WHERE id = ?", (int(yes), worker["id"]))
            log_event(conn, "pc_approval", None, worker["id"], f"PC {worker['id']} ({worker['name']}): "
                      f"{'approved' if yes else 'no longer approved' if before else 'not approved'}, by {by}")
        held = [] if yes else [row(r) for r in conn.execute(
            "SELECT j.* FROM jobs j JOIN leases l ON l.job_id = j.id WHERE l.worker_id = ? AND l.status = 'active'", (worker["id"],))]
    for j in held:
        if not scheduler.owners_job(j, worker):
            leases.release(conn, worker, j["id"], "the host no longer approves this PC", now(), "pc_left")


def refuse_if_only_volunteers(conn, user: dict, job: dict) -> None:
    """If the only computers that could take this job now are volunteers' and this account may not use them: say so at once,
    instead of letting it wait in the queue. (No computer at all: it queues, as always.)"""
    if may_use_volunteers(conn, user["id"]):
        return
    marks = ",".join("?" * len(scheduler.WORKING_STATES))
    pcs = [row(r) for r in conn.execute(f"SELECT * FROM workers WHERE state IN ({marks})", scheduler.WORKING_STATES)]
    if any(scheduler.feasible({**job, "may_use_volunteers": True}, w)[0] for w in pcs) \
            and not any(scheduler.feasible({**job, "may_use_volunteers": False}, w)[0] for w in pcs):
        raise HTTPException(403, REFUSAL)
