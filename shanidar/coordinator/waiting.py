"""Why a job waits after a PC handed it back, and whether it can go on: for whoever asked, without saying anything about anyone's PC."""
import time

from shanidar.coordinator import access, scheduler, shown
from shanidar.coordinator.db import row

MAX_MEMORY_STOPS = 3            # after so many PCs (or tries) ran out of memory, the job fails instead of travelling on
TOO_MUCH_MEMORY = "the computers that tried this ran out of memory. A smaller model needs less"
NO_CARD = "no_gpu_pc"           # it needs a graphics card, and no computer that is on offers one for it
OWN_CARD = "allow_gpu_on_your_pc"                # the same, but a PC of the person who asked could do it if they allowed it there
WAITING = ("waiting_reason", "can_run_now", "on_your_pc")


def _last_runs(conn, jobs: list[dict]) -> dict:
    """job id -> the PC that had it last, and whose it is."""
    ids = [j["id"] for j in jobs]
    out = {}
    for i in range(0, len(ids), 500):
        part = ids[i:i + 500]
        out |= {r["job_id"]: r for r in conn.execute(
            "SELECT l.job_id, l.worker_id, w.owner_user_id FROM leases l JOIN workers w ON w.id = l.worker_id WHERE l.id IN"
            f" (SELECT MAX(id) FROM leases WHERE job_id IN ({','.join('?' * len(part))}) GROUP BY job_id)", part)}
    return out


def _can_run_now(conn, job: dict, but_not: int | None) -> bool:
    """Is a PC online that may and can do it, also if it is busy at the moment? The one that just handed it back doesn't count."""
    job = {**job, "may_use_volunteers": access.may_use_volunteers(conn, job["user_id"])}
    marks = ",".join("?" * len(scheduler.WORKING_STATES))
    return any(r["id"] != but_not and scheduler.feasible(job, row(r))[0]
               for r in conn.execute(f"SELECT * FROM workers WHERE state IN ({marks})", scheduler.WORKING_STATES))


def _own_card_is_off(conn, user_id: int) -> bool:
    marks = ",".join("?" * len(scheduler.WORKING_STATES))
    return any(c.get("docker_gpu_own") and c.get("gpu_for_programs") is not True for c in (row(r)["caps"] or {} for r in conn.execute(
        f"SELECT * FROM workers WHERE owner_user_id = ? AND trusted = 0 AND state IN ({marks})", (user_id, *scheduler.WORKING_STATES))))


def add(conn, jobs: list[dict], storage=None) -> list[dict]:
    """Adds the fields to rows of the jobs table (with spec and requirements already read)."""
    last = _last_runs(conn, jobs)
    for j in jobs:
        ran = last.get(j["id"])
        j["on_your_pc"] = ran["owner_user_id"] == j["user_id"] if ran else None
        if j["state"] != "queued":
            j["waiting_reason"] = None
        j["can_run_now"] = _can_run_now(conn, j, ran["worker_id"] if ran else None) if j.get("waiting_reason") else None
        if j["state"] == "queued" and not j.get("waiting_reason") and j["type"] == "batch" and (j["requirements"] or {}).get("needs_gpu") \
                and not _can_run_now(conn, j, None):
            j["waiting_reason"], j["can_run_now"] = OWN_CARD if _own_card_is_off(conn, j["user_id"]) else NO_CARD, False
        if storage is not None:
            j["has_checkpoint"] = storage.has_checkpoint(j["id"])
    return jobs


def short(job: dict) -> dict:
    return {k: job[k] for k in WAITING}


def of_pc(conn, worker_id: int) -> dict:
    """For the PC's owner and the host: how often a model was closed there because memory ran out."""
    t = time.time()
    n = conn.execute("SELECT COUNT(*) FROM events WHERE worker_id = ? AND kind = ? AND at > ?", (worker_id, shown.OUT_OF_MEMORY, t - 86400)).fetchone()[0]
    r = conn.execute("SELECT e.at, json_extract(j.requirements, '$.model') AS model FROM events e LEFT JOIN jobs j ON j.id = e.job_id"
                     " WHERE e.worker_id = ? AND e.kind = ? ORDER BY e.id DESC LIMIT 1", (worker_id, shown.OUT_OF_MEMORY)).fetchone()
    return {"memory_stops_24h": n, "last_memory_stop_at": r["at"] if r else None, "last_memory_stop_model": r["model"] if r else None}
