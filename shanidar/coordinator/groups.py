"""Split jobs ("groups"): one piece of work divided into many small pieces that any number of PCs
work through in parallel, then combined.

How the work is divided:
  * A group is a parent row (type 'group', never leased) plus child batch jobs, one per parameter set.
  * Workers pull pieces exactly like ordinary jobs, so a faster PC simply finishes and pulls again
    sooner: small pieces = automatic load balancing across Windows, Linux and Mac machines.
  * Stragglers: once nothing is left in the queue, a piece running much longer than the typical piece
    gets a *backup copy* (starting from its latest checkpoint) on a different PC. Whichever finishes
    first wins; the other is cancelled. Only the winner is credited.
  * When every piece is resolved the coordinator combines results with a built-in reducer (no user
    code runs on the coordinator): collect | best_max:<field> | best_min:<field>.
"""
import itertools
import json
import statistics

from shanidar import config
from shanidar.coordinator import access, jobs, waiting
from shanidar.coordinator.db import TERMINAL, log_event, now, row, tx

MAX_PIECES = 200
MIN_STRAGGLER_S = 20.0      # never back up a piece that has run less than this
STRAGGLER_FACTOR = 2.0      # ... or less than 2x the median piece duration


def expand(grid: dict | None, params: list[dict] | None) -> list[dict]:
    """grid {"--lr": [0.01, 0.02], "--hidden": [32, 64]} -> 4 parameter sets; or an explicit list."""
    if params:
        out = [dict(p) for p in params]
    elif grid:
        keys = list(grid)
        out = [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]
    else:
        raise ValueError("give either grid or params")
    if not out:
        raise ValueError("no parameter sets")
    if len(out) > MAX_PIECES:
        raise ValueError(f"at most {MAX_PIECES} pieces per group (got {len(out)})")
    for p in out:
        for k, v in p.items():
            if not (isinstance(k, str) and k.startswith("--") and isinstance(v, (int, float, str))):
                raise ValueError("params must look like {\"--flag\": value}")
    return out


def check_reducer(reduce: str) -> None:
    if reduce == "collect":
        return
    kind, _, field = reduce.partition(":")
    if kind not in ("best_max", "best_min") or not field:
        raise ValueError("reduce must be collect, best_max:<field> or best_min:<field>")


def create(conn, user: dict, name: str, base: dict, param_sets: list[dict], reduce: str,
           classification: str = "public") -> dict:
    access.refuse_if_only_volunteers(conn, user, {"type": "batch", "spec": base, "requirements": jobs.batch_requirements(base),
                                                  "classification": classification, "user_id": user["id"]})
    t = now()
    with tx(conn):
        cur = conn.execute(
            "INSERT INTO jobs(user_id, type, spec, requirements, classification, state, max_attempts, created_at,"
            " queued_at, name) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (user["id"], "group", json.dumps({"base": base, "reduce": reduce, "pieces": len(param_sets)}), "{}",
             classification, "running", 1, t, t, name),
        )
        gid = cur.lastrowid
        for i, p in enumerate(param_sets, 1):
            spec = {**base, "command": list(base.get("command", [])) + [str(x) for kv in p.items() for x in kv],
                    "params": p}
            conn.execute(
                "INSERT INTO jobs(user_id, type, spec, requirements, classification, max_attempts, created_at,"
                " queued_at, name, parent_id) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (user["id"], "batch", json.dumps(spec), json.dumps(jobs.batch_requirements(base)), classification,
                 config.MAX_ATTEMPTS, t, t + i * 1e-6, f"{name} #{i}", gid),
            )
        log_event(conn, "group_created", gid, None, f"{len(param_sets)} pieces")
    return row(conn.execute("SELECT * FROM jobs WHERE id = ?", (gid,)).fetchone())


def cancel(conn, job_id: int, reason: str = "cancelled by user") -> list[int]:
    """Cancel a job (or a whole group). Active leases are revoked; the worker notices on its next
    heartbeat and stops the container. Returns the ids that were cancelled."""
    with tx(conn):
        return _cancel(conn, job_id, reason)


def _cancel(conn, job_id: int, reason: str) -> list[int]:
    j = conn.execute("SELECT id, type, state FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if j is None or j["state"] in TERMINAL:
        return []
    ids = [job_id]
    if j["type"] == "group":
        for c in conn.execute("SELECT id FROM jobs WHERE parent_id = ? AND state NOT IN ('succeeded','failed','cancelled')",
                              (job_id,)).fetchall():
            ids.append(c["id"])
    t = now()
    for i in ids:
        conn.execute("UPDATE leases SET status = 'cancelled' WHERE job_id = ? AND status = 'active'", (i,))
        conn.execute("UPDATE jobs SET state = 'cancelled', error = ?, finished_at = ? WHERE id = ?", (reason, t, i))
        log_event(conn, "cancelled", i, None, reason)
    return ids


# ---------- progress, stragglers, combining ----------
def _children(conn, gid: int) -> list[dict]:
    return [row(r) for r in conn.execute("SELECT * FROM jobs WHERE parent_id = ? ORDER BY id", (gid,))]


def _duration(conn, job_id: int) -> float | None:
    r = conn.execute("SELECT granted_at FROM leases WHERE job_id = ? AND status = 'completed'", (job_id,)).fetchone()
    j = conn.execute("SELECT finished_at FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return (j["finished_at"] - r["granted_at"]) if r and j["finished_at"] else None


def pieces(children: list[dict]) -> list[dict]:
    """Original pieces with their backup copy attached and the winning job (if any)."""
    copies = {c["speculative_of"]: c for c in children if c.get("speculative_of")}
    out = []
    for o in (c for c in children if not c.get("speculative_of")):
        cp = copies.get(o["id"])
        winner = o if o["state"] == "succeeded" else cp if cp and cp["state"] == "succeeded" else None
        done = winner is not None or (o["state"] in TERMINAL and (cp is None or cp["state"] in TERMINAL))
        out.append({"original": o, "copy": cp, "winner": winner, "done": done})
    return out


def settle(conn, storage, t: float | None = None) -> None:
    """Background pass over running groups: resolve backup copies, start new ones, finish groups."""
    t = t or now()
    for g in conn.execute("SELECT * FROM jobs WHERE type = 'group' AND state = 'running'").fetchall():
        with tx(conn):
            _settle_group(conn, storage, row(g), t)


def _settle_group(conn, storage, g: dict, t: float) -> None:
    ps = pieces(_children(conn, g["id"]))
    # 1. first finisher wins: cancel the loser of each original/copy pair
    for p in ps:
        if p["winner"]:
            loser = p["copy"] if p["winner"] is p["original"] else p["original"]
            if loser and loser["state"] not in TERMINAL:
                _cancel(conn, loser["id"], f"superseded by job {p['winner']['id']}")
    # 2. stragglers: only when nothing is waiting in the queue (spare capacity exists)
    if not any(p["original"]["state"] == "queued" or (p["copy"] and p["copy"]["state"] == "queued") for p in ps):
        durations = [d for p in ps if p["winner"] for d in [_duration(conn, p["winner"]["id"])] if d]
        if durations:
            limit = max(MIN_STRAGGLER_S, STRAGGLER_FACTOR * statistics.median(durations))
            for p in ps:
                o = p["original"]
                if p["copy"] or o["state"] != "leased":
                    continue
                lease = conn.execute("SELECT worker_id, granted_at FROM leases WHERE job_id = ? AND status = 'active'",
                                     (o["id"],)).fetchone()
                if lease and t - lease["granted_at"] > limit:
                    _backup(conn, storage, o, lease["worker_id"], t)
    # 3. all pieces resolved -> combine
    ps = pieces(_children(conn, g["id"]))
    if all(p["done"] for p in ps):
        result = combine(g, ps, storage)
        storage.save_result(g["id"], result)
        state = "succeeded" if result["succeeded"] else "failed"
        conn.execute("UPDATE jobs SET state = ?, finished_at = ? WHERE id = ?", (state, t, g["id"]))
        log_event(conn, "group_" + state, g["id"], None, f"{result['succeeded']}/{result['pieces']} pieces")


def _backup(conn, storage, o: dict, slow_worker: int, t: float) -> None:
    req = {**(o["requirements"] or {}), "exclude_worker": slow_worker}
    cur = conn.execute(
        "INSERT INTO jobs(user_id, type, spec, requirements, classification, max_attempts, created_at, queued_at,"
        " name, parent_id, speculative_of) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (o["user_id"], o["type"], json.dumps(o["spec"]), json.dumps(req), o["classification"], o["max_attempts"],
         t, o["queued_at"], f"{o['name'] or 'piece'} (backup)", o["parent_id"], o["id"]),
    )
    ck = storage.load_checkpoint(o["id"])
    if ck:  # the backup starts where the slow PC has got to, not from zero
        storage.save_checkpoint(cur.lastrowid, ck)
    log_event(conn, "backup_started", o["id"], slow_worker, f"straggler; backup job {cur.lastrowid}"
              + (" from checkpoint" if ck else ""))


def combine(g: dict, ps: list[dict], storage) -> dict:
    reduce = (g["spec"] or {}).get("reduce", "collect")
    rows = []
    for p in ps:
        w = p["winner"]
        res = storage.load_result(w["id"]) if w else None
        rows.append({"piece": p["original"]["id"], "job_id": w["id"] if w else None,
                     "params": (p["original"]["spec"] or {}).get("params"), "worker_id": w["worker_id"] if w else None,
                     "by_backup": bool(w and w is p["copy"]), "state": "succeeded" if w else p["original"]["state"],
                     "result": {k: v for k, v in (res or {}).items() if k != "history"} if res else None})
    ok = [r for r in rows if r["result"]]
    out = {"pieces": len(rows), "succeeded": len(ok), "failed": len(rows) - len(ok), "reduce": reduce,
           "results": rows, "workers": sorted({r["worker_id"] for r in ok})}
    kind, _, field = reduce.partition(":")
    scored = [r for r in ok if isinstance(r["result"].get(field), (int, float))]
    if kind in ("best_max", "best_min") and scored:
        best = (max if kind == "best_max" else min)(scored, key=lambda r: r["result"][field])
        out["best"] = {"job_id": best["job_id"], "params": best["params"], "value": best["result"][field],
                       "field": field}
    return out


def view(conn, storage, gid: int) -> dict:
    g = jobs.job_view(conn, storage, gid)
    kids = waiting.add(conn, _children(conn, gid))
    ps = pieces(kids)

    def piece_state(p):  # a piece finished by its backup counts as succeeded, not as its cancelled original
        if p["winner"]:
            return "succeeded"
        live = [x for x in (p["original"], p["copy"]) if x and x["state"] not in TERMINAL]
        return live[0]["state"] if live else p["original"]["state"]

    states = [piece_state(p) for p in ps]
    g["progress"] = {"total": len(ps), **{s: states.count(s) for s in
                                          ("queued", "leased", "succeeded", "failed", "cancelled")},
                     "backups": sum(1 for c in kids if c.get("speculative_of"))}
    g["children"] = [{"id": c["id"], "name": c["name"], "params": (c["spec"] or {}).get("params"), "state": c["state"],
                      **{k: c[k] for k in (*waiting.WAITING, "error_code", "memory_stops")},
                      "worker_id": c["worker_id"], "attempts": c["attempts"], "speculative_of": c["speculative_of"],
                      "result": storage.load_result(c["id"]) if c["state"] == "succeeded" else None} for c in kids]
    g["result"] = storage.load_result(gid)
    return g
