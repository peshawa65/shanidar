"""A user's own history, for keeping a copy on their own PC (`shanidar agents sync`). Read-only.

  GET /history/agents?after=<cursor>   agent runs changed since the cursor, each with all its steps
  GET /history/chats?after=<cursor>    finished chat jobs since the cursor: the messages sent and the answer (not those of a saved chat: their text is there)
  GET /history/saved-chats?after=<cursor>   saved chats (chats.py) changed since the cursor, each with all its messages

Always the caller's OWN data, also for the admin. Results come oldest change first, up to `limit`, with a
`next` cursor ("<time>:<id>") to pass back; `more` says whether to ask again. A run that changes later (still
running, resumed) shows up again after its new change, so a copy that keeps asking stays complete.
"""
from fastapi import Depends, FastAPI, HTTPException, Request

from shanidar.coordinator import agents, auth, chats, jobs
from shanidar.coordinator.db import TERMINAL


def parse_cursor(after: str | None) -> tuple[float, int]:
    if not after:
        return 0.0, 0
    try:
        t, i = after.split(":", 1)
        return float(t), int(i)
    except ValueError:
        raise HTTPException(422, "after must be a cursor returned by this endpoint (<time>:<id>)")


def _page(rows, limit: int, time_key: str) -> tuple[list, str | None, bool]:
    more = len(rows) > limit
    rows = rows[:limit]
    nxt = f"{rows[-1][time_key]!r}:{rows[-1]['id']}" if rows else None
    return rows, nxt, more


def register(app: FastAPI) -> None:
    @app.get("/history/agents")
    def agent_history(request: Request, after: str | None = None, limit: int = 50, user=Depends(auth.current_user)):
        st = request.app.state
        agents._ready(st)
        conn, (t, i), limit = st.db.conn, parse_cursor(after), max(1, min(limit, 200))
        rows = conn.execute(
            "SELECT id, updated_at FROM agent_runs WHERE user_id = ? AND (updated_at > ? OR (updated_at = ? AND id > ?))"
            " ORDER BY updated_at, id LIMIT ?", (user["id"], t, t, i, limit + 1)).fetchall()
        rows, nxt, more = _page([dict(r) for r in rows], limit, "updated_at")
        runs = [agents._view(conn, agents._run(conn, r["id"]), with_steps=True) for r in rows]
        return {"runs": runs, "next": nxt or after, "more": more}

    @app.get("/history/saved-chats")
    def saved_chats(request: Request, after: str | None = None, limit: int = 50, user=Depends(auth.current_user)):
        st = request.app.state
        conn, (t, i), limit = st.db.conn, parse_cursor(after), max(1, min(limit, 200))
        rows = conn.execute(
            "SELECT rowid AS id, id AS chat, updated_at FROM chats WHERE user_id = ? AND deleted = 0 AND id IN (SELECT chat_id FROM chat_messages)"
            " AND (updated_at > ? OR (updated_at = ? AND rowid > ?)) ORDER BY updated_at, rowid LIMIT ?", (user["id"], t, t, i, limit + 1)).fetchall()
        rows, nxt, more = _page([dict(r) for r in rows], limit, "updated_at")
        out = []
        for r in rows:
            c = conn.execute("SELECT * FROM chats WHERE id = ? AND deleted = 0", (r["chat"],)).fetchone()
            if c is not None:                        # deleted at this moment
                out.append(chats.whole(conn, c, st.streams))
        return {"chats": out, "next": nxt or after, "more": more}

    @app.get("/history/chats")
    def chat_history(request: Request, after: str | None = None, limit: int = 100, user=Depends(auth.current_user)):
        st = request.app.state
        conn, (t, i), limit = st.db.conn, parse_cursor(after), max(1, min(limit, 500))
        marks = ",".join("?" * len(TERMINAL))
        rows = conn.execute(
            f"SELECT id, finished_at FROM jobs WHERE user_id = ? AND type = 'chat' AND state IN ({marks})"
            " AND id NOT IN (SELECT job_id FROM chat_turns WHERE chat_id IN (SELECT chat_id FROM chat_messages))"
            " AND finished_at IS NOT NULL AND (finished_at > ? OR (finished_at = ? AND id > ?))"
            " ORDER BY finished_at, id LIMIT ?", (user["id"], *TERMINAL, t, t, i, limit + 1)).fetchall()
        rows, nxt, more = _page([dict(r) for r in rows], limit, "finished_at")
        chats = []
        for r in rows:
            j = jobs.job_view(conn, st.storage, r["id"], with_detail=True)
            spec, res = j.get("spec") or {}, j.get("result") or {}
            if spec.get("cleared"):                  # deleted here; a copy someone already has on their PC stays theirs
                continue
            chats.append({"id": j["id"], "name": j.get("name"), "model": spec.get("model"), "state": j["state"],
                          "created_at": j["created_at"], "finished_at": j.get("finished_at"),
                          "messages": spec.get("messages") or [], "answer": (res.get("message") or {}),
                          "usage": {"prompt_tokens": res.get("prompt_eval_count"), "completion_tokens": res.get("eval_count")},
                          "error": j.get("error")})
        return {"chats": chats, "next": nxt or after, "more": more}
