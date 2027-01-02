"""Sharing chats to train Shanidar's own open models one day (docs/vision.md, "Shanidar's own models").

"Shared" is only a mark on a chat in this group's own database. Nothing is exported, sent anywhere or trained with it, and there is
no code for that. Sharing starts on, but nothing counts before someone has seen the notice and pressed Continue.

A message is shared only if ALL of this is true (candidate() and settle()). When in doubt, it isn't:
  * the group has the feature on, and this person accepted the present notice with sharing on
  * the request names a chat of theirs, opened on the web page after that. The API and the command line never do. Requests made inside
    the server (agents, Knowledge) and the Anthropic-style route are left out, whatever they claim
  * it ran as community/ on the group's computers, not as private work, and it is only text
  * the history sent is exactly the shared messages and answers of this same chat, plus one new message. Every request repeats the
    whole conversation, so without this an earlier answer from someone's own PC, own key or documents would come along
  * the answer was finished
  * the web was never asked for in this chat (websearch.py)

  GET    /training               the notice, your own state and counts
  POST   /training/choice        {version, sharing}
  GET    /training/chats         your own shared chats; DELETE takes all back, DELETE /training/chats/{id} one
  GET    /admin/training         counts only; PUT {on} is the switch for the whole group
"""
import secrets

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel

from shanidar.coordinator import auth, groups, jobs, providers
from shanidar.coordinator.db import TERMINAL, now, row, tx

VERSION = 1
# Every version stays here, so it can be shown what someone agreed to. Change the meaning: add a version, and everyone is asked again.
NOTICES = {1: {
    "title": "Your chats can help train Shanidar's open models",
    "lead": "Sharing is on. You can turn it off here, or at any time next to the message box.",
    "points": [
        ["Shared", "your new chats on this page with community models, both what you write and the answers."],
        ["Never shared", "earlier chats, your files, answers about your documents, agent tasks, plugins, the coding assistant, chats "
                         "from the moment the web was asked for, and chats "
                         "on your own PC or with your own API key."],
        ["Keep private things out", "no passwords, addresses or anything about other people, please."],
        ["Nothing is used yet", "For now, a shared chat only gets a mark in this group's own database. It isn't sent anywhere, and nothing is "
                                "trained with it. You'll see a new notice before that changes. Nothing you share now is used unless you agree "
                                "to that notice too."],
        ["Taking back", "you can take shared chats back at any time. Once a model has been trained with a chat, it can't forget it."],
        ["Who sees this", "the person who runs this group sees only counts on their page, not who shares or what. Like all chats here, shared "
                          "ones are stored on the group's server, and whoever runs that server could read its database."],
    ],
    "switch": "Share my new chats for training",
}}
FEW = 5                          # a count of people below this could point to someone
CHAT_HEADER = "x-shanidar-chat"

SCHEMA = """
CREATE TABLE IF NOT EXISTS training_choices (    -- only ever added to (until the account is deleted): who agreed to what, and when
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    at REAL NOT NULL,
    version INTEGER NOT NULL,                    -- of the notice they had seen
    sharing INTEGER NOT NULL,
    how TEXT NOT NULL                            -- notice | switch
);
CREATE INDEX IF NOT EXISTS training_choices_user ON training_choices(user_id, id);
CREATE TABLE IF NOT EXISTS training_group (      -- one row: the host's switch
    id INTEGER PRIMARY KEY CHECK (id = 1),
    enabled INTEGER NOT NULL,
    after_choice INTEGER NOT NULL                -- choices up to this one were made before it was last switched off: ask again
);
INSERT OR IGNORE INTO training_group VALUES (1, 1, 0);
CREATE TABLE IF NOT EXISTS chats (               -- chats opened on the web page. What was said is in chat_messages (chats.py)
    id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    created_at REAL NOT NULL,
    share_version INTEGER,                       -- may be shared, under this notice. NULL: never (again)
    deleted INTEGER NOT NULL DEFAULT 0           -- 1: gone for its owner; waits only for jobs that are still running
);
CREATE INDEX IF NOT EXISTS chats_user ON chats(user_id);
CREATE TABLE IF NOT EXISTS chat_turns (
    job_id INTEGER PRIMARY KEY REFERENCES jobs(id),
    chat_id TEXT NOT NULL REFERENCES chats(id),
    candidate INTEGER NOT NULL,                  -- everything but the answer was right when it was asked
    shared_at REAL,                              -- the mark: when, and under which notice. NULL: not shared
    shared_version INTEGER
);
CREATE INDEX IF NOT EXISTS chat_turns_chat ON chat_turns(chat_id, job_id);
"""


def init(conn) -> None:
    conn.executescript(SCHEMA)


# ---------- who shares ----------
def enabled(conn) -> bool:
    return bool(conn.execute("SELECT enabled FROM training_group").fetchone()[0])


def state(conn, user_id: int) -> str:
    """"on", "off", or "not_asked": then nothing is shared."""
    c = conn.execute("SELECT sharing FROM training_choices WHERE user_id = ? AND version = ? AND id > (SELECT after_choice FROM training_group)"
                     " ORDER BY id DESC LIMIT 1", (user_id, VERSION)).fetchone()
    return "not_asked" if c is None else "on" if c["sharing"] else "off"


def choose(conn, user_id: int, sharing: bool) -> None:
    with tx(conn):
        before = state(conn, user_id)
        if before == ("on" if sharing else "off"):
            return
        conn.execute("INSERT INTO training_choices(user_id, at, version, sharing, how) VALUES (?,?,?,?,?)",
                     (user_id, now(), VERSION, int(sharing), "notice" if before == "not_asked" else "switch"))
        if not sharing:              # also for the chats that are open: switched on again, only chats opened after that are shared
            conn.execute("UPDATE chats SET share_version = NULL WHERE user_id = ?", (user_id,))


def open_chat(conn, user_id: int, share: bool) -> dict:
    with tx(conn):
        version = VERSION if share and enabled(conn) and state(conn, user_id) == "on" else None
        cid = secrets.token_urlsafe(16)
        conn.execute("INSERT INTO chats(id, user_id, created_at, share_version) VALUES (?,?,?,?)", (cid, user_id, now(), version))
    return {"id": cid, "may_be_shared": version is not None}


def no_more(conn, cid: str) -> None:
    """From now on nothing in this chat is shared, and there is no way back. What was shared before stays shared."""
    conn.execute("UPDATE chats SET share_version = NULL WHERE id = ?", (cid,))


# ---------- one message ----------
def named_chat(conn, request: Request, user_id: int) -> str | None:
    """The chat a request belongs to: only for the web page's own route, and only the person's own chat."""
    from shanidar.coordinator import gateway
    if request.scope.get("path") != "/v1/chat/completions" or gateway.PRIVATE_SCOPE_KEY in request.scope:
        return None                                  # the Anthropic-style route; an agent or Knowledge, inside the server
    return own_chat(conn, request.headers.get(CHAT_HEADER), user_id)


def names_a_chat(request: Request) -> bool:
    """Does a request on the web page's own route say that it belongs to a chat?"""
    from shanidar.coordinator import gateway
    return request.scope.get("path") == "/v1/chat/completions" and gateway.PRIVATE_SCOPE_KEY not in request.scope and bool(request.headers.get(CHAT_HEADER))


def own_chat(conn, cid: str | None, user_id: int) -> str | None:
    ok = cid and conn.execute("SELECT 1 FROM chats WHERE id = ? AND user_id = ? AND deleted = 0", (cid, user_id)).fetchone()
    return cid if ok else None


def _plain(m, role: str) -> bool:
    """A message with a role and text, and nothing else (no image, no tool call)."""
    return isinstance(m, dict) and set(m) == {"role", "content"} and m["role"] == role and isinstance(m["content"], str)


def candidate(conn, storage, cid: str, route: providers.Route, spec: dict) -> bool:
    c = conn.execute("SELECT share_version FROM chats WHERE id = ?", (cid,)).fetchone()
    msgs = spec["messages"]
    if c is None or c["share_version"] != VERSION or route.kind != providers.COMMUNITY or spec.get("tools") or not _plain(msgs[-1], "user"):
        return False
    shared = conn.execute("SELECT q.text AS question, a.text AS answer FROM chat_turns t LEFT JOIN chat_messages a ON a.job_id = t.job_id AND a.chat_id = t.chat_id "
                          "LEFT JOIN chat_messages q ON q.chat_id = a.chat_id AND q.n = a.n - 1 WHERE t.chat_id = ? AND t.shared_at IS NOT NULL ORDER BY t.job_id", (cid,)).fetchall()
    if len(msgs) != 2 * len(shared) + 1:
        return False
    return all(isinstance(s["question"], str) and isinstance(s["answer"], str) and _plain(q, "user") and q["content"] == s["question"]
               and _plain(a, "assistant") and a["content"].strip() == s["answer"].strip() for s, q, a in zip(shared, msgs[::2], msgs[1::2]))


def note(conn, cid: str, job_id: int, is_candidate: bool) -> None:
    """Every job of a chat is noted, shared or not, so that deleting the chat finds them all. Inside the transaction that makes the job, after
    chats.attach has found the chat still there."""
    conn.execute("INSERT OR IGNORE INTO chat_turns(job_id, chat_id, candidate) VALUES (?,?,?)", (job_id, cid, int(is_candidate)))


def settle(conn, job: dict) -> bool:
    """The answer is there: mark the message, if nothing was switched off or taken back in the meantime. Is it shared?"""
    message = (job.get("result") or {}).get("message") or {}
    if job["state"] != "succeeded" or not (message.get("content") or "").strip() or message.get("tool_calls"):
        return False
    return conn.execute("UPDATE chat_turns SET shared_at = ?, shared_version = ? WHERE job_id = ? AND candidate = 1 AND shared_at IS NULL AND EXISTS "
                        "(SELECT 1 FROM chats WHERE id = chat_id AND share_version = ? AND deleted = 0)",
                        (now(), VERSION, job["id"], VERSION)).rowcount == 1


def goes_on_shared(conn, chat) -> bool:
    """Could the next message of this chat be shared? Every request repeats what was said before, so only if all of that is shared."""
    from shanidar.coordinator import chats
    marked = conn.execute("SELECT COUNT(*) FROM chat_turns WHERE chat_id = ? AND shared_at IS NOT NULL", (chat["id"],)).fetchone()[0]
    return enabled(conn) and chat["share_version"] == VERSION and state(conn, chat["user_id"]) == "on" and chats.length(conn, chat["id"]) == 2 * marked


def is_shared(conn, job_id: int) -> bool:
    return conn.execute("SELECT 1 FROM chat_turns WHERE job_id = ? AND shared_at IS NOT NULL", (job_id,)).fetchone() is not None


# ---------- taking back, deleting ----------
def take_back(conn, user_id: int, cid: str | None = None) -> int:
    """Remove the marks of one chat, or of all. It also ends sharing in those chats, because later messages repeat earlier ones."""
    mine = "SELECT id FROM chats WHERE user_id = ?" + (" AND id = ?" if cid else "")
    args = (user_id, cid) if cid else (user_id,)
    with tx(conn):
        if cid and not conn.execute(f"{mine} AND deleted = 0", args).fetchone():
            raise HTTPException(404, "chat not found")
        n = conn.execute(f"SELECT COUNT(DISTINCT chat_id) FROM chat_turns WHERE shared_at IS NOT NULL AND chat_id IN ({mine})", args).fetchone()[0]
        conn.execute(f"UPDATE chats SET share_version = NULL WHERE id IN ({mine})"
                     + ("" if cid else " AND id IN (SELECT chat_id FROM chat_turns)"), args)
        conn.execute(f"UPDATE chat_turns SET shared_at = NULL, shared_version = NULL WHERE chat_id IN ({mine})", args)
    return n


def delete_chat(conn, storage, user_id: int, cid: str) -> dict:
    with tx(conn):
        if not conn.execute("UPDATE chats SET deleted = 1, share_version = NULL WHERE id = ? AND user_id = ? AND deleted = 0",
                            (cid, user_id)).rowcount:
            raise HTTPException(404, "chat not found")
        conn.execute("UPDATE chat_turns SET shared_at = NULL, shared_version = NULL WHERE chat_id = ?", (cid,))
        conn.execute("DELETE FROM chat_messages WHERE chat_id = ?", (cid,))
    for t in conn.execute("SELECT job_id FROM chat_turns WHERE chat_id = ?", (cid,)).fetchall():
        groups.cancel(conn, t["job_id"], "its chat was deleted")          # does nothing if it has ended
    cleared = clear_deleted(conn, storage, cid)
    left = conn.execute("SELECT COUNT(*) FROM chat_turns WHERE chat_id = ?", (cid,)).fetchone()[0]
    return {"id": cid, "deleted": True, "cleared_jobs": cleared, "jobs_cleared_when_they_end": left}


def clear_deleted(conn, storage, cid: str | None = None) -> int:
    """Clear what was in deleted chats. A volunteer's answer may still be being checked by a second computer: that copy is cleared
    once it has ended (the coordinator calls this every second)."""
    done = 0
    for t in conn.execute("SELECT t.job_id FROM chat_turns t JOIN chats c ON c.id = t.chat_id WHERE c.deleted = 1"
                          + (" AND c.id = ?" if cid else ""), (cid,) if cid else ()).fetchall():
        both = conn.execute("SELECT id, state FROM jobs WHERE id = ? OR verifies_job_id = ?", (t["job_id"], t["job_id"])).fetchall()
        if all(j["state"] in TERMINAL for j in both):
            for j in both:
                jobs.clear_content(conn, storage, j["id"])                # also removes the line in chat_turns
            done += 1
    with tx(conn):
        conn.execute("DELETE FROM chats WHERE deleted = 1 AND id NOT IN (SELECT chat_id FROM chat_turns)")
    return done


def forget_user(conn, user_id: int) -> None:
    """For deleting an account (not built yet). Call it inside that transaction. The jobs themselves are the caller's to clear."""
    conn.execute("DELETE FROM chat_turns WHERE chat_id IN (SELECT id FROM chats WHERE user_id = ?)", (user_id,))
    conn.execute("DELETE FROM chat_messages WHERE chat_id IN (SELECT id FROM chats WHERE user_id = ?)", (user_id,))
    conn.execute("DELETE FROM chats WHERE user_id = ?", (user_id,))
    conn.execute("DELETE FROM training_choices WHERE user_id = ?", (user_id,))


# ---------- counts, and the host's switch ----------
def counts(conn, user_id: int | None = None) -> dict:
    r = conn.execute("SELECT COUNT(DISTINCT t.chat_id) AS chats, COUNT(*) AS messages, COUNT(DISTINCT c.user_id) AS people FROM chat_turns t "
                     "JOIN chats c ON c.id = t.chat_id WHERE t.shared_at IS NOT NULL" + (" AND c.user_id = ?" if user_id is not None else ""),
                     (user_id,) if user_id is not None else ()).fetchone()
    return dict(r)


def switch_group(conn, on: bool, remove_marks: bool) -> None:
    with tx(conn):
        if on == enabled(conn):
            return
        if on:
            conn.execute("UPDATE training_group SET enabled = 1")
            return
        n = counts(conn)
        if n["chats"] and not remove_marks:
            raise HTTPException(409, f"this takes back all {n['chats']} shared chats ({n['messages']} messages); repeat it with remove_marks to go on")
        # members lose their own switch now, so nothing may stay shared that they could no longer take back
        conn.execute("UPDATE chat_turns SET shared_at = NULL, shared_version = NULL")
        conn.execute("UPDATE chats SET share_version = NULL")
        conn.execute("UPDATE training_group SET enabled = 0, after_choice = (SELECT COALESCE(MAX(id), 0) FROM training_choices)")


class Choice(BaseModel):
    version: int
    sharing: bool


class GroupSwitch(BaseModel):
    on: bool
    remove_marks: bool = False


def register(app: FastAPI) -> None:
    user_dep = Depends(auth.current_user)

    def conn_of(request: Request):
        return request.app.state.db.conn

    def host(user: dict) -> None:
        if not user["is_admin"]:
            raise HTTPException(403, "only the person who runs this group can do that")

    def view(conn, user: dict) -> dict:
        if not enabled(conn):
            return {"enabled": False}
        mine = counts(conn, user["id"])
        return {"enabled": True, "state": state(conn, user["id"]), "notice": {"version": VERSION, **NOTICES[VERSION]},
                "shared": {"chats": mine["chats"], "messages": mine["messages"]}}

    @app.get("/training")
    def training(request: Request, user=user_dep):
        return view(conn_of(request), user)

    @app.post("/training/choice")
    def training_choice(body: Choice, request: Request, user=user_dep):
        conn = conn_of(request)
        if not enabled(conn):
            raise HTTPException(409, "sharing chats for training is switched off in this group")
        if body.version != VERSION:
            raise HTTPException(409, "the notice has changed: read the new one first")
        choose(conn, user["id"], body.sharing)
        return view(conn, user)

    @app.get("/training/chats")
    def shared_chats(request: Request, user=user_dep):
        out = []
        for r in conn_of(request).execute(
                "SELECT c.id, c.created_at, COUNT(*) AS messages, MIN(t.job_id) AS first FROM chats c JOIN chat_turns t ON t.chat_id = c.id "
                "WHERE c.user_id = ? AND t.shared_at IS NOT NULL GROUP BY c.id ORDER BY c.created_at DESC LIMIT 500", (user["id"],)).fetchall():
            spec = row(conn_of(request).execute("SELECT spec FROM jobs WHERE id = ?", (r["first"],)).fetchone())["spec"]
            asked = conn_of(request).execute("SELECT text FROM chat_messages WHERE chat_id = ? AND role = 'user' ORDER BY n LIMIT 1", (r["id"],)).fetchone()
            out.append({"id": r["id"], "created_at": r["created_at"], "messages": r["messages"], "model": spec.get("model"),
                        "starts": ((asked and asked["text"]) or (spec.get("messages") or [{}])[0].get("content") or "")[:120]})
        return out

    @app.delete("/training/chats")
    def take_all_back(request: Request, user=user_dep):
        return {"taken_back": take_back(conn_of(request), user["id"])}

    @app.delete("/training/chats/{cid}")
    def take_one_back(cid: str, request: Request, user=user_dep):
        return {"taken_back": take_back(conn_of(request), user["id"], cid)}

    @app.get("/admin/training")
    def group_counts(request: Request, user=user_dep):
        """Counts only: never who shares, or what."""
        host(user)
        n = counts(conn_of(request))
        return {"on": enabled(conn_of(request)), "chats": n["chats"], "messages": n["messages"], "people": n["people"] if n["people"] >= FEW else None,
                "fewer_than": FEW}

    @app.put("/admin/training")
    def group_switch(body: GroupSwitch, request: Request, user=user_dep):
        host(user)
        switch_group(conn_of(request), body.on, body.remove_marks)
        return group_counts(request, user)
