"""Chats the server doesn't keep: "browser" (the page keeps them) and "unsaved" (nobody does).

The server still passes the text on, and a job needs it while it runs. These chats have a row, so that Stop works and every job that belongs to them is found (chat_turns).
There is no title, no message and no place in any list, and they are never shared for training. What a provider answers, with someone's own key, is only in memory.

When the text goes:
  * an answer has ended, however it ended: WAIT_S later, from the job and its copies. So long a page whose connection broke can still fetch it
  * the page is gone: if it doesn't come back within WAIT_S, the answer is ended, and then the same
  * the server stopped in between: start(), before anything else happens
  * a backup made meanwhile leaves it out (backup.py)
The row itself goes a day after it was last used. A request that names a chat we don't know any more is refused (gateway.py), and never answered like one without a
chat, because the text of those stays."""
import secrets
import time

from shanidar.coordinator import groups, jobs, shown, training
from shanidar.coordinator.db import TERMINAL, now, row, tx

KINDS = ("browser", "unsaved")
WAIT_S, ROW_S = 30.0, 86400.0
ENDED = ", ".join(f"'{s}'" for s in TERMINAL)
OURS = "SELECT t.job_id FROM chat_turns t JOIN chats c ON c.id = t.chat_id WHERE c.kind != 'saved'"


def new(conn, user_id: int, kind: str) -> dict:
    cid = secrets.token_urlsafe(16)
    conn.execute("INSERT INTO chats(id, user_id, created_at, kind) VALUES (?,?,?,?)", (cid, user_id, now(), kind))
    return {"id": cid, "may_be_shared": False, "mode": kind}


def _running(conn, cid: str) -> list[int]:
    return [r["job_id"] for r in conn.execute(f"SELECT t.job_id FROM chat_turns t JOIN jobs j ON j.id = t.job_id WHERE t.chat_id = ? AND j.state NOT IN ({ENDED})", (cid,))]


def end(conn, cid: str, reason: str) -> bool:
    return any([bool(groups.cancel(conn, j, reason)) for j in _running(conn, cid)])


def begin(conn, state, cid: str) -> None:
    """A new question. An answer that still runs from before belonged to a page that lost its connection."""
    from shanidar.coordinator import chats
    end(conn, cid, "another question was asked")
    if (searched := state.streams.pop((cid, "web"), None)) and searched["state"] == "writing":
        chats.cut(state, cid)
    state.left.pop(cid, None)
    conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now(), cid))


def attach(conn, cid: str, job_id: int) -> None:
    """Inside the transaction that makes the job. Raises if the chat is gone: then there is no job either."""
    from shanidar.coordinator import chats
    if not conn.execute("SELECT 1 FROM chats WHERE id = ? AND deleted = 0", (cid,)).fetchone():
        raise chats.Refused(404, "chat_gone", "this chat is gone")
    training.note(conn, cid, job_id, False)


# ---------- the page is gone, or comes back ----------
def left(state, cid: str) -> None:
    state.left[cid] = time.monotonic() + WAIT_S


def here_again(state, cid: str) -> None:
    if cid in state.left:
        left(state, cid)


def waited_enough(state, cid: str) -> bool:
    return time.monotonic() > state.left.get(cid, 0)


def view(conn, storage, state, c) -> dict:
    """The last answer, for a page that lost its connection. It knows the rest itself."""
    here_again(state, c["id"])
    out = {"id": c["id"], "mode": c["kind"], "writing": None, "messages": []}
    searched = state.streams.get((c["id"], "web"))                    # with the web: nobody is asked before the search is over (webchat.py)
    if searched and searched["state"] != "asked":
        out["messages"] = [{**_message("", searched["state"], searched["model"], searched["at"], searched["error"], [], None, None), "web": searched["web"]}]
        return out
    web = {"web": searched["web"]} if searched else {}
    if live := state.streams.get((c["id"], 0)):                       # a provider's
        out["messages"] = [_message(live["text"], live["state"], live["model"], live["at"], live["error"], live["left_out"], "provider", None) | web]
        return out
    j = row(conn.execute("SELECT j.* FROM chat_turns t JOIN jobs j ON j.id = t.job_id WHERE t.chat_id = ? AND t.helps = 0 AND j.type = 'chat' ORDER BY j.id DESC LIMIT 1", (c["id"],)).fetchone())
    if j is None:
        return out
    message, error = (storage.load_result(j["id"]) or {}).get("message") or {}, None
    text, called = message.get("content") or "", bool(message.get("tool_calls"))
    if j["state"] not in TERMINAL:
        text, how = (state.streams.get(j["id"]) or {}).get("text", ""), "writing"
        out["writing"] = {"job_id": j["id"]}
    elif j["state"] == "succeeded":
        how, error = ("done", None) if text.strip() or called else ("failed", "the model gave no answer")
    elif j["state"] == "cancelled":
        text, how = (state.streams.get(j["id"]) or {}).get("text", ""), "stopped"
    else:
        how, error = "failed", shown.error(j["error"]) or "it didn't work"
    local = (j["requirements"] or {}).get("owner_only") is not None
    out["messages"] = [_message(text, how, f"{'local' if local else 'community'}/{(j['spec'] or {}).get('model')}", j["finished_at"] or j["created_at"], error,
                                ["tool call"] if called else [], "local" if local else "community", j["worker_id"]) | web]
    return out


def _message(text, how, model, at, error, left_out, route, worker_id) -> dict:
    return {"role": "assistant", "text": text, "state": how, "model": model, "at": at, "error": error, "left_out": left_out, "where": {"route": route, "worker_id": worker_id}}


# ---------- taking the text away ----------
def _clear(conn, storage, streams: dict, before: float) -> int:
    from shanidar.coordinator import chats
    done = 0
    for r in conn.execute(f"SELECT j.id FROM jobs j WHERE j.id IN ({OURS}) AND j.state IN ({ENDED}) AND COALESCE(j.finished_at, 0) <= ? AND {chats.UNUSED}", (before,)).fetchall():
        chats._clear_copies(conn, storage, r["id"])
        jobs.clear_content(conn, storage, r["id"])                    # and its line in chat_turns
        streams.pop(r["id"], None)
        done += 1
    for key in [k for k in list(streams) if isinstance(k, tuple) and k[1] == "web"]:       # the search words and pages: as long as the answer they belong to
        searched = streams.get(key)
        if searched and searched["state"] != "writing" and searched["at"] <= before and (key[0], 0) not in streams \
                and not conn.execute("SELECT 1 FROM chat_turns WHERE chat_id = ?", (key[0],)).fetchone():
            streams.pop(key, None)
    return done


def start(conn, storage) -> None:
    """The server starts. Nobody waits for an answer from before."""
    for r in conn.execute(f"SELECT id FROM jobs WHERE id IN ({OURS}) AND state NOT IN ({ENDED})").fetchall():
        groups.cancel(conn, r["id"], "the server was restarted")
    _clear(conn, storage, {}, now() + 1)


def sweep(conn, storage, state) -> None:
    from shanidar.coordinator import chats
    for cid in [c for c in list(state.left) if waited_enough(state, c)]:
        state.left.pop(cid, None)
        end(conn, cid, "the page is gone")
    for r in conn.execute(f"SELECT id FROM jobs WHERE id IN ({OURS}) AND state = 'queued' AND queued_at < ?", (now() - chats.WAIT_MAX_S,)).fetchall():
        groups.cancel(conn, r["id"], "no computer was free for an hour")
    _clear(conn, storage, state.streams, now() - WAIT_S)
    old = "kind != 'saved' AND COALESCE(updated_at, created_at) < ? AND id NOT IN (SELECT chat_id FROM chat_turns)"
    if conn.execute(f"SELECT 1 FROM chats WHERE {old} LIMIT 1", (now() - ROW_S,)).fetchone():
        with tx(conn):
            conn.execute(f"DELETE FROM chats WHERE {old}", (now() - ROW_S,))
