"""Saved chats: what someone wrote on the web page and what was answered, so they can open it again on any device and delete it.

The page opens a chat (POST /chats) and names it in each request (header X-Shanidar-Chat). The server writes down the new question and the answer, not
the page. SAVED_KINDS is the only place that says whose text is saved.

An answer is made by a job, and a job needs the whole conversation. So for a while the text is in two places:
  1. begin()   the turn gets its two places in the chat, still empty
  2. attach()  the job and the question are stored, in one transaction
  3. settle()  the job has ended: its answer is stored in the chat
  4. clear()   HOLD_S later the text leaves the job, unless something still needs it there
An answer of a provider has no job: follow() reads it and stores it when it ends.
Every step can be repeated and finds its work in the database, so after a crash the next start goes on where it stopped. The text is never in neither place.

  GET    /chats/info               where chats are saved and which kinds; how many earlier requests belong to no chat
  GET    /chats                    your chats, newest first (?before=CURSOR&q=part of a title)
  GET    /chats/{id}               one with all its messages
  POST   /chats                    {share, mode}: open one
  POST   /chats/{id}/stop          end the answer that is being written. With `mode`, closing the page doesn't
  PATCH  /chats/{id}               {title}; empty: the automatic one again
  DELETE /chats/{id}               one, with everything that was said in it
  DELETE /chats?confirm=all        all of them (&jobs_without_chat=true: also the text of earlier requests without a chat)
"""
import asyncio
import contextlib
import json
import os
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from shanidar.coordinator import auth, brief, groups, jobs, shown, training, websearch
from shanidar.coordinator.db import TERMINAL, add_column, now, row, tx

SAVED_KINDS = ("community", "local", "provider")        # whose text is saved ("provider": your own API key). Not here: "documents" (Knowledge)
LENGTH_HEADER = "x-shanidar-chat-length"
MAX_QUESTION = 200_000                      # characters in one message
MAX_ANSWER = 1_000_000                       # characters; only a provider could send more
ALONE_MAX_S = 600.0                         # so long a provider's answer is read on after the page was closed
MAX_TITLE, AUTO_TITLE, PAGE = 120, 60, 50
WAIT_MAX_S = 3600.0                         # an answer no computer has taken up for so long isn't waited for any more
HOLD_S = 30.0                               # a page that follows the answer still reads it from the job
ENDED = ", ".join(f"'{s}'" for s in TERMINAL)

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY,
    chat_id TEXT NOT NULL,                  -- no REFERENCES: a version from before this table must still be able to delete chats
    n INTEGER NOT NULL,                     -- its place in the chat: question, answer, question, answer ...
    role TEXT NOT NULL,                     -- user | assistant
    text TEXT,                              -- NULL: not saved, or not there yet
    state TEXT NOT NULL,                    -- writing | done | stopped | failed | not_saved
    left_out TEXT,                          -- json list of what was there and isn't kept: "picture", "file", "tool call", "tool result"
    model TEXT, route TEXT, worker_id INTEGER, job_id INTEGER, error TEXT,
    at REAL NOT NULL,
    UNIQUE (chat_id, n)
);
CREATE INDEX IF NOT EXISTS chat_messages_job ON chat_messages(job_id);
CREATE INDEX IF NOT EXISTS chat_messages_writing ON chat_messages(state) WHERE state = 'writing';
"""


def init(conn) -> None:
    """After training.init, which makes the table `chats`."""
    conn.executescript(SCHEMA)
    for col, decl in {"title": "TEXT", "auto_title": "TEXT", "model": "TEXT", "updated_at": "REAL",
                      "kind": "TEXT NOT NULL DEFAULT 'saved'",               # saved | browser | unsaved (brief.py)
                      "goes_on": "INTEGER NOT NULL DEFAULT 0",               # 1: the answer is finished also when the page is closed
                      "documents": "INTEGER NOT NULL DEFAULT 0"}.items():    # 1: it contains parts of documents (websearch.py)
        add_column(conn, "chats", col, decl)
    add_column(conn, "chat_messages", "web", "TEXT")                         # of an answer: search words and pages (webchat.kept)
    add_column(conn, "chat_turns", "helps", "INTEGER NOT NULL DEFAULT 0")    # 1: a job that only made search words
    add_column(conn, "chat_turns", "moved", "INTEGER NOT NULL DEFAULT 0")    # 1: the chat has the text, the job may be cleared. 2: it is
    conn.execute("CREATE INDEX IF NOT EXISTS chat_turns_moved ON chat_turns(moved) WHERE moved < 2")
    conn.execute("CREATE INDEX IF NOT EXISTS chats_not_kept ON chats(id) WHERE kind != 'saved'")
    with tx(conn):                          # left by such a version
        conn.execute("DELETE FROM chat_messages WHERE chat_id NOT IN (SELECT id FROM chats)")
    with tx(conn):                          # cut off by a crash: requests nobody was asked yet, and answers of a provider (nothing can bring those back)
        conn.execute("DELETE FROM chat_messages WHERE (chat_id, n) IN (SELECT chat_id, n + 1 FROM chat_messages WHERE role = 'user' AND state = 'writing')")
        conn.execute("DELETE FROM chat_messages WHERE role = 'user' AND state = 'writing'")
        conn.execute("UPDATE chat_messages SET state = 'failed', error = 'the server was restarted while this was written' WHERE state = 'writing' AND job_id IS NULL")


class Refused(Exception):
    def __init__(self, status: int, kind: str, message: str):
        super().__init__(message)
        self.status, self.kind = status, kind


class Turn:
    """One question and its answer: the places n and n + 1."""

    def __init__(self, chat: str, n: int, question: str | None, left_out: list[str], goes_on: bool):
        self.chat, self.n, self.question, self.left_out, self.goes_on, self.job = chat, n, question, left_out, goes_on, None
        self.brief, self.model = False, None                 # brief: this chat isn't kept (brief.py)
        self.asked, self.web = False, None                   # somebody has been asked (attach). web: what was searched and read for it, as JSON will have it
        self.replaces = False                                # the turn before this one goes as soon as somebody is asked (attach)


# ---------- one turn ----------
def _typed(message) -> tuple[str | None, list[str]]:
    """(what was typed, what else was there and isn't kept)."""
    if not isinstance(message, dict) or message.get("role") != "user":
        return None, ["tool result" if isinstance(message, dict) and message.get("role") == "tool" else "message"]
    c = message.get("content")
    if not isinstance(c, list):
        return (c, []) if isinstance(c, str) else (None, ["message"])
    text = [p["text"] for p in c if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str)]
    other = ["picture" if isinstance(p, dict) and p.get("type") == "image_url" else "file" for p in c if not (isinstance(p, dict) and p.get("type") == "text")]
    return "\n".join(text), sorted(set(other))


def _unanswered(a) -> bool:
    """Failed, or stopped before the first word: it stays so that the question isn't lost, until the next one."""
    return a["state"] == "failed" or (a["state"] == "stopped" and not a["text"])


def length(conn, cid: str) -> int:
    last = conn.execute("SELECT * FROM chat_messages WHERE chat_id = ? ORDER BY n DESC LIMIT 1", (cid,)).fetchone()
    return 0 if last is None else last["n"] - 1 if last["state"] == "writing" or _unanswered(last) else last["n"] + 1


def begin(conn, storage, streams: dict, cid: str, known: str | None, messages: list, state=None, replace: bool = False) -> Turn:
    """`known`: how many messages the page has. None: an older page, nothing is checked. `replace`: the last question again, for another answer."""
    settle(conn, storage, streams, cid)
    question, left_out = _typed(messages[-1])
    if question is not None and len(question) > MAX_QUESTION:
        raise Refused(413, "too_long", f"one message can have at most {MAX_QUESTION:,} characters")
    if conn.execute("SELECT 1 FROM chats WHERE id = ? AND kind != 'saved'", (cid,)).fetchone():
        brief.begin(conn, state, cid)
        turn = Turn(cid, 0, None, [], True)
        turn.brief = True
        return turn
    t = now()
    with tx(conn):
        chat = conn.execute("SELECT * FROM chats WHERE id = ? AND deleted = 0", (cid,)).fetchone()
        if chat is None:
            raise Refused(404, "chat_gone", "this chat was deleted")
        last = conn.execute("SELECT * FROM chat_messages WHERE chat_id = ? ORDER BY n DESC LIMIT 1", (cid,)).fetchone()
        if known is not None:
            if last is not None and last["state"] == "writing":
                raise Refused(409, "chat_busy", "an answer is still being written in this chat")
            if not known.isdecimal() or int(known) != length(conn, cid):
                raise Refused(409, "chat_changed", "this chat went on somewhere else. Load it again")
        if last is not None and _unanswered(last):
            conn.execute("DELETE FROM chat_messages WHERE chat_id = ? AND n >= ?", (cid, last["n"] - 1))
        elif replace:                                        # (an unanswered one is replaced anyway)
            before = last and conn.execute("SELECT text, left_out FROM chat_messages WHERE chat_id = ? AND n = ?", (cid, last["n"] - 1)).fetchone()
            if not before or last["state"] == "writing" or before["text"] is None or before["text"] != question or json.loads(before["left_out"] or "[]") != left_out:
                raise Refused(409, "chat_changed", "the last question of this chat is a different one. Load it again")
        n = conn.execute("SELECT COALESCE(MAX(n), -1) + 1 FROM chat_messages WHERE chat_id = ?", (cid,)).fetchone()[0]
        for i, role in enumerate(("user", "assistant")):
            conn.execute("INSERT INTO chat_messages(chat_id, n, role, state, at) VALUES (?,?,?,'writing',?)", (cid, n + i, role, t))
    turn = Turn(cid, n, question, left_out, bool(chat["goes_on"]))
    turn.replaces = replace and last is not None and not _unanswered(last)
    return turn


def attach(conn, turn: Turn, job_id: int | None, model: str, kind: str) -> None:
    """Somebody was asked. With a job: inside the transaction that makes it (jobs.on_created). If the chat was deleted in the meantime this raises, and
    with that there is no job either: its text would belong to nothing that could ever delete it."""
    if kind not in SAVED_KINDS:
        raise ValueError(kind)
    turn.job, n = job_id, turn.n
    if turn.replaces:                                        # not before: if nobody can be asked, the old answer is still there
        conn.execute("UPDATE chat_turns SET shared_at = NULL, shared_version = NULL WHERE job_id = (SELECT job_id FROM chat_messages WHERE chat_id = ? AND n = ?)", (turn.chat, n - 1))
        conn.execute("DELETE FROM chat_messages WHERE chat_id = ? AND n IN (?, ?)", (turn.chat, n - 2, n - 1))
        conn.execute("UPDATE chat_messages SET n = n - 2 WHERE chat_id = ? AND n = ?", (turn.chat, n))
        conn.execute("UPDATE chat_messages SET n = n - 2 WHERE chat_id = ? AND n = ?", (turn.chat, n + 1))
        n -= 2
    conn.execute("UPDATE chat_messages SET text = ?, left_out = ?, state = ?, model = ?, route = ? WHERE chat_id = ? AND n = ?",
                 (turn.question, json.dumps(turn.left_out) if turn.left_out else None, "done" if turn.question is not None else "not_saved", model, kind, turn.chat, n))
    if not conn.execute("UPDATE chat_messages SET job_id = ?, model = ?, route = ?, web = ? WHERE chat_id = ? AND n = ?",
                        (job_id, model, kind, json.dumps(turn.web, ensure_ascii=False) if turn.web else None, turn.chat, n + 1)).rowcount:
        raise Refused(404, "chat_gone", "this chat was deleted")
    conn.execute("UPDATE chats SET updated_at = ?, model = ?, auto_title = COALESCE(auto_title, ?) WHERE id = ?",
                 (now(), model, _title(turn.question), turn.chat))
    turn.n, turn.replaces, turn.asked = n, False, True


def hold(conn, turn: Turn, model: str, kind: str) -> None:
    """It takes a while until somebody is asked, because the web is searched first: the question is stored already, so that a restart doesn't lose it."""
    if not turn.replaces:
        conn.execute("UPDATE chat_messages SET text = ?, state = 'done', model = ?, route = ? WHERE chat_id = ? AND n = ? AND state = 'writing'", (turn.question, model, kind, turn.chat, turn.n))


def no_answer(conn, turn: Turn, model: str, kind: str, state: str, error: str | None) -> None:
    """Nobody could be asked, or it was stopped before. The question stays, without an answer; if it was to replace one, that one stays instead."""
    if turn.replaces:
        drop(conn, turn)
        return
    if not turn.asked:
        with tx(conn):
            attach(conn, turn, None, model, kind)
    if turn.job is None:                                     # a job has its own end
        heard_all(conn, turn, None, False, state, error)


def not_saved(conn, turn: Turn, model: str, kind: str) -> None:
    """It was answered by something whose text isn't saved. The chat shows that there was something."""
    if turn.brief:
        return
    with tx(conn):
        conn.execute("UPDATE chat_messages SET text = NULL, left_out = NULL, state = 'not_saved', model = ?, route = ?, job_id = NULL WHERE chat_id = ? AND n IN (?, ?)",
                     (model, kind, turn.chat, turn.n, turn.n + 1))
        conn.execute("UPDATE chats SET updated_at = ?, model = ? WHERE id = ?", (now(), model, turn.chat))


def drop(conn, turn: Turn) -> None:
    """Nobody could be asked: as if it never happened. Does nothing if somebody was."""
    with tx(conn):
        if conn.execute("SELECT 1 FROM chat_messages WHERE chat_id = ? AND n = ? AND state = 'writing'", (turn.chat, turn.n)).fetchone():
            conn.execute("DELETE FROM chat_messages WHERE chat_id = ? AND n IN (?, ?)", (turn.chat, turn.n, turn.n + 1))


def _title(question: str | None) -> str | None:
    words = " ".join((question or "").split())
    if len(words) <= AUTO_TITLE:
        return words or None
    cut = words[:AUTO_TITLE]
    return (cut.rsplit(" ", 1)[0] if " " in cut[AUTO_TITLE // 2:] else cut) + "…"


def stop(conn, streams: dict, job_id: int, reason: str) -> bool:
    """End an answer, and keep what was written of it."""
    buf = streams.get(job_id)
    if buf and buf["text"]:
        with tx(conn):
            conn.execute("UPDATE chat_messages SET text = ? WHERE job_id = ? AND state = 'writing'", (buf["text"], job_id))
    return bool(groups.cancel(conn, job_id, reason))


# ---------- answers of a provider ----------
BROKE_OFF = "the connection to the provider broke off"
PROVIDER_ERROR = "the provider reported an error while it wrote this"      # not its text: part of a key could be in it
# the last thing in a stream that the provider didn't finish. There is no [DONE] after it. The empty line first ends a message that was cut in two
BROKE_LINE = f"\ndata: {json.dumps({'choices': [], 'error': {'message': BROKE_OFF + ', so this answer is not complete', 'type': 'upstream_error', 'code': 'provider_broke_off'}})}\n\n".encode()


async def whole_lines(resp):
    """A provider's stream in whole lines, as it comes. If it breaks off, half a line is left out (nobody could read it) and the error goes on."""
    rest = b""
    async for piece in resp.aiter_bytes():           # decoded (gzip etc.): we don't forward content-encoding
        ready, end, rest = (rest + piece).rpartition(b"\n")
        if end:
            yield ready + end
        if len(rest) > MAX_ANSWER:                   # a line that never ends must not fill the memory
            yield rest
            rest = b""
    if rest:
        yield rest


def note_break(e: Exception) -> None:
    print(f"[gateway] a provider's stream broke off: {type(e).__name__}")       # never its text: an address or words of the chat could be in it


class Heard:
    """Puts together what an OpenAI-style stream says, from pieces that end anywhere."""

    def __init__(self):
        self.text, self.called, self.error, self._rest, self._n = [], False, False, b"", 0

    def hear(self, piece: bytes) -> str:
        *lines, self._rest = (self._rest + piece).split(b"\n")
        new = []
        for line in lines:
            if line.startswith(b"data:"):
                with contextlib.suppress(ValueError, AttributeError, TypeError, LookupError):        # [DONE], a count of tokens, or something we don't know
                    said = json.loads(line[5:])
                    self.error = self.error or bool(said.get("error"))
                    d = said["choices"][0].get("delta") or {}
                    self.called = self.called or bool(d.get("tool_calls"))
                    if isinstance(d.get("content"), str) and self._n < MAX_ANSWER:
                        new.append(d["content"][:MAX_ANSWER - self._n])
                        self._n += len(new[-1])
        self._rest = self._rest[-MAX_ANSWER:]
        self.text += new
        return "".join(new)


def heard_all(conn, turn: Turn, text: str | None, called: bool, state: str = "done", error: str | None = None) -> None:
    """The answer of a provider, as far as it came."""
    if not (text or "").strip() and not called:
        text, state, error = None, "stopped" if state == "stopped" else "failed", error or (None if state == "stopped" else "the model gave no answer")
    elif error:
        state = "stopped"                                    # what came stays
    with tx(conn):
        conn.execute("UPDATE chat_messages SET text = ?, left_out = ?, state = ?, error = ?, at = ? WHERE chat_id = ? AND n = ? AND state = 'writing' AND job_id IS NULL",
                     (text, json.dumps(["tool call"]) if called else None, state, error, now(), turn.chat, turn.n + 1))
        conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now(), turn.chat))


async def follow(state, turn: Turn, resp):
    """Pass a provider's stream on and store the answer. In a chat that goes on, it is read to the end also when nobody listens any more."""
    conn, pieces, heard, key = state.db.conn, asyncio.Queue(), Heard(), (turn.chat, turn.n)
    live = state.streams[key] = {"run": 0, "text": "", "state": "writing", "model": turn.model, "at": now(), "error": None, "left_out": []}
    left: list[float] = []

    began = False

    def end(text: str | None, called: bool, how: str = "done", error: str | None = None) -> None:
        if state.writers.get(turn.chat) is task:
            del state.writers[turn.chat]
        if not turn.brief:
            state.streams.pop(key, None)
            heard_all(conn, turn, text, called, how, error)
            return
        if how == "failed" and text:
            how = "stopped"                                  # as in heard_all: what came counts
        elif how == "done" and not text and not called:
            how, error = "failed", "the model gave no answer"
        live.update(text=text or "", state=how, error=error, left_out=["tool call"] if called else [], at=now())      # only in memory, and not for long
        asyncio.get_running_loop().call_later(brief.WAIT_S, lambda: state.streams.get(key) is live and state.streams.pop(key))

    async def read():
        nonlocal began
        began = True
        how: tuple = ("stopped",)
        try:
            async for piece in whole_lines(resp):
                live["text"] += heard.hear(piece)
                if not left:
                    pieces.put_nowait(piece)
                elif asyncio.get_running_loop().time() - left[0] > ALONE_MAX_S:
                    break
            else:
                how = ("failed", PROVIDER_ERROR) if heard.error else ("done",)
        except asyncio.CancelledError:                       # Stop, or the chat was deleted
            pass
        except Exception as e:
            how = ("failed", BROKE_OFF)
            note_break(e)
            pieces.put_nowait(BROKE_LINE)
        finally:
            pieces.put_nowait(None)
            end("".join(heard.text), heard.called, *how)
            with contextlib.suppress(Exception):
                await resp.aclose()

    def never_began(_):                                      # cancelled before its first step: then nothing in read() has run
        if not began:
            pieces.put_nowait(None)
            end(None, False, "stopped")
            asyncio.ensure_future(resp.aclose())
    task = asyncio.ensure_future(read())
    task.add_done_callback(never_began)
    state.writers[turn.chat] = task
    try:
        while (piece := await pieces.get()) is not None:
            yield piece
    finally:
        left.append(asyncio.get_running_loop().time())
        if not turn.goes_on and not task.done():
            task.cancel()
        elif turn.brief and not task.done():
            brief.left(state, turn.chat)
            watch = asyncio.ensure_future(_until_it_waited_enough(state, turn.chat, task))
            task.add_done_callback(lambda _: watch.cancel())


async def _until_it_waited_enough(state, cid: str, task) -> None:
    while not brief.waited_enough(state, cid):
        await asyncio.sleep(0.5)
    task.cancel()


def cut(state, cid: str) -> None:
    """From any thread: end the answer a provider is writing in this chat."""
    if task := state.writers.get(cid):
        task.get_loop().call_soon_threadsafe(task.cancel)


# ---------- answers of a job ----------
def settle(conn, storage, streams: dict, cid: str | None = None, job_id: int | None = None) -> int:
    """Answers whose job has ended go into their chat. Without `cid` and `job_id`: all there are (the sweeper, every second)."""
    only, args = ("AND m.chat_id = ?", (cid,)) if cid else ("AND m.job_id = ?", (job_id,)) if job_id else ("", ())
    done = 0
    for m in conn.execute("SELECT m.id, m.job_id FROM chat_messages m JOIN jobs j ON j.id = m.job_id WHERE m.state = 'writing' "
                          f"AND j.state IN ({ENDED}) {only}", args).fetchall():
        job = row(conn.execute("SELECT * FROM jobs WHERE id = ?", (m["job_id"],)).fetchone())
        result = storage.load_result(m["job_id"]) or {}
        message = result.get("message") or {}
        said, called = message.get("content"), json.dumps(["tool call"]) if message.get("tool_calls") else None
        text, state, error = None, "failed", None
        if job["state"] == "succeeded":
            text, state = (said or "", "done") if called or (isinstance(said, str) and said.strip()) else (None, "failed")
            error = None if state == "done" else "the model gave no answer"
        elif job["state"] == "cancelled":
            state = "stopped"
        else:
            error = shown.error(job["error"]) or "it didn't work"        # not what it says about someone's PC
        with tx(conn):
            if conn.execute("UPDATE chat_messages SET text = COALESCE(?, text), left_out = ?, state = ?, error = ?, worker_id = ?, at = ? WHERE id = ? AND state = 'writing'",
                            (text, called, state, error, job["worker_id"], job["finished_at"] or now(), m["id"])).rowcount:
                conn.execute("UPDATE chats SET updated_at = ? WHERE id = (SELECT chat_id FROM chat_messages WHERE id = ?)", (job["finished_at"] or now(), m["id"]))
                training.settle(conn, {**job, "result": result})
                done += 1
        streams.pop(m["job_id"], None)
    return done


# of a job j: nothing needs its text any more. Its copies (a second check, a backup of a slow one) have ended too
UNUSED = ("COALESCE(j.verification, '') != 'pending' AND NOT EXISTS (SELECT 1 FROM jobs o WHERE (o.verifies_job_id = j.id OR o.speculative_of = j.id) "
          f"AND o.state NOT IN ({ENDED}))")


def _clear_copies(conn, storage, job_id: int) -> None:
    """They hold the whole conversation as well, in the host's name."""
    for c in conn.execute("SELECT id FROM jobs WHERE verifies_job_id = ? OR speculative_of = ?", (job_id, job_id)).fetchall():
        jobs.clear_content(conn, storage, c["id"])


def clear(conn, storage) -> int:
    """The chat has the text: take it out of the jobs. Also out of jobs that were only tried (a fallback took over)."""
    ready = ("moved = 0 AND chat_id IN (SELECT chat_id FROM chat_messages) "
             f"AND (SELECT state FROM jobs WHERE id = job_id) IN ({ENDED}) "
             "AND NOT EXISTS (SELECT 1 FROM chat_messages m WHERE m.job_id = chat_turns.job_id AND m.state = 'writing')")
    if conn.execute(f"SELECT 1 FROM chat_turns WHERE {ready} LIMIT 1").fetchone():
        conn.execute(f"UPDATE chat_turns SET moved = 1 WHERE {ready}")
    done = 0
    for t in conn.execute("SELECT t.job_id FROM chat_turns t JOIN jobs j ON j.id = t.job_id WHERE t.moved = 1 AND j.finished_at < ? "
                          f"AND {UNUSED}",
                          (now() - HOLD_S,)).fetchall():
        _clear_copies(conn, storage, t["job_id"])
        jobs.clear_content(conn, storage, t["job_id"], keep_turn=True)
        conn.execute("UPDATE chat_turns SET moved = 2 WHERE job_id = ?", (t["job_id"],))
        done += 1
    return done


# ---------- reading ----------
def _line(conn, c) -> dict:
    return {"id": c["id"], "title": c["title"] or c["auto_title"] or "New chat", "updated_at": c["updated_at"] or c["created_at"], "model": c["model"],
            "shared": bool(conn.execute("SELECT 1 FROM chat_turns WHERE chat_id = ? AND shared_at IS NOT NULL LIMIT 1", (c["id"],)).fetchone()),
            "writing": bool(conn.execute("SELECT 1 FROM chat_messages WHERE chat_id = ? AND state = 'writing' LIMIT 1", (c["id"],)).fetchone())}


def own(conn, user_id: int, cid: str):
    c = conn.execute("SELECT * FROM chats WHERE id = ? AND user_id = ? AND deleted = 0", (cid, user_id)).fetchone()
    if c is None:
        raise HTTPException(404, "chat not found")
    return c


def messages(conn, cid: str, streams: dict) -> list[dict]:
    out = []
    for m in conn.execute("SELECT * FROM chat_messages WHERE chat_id = ? ORDER BY n", (cid,)):
        text = m["text"]
        web = json.loads(m["web"]) if m["web"] else None
        if m["state"] == "writing":
            text = (streams.get(m["job_id"] or (cid, m["n"] - 1)) or {}).get("text", "")
            web = web or (streams.get((cid, "web")) or {}).get("web") if m["role"] == "assistant" else None        # it searches at this moment
        out.append({"role": m["role"], "text": text, "state": m["state"], "model": m["model"], "at": m["at"], "error": m["error"],
                    "left_out": json.loads(m["left_out"]) if m["left_out"] else [],
                    "where": {"route": m["route"], "worker_id": m["worker_id"]} if m["role"] == "assistant" and m["route"] else None, **({"web": web} if web else {})})
    return out


def whole(conn, c, streams: dict) -> dict:
    w = conn.execute("SELECT job_id FROM chat_messages WHERE chat_id = ? AND state = 'writing' AND role = 'assistant' ORDER BY n DESC LIMIT 1", (c["id"],)).fetchone()      # (a provider's has no job)
    return {**_line(conn, c), "title_is_automatic": not c["title"], "created_at": c["created_at"], "length": length(conn, c["id"]),
            "may_be_shared": training.goes_on_shared(conn, c),
            "writing": {"job_id": w["job_id"]} if w and w["job_id"] else None, "messages": messages(conn, c["id"], streams)}


def after(cursor: str) -> tuple[float, int]:
    try:
        t, i = cursor.split(":", 1)
        return float(t), int(i)
    except ValueError:
        raise HTTPException(422, "not a cursor this server gave")


def _without_chat(conn, user_id: int) -> str:
    """Chat requests of this person that belong to no chat and to no agent run, and still have their text."""
    agents = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'agent_jobs'").fetchone()
    return (f"FROM jobs j WHERE user_id = {int(user_id)} AND type = 'chat' AND state IN ({ENDED}) AND verifies_job_id IS NULL AND json_extract(spec, '$.cleared') IS NULL "
            f"AND {UNUSED} "
            "AND id NOT IN (SELECT job_id FROM chat_turns)" + (" AND id NOT IN (SELECT job_id FROM agent_jobs)" if agents else ""))


def place() -> str:
    return "this_pc" if os.environ.get("SHANIDAR_PLACE") == "this_pc" else "server"


def modes() -> list[str]:
    return ["saved", "unsaved"] if place() == "this_pc" else ["saved", *brief.KINDS]       # on one's own PC "browser" would say the same as "saved"


class NewChat(BaseModel):
    share: bool = True
    mode: Literal["saved", "browser", "unsaved"] | None = None     # None: a page from before saved chats


class Change(BaseModel):
    title: str = Field(max_length=MAX_TITLE)


def register(app: FastAPI) -> None:
    user_dep = Depends(auth.current_user)

    def parts(request: Request):
        st = request.app.state
        return st.db.conn, st.storage, st.streams

    @app.get("/chats/info")
    def info(request: Request, user=user_dep):
        conn, *_ = parts(request)
        return {"place": place(), "saved_kinds": list(SAVED_KINDS), "modes": modes(), "web": websearch.service(),
                "chats": conn.execute("SELECT COUNT(*) FROM chats WHERE user_id = ? AND deleted = 0 AND id IN (SELECT chat_id FROM chat_messages)", (user["id"],)).fetchone()[0],
                "jobs_without_chat": conn.execute(f"SELECT COUNT(*) {_without_chat(conn, user['id'])}").fetchone()[0]}

    @app.get("/chats")
    def list_chats(request: Request, before: str | None = None, q: str = "", user=user_dep):
        conn, storage, streams = parts(request)
        t, i = after(before) if before else (1e18, 0)
        part = "%" + "".join(f"\\{c}" if c in "\\%_" else c for c in q.strip()[:MAX_TITLE]) + "%"
        rows = conn.execute("SELECT rowid AS i, *, COALESCE(updated_at, created_at) AS t FROM chats WHERE user_id = ? AND deleted = 0 AND id IN (SELECT chat_id FROM chat_messages) "
                            "AND (COALESCE(updated_at, created_at) < ? OR (COALESCE(updated_at, created_at) = ? AND rowid < ?)) "
                            "AND COALESCE(title, auto_title, 'New chat') LIKE ? ESCAPE '\\' ORDER BY t DESC, i DESC LIMIT ?", (user["id"], t, t, i, part, PAGE + 1)).fetchall()
        more, rows = len(rows) > PAGE, rows[:PAGE]
        return {"chats": [_line(conn, c) for c in rows], "next": f"{rows[-1]['t']!r}:{rows[-1]['i']}" if more else None}

    @app.get("/chats/{cid}")
    def one_chat(cid: str, request: Request, user=user_dep):
        conn, storage, streams = parts(request)
        if (c := own(conn, user["id"], cid))["kind"] != "saved":
            return brief.view(conn, storage, request.app.state, c)
        settle(conn, storage, streams, cid)
        return whole(conn, own(conn, user["id"], cid), streams)

    @app.post("/chats")
    def new_chat(body: NewChat, request: Request, user=user_dep):
        conn, *_ = parts(request)
        if body.mode and body.mode not in modes():
            raise HTTPException(422, "this kind of chat doesn't exist here")
        if body.mode in brief.KINDS:
            return brief.new(conn, user["id"], body.mode)
        out = training.open_chat(conn, user["id"], body.share)
        conn.execute("UPDATE chats SET goes_on = ? WHERE id = ?", (int(body.mode is not None), out["id"]))
        return {**out, "mode": "saved", "length": 0}

    @app.post("/chats/{cid}/stop")
    async def stop_answer(cid: str, request: Request, user=user_dep):
        conn, storage, streams = parts(request)
        c = own(conn, user["id"], cid)
        stopped = [brief.end(conn, cid, "stopped by you")] if c["kind"] != "saved" else [stop(conn, streams, m["job_id"], "stopped by you") for m in conn.execute(
            "SELECT job_id FROM chat_messages WHERE chat_id = ? AND state = 'writing' AND job_id IS NOT NULL", (cid,)).fetchall()]
        settle(conn, storage, streams, cid)
        if task := request.app.state.writers.get(cid):
            task.cancel()
            stopped.append(bool((await asyncio.wait({task}, timeout=5))[0]))
        return {"stopped": any(stopped)}

    @app.patch("/chats/{cid}")
    def rename(cid: str, body: Change, request: Request, user=user_dep):
        conn, *_ = parts(request)
        if own(conn, user["id"], cid)["kind"] != "saved":
            raise HTTPException(409, "this chat isn't kept here, so it has no title")
        conn.execute("UPDATE chats SET title = ? WHERE id = ?", (" ".join(body.title.split()) or None, cid))
        return _line(conn, own(conn, user["id"], cid))

    @app.delete("/chats/{cid}")
    def remove_chat(cid: str, request: Request, user=user_dep):
        conn, storage, _ = parts(request)
        out = training.delete_chat(conn, storage, user["id"], cid)
        cut(request.app.state, cid)
        request.app.state.streams.pop((cid, 0), None)
        request.app.state.streams.pop((cid, "web"), None)
        return out

    @app.delete("/chats")
    def remove_all(request: Request, confirm: str = "", jobs_without_chat: bool = False, user=user_dep):
        conn, storage, _ = parts(request)
        if confirm != "all":
            raise HTTPException(422, "this deletes all your chats: repeat it with confirm=all")
        n = shown = 0
        for c in conn.execute("SELECT id, id IN (SELECT chat_id FROM chat_messages) AS listed FROM chats WHERE user_id = ? AND deleted = 0 AND kind = 'saved'", (user["id"],)).fetchall():
            try:
                training.delete_chat(conn, storage, user["id"], c["id"])
            except HTTPException:
                continue                                     # deleted in another tab at this moment
            cut(request.app.state, c["id"])
            shown += c["listed"]
        if jobs_without_chat:
            for j in conn.execute(f"SELECT id {_without_chat(conn, user['id'])}").fetchall():
                _clear_copies(conn, storage, j["id"])
                jobs.clear_content(conn, storage, j["id"])
                n += 1
        return {"deleted": shown, "deleted_jobs": n}


def sweep(conn, storage, streams: dict, state=None) -> None:
    if state is not None:
        brief.sweep(conn, storage, state)
    for m in conn.execute("SELECT m.job_id FROM chat_messages m JOIN jobs j ON j.id = m.job_id WHERE m.state = 'writing' AND j.state = 'queued' AND j.queued_at < ?",
                          (now() - WAIT_MAX_S,)).fetchall():
        stop(conn, streams, m["job_id"], "no computer was free for an hour")
    settle(conn, storage, streams)
    clear(conn, storage)
