"""An answer with the web in a chat: the server searches and reads (shanidar/web), then the model is asked as always, with the texts in front of the question.

Where the text of such a question is, and when it goes:
  * the search words and what was opened (number, title, address)   the saved chat. In a chat that isn't kept: only in memory, st.streams[(chat, "web")]
  * the texts of the pages                                          in memory while they are read, then only in the job that answers, which loses its text like every job
  * the small job that makes the words                              has only what the person typed. It is cleared as soon as it has ended, and isn't counted
The computer that answers never searches or opens anything.

  POST /web/words   {"model", "messages"} -> {"words"}: proposes search words, never searches"""
import asyncio
import contextlib
import json
import threading
from contextvars import ContextVar

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from shanidar import fitting
from shanidar.coordinator import auth, brief, chats, contexts, jobs, providers, training, websearch
from shanidar.coordinator.db import now
from shanidar.web import ask, library
from shanidar.web.fetch import Fetcher, Unread

AT_ONCE = 6                                  # questions that search at the same time: side.MOST threads are enough for so many
WORDS_S = 60.0                               # so long the model may take to make the words. After that they come from the question
REASONS = {"limit": "limit", "key": "key", "busy": "busy"}                      # everything else: unreachable
SAYS = {"unreachable": "the search service can't be reached, so nothing was searched", "busy": "the search service is too busy right now, so nothing was searched",
        "limit": "the searches are used up, so nothing was searched", "key": "the search service refused the key, so nothing was searched"}
helps: ContextVar = ContextVar("helps", default=False)       # this model call only makes search words: it isn't counted (gateway.py)
fetcher = Fetcher()


class Room:
    """How many search right now. A place is given back when the thread has ended, not when nobody waits for it any more."""

    def __init__(self, most: int):
        self._free = threading.BoundedSemaphore(most)

    async def take(self, seconds: float = 15.0) -> None:
        for _ in range(int(seconds / 0.1)):
            if self._free.acquire(blocking=False):
                return
            await asyncio.sleep(0.1)
        raise Unread("busy")

    def give(self) -> None:
        self._free.release()


room = Room(AT_ONCE)


# ---------- what the page is told ----------
def _page(p: ask.Opened, state: bool = True) -> dict:
    return {"n": p.n, "title": p.title, "url": p.url, **({"state": p.state} if state else {}), **({"summary": True} if p.summary_only else {}), **({"license": p.licence} if p.licence else {})}


def told(state: str, g: ask.Gathered, reason: str | None = None) -> dict:
    return {"state": state, "words": g.words, "pages": [_page(p) for p in g.pages], **({"result": g.result} if g.result else {}), **({"reason": reason} if reason else {}),
            **({"missed": g.missed} if g.missed else {})}


def kept(g: ask.Gathered) -> dict:
    """For a saved chat: pages we opened ourselves, and of the others only how many they were."""
    return {"name": (websearch.service() or {}).get("name"), "words": g.words, "pages": [_page(p, False) for p in g.read], "result": g.result,
            **({"unread": n} if (n := len(g.pages) - len(g.read)) else {})}


# ---------- the words ----------
def typed(messages: list) -> list[str]:
    """What the person wrote, and nothing else of the conversation."""
    return [t for m in messages if isinstance(m, dict) and m.get("role") == "user" and (t := chats._typed(m)[0]) and t.strip()]


async def words_for(app, user: dict, model: str, said: list[str], cid: str | None) -> str:
    from shanidar.coordinator import agents
    conn, st, stop, made = app.state.db.conn, app.state.storage, asyncio.Event(), []

    def belongs(job_id: int) -> None:                        # inside the transaction that makes it: deleting the chat finds it
        if cid:
            if not conn.execute("SELECT 1 FROM chats WHERE id = ? AND deleted = 0", (cid,)).fetchone():
                raise chats.Refused(404, "chat_gone", "this chat is gone")
            training.note(conn, cid, job_id, False)
            conn.execute("UPDATE chat_turns SET helps = 1 WHERE job_id = ?", (job_id,))
        made.append(job_id)
    a, b = jobs.on_created.set(belongs), helps.set(True)
    try:
        call = asyncio.ensure_future(agents.call_model(app, user, model, ask.words_prompt(said), None, stop, extra_body={"temperature": 0, "max_tokens": 300}))
    finally:
        jobs.on_created.reset(a)
        helps.reset(b)
    call.add_done_callback(lambda c: (c.cancelled() or c.exception(), [_forget(conn, st, j) for j in made]))
    answer = None
    try:
        if call in (await asyncio.wait({call}, timeout=WORDS_S))[0] and not call.exception():
            answer = ((call.result()[0] or {}).get("choices") or [{}])[0].get("message", {}).get("content")
    finally:
        stop.set()                                           # for the gateway the caller has gone: the job is cancelled, and then forgotten
    return ask.words_from(answer if isinstance(answer, str) else None, said[-1])


def _forget(conn, storage, job_id: int) -> None:
    """If a second computer still checks it, the usual ways clear it later (brief.py, chats.clear)."""
    if conn.execute(f"SELECT 1 FROM jobs j WHERE j.id = ? AND j.state IN ({chats.ENDED}) AND {chats.UNUSED}", (job_id,)).fetchone():
        chats._clear_copies(conn, storage, job_id)
        jobs.clear_content(conn, storage, job_id)


# ---------- searching ----------
async def _gather(words: str, question: str, most: int, tell) -> ask.Gathered:
    """ask.gather in a thread of its own. If nobody waits any more, it ends by itself and its texts with it."""
    await room.take()
    loop, out = asyncio.get_running_loop(), asyncio.get_running_loop().create_future()

    def back(do, *args) -> None:
        with contextlib.suppress(RuntimeError):              # the server was stopped
            loop.call_soon_threadsafe(do, *args)

    def end(got, error) -> None:
        if not out.done():
            out.set_exception(error) if error else out.set_result(got)

    def work() -> None:
        got = error = None
        try:
            got = ask.gather(words, question, most, fetcher, lambda g: back(tell, told("reading", g)), library)
        except Exception as e:
            error = e if isinstance(e, Unread) else Unread("unreadable")
        finally:
            room.give()
        back(end, got, error)
    try:
        threading.Thread(target=work, daemon=True, name="web search").start()
    except BaseException:
        room.give()
        raise
    return await out


def _messages(messages: list, g: ask.Gathered, question: str, most: int) -> list:
    """What the model is asked. Without pages: what it would have been asked anyway."""
    if not g.read:
        return messages
    system, last = ask.answer_prompt([question], g)
    own = [m["content"] for m in messages if isinstance(m, dict) and m.get("role") == "system" and isinstance(m.get("content"), str)]
    if own:
        system["content"] += "\n\n" + "\n".join(own)
    before, left = [], most
    for m in reversed(messages[:-1]):                        # what was said last, as far as there is room
        text = m.get("content") if isinstance(m, dict) and m.get("role") in ("user", "assistant") else None
        if not isinstance(text, str) or not text or fitting.weight(text) > left:
            break
        left -= fitting.weight(text)
        before.insert(0, {"role": m["role"], "content": text})
    while before and before[0]["role"] != "user":
        before.pop(0)
    parts = messages[-1].get("content")
    if isinstance(parts, list) and (other := [p for p in parts if not (isinstance(p, dict) and p.get("type") == "text")]):
        last["content"] = [{"type": "text", "text": last["content"]}, *other]
    return [system, *before, last]


# ---------- one question ----------
class Question:
    """From the question to the moment the model is asked. In a task of its own, so that a saved chat gets its answer also when the page is closed."""

    def __init__(self, request: Request, user: dict, body: dict, chain: list[str], words: str | None, ask_model):
        self.request, self.user, self.body, self.chain, self.words, self.ask_model = request, user, body, chain, words, ask_model
        self.st, self.conn, self.turn = request.app.state, request.app.state.db.conn, getattr(request.state, "turn", None)
        self.cid, said = self.turn.chat if self.turn else None, typed(body["messages"])
        self.question = said[-1] if said else ""
        ctx = contexts.known(self.conn, user["id"], chain[0], False) or contexts.assumed(chain[0])
        self.history = min(4000, fitting.room(ctx, fitting.TOKENS_PER_CHAR) // 5)
        self.most = ask.room(ctx, fitting.TOKENS_PER_CHAR, fitting.weight(self.question) + self.history)          # raises NoRoom
        self.typed, self.told, self.g = said, asyncio.Queue(), ask.Gathered(words or "")
        self.answer, self.taken, self.gone = None, False, False
        self.key, self.how, self.live = (self.cid, "web"), None, {}         # live: for a page that lost its connection

    def tell(self, what: dict) -> None:
        self.told.put_nowait(what)
        self.live["web"] = what

    async def prepare(self) -> None:
        """Afterwards self.answer is what the gateway answers. Raises Unread if nothing could be searched."""
        if self.words is None:
            self.g.words = await words_for(self.request.app, self.user, self.chain[0], self.typed, self.cid)
        self.tell(told("searching", self.g))
        if self.g.words:
            self.g = await _gather(self.g.words, self.question, self.most, self.tell)
        else:
            self.g.result = "nothing_found"
        if self.turn:
            self.turn.web = kept(self.g)
        self.tell(told("done", self.g))
        self.body["messages"] = _messages(self.body["messages"], self.g, self.question, self.history)
        self.g = ask.without_text(self.g)                    # from here on the texts are only in what the model is asked
        self.answer = await self.ask_model(self.body)
        self.body = {}
        self.live.update(state="asked", at=now())

    def start(self) -> asyncio.Task:
        self.live = {"run": 0, "text": "", "state": "writing", "model": self.chain[0], "at": now(), "error": None, "web": told("searching", self.g)}
        if self.cid:
            self.st.streams[self.key] = self.live
        if self.turn and not self.turn.brief:
            chats.hold(self.conn, self.turn, self.chain[0], providers.route(self.chain[0]).kind)
        task = asyncio.ensure_future(self._run())
        if self.cid:
            self.st.writers[self.cid] = task                 # Stop, and deleting the chat, end it
        return task

    async def _run(self) -> None:
        how = None
        try:
            await self.prepare()
            if self.answer.status_code >= 400:
                how = ("failed", self._error())
        except asyncio.CancelledError:
            how = ("stopped", None)
        except Unread as e:
            reason = REASONS.get(e.why, "unreachable")
            how = ("failed", SAYS[reason])
            self.tell(told("failed", self.g, reason))
        except chats.Refused as e:                           # the chat was deleted at this moment
            how = ("failed", str(e))
        except Exception as e:
            print(f"[web] a question failed: {type(e).__name__}")        # never its text
            how = ("failed", "it didn't work")
        finally:
            if self.cid and self.st.writers.get(self.cid) is asyncio.current_task():
                del self.st.writers[self.cid]
            if how:
                self._ended(*how)
            if self.cid and not self.turn.brief and self.st.streams.get(self.key) is self.live:
                del self.st.streams[self.key]                # the chat has it now
            self.how = how
            self.told.put_nowait(None)
        if self.gone and self.answer is not None and not self.taken and not how:
            await self.drain()

    def _error(self) -> str:
        with contextlib.suppress(Exception):
            return str(json.loads(self.answer.body)["error"]["message"])[:500]
        return "the model couldn't be asked"

    def _ended(self, state: str, error: str | None) -> None:
        """No answer came of it. In a saved chat the question stays; if it was to replace an answer, that one does."""
        self.live.update(state=state, error=error, at=now())
        if self.turn and not self.turn.brief:
            with contextlib.suppress(chats.Refused):
                chats.no_answer(self.conn, self.turn, self.chain[0], providers.route(self.chain[0]).kind, state, error)

    async def drain(self) -> None:
        """The page has gone. What the gateway does then, it does while its stream is read: the answer goes into the chat, or waits for the page a little."""
        self.taken = True
        if it := getattr(self.answer, "body_iterator", None):
            async for _ in it:
                pass

    # ---- the two ways to answer
    async def stream(self):
        task = self.start()
        try:
            while (what := await self.told.get()) is not None:
                yield f"data: {json.dumps({'choices': [], 'shanidar_web': what})}\n\n"
            if self.how:
                if self.how[0] == "failed" and self.live["web"]["state"] != "failed":             # not the search, but what came after it
                    yield f"data: {json.dumps({'error': {'message': self.how[1], 'type': 'server_error'}})}\n\n"
                return
            self.taken, it = True, self.answer.body_iterator
            try:
                async for piece in it:
                    yield piece
            finally:
                await it.aclose()
        finally:
            self.gone = True
            if not task.done():
                if not (self.turn and self.turn.goes_on):
                    task.cancel()
                elif self.turn.brief:
                    brief.left(self.st, self.cid)
                    watch = asyncio.ensure_future(chats._until_it_waited_enough(self.st, self.cid, task))
                    task.add_done_callback(lambda _: watch.cancel())
            elif self.answer is not None and not self.taken and not self.how:
                asyncio.ensure_future(self.drain())

    async def whole(self):
        await self.start()
        if self.how:
            last = None
            while not self.told.empty():
                last = self.told.get_nowait() or last
            if self.answer is not None:
                return self.answer
            reason = (last or {}).get("reason")
            return JSONResponse({"error": {"message": self.how[1] or "stopped", "type": "web_failed" if reason else "server_error", "code": 503, "reason": reason}}, status_code=503)
        data = json.loads(self.answer.body)
        if isinstance(data, dict):
            data["shanidar_web"] = told("done", self.g)
        return JSONResponse(data, status_code=self.answer.status_code, headers={k: v for k, v in self.answer.headers.items() if k.startswith("x-shanidar")})


async def answer(request: Request, user: dict, body: dict, chain: list[str], words: str | None, ask_model):
    """For the gateway, when everything else has been checked. `ask_model(body)` asks the model as without the web."""
    q = Question(request, user, body, chain, words, ask_model)
    return StreamingResponse(q.stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}) if body.get("stream") else await q.whole()


def check(conn, user: dict, body: dict, chain: list[str]) -> None:
    """Before anything is searched or written down: what would make it fail for certain. Raises websearch.Refused."""
    from shanidar.coordinator import gateway
    said = typed(body["messages"])
    if not said or not typed(body["messages"][-1:]):
        raise websearch.Refused(400, "invalid_request_error", "the web needs a question in words")
    if body.get("tools"):
        raise websearch.Refused(400, "invalid_request_error", "the web can't be used together with tools")
    if providers.route(chain[0]).kind == providers.COMMUNITY and len(chain) == 1:
        try:
            gateway.check_free_quota(conn, user)
        except HTTPException as e:
            raise websearch.Refused(429, "rate_limit_exceeded", e.detail) from None
    ctx = contexts.known(conn, user["id"], chain[0], False) or contexts.assumed(chain[0])
    try:
        ask.room(ctx, fitting.TOKENS_PER_CHAR, fitting.weight(said[-1]) + min(4000, fitting.room(ctx, fitting.TOKENS_PER_CHAR) // 5))
    except ask.NoRoom:
        raise websearch.Refused(409, "web_no_room", "this model takes in too little text at once for the web with this question") from None


def register(app: FastAPI) -> None:
    @app.post("/web/words")
    async def propose(request: Request, user=Depends(auth.current_user)):
        from shanidar.coordinator import gateway
        no = gateway._oai_error
        try:
            body = await request.json()
            model, messages = body["model"], body["messages"]
            if not isinstance(model, str) or not isinstance(messages, list) or not typed(messages[-1:]):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            return no(400, "model, and messages that end with a question in words")
        conn, named = request.app.state.db.conn, request.headers.get(training.CHAT_HEADER)
        cid = training.own_chat(conn, named, user["id"])
        if named and not cid:
            return no(404, "this chat is gone: open a new one", "chat_gone")
        websearch.note(conn, cid, True, body.get("documents") is True or websearch.has_files(messages))
        if model.startswith("knowledge:"):
            e = websearch.not_with_knowledge()
            return no(e.status, str(e), e.kind)
        if websearch.service() is None:
            return no(503, "this server can't search the web", "web_off")
        try:
            return {"words": await words_for(request.app, user, model, typed(messages), cid)}
        except chats.Refused as e:
            return no(e.status, str(e), e.kind)
