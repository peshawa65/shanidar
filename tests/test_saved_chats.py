"""Saved chats: everything that was said is there again, once, and only for its owner. And gone when it is deleted, whatever happens in between."""
import asyncio
import json
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from test_training import Env, e                             # noqa: F401  (a group with two PCs that answer, and dana)

from shanidar.coordinator import chats, jobs, training
from shanidar.coordinator.app import create_app
from shanidar.coordinator.db import now

M = "community/gemma3:4b"


def open_chat(e, who=None, **body):
    return e.c.post("/chats", json={"mode": "saved", **body}, headers=who or e.dana).json()["id"]


def ask(e, cid, messages, known=None, model=M, who=None, **more):
    return e.c.post("/v1/chat/completions", json={"model": model, "messages": messages, **more},
                    headers={**(who or e.dana), "X-Shanidar-Chat": cid, **({} if known is None else {"X-Shanidar-Chat-Length": str(known)})})


def get(e, cid, who=None):
    return e.c.get(f"/chats/{cid}", headers=who or e.dana)


def u(text):
    return {"role": "user", "content": text}


def texts(chat):
    return [(m["role"], m["text"], m["state"]) for m in chat["messages"]]


def sweep(e, later=3600.0, monkeypatch=None):
    """What the server does every second, and some time later."""
    chats.sweep(e.db, e.st, e.c.app.state.streams)
    e.db.execute("UPDATE jobs SET finished_at = finished_at - ? WHERE finished_at IS NOT NULL", (later,))
    chats.sweep(e.db, e.st, e.c.app.state.streams)


def in_jobs(e, word):
    """Is this word still in any job: its question, answer, log, error, events?"""
    found = [r["id"] for r in e.db.execute("SELECT id FROM jobs WHERE spec LIKE ? OR error LIKE ?", (f"%{word}%",) * 2)]
    found += [r["id"] for r in e.db.execute("SELECT id FROM events WHERE detail LIKE ?", (f"%{word}%",))]
    return found + [str(p) for p in (e.st.root / "jobs").rglob("*") if p.is_file() and word.encode() in p.read_bytes()]


def waits_for(test, seconds=10):
    end = time.monotonic() + seconds
    while not test():
        assert time.monotonic() < end, "it never happened"
        time.sleep(0.05)


# ---- from the first word to the last ---------------------------------------------------------------------------------------
def test_a_chat_from_beginning_to_end(e):
    info = e.c.get("/chats/info", headers=e.dana).json()
    assert info == {"place": "server", "web": {"name": "Wikipedia and research papers", "left": None, "general": False}, "saved_kinds": ["community", "local", "provider"], "modes": ["saved", "browser", "unsaved"], "chats": 0, "jobs_without_chat": 0}
    cid, h = open_chat(e), []
    assert e.c.get("/chats", headers=e.dana).json() == {"chats": [], "next": None}                     # opened, but nothing said
    assert e.talk(cid, h, "What  is a\ncave? " + "Zimtstern " * 20) is False
    assert e.talk(cid, h, "And a hill?") is False
    c = get(e, cid).json()
    assert texts(c) == [(m["role"], m["content"], "done") for m in h] and c["length"] == 4 and c["writing"] is None
    assert c["title"] == "What is a cave? Zimtstern Zimtstern Zimtstern Zimtstern…" and c["title_is_automatic"]
    assert c["messages"][0]["where"] is None and c["messages"][1]["where"] == {"route": "community", "worker_id": c["messages"][1]["where"]["worker_id"]}
    sweep(e)
    assert in_jobs(e, "Zimtstern") == [] and in_jobs(e, "hill") == []                                   # the text is in one place now
    assert get(e, cid).json() == c
    assert e.talk(cid, h, "Go on") is False and texts(get(e, cid).json())[-1] == ("assistant", "About: Go on", "done")
    line = e.c.patch(f"/chats/{cid}", json={"title": "  My   cave "}, headers=e.dana).json()
    assert line["title"] == "My cave" and e.c.get("/chats?q=CAVE", headers=e.dana).json()["chats"] == [line] and e.c.get("/chats?q=%25", headers=e.dana).json()["chats"] == []
    assert e.c.patch(f"/chats/{cid}", json={"title": ""}, headers=e.dana).json()["title"].startswith("What is a cave?")
    assert e.c.patch(f"/chats/{cid}", json={"title": "x" * 121}, headers=e.dana).status_code == 422
    assert e.c.delete(f"/chats/{cid}", headers=e.dana).json()["deleted"]
    assert get(e, cid).status_code == 404 and e.db.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0] == 0 and in_jobs(e, "Go on") == []


def test_nobody_elses_chat(e):
    cid = open_chat(e)
    e.talk(cid, [], "secret")
    other = e.join("karwan")
    for who in (other, e.admin):
        assert e.c.get("/chats", headers=who).json()["chats"] == []
        for r in (get(e, cid, who), e.c.patch(f"/chats/{cid}", json={"title": "x"}, headers=who), e.c.post(f"/chats/{cid}/stop", headers=who), e.c.delete(f"/chats/{cid}", headers=who)):
            assert r.status_code == 404 and "secret" not in r.text
        r = ask(e, cid, [u("MINE")], who=who)
        assert r.status_code == 404 and r.json()["error"]["type"] == "chat_gone" and in_jobs(e, "MINE") == []
        assert e.c.delete("/chats?confirm=all&jobs_without_chat=true", headers=who).json()["deleted"] == 0
        assert "secret" not in e.c.get("/history/saved-chats", headers=who).text
    assert texts(get(e, cid).json())[0][1] == "secret" and get(e, cid).json()["length"] == 2


def test_the_list_in_pages(e):
    cid = open_chat(e)
    e.talk(cid, [], "hi")
    uid = e.db.execute("SELECT user_id FROM chats").fetchone()[0]
    for i in range(120):                                                                                # some at the very same time
        e.db.execute("INSERT INTO chats(id, user_id, created_at, updated_at, auto_title) VALUES (?,?,?,?,?)", (f"c{i}", uid, 1000 + i // 7, 1000 + i // 7, f"no {i}"))
        e.db.execute("INSERT INTO chat_messages(chat_id, n, role, text, state, at) VALUES (?,0,'user','x','done',1)", (f"c{i}",))
    seen, cur = [], None
    for _ in range(9):
        r = e.c.get("/chats", params={"before": cur} if cur else {}, headers=e.dana).json()
        seen += [c["id"] for c in r["chats"]]
        assert len(r["chats"]) <= chats.PAGE
        cur = r["next"]
        if not cur:
            break
    assert len(seen) == len(set(seen)) == 121 and seen[0] == cid and seen[1] == "c119"
    assert e.c.get("/chats?before=nonsense", headers=e.dana).status_code == 422


# ---- two tabs, a page that closes, Stop ---------------------------------------------------------------------------------------
def test_two_tabs(e):
    cid = open_chat(e)
    assert ask(e, cid, [u("one")], 0).status_code == 200
    r = ask(e, cid, [u("other tab")], 0)
    assert r.status_code == 409 and r.json()["error"]["type"] == "chat_changed" and get(e, cid).json()["length"] == 2 and "other tab" not in get(e, cid).text
    for bad in ("x", "-1", "²"):
        r = e.c.post("/v1/chat/completions", json={"model": M, "messages": [u("x")]}, headers=[*e.dana.items(), ("X-Shanidar-Chat", cid), ("X-Shanidar-Chat-Length", bad.encode())])
        assert r.status_code == 409
    e.hold.set()
    turn = chats.begin(e.db, e.st, {}, cid, "2", [u("two")])
    r = ask(e, cid, [u("three")], 2)
    assert r.status_code == 409 and r.json()["error"]["type"] == "chat_busy"
    chats.drop(e.db, turn)
    e.hold.clear()
    assert ask(e, cid, [u("three")], 2).status_code == 200 and get(e, cid).json()["length"] == 4


def started(e, cid, goes_on=True, streams=None):
    """A question whose answer is being written, without a page that waits for it."""
    user = dict(e.db.execute("SELECT * FROM users WHERE name = 'dana'").fetchone())
    turn = chats.begin(e.db, e.st, {}, cid, None, [u("long question")])
    token = jobs.on_created.set(lambda j: (chats.attach(e.db, turn, j, M, "community"), training.note(e.db, cid, j, False)))
    try:
        job = jobs.create_job(e.db, user, "chat", {"model": "gemma3:4b", "messages": [u("long question")]}, {"model": "gemma3:4b"}, "public")
    finally:
        jobs.on_created.reset(token)
    return job["id"]


def test_the_answer_goes_on_without_the_page(e):
    e.hold.set()
    cid = open_chat(e)
    job = started(e, cid)
    c = get(e, cid).json()
    assert c["writing"] == {"job_id": job} and c["length"] == 0 and texts(c) == [("user", "long question", "done"), ("assistant", "", "writing")]
    assert e.c.get("/chats", headers=e.dana).json()["chats"][0]["writing"] is True
    e.hold.clear()
    waits_for(lambda: e.db.execute("SELECT state FROM jobs WHERE id = ?", (job,)).fetchone()[0] == "succeeded")
    waits_for(lambda: texts(get(e, cid).json())[-1] == ("assistant", "About: long question", "done"))


def test_stop_keeps_what_was_written(e):
    e.hold.set()
    cid = open_chat(e)
    job = started(e, cid)
    e.c.app.state.streams[job] = {"run": 1, "text": "Half an ans"}
    assert texts(get(e, cid).json())[-1] == ("assistant", "Half an ans", "writing")
    assert e.c.post(f"/chats/{cid}/stop", headers=e.dana).json() == {"stopped": True}
    c = get(e, cid).json()
    assert texts(c)[-1] == ("assistant", "Half an ans", "stopped") and c["length"] == 2 and c["writing"] is None
    assert e.db.execute("SELECT state FROM jobs WHERE id = ?", (job,)).fetchone()[0] == "cancelled" and e.c.post(f"/chats/{cid}/stop", headers=e.dana).json() == {"stopped": False}
    e.hold.clear()


def test_a_question_without_an_answer_is_kept_until_the_next_one(e):
    e.hold.set()
    cid = open_chat(e)
    started(e, cid)
    e.c.post(f"/chats/{cid}/stop", headers=e.dana)
    c = get(e, cid).json()
    assert texts(c) == [("user", "long question", "done"), ("assistant", None, "stopped")] and c["length"] == 0
    e.hold.clear()
    assert ask(e, cid, [u("again")], 0).status_code == 200
    assert texts(get(e, cid).json()) == [("user", "again", "done"), ("assistant", "About: again", "done")]
    sweep(e)
    assert in_jobs(e, "long question") == []                                                            # also that of the one that was replaced


def test_it_never_waits_for_ever(e):
    e.leave()                                                                                          # no computer any more
    cid = open_chat(e)
    job = started(e, cid)
    chats.sweep(e.db, e.st, {})
    assert get(e, cid).json()["writing"] == {"job_id": job}
    e.db.execute("UPDATE jobs SET queued_at = queued_at - 4000")
    chats.sweep(e.db, e.st, {})
    assert get(e, cid).json()["writing"] is None and texts(get(e, cid).json())[-1][2] == "stopped"


# ---- what isn't saved -----------------------------------------------------------------------------------------------------------
def test_chats_with_your_own_key(e):
    e.agree()
    cid, h = open_chat(e), []
    e.talk(cid, h, "first")
    r = ask(e, cid, [*h, u("plain")], 2, "openai/gpt-4o-mini")
    assert r.status_code == 200
    r = ask(e, cid, [u("streamed")], 4, "openai/gpt-4o-mini", stream=True)
    assert "Hi" in r.text and "[DONE]" in r.text
    c = get(e, cid).json()
    assert texts(c)[2:] == [("user", "plain", "done"), ("assistant", "Hi from gpt-4o-mini", "done"), ("user", "streamed", "done"), ("assistant", "Hi there", "done")]
    assert c["length"] == 6 and c["messages"][3]["where"] == {"route": "provider", "worker_id": None} and c["model"] == "openai/gpt-4o-mini" and c["writing"] is None
    assert c["may_be_shared"] is False and e.marks() == 1 and e.c.app.state.writers == {} and e.c.app.state.streams == {}                # never shared for training


def test_the_rule_is_in_one_place(e):
    with pytest.raises(ValueError):
        chats.attach(e.db, chats.Turn("x", 0, "q", [], True), 1, "m", "documents")


def test_a_fallback_to_your_own_key(e):
    """A computer was asked first, so a job has the question for a while."""
    e.leave()
    e.db.execute("UPDATE workers SET state = 'online', last_seen = ?", (now(),))
    cid = open_chat(e)
    r = ask(e, cid, [u("FALLQUESTION")], 0, fallback=["openai/gpt-4o-mini"], fallback_allow_less_private=True, fallback_wait_s=0.3)
    assert r.status_code == 200, r.text
    c = get(e, cid).json()
    assert texts(c) == [("user", "FALLQUESTION", "done"), ("assistant", "Hi from gpt-4o-mini", "done")] and c["messages"][1]["where"]["route"] == "provider"
    sweep(e)
    assert in_jobs(e, "FALLQUESTION") == []


class Slow(httpx.AsyncByteStream):
    """A provider that writes one piece, then waits."""

    def __init__(self, go, broken=False):
        self.go, self.broken, self.closed = go, broken, False

    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"content":"Half"}}]}\n\ndata: {"choi'
        while not self.go.is_set():
            await asyncio.sleep(0.02)
        if self.broken:
            raise httpx.ReadError("gone")
        yield 'ces":[{"delta":{"content":" and hälf"}}]}\n\ndata: [DONE]\n\n'.encode()

    async def aclose(self):
        self.closed = True


def leaves(e, cid, goes, body=None):
    """A page that closes as soon as `goes` says so (as in test_disconnect)."""
    async def go():
        msgs = [{"type": "http.request", "body": json.dumps(body or {"model": "openai/gpt-4o-mini", "stream": True, "messages": [u("slow one")]}).encode()}]

        async def receive():
            if msgs:
                return msgs.pop(0)
            while not goes():
                await asyncio.sleep(0.02)
            return {"type": "http.disconnect"}

        async def send(m):
            pass
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
                 "query_string": b"", "root_path": "", "server": ("t", 80), "client": ("t", 1),
                 "headers": [(b"authorization", e.dana["Authorization"].encode()), (b"x-shanidar-chat", cid.encode())]}
        await asyncio.wait_for(e.c.app(scope, receive, send), 15)
    e.c.portal.call(go)


def provider(e, **k):
    s = Slow(threading.Event(), **k)
    e.c.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=s)))
    return s


def half(e, cid):
    return lambda: (e.c.app.state.streams.get((cid, 0)) or {}).get("text") == "Half"


def test_a_providers_answer_goes_on_without_the_page(e):
    s, cid = provider(e), open_chat(e)
    leaves(e, cid, half(e, cid))
    c = get(e, cid).json()
    assert texts(c)[-1] == ("assistant", "Half", "writing") and c["writing"] is None             # no job to follow: the page asks again
    assert ask(e, cid, [u("x")], 0).json()["error"]["type"] == "chat_busy"
    s.go.set()
    waits_for(lambda: texts(get(e, cid).json())[-1] == ("assistant", "Half and hälf", "done") and s.closed)


def test_stop_ends_a_providers_answer(e):
    s, cid = provider(e), open_chat(e)
    leaves(e, cid, half(e, cid))
    assert e.c.post(f"/chats/{cid}/stop", headers=e.dana).json() == {"stopped": True}
    assert texts(get(e, cid).json())[-1] == ("assistant", "Half", "stopped") and s.closed and e.c.app.state.writers == {}


def test_deleting_ends_it_too_and_nothing_comes_back(e):
    s, cid = provider(e), open_chat(e)
    leaves(e, cid, half(e, cid))
    e.c.delete(f"/chats/{cid}", headers=e.dana)
    waits_for(lambda: s.closed)
    assert e.db.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0] == 0


def test_an_older_page_that_closes_ends_it(e):
    s = provider(e)
    cid = e.c.post("/chats", json={"share": False}, headers=e.dana).json()["id"]                          # no mode
    leaves(e, cid, half(e, cid))
    waits_for(lambda: s.closed and texts(get(e, cid).json())[-1] == ("assistant", "Half", "stopped"))


def test_a_provider_that_breaks_off(e):
    s, cid = provider(e, broken=True), open_chat(e)
    leaves(e, cid, half(e, cid))
    s.go.set()
    waits_for(lambda: get(e, cid).json()["messages"][-1]["state"] != "writing")
    m = get(e, cid).json()["messages"][-1]
    assert (m["text"], m["state"], m["error"]) == ("Half", "stopped", "the connection to the provider broke off") and get(e, cid).json()["length"] == 2


@pytest.mark.parametrize("saved", [True, False])
def test_the_page_can_tell_that_it_broke_off(e, capsys, saved):
    """A last line with an error and a clean end, not half a line and not a traceback. The same for programs without a chat."""
    s = provider(e, broken=True)
    s.go.set()
    r = (ask(e, open_chat(e), [u("PRIVATEWORDS")], model="openai/gpt-4o-mini", stream=True) if saved else
         e.c.post("/v1/chat/completions", json={"model": "openai/gpt-4o-mini", "messages": [u("PRIVATEWORDS")], "stream": True}, headers=e.dana))
    lines = [json.loads(ln[5:]) for ln in r.text.splitlines() if ln.startswith("data:")]                  # every line can be read
    assert r.status_code == 200 and lines[0]["choices"][0]["delta"]["content"] == "Half" and "[DONE]" not in r.text and len(lines) == 2
    assert lines[1] == {"choices": [], "error": {"message": "the connection to the provider broke off, so this answer is not complete", "type": "upstream_error", "code": "provider_broke_off"}}
    said = capsys.readouterr()
    assert "stream broke off: ReadError" in said.out and "PRIVATEWORDS" not in said.out + said.err and "Traceback" not in said.out + said.err


def test_lines_that_hold_no_words():
    """A count of tokens, an error of the provider, [DONE]: none of them is a broken connection."""
    h = chats.Heard()
    for line in ('{"choices":[{"delta":{"content":"Half"}}]}', '{"usage":{"total_tokens":3}}', '{"choices":[]}', "[]", "5", "null", "[DONE]"):
        h.hear(f"data: {line}\n\n".encode())
    assert h.text == ["Half"] and h.error is False
    h.hear(b'data: {"error":{"message":"overloaded sk-SECRET"}}\n\n')
    assert h.error is True


def test_a_provider_that_reports_an_error(e, monkeypatch):
    real = chats.Heard.hear

    def hear(self, piece):
        return real(self, piece) + real(self, b'data: {"error":{"message":"overloaded sk-SECRET"}}\n\n')
    monkeypatch.setattr(chats.Heard, "hear", hear)
    s, cid = provider(e), open_chat(e)
    s.go.set()
    ask(e, cid, [u("x")], model="openai/gpt-4o-mini", stream=True)
    waits_for(lambda: get(e, cid).json()["messages"][-1]["state"] != "writing")
    m = get(e, cid).json()["messages"][-1]
    assert m["text"] and m["state"] == "stopped" and m["error"] == chats.PROVIDER_ERROR and "sk-SECRET" not in get(e, cid).text


def test_a_line_that_never_ends_is_passed_on(monkeypatch):
    monkeypatch.setattr(chats, "MAX_ANSWER", 10)

    class R:
        async def aiter_bytes(self):
            for _ in range(5):
                yield b"x" * 8

    async def get_all():
        return [p async for p in chats.whole_lines(R())]
    got = asyncio.run(get_all())
    assert b"".join(got) == b"x" * 40 and max(map(len, got)) <= 16
    assert chats.BROKE_LINE.startswith(b"\ndata: ") and chats.BROKE_LINE.endswith(b"}}\n\n")


def test_a_good_stream_is_passed_on_as_it_is(e):
    s = provider(e)
    s.go.set()
    r = ask(e, open_chat(e), [u("x")], model="openai/gpt-4o-mini", stream=True)
    assert r.text == 'data: {"choices":[{"delta":{"content":"Half"}}]}\n\ndata: {"choices":[{"delta":{"content":" and hälf"}}]}\n\ndata: [DONE]\n\n'


def test_a_restart_while_a_provider_writes(e):
    cid = open_chat(e)
    turn = chats.begin(e.db, e.st, {}, cid, "0", [u("kept")])
    chats.attach(e.db, turn, None, "openai/x", "provider")
    chats.init(e.db)
    c = get(e, cid).json()
    assert texts(c) == [("user", "kept", "done"), ("assistant", None, "failed")] and "restarted" in c["messages"][1]["error"] and c["writing"] is None


@pytest.mark.parametrize("goes_on", [True, False])
def test_a_computers_answer_when_the_page_closes(e, goes_on):
    e.leave()
    e.db.execute("UPDATE workers SET state = 'online', last_seen = ?", (now(),))
    cid = open_chat(e) if goes_on else e.c.post("/chats", json={"share": False}, headers=e.dana).json()["id"]
    there = lambda: e.db.execute("SELECT 1 FROM chat_messages WHERE job_id IS NOT NULL").fetchone()  # noqa: E731
    leaves(e, cid, there, {"model": M, "stream": True, "messages": [u("x")]})
    assert e.db.execute("SELECT state FROM jobs").fetchone()[0] == ("queued" if goes_on else "cancelled")
    assert get(e, cid).json()["messages"][-1]["state"] == ("writing" if goes_on else "stopped")


@pytest.mark.parametrize("size", [1, 7, 1000])
def test_pieces_that_end_anywhere(size):
    whole = 'data: {"choices":[{"delta":{"content":"ä€"}}]}\r\n\r\n: ping\ndata: {"choices":[]}\ndata: nonsense\ndata: {"choices":[{"delta":{"content":"b","tool_calls":[{}]}}]}\n'.encode()
    h = chats.Heard()
    for i in range(0, len(whole), size):
        h.hear(whole[i:i + size])
    assert "".join(h.text) == "ä€b" and h.called


def test_what_is_left_out_is_said(e):
    cid = open_chat(e)
    pic = [{"type": "text", "text": "what is this?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]
    assert ask(e, cid, [{"role": "user", "content": pic}]).status_code == 200
    c = get(e, cid)
    assert c.json()["messages"][0]["text"] == "what is this?" and c.json()["messages"][0]["left_out"] == ["picture"] and "iVBOR" not in c.text and c.json()["messages"][1]["left_out"] == []
    sweep(e)
    assert in_jobs(e, "iVBOR") == []


def test_tool_calls(e):
    e.leave()
    cid = open_chat(e)
    job = started(e, cid)
    e.st.save_result(job, {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]}})
    e.db.execute("UPDATE jobs SET state = 'succeeded', finished_at = ? WHERE id = ?", (now(), job))
    m = get(e, cid).json()["messages"][1]
    assert m["state"] == "done" and m["text"] == "" and m["left_out"] == ["tool call"]


def test_documents(e, monkeypatch):
    from shanidar.coordinator import knowledge
    cid = open_chat(e)
    knowledge._ready_conn(e.db)
    uid = e.db.execute("SELECT id FROM users WHERE name = 'dana'").fetchone()[0]
    ws = e.c.post("/files/workspaces", json={"name": "w"}, headers=e.dana).json()["id"]
    k = e.db.execute("INSERT INTO knowledge_collections(user_id, name, workspace_id, embed_model, state, created_at, updated_at) VALUES (?,?,?,?,?,?,?)", (uid, "k", ws, "e", "ready", 1, 1)).lastrowid
    e.db.execute("INSERT INTO knowledge_chunks(collection_id, file_id, ord, text, vec) VALUES (?,1,0,'t',?)", (k, b"\0" * 8))

    async def answer(*a):
        return {"answer": "DOCANSWER", "model": M}
    monkeypatch.setattr(knowledge, "ask", answer)
    h = {**e.dana, "X-Shanidar-Chat": cid}
    r = e.c.post(f"/knowledge/{k}/ask", json={"question": "DOCQUESTION"}, headers={**h, "X-Shanidar-Chat-Length": "0"})
    assert r.json()["chat"] == {"id": cid, "length": 2} and [m["state"] for m in get(e, cid).json()["messages"]] == ["not_saved"] * 2 and "DOC" not in get(e, cid).text
    assert e.c.post(f"/knowledge/{k}/ask", json={"question": "x"}, headers={**h, "X-Shanidar-Chat-Length": "0"}).status_code == 409

    async def broken(*a):
        raise knowledge.KnowledgeError("no model")
    monkeypatch.setattr(knowledge, "ask", broken)
    assert e.c.post(f"/knowledge/{k}/ask", json={"question": "x"}, headers=h).status_code == 502 and get(e, cid).json()["length"] == 2


def test_when_nobody_can_be_asked_nothing_is_left(e):
    cid = open_chat(e)
    assert ask(e, cid, [u("x")], 0, "community/nobody-has-this").status_code == 404
    assert ask(e, cid, [u("x" * (chats.MAX_QUESTION + 1))], 0).status_code == 413
    assert get(e, cid).json()["messages"] == [] and get(e, cid).json()["length"] == 0


# ---- crashes ---------------------------------------------------------------------------------------------------------------------
class Crash(Exception):
    pass


@pytest.mark.parametrize("where", ["before the answer is stored", "while it is stored", "before the job is cleared", "while the job is cleared", "after the files are gone"])
def test_a_crash_anywhere_loses_nothing(e, monkeypatch, where):
    """The text is in the chat or still in the job at every moment, and the next start finishes the work."""
    e.leave()
    cid = open_chat(e)
    job = started(e, cid)
    e.st.save_result(job, {"message": {"role": "assistant", "content": "THEANSWER"}})
    e.db.execute("UPDATE jobs SET state = 'succeeded', finished_at = ? WHERE id = ?", (now() - 100, job))

    def there():
        saved = str([tuple(r) for r in e.db.execute("SELECT * FROM chat_messages")])
        assert "THEANSWER" in saved or "THEANSWER" in str(e.st.load_result(job))
        assert "long question" in saved

    def crash(*a, **k):
        raise Crash
    real_clear = e.st.clear_job
    with monkeypatch.context() as m:
        if where == "while it is stored":
            m.setattr(training, "settle", crash)
        elif where == "before the job is cleared":
            m.setattr(jobs, "clear_content", crash)
        elif where == "while the job is cleared":
            m.setattr(e.st, "clear_job", crash)
        elif where == "after the files are gone":
            m.setattr(e.st, "clear_job", lambda j: (real_clear(j), crash()))
        if where != "before the answer is stored":
            with pytest.raises(Crash):
                chats.sweep(e.db, e.st, {})
        there()
    training.init(e.db)                                                                                 # the next start
    chats.init(e.db)
    there()
    chats.sweep(e.db, e.st, {})
    assert texts(get(e, cid).json()) == [("user", "long question", "done"), ("assistant", "THEANSWER", "done")]
    assert in_jobs(e, "THEANSWER") == [] and in_jobs(e, "long question") == []


def test_a_crash_before_there_was_a_job(e):
    cid = open_chat(e)
    e.talk(cid, [], "first")
    chats.begin(e.db, e.st, {}, cid, "2", [u("never sent")])
    chats.init(e.db)
    c = get(e, cid).json()
    assert len(c["messages"]) == 2 and c["length"] == 2 and ask(e, cid, [u("x")], 2).status_code == 200


@pytest.mark.parametrize("why", ["a second check", "a copy that still runs", "waiting for its check", "too early"])
def test_the_job_keeps_its_text_while_something_needs_it(e, why):
    cid = open_chat(e)
    e.talk(cid, [], "NEEDED")
    e.leave()
    job = e.db.execute("SELECT MAX(id) FROM jobs").fetchone()[0]
    other = {"a second check": "verifies_job_id", "a copy that still runs": "speculative_of"}.get(why)
    if other:
        e.db.execute(f"INSERT INTO jobs(user_id, type, spec, max_attempts, created_at, queued_at, {other}) SELECT user_id, type, spec, 1, 1, ?, id FROM jobs WHERE id = ?", (now(), job))
        e.st.save_result(e.db.execute("SELECT MAX(id) FROM jobs").fetchone()[0], {"message": {"content": "NEEDED"}})
    if why == "waiting for its check":
        e.db.execute("UPDATE jobs SET verification = 'pending' WHERE id = ?", (job,))
    if why != "too early":
        e.db.execute("UPDATE jobs SET finished_at = finished_at - 100 WHERE id = ?", (job,))
    chats.sweep(e.db, e.st, {})
    assert in_jobs(e, "NEEDED")
    e.db.execute("UPDATE jobs SET state = 'succeeded', verification = NULL, finished_at = ? - 100", (now(),))
    chats.sweep(e.db, e.st, {})
    assert in_jobs(e, "NEEDED") == []                                                                    # also in the copy


@pytest.mark.parametrize("pending", [True, False])
def test_delete_all_and_a_second_check(e, pending):
    """A request without a chat: the check needs its text until it is over. After that the copy goes with it."""
    e.leave()
    uid = e.db.execute("SELECT id FROM users WHERE name = 'dana'").fetchone()[0]
    spec = json.dumps({"model": "m", "messages": [u("CHECKED")]})
    job = e.db.execute("INSERT INTO jobs(user_id, type, spec, max_attempts, created_at, queued_at, finished_at, state, verification) VALUES (?,'chat',?,1,1,1,1,'succeeded',?)",
                       (uid, spec, "pending" if pending else "passed")).lastrowid
    e.db.execute("INSERT INTO jobs(user_id, type, spec, max_attempts, created_at, queued_at, finished_at, state, verifies_job_id) VALUES (1,'chat',?,1,1,1,1,'succeeded',?)", (spec, job))
    r = e.c.delete("/chats?confirm=all&jobs_without_chat=true", headers=e.dana).json()
    assert r["deleted_jobs"] == (0 if pending else 1) and len(in_jobs(e, "CHECKED")) == (2 if pending else 0)


# ---- what an error says about someone's PC --------------------------------------------------------------------------------------
def test_an_error_says_nothing_about_the_pcs_owner(e):
    e.leave()
    cid = open_chat(e)
    job = started(e, cid)
    raw = "OSError: C:\\Users\\Sara on SARAS-LAPTOP is full"
    e.db.execute("UPDATE jobs SET state = 'failed', error = ?, finished_at = ? WHERE id = ?", (raw, now(), job))
    got = get(e, cid).text + e.c.get("/history/saved-chats", headers=e.dana).text + str([tuple(r) for t in ("chat_messages", "chats") for r in e.db.execute(f"SELECT * FROM {t}")])
    assert "Sara" not in got and "SARAS" not in got and "had a problem" in get(e, cid).json()["messages"][1]["error"]


def test_a_providers_error_is_not_kept(e):
    e.c.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500, json={"error": {"message": "ORG-SECRET"}})))
    cid = open_chat(e)
    for stream in (False, True):
        assert ask(e, cid, [u("x")], 0, "openai/gpt-4o-mini", stream=stream).status_code == 500
    assert get(e, cid).json()["messages"] == [] and "ORG-SECRET" not in str([tuple(r) for r in e.db.execute("SELECT * FROM chat_messages")])


# ---- deleted at the same moment ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("model,status", [(M, 404), ("openai/gpt-4o-mini", 200)])
def test_deleted_between_the_question_and_the_job(e, monkeypatch, model, status):
    cid, real = open_chat(e), chats.attach

    def late(conn, turn, *a):
        conn.execute("UPDATE chats SET deleted = 1 WHERE id = ?", (cid,))
        conn.execute("DELETE FROM chat_messages WHERE chat_id = ?", (cid,))
        conn.execute("DELETE FROM chats WHERE id = ?", (cid,))
        real(conn, turn, *a)
    monkeypatch.setattr(chats, "attach", late)
    for stream in (False, True):
        cid = open_chat(e)
        r = ask(e, cid, [u("TOO LATE")], 0, model, stream=stream)
        assert r.status_code == status and ("chat_gone" in r.text if status == 404 else "Hi" in r.text), r.text
    assert in_jobs(e, "TOO LATE") == [] and e.db.execute("SELECT COUNT(*) FROM chat_messages WHERE text IS NOT NULL").fetchone()[0] == 0
    assert e.db.execute("SELECT COUNT(*) FROM chat_turns").fetchone()[0] == 0 and e.c.app.state.writers == {}


def test_stopped_before_the_first_step(e):
    """The task that reads a provider is cancelled before it has run at all: nothing stays "writing"."""
    s, cid = provider(e), open_chat(e)
    turn = chats.begin(e.db, e.st, {}, cid, "0", [u("x")])
    chats.attach(e.db, turn, None, "openai/x", "provider")

    async def go():
        answer = chats.follow(e.c.app.state, turn, httpx.Response(200, stream=s))
        first = asyncio.ensure_future(answer.__anext__())
        while cid not in e.c.app.state.writers:
            await asyncio.sleep(0)
        e.c.app.state.writers[cid].cancel()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(first, 5)
        await asyncio.sleep(0.05)
    e.c.portal.call(go)
    assert texts(get(e, cid).json())[-1] == ("assistant", None, "stopped") and s.closed and e.c.app.state.writers == {} and e.c.app.state.streams == {}


# ---- sharing for training stays as it was ---------------------------------------------------------------------------------------
def test_marks_are_the_same_when_the_text_has_moved(e):
    e.agree()
    marked, unmarked, deleted = open_chat(e), open_chat(e, share=False), open_chat(e)
    h = {c: [] for c in (marked, unmarked, deleted)}
    for c in h:
        assert e.talk(c, h[c], "one") is (c != unmarked)
    marks = lambda: [tuple(r) for r in e.db.execute("SELECT chat_id, candidate, shared_at, shared_version FROM chat_turns ORDER BY job_id")]  # noqa: E731
    assert [get(e, c).json()["may_be_shared"] for c in h] == [True, False, True] and get(e, open_chat(e)).json()["may_be_shared"] is True
    before, listed = marks(), e.c.get("/training/chats", headers=e.dana).json()
    sweep(e)
    assert marks() == before and e.c.get("/training/chats", headers=e.dana).json() == listed and in_jobs(e, "one") == []
    e.c.delete(f"/chats/{deleted}", headers=e.dana)
    assert {m[0] for m in marks() if m[2]} == {marked}
    assert e.talk(marked, h[marked], "two") is True and e.talk(unmarked, h[unmarked], "two") is False       # it goes on as before
    assert [c["shared"] for c in e.c.get("/chats", headers=e.dana).json()["chats"]] == [False, True]
    h[marked][1]["content"] = "something else"                                                            # a changed history still isn't shared
    assert e.talk(marked, h[marked], "three") is False and get(e, marked).json()["may_be_shared"] is False


# ---- deleting everything, the copy on your own PC --------------------------------------------------------------------------------
def test_delete_all(e):
    for i in range(3):
        e.talk(open_chat(e), [], f"chat {i}")
    e.say([u("FROM THE API")], None)
    e.say([u("THE HOSTS")], None, who=e.admin)
    info = e.c.get("/chats/info", headers=e.dana).json()
    assert info["jobs_without_chat"] == 1 and info["chats"] == 3
    assert e.c.delete("/chats", headers=e.dana).status_code == 422 and len(e.c.get("/chats", headers=e.dana).json()["chats"]) == 3
    assert e.c.delete("/chats?confirm=all", headers=e.dana).json() == {"deleted": 3, "deleted_jobs": 0} and in_jobs(e, "FROM THE API") and not in_jobs(e, "chat 1")
    assert e.c.delete("/chats?confirm=all&jobs_without_chat=true", headers=e.dana).json() == {"deleted": 0, "deleted_jobs": 1}
    assert in_jobs(e, "FROM THE API") == [] and in_jobs(e, "THE HOSTS") and e.c.get("/chats/info", headers=e.dana).json()["jobs_without_chat"] == 0


@pytest.mark.parametrize("stream", [False, True])
def test_deleted_here_and_going_on_there(e, stream):
    """Someone deletes a chat in one window and goes on writing in another. What they write then must not stay behind in a job that belongs to no chat."""
    cid, h = open_chat(e), []
    e.talk(cid, h, "first")
    e.c.delete(f"/chats/{cid}", headers=e.dana)
    for model in (M, "local/gemma3:4b", "openai/gpt-4o-mini"):
        r = ask(e, cid, [*h, u("GOINGON")], 2, model, stream=stream)
        assert r.status_code == 404 and r.json()["error"]["type"] == "chat_gone"
    assert e.c.post("/knowledge/1/ask", json={"question": "GOINGON"}, headers={**e.dana, "X-Shanidar-Chat": cid}).status_code == 404
    assert in_jobs(e, "GOINGON") == [] and e.c.get("/chats/info", headers=e.dana).json()["jobs_without_chat"] == 0


def test_deleted_while_it_is_written(e):
    e.hold.set()
    cid = open_chat(e)
    job = started(e, cid)
    e.c.delete(f"/chats/{cid}", headers=e.dana)
    assert e.db.execute("SELECT state FROM jobs WHERE id = ?", (job,)).fetchone()[0] == "cancelled"
    e.hold.clear()
    training.clear_deleted(e.db, e.st)
    sweep(e)
    assert get(e, cid).status_code == 404 and in_jobs(e, "long question") == [] and e.db.execute("SELECT COUNT(*) FROM chats").fetchone()[0] == 0


def test_the_copy_on_your_own_pc(e, tmp_path):
    from test_history_sync import AsUser

    from shanidar.cli import history_cmd
    cid, h = open_chat(e), []
    e.talk(cid, h, "first")
    e.say([u("without a chat")], None)
    out = tmp_path / "copy"
    r = history_cmd.sync(AsUser(e.c, e.dana), out, "g")
    assert (r["saved-chats"], r["chats"]) == (1, 1)
    e.talk(cid, h, "second")
    sweep(e, 0)
    assert history_cmd.sync(AsUser(e.c, e.dana), out, "g")["saved-chats"] == 1
    saved = json.loads((out / "saved-chats" / f"chat-{cid}.json").read_text(encoding="utf-8"))
    assert [m["text"] for m in saved["messages"]] == [m["content"] for m in h] and len(list((out / "chats").glob("*.json"))) == 1


# ---- databases from before -------------------------------------------------------------------------------------------------------
def test_an_older_database(tmp_path):
    """Chats opened before this existed have no messages. They aren't shown, and "delete all" removes what was said in them."""
    data = tmp_path / "data"
    with TestClient(create_app(data, sweep=False)) as c:
        conn, st = c.app.state.db.conn, c.app.state.storage
        conn.execute("DROP TABLE chat_messages")
        conn.execute("DROP INDEX chat_turns_moved")
        for t, cols in (("chats", ("title", "auto_title", "model", "updated_at", "goes_on")), ("chat_turns", ("moved",))):
            for col in cols:
                conn.execute(f"ALTER TABLE {t} DROP COLUMN {col}")
        conn.execute("INSERT INTO chats(id, user_id, created_at) VALUES ('old', 1, 5)")
        for i in (1, 2):
            conn.execute("INSERT INTO jobs(id, user_id, type, spec, max_attempts, created_at, queued_at, finished_at, state) VALUES (?,1,'chat',?,3,1,1,1,'succeeded')",
                         (i, json.dumps({"model": "m", "messages": [u(f"OLD{i}")]})))
            st.save_result(i, {"message": {"content": f"OLD{i}"}})
        conn.execute("INSERT INTO chat_turns(job_id, chat_id, candidate) VALUES (1, 'old', 0)")
    with TestClient(create_app(data, sweep=False)) as c:
        h = {"Authorization": f"Bearer {(data / 'admin.key').read_text()}"}
        conn, st = c.app.state.db.conn, c.app.state.storage
        chats.sweep(conn, st, {})
        assert c.get("/chats", headers=h).json()["chats"] == [] and "OLD1" in str(st.load_result(1))         # nothing was removed by the update
        assert c.get("/chats/info", headers=h).json()["jobs_without_chat"] == 1
        assert c.delete("/chats?confirm=all&jobs_without_chat=true", headers=h).json() == {"deleted": 0, "deleted_jobs": 1}
        assert st.load_result(1) is None and st.load_result(2) is None and not [r for r in conn.execute("SELECT 1 FROM jobs WHERE spec LIKE '%OLD%'")]


def test_back_to_an_older_version_and_here_again(e):
    """It deletes a chat without knowing chat_messages. That must work there, and the text must go at the next start here."""
    cid = open_chat(e)
    e.talk(cid, [], "left behind")
    e.db.execute("DELETE FROM chat_turns WHERE chat_id = ?", (cid,))
    e.db.execute("DELETE FROM chats WHERE id = ?", (cid,))
    assert e.db.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0] == 2
    chats.init(e.db)
    assert e.db.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0] == 0
