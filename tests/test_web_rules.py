"""The web in a chat, as far as the rules go (websearch.py): from the moment it is asked for, nothing is shared for training any more, whatever happens next. And
what the server refuses. The search itself: test_web_chat.py. Here the service is switched off, or made up."""
import asyncio
import json
import threading

import pytest
from fastapi.testclient import TestClient
from test_saved_chats import M, ask, get, open_chat, texts, u, waits_for
from test_training import e                                  # noqa: F401

from shanidar.coordinator import chats, training, websearch
from shanidar.coordinator.app import create_app
from shanidar.web import library

OPENAI = "openai/gpt-4o-mini"


def kind(r):
    return r.json()["error"]["type"]


def may(e, cid):
    return get(e, cid).json()["may_be_shared"]


def sharing(e):
    """A chat of dana's with one shared answer, and what was said in it."""
    e.agree()
    cid, h = open_chat(e), []
    assert e.talk(cid, h, "one") and may(e, cid)
    return cid, h


@pytest.fixture(autouse=True)
def off(monkeypatch):
    monkeypatch.setenv("SHANIDAR_WEB", "off")


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setattr(websearch, "service", lambda: {"name": "Made up", "left": None})
    monkeypatch.setattr(library, "search", lambda words, f, line: library.Found())           # it never finds anything


def never_again(e, cid, h, marks=1):
    assert not may(e, cid) and not e.talk(cid, h, "later, without the web") and not e.talk(cid, h, "and again") and e.marks() == marks


# ---------- nothing is shared after it ----------
@pytest.mark.parametrize("web", [True, {"words": "caves"}, {"words": ""}, {}, "yes", 1, 0, []])
def test_asked_for_and_refused_counts_too(e, web):
    cid, h = sharing(e)
    r = ask(e, cid, [*h, u("two")], web=web)
    assert r.status_code in (400, 503) and get(e, cid).json()["length"] == 2
    never_again(e, cid, h)


def test_without_the_web_it_goes_on(e):
    cid, h = sharing(e)
    assert e.talk(cid, h, "two", web=False) and e.talk(cid, h, "three", web=None) and e.talk(cid, h, "four", documents=False) and may(e, cid)


def test_it_is_only_this_chat(e):
    cid, h = sharing(e)
    other, h2 = open_chat(e), []
    ask(e, cid, [*h, u("two")], web=True)
    assert e.talk(other, h2, "x") and may(e, other) and not may(e, cid)


def test_answered_with_the_web(e, service):
    cid, h = sharing(e)
    assert not e.talk(cid, h, "two", web=True)
    never_again(e, cid, h)


@pytest.mark.parametrize("bad", [{"fallback": 5}, {"model": "community/nobody-has-it"}, {"model": "knowledge:1"}])
def test_a_request_that_fails_for_another_reason(e, service, bad):
    cid, h = sharing(e)
    assert ask(e, cid, [*h, u("two")], **{"model": M, "web": True, **bad}).status_code >= 400
    never_again(e, cid, h)


def test_a_busy_or_changed_chat(e, service):
    cid, h = sharing(e)
    assert ask(e, cid, [*h, u("two")], known=7, web=True).status_code == 409
    never_again(e, cid, h)


def test_cancelled_before_anyone_was_asked(e, service, monkeypatch):
    cid, h = sharing(e)
    real = chats.begin

    def gone(*a, **k):
        raise asyncio.CancelledError
    monkeypatch.setattr(chats, "begin", gone)
    with pytest.raises(BaseException):  # noqa: B017  (how the test client passes it on differs)
        ask(e, cid, [*h, u("two")], web=True)
    monkeypatch.setattr(chats, "begin", real)
    never_again(e, cid, h)


def test_stopped_while_the_answer_is_written(e, service):
    cid, h = sharing(e)
    e.hold.set()
    t = threading.Thread(target=ask, args=(e, cid, [*h, u("two")]), kwargs={"web": True}, daemon=True)
    t.start()
    waits_for(lambda: get(e, cid).json()["messages"][-1]["state"] == "writing")
    assert e.c.post(f"/chats/{cid}/stop", headers=e.dana).json()["stopped"]
    e.hold.clear()
    t.join(10)
    never_again(e, cid, h)


def test_the_same_question_again_without_the_web(e, service):
    """"Answer without the web", and the other way round."""
    cid, h = sharing(e)
    assert ask(e, cid, [u("one")], known=2, web=True, replace_last=True).status_code == 200 and e.marks() == 0
    assert ask(e, cid, [u("one")], known=2, replace_last=True).status_code == 200 and e.marks() == 0
    never_again(e, cid, [u("one"), {"role": "assistant", "content": "About: one"}], marks=0)


def test_switched_off_and_on_again_brings_nothing_back(e):
    cid, h = sharing(e)
    ask(e, cid, [*h, u("two")], web=True)
    e.agree(sharing=False)
    e.agree()
    never_again(e, cid, h)


def test_after_a_restart(tmp_path):
    with TestClient(create_app(tmp_path, sweep=False)) as c:
        a = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        c.post("/training/choice", json={"version": training.VERSION, "sharing": True}, headers=a)
        ids = [c.post("/chats", json={"mode": "saved"}, headers=a).json()["id"] for _ in range(2)]
        assert c.post("/v1/chat/completions", json={"model": M, "messages": [u("x")], "web": True, "documents": True}, headers={**a, "X-Shanidar-Chat": ids[0]}).status_code == 409
    with TestClient(create_app(tmp_path, sweep=False)) as c:
        assert [c.get(f"/chats/{i}", headers=a).json()["may_be_shared"] for i in ids] == [False, True]
        r = c.post("/v1/chat/completions", json={"model": M, "messages": [u("x")], "web": True}, headers={**a, "X-Shanidar-Chat": ids[0]})
        assert kind(r) == "web_needs_words"                 # it knows that there are documents, too


@pytest.mark.parametrize("mode", ["browser", "unsaved"])
def test_a_chat_that_is_not_kept(e, service, mode):
    e.agree()
    cid = e.c.post("/chats", json={"mode": mode}, headers=e.dana).json()["id"]
    assert ask(e, cid, [u("one")], web=True).json()["shanidar"]["shared_for_training"] is False
    assert ask(e, cid, [u("one")], web=True, replace_last=True).status_code == 200                   # nothing is kept, so nothing is replaced
    assert kind(ask(e, cid, [u("one")], web=True, documents=True)) == "web_needs_words" == kind(ask(e, cid, [u("one")], web=True))
    assert e.marks() == 0


# ---------- what is refused ----------
def test_switched_off(e):
    assert e.c.get("/chats/info", headers=e.dana).json()["web"] is None
    for cid in (open_chat(e), None):
        r = e.c.post("/v1/chat/completions", json={"model": M, "messages": [u("x")], "web": True}, headers={**e.dana, **({"X-Shanidar-Chat": cid} if cid else {})})
        assert (r.status_code, kind(r)) == (503, "web_off")
    assert e.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0


@pytest.mark.parametrize("web", ["yes", 1, 0, [], {}, {"words": ""}, {"words": " \n"}, {"words": ["a"]}, {"words": "x" * 301}, {"word": "a"}])
def test_what_web_can_be(e, service, web):
    assert ask(e, open_chat(e), [u("x")], web=web).status_code == 400


def test_documents_need_approved_words(e, service):
    cid = open_chat(e)
    r = ask(e, cid, [u("x")], web=True, documents=True)
    assert (r.status_code, kind(r)) == (409, "web_needs_words") and get(e, cid).json()["length"] == 0
    assert kind(ask(e, cid, [u("x")], web=True)) == kind(ask(e, cid, [u("x")], web=True, documents=False)) == "web_needs_words"      # once said, it stays
    assert ask(e, cid, [u("x")], web={"words": "opening hours"}).status_code == 200
    assert kind(ask(e, cid, [u("x")], web=True)) == "web_needs_words"            # the yes was for those words only
    assert ask(e, cid, [u("x")]).status_code == 200                              # without the web nothing changes


def test_without_a_chat_the_same_holds(e, service):
    def say(**k):
        return e.c.post("/v1/chat/completions", json={"model": M, "messages": [u("x")], **k}, headers=e.dana)
    assert kind(say(web=True, documents=True)) == "web_needs_words" and say(web=True).status_code == 200 and say(web={"words": "a"}, documents=True).status_code == 200


def test_a_file_in_a_message_is_a_document(e, service):
    cid = open_chat(e)
    with_file = {"role": "user", "content": [{"type": "text", "text": "read this"}, {"type": "file", "file": {"file_data": "x"}}]}
    assert kind(ask(e, cid, [with_file], model=OPENAI, web=True)) == "web_needs_words"
    assert kind(ask(e, cid, [u("x")], web=True)) == "web_needs_words"
    other = open_chat(e)
    assert ask(e, other, [with_file], model=OPENAI).status_code == 200           # first without the web: it is remembered
    assert kind(ask(e, other, [u("x")], web=True)) == "web_needs_words"


def test_knowledge(e, service, monkeypatch):
    from shanidar.coordinator import knowledge
    knowledge._ready_conn(e.db)
    uid = e.db.execute("SELECT id FROM users WHERE name = 'dana'").fetchone()[0]
    ws = e.c.post("/files/workspaces", json={"name": "w"}, headers=e.dana).json()["id"]
    k = e.db.execute("INSERT INTO knowledge_collections(user_id, name, workspace_id, embed_model, state, created_at, updated_at) VALUES (?,?,?,?,?,?,?)", (uid, "k", ws, "e", "ready", 1, 1)).lastrowid
    e.db.execute("INSERT INTO knowledge_chunks(collection_id, file_id, ord, text, vec) VALUES (?,1,0,'t',?)", (k, b"\0" * 8))
    asked = []

    async def answer(*a):
        asked.append(a)
        return {"answer": "A", "model": M}
    monkeypatch.setattr(knowledge, "ask", answer)
    e.agree()
    cid, old, brief = open_chat(e), open_chat(e), e.c.post("/chats", json={"mode": "unsaved"}, headers=e.dana).json()["id"]

    def k_ask(chat, **more):
        return e.c.post(f"/knowledge/{k}/ask", json={"question": "q", **more}, headers={**e.dana, **({"X-Shanidar-Chat": chat} if chat else {})})
    for c in (cid, brief, None):
        r = k_ask(c, web=True)
        assert r.status_code == 400 and r.headers["X-Shanidar-Error"] == "web_not_with_knowledge" and not asked
    assert not may(e, cid) and get(e, cid).json()["length"] == 0
    for c in (cid, brief, old):
        assert k_ask(c, web=False).status_code == 200
        assert kind(ask(e, c, [u("x")], web=True)) == "web_needs_words"
    e.db.execute("UPDATE chats SET documents = 0 WHERE id = ?", (old,))          # a chat from before this was noted
    assert kind(ask(e, old, [u("x")], web=True)) == "web_needs_words"
    assert kind(ask(e, open_chat(e), [u("x")], model=f"knowledge:{k}", web=True)) == "web_not_with_knowledge"
    assert kind(ask(e, open_chat(e), [u("x")], web=True, fallback=[f"knowledge:{k}"], fallback_allow_less_private=True)) == "web_not_with_knowledge"


def test_a_chat_that_is_gone_or_not_yours(e, service):
    mine, other = open_chat(e), open_chat(e, e.admin)
    e.c.delete(f"/chats/{mine}", headers=e.dana)
    for cid in (mine, other):
        r = ask(e, cid, [u("x")], web=True, documents=True)
        assert (r.status_code, kind(r)) == (404, "chat_gone")
    assert e.db.execute("SELECT documents FROM chats WHERE id = ?", (other,)).fetchone()[0] == 0


def test_a_provider_sees_none_of_it(e, service, monkeypatch):
    sent, real = [], e.c.app.state.http.post

    async def post(url, **k):
        sent.append(k["json"])
        return await real(url, **k)
    monkeypatch.setattr(e.c.app.state.http, "post", post)
    for more in ({"web": {"words": "a"}, "documents": True, "replace_last": False}, {"web": False, "documents": [{"own": "list"}]}):
        assert ask(e, open_chat(e), [u("x")], model=OPENAI, **more).status_code == 200
    assert [sorted(s) for s in sent] == [["messages", "model"], ["documents", "messages", "model"]]


# ---------- the same question again ----------
@pytest.mark.parametrize("model", [M, OPENAI, "local/gemma3:4b"])
@pytest.mark.parametrize("stream", [False, True])
def test_another_answer_takes_its_place(e, model, stream):
    cid, h = open_chat(e), []
    e.talk(cid, h, "first")
    e.talk(cid, h, "second", model=model)
    e.db.execute("UPDATE chat_messages SET text = 'OLD' WHERE chat_id = ? AND n = 3", (cid,))
    r = ask(e, cid, [*h[:2], u("second")], known=4, model=model, replace_last=True, stream=stream)
    assert r.status_code == 200
    waits_for(lambda: get(e, cid).json()["messages"][-1]["state"] == "done")
    c = get(e, cid).json()
    assert c["length"] == 4 and [m["text"] for m in c["messages"]][:3] == ["first", "About: first", "second"] and "OLD" not in json.dumps(c)
    e.talk(cid, h, "third")
    assert [r["n"] for r in e.db.execute("SELECT n FROM chat_messages WHERE chat_id = ? ORDER BY n", (cid,))] == list(range(6))


def test_it_replaces_only_the_last_question(e):
    cid, h = open_chat(e), []
    assert kind(ask(e, cid, [u("one")], known=0, replace_last=True)) == "chat_changed"               # nothing there
    e.talk(cid, h, "one")
    before = texts(get(e, cid).json())
    for bad in (u("other"), {"role": "user", "content": [{"type": "text", "text": "one"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}):
        assert kind(ask(e, cid, [bad], known=2, replace_last=True)) == "chat_changed"
    assert kind(ask(e, cid, [u("one")], known=0, replace_last=True)) == "chat_changed" and texts(get(e, cid).json()) == before


def test_if_nobody_can_be_asked_the_old_answer_stays(e):
    cid, h = open_chat(e), []
    e.talk(cid, h, "one")
    before = texts(get(e, cid).json())
    assert ask(e, cid, [u("one")], known=2, model="community/nobody-has-it", replace_last=True).status_code == 404
    assert texts(get(e, cid).json()) == before
    turn = chats.begin(e.db, e.st, {}, cid, "2", [u("one")], None, True)          # a crash before anybody was asked
    assert turn.replaces
    chats.init(e.db)
    assert texts(get(e, cid).json()) == before


def test_after_a_failure_it_is_replaced_anyway(e):
    cid = open_chat(e)
    turn = chats.begin(e.db, e.st, {}, cid, "0", [u("one")])
    chats.attach(e.db, turn, None, OPENAI, "provider")
    chats.heard_all(e.db, turn, None, False, "failed", "x")
    assert ask(e, cid, [u("one")], known=0, replace_last=True).status_code == 200
    assert texts(get(e, cid).json()) == [("user", "one", "done"), ("assistant", "About: one", "done")]


def test_the_old_answer_leaves_the_jobs_too(e):
    from test_saved_chats import in_jobs, sweep
    cid, h = sharing(e)
    e.talk(cid, h, "SECRETQ")
    first = e.db.execute("SELECT MAX(job_id) FROM chat_turns").fetchone()[0]
    assert ask(e, cid, [*h[:2], u("SECRETQ")], known=4, replace_last=True).status_code == 200
    assert e.marks() == 1                                     # the answer that is gone isn't shared either, nor the new one
    sweep(e)
    assert not in_jobs(e, "SECRETQ") and e.db.execute("SELECT moved FROM chat_turns WHERE job_id = ?", (first,)).fetchone()[0] == 2
