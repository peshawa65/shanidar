"""The web in a chat on the server: what the page is told, what is kept, and that of a chat that isn't kept nothing stays, wherever it is stopped.

The search service is made up. Its pages contain a word (PAGE) that must never be anywhere but in the job that answers, and not for long."""
import json
import threading
import time
import types

import pytest
from test_saved_chats import M, ask, get, leaves, open_chat, provider, texts, u, waits_for  # noqa: F401
from test_training import e                                  # noqa: F401
from test_unkept_chats import later, new, where

from shanidar import config
from shanidar.coordinator import brief, chats, webchat
from shanidar.coordinator.db import now
from shanidar.web import library
from shanidar.web.fetch import Page, Unread

WORD, PAGE = "Zimtstern", "Pfefferkuchen"                   # in the question, in the pages
OPENAI = "openai/gpt-4o-mini"
MADE, MADE_LATER = "About Find pages for this question", "About Asked before"      # what the PCs of this test say for words: they repeat what they were asked


@pytest.fixture
def web(monkeypatch):
    """`hold`: the search waits. `asked`: the words that went out."""
    s = types.SimpleNamespace(asked=[], error=None, unread=[], hold=threading.Event(), searching=threading.Event(), results=[
        library.Result("https://en.wikipedia.org/wiki/Cave", "Cave", "Wikipedia", licence="CC BY-SA 4.0"), library.Result("https://arxiv.org/abs/1", "Cave air", "arXiv", "x", True)])
    s.hold.set()

    def search(words, f, line):
        s.asked.append(words)
        s.searching.set()
        s.hold.wait(20)
        if s.error:
            raise Unread(s.error)
        return library.Found(list(s.results))

    def open_(r, f, line):
        if r.title in s.unread:
            raise Unread("status")
        return Page(r.url, r.title, f"{PAGE} about {r.title}.")
    monkeypatch.setattr(library, "search", search)
    monkeypatch.setattr(library, "open_", open_)
    yield s
    s.hold.set()


def events(r):
    """(the words about the web, the answer, errors) of a stream."""
    d = [json.loads(x[5:]) for x in r.text.splitlines() if x.startswith("data:") and "[DONE]" not in x]
    return [x["shanidar_web"] for x in d if "shanidar_web" in x], "".join(c["delta"].get("content") or "" for x in d for c in x.get("choices") or []), [x["error"] for x in d if "error" in x]


def kind(r):
    return r.json()["error"]["type"]


def no_writers(e):
    return not e.c.app.state.writers


# ---------- a chat that isn't kept: nothing stays ----------
@pytest.mark.parametrize("how", ["done", "streamed", "own PC", "own key", "nothing found", "unread", "service fails", "nobody can answer", "stopped", "deleted", "another question", "page gone",
                                 "page gone for good", "approved words"])
def test_nothing_is_left(e, web, capfd, monkeypatch, how):
    cid, root, more = new(e), e.st.root, {"web": True, "stream": how != "done"}
    if how == "nothing found":
        web.results = []
    elif how == "unread":
        web.unread = ["Cave", "Cave air"]
    elif how == "service fails":
        web.error = "unreachable"
    elif how == "nobody can answer":
        more["model"] = "community/nobody-has-it"
    elif how == "approved words":
        more |= {"web": {"words": WORD}, "documents": True}
    elif how in ("own PC", "own key"):
        more["model"] = "local/gemma3:4b" if how == "own PC" else OPENAI
    if how in ("stopped", "deleted", "another question", "page gone", "page gone for good"):
        web.hold.clear()
        if how.startswith("page gone"):
            leaves(e, cid, lambda: web.searching.is_set(), {"model": M, "messages": [u(f"{WORD} caves")], "stream": True, "web": True})
            assert get(e, cid).json()["messages"][0]["state"] == "writing" and get(e, cid).json()["messages"][0]["web"]["state"] == "searching"
            if how == "page gone for good":
                e.c.app.state.left[cid] = time.monotonic() - 1
                waits_for(lambda: no_writers(e))
            web.hold.set()
        else:
            t = threading.Thread(target=ask, args=(e, cid, [u(f"{WORD} caves")]), kwargs=more, daemon=True)
            t.start()
            assert web.searching.wait(10)
            if how == "stopped":
                assert e.c.post(f"/chats/{cid}/stop", headers=e.dana).json() == {"stopped": True}
                assert get(e, cid).json()["messages"][0]["state"] == "stopped"
            elif how == "deleted":
                assert e.c.delete(f"/chats/{cid}", headers=e.dana).status_code == 200
            else:
                web.searching.clear()
                assert ask(e, cid, [u("something else")]).status_code == 200
            t.join(10)                                         # the page gets its end at once, although the search still hangs
            assert not t.is_alive()
            web.hold.set()
        waits_for(lambda: no_writers(e))
        time.sleep(0.4)                                        # the thread that searched comes back, and nobody waits for it
    else:
        r = ask(e, cid, [u(f"{WORD} caves")], **more)
        assert r.status_code == (200 if how != "nobody can answer" or more["stream"] else 404)
    waits_for(lambda: not [j for j in e.db.execute("SELECT 1 FROM jobs WHERE state NOT IN ('succeeded','failed','cancelled')")])
    streams = e.c.app.state.streams
    for k in [k for k in streams if k[1:] == ("web",)]:
        streams[k]["at"] -= brief.WAIT_S + 1
    later(e)
    if how == "own key":
        streams.pop((cid, 0), None)                            # goes after WAIT_S by the clock
        later(e)
    assert where(root, WORD, PAGE) == [] and not [k for k in streams if isinstance(k, tuple)] and no_writers(e)
    assert e.db.execute("SELECT COUNT(*) FROM chat_turns").fetchone()[0] == 0 and e.db.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0] == 0
    said = capfd.readouterr()
    assert not any(w in said.out + said.err for w in (WORD, PAGE))
    assert how != "deleted" or e.db.execute("SELECT COUNT(*) FROM jobs WHERE type = 'chat' AND json_extract(requirements, '$.helps') IS NULL").fetchone()[0] == 0


def test_a_restart_while_it_searches(e, web):
    """The job that made the words is there, the answer isn't yet."""
    cid = new(e)
    web.hold.clear()
    t = threading.Thread(target=ask, args=(e, cid, [u(f"{WORD} caves")]), kwargs={"web": True}, daemon=True)
    t.start()
    assert web.searching.wait(10)
    brief.start(e.db, e.st)
    waits_for(e.c.app.state.db.empty_wal)                     # not always at once: the PCs of this test read the database all the time
    assert where(e.st.root, WORD, PAGE) == []
    web.hold.set()
    t.join(10)


def test_the_page_comes_back(e, web):
    """It lost its connection during the search: the answer is made, and waits with its sources."""
    cid = new(e)
    web.hold.clear()
    leaves(e, cid, lambda: web.searching.is_set(), {"model": M, "messages": [u("how do caves form")], "stream": True, "web": True})
    web.hold.set()
    waits_for(lambda: get(e, cid).json()["messages"][0]["state"] == "done")
    [m] = get(e, cid).json()["messages"]
    assert PAGE in m["text"] and m["web"]["state"] == "done" and [p["n"] for p in m["web"]["pages"]] == [1, 2] and PAGE not in json.dumps(m["web"])


def test_the_pages_really_were_there(e, web):
    """So that the tests above would notice: right after the answer the job still has the texts, and the web isn't on disk."""
    ask(e, new(e), [u(f"{WORD} caves")], web=True)
    assert where(e.st.root, PAGE) and where(e.st.root, WORD)
    [job] = e.db.execute("SELECT spec FROM jobs WHERE json_extract(requirements, '$.helps') IS NULL").fetchall()
    assert PAGE in job["spec"] and WORD not in json.dumps([json.loads(r["spec"]) for r in e.db.execute("SELECT spec FROM jobs WHERE json_extract(requirements, '$.helps') = 1")])
    assert ask(e, open_chat(e), [u("hello")]).status_code == 200


# ---------- what the page is told ----------
def test_the_steps(e, web):
    cid = open_chat(e)
    w, answer, errors = events(ask(e, cid, [u("How do the caves form?")], web=True, stream=True))
    assert [x["state"] for x in w][0] == "searching" and w[-1]["state"] == "done" and "reading" in [x["state"] for x in w] and not errors
    assert web.asked == [MADE] == [w[0]["words"]] and w[0]["pages"] == []
    assert w[-1]["pages"] == [{"n": 1, "title": "Cave", "url": "https://en.wikipedia.org/wiki/Cave", "state": "read", "license": "CC BY-SA 4.0"},
                              {"n": 2, "title": "Cave air", "url": "https://arxiv.org/abs/1", "state": "read", "summary": True}]
    assert PAGE in answer and PAGE not in json.dumps(w) and "result" not in w[-1]
    saved = get(e, cid).json()
    assert [m["text"] for m in saved["messages"]][0] == "How do the caves form?" and "web" not in saved["messages"][0] and not saved["may_be_shared"]
    assert saved["messages"][1]["web"] == {"name": library.NAME, "words": MADE, "result": None, "pages": [{k: v for k, v in p.items() if k != "state"} for p in w[-1]["pages"]]}
    assert (cid, "web") not in e.c.app.state.streams and no_writers(e)


def test_in_one_piece(e, web):
    d = ask(e, open_chat(e), [u("caves")], web=True).json()
    assert d["shanidar_web"]["state"] == "done" and PAGE in d["choices"][0]["message"]["content"] and d["shanidar"]["shared_for_training"] is False


@pytest.mark.parametrize("case", ["nothing_found", "unread"])
def test_the_model_alone(e, web, case):
    web.results, web.unread = [] if case == "nothing_found" else web.results, ["Cave", "Cave air"]
    cid = open_chat(e)
    w, answer, _ = events(ask(e, cid, [u("caves")], web=True, stream=True))
    assert w[-1]["result"] == case and answer == "About: caves"                                       # asked as without the web
    m = get(e, cid).json()["messages"][1]
    assert m["web"]["result"] == case and m["web"]["pages"] == [] and m["web"].get("unread", 0) == (2 if case == "unread" else 0) and "arxiv.org" not in json.dumps(m)


@pytest.mark.parametrize("why,reason", [("unreachable", "unreachable"), ("slow", "unreachable"), ("busy", "busy"), ("limit", "limit"), ("key", "key")])
def test_the_service_fails(e, web, why, reason):
    web.error = why
    cid = open_chat(e)
    w, answer, errors = events(ask(e, cid, [u("caves")], known=0, web=True, stream=True))
    assert (w[-1]["state"], w[-1]["reason"], answer, errors) == ("failed", reason, "", []) and no_writers(e)
    c = get(e, cid).json()
    assert texts(c) == [("user", "caves", "done"), ("assistant", None, "failed")] and "searched" in c["messages"][1]["error"] and c["length"] == 0
    assert e.db.execute("SELECT COUNT(*) FROM jobs WHERE json_extract(requirements, '$.helps') IS NULL").fetchone()[0] == 0
    assert ask(e, cid, [u("caves")], known=0).status_code == 200 and texts(get(e, cid).json()) == [("user", "caves", "done"), ("assistant", "About: caves", "done")]        # "Answer without the web"
    r = ask(e, open_chat(e), [u("caves")], web=True)
    assert (r.status_code, kind(r), r.json()["error"]["reason"]) == (503, "web_failed", reason)


def test_exactly_the_approved_words(e, web):
    cid = open_chat(e)
    assert ask(e, cid, [u("SECRET question")], documents=True, web={"words": "opening hours, please!"}).status_code == 200
    assert web.asked == ["opening hours, please!"] and e.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 1                    # no model made words


def test_search_with_other_words(e, web):
    cid, h = open_chat(e), []
    e.talk(cid, h, "first")
    ask(e, cid, [*h, u("caves")], known=2, web=True)
    web.error = "unreachable"
    ask(e, cid, [*h, u("caves")], known=4, web={"words": "a"}, replace_last=True)
    c = get(e, cid).json()
    assert c["length"] == 4 and c["messages"][3]["web"]["words"] == MADE_LATER and PAGE in c["messages"][3]["text"]               # it failed: the old answer is still there
    web.error, web.results = None, web.results[:1]
    ask(e, cid, [*h, u("caves")], known=4, web={"words": "deep caves"}, replace_last=True)
    c = get(e, cid).json()
    assert c["length"] == 4 and c["messages"][3]["web"]["words"] == "deep caves" and len(c["messages"][3]["web"]["pages"]) == 1


def test_with_an_own_key(e, web):
    cid = open_chat(e)
    w, answer, _ = events(ask(e, cid, [u("caves")], model=OPENAI, web=True, stream=True))
    assert w[-1]["state"] == "done" and answer == "Hi there"
    m = get(e, cid).json()["messages"][1]
    assert (m["text"], m["state"], m["web"]["words"]) == ("Hi there", "done", "Hi from gpt-4o-mini") and no_writers(e)
    assert web.asked == ["Hi from gpt-4o-mini"]


# ---------- what the model gets ----------
def sent(e):
    return [json.loads(r["spec"]) for r in e.db.execute("SELECT spec FROM jobs WHERE json_extract(requirements, '$.helps') IS NULL ORDER BY id")]


def test_what_was_said_before_goes_along_and_the_web_does_not_see_it(e, web):
    asked_for_words, real = [], webchat.ask.words_prompt
    e_words = lambda said: asked_for_words.append(list(said)) or real(said)  # noqa: E731
    webchat.ask.words_prompt, before = e_words, real
    try:
        ask(e, open_chat(e), [{"role": "system", "content": "Be brief."}, u("about Ada"), {"role": "assistant", "content": "ANSWERED"}, u("what did she write")], web=True)
    finally:
        webchat.ask.words_prompt = before
    assert asked_for_words == [["about Ada", "what did she write"]]
    [spec] = sent(e)
    assert [m["role"] for m in spec["messages"]] == ["system", "user", "assistant", "user"] and spec["messages"][0]["content"].endswith("Be brief.")
    assert spec["messages"][2]["content"] == "ANSWERED" and PAGE in spec["messages"][3]["content"] and spec["messages"][3]["content"].endswith("The question: what did she write")


def test_a_long_history_makes_room(e, web):
    h = [x for i in range(30) for x in (u(f"q{i} " * 50), {"role": "assistant", "content": f"a{i} " * 50})]
    ask(e, open_chat(e), [*h, u("caves")], web=True)
    [spec] = sent(e)
    assert spec["messages"][1]["role"] == "user" and 2 <= len(spec["messages"]) < 20 and PAGE in spec["messages"][-1]["content"]


# ---------- counting, limits, refusals ----------
def test_one_question_is_one_chat(e, web, monkeypatch):
    ask(e, open_chat(e), [u("caves")], web=True)
    assert e.db.execute("SELECT COUNT(*) FROM jobs WHERE type = 'chat'").fetchone()[0] == 2
    assert e.c.get("/me", headers=e.dana).json()["free_chats"]["used_24h"] == 1
    monkeypatch.setattr(config, "FREE_CHATS_PER_DAY", 1)
    r = ask(e, open_chat(e), [u("caves")], web=True)
    assert (r.status_code, kind(r)) == (429, "rate_limit_exceeded") and len(web.asked) == 1            # before anything is searched
    for _ in range(3):
        assert e.c.post("/web/words", json={"model": M, "messages": [u("caves")]}, headers=e.dana).status_code == 200
    n = e.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    assert e.c.post("/web/words", json={"model": M, "messages": [u("How do the caves form")]}, headers=e.dana).json() == {"words": "caves form"}        # then without the model
    assert e.db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == n


def test_refused_before_anything_is_searched(e, web):
    e.db.execute("INSERT OR REPLACE INTO model_contexts SELECT id, 'gemma3:4b', 2048, 1 FROM workers")
    cid = open_chat(e)
    r = ask(e, cid, [u("caves")], web=True)
    assert (r.status_code, kind(r)) == (409, "web_no_room") and get(e, cid).json()["length"] == 0
    e.db.execute("DELETE FROM model_contexts")
    assert ask(e, cid, [u("caves")], web=True, tools=[{"type": "function", "function": {"name": "x"}}]).status_code == 400
    assert ask(e, cid, [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}], web=True).status_code == 400
    assert web.asked == []


def test_too_many_at_once(e, web, monkeypatch):
    monkeypatch.setattr(webchat, "room", webchat.Room(1))
    monkeypatch.setattr(webchat.Room.take, "__defaults__", (0.3,))
    web.hold.clear()
    t = threading.Thread(target=ask, args=(e, open_chat(e), [u("caves")]), kwargs={"web": True}, daemon=True)
    t.start()
    assert web.searching.wait(10)
    assert events(ask(e, open_chat(e), [u("caves")], web=True, stream=True))[0][-1]["reason"] == "busy"
    web.hold.set()
    t.join(10)
    assert events(ask(e, open_chat(e), [u("caves")], web=True, stream=True))[0][-1]["state"] == "done"


# ---------- /web/words ----------
def test_words_are_only_proposed(e, web):
    e.agree()
    cid = open_chat(e)
    r = e.c.post("/web/words", json={"model": M, "messages": [u("How do the caves form")]}, headers={**e.dana, "X-Shanidar-Chat": cid})
    assert r.json() == {"words": MADE} and web.asked == [] and not get(e, cid).json()["may_be_shared"] and get(e, cid).json()["messages"] == []
    assert not where(e.st.root / "jobs", "caves") and e.db.execute("SELECT COUNT(*) FROM chat_turns").fetchone()[0] == 0               # the small job is cleared already
    for body, status in (({}, 400), ({"model": M, "messages": []}, 400), ({"model": M, "messages": [{"role": "assistant", "content": "x"}]}, 400), ({"model": "knowledge:1", "messages": [u("x")]}, 400)):
        assert e.c.post("/web/words", json=body, headers=e.dana).status_code == status
    assert e.c.post("/web/words", json={"model": M, "messages": [u("x")]}, headers={**e.admin, "X-Shanidar-Chat": cid}).status_code == 404
    assert e.c.post("/web/words", json={"model": M, "messages": [u("x")]}).status_code == 401


def test_a_model_that_never_says_words(e, web, monkeypatch):
    monkeypatch.setattr(webchat, "WORDS_S", 0.5)
    e.leave()                                                  # no PC takes the job
    e.db.execute("UPDATE workers SET state = 'online', last_seen = ?", (now(),))
    t = time.monotonic()
    assert e.c.post("/web/words", json={"model": M, "messages": [u(f"How do {WORD} caves form")]}, headers=e.dana).json() == {"words": f"{WORD} caves form".lower()}
    assert time.monotonic() - t < 3
    waits_for(lambda: not where(e.st.root / "jobs", WORD) and e.db.execute("SELECT COUNT(*) FROM jobs WHERE state = 'queued' OR spec LIKE ?", (f"%{WORD}%",)).fetchone()[0] == 0)


# ---------- a saved chat ----------
def test_it_goes_on_without_the_page(e, web):
    cid = open_chat(e)
    web.hold.clear()
    leaves(e, cid, lambda: web.searching.is_set(), {"model": M, "messages": [u("caves")], "stream": True, "web": True})
    m = get(e, cid).json()["messages"]
    assert [x["state"] for x in m] == ["done", "writing"] and m[1]["web"]["words"] == MADE
    web.hold.set()
    waits_for(lambda: get(e, cid).json()["messages"][1]["state"] == "done")
    assert PAGE in get(e, cid).json()["messages"][1]["text"] and len(get(e, cid).json()["messages"][1]["web"]["pages"]) == 2


def test_an_own_key_goes_on_too(e, web):
    cid = open_chat(e)
    web.hold.clear()
    leaves(e, cid, lambda: web.searching.is_set(), {"model": OPENAI, "messages": [u("caves")], "stream": True, "web": True})
    web.hold.set()
    waits_for(lambda: get(e, cid).json()["messages"][1]["state"] == "done")
    assert get(e, cid).json()["messages"][1]["text"] == "Hi there" and no_writers(e)


@pytest.mark.parametrize("model", [M, OPENAI])
def test_stop_while_it_searches(e, web, model):
    cid = open_chat(e)
    web.hold.clear()
    t = threading.Thread(target=ask, args=(e, cid, [u("caves")]), kwargs={"web": True, "stream": True, "model": model}, daemon=True)
    t.start()
    assert web.searching.wait(10)
    assert e.c.post(f"/chats/{cid}/stop", headers=e.dana).json() == {"stopped": True}
    t.join(5)
    assert not t.is_alive() and texts(get(e, cid).json()) == [("user", "caves", "done"), ("assistant", None, "stopped")]
    web.hold.set()
    time.sleep(0.3)
    assert len(get(e, cid).json()["messages"]) == 2 and e.db.execute("SELECT COUNT(*) FROM jobs WHERE json_extract(requirements, '$.helps') IS NULL").fetchone()[0] == 0


def test_deleted_while_it_searches(e, web):
    cid = open_chat(e)
    web.hold.clear()
    t = threading.Thread(target=ask, args=(e, cid, [u(f"{WORD} caves")]), kwargs={"web": True}, daemon=True)
    t.start()
    assert web.searching.wait(10) and e.c.delete(f"/chats/{cid}", headers=e.dana).status_code == 200
    web.hold.set()
    t.join(10)
    later(e)
    assert where(e.st.root, WORD, PAGE) == [] and e.db.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0] == 0


def test_a_restart_keeps_the_question(e, web):
    cid = open_chat(e)
    web.hold.clear()
    t = threading.Thread(target=ask, args=(e, cid, [u("caves")]), kwargs={"web": True}, daemon=True)
    t.start()
    assert web.searching.wait(10)
    chats.init(e.db)
    assert texts(get(e, cid).json())[0] == ("user", "caves", "done") and get(e, cid).json()["messages"][1]["state"] == "failed"
    web.hold.set()
    t.join(10)


def test_the_texts_of_the_pages_leave_the_job(e, web):
    cid = open_chat(e)
    ask(e, cid, [u("caves")], web=True)
    e.db.execute("UPDATE chat_messages SET text = 'x' WHERE role = 'assistant'")                     # the PCs of this test repeat what they were given
    assert where(e.st.root, PAGE)
    later(e)
    assert where(e.st.root, PAGE) == [] and get(e, cid).json()["messages"][1]["web"]["pages"]


def test_switched_off_for_the_group(e, web, monkeypatch):
    monkeypatch.setenv("SHANIDAR_WEB", "off")
    assert e.c.get("/chats/info", headers=e.dana).json()["web"] is None
    assert ask(e, open_chat(e), [u("caves")], web=True).status_code == 503 == e.c.post("/web/words", json={"model": M, "messages": [u("x")]}, headers=e.dana).status_code and web.asked == []
