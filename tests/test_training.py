"""Sharing chats for training (training.py): what is marked as shared, and above all what never is."""
import json
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from test_gateway import GOOD_KEY, FakeProvider

from shanidar import config
from shanidar.coordinator import training
from shanidar.coordinator.app import create_app

CAPS = {"job_types": ["chat", "embed"], "models": ["gemma3:4b"], "vram_gb": 8, "ram_gb": 16, "model_caps": {"gemma3:4b": ["completion", "vision"]}}
Q = [{"role": "user", "content": "What is a cave?"}]


class Env:
    """A group with a trusted PC that answers everything, and dana, who also has a PC and an API key of her own."""

    def __init__(self, c, tmp):
        self.c, self.db, self.st = c, c.app.state.db.conn, c.app.state.storage
        self.admin = {"Authorization": f"Bearer {(tmp / 'admin.key').read_text()}"}
        self.dana = self.join("dana")
        self.stop, self.hold, self.workers = threading.Event(), threading.Event(), []
        for who, name in ((self.admin, "lab"), (self.dana, "dana-pc")):
            w = c.post("/workers/register", json={"name": name, "caps": CAPS}, headers=who).json()
            self.workers.append(threading.Thread(target=self.work, args=({"Authorization": f"Bearer {w['token']}"},), daemon=True))
            self.workers[-1].start()
        c.put("/connections/openai", json={"api_key": GOOD_KEY}, headers=self.dana)

    def leave(self):
        self.stop.set()
        for t in self.workers:                                 # before the server closes
            t.join(5)

    def end_all(self, seconds=20):
        """A test that failed may have left a question open. Nobody answers it any more, and the test client would wait for it for ever when it closes."""
        end = time.monotonic() + seconds
        while time.monotonic() < end and any("(ask)" in t.name for t in threading.enumerate()):
            self.db.execute("UPDATE jobs SET state = 'cancelled', finished_at = ? WHERE state NOT IN ('succeeded', 'failed', 'cancelled')", (time.time(),))
            time.sleep(0.05)

    def join(self, name):
        return {"Authorization": f"Bearer {self.c.post('/auth/signup', json={'name': name, 'password': 'correct horse'}).json()['api_key']}"}

    def work(self, me):
        while not self.stop.is_set():
            r = self.c.post("/worker/lease", params={"wait": 0}, headers=me)
            if r.status_code != 200:
                time.sleep(0.02)
                continue
            while self.hold.is_set() and not self.stop.is_set():
                time.sleep(0.02)
            job = r.json()
            last = (job["spec"].get("messages") or [{"content": ""}])[-1]["content"]
            self.c.post(f"/worker/jobs/{job['id']}/complete", headers=me,
                        json={"result": {"message": {"role": "assistant", "content": f"About: {last}"}, "eval_count": 1, "prompt_eval_count": 1}})

    def agree(self, who=None, sharing=True):
        return self.c.post("/training/choice", json={"version": training.VERSION, "sharing": sharing}, headers=who or self.dana)

    def open(self, who=None, share=True):
        return self.c.post("/chats", json={"share": share}, headers=who or self.dana).json()["id"]

    def say(self, messages, chat, model="community/gemma3:4b", who=None, path="/v1/chat/completions", **more):
        r = self.c.post(path, json={"model": model, "messages": messages, **more},
                        headers={**(who or self.dana), **({"X-Shanidar-Chat": chat} if chat else {})})
        assert r.status_code == 200, r.text
        return r.json()

    def talk(self, chat, history, text, **more):
        """Like the web page: the whole conversation, one new message, and the answer goes into the history."""
        history.append({"role": "user", "content": text})
        r = self.say(history, chat, **more)
        history.append({"role": "assistant", "content": r["choices"][0]["message"]["content"]})
        return r.get("shanidar", {}).get("shared_for_training", False)

    def marks(self):
        return self.db.execute("SELECT COUNT(*) FROM chat_turns WHERE shared_at IS NOT NULL").fetchone()[0]

    def mine(self, who=None):
        return self.c.get("/training", headers=who or self.dana).json()


@pytest.fixture
def e(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PREFER_WINDOW_S", 0)
    app = create_app(tmp_path, sweep=False)
    app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(FakeProvider()))
    with TestClient(app) as c:
        env = Env(c, tmp_path)
        yield env
        env.leave()
        env.end_all()


def test_a_chat_is_shared_after_the_notice_and_the_agreement_is_kept(e):
    assert e.mine()["state"] == "not_asked" and "Nothing you share now is used unless you agree to that notice too." in json.dumps(e.mine()["notice"])
    assert e.agree().json()["state"] == "on"
    chat, h = e.open(), []
    assert [e.talk(chat, h, t) for t in ("one", "two", "three")] == [True, True, True]
    assert e.mine()["shared"] == {"chats": 1, "messages": 3}
    [listed] = e.c.get("/training/chats", headers=e.dana).json()
    assert (listed["id"], listed["starts"], listed["model"], listed["messages"]) == (chat, "one", "gemma3:4b", 3)
    marks = e.db.execute("SELECT shared_at, shared_version FROM chat_turns").fetchall()
    assert all(m["shared_at"] > 0 and m["shared_version"] == training.VERSION for m in marks)
    e.agree(sharing=False)
    kept = [tuple(r) for r in e.db.execute("SELECT version, sharing, how FROM training_choices ORDER BY id")]
    assert kept == [(1, 1, "notice"), (1, 0, "switch")]


def test_streamed_answers_say_whether_they_are_shared(e):
    e.agree()
    with e.c.stream("POST", "/v1/chat/completions", headers={**e.dana, "X-Shanidar-Chat": e.open()},
                    json={"model": "community/gemma3:4b", "messages": Q, "stream": True}) as r:
        assert '"shared_for_training": true' in "".join(r.iter_text())
    assert e.marks() == 1


def test_nothing_before_the_notice_was_accepted(e):
    chat, h = e.open(), []                                     # an account from before this feature
    assert not e.talk(chat, h, "early") and e.mine()["state"] == "not_asked"
    e.agree()
    assert not e.talk(chat, h, "later, in the same chat")      # it repeats the early message
    assert not e.talk(chat, [], "also not a fresh message in it") and e.marks() == 0


def test_an_old_notice_does_not_count(e, monkeypatch):
    e.agree()
    chat, h = e.open(), []
    assert e.talk(chat, h, "one")
    monkeypatch.setitem(training.NOTICES, 2, training.NOTICES[1])
    monkeypatch.setattr(training, "VERSION", 2)
    assert e.mine()["state"] == "not_asked"
    assert not e.talk(chat, h, "two") and not e.talk(e.open(), [], "new chat")
    assert e.c.post("/training/choice", json={"version": 1, "sharing": True}, headers=e.dana).status_code == 409
    assert e.db.execute("SELECT DISTINCT shared_version FROM chat_turns WHERE shared_at IS NOT NULL").fetchall()[0][0] == 1


@pytest.mark.parametrize("other", ["local/gemma3:4b", "openai/gpt-4o-mini"])
def test_own_pc_and_own_key_are_never_shared_nor_anything_after_them(e, other):
    e.agree()
    assert not e.talk(e.open(), [], "only there", model=other)
    chat, h = e.open(), []
    assert e.talk(chat, h, "one") and not e.talk(chat, h, "two", model=other)
    assert not e.talk(chat, h, "three") and not e.talk(chat, h, "four")       # community again, but it repeats that answer
    first, h = e.open(), []
    assert not e.talk(first, h, "one", model=other) and not e.talk(first, h, "two")
    assert e.marks() == 1


def test_a_fallback_to_a_provider_is_not_shared(e):
    e.agree()
    e.leave()                                                  # nobody answers: the request goes on to the provider
    chat, h = e.open(), []
    assert not e.talk(chat, h, "one", fallback=["openai/gpt-4o-mini"], fallback_allow_less_private=True, fallback_wait_s=1)
    assert h[-1]["content"] == "Hi from gpt-4o-mini" and e.marks() == 0


@pytest.mark.parametrize("history", [
    [{"role": "system", "content": "From a file: secret"}, *Q],
    [*Q, {"role": "assistant", "content": "An answer from my documents"}, {"role": "user", "content": "more"}],
    [{"role": "assistant", "content": "x"}]])
def test_a_history_that_is_not_this_chats_own_is_not_shared(e, history):
    e.agree()
    e.say(history, e.open())
    chat, h = e.open(), []
    assert e.talk(chat, h, "one")
    changed = [h[0], {"role": "assistant", "content": h[1]["content"] + " and something else"}, {"role": "user", "content": "two"}]
    e.say(changed, chat)
    e.say([*h, *history], chat)
    assert e.marks() == 1


def test_images_and_tools_are_not_shared(e):
    e.agree()
    picture = [{"role": "user", "content": [{"type": "text", "text": "what is it?"},
                                            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]
    e.say(picture, e.open())
    e.say(Q, e.open(), tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}])
    assert e.marks() == 0


def test_the_api_and_the_command_line_share_nothing(e):
    e.agree()
    assert "shared_for_training" not in e.say(Q, None)["shanidar"]             # no chat named, as every program does today
    e.c.post("/v1/messages", headers={**e.dana, "X-Shanidar-Chat": e.open()},
             json={"model": "community/gemma3:4b", "max_tokens": 50, "messages": Q})
    e.c.post("/chat", headers={**e.dana, "X-Shanidar-Chat": e.open()}, json={"model": "gemma3:4b", "messages": Q})
    assert e.db.execute("SELECT COUNT(*) FROM chat_turns").fetchone()[0] == 0


def test_agents_and_knowledge_share_nothing(e):
    """They call the gateway inside the server, with a marker no outside request can set. Even the name of a chat changes nothing."""
    from starlette.requests import Request

    from shanidar.coordinator import gateway
    e.agree()
    chat = e.open()
    user = e.db.execute("SELECT id FROM users WHERE name = 'dana'").fetchone()[0]
    scope = {"type": "http", "path": "/v1/chat/completions", "headers": [(b"x-shanidar-chat", chat.encode())]}
    assert training.named_chat(e.db, Request(scope), user) == chat
    for private in (True, False):
        assert training.named_chat(e.db, Request({**scope, gateway.PRIVATE_SCOPE_KEY: private}), user) is None
    run = e.c.post("/agents", json={"goal": "say hello", "model": "community/gemma3:4b", "max_steps": 1}, headers=e.dana).json()["id"]
    for _ in range(200):
        if e.c.get(f"/agents/{run}", headers=e.dana).json()["state"] not in ("running",):
            break
        time.sleep(0.05)
    assert e.db.execute("SELECT COUNT(*) FROM jobs WHERE type = 'chat'").fetchone()[0] >= 1
    assert e.db.execute("SELECT COUNT(*) FROM chat_turns").fetchone()[0] == 0


def test_a_private_job_is_not_shared(e):
    from shanidar.coordinator import providers
    e.agree()
    spec = {"model": "gemma3:4b", "messages": Q}
    assert training.candidate(e.db, e.st, e.open(), providers.route("community/gemma3:4b"), spec)
    assert not training.candidate(e.db, e.st, e.open(), providers.route("local/gemma3:4b"), spec)
    e.c.post("/jobs", json={"type": "chat", "spec": spec, "requirements": {"model": "gemma3:4b"}, "classification": "private"}, headers=e.dana)
    assert e.marks() == 0


def test_another_persons_chat_is_nobodys_business(e):
    e.agree()
    chat, bob = e.open(), e.join("bob")
    e.talk(chat, [], "mine")
    e.agree(bob)
    assert e.c.post("/v1/chat/completions", json={"model": "community/gemma3:4b", "messages": Q}, headers={**bob, "X-Shanidar-Chat": chat}).status_code == 404
    assert e.c.delete(f"/training/chats/{chat}", headers=bob).status_code == 404 and e.c.delete(f"/chats/{chat}", headers=bob).status_code == 404
    assert e.c.get("/training/chats", headers=bob).json() == [] and e.mine(bob)["shared"]["chats"] == 0 and e.marks() == 1
    assert e.c.get("/training/chats", headers=e.admin).json() == []            # the host has no way in here either


def test_off_and_on_again_shares_only_chats_opened_after_that(e):
    e.agree()
    chat, h = e.open(), []
    assert e.talk(chat, h, "one")
    e.agree(sharing=False)
    assert e.marks() == 1                                                      # kept until the person takes it back
    assert not e.talk(chat, h, "two") and not e.talk(e.open(), [], "while off")
    e.agree()
    assert not e.talk(chat, h, "three") and not e.talk(chat, [], "four")
    assert e.talk(e.open(), [], "a new chat") and e.marks() == 2


def test_switched_off_or_taken_back_while_the_answer_is_written(e):
    e.agree()
    for undo in (lambda chat: e.agree(sharing=False), lambda chat: e.c.delete(f"/training/chats/{chat}", headers=e.dana)):
        e.agree()
        chat, out = e.open(), {}
        e.hold.set()
        t = threading.Thread(target=lambda c=chat, o=out: o.update(shared=e.talk(c, [], "one")), daemon=True)
        t.start()
        for _ in range(100):
            if e.db.execute("SELECT 1 FROM chat_turns WHERE chat_id = ?", (chat,)).fetchone():
                break
            time.sleep(0.02)
        undo(chat)
        e.hold.clear()
        t.join(10)
        assert out == {"shared": False} and e.marks() == 0


def test_one_chat_kept_out_from_the_start(e):
    e.agree()
    chat = e.c.post("/chats", json={"share": False}, headers=e.dana).json()
    assert chat["may_be_shared"] is False and not e.talk(chat["id"], [], "not this one") and e.marks() == 0


def test_take_back_one_and_all(e):
    e.agree()
    (a, ha), (b, _) = chats = [(e.open(), []), (e.open(), [])]
    for chat, h in chats:
        e.talk(chat, h, "one")
    assert e.c.delete(f"/training/chats/{a}", headers=e.dana).json() == {"taken_back": 1}
    assert [x["id"] for x in e.c.get("/training/chats", headers=e.dana).json()] == [b]
    assert not e.talk(a, ha, "two") and not e.talk(a, [], "fresh")
    assert e.c.delete("/training/chats", headers=e.dana).json() == {"taken_back": 1} and e.marks() == 0
    assert e.mine()["state"] == "on" and e.talk(e.open(), [], "sharing itself is still on")


def test_deleting_a_chat_removes_its_marks_and_what_was_said(e):
    e.agree()
    (chat, h), other = (e.open(), []), e.open()
    e.talk(chat, h, "a secret")
    e.talk(chat, h, "on my own PC", model="local/gemma3:4b")
    e.talk(other, [], "stays")
    r = e.c.delete(f"/chats/{chat}", headers=e.dana).json()
    assert r == {"id": chat, "deleted": True, "cleared_jobs": 2, "jobs_cleared_when_they_end": 0}
    left = "".join(e.c.get(p, headers=e.dana).text for p in ("/jobs", "/history/chats", "/history/saved-chats"))
    assert "a secret" not in left and "on my own PC" not in left and "stays" in left
    assert e.marks() == 1 and e.c.delete(f"/chats/{chat}", headers=e.dana).status_code == 404
    assert e.c.post("/v1/chat/completions", json={"model": "community/gemma3:4b", "messages": Q}, headers={**e.dana, "X-Shanidar-Chat": chat}).status_code == 404


def test_a_second_check_of_a_volunteers_answer_is_cleared_when_it_ends(e):
    e.agree()
    chat = e.open()
    e.talk(chat, [], "a secret")
    first = e.db.execute("SELECT job_id FROM chat_turns").fetchone()[0]
    e.db.execute("INSERT INTO jobs(user_id, type, spec, state, max_attempts, created_at, queued_at, verifies_job_id) "
                 "SELECT user_id, type, spec, 'leased', 3, 1, 1, id FROM jobs WHERE id = ?", (first,))
    r = e.c.delete(f"/chats/{chat}", headers=e.dana).json()
    assert r["jobs_cleared_when_they_end"] == 1 and e.marks() == 0
    e.db.execute("UPDATE jobs SET state = 'succeeded' WHERE verifies_job_id = ?", (first,))
    assert training.clear_deleted(e.db, e.st) == 1
    assert not e.db.execute("SELECT 1 FROM jobs WHERE spec LIKE '%a secret%'").fetchone() and not e.db.execute("SELECT 1 FROM chats").fetchone()


def test_clearing_a_job_removes_its_mark(e):
    from shanidar.coordinator import jobs
    e.agree()
    e.talk(e.open(), [], "one")
    jobs.clear_content(e.db, e.st, e.db.execute("SELECT job_id FROM chat_turns").fetchone()[0])
    assert e.marks() == 0 and e.c.get("/training/chats", headers=e.dana).json() == []


def test_the_host_sees_counts_only(e):
    e.agree()
    e.talk(e.open(), [], "something personal")
    assert e.c.get("/admin/training", headers=e.dana).status_code == 403 and e.c.put("/admin/training", json={"on": False}, headers=e.dana).status_code == 403
    assert e.c.get("/admin/training", headers=e.admin).json() == {"on": True, "chats": 1, "messages": 1, "people": None, "fewer_than": 5}
    for i in range(4):
        who = e.join(f"member{i}")
        e.agree(who)
        e.talk(e.open(who), [], "hello", who=who)
    assert e.c.get("/admin/training", headers=e.admin).json()["people"] == 5
    for path in ("/jobs", "/admin/users"):                                     # nor on the host's other pages
        assert "shared" not in e.c.get(path, headers=e.admin).text and "sharing" not in e.c.get(path, headers=e.admin).text


def test_the_group_switch_removes_every_mark_and_everyone_is_asked_again(e):
    e.agree()
    chat, h = e.open(), []
    e.talk(chat, h, "one")
    r = e.c.put("/admin/training", json={"on": False}, headers=e.admin)
    assert r.status_code == 409 and "1 shared chats" in r.json()["detail"] and e.marks() == 1
    assert e.c.put("/admin/training", json={"on": False, "remove_marks": True}, headers=e.admin).json()["on"] is False
    assert e.marks() == 0 and e.mine() == {"enabled": False} and e.agree().status_code == 409
    assert not e.talk(chat, h, "two") and not e.talk(e.open(), [], "new")
    assert "one" in json.dumps(e.c.get("/history/saved-chats", headers=e.dana).json())                    # the chat itself stays
    e.c.put("/admin/training", json={"on": True}, headers=e.admin)
    assert e.mine()["state"] == "not_asked" and not e.talk(e.open(), [], "still not")
    e.agree()
    assert not e.talk(chat, h, "three") and e.talk(e.open(), [], "now")


def test_forgetting_an_account(e):
    from shanidar.coordinator.db import tx
    e.agree()
    e.talk(e.open(), [], "one")
    bob = e.join("bob")
    e.agree(bob)
    with tx(e.db):
        training.forget_user(e.db, e.db.execute("SELECT id FROM users WHERE name = 'dana'").fetchone()[0])
    assert [e.db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("training_choices", "chats", "chat_turns")] == [1, 0, 0]
