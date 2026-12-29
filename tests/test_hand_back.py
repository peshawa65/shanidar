"""A job that a PC hands back in the middle: the new answer never continues the old one, and whoever asked learns nothing about that PC."""
import json
import threading
import time
import types

import pytest
from fastapi.testclient import TestClient

from shanidar import config
from shanidar.coordinator import shown
from shanidar.coordinator.app import create_app

CAPS = {"job_types": ["echo", "chat", "batch"], "models": ["gemma3:4b"], "ram_gb": 32, "vram_gb": 8, "cpu_cores": 8, "images": ["shanidar/py-numpy:1"]}
RAW = "low memory: 1200 MB RAM free"


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PREFER_WINDOW_S", 0)
    with TestClient(create_app(tmp_path, sweep=False)) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}

        def user(name):
            return {"Authorization": f"Bearer {c.post('/users', json={'name': name}, headers=admin).json()['api_key']}"}

        def pc(owner):
            return {"Authorization": f"Bearer {c.post('/workers/register', json={'name': 'pc', 'caps': CAPS}, headers=owner).json()['token']}"}
        yield types.SimpleNamespace(c=c, admin=admin, user=user, pc=pc)


def lease(c, wh, tries=200):
    for _ in range(tries):
        r = c.post("/worker/lease", params={"wait": 0}, headers=wh)
        if r.status_code == 200:
            return r.json()
        time.sleep(0.02)


def say(c, wh, job, text):
    # as every worker version sends it: the number of the attempt, which is the same again after a hand-back
    assert c.post(f"/worker/jobs/{job['id']}/stream", json={"attempt": job["attempts"], "delta": text}, headers=wh).status_code == 200


def hand_back(c, wh, job, why=RAW):
    assert c.post(f"/worker/jobs/{job['id']}/release", json={"error": why}, headers=wh).status_code == 200


def finish(c, wh, job, text):
    c.post(f"/worker/jobs/{job['id']}/complete", json={"result": {"message": {"role": "assistant", "content": text}, "eval_count": 2}}, headers=wh)


@pytest.mark.parametrize("same_pc", [True, False])
def test_the_text_starts_again_after_a_hand_back(env, same_pc):
    c = env.c
    first = env.pc(env.admin)
    second = first if same_pc else env.pc(env.admin)
    job = c.post("/chat", json={"messages": [{"role": "user", "content": "hi"}]}, headers=env.admin).json()
    j1 = lease(c, first)
    say(c, first, j1, "The old half ")
    seen, ev, j2 = [], None, None
    with c.stream("GET", f"/jobs/{job['id']}/stream", headers=env.admin) as r:
        for line in r.iter_lines():
            if line.startswith("event: "):
                ev = line[7:]
            elif line.startswith("data: "):
                seen.append((ev, json.loads(line[6:])))
                if ev in ("reset", "delta") and len(seen) > 2 and j2:            # only once the new text got here on its own
                    finish(c, second, j2, "The new answer")
                    j2 = None
                if ev == "delta" and len(seen) == 2:
                    hand_back(c, first, j1)
                    j2 = lease(c, second)
                    assert j2["attempts"] == j1["attempts"]
                    say(c, second, j2, "The new")
                if ev == "done":
                    break
    kinds = [k for k, _ in seen if k != "status"]
    at = [k for k, _ in seen].index("reset")
    before, after = ("".join(d["text"] for k, d in part if k == "delta") for part in (seen[:at], seen[at:]))
    assert kinds.count("reset") == 1 and before == "The old half " and after == "The new answer"


def test_a_chat_client_never_gets_two_answers_glued_together(env):
    c, wh = env.c, env.pc(env.admin)

    def work():
        j = lease(c, wh)
        say(c, wh, j, "Old half ")
        time.sleep(0.4)
        hand_back(c, wh, j)
        j = lease(c, wh)
        say(c, wh, j, "New ")
        time.sleep(0.4)
        finish(c, wh, j, "New answer")
    t = threading.Thread(target=work, daemon=True)
    t.start()
    r = c.post("/v1/chat/completions", json={"model": "community/gemma3:4b", "stream": True, "messages": [{"role": "user", "content": "hi"}]}, headers=env.admin)
    t.join(10)
    chunks = [json.loads(x[6:]) for x in r.text.split("\n\n") if x.startswith("data: {")]
    text = "".join(ch["delta"].get("content") or "" for x in chunks for ch in x.get("choices", []))
    assert text == "Old half " and chunks[-1]["error"]["message"].startswith("worker changed mid-answer")


@pytest.mark.parametrize("page", [True, False])
@pytest.mark.parametrize("same_pc", [True, False])
@pytest.mark.parametrize("new", ["Yes.", "The old half", "The old half of it, and more"])
def test_a_quick_new_answer_is_not_lost(env, new, same_pc, page):
    """It is there before the server looks again, and may be shorter than the half that was already sent, or begin with the same words."""
    c, first = env.c, env.pc(env.admin)
    second = first if same_pc else env.pc(env.admin)

    def work():
        j = lease(c, first)
        say(c, first, j, "The old half ")
        time.sleep(0.4)
        hand_back(c, first, j)
        finish(c, second, lease(c, second), new)
    t = threading.Thread(target=work, daemon=True)
    t.start()
    r = c.post("/v1/chat/completions", json={"model": "community/gemma3:4b", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
               headers={**env.admin, **({"X-Shanidar-Status": "1"} if page else {})})
    t.join(10)
    text, error = "", None
    for x in (json.loads(x[6:]) for x in r.text.split("\n\n") if x.startswith("data: {")):
        if (x.get("shanidar_status") or {}).get("restarted"):
            text = ""                                                         # what the page does
        text += "".join(ch["delta"].get("content") or "" for ch in x.get("choices", []))
        error = x.get("error") or error
    if page:
        assert text == new and error is None
    else:                                                                     # it can't take the old half back, so it is told
        assert text == "The old half " and error["message"].startswith("worker changed mid-answer")


def events(c, job, h):
    d = c.get(f"/jobs/{job['id']}", headers=h).json()
    return d, {e["kind"]: e for e in d["events"]}


def test_the_asker_gets_a_code_and_the_host_the_words(env):
    c, wh, asker = env.c, env.pc(env.admin), env.user("asker")
    job = c.post("/jobs", json={"type": "echo", "spec": {"message": "x"}}, headers=asker).json()
    hand_back(c, wh, lease(c, wh))
    d, ev = events(c, job, asker)
    assert ev["released"]["detail"] is None and ev["released"]["reason"] == "out_of_memory" and "1200" not in json.dumps(d)
    assert events(c, job, env.admin)[1]["released"]["detail"] == RAW


@pytest.mark.parametrize("error,shown_to_asker", [
    ("PermissionError: [Errno 13] C:\\Users\\Quentin\\models", shown.PC_PROBLEM),
    ("RuntimeError: llama-server stopped while loading gemma3:4b: device NVIDIA RTX", shown.PC_PROBLEM),
    ("RuntimeError: container exited with code 1", "RuntimeError: container exited with code 1"),
    ("JobError: gemma3:4b does not support tools", "JobError: gemma3:4b does not support tools")])
@pytest.mark.parametrize("retryable", [True, False])
def test_an_error_about_the_pc_is_not_shown_to_the_asker(env, error, shown_to_asker, retryable):
    c, wh, asker = env.c, env.pc(env.admin), env.user("asker")
    job = c.post("/jobs", json={"type": "echo", "spec": {"message": "x"}}, headers=asker).json()
    for _ in range(config.MAX_ATTEMPTS if retryable else 1):
        c.post(f"/worker/jobs/{lease(c, wh)['id']}/fail", json={"error": error, "retryable": retryable}, headers=wh)
    d, ev = events(c, job, asker)
    assert d["state"] == "failed" and d["error"] == shown_to_asker and shown_to_asker in d["log"]
    assert "Quentin" not in json.dumps(d) and "RTX" not in json.dumps(d) and ev["worker_error"]["detail"] == shown_to_asker
    assert next(j for j in c.get("/jobs", headers=asker).json() if j["id"] == job["id"])["error"] == shown_to_asker
    assert events(c, job, env.admin)[1]["worker_error"]["detail"] == error                       # the host can still find out what is wrong


def test_on_your_own_pc_you_see_everything(env):
    c, me = env.c, env.user("me")
    wh = env.pc(me)
    job = c.post("/jobs", json={"type": "echo", "spec": {"message": "x"}}, headers=me).json()
    hand_back(c, wh, lease(c, wh))
    c.post(f"/worker/jobs/{lease(c, wh)['id']}/fail", json={"error": "OSError: disk D: is full", "retryable": False}, headers=wh)
    d, ev = events(c, job, me)
    assert ev["released"]["detail"] == RAW and d["error"] == "OSError: disk D: is full"


@pytest.mark.parametrize("text,code", [(RAW, "out_of_memory"), ("worker low memory: 900 MB RAM free", "out_of_memory"),
                                       ("the PC's owner is using it", "owner_needs_pc"), ("stopped by owner", "owner_needs_pc"), ("", "owner_needs_pc")])
def test_every_reason_has_a_code(text, code):
    """Older workers only send words."""
    assert shown.reason(text) == code and shown.reason(text, "made up by a stranger's PC") == code


@pytest.mark.parametrize("code", shown.CODES)
def test_a_code_from_the_worker_counts_more_than_its_words(env, code):
    c, wh, asker = env.c, env.pc(env.admin), env.user("asker")
    job = c.post("/jobs", json={"type": "echo", "spec": {"message": "x"}}, headers=asker).json()
    c.post(f"/worker/jobs/{lease(c, wh)['id']}/release", json={"error": "about memory, or not", "code": code}, headers=wh)
    e = events(c, job, asker)[1]["released"]
    assert e["reason"] == code and e["detail"] is None


@pytest.mark.parametrize("text", ["JobError: can't read C:\\Users\\Quentin Smith\\m.gguf", "JobError: open /home/quentin/x: no such file", "JobError: \\\\nas\\share",
                                  "JobError: /Users/quentin/Library", "cancelled because Quentin came home", "not retryable: OSError: disk full"])
def test_no_path_or_own_words_of_a_pc_get_through(text):
    assert shown.error(text) == shown.PC_PROBLEM


@pytest.mark.parametrize("text", ["JobError: llama-server 400: request (5210 tokens) exceeds the available context size (4096 tokens)", "worker lease expired", None,
                                  "JobError: the job finished without writing a result (/out/result.json); plugin scripts must call output(...)",
                                  "JobError: see https://example.org/home/page"])
def test_what_is_about_the_job_stays(text):
    assert shown.error(text) == text
