"""A caller that goes away mid-request must not leave its chat job running on a worker (GPU stays busy)."""
import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from shanidar.coordinator.app import create_app
from shanidar.worker import runners

CAPS = {"job_types": ["chat", "embed"], "models": ["llama3.1:8b", "all-minilm"], "vram_gb": 8, "ram_gb": 16}


@pytest.fixture
def env(tmp_path):
    app = create_app(tmp_path, sweep=False)
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        c.post("/workers/register", json={"name": "pc", "caps": CAPS}, headers=admin)  # own PC, never leases
        yield c, app, admin


def call_then_disconnect(c, app, admin, path, body, after_s=0.6):
    """Raw ASGI request whose client sends the body, then hangs up after `after_s` seconds."""
    sent = []

    async def go():
        msgs = [{"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}]
        hang_up_at = asyncio.get_running_loop().time() + after_s

        async def receive():  # like uvicorn: blocks until the client hangs up, then answers at once
            if msgs:
                return msgs.pop(0)
            left = hang_up_at - asyncio.get_running_loop().time()
            if left > 0:
                await asyncio.sleep(left)
            return {"type": "http.disconnect"}

        async def send(m):
            sent.append(m)

        key = admin["Authorization"].encode()
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
                 "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"",
                 "root_path": "", "server": ("test", 80), "client": ("test", 1),
                 "headers": [(b"authorization", key), (b"content-type", b"application/json")]}
        await asyncio.wait_for(app(scope, receive, send), 10)

    c.portal.call(go)
    return sent


def last_job(app):
    return dict(app.state.db.conn.execute("SELECT id, type, state, error FROM jobs ORDER BY id DESC LIMIT 1").fetchone())


@pytest.mark.parametrize("stream", [False, True])
def test_chat_job_is_cancelled_when_the_client_disconnects(env, stream):
    c, app, admin = env
    call_then_disconnect(c, app, admin, "/v1/chat/completions", {
        "model": "local/llama3.1:8b", "stream": stream, "messages": [{"role": "user", "content": "hi"}]})
    j = last_job(app)
    assert j["type"] == "chat" and j["state"] == "cancelled" and "disconnected" in j["error"]


def test_anthropic_stream_disconnect_cancels_too(env):
    c, app, admin = env
    call_then_disconnect(c, app, admin, "/v1/messages", {
        "model": "local/llama3.1:8b", "max_tokens": 50, "stream": True, "messages": [{"role": "user", "content": "hi"}]})
    assert last_job(app)["state"] == "cancelled"


def test_embeddings_job_is_cancelled_when_the_client_disconnects(env):
    c, app, admin = env
    call_then_disconnect(c, app, admin, "/v1/embeddings", {"model": "local/all-minilm", "input": ["a"]})
    j = last_job(app)
    assert j["type"] == "embed" and j["state"] == "cancelled"


def test_finished_job_is_not_touched(env):
    """Normal completion: the stream's cleanup must not flip a succeeded job to cancelled."""
    c, app, admin = env
    w = c.post("/workers/register", json={"name": "pc2", "caps": CAPS}, headers=admin).json()
    wh = {"Authorization": f"Bearer {w['token']}"}
    import threading

    def worker():
        for _ in range(400):
            r = c.post("/worker/lease", params={"wait": 0}, headers=wh)
            if r.status_code == 200:
                c.post(f"/worker/jobs/{r.json()['id']}/complete", headers=wh, json={"result": {
                    "message": {"role": "assistant", "content": "hello"}, "eval_count": 1}})
                return

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    with c.stream("POST", "/v1/chat/completions", headers=admin, json={
            "model": "local/llama3.1:8b", "stream": True, "messages": [{"role": "user", "content": "hi"}]}) as r:
        text = "".join(r.iter_lines())
    t.join(5)
    assert "hello" in text and last_job(app)["state"] == "succeeded"


def test_cancelled_job_ends_the_follow_instead_of_hanging(env):
    c, app, admin = env
    import threading
    import time

    def cancel_soon():
        for _ in range(100):
            j = app.state.db.conn.execute("SELECT id FROM jobs WHERE type = 'chat' ORDER BY id DESC LIMIT 1").fetchone()
            if j:
                c.post(f"/jobs/{j['id']}/cancel", headers=admin)
                return
            time.sleep(0.05)

    t = threading.Thread(target=cancel_soon, daemon=True)
    t.start()
    r = c.post("/v1/chat/completions", headers=admin, json={
        "model": "local/llama3.1:8b", "messages": [{"role": "user", "content": "hi"}]})
    t.join(5)
    assert r.status_code == 502 and "cancel" in r.json()["error"]["message"]


# ---- worker side: shorter stall window, output cap ----------------------------------------------------------------

def test_run_chat_caps_output_and_uses_a_short_read_timeout(monkeypatch):
    got = {}

    class S:
        status_code = 200

        def __enter__(self): return self

        def __exit__(self, *a): return False

        def iter_lines(self):
            return iter([json.dumps({"message": {"content": "ok"}, "done": True, "eval_count": 1})])

    def fake_stream(method, url, should_stop, json=None, timeout=None):
        got.update(body=json, timeout=timeout)
        return S()

    class Ctx:
        def log(self, *_): pass

        def stream(self, *_): pass

        def should_stop(self): return False

    monkeypatch.setattr(runners, "open_stream", fake_stream)
    runners.run_chat({"model": "m", "messages": []}, Ctx())
    assert got["body"]["options"]["num_predict"] == runners.MAX_OUTPUT_TOKENS
    assert got["timeout"].read == runners.CHAT_READ_TIMEOUT < 600
    runners.run_chat({"model": "m", "messages": [], "options": {"num_predict": 100, "temperature": 0}}, Ctx())
    assert got["body"]["options"] == {"num_predict": 100, "temperature": 0}
    runners.run_chat({"model": "m", "messages": [], "options": {"num_predict": 10**6}}, Ctx())
    assert got["body"]["options"]["num_predict"] == runners.MAX_OUTPUT_TOKENS
    runners.run_chat({"model": "m", "messages": [], "options": {"num_predict": -1}}, Ctx())
    assert got["body"]["options"]["num_predict"] == runners.MAX_OUTPUT_TOKENS


def test_stalled_ollama_read_is_retryable_not_a_job_error(monkeypatch):
    def stalled(*a, **kw):
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(runners, "open_stream", stalled)
    with pytest.raises(httpx.ReadTimeout):   # not JobError -> the worker reports retryable=True
        runners.run_chat({"model": "m", "messages": []}, type("Ctx", (), {"log": lambda self, *a: None, "should_stop": lambda self: False})())
