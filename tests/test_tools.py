"""Tool (function) calling through /v1/chat/completions: local/community via Ollama, and providers."""
import json
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from shanidar.coordinator import gateway
from shanidar.coordinator.app import create_app
from shanidar.worker import runners

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
CAPS = {"job_types": ["chat"], "models": ["llama3.1:8b"], "vram_gb": 8, "ram_gb": 16, "gpu_name": "RTX"}
KEY = "sk-test-GOOD-1234"
SENT = {}  # last request body the fake provider received


def test_openai_messages_become_ollama_messages():
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "Weather in "}, {"type": "text", "text": "Erbil?"}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Erbil"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"temp_c": 31}'},
    ]
    out = gateway.to_ollama_messages(msgs)
    assert out[0] == {"role": "user", "content": "Weather in Erbil?"}
    assert out[1]["tool_calls"] == [{"function": {"name": "get_weather", "arguments": {"city": "Erbil"}}}]
    assert out[1]["content"] == ""
    assert out[2] == {"role": "tool", "content": '{"temp_c": 31}', "tool_name": "get_weather"}


def test_ollama_tool_calls_become_openai_tool_calls():
    calls = gateway.to_openai_tool_calls(7, [{"function": {"name": "get_weather", "arguments": {"city": "دهۆک"}}}])
    assert calls == [{"id": "call_7_0", "type": "function",
                      "function": {"name": "get_weather", "arguments": '{"city": "دهۆک"}'}}]


@pytest.fixture
def env(tmp_path):
    def provider(request: httpx.Request) -> httpx.Response:
        SENT["body"] = json.loads(request.content) if request.content else None
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "choices": [{
            "index": 0, "finish_reason": "tool_calls", "message": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_abc", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Erbil"}'}}]}}]})
    app = create_app(tmp_path, sweep=False)
    app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(provider))
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        yield c, admin


def run_with_worker(c, admin, body, result):
    """Send a gateway request while a fake worker (the admin's own PC) leases the job and returns `result`."""
    w = c.post("/workers/register", json={"name": "pc", "caps": CAPS}, headers=admin).json()
    wh = {"Authorization": f"Bearer {w['token']}"}
    seen = {}

    def worker():
        for _ in range(200):
            r = c.post("/worker/lease", params={"wait": 0}, headers=wh)
            if r.status_code == 200:
                seen["job"] = r.json()
                c.post(f"/worker/jobs/{r.json()['id']}/complete", json={"result": result}, headers=wh)
                return

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    if body.get("stream"):
        with c.stream("POST", "/v1/chat/completions", json=body, headers=admin) as r:
            resp = [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:") and "[DONE]" not in line]
    else:
        resp = c.post("/v1/chat/completions", json=body, headers=admin).json()
    t.join(5)
    return seen["job"], resp


RESULT = {"message": {"role": "assistant", "content": "", "tool_calls": [
    {"function": {"name": "get_weather", "arguments": {"city": "Erbil"}}}]}, "eval_count": 12, "prompt_eval_count": 40}


def test_local_tool_call_non_stream(env):
    c, admin = env
    job, resp = run_with_worker(c, admin, {"model": "local/llama3.1:8b", "tools": TOOLS,
                                           "messages": [{"role": "user", "content": "Weather in Erbil?"}]}, RESULT)
    assert job["spec"]["tools"] == TOOLS                         # tools reached the worker
    choice = resp["choices"][0]
    assert choice["finish_reason"] == "tool_calls" and choice["message"]["content"] is None
    call = choice["message"]["tool_calls"][0]
    assert call["function"] == {"name": "get_weather", "arguments": '{"city": "Erbil"}'} and call["id"].startswith("call_")


def test_local_tool_call_stream(env):
    c, admin = env
    _, chunks = run_with_worker(c, admin, {"model": "local/llama3.1:8b", "tools": TOOLS, "stream": True,
                                           "messages": [{"role": "user", "content": "Weather?"}]}, RESULT)
    calls = [ch["choices"][0]["delta"]["tool_calls"] for ch in chunks if ch["choices"][0]["delta"].get("tool_calls")]
    assert calls and calls[0][0]["index"] == 0 and calls[0][0]["function"]["name"] == "get_weather"
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_tool_choice_none_drops_tools(env):
    c, admin = env
    job, _ = run_with_worker(c, admin, {"model": "local/llama3.1:8b", "tools": TOOLS, "tool_choice": "none",
                                        "messages": [{"role": "user", "content": "hi"}]},
                             {"message": {"role": "assistant", "content": "hi"}, "eval_count": 1})
    assert "tools" not in job["spec"]


def test_provider_route_passes_tools_through(env):
    c, admin = env
    c.put("/connections/openai", json={"api_key": KEY}, headers=admin)
    r = c.post("/v1/chat/completions", headers=admin, json={
        "model": "openai/gpt-4o-mini", "tools": TOOLS, "messages": [{"role": "user", "content": "Weather?"}]}).json()
    assert SENT["body"]["tools"] == TOOLS and SENT["body"]["model"] == "gpt-4o-mini"
    assert r["choices"][0]["message"]["tool_calls"][0]["id"] == "call_abc"


def test_model_without_tool_support_fails_once_not_three_times(env):
    c, admin = env
    w = [c.post("/workers/register", json={"name": f"pc{i}", "caps": CAPS}, headers=admin).json() for i in range(2)]
    job = c.post("/chat", headers=admin, json={"messages": [{"role": "user", "content": "x"}], "model": "llama3.1:8b"}).json()
    h = {"Authorization": f"Bearer {w[0]['token']}"}
    c.post("/worker/lease", params={"wait": 0}, headers=h)
    c.post(f"/worker/jobs/{job['id']}/fail", json={"error": "JobError: does not support tools", "retryable": False},
           headers=h)
    j = c.get(f"/jobs/{job['id']}", headers=admin).json()
    assert j["state"] == "failed" and j["attempts"] == 1


def test_unsupported_tools_is_a_400_for_the_client(env):
    c, admin = env
    w = c.post("/workers/register", json={"name": "pc", "caps": CAPS}, headers=admin).json()
    wh = {"Authorization": f"Bearer {w['token']}"}

    def worker():
        for _ in range(200):
            r = c.post("/worker/lease", params={"wait": 0}, headers=wh)
            if r.status_code == 200:
                c.post(f"/worker/jobs/{r.json()['id']}/fail", headers=wh,
                       json={"error": "JobError: ollama 400: does not support tools", "retryable": False})
                return

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    r = c.post("/v1/chat/completions", headers=admin, json={"model": "local/llama3.1:8b", "tools": TOOLS,
                                                            "messages": [{"role": "user", "content": "x"}]})
    t.join(5)
    assert r.status_code == 400 and "does not support tools" in r.json()["error"]["message"]


class FakeStream:
    def __init__(self, status, lines):
        self.status_code, self._lines = status, lines

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        pass

    def json(self):
        return json.loads(self._lines[0])

    @property
    def text(self):
        return self._lines[0]

    def iter_lines(self):
        return iter(self._lines)


class Ctx:
    stop = False

    def log(self, *_): pass

    def stream(self, *_): pass

    def should_stop(self): return self.stop


def test_worker_collects_tool_calls_from_ollama_stream(monkeypatch):
    lines = [json.dumps({"message": {"role": "assistant", "content": "",
                                     "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Erbil"}}}]}}),
             json.dumps({"message": {"content": ""}, "done": True, "eval_count": 9, "prompt_eval_count": 30})]
    monkeypatch.setattr(runners, "open_stream", lambda *a, **kw: FakeStream(200, lines))
    res = runners.run_chat({"model": "llama3.1:8b", "messages": [], "tools": TOOLS}, Ctx())
    assert res["message"]["tool_calls"][0]["function"]["name"] == "get_weather"


def test_worker_marks_unsupported_tools_as_not_retryable(monkeypatch):
    monkeypatch.setattr(runners, "open_stream",
                        lambda *a, **kw: FakeStream(400, ['{"error": "gemma3:4b does not support tools"}']))
    with pytest.raises(runners.JobError, match="does not support tools"):
        runners.run_chat({"model": "gemma3:4b", "messages": [], "tools": TOOLS}, Ctx())


def test_batch_without_result_is_not_retryable(monkeypatch, tmp_path):
    """A program that exits 0 without writing a result fails the same everywhere: fail once, don't retry on 3 PCs."""
    import subprocess as sp

    class P:
        returncode = 0
        stdout = iter(())

        def poll(self):
            return 0

    monkeypatch.setattr(runners, "ALLOWED_IMAGES", ["img"])
    monkeypatch.setattr(runners.subprocess, "run", lambda *a, **kw: sp.CompletedProcess(a, 0))
    monkeypatch.setattr(runners.subprocess, "Popen", lambda *a, **kw: P())

    class C:
        tag = "t"
        workdir, job_id, worker_id, cpu_score = tmp_path, 1, 1, 1.0

        def download_checkpoint(self): return None

        def upload_checkpoint(self, _): pass

        def should_stop(self): return False

        def log(self, *_): pass

    with pytest.raises(runners.JobError, match="output"):
        runners.run_batch({"image": "img", "command": ["python", "-c", "print(1)"]}, C())


def test_worker_stops_a_cancelled_chat(monkeypatch):
    """A chat whose job was cancelled (e.g. its agent task was cancelled) stops reading tokens, which frees the GPU."""
    lines = [json.dumps({"message": {"role": "assistant", "content": "word "}})] * 1000
    seen = []

    class Stopping(Ctx):
        def log(self, *_):
            self.stop = True  # cancelled right after the chat started

        def stream(self, d):
            seen.append(d)

    monkeypatch.setattr(runners, "open_stream", lambda *a, **kw: FakeStream(200, lines))
    with pytest.raises(runners.Released):
        runners.run_chat({"model": "llama3.1:8b", "messages": []}, Stopping())
    assert seen == []  # stopped before forwarding any tokens
