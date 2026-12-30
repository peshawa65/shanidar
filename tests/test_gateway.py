"""Model gateway: routing, bring-your-own-key providers (mocked), local models, OpenAI format."""
import json
import sqlite3
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from shanidar import config
from shanidar.coordinator import providers
from shanidar.coordinator.app import create_app

CAPS = {"job_types": ["chat"], "models": ["gemma3:4b"], "vram_gb": 8, "ram_gb": 16, "gpu_name": "RTX"}
GOOD_KEY = "sk-test-GOOD-1234"


class FakeProvider:
    """Stands in for OpenAI/Anthropic/etc. Records what the coordinator sent."""
    def __init__(self):
        self.calls = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if request.headers.get("authorization") != f"Bearer {GOOD_KEY}":
            return httpx.Response(401, json={"error": {"message": "bad key"}})
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-4o-mini"}, {"id": "gpt-4o"}]})
        body = json.loads(request.content)
        if body.get("stream"):
            sse = ('data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
                   'data: {"choices":[{"delta":{"content":" there"}}]}\n\ndata: [DONE]\n\n')
            return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={
            "id": "x", "object": "chat.completion", "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi from " + body["model"]},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}})


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PREFER_WINDOW_S", 0)
    fake = FakeProvider()
    app = create_app(tmp_path, sweep=False)
    app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(fake))
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        user = {"Authorization": f"Bearer {c.post('/auth/signup', json={'name': 'dana', 'password': 'correct horse'}).json()['api_key']}"}
        yield c, admin, user, fake, tmp_path


def register(c, auth, name):
    r = c.post("/workers/register", json={"name": name, "caps": CAPS}, headers=auth).json()
    return r["worker_id"], {"Authorization": f"Bearer {r['token']}"}


def test_route_parsing():
    assert providers.route("local/gemma3:4b") == providers.Route("local", "gemma3:4b")
    assert providers.route("openai/gpt-4o-mini") == providers.Route("provider", "gpt-4o-mini", "openai")
    assert providers.route("openrouter/anthropic/claude-x") == providers.Route("provider", "anthropic/claude-x", "openrouter")
    assert providers.route("gemma3:4b") == providers.Route("community", "gemma3:4b")
    assert providers.route("huihui_ai/qwen3:8b") == providers.Route("community", "huihui_ai/qwen3:8b")


def test_connect_verifies_and_encrypts_key(env):
    c, _, user, _, tmp = env
    assert c.put("/connections/openai", json={"api_key": "sk-test-BAD-0000"}, headers=user).status_code == 400
    r = c.put("/connections/openai", json={"api_key": GOOD_KEY}, headers=user).json()
    assert r == {"provider": "openai", "status": "verified", "key": "…1234"}
    assert c.get("/connections", headers=user).json()[0]["key"] == "…1234"
    raw = sqlite3.connect(tmp / "shanidar.db").execute("SELECT key_enc FROM provider_keys").fetchone()[0]
    assert GOOD_KEY.encode() not in raw  # encrypted at rest


def test_provider_chat_uses_users_own_key_and_strips_prefix(env):
    c, _, user, fake, _ = env
    msg = {"messages": [{"role": "user", "content": "hi"}]}
    assert c.post("/v1/chat/completions", json={"model": "openai/gpt-4o-mini", **msg}, headers=user).status_code == 400
    c.put("/connections/openai", json={"api_key": GOOD_KEY}, headers=user)
    r = c.post("/v1/chat/completions", json={"model": "openai/gpt-4o-mini", **msg}, headers=user)
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "Hi from gpt-4o-mini"
    sent = fake.calls[-1]
    assert str(sent.url) == "https://api.openai.com/v1/chat/completions"
    assert json.loads(sent.content)["model"] == "gpt-4o-mini"
    u = c.get("/usage", headers=user).json()[0]
    assert (u["route"], u["provider"], u["prompt_tokens"], u["completion_tokens"]) == ("provider", "openai", 5, 3)


def test_provider_streaming_passthrough(env):
    c, _, user, _, _ = env
    c.put("/connections/openai", json={"api_key": GOOD_KEY}, headers=user)
    with c.stream("POST", "/v1/chat/completions", headers=user, json={
            "model": "openai/gpt-4o", "stream": True, "messages": [{"role": "user", "content": "hi"}]}) as r:
        body = "".join(r.iter_text())
    assert '"Hi"' in body and '" there"' in body and "[DONE]" in body


def test_models_lists_local_community_and_provider(env):
    c, admin, user, _, _ = env
    register(c, user, "dana-pc")      # dana's own machine
    register(c, admin, "community-1")
    c.put("/connections/openai", json={"api_key": GOOD_KEY}, headers=user)
    ids = {m["id"] for m in c.get("/v1/models", headers=user).json()["data"]}
    assert {"local/gemma3:4b", "community/gemma3:4b", "openai/gpt-4o-mini", "openai/gpt-4o"} <= ids
    admin_ids = {m["id"] for m in c.get("/v1/models", headers=admin).json()["data"]}
    assert "openai/gpt-4o" not in admin_ids  # keys are per user


def test_local_model_runs_only_on_my_pc_and_is_free(env):
    c, admin, user, _, _ = env
    msg = {"model": "local/gemma3:4b", "messages": [{"role": "user", "content": "hi"}]}
    r = c.post("/v1/chat/completions", json=msg, headers=user)
    assert r.status_code == 404 and r.json()["error"]["type"] == "model_not_found"

    _, community = register(c, admin, "someone-else")
    _, mine = register(c, user, "dana-pc")
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", c.post("/v1/chat/completions", json=msg, headers=user)),
                         daemon=True)  # a failed assertion below mustn't leave the test run hanging
    t.start()
    job = None
    for _ in range(100):
        assert c.post("/worker/lease", params={"wait": 0}, headers=community).status_code == 204
        got = c.post("/worker/lease", params={"wait": 0}, headers=mine)
        if got.status_code == 200:
            job = got.json()
            break
    full = c.get(f"/jobs/{job['id']}", headers=user).json()                          # the PC itself isn't told this
    assert full["requirements"]["owner_only"] is not None and full["classification"] == "private"
    c.post(f"/worker/jobs/{job['id']}/complete", headers=mine, json={"result": {
        "message": {"role": "assistant", "content": "local hello"}, "eval_count": 4, "prompt_eval_count": 2}})
    t.join(10)
    body = out["r"].json()
    assert body["choices"][0]["message"]["content"] == "local hello"
    assert body["usage"] == {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6}
    assert body["shanidar"]["route"] == "local"
    assert c.get("/ledger", headers=user).json()["entries"] == []                     # no self-credit
    assert c.get("/me", headers=user).json()["free_chats"]["used_24h"] == 0           # not counted as free tier


def test_custom_endpoint_cannot_target_private_network(env):
    c, _, user, _, _ = env
    r = c.put("/connections/custom", json={"api_key": GOOD_KEY, "base_url": "https://127.0.0.1/v1"}, headers=user)
    assert r.status_code == 422
    r = c.put("/connections/custom", json={"api_key": GOOD_KEY, "base_url": "http://example.com/v1"}, headers=user)
    assert r.status_code == 422
