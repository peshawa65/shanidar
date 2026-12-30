"""/v1/embeddings: local/community via Ollama workers, providers passed through, OpenAI response format."""
import base64
import json
import struct
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from shanidar.coordinator.app import create_app
from shanidar.worker import runners

KEY = "sk-test-GOOD-1234"
CAPS = {"job_types": ["chat", "embed"], "models": ["all-minilm"], "vram_gb": 8, "ram_gb": 16, "gpu_name": "RTX"}
VECS = [[0.5, -0.25, 1.0], [0.0, 0.125, -1.5]]


def provider(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/models"):
        return httpx.Response(200, json={"data": []})
    body = json.loads(request.content)
    return httpx.Response(200, json={"object": "list", "model": body["model"], "usage": {"prompt_tokens": 4, "total_tokens": 4},
                                     "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}]})


@pytest.fixture
def env(tmp_path):
    app = create_app(tmp_path, sweep=False)
    app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(provider))
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        yield c, admin


def with_worker(c, admin, body, result=None, fail=None):
    w = c.post("/workers/register", json={"name": "pc", "caps": CAPS}, headers=admin).json()
    wh = {"Authorization": f"Bearer {w['token']}"}
    seen = {}

    def worker():
        for _ in range(200):
            r = c.post("/worker/lease", params={"wait": 0}, headers=wh)
            if r.status_code == 200:
                seen["job"] = r.json()
                if fail:
                    c.post(f"/worker/jobs/{r.json()['id']}/fail", json={"error": fail, "retryable": False}, headers=wh)
                else:
                    c.post(f"/worker/jobs/{r.json()['id']}/complete", json={"result": result}, headers=wh)
                return

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    resp = c.post("/v1/embeddings", json=body, headers=admin)
    t.join(5)
    return seen.get("job"), resp


RESULT = {"model": "all-minilm", "embeddings": VECS, "prompt_eval_count": 7, "dimensions": 3}


def test_local_embeddings_openai_format(env):
    c, admin = env
    job, r = with_worker(c, admin, {"model": "local/all-minilm", "input": ["سڵاو", "hello"]}, RESULT)
    assert job["type"] == "embed" and job["spec"]["input"] == ["سڵاو", "hello"]
    assert c.get(f"/jobs/{job['id']}", headers=admin).json()["classification"] == "private"
    d = r.json()
    assert [e["embedding"] for e in d["data"]] == VECS and [e["index"] for e in d["data"]] == [0, 1]
    assert d["usage"] == {"prompt_tokens": 7, "total_tokens": 7} and d["shanidar"]["dimensions"] == 3


def test_base64_encoding_matches_openai_sdk_decoding(env):
    c, admin = env
    _, r = with_worker(c, admin, {"model": "community/all-minilm", "input": "one", "encoding_format": "base64"}, RESULT)
    raw = base64.b64decode(r.json()["data"][0]["embedding"])
    assert list(struct.unpack(f"<{len(raw) // 4}f", raw)) == VECS[0]   # float32 little-endian, like OpenAI


def test_validation(env):
    c, admin = env
    assert c.post("/v1/embeddings", json={"input": "x"}, headers=admin).status_code == 400              # no model
    assert c.post("/v1/embeddings", json={"model": "local/m", "input": []}, headers=admin).status_code == 400
    assert c.post("/v1/embeddings", json={"model": "local/m", "input": [[1, 2]]}, headers=admin).status_code == 400
    assert c.post("/v1/embeddings", json={"model": "local/m", "input": ["x"] * 300}, headers=admin).status_code == 413
    r = c.post("/v1/embeddings", json={"model": "community/nobody-has-it", "input": "x"}, headers=admin)
    assert r.status_code == 404 and r.json()["error"]["type"] == "model_not_found"      # immediate, no orphan job


def test_model_that_cannot_embed_is_a_400(env):
    c, admin = env
    _, r = with_worker(c, admin, {"model": "local/all-minilm", "input": "x"},
                       fail="JobError: ollama 400: model does not support embeddings")
    assert r.status_code == 400 and "does not support embeddings" in r.json()["error"]["message"]


def test_provider_embeddings_pass_through_with_users_key(env):
    c, admin = env
    assert c.post("/v1/embeddings", json={"model": "openai/text-embedding-3-small", "input": "x"},
                  headers=admin).status_code == 400                                     # no key connected yet
    c.put("/connections/openai", json={"api_key": KEY}, headers=admin)
    r = c.post("/v1/embeddings", json={"model": "openai/text-embedding-3-small", "input": "x"}, headers=admin)
    assert r.status_code == 200 and r.json()["model"] == "text-embedding-3-small"
    assert r.headers["X-Shanidar-Model"] == "openai/text-embedding-3-small"


def test_worker_embed_calls_ollama(monkeypatch):
    class Resp:
        status_code = 200

        @staticmethod
        def json():
            return {"embeddings": VECS, "prompt_eval_count": 5}

    sent = {}
    monkeypatch.setattr(runners.httpx, "post", lambda url, json, **kw: sent.update(url=url, body=json) or Resp())

    class Ctx:
        def log(self, *_): pass

    res = runners.run_embed({"model": "all-minilm", "input": ["a", "b"]}, Ctx())
    assert sent["url"].endswith("/api/embed") and sent["body"]["input"] == ["a", "b"]
    assert res["embeddings"] == VECS and res["dimensions"] == 3


# ---------- community embeddings: free by default, an optional daily limit can be set ----------
def test_community_embeds_are_unlimited_by_default(env):
    from shanidar import config
    c, admin = env
    assert config.FREE_EMBEDS_PER_DAY == 0 or "SHANIDAR_FREE_EMBEDS" in __import__("os").environ
    user = {"Authorization": f"Bearer {c.post('/users', json={'name': 'gil'}, headers=admin).json()['api_key']}"}
    assert c.get("/me", headers=user).json()["free_embeds"]["limit"] is None


def test_community_embed_quota_local_and_providers_free(env, monkeypatch):
    from shanidar import config
    c, admin = env
    monkeypatch.setattr(config, "FREE_EMBEDS_PER_DAY", 2)
    user = {"Authorization": f"Bearer {c.post('/users', json={'name': 'eve'}, headers=admin).json()['api_key']}"}
    w = c.post("/workers/register", json={"name": "community-pc", "caps": CAPS}, headers=admin).json()
    wh = {"Authorization": f"Bearer {w['token']}"}

    def serve_one():
        for _ in range(200):
            r = c.post("/worker/lease", params={"wait": 0}, headers=wh)
            if r.status_code == 200:
                c.post(f"/worker/jobs/{r.json()['id']}/complete", json={"result": RESULT}, headers=wh)
                return

    for _ in range(2):
        t = threading.Thread(target=serve_one, daemon=True)
        t.start()
        assert c.post("/v1/embeddings", json={"model": "community/all-minilm", "input": "x"}, headers=user).status_code == 200
        t.join(5)
    r = c.post("/v1/embeddings", json={"model": "community/all-minilm", "input": "x"}, headers=user)
    assert r.status_code == 429 and r.json()["error"]["type"] == "rate_limit_exceeded"
    me = c.get("/me", headers=user).json()
    assert me["free_embeds"] == {"used_24h": 2, "limit": 2}
    assert me["free_chats"]["used_24h"] == 0                             # separate from the chat limit
    # own provider key is not limited
    c.put("/connections/openai", json={"api_key": KEY}, headers=user)
    assert c.post("/v1/embeddings", json={"model": "openai/text-embedding-3-small", "input": "x"},
                  headers=user).status_code == 200
    assert c.get("/me", headers=admin).json()["free_embeds"]["limit"] is None   # admin exempt


def test_local_embeds_do_not_count(env, monkeypatch):
    from shanidar import config
    c, admin = env
    monkeypatch.setattr(config, "FREE_EMBEDS_PER_DAY", 1)
    # with_worker registers a fresh worker per call; without this the idle first worker keeps priority for
    # PREFER_WINDOW_S and the fake second worker gives up polling first
    monkeypatch.setattr(config, "PREFER_WINDOW_S", 0)
    user = {"Authorization": f"Bearer {c.post('/users', json={'name': 'fay'}, headers=admin).json()['api_key']}"}
    for _ in range(2):  # two local requests: neither is blocked nor counted
        _, r = with_worker(c, user, {"model": "local/all-minilm", "input": "x"}, RESULT)
        assert r.status_code == 200
    assert c.get("/me", headers=user).json()["free_embeds"]["used_24h"] == 0
