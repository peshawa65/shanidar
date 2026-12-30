"""Images on vision-capable local/community models; text-only models keep refusing them."""
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from shanidar import config
from shanidar.coordinator.app import create_app
from shanidar.worker import probe

PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
VISION = {"job_types": ["chat"], "models": ["gemma3:4b", "llama3.1:8b"], "vram_gb": 8, "ram_gb": 16, "gpu_name": "RTX",
          "model_caps": {"gemma3:4b": ["completion", "vision"], "llama3.1:8b": ["completion", "tools"]}}
NO_VISION_GEMMA = {**VISION, "model_caps": {"gemma3:4b": ["completion"]}}   # e.g. an older build without vision


def img_msg(url=f"data:image/png;base64,{PNG}"):
    return [{"role": "user", "content": [{"type": "text", "text": "What colour is this?"},
                                         {"type": "image_url", "image_url": {"url": url}}]}]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PREFER_WINDOW_S", 0)
    with TestClient(create_app(tmp_path, sweep=False)) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        yield c, admin


def register(c, who, name, caps):
    r = c.post("/workers/register", json={"name": name, "caps": caps}, headers=who).json()
    return {"Authorization": f"Bearer {r['token']}"}


def test_text_only_model_refuses_images(env):
    c, admin = env
    register(c, admin, "pc", VISION)
    r = c.post("/v1/chat/completions", headers=admin, json={"model": "local/llama3.1:8b", "messages": img_msg()})
    assert r.status_code == 400 and "can't see images" in r.json()["error"]["message"]


def test_links_are_refused_coordinator_never_fetches_urls(env):
    c, admin = env
    register(c, admin, "pc", VISION)
    r = c.post("/v1/chat/completions", headers=admin, json={"model": "local/gemma3:4b",
                                                            "messages": img_msg("http://169.254.169.254/x.png")})
    assert r.status_code == 400 and "data: URLs" in r.json()["error"]["message"]


def test_vision_model_gets_images_and_only_vision_capable_pcs_take_it(env):
    c, admin = env
    blind = register(c, admin, "old-pc", NO_VISION_GEMMA)
    seeing = register(c, admin, "new-pc", VISION)
    out, seen = {}, {}

    def worker():
        for _ in range(300):
            assert c.post("/worker/lease", params={"wait": 0}, headers=blind).status_code == 204
            r = c.post("/worker/lease", params={"wait": 0}, headers=seeing)
            if r.status_code == 200:
                seen["job"] = r.json()
                c.post(f"/worker/jobs/{r.json()['id']}/complete", headers=seeing,
                       json={"result": {"message": {"role": "assistant", "content": "Red."}, "eval_count": 2}})
                return

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    r = c.post("/v1/chat/completions", headers=admin, json={"model": "local/gemma3:4b", "messages": img_msg()})
    t.join(5)
    assert r.json()["choices"][0]["message"]["content"] == "Red."
    m = seen["job"]["spec"]["messages"][0]
    assert m == {"role": "user", "content": "What colour is this?", "images": [PNG]}   # Ollama's format
    assert c.get(f"/jobs/{seen['job']['id']}", headers=admin).json()["requirements"]["needs_vision"] is True


def test_anthropic_image_block_reaches_ollama(env):
    c, admin = env
    pc = register(c, admin, "pc", VISION)
    seen = {}

    def worker():
        for _ in range(300):
            r = c.post("/worker/lease", params={"wait": 0}, headers=pc)
            if r.status_code == 200:
                seen["job"] = r.json()
                c.post(f"/worker/jobs/{r.json()['id']}/complete", headers=pc,
                       json={"result": {"message": {"role": "assistant", "content": "A dot."}, "eval_count": 2}})
                return

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    r = c.post("/v1/messages", headers={"x-api-key": admin["Authorization"][7:]}, json={
        "model": "local/gemma3:4b", "max_tokens": 20, "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}},
            {"type": "text", "text": "Describe."}]}]})
    t.join(5)
    assert r.json()["content"][0]["text"] == "A dot." and seen["job"]["spec"]["messages"][0]["images"] == [PNG]


def test_oversized_images_rejected(env, monkeypatch):
    from shanidar.coordinator import gateway
    c, admin = env
    register(c, admin, "pc", VISION)
    monkeypatch.setattr(gateway, "MAX_IMAGE_B64", 10)
    r = c.post("/v1/chat/completions", headers=admin, json={"model": "local/gemma3:4b", "messages": img_msg()})
    assert r.status_code == 400 and "too large" in r.json()["error"]["message"]


def test_probe_reads_capabilities_once_per_model_digest(monkeypatch):
    calls = []

    class R:
        def __init__(self, data): self._d = data

        def raise_for_status(self): pass

        def json(self): return self._d

    monkeypatch.setattr(probe, "_SHOW_CACHE", {})
    monkeypatch.setattr(probe.httpx, "post", lambda url, json, **kw: calls.append(json["model"]) or R(
        {"capabilities": ["completion", "vision"] if json["model"] == "gemma3:4b" else ["completion"]}))
    tags = [{"name": "gemma3:4b", "digest": "d1"}, {"name": "smollm2:135m", "digest": "d2"}]
    assert probe.model_capabilities(tags) == {"gemma3:4b": ["completion", "vision"], "smollm2:135m": ["completion"]}
    probe.model_capabilities(tags)
    assert calls == ["gemma3:4b", "smollm2:135m"]                       # cached: no second round of /api/show
