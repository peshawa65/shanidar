"""Accounts, free-tier quota, volunteer verification, live streaming."""
import json

import pytest
from fastapi.testclient import TestClient

from shanidar import config
from shanidar.coordinator.app import create_app

BATCH = {"image": "shanidar/py-numpy:1", "command": ["python", "/app/train.py"], "cpus": 2, "memory_mb": 512}
CAPS = {"job_types": ["echo", "chat", "batch"], "models": ["gemma3:4b"], "images": ["shanidar/py-numpy:1"],
        "vram_gb": 8, "ram_gb": 16, "cpu_cores": 8, "gpu_name": "RTX",
        "isolation": "vm", "sandbox_engine": {"backend": "cpu", "models": ["gemma3:4b"]}}  # volunteers: sandboxed only
RESULT = {"final_test_acc": 0.615, "history": [{"epoch": 1, "test_acc": 0.36}], "normalized_seconds": 10}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PREFER_WINDOW_S", 0)
    with TestClient(create_app(tmp_path, sweep=False)) as c:
        yield c, {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}


def bearer(key):
    return {"Authorization": f"Bearer {key}"}


def register(c, auth, name):
    r = c.post("/workers/register", json={"name": name, "caps": CAPS}, headers=auth).json()
    return r["worker_id"], bearer(r["token"])


# ---------- accounts ----------
def test_signup_login_and_bad_password(env):
    c, _ = env
    k1 = c.post("/auth/signup", json={"name": "alice", "password": "correct horse"}).json()["api_key"]
    assert c.get("/me", headers=bearer(k1)).json()["name"] == "alice"
    assert c.post("/auth/signup", json={"name": "ALICE", "password": "whatever123"}).status_code == 409
    assert c.post("/auth/login", json={"name": "alice", "password": "wrong pass"}).status_code == 401
    k2 = c.post("/auth/login", json={"name": "alice", "password": "correct horse"}).json()["api_key"]
    assert k2 != k1 and c.get("/me", headers=bearer(k1)).status_code == 200  # both sessions valid


def test_login_is_rate_limited(env):
    c, _ = env
    c.post("/auth/signup", json={"name": "bob", "password": "correct horse"})
    for _ in range(5):
        c.post("/auth/login", json={"name": "bob", "password": "nope nope"})
    assert c.post("/auth/login", json={"name": "bob", "password": "correct horse"}).status_code == 429


def test_free_chat_quota(env, monkeypatch):
    c, admin = env
    monkeypatch.setattr(config, "FREE_CHATS_PER_DAY", 2)
    key = c.post("/auth/signup", json={"name": "carol", "password": "correct horse"}).json()["api_key"]
    msg = {"messages": [{"role": "user", "content": "hi"}]}
    assert c.post("/chat", json=msg, headers=bearer(key)).status_code == 200
    assert c.post("/chat", json=msg, headers=bearer(key)).status_code == 200
    assert c.post("/chat", json=msg, headers=bearer(key)).status_code == 429
    assert c.get("/me", headers=bearer(key)).json()["free_chats"] == {"used_24h": 2, "limit": 2}
    for _ in range(3):
        assert c.post("/chat", json=msg, headers=admin).status_code == 200  # admin exempt


# ---------- verification ----------
def volunteer_finishes_batch(c, admin, result):
    vol_key = c.post("/auth/signup", json={"name": "vol", "password": "correct horse"}).json()["api_key"]
    vol_id, vol = register(c, bearer(vol_key), "vol-pc")
    job = c.post("/jobs", json={"type": "batch", "spec": BATCH}, headers=admin).json()
    assert c.post("/worker/lease", params={"wait": 0}, headers=vol).json()["id"] == job["id"]
    c.post(f"/worker/jobs/{job['id']}/complete", json={"result": result}, headers=vol)
    return vol_key, vol_id, vol, job


def test_verification_pass_releases_credit(env, monkeypatch):
    c, admin = env
    monkeypatch.setattr(config, "VERIFY_RATE", 1.0)
    vol_key, vol_id, vol, job = volunteer_finishes_batch(c, admin, RESULT)
    assert c.get("/ledger", headers=bearer(vol_key)).json()["balance"]["available"] == 0
    assert c.get(f"/jobs/{job['id']}", headers=admin).json()["verification"] == "pending"

    # the volunteer may not verify itself; a trusted worker picks up the re-run
    assert c.post("/worker/lease", params={"wait": 0}, headers=vol).status_code == 204
    _, trusted = register(c, admin, "trusted")
    v = c.post("/worker/lease", params={"wait": 0}, headers=trusted).json()
    assert c.get(f"/jobs/{v['id']}", headers=admin).json()["verifies_job_id"] == job["id"]          # the PC itself isn't told
    c.post(f"/worker/jobs/{v['id']}/complete", json={"result": {**RESULT, "normalized_seconds": 99}}, headers=trusted)

    bal = c.get("/ledger", headers=bearer(vol_key)).json()["balance"]
    assert bal["available"] == pytest.approx(0.01) and bal["held"] == 0
    assert c.get(f"/jobs/{job['id']}", headers=admin).json()["verification"] == "passed"


def test_verification_failure_forfeits_and_penalises(env, monkeypatch):
    c, admin = env
    monkeypatch.setattr(config, "VERIFY_RATE", 1.0)
    vol_key, vol_id, _, job = volunteer_finishes_batch(c, admin, {**RESULT, "final_test_acc": 0.99})  # faked
    _, trusted = register(c, admin, "trusted")
    v = c.post("/worker/lease", params={"wait": 0}, headers=trusted).json()
    c.post(f"/worker/jobs/{v['id']}/complete", json={"result": RESULT}, headers=trusted)
    bal = c.get("/ledger", headers=bearer(vol_key)).json()["balance"]
    assert bal == {"available": 0, "held": 0}
    w = {x["id"]: x for x in c.get("/workers", headers=admin).json()}[vol_id]
    assert w["verified_bad"] == 1 and w["reliability"] == pytest.approx(0.5)


def test_track_record_releases_unverifiable_chat_credit(env, monkeypatch):
    c, admin = env
    monkeypatch.setattr(config, "VERIFY_RATE", 1.0)
    monkeypatch.setattr(config, "TRUST_AFTER_PASSES", 1)
    vol_key = c.post("/auth/signup", json={"name": "vol", "password": "correct horse"}).json()["api_key"]
    _, vol = register(c, bearer(vol_key), "vol-pc")
    chat = c.post("/chat", json={"messages": [{"role": "user", "content": "hi"}]}, headers=admin).json()
    c.post("/worker/lease", params={"wait": 0}, headers=vol)
    c.post(f"/worker/jobs/{chat['id']}/complete", json={"result": {"eval_count": 100}}, headers=vol)
    assert c.get("/ledger", headers=bearer(vol_key)).json()["balance"]["held"] > 0

    batch = c.post("/jobs", json={"type": "batch", "spec": BATCH}, headers=admin).json()
    c.post("/worker/lease", params={"wait": 0}, headers=vol)
    c.post(f"/worker/jobs/{batch['id']}/complete", json={"result": RESULT}, headers=vol)
    _, trusted = register(c, admin, "trusted")
    v = c.post("/worker/lease", params={"wait": 0}, headers=trusted).json()
    c.post(f"/worker/jobs/{v['id']}/complete", json={"result": RESULT}, headers=trusted)

    bal = c.get("/ledger", headers=bearer(vol_key)).json()["balance"]
    assert bal["held"] == 0 and bal["available"] == pytest.approx(0.01 + 0.01)
    assert c.get(f"/jobs/{chat['id']}", headers=admin).json()["verification"] == "track_record"


def test_trusted_results_are_not_reverified(env, monkeypatch):
    c, admin = env
    monkeypatch.setattr(config, "VERIFY_RATE", 1.0)
    _, w = register(c, admin, "mine")
    job = c.post("/jobs", json={"type": "batch", "spec": BATCH}, headers=admin).json()
    c.post("/worker/lease", params={"wait": 0}, headers=w)
    c.post(f"/worker/jobs/{job['id']}/complete", json={"result": RESULT}, headers=w)
    assert len(c.get("/jobs", headers=admin).json()) == 1


# ---------- streaming ----------
def read_events(resp, stop_when):
    events, ev = [], None
    for line in resp.iter_lines():
        if line.startswith("event: "):
            ev = line[7:]
        elif line.startswith("data: "):
            events.append((ev, json.loads(line[6:])))
            if stop_when(events):
                break
    return events


def test_stream_shows_partial_text_then_final_result(env):
    c, admin = env
    _, w = register(c, admin, "gpu")
    job = c.post("/chat", json={"messages": [{"role": "user", "content": "hi"}]}, headers=admin).json()
    leased = c.post("/worker/lease", params={"wait": 0}, headers=w).json()
    for piece in ("Hel", "lo"):
        c.post(f"/worker/jobs/{job['id']}/stream", json={"attempt": leased["attempts"], "delta": piece}, headers=w)
    with c.stream("GET", f"/jobs/{job['id']}/stream", headers=admin) as r:
        ev = read_events(r, lambda es: any(e == "delta" for e, _ in es))
    assert ("delta", {"text": "Hello"}) in ev and ev[0][0] == "status"

    c.post(f"/worker/jobs/{job['id']}/complete",
           json={"result": {"message": {"role": "assistant", "content": "Hello"}, "eval_count": 2}}, headers=w)
    with c.stream("GET", f"/jobs/{job['id']}/stream", headers=admin) as r:
        ev = read_events(r, lambda es: es[-1][0] == "done")
    assert ev[-1][1]["result"]["message"]["content"] == "Hello"


def test_stream_delivers_tail_that_arrived_after_buffer_was_dropped(env):
    """Regression: a client that streamed 'Hel' must still receive 'lo world' when the job completes."""
    c, admin = env
    _, w = register(c, admin, "gpu")
    job = c.post("/chat", json={"messages": [{"role": "user", "content": "hi"}]}, headers=admin).json()
    leased = c.post("/worker/lease", params={"wait": 0}, headers=w).json()
    c.post(f"/worker/jobs/{job['id']}/stream", json={"attempt": leased["attempts"], "delta": "Hel"}, headers=w)
    with c.stream("GET", f"/jobs/{job['id']}/stream", headers=admin) as r:
        events, ev = [], None
        for line in r.iter_lines():
            if line.startswith("event: "):
                ev = line[7:]
            elif line.startswith("data: "):
                events.append((ev, json.loads(line[6:])))
                if ev == "delta" and len(events) == 2:  # got 'Hel' — now the worker finishes
                    c.post(f"/worker/jobs/{job['id']}/complete", json={"result": {
                        "message": {"role": "assistant", "content": "Hello world"}, "eval_count": 2}}, headers=w)
                if ev == "done":
                    break
    assert "".join(d["text"] for e, d in events if e == "delta") == "Hello world"


def test_only_lease_holder_can_stream(env):
    c, admin = env
    _, w1 = register(c, admin, "a")
    _, w2 = register(c, admin, "b")
    job = c.post("/chat", json={"messages": [{"role": "user", "content": "hi"}]}, headers=admin).json()
    c.post("/worker/lease", params={"wait": 0}, headers=w1)
    assert c.post(f"/worker/jobs/{job['id']}/stream", json={"attempt": 1, "delta": "x"}, headers=w2).status_code == 409
