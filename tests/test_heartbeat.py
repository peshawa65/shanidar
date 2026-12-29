"""Leases must survive a slow PC (low memory, Ollama at a few tokens/s): heartbeats run on their own thread and
never wait on Ollama/Docker probes, keep a fixed beat, retry fast; job activity also counts as a sign of life."""
import threading
import time

import httpx
from fastapi.testclient import TestClient

from shanidar import config
from shanidar.coordinator import leases
from shanidar.coordinator.app import create_app
from shanidar.coordinator.db import now
from shanidar.worker import agent

CAPS = {"job_types": ["echo"], "models": [], "ram_gb": 16}


class FakeHB:
    """Stands in for the worker's heartbeat HTTP client; records when each heartbeat was sent."""

    def __init__(self, delay=0.0, fail_first=0, jobs=()):
        self.times, self.bodies, self.delay, self.fail_left, self.jobs = [], [], delay, fail_first, list(jobs)

    def post(self, path, json=None):
        self.times.append(time.monotonic())
        self.bodies.append(json)
        if self.delay:
            time.sleep(self.delay)
        if self.fail_left:
            self.fail_left -= 1
            raise httpx.ConnectError("coordinator unreachable")
        return httpx.Response(200, json={"jobs": self.jobs}, request=httpx.Request("POST", "http://c" + path))


def make_worker(tmp_path, hb, caps=lambda: dict(CAPS)):
    w = object.__new__(agent.Worker)       # skip __init__ (benchmark, registration over the network)
    w.home, w.stop, w.current_job, w.lost_jobs = tmp_path, threading.Event(), None, set()
    w.auto_reason, w.caps_dirty, w.latest_caps, w.caps_unsent = None, False, None, False
    w.low_memory_reason = None
    w._caps_lock, w.hb_http = threading.Lock(), hb
    w.caps = caps
    return w


def run_for(w, seconds, loops=("heartbeat_loop",)):
    ts = [threading.Thread(target=getattr(w, name), daemon=True) for name in loops]
    for t in ts:
        t.start()
    time.sleep(seconds)
    w.stop.set()
    for t in ts:
        t.join(5)


def gaps(times):
    return [b - a for a, b in zip(times, times[1:])]


def test_slow_capability_probe_never_delays_heartbeats(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HEARTBEAT_S", 0.1)

    def slow_caps():               # e.g. Ollama /api/tags + /api/show while it generates at 5 tok/s
        time.sleep(1.2)
        return dict(CAPS)

    hb = FakeHB()
    w = make_worker(tmp_path, hb, slow_caps)
    run_for(w, 2.0, ("caps_loop", "heartbeat_loop"))
    assert len(hb.times) >= 15 and max(gaps(hb.times)) < 0.5      # kept beating during the 1.2 s probe
    with_caps = [b for b in hb.bodies if "caps" in b]
    assert len(with_caps) == 1 and with_caps[0]["caps"] == CAPS   # probe result sent once, when ready


def test_fixed_beat_when_the_coordinator_is_slow(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HEARTBEAT_S", 0.2)
    hb = FakeHB(delay=0.15)            # each heartbeat takes 150 ms to answer
    run_for(make_worker(tmp_path, hb), 2.0)
    # old loop: wait 0.2 s AFTER each 0.15 s request -> ~6 beats; fixed beat -> ~10
    assert len(hb.times) >= 9 and max(gaps(hb.times)) < 0.3


def test_failed_heartbeat_is_retried_quickly(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HEARTBEAT_S", 5.0)
    hb = FakeHB(fail_first=2)
    run_for(make_worker(tmp_path, hb), 2.5)
    assert len(hb.times) == 3 and all(0.8 < g < 2.5 for g in gaps(hb.times))   # 1 s retries, not 5 s (a busy PC adds some)


def test_lost_lease_is_still_detected(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HEARTBEAT_S", 0.1)
    w = make_worker(tmp_path, FakeHB(jobs=[]))
    w.current_job = 42
    run_for(w, 0.3)
    assert 42 in w.lost_jobs


def test_slow_runner_on_the_main_thread_does_not_starve_heartbeats(tmp_path, monkeypatch):
    """A runner that hogs the main thread (CPU work + blocking I/O, like a 5 tok/s Ollama stream)."""
    monkeypatch.setattr(config, "HEARTBEAT_S", 0.1)
    hb = FakeHB(jobs=[7])
    w = make_worker(tmp_path, hb)

    def slow_runner(spec, ctx):
        end = time.monotonic() + 1.5
        while time.monotonic() < end:
            sum(i * i for i in range(20000))   # busy
            time.sleep(0.2)                    # waiting on a slow token
        return {"ok": True}

    class Http:
        def post(self, path, json=None):
            return httpx.Response(200, json={"credit": 0}, request=httpx.Request("POST", "http://c" + path))

    w.http, w.id, w.bench = Http(), 1, {}
    monkeypatch.setitem(agent.RUNNERS, "slow", slow_runner)
    t = threading.Thread(target=w.heartbeat_loop, daemon=True)
    t.start()
    w.run_job({"id": 7, "type": "slow", "spec": {}, "attempts": 1})
    w.stop.set()
    t.join(5)
    assert len(hb.times) >= 12 and max(gaps(hb.times)) < 0.5 and 7 not in w.lost_jobs


# ---- coordinator: activity (streamed tokens, logs, progress) is a sign of life ------------------------------------

def test_streaming_tokens_keep_the_lease_without_heartbeats(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LEASE_TTL_S", 1.0)
    app = create_app(tmp_path, sweep=False)
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        conn = app.state.db.conn
        w = c.post("/workers/register", json={"name": "slow-pc", "caps": CAPS}, headers=admin).json()
        wh = {"Authorization": f"Bearer {w['token']}"}
        jid = c.post("/jobs", json={"type": "echo", "spec": {"message": "x"}}, headers=admin).json()["id"]
        assert c.post("/worker/lease", params={"wait": 0}, headers=wh).json()["id"] == jid
        # 2.5 s (> TTL) with NO heartbeat, only slow output: a token every 0.3 s, a log line, progress
        end = time.monotonic() + 2.5
        while time.monotonic() < end:
            assert c.post(f"/worker/jobs/{jid}/stream", json={"attempt": 1, "delta": "tok "}, headers=wh).status_code == 200
            leases.expire(conn, now())
            time.sleep(0.3)
        assert c.post(f"/worker/jobs/{jid}/log", json={"text": "still going"}, headers=wh).status_code == 200
        assert c.post(f"/worker/jobs/{jid}/progress", json={"status": "x"}, headers=wh).status_code == 200
        assert conn.execute("SELECT state FROM jobs WHERE id = ?", (jid,)).fetchone()["state"] == "leased"
        # output stops and no heartbeat comes: the lease does expire and the job is requeued
        time.sleep(1.2)
        assert leases.expire(conn, now()) == [jid]
        assert conn.execute("SELECT state FROM jobs WHERE id = ?", (jid,)).fetchone()["state"] == "queued"
        # a worker that no longer holds the job can't keep it alive
        assert c.post(f"/worker/jobs/{jid}/stream", json={"attempt": 1, "delta": "x"}, headers=wh).status_code == 409


def test_touch_only_extends_never_shortens(tmp_path):
    app = create_app(tmp_path, sweep=False)
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        conn = app.state.db.conn
        w = c.post("/workers/register", json={"name": "pc", "caps": CAPS}, headers=admin).json()
        jid = c.post("/jobs", json={"type": "echo", "spec": {}}, headers=admin).json()["id"]
        c.post("/worker/lease", params={"wait": 0}, headers={"Authorization": f"Bearer {w['token']}"})
        far = now() + 1000
        conn.execute("UPDATE leases SET expires_at = ? WHERE job_id = ?", (far, jid))
        assert leases.touch(conn, jid, w["worker_id"], now())          # now + TTL < far: unchanged
        assert conn.execute("SELECT expires_at FROM leases WHERE job_id = ?", (jid,)).fetchone()[0] == far
        assert not leases.touch(conn, jid, w["worker_id"] + 99, now())  # not the holder


def test_a_restarted_worker_does_not_hold_its_old_job_for_ever(tmp_path, monkeypatch):
    """2026-12-24: killed and started again within a few seconds, a worker kept renewing the lease of the job it no longer knew. The job
    never ended and the PC got no other work."""
    with TestClient(create_app(tmp_path, sweep=False)) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        job = lambda: c.post("/jobs", json={"type": "echo", "spec": {"message": "x"}}, headers=admin).json()["id"]  # noqa: E731
        ask = lambda: c.post("/worker/lease", params={"wait": 0}, headers=wh)  # noqa: E731
        wh = {"Authorization": f"Bearer {c.post('/workers/register', json={'name': 'pc', 'caps': CAPS}, headers=admin).json()['token']}"}
        first, second = job(), job()
        conn = c.app.state.db.conn
        assert ask().json()["id"] == first
        assert ask().status_code == 204                                            # asked twice at once: the first answer may be on its way
        assert c.post("/worker/heartbeat", json={}, headers=wh).json()["jobs"] == [first]
        conn.execute("UPDATE leases SET granted_at = granted_at - 60")              # a minute later it asks again: so it has no job in hand
        ask()
        c.post("/worker/heartbeat", json={}, headers=wh)
        got = conn.execute("SELECT status FROM leases WHERE job_id = ? ORDER BY id", (first,)).fetchall()
        assert got[0]["status"] == "expired"
        r = ask()                                                                   # and it gets work again
        assert r.status_code == 200 and r.json()["id"] in (first, second)
        assert c.get(f"/jobs/{first}", headers=admin).json()["attempts"] >= 1        # the lost try counts, so a job that kills workers ends
