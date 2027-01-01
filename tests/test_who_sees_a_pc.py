"""The list of computers: the owner and the host see everything, other members only what they need, and only PCs that work for others."""
import io
import json
import re
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from shanidar.coordinator import scheduler
from shanidar.coordinator.app import create_app
from shanidar.worker import agent

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("sharing", "own-use", "waiting", "gone")
CAPS = {"job_types": ["echo", "batch"], "models": ["my-diary-model"], "os": "windows", "os_version": "11 build 26300", "hostname": "SARAS-LAPTOP", "gpu_name": "RTX", "vram_gb": 8,
        "cpu_cores": 7, "ram_gb": 31.9, "isolation_detail": "Docker 29.1 on SARAS-LAPTOP", "owner_limits": {"hours": "23:00-06:30"}, "ai_sandbox": {"kind": "vm", "models": ["m"], "path": "C:\\Users\\Sara"}}
MAY = {"id", "name", "owner_user_id", "state", "trusted", "approved", "shares", "for_you", "busy", "reliability", "last_seen", "caps"}
MAY_CAPS = {"os", "gpu_name", "vram_gb", "job_types", "isolation", "isolation_ai", "ai_sandbox"}


@pytest.fixture
def group(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "host_agreed", lambda w: bool(w.get("trusted") or w.get("approved") or (w.get("approved") is None and w.get("join_code_id"))))
    with TestClient(create_app(tmp_path, sweep=False)) as c:
        host = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        key = {n: {"Authorization": "Bearer " + c.post("/users", json={"name": n}, headers=host).json()["api_key"]} for n in ("sara", "karwan")}
        code = c.post("/admin/join-codes", json={"uses": 9}, headers=host).json()["code"]
        pcs = {}
        for n in NAMES:
            body = {"name": f"saras-{n}", "caps": {**CAPS, **({"only_my_jobs": True} if n == "own-use" else {})}}
            pcs[n] = (c.post("/workers/register", json=body, headers=key["sara"]) if n == "waiting" else c.post("/workers/join", json={**body, "code": code}, headers=key["sara"])).json()
            pcs[n]["h"] = {"Authorization": f"Bearer {pcs[n]['token']}"}
            c.post("/worker/heartbeat", json={"in_use": True}, headers=pcs[n]["h"])
        c.post("/worker/leave", headers=pcs["gone"]["h"])
        yield c, host, key, pcs


def test_who_sees_which_pc(group):
    c, host, key, pcs = group
    see = lambda h: {w["name"]: w for w in c.get("/workers", headers=h).json()}  # noqa: E731
    for h in (host, key["sara"]):
        seen = see(h)
        assert set(seen) == {f"saras-{n}" for n in NAMES} and seen["saras-sharing"]["caps"]["hostname"] == "SARAS-LAPTOP" and seen["saras-sharing"]["state"] == "in_use"
        assert not any("token" in k for w in seen.values() for k in w)
    got = c.get("/workers", headers=key["karwan"])
    (w,) = got.json()
    assert w["id"] == pcs["sharing"]["worker_id"] and w["name"] == f"Computer {w['id']}"
    assert set(w) <= MAY and set(w["caps"]) <= MAY_CAPS and set(w["caps"]["ai_sandbox"]) <= {"kind", "models", "gpu"}          # a list of what may be seen
    assert w["state"] == "paused" and w["last_seen"] is None and w["owner_user_id"] is None                              # not: its owner sits at it now
    for secret in ("sara", "SARAS", "23:00", "diary", "26300", "31.9", "Docker"):
        assert secret.lower() not in got.text.lower()
    c.post("/worker/heartbeat", json={}, headers=pcs["sharing"]["h"])
    assert c.get("/workers", headers=key["karwan"]).json()[0]["state"] == "online"


def test_someone_elses_job_details_hold_no_name(group):
    c, host, key, pcs = group
    wh = pcs["sharing"]["h"]
    c.post("/worker/heartbeat", json={}, headers=wh)
    job = c.post("/jobs", json={"type": "echo", "spec": {"message": "hi"}}, headers=key["karwan"])
    job = job.json()["id"]
    assert c.post("/worker/lease", params={"wait": 0}, headers=wh).json()["id"] == job
    c.post(f"/worker/jobs/{job}/fail", json={"error": "OSError: C:\\Users\\Sara on SARAS-LAPTOP is full", "retryable": False}, headers=wh)
    for path in (f"/jobs/{job}", "/jobs", "/ledger", "/usage", "/history/chats"):
        r = c.get(path, headers=key["karwan"])
        assert r.status_code == 200 and "sara" not in r.text.lower()
    assert "SARAS-LAPTOP" in c.get(f"/jobs/{job}", headers=host).text


# ---- a PC's name is never sent without a word ------------------------------------------------------------------------------
def test_the_name_is_asked_and_neutral(monkeypatch, capsys):
    monkeypatch.setattr("platform.node", lambda: "SARAS-LAPTOP")
    asked = []
    assert re.fullmatch(r"PC-\d{4}", agent.ask_name(lambda q: asked.append(q) or "  "))
    assert re.search(r"\[PC-\d{4}\]", asked[0]) and "person who runs the group sees the name" in asked[0] and "SARA" not in asked[0]
    assert agent.ask_name(lambda q: "  old   tower ") == "old tower" and len(agent.ask_name(lambda q: "x" * 200)) == 64

    def nobody(q):
        raise EOFError
    assert agent.ask_name(nobody).startswith("PC-")
    monkeypatch.setattr(sys, "stdin", io.StringIO("saras-pc\n"))                          # a script: no question
    assert agent.ask_name().startswith("PC-") and "--name" in capsys.readouterr().out


def test_joining_sends_no_computer_name(tmp_path, monkeypatch):
    sent = []

    class R:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"worker_id": 1, "token": "t", "user": "u"}
    monkeypatch.setattr("platform.node", lambda: "SARAS-LAPTOP")
    monkeypatch.setattr(agent.probe, "benchmark", lambda: {"cpu_score": 1, "measured_at": 9e12})
    monkeypatch.setattr(agent.probe, "capabilities", lambda *a: {"job_types": ["echo"], "cpu_cores": 1, "ram_gb": 1})
    monkeypatch.setattr(agent.httpx.Client, "post", lambda self, url, **k: sent.append(k["json"]) or R())
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    agent.Worker("http://g", tmp_path / "w", None, None, None, None, False, join_code="A-B")
    assert sent[0]["name"].startswith("PC-") and "SARAS" not in json.dumps(sent)
    agent.Worker("http://g", tmp_path / "w", None, None, None, None, False)                  # joined already: nothing is asked or sent
    assert len(sent) == 1


def test_no_program_of_ours_takes_the_computers_name():
    for f in [*(ROOT / "shanidar").rglob("*.py"), *(ROOT / "scripts").glob("install*")]:
        text = f.read_text(encoding="utf-8")
        assert not re.search(r"platform\.node\(|gethostname\(|env:COMPUTERNAME|\$\(hostname", text), f
