"""A PC in the group gets what it needs for a job, and nothing about the person who asked or about other PCs."""
import json

import pytest
from fastapi.testclient import TestClient

from shanidar import config
from shanidar.coordinator import leases
from shanidar.coordinator.app import create_app
from shanidar.coordinator.db import ADDED_COLUMNS

CAPS = {"job_types": ["echo", "chat", "batch", "pull"], "models": ["gemma3:4b"], "images": ["shanidar/py-numpy:1"], "cpu_cores": 8, "ram_gb": 32, "vram_gb": 8, "isolation": "vm"}
FIELDS = {"id", "type", "spec", "attempts", "requirements", "owner_job", "lease_id", "state"}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PREFER_WINDOW_S", 0)
    with TestClient(create_app(tmp_path, sweep=False)) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        pcs = [{"Authorization": f"Bearer {c.post('/workers/register', json={'name': n, 'caps': CAPS}, headers=admin).json()['token']}"} for n in ("one", "two")]
        quentin = {"Authorization": f"Bearer {c.post('/users', json={'name': 'Quentin'}, headers=admin).json()['api_key']}"}
        yield c, admin, quentin, pcs


@pytest.mark.parametrize("body", [
    {"type": "echo", "spec": {"message": "x"}}, {"type": "chat", "spec": {"model": "gemma3:4b", "messages": []}, "requirements": {"model": "gemma3:4b"}},
    {"type": "batch", "spec": {"image": "shanidar/py-numpy:1", "command": ["python"], "cpus": 1, "memory_mb": 256}}])
def test_only_the_fields_on_the_list(env, body):
    c, admin, quentin, (one, two) = env
    job = c.post("/jobs", json={**body, "name": "Quentin's thesis"}, headers=quentin).json()
    first = c.post("/worker/lease", params={"wait": 0}, headers=one).json()
    c.post(f"/worker/jobs/{job['id']}/fail", json={"error": "RuntimeError: x"}, headers=one)
    got = c.post("/worker/lease", params={"wait": 0}, headers=two).json()                       # now the job knows which PC to avoid
    for j in (first, got):
        assert set(j) == FIELDS and j["id"] == job["id"] and j["owner_job"] is False and j["spec"]["message" if body["type"] == "echo" else "model" if body["type"] == "chat" else "image"]
        assert set(j["requirements"]) <= {"isolation", "model"}
        assert "Quentin" not in json.dumps(j) and "user" not in json.dumps(j) and "avoid" not in json.dumps(j)
    assert first["attempts"] == 1 and got["attempts"] == 2


def test_a_new_column_does_not_go_out_by_itself():
    row = {k: "SECRET" for k in ADDED_COLUMNS["jobs"]} | {"id": 1, "type": "echo", "spec": {}, "attempts": 0, "user_id": 7, "something_new": "SECRET",
                                                           "requirements": {"owner_only": 7, "target_worker": 3, "isolation": "vm", "later": "SECRET"}}
    out = leases._for_worker(row, False, 5)
    assert "SECRET" not in json.dumps(out) and out["requirements"] == {"isolation": "vm"}


def test_its_owner_is_told_that_it_is_their_own_job(env):
    c, admin, _, (one, _two) = env
    c.post("/jobs", json={"type": "echo", "spec": {"message": "x"}}, headers=admin)
    assert c.post("/worker/lease", params={"wait": 0}, headers=one).json()["owner_job"] is True
