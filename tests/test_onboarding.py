"""Volunteer onboarding: join codes (expiry, reuse, wrong code, revoke, untrusted by default), leaving,
the owner's limits file, and the `shanidar worker` controls."""
import json
import threading
from datetime import datetime
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from shanidar.cli import worker_cmd
from shanidar.coordinator import onboarding
from shanidar.coordinator.app import create_app
from shanidar.worker import agent, idle, limits

CAPS = {"job_types": ["echo", "chat"], "models": ["llama3.1:8b"], "cpu_cores": 8, "ram_gb": 16}


@pytest.fixture
def env(tmp_path):
    app = create_app(tmp_path, sweep=False)
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        yield c, app, admin


def make_code(c, admin, **kw):
    r = c.post("/admin/join-codes", json=kw, headers=admin)
    assert r.status_code == 200, r.text
    return r.json()


def join(c, code, name="vol-pc", **headers):
    return c.post("/workers/join", json={"code": code, "name": name, "caps": CAPS}, headers=headers)


# ---- join codes ---------------------------------------------------------------------------------------------------

def test_join_makes_an_untrusted_volunteer_with_its_own_account(env):
    c, app, admin = env
    code = make_code(c, admin, note="Ali's laptop")
    assert code["shown_once"] and len(code["code"]) == 14
    r = join(c, code["code"].lower().replace("-", " "))          # retyped: lower case, spaces
    assert r.status_code == 200
    out = r.json()
    assert out["trusted"] is False and out["api_key"].startswith("sk") and out["user"] == "vol-pc"
    w = app.state.db.conn.execute("SELECT * FROM workers WHERE id = ?", (out["worker_id"],)).fetchone()
    assert w["trusted"] == 0 and w["join_code_id"] == code["id"]
    wh = {"Authorization": f"Bearer {out['token']}"}
    assert c.post("/worker/heartbeat", json={}, headers=wh).status_code == 200      # the token works
    me = c.get("/me", headers={"Authorization": f"Bearer {out['api_key']}"}).json()  # so does the account
    assert me["name"] == "vol-pc" and not me.get("is_admin")


def test_private_jobs_never_go_to_a_volunteer(env):
    c, app, admin = env
    out = join(c, make_code(c, admin)["code"]).json()
    wh = {"Authorization": f"Bearer {out['token']}"}
    c.post("/jobs", json={"type": "echo", "spec": {}, "classification": "private"}, headers=admin)
    assert c.post("/worker/lease", params={"wait": 0}, headers=wh).status_code == 204


def test_single_use_code_cannot_be_reused(env):
    c, app, admin = env
    code = make_code(c, admin)["code"]
    assert join(c, code, "pc1").status_code == 200
    r = join(c, code, "pc2")
    assert r.status_code == 403 and "not valid" in r.json()["detail"]


def test_n_use_code_allows_exactly_n(env):
    c, app, admin = env
    code = make_code(c, admin, uses=3)["code"]
    assert [join(c, code, f"lab-{i}").status_code for i in range(4)] == [200, 200, 200, 403]
    listed = c.get("/admin/join-codes", headers=admin).json()[0]
    assert listed["status"] == "used" and listed["uses"] == 3 and len(listed["workers"]) == 3
    assert "code" not in listed and "code_hash" not in listed         # never shown again


def test_expired_wrong_and_revoked_codes_are_refused(env):
    c, app, admin = env
    expired = make_code(c, admin)
    app.state.db.conn.execute("UPDATE join_codes SET expires_at = 0 WHERE id = ?", (expired["id"],))
    assert join(c, expired["code"]).status_code == 403
    assert join(c, "AAAA-BBBB-CCCC").status_code == 403
    revoked = make_code(c, admin)
    assert c.delete(f"/admin/join-codes/{revoked['id']}", headers=admin).json()["status"] == "revoked"
    assert join(c, revoked["code"]).status_code == 403
    statuses = {x["id"]: x["status"] for x in c.get("/admin/join-codes", headers=admin).json()}
    assert statuses == {expired["id"]: "expired", revoked["id"]: "revoked"}
    assert c.delete("/admin/join-codes/999", headers=admin).status_code == 404


def test_only_admins_manage_codes(env):
    c, app, admin = env
    bob = {"Authorization": f"Bearer {c.post('/users', json={'name': 'bob'}, headers=admin).json()['api_key']}"}
    assert c.post("/admin/join-codes", json={}, headers=bob).status_code == 403
    assert c.get("/admin/join-codes", headers=bob).status_code == 403
    assert c.post("/admin/join-codes", json={"uses": 0}, headers=admin).status_code == 422


def test_join_into_an_existing_account(env):
    c, app, admin = env
    bob_key = c.post("/users", json={"name": "bob"}, headers=admin).json()["api_key"]
    out = join(c, make_code(c, admin)["code"], "bobs-pc", Authorization=f"Bearer {bob_key}").json()
    assert out["user"] == "bob" and "api_key" not in out and out["trusted"] is False


def test_two_pcs_with_the_same_name_get_separate_accounts(env):
    c, app, admin = env
    code = make_code(c, admin, uses=2)["code"]
    assert {join(c, code, "laptop").json()["user"] for _ in range(2)} == {"laptop", "laptop-2"}


def test_last_use_cannot_be_taken_twice_concurrently(env):
    c, app, admin = env
    code = make_code(c, admin)["code"]
    results = []
    ts = [threading.Thread(target=lambda i=i: results.append(join(c, code, f"race-{i}").status_code)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(results) == [200, 403, 403, 403]


def test_code_format_and_normalize():
    code = onboarding.new_code()
    assert len(code) == 14 and code.count("-") == 2 and not set(code.replace("-", "")) & set("01OIL")
    assert onboarding.normalize(" k7qm-4xht 9pra ") == "K7QM-4XHT-9PRA"


# ---- leaving ------------------------------------------------------------------------------------------------------

def test_leave_revokes_the_token_and_requeues_its_job(env):
    c, app, admin = env
    out = join(c, make_code(c, admin)["code"]).json()
    wh = {"Authorization": f"Bearer {out['token']}"}
    jid = c.post("/jobs", json={"type": "echo", "spec": {}}, headers=admin).json()["id"]
    assert c.post("/worker/lease", params={"wait": 0}, headers=wh).json()["id"] == jid
    r = c.post("/worker/leave", headers=wh).json()
    assert r == {"worker_id": out["worker_id"], "state": "left", "released_jobs": [jid]}
    assert c.post("/worker/heartbeat", json={}, headers=wh).status_code == 401      # token is dead
    job = c.get(f"/jobs/{jid}", headers=admin).json()
    assert job["state"] == "queued" and job["attempts"] == 0                        # not held against anyone
    assert any(w["state"] == "left" for w in c.get("/workers", headers=admin).json() if w["id"] == out["worker_id"])


def test_cli_leave_deregisters_and_deletes_local_state(env, tmp_path):
    c, app, admin = env
    out = join(c, make_code(c, admin)["code"]).json()
    home = tmp_path / "vol-home"
    (home / "jobs" / "7").mkdir(parents=True)
    (home / "worker.json").write_text(json.dumps({"url": "http://x", "worker_id": out["worker_id"], "token": out["token"]}))
    (home / "account.key").write_text("sk-secret")
    assert worker_cmd.leave(home, ask=lambda _: "n", http=c) == "cancelled" and home.exists()
    msg = worker_cmd.leave(home, ask=lambda _: "y", http=c)
    assert msg.startswith("left:") and not home.exists()
    assert c.post("/worker/heartbeat", json={}, headers={"Authorization": f"Bearer {out['token']}"}).status_code == 401


def test_cli_leave_keeps_files_if_the_coordinator_is_unreachable(tmp_path):
    home = tmp_path / "h"
    home.mkdir()
    (home / "worker.json").write_text(json.dumps({"url": "http://x", "worker_id": 1, "token": "cw-t"}))

    def down(request):
        raise httpx.ConnectError("unreachable")

    http = httpx.Client(base_url="http://x", transport=httpx.MockTransport(down))
    assert "nothing was deleted" in worker_cmd.leave(home, yes=True, http=http) and home.exists()
    assert worker_cmd.leave(home, yes=True, force=True, http=http).startswith("left:") and not home.exists()


def test_worker_stops_when_its_token_is_revoked(tmp_path):
    w = object.__new__(agent.Worker)
    w.home, w.stop, w.low_memory_reason = tmp_path, threading.Event(), None

    class Http:
        def post(self, path, params=None, json=None):
            return httpx.Response(401, json={"detail": "invalid worker token"}, request=httpx.Request("POST", "http://c"))

    w.http = Http()
    w.poll_once()
    assert w.stop.is_set()


# ---- owner limits -------------------------------------------------------------------------------------------------

def test_hours_window_including_past_midnight():
    at = lambda h, m=0: datetime(2026, 12, 11, h, m)
    assert limits.within_hours(None, at(3)) and limits.within_hours("", at(3))
    assert limits.within_hours("09:00-17:00", at(9)) and not limits.within_hours("09:00-17:00", at(17))
    assert limits.within_hours("22:00-07:00", at(23, 30)) and limits.within_hours("22:00-07:00", at(6, 59))
    assert not limits.within_hours("22:00-07:00", at(12))
    assert limits.within_hours("nonsense", at(12))           # a typo never silently stops the PC
    assert limits.parse_hours("25:00-07:00") is None and limits.parse_hours("7:5-8:00") is None


def test_limits_file_bad_values_are_reported(tmp_path):
    assert limits.load(tmp_path) == (limits.Limits(), [])
    (tmp_path / "limits.json").write_text(json.dumps(
        {"max_cpus": 2, "max_ram_gb": -1, "use_gpu": "no", "hours": "22:00-07:00", "colour": "red"}))
    lim, probs = limits.load(tmp_path)
    assert lim.max_cpus == 2 and lim.max_ram_gb is None and lim.use_gpu is True and lim.hours == "22:00-07:00"
    assert any("colour" in p for p in probs) and any("max_ram_gb" in p for p in probs) and any("use_gpu" in p for p in probs)
    (tmp_path / "limits.json").write_text("{not json")
    lim, probs = limits.load(tmp_path)
    assert lim == limits.Limits(only_my_jobs=True) and "can't be read" in probs[0]          # more in tests/test_limits.py


def test_limits_cap_what_the_pc_offers():
    caps = {"cpu_cores": 8, "ram_gb": 16, "gpu_name": "RTX", "vram_gb": 8, "accelerator": "cuda", "docker_gpu": True}
    out = limits.apply_to_caps(caps, limits.Limits(max_cpus=2, max_ram_gb=4, use_gpu=False))
    assert out["cpu_cores"] == 2 and out["ram_gb"] == 4 and out["gpu_name"] is None and out["vram_gb"] == 0
    assert out["accelerator"] == "none" and out["docker_gpu"] is False
    assert out["owner_limits"] == {"max_cpus": 2, "max_ram_gb": 4, "use_gpu": False}
    assert limits.apply_to_caps(caps, limits.Limits())["cpu_cores"] == 8


def test_batch_job_bigger_than_the_owners_limits_is_not_offered(env):
    """The scheduler already compares batch needs with cpu_cores/ram_gb; capped caps make it respect limits."""
    c, app, admin = env
    capped = limits.apply_to_caps({**CAPS, "job_types": ["batch"], "images": ["shanidar/py-numpy:1"],
                                   "runtimes": ["docker"]}, limits.Limits(max_cpus=2, max_ram_gb=2))
    out = join(c, make_code(c, admin)["code"]).json()
    wh = {"Authorization": f"Bearer {out['token']}"}
    c.post("/worker/heartbeat", json={"caps": capped}, headers=wh)
    big = c.post("/jobs", headers=admin, json={"type": "batch", "spec": {
        "image": "shanidar/py-numpy:1", "command": ["python", "-c", "1"], "cpus": 4, "memory_mb": 1024}}).json()["id"]
    assert c.post("/worker/lease", params={"wait": 0}, headers=wh).status_code == 204
    small = c.post("/jobs", headers=admin, json={"type": "batch", "spec": {
        "image": "shanidar/py-numpy:1", "command": ["python", "-c", "1"], "cpus": 2, "memory_mb": 1024}}).json()["id"]
    assert c.post("/worker/lease", params={"wait": 0}, headers=wh).json()["id"] == small != big


def test_worker_pauses_outside_hours_and_uses_the_owners_ram_threshold(tmp_path, monkeypatch):
    w = object.__new__(agent.Worker)
    w.home, w.auto_reason, w.low_memory_reason = tmp_path, None, None
    w.live_limits = limits.LiveLimits(tmp_path, every=0)
    assert not w.paused
    now = datetime.now()
    closed = f"{(now.hour + 2) % 24:02d}:00-{(now.hour + 3) % 24:02d}:00"     # a window that excludes now
    (tmp_path / "limits.json").write_text(json.dumps({"hours": closed, "min_free_ram_mb": 800}))
    assert w.paused and "outside the owner's hours" in w.outside_hours()
    seen = {}
    monkeypatch.setattr(idle, "low_memory", lambda **kw: seen.update(kw))
    w.check_memory()
    assert seen == {"min_ram_mb": 800}


def test_write_default_limits_is_a_sane_starting_point(tmp_path):
    p = limits.write_default(tmp_path, cpu_cores=8, ram_gb=16)
    d = json.loads(p.read_text())
    assert d == {"max_cpus": 4, "max_ram_gb": 4.0, "use_gpu": True, "hours": None, "min_free_ram_mb": 1500,
                 "share_while_in_use": False, "only_my_jobs": False, "manage_models_from_group": False, "gpu_for_programs": False}
    p.write_text('{"max_cpus": 1}')
    limits.write_default(tmp_path, cpu_cores=8, ram_gb=16)            # never overwrites the owner's edits
    assert json.loads(p.read_text()) == {"max_cpus": 1}


def test_cli_status_pause_resume(tmp_path, capsys):
    from shanidar.cli import main as cli
    home = tmp_path / "h"
    home.mkdir()
    (home / "worker.json").write_text(json.dumps({"url": "http://coord", "worker_id": 4, "token": "t", "user": "ali"}))
    (home / "limits.json").write_text(json.dumps({"max_cpus": 2, "hours": "22:00-07:00"}))
    cli.main(["worker", "pause", "--home", str(home)])
    cli.main(["worker", "status", "--home", str(home)])
    out = capsys.readouterr().out
    assert "paused" in out and "Computer 4 in the group http://coord, account ali" in out and '"max_cpus": 2' in out
    cli.main(["worker", "resume", "--home", str(home)])
    assert not agent.paused_flag(home).exists()


def test_lower_priority_runs():
    assert agent.lower_priority() in ("below normal", "nice 10", None)


# ---- public install downloads -------------------------------------------------------------------------------------

def test_installers_and_package_are_served_without_auth(env):
    import io
    import zipfile
    c, app, admin = env
    ps1 = c.get("/install/worker.ps1")
    sh = c.get("/install/worker.sh")
    assert ps1.status_code == 200 and "-Code" in ps1.text and ps1.headers["content-type"].startswith("text/plain")
    assert sh.status_code == 200 and sh.text.startswith("#!/usr/bin/env bash") and "\r" not in sh.text
    for t in (ps1.text, sh.text):
        assert "/install/shanidar.zip" in t and "github.com" not in t     # installs from the coordinator itself
    assert "Share your PC" in c.get("/install/guide.md").text
    assert c.get("/install/nope.exe").status_code == 404
    assert c.get("/install/..%2Fpyproject.toml").status_code == 404
    z = zipfile.ZipFile(io.BytesIO(c.get("/install/shanidar.zip").content))
    names = z.namelist()
    assert "shanidar-src/pyproject.toml" in names and "shanidar-src/shanidar/worker/agent.py" in names
    assert all(n.startswith(("shanidar-src/shanidar/", "shanidar-src/pyproject.toml")) for n in names)
    assert not any(n.endswith((".pyc", ".key", ".db")) or "/data/" in n or "/tests/" in n for n in names)


def test_secrets_are_written_owner_only(tmp_path):
    import os
    import stat
    p = tmp_path / "account.key"
    p.write_text("old")
    if os.name != "nt":
        os.chmod(p, 0o644)                      # an existing, too-open file gets tightened
    agent.write_private(p, "sk-secret\n")
    assert p.read_text() == "sk-secret\n"
    if os.name != "nt":
        assert stat.S_IMODE(p.stat().st_mode) == 0o600


def test_package_zip_is_an_allowlist(tmp_path, monkeypatch):
    """A stray .env, note or swap file dropped into shanidar/ must never be published."""
    import io
    import shutil
    import zipfile
    repo = tmp_path / "repo"
    shutil.copytree(onboarding.REPO / "shanidar", repo / "shanidar", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(onboarding.REPO / "pyproject.toml", repo / "pyproject.toml")
    planted = {"shanidar/.env": "TOKEN=x", "shanidar/coordinator/secret.txt": "x", "shanidar/worker/.agent.py.swp": "x",
               "shanidar/coordinator/static/.env.js": "x", "shanidar/coordinator/static/notes.md": "x",
               "shanidar/coordinator/admin.key": "x", "shanidar/cli/data.db": "x"}
    for rel, text in planted.items():
        (repo / rel).write_text(text)
    monkeypatch.setattr(onboarding, "REPO", repo)
    monkeypatch.setattr(onboarding, "_PACKAGE_ZIP", {})
    names = zipfile.ZipFile(io.BytesIO(onboarding.package_zip())).namelist()
    for rel in planted:
        assert f"shanidar-src/{rel}" not in names
    assert "shanidar-src/shanidar/coordinator/static/index.html" in names
    fonts = [n for n in names if "/static/fonts/" in n]
    assert sum(n.endswith(".woff2") for n in fonts) == 21 and sum("/OFL-" in n for n in fonts) == 2
    assert all(n.endswith(".py") or n.endswith("pyproject.toml") or "/coordinator/static/" in n for n in names)
