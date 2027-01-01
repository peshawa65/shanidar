"""A PC works for other members only if the group's host agreed: with a join code, or by approving it. Its owner could read what it
is asked, so an account alone is not enough."""
import json

import pytest
from fastapi.testclient import TestClient

from shanidar.coordinator import scheduler
from shanidar.coordinator.app import create_app
from shanidar.worker import agent

from tests.test_access import BATCH, CAPS, ROUTES, WAITING, lease

REAL = scheduler.host_agreed                  # conftest switches it off for the older tests


class Env:
    def __init__(self, c, app, admin):
        self.c, self.app, self.admin = c, app, admin

    def user(self, name):
        return {"Authorization": "Bearer " + self.c.post("/users", json={"name": name}, headers=self.admin).json()["api_key"]}

    def add(self, owner, name="pc", code=False, **caps):
        """code: joined with a join code; otherwise added with only the account."""
        body = {"name": name, "caps": {**CAPS, **caps}}
        if code:
            body["code"] = self.c.post("/admin/join-codes", json={}, headers=self.admin).json()["code"]
        w = self.c.post("/workers/join" if code else "/workers/register", json=body, headers=owner).json()
        return {"Authorization": f"Bearer {w['token']}"}, w["worker_id"]

    def approve(self, wid, yes=True, by=None):
        return self.c.post(f"/admin/pcs/{wid}/approve", json={"approved": yes}, headers=by or self.admin)

    def beat(self, wh):
        return self.c.post("/worker/heartbeat", json={}, headers=wh).json()["approved"]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "host_agreed", REAL)
    app = create_app(tmp_path, sweep=False)
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        yield Env(c, app, admin)
        for j in c.get("/jobs", params={"limit": 500}, headers=admin).json():
            c.post(f"/jobs/{j['id']}/cancel", headers=admin)
        while WAITING:
            WAITING.pop().join(10)


@pytest.mark.parametrize("route", ROUTES)
def test_a_pc_added_with_only_an_account_works_for_its_owner_alone(env, route):
    owner, other = env.user("owner"), env.user("other")
    wh, wid = env.add(owner)
    code, _ = ROUTES[route](env.c, other)
    assert lease(env.c, wh) is None, route                                       # nobody else's words get to it ...
    if "chat" == route:
        assert code == 404
    code, why = ROUTES[route](env.c, owner)
    assert code == "waiting" and lease(env.c, wh)["owner_job"] is True, (route, why)     # ... but it is as useful as ever to its owner


@pytest.mark.parametrize("route", ["chat", "Docker job (Labs)"])
def test_a_join_code_or_the_hosts_approval_opens_it(env, route):
    other = env.user("other")
    wh, _ = env.add(env.user("a"), code=True)
    assert env.beat(wh) is True and ROUTES[route](env.c, other)[0] == "waiting" and lease(env.c, wh)
    env.c.post("/worker/leave", headers=wh)
    wh, wid = env.add(env.user("b"))
    assert env.beat(wh) is False
    assert env.approve(wid).json()["approved"] is True and env.beat(wh) is True
    for j in env.c.get("/jobs", headers=env.admin).json():
        env.c.post(f"/jobs/{j['id']}/cancel", headers=env.admin)
    assert ROUTES[route](env.c, other)[0] == "waiting" and lease(env.c, wh)


def test_taking_it_back_works_at_once_also_after_a_join_code(env):
    owner, other = env.user("owner"), env.user("other")
    wh, wid = env.add(owner, code=True)
    send = lambda h: env.c.post("/jobs", json={"type": "batch", "spec": BATCH}, headers=h).json()["id"]  # noqa: E731
    theirs = send(other)
    assert lease(env.c, wh)["id"] == theirs
    env.approve(wid, False)
    j = env.c.get(f"/jobs/{theirs}", headers=other).json()
    assert j["state"] == "queued" and j["attempts"] == 0                         # taken away while it ran, and not held against anyone
    r = env.c.post("/worker/heartbeat", json={}, headers=wh).json()
    assert r["jobs"] == [] and r["approved"] is False                            # so the PC stops it
    assert env.c.post(f"/worker/jobs/{theirs}/complete", json={"result": {}}, headers=wh).status_code == 409
    assert lease(env.c, wh) is None
    mine = send(owner)
    assert lease(env.c, wh)["id"] == mine
    env.approve(wid)
    env.approve(wid, False)
    assert env.c.post("/worker/heartbeat", json={}, headers=wh).json()["jobs"] == [mine]      # the owner's own job is never touched


def test_the_hosts_own_pcs_are_as_before(env):
    wh, wid = env.add(env.admin)
    assert env.beat(wh) is True and ROUTES["chat"](env.c, env.user("other"))[0] == "waiting" and lease(env.c, wh)
    assert env.approve(wid, False).status_code == 409


def test_only_the_host_decides_and_it_is_on_record(env):
    owner = env.user("owner")
    _, wid = env.add(owner, "laptop")
    assert env.approve(wid, by=owner).status_code == 403 and env.c.get("/admin/pcs", headers=owner).status_code == 403
    assert env.approve(999).status_code == 404
    env.approve(wid)
    env.approve(wid)                                                             # nothing changes: no second entry
    env.approve(wid, False)
    log = [e["detail"] for e in env.c.get("/admin/marks/history", headers=env.admin).json()]
    assert log == [f"PC {wid} (laptop): no longer approved, by admin", f"PC {wid} (laptop): approved, by admin"]


def test_a_no_is_an_answer_and_stops_the_waiting(env):
    owner = env.user("owner")
    wh, wid = env.add(owner, "laptop")
    _, joined = env.add(owner, "joined", code=True)
    env.add(env.admin, "host")
    said_no = lambda: {p["name"]: p["said_no"] for p in env.c.get("/admin/pcs", headers=env.admin).json()}  # noqa: E731
    waiting = lambda: env.c.get("/admin/stats", headers=env.admin).json()["volunteers"]["pcs_waiting_for_approval"]  # noqa: E731
    assert said_no() == {"laptop": False, "joined": False, "host": False} and waiting() == 1
    env.approve(wid, False)
    env.approve(wid, False)                                                      # said twice: on record once
    assert said_no() == {"laptop": True, "joined": False, "host": False} and waiting() == 0
    log = lambda: [e["detail"] for e in env.c.get("/admin/marks/history", headers=env.admin).json()]  # noqa: E731
    assert log() == [f"PC {wid} (laptop): not approved, by admin"]
    assert env.beat(wh) is False
    beat = env.c.post("/worker/heartbeat", json={}, headers=wh).json()             # the owner hears it, other members don't
    assert (beat["approved"], beat["said_no"]) == (False, True)
    assert [p["said_no"] for p in env.c.get("/models/mine", headers=owner).json()] == [True, False]
    see = lambda h: {w["name"]: w.get("said_no") for w in env.c.get("/workers", headers=h).json()}  # noqa: E731
    assert see(owner)["laptop"] is True and see(env.admin)["laptop"] is True and not any(see(env.user("other")).values())
    env.approve(joined, False)
    assert said_no()["joined"] is True and "no longer approved" in log()[0]
    env.approve(wid)                                                             # and the host may change their mind
    pc = next(p for p in env.c.get("/admin/pcs", headers=env.admin).json() if p["id"] == wid)
    assert (pc["approved"], pc["how"], pc["said_no"]) == (True, "approved by the host", False)


def test_everyone_sees_it_as_it_is(env):
    owner, other = env.user("owner"), env.user("other")
    env.add(owner, "waiting", models=["qwen3:4b"], ai_sandbox={"kind": "os-sandbox", "models": ["qwen3:4b"]})
    env.add(owner, "joined", code=True, models=["gemma3:4b"])
    env.add(env.admin, "host")
    see = {w["name"]: (w["approved"], w["shares"], w["for_you"]) for w in env.c.get("/workers", headers=other).json()}
    assert see == {"Computer 2": (True, True, True), "Computer 3": (True, True, True)}           # not the one that waits
    assert {p["name"]: p["how"] for p in env.c.get("/admin/pcs", headers=env.admin).json()} == {
        "waiting": None, "joined": "joined with a join code", "host": "your own trusted PC"}
    ids = lambda h: {m["id"] for m in env.c.get("/v1/models", headers=h).json()["data"]}  # noqa: E731
    assert "community/qwen3:4b" not in ids(other) and {"community/qwen3:4b", "local/qwen3:4b"} <= ids(owner)
    assert [p["approved"] for p in env.c.get("/models/mine", headers=owner).json()] == [False, True]
    v = env.c.get("/admin/stats", headers=env.admin).json()["volunteers"]
    assert (v["pcs"], v["pcs_with_ai_sandbox"], v["pcs_waiting_for_approval"]) == (2, 1, 1)


def test_an_older_database(env):
    """PCs from before this rule: the ones that joined with a code go on, the others wait, the host's don't change."""
    from shanidar.coordinator import db
    conn = env.app.state.db.conn
    joined, plain, host = env.add(env.user("a"), code=True)[1], env.add(env.user("b"))[1], env.add(env.admin)[1]
    conn.execute("ALTER TABLE workers DROP COLUMN approved")
    db.init(conn)
    agreed = {r["id"]: REAL(dict(r)) for r in conn.execute("SELECT * FROM workers")}
    assert agreed == {joined: True, plain: False, host: True}
    assert REAL({}) is False                                                       # when in doubt: no


def test_the_pc_tells_its_owner(tmp_path, capsys):
    from shanidar.cli import worker_cmd
    (tmp_path / "worker.json").write_text(json.dumps({"url": "http://c", "worker_id": 1, "token": "t", "user": "sara"}))
    w = object.__new__(agent.Worker)
    w.home = tmp_path
    w.note_approval(None)                                                          # an older coordinator doesn't say
    assert "waiting" not in worker_cmd.status(tmp_path, docker=None)
    w.note_approval(False)
    w.note_approval(False)
    assert capsys.readouterr().out.count("Waiting for the host's approval: until then this PC works only for you. Ask ") == 1
    out = worker_cmd.status(tmp_path, docker=None)
    assert "State: yours alone; your own jobs run. waiting for the host's approval" in out and "AI jobs from others" not in out
    w.note_approval(False, True)
    w.note_approval(False, True)
    assert capsys.readouterr().out.count("The host said no") == 1
    out = worker_cmd.status(tmp_path, docker=None)
    assert "State: yours alone; your own jobs run. the host said no" in out and "waiting" not in out
    w.note_approval(True)
    assert "waiting" not in worker_cmd.status(tmp_path, docker=None)
