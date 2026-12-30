"""Who may use whose computer: other volunteers' PCs only for accounts the host marked as student or researcher, and a PC set
to "only my jobs" for nobody but its owner. Checked on every way work can reach a PC, through the real API."""
import json
import threading
import types
import uuid

import pytest
from fastapi.testclient import TestClient

from shanidar import config
from shanidar.coordinator import access, scheduler
from shanidar.coordinator.app import create_app
from shanidar.worker import agent, limits

MODELS = ["gemma3:4b", "all-minilm"]
CAPS = {"job_types": ["echo", "chat", "embed", "batch", "pull"], "models": MODELS, "ram_gb": 32, "cpu_cores": 16, "isolation": "vm",
        "images": ["shanidar/py-numpy:1"], "runtimes": ["docker"], "isolation_ai": "os-sandbox",
        "ai_sandbox": {"kind": "os-sandbox", "models": MODELS, "gpu": True}, "model_caps": {"gemma3:4b": ["completion", "vision"]}}
BATCH = {"image": "shanidar/py-numpy:1", "command": ["python", "-c", "1"], "cpus": 1, "memory_mb": 256}
PNG = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="


WAITING: list[threading.Thread] = []


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VOLUNTEERS_FOR", frozenset({"student", "researcher"}))       # the real default
    app = create_app(tmp_path, sweep=False)
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}

        def user(name, mark=None):
            u = c.post("/users", json={"name": name}, headers=admin).json()
            if mark:
                assert c.post(f"/admin/users/{u['id']}/mark", json={"mark": mark}, headers=admin).json()["mark"] == mark
            return {"Authorization": f"Bearer {u['api_key']}"}, u["id"]

        def pc(owner, name="pc", **caps):
            w = c.post("/workers/register", json={"name": name, "caps": {**CAPS, **caps}}, headers=owner).json()
            return {"Authorization": f"Bearer {w['token']}"}, w["worker_id"]
        yield types.SimpleNamespace(c=c, app=app, admin=admin, user=user, pc=pc)
        for j in c.get("/jobs", params={"limit": 500}, headers=admin).json():      # accepted chats are still waiting for an answer
            c.post(f"/jobs/{j['id']}/cancel", headers=admin)
        while WAITING:                       # let them finish before the app closes
            WAITING.pop().join(10)


def lease(c, wh):
    r = c.post("/worker/lease", params={"wait": 0}, headers=wh)
    return r.json() if r.status_code == 200 else None


# ---- every way to send work ------------------------------------------------------------------------------------------------

def _chat(c, h, model="community/gemma3:4b", **extra):
    out = {}

    def go():
        r = c.post("/v1/chat/completions", headers=h, json={"model": model, "messages": [{"role": "user", "content": "hi"}], **extra})
        out.update(code=r.status_code, body=r.json())
    t = threading.Thread(target=go, daemon=True)
    t.start()
    WAITING.append(t)
    t.join(1.5)                                       # an accepted chat waits for its answer
    return out.get("code", "waiting"), out.get("body", {}).get("error", {}).get("message", "")


def _post(path, body):
    def send(c, h):
        r = c.post(path, json=body, headers=h)
        return ("waiting" if r.status_code == 200 else r.status_code), r.json().get("detail", "") if r.status_code != 200 else ""
    return send


def _plugin(kind):
    def send(c, h):
        slug = f"mine-{uuid.uuid4().hex[:8]}"
        r = c.post("/plugins", headers=h, json={"slug": slug, "name": slug, "kind": kind, "description": "d", "body": "print(1)" if kind == "script" else "Say hi",
                                                 "settings": {}})
        assert r.status_code == 200, r.text
        return _post(f"/plugins/{slug}/run", {"input": "x", "compute": "community"})(c, h)
    return send


def _embed(c, h):
    out = {}

    def go():
        r = c.post("/v1/embeddings", headers=h, json={"model": "community/all-minilm", "input": "x"})
        out.update(code=r.status_code, msg=r.json().get("error", {}).get("message", ""))
    t = threading.Thread(target=go, daemon=True)
    t.start()
    WAITING.append(t)
    t.join(1.5)
    return out.get("code", "waiting"), out.get("msg", "")


ROUTES = {
    "chat": _chat,
    "chat with a picture": lambda c, h: _chat(c, h, messages=[{"role": "user", "content": [
        {"type": "text", "text": "what is this"}, {"type": "image_url", "image_url": {"url": PNG}}]}]),
    "bare model name": lambda c, h: _chat(c, h, model="gemma3:4b"),
    "embeddings": _embed,
    "old chat route": _post("/chat", {"messages": [{"role": "user", "content": "hi"}]}),
    "Docker job (Labs)": _post("/jobs", {"type": "batch", "spec": BATCH}),
    "model job": _post("/jobs", {"type": "chat", "spec": {"model": "gemma3:4b", "messages": []}, "requirements": {"model": "gemma3:4b"}}),
    "sweep": _post("/groups", {"name": "s", "base": BATCH, "grid": {"--lr": [1, 2]}, "reduce": "collect"}),
    "script plugin": _plugin("script"),
    "prompt plugin": _plugin("prompt"),
}


@pytest.mark.parametrize("route", ROUTES)
def test_only_marked_accounts_reach_a_volunteers_pc(env, route):
    owner, _ = env.user("volunteer")
    wh, _ = env.pc(owner)
    unmarked, _ = env.user("unmarked")
    student, _ = env.user("student", "student")
    code, why = ROUTES[route](env.c, unmarked)
    assert (code, why) == (403, access.REFUSAL), route          # told at once, in one sentence, not left waiting
    assert lease(env.c, wh) is None                              # and nothing is there for that PC
    code, why = ROUTES[route](env.c, student)
    assert code == "waiting", (route, code, why)
    assert lease(env.c, wh) is not None, route


@pytest.mark.parametrize("route", ROUTES)
def test_everyone_keeps_their_own_pc_and_the_trusted_ones(env, route):
    me, _ = env.user("unmarked")
    for who, trusted in ((me, False), (env.admin, True)):
        wh, wid = env.pc(who)
        code, why = ROUTES[route](env.c, me)
        assert code == "waiting", (route, trusted, code, why)
        assert lease(env.c, wh) is not None, (route, trusted)
        env.c.post("/worker/leave", headers=wh)


@pytest.mark.parametrize("route", ROUTES)
def test_only_my_jobs_means_only_mine_even_on_a_trusted_pc(env, route):
    wh, _ = env.pc(env.admin, only_my_jobs=True)                # the host's own, trusted PC
    student, _ = env.user("student", "student")
    code, _ = ROUTES[route](env.c, student)
    assert lease(env.c, wh) is None, route
    if route in ("chat", "embeddings", "bare model name"):
        assert code == 404                                       # there simply is no computer with it for them
    mine, _ = ROUTES[route](env.c, env.admin)
    assert mine == "waiting" and lease(env.c, wh)["owner_job"] is True, route


def test_the_last_word_is_said_when_a_pc_asks_for_work(env):
    """A job already in the queue doesn't slip through: not after a mark is taken back, not by claiming the right in the request."""
    owner, _ = env.user("volunteer")
    student, sid = env.user("student", "student")
    wh, _ = env.pc(owner)
    r = env.c.post("/jobs", json={"type": "batch", "spec": BATCH, "requirements": {"may_use_volunteers": True}}, headers=student)
    env.c.post(f"/admin/users/{sid}/mark", json={"mark": None}, headers=env.admin)
    assert lease(env.c, wh) is None
    env.c.post(f"/admin/users/{sid}/mark", json={"mark": "researcher"}, headers=env.admin)
    job = lease(env.c, wh)
    assert job["id"] == r.json()["id"] and "may_use_volunteers" not in job


def test_backup_copies_and_split_jobs_follow_the_rule(env):
    owner, _ = env.user("volunteer")
    unmarked, _ = env.user("unmarked")
    trusted, _ = env.pc(env.admin, "trusted")
    volunteer, _ = env.pc(owner, "volunteer")
    gid = env.c.post("/groups", json={"name": "s", "base": BATCH, "grid": {"--lr": [1, 2]}, "reduce": "collect"}, headers=unmarked).json()["id"]
    first = env.c.get(f"/jobs/{lease(env.c, trusted)['id']}", headers=env.admin).json()          # the PC itself isn't told all of it
    assert first["parent_id"] == gid and lease(env.c, volunteer) is None                      # the second piece waits for a trusted PC
    from shanidar.coordinator import groups
    from shanidar.coordinator.db import now, tx
    conn = env.app.state.db.conn
    with tx(conn):
        groups._backup(conn, env.app.state.storage, {**first, "requirements": first["requirements"]}, first["worker_id"], now())
    assert lease(env.c, volunteer) is None                                                    # nor does its backup copy


def test_a_fallback_rule_skips_volunteers_and_says_why(env):
    owner, _ = env.user("volunteer")
    env.pc(owner, models=["gemma3:4b"])
    unmarked, _ = env.user("unmarked")
    env.pc(unmarked, "mine", models=["qwen3:4b"], ai_sandbox={"kind": "os-sandbox", "models": []})
    code, _ = _chat(env.c, unmarked, model="community/gemma3:4b", fallback=["local/qwen3:4b"])
    assert code == "waiting"
    jobs = env.c.get("/jobs", headers=unmarked).json()
    assert [j["spec"]["model"] for j in jobs] == ["qwen3:4b"]


def test_an_agent_is_told_instead_of_waiting(env):
    """Its Python code can't go to volunteers for this account: the agent gets the sentence as the tool's answer."""
    from tests.test_agents import FakeModel, tool_call, wait_for
    owner, _ = env.user("volunteer")
    env.pc(owner)
    unmarked, _ = env.user("unmarked")
    env.app.state.agent_model = fake = FakeModel(tool_call("run_python", {"code": "print(1)"}), 
                                                {"choices": [{"message": {"role": "assistant", "content": "done"}}], "usage": {}})
    run = env.c.post("/agents", json={"goal": "add", "model": "local/gemma3:4b", "tools": ["run_python"]}, headers=unmarked).json()
    wait_for(lambda: len(fake.calls) >= 2, what="the agent's second step")
    assert access.REFUSAL in fake.calls[1]["messages"][-1]["content"]
    assert not env.c.get("/jobs", headers=unmarked).json()
    env.c.post(f"/agents/{run['id']}/cancel", headers=unmarked)


# ---- what people see is what they can use ------------------------------------------------------------------------------------

def test_model_list_and_computers_page_match(env):
    owner, _ = env.user("volunteer")
    unmarked, _ = env.user("unmarked")
    student, _ = env.user("student", "student")
    env.pc(owner, "shared", models=["gemma3:4b"])
    env.pc(owner, "private", only_my_jobs=True, models=["qwen3:4b"], ai_sandbox={"kind": "os-sandbox", "models": ["qwen3:4b"]})
    env.pc(env.admin, "trusted", models=["llama3.1:8b"])
    ids = lambda h: {m["id"] for m in env.c.get("/v1/models", headers=h).json()["data"]}  # noqa: E731
    assert ids(unmarked) == {"community/llama3.1:8b"}
    assert ids(student) == {"community/llama3.1:8b", "community/gemma3:4b"}
    assert ids(owner) == {"community/llama3.1:8b", "community/gemma3:4b", "local/gemma3:4b", "community/qwen3:4b", "local/qwen3:4b"}
    see = lambda h: {w["name"]: (w["shares"], w["for_you"]) for w in env.c.get("/workers", headers=h).json()}  # noqa: E731
    assert see(unmarked) == {"shared": (True, False), "private": (False, False), "trusted": (True, True)}
    assert see(student) == {"shared": (True, True), "private": (False, False), "trusted": (True, True)}
    assert see(owner)["private"] == (False, True)
    me = env.c.get("/me", headers=unmarked).json()
    assert me["mark"] is None and me["may_use_volunteers"] is False
    v = env.c.get("/admin/stats", headers=env.admin).json()["volunteers"]
    assert v["pcs"] == 2 and v["pcs_with_ai_sandbox"] == 1 and v["pcs_only_for_their_owner"] == 1


# ---- marks and their record ------------------------------------------------------------------------------------------------------

def test_invites_carry_a_mark_and_everything_is_recorded(env):
    c, admin = env.c, env.admin
    made = c.post("/admin/invites", json={"count": 1, "pilot": "Club", "mark": "student"}, headers=admin).json()
    plain = c.post("/admin/invites", json={"count": 1, "pilot": "Club"}, headers=admin).json()
    assert made["mark"] == "student" and plain["mark"] is None
    sign = lambda n, code: c.post("/auth/signup", json={"name": n, "password": "correct horse", "invite": code}).json()  # noqa: E731
    sara, ali = sign("sara", made["codes"][0]), sign("ali", plain["codes"][0])
    users = {u["name"]: u["mark"] for u in c.get("/admin/users", headers=admin).json()["users"]}
    assert users["sara"] == "student" and users["ali"] is None and users["admin"] is None        # the host's own account starts unmarked too
    c.post(f"/admin/users/{ali['id']}/mark", json={"mark": "researcher"}, headers=admin)
    c.post(f"/admin/users/{ali['id']}/mark", json={"mark": "researcher"}, headers=admin)              # no change: no second entry
    c.post(f"/admin/users/{ali['id']}/mark", json={"mark": None}, headers=admin)
    log = [e["detail"] for e in c.get("/admin/marks/history", headers=admin).json()]
    assert log[0] == f"account {ali['id']} (ali): researcher -> none, by admin"
    assert log[1] == f"account {ali['id']} (ali): none -> researcher, by admin"
    assert log[2].startswith(f"account {sara['id']} (sara): none -> student, by admin (through invite ")
    assert log[3:] == ["1 for pilot 'Club', mark: none, by admin", "1 for pilot 'Club', mark: student, by admin"]
    h = {"Authorization": f"Bearer {sara['api_key']}"}
    for method, path in (("get", "/admin/users"), ("get", "/admin/marks/history"), ("post", f"/admin/users/{sara['id']}/mark")):
        r = c.request(method, path, headers=h, **({"json": {"mark": "researcher"}} if method == "post" else {}))
        assert r.status_code == 403, path                                                            # nobody marks themselves
    assert c.post(f"/admin/users/{ali['id']}/mark", json={"mark": "friend"}, headers=admin).status_code == 422
    assert c.post("/admin/users/999/mark", json={"mark": "student"}, headers=admin).status_code == 404


def test_the_rule_has_one_switch(env, monkeypatch):
    owner, _ = env.user("volunteer")
    wh, _ = env.pc(owner)
    unmarked, _ = env.user("unmarked")
    monkeypatch.setattr(config, "VOLUNTEERS_FOR", None)                       # SHANIDAR_VOLUNTEERS_FOR=everyone
    assert _post("/jobs", {"type": "batch", "spec": BATCH})(env.c, unmarked)[0] == "waiting" and lease(env.c, wh)
    monkeypatch.setattr(config, "VOLUNTEERS_FOR", frozenset({"researcher"}))
    student, _ = env.user("student", "student")
    assert _post("/jobs", {"type": "batch", "spec": BATCH})(env.c, student)[0] == 403


def test_the_scheduler_refuses_when_in_doubt(monkeypatch):
    monkeypatch.setattr(config, "VOLUNTEERS_FOR", frozenset({"student"}))
    w = {"id": 1, "owner_user_id": 7, "trusted": 0, "state": "online", "caps": {"job_types": ["echo"]}}
    for claim in ({}, {"may_use_volunteers": None}, {"may_use_volunteers": "yes"}, {"may_use_volunteers": 1}):
        assert not scheduler.feasible({"type": "echo", "user_id": 8, **claim}, w)[0]
    assert scheduler.feasible({"type": "echo", "user_id": 8, "may_use_volunteers": True}, w)[0]


def test_a_check_of_someone_elses_work_is_not_the_hosts_own_job():
    """Verification re-runs carry the host's account. "Only my jobs" and "in use" on the host's PC must still refuse them."""
    w = {"id": 1, "owner_user_id": 1, "trusted": 1, "state": "online", "caps": {"job_types": ["echo"], "only_my_jobs": True}}
    check = {"type": "echo", "user_id": 1, "verifies_job_id": 5, "requirements": {"trusted_only": True}}
    assert not scheduler.feasible(check, w)[0] and not scheduler.owners_job(check, w)
    assert not scheduler.feasible(check, {**w, "state": "in_use", "caps": {"job_types": ["echo"]}})[0]
    assert scheduler.feasible(check, {**w, "caps": {"job_types": ["echo"]}})[0]


# ---- the PC checks "only my jobs" itself --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("trusted", [True, False])
def test_the_pc_hands_back_others_jobs_itself(tmp_path, trusted):
    (tmp_path / "limits.json").write_text('{"only_my_jobs": true}')
    w = object.__new__(agent.Worker)
    w.home, w.trusted, w.live_limits = tmp_path, trusted, limits.LiveLimits(tmp_path, every=0)
    for t in ("echo", "chat", "batch"):
        assert "keeps it for their own jobs" in w.not_for_others({"type": t, "spec": {}})
    caps = limits.apply_to_caps({"job_types": ["echo"]}, w.limits())
    assert caps["only_my_jobs"] is True and caps["owner_limits"]["only_my_jobs"] is True
    (tmp_path / "limits.json").write_text("{}")
    assert w.not_for_others({"type": "echo", "spec": {}}) is None


def test_status_says_the_pc_is_yours_alone(tmp_path):
    from shanidar.cli import worker_cmd
    (tmp_path / "worker.json").write_text(json.dumps({"url": "http://c", "worker_id": 1, "token": "t", "trusted": True}))
    (tmp_path / "limits.json").write_text('{"only_my_jobs": true}')
    out = worker_cmd.status(tmp_path, docker=None)
    assert "State: yours alone; your own jobs run" in out and "AI jobs from others" not in out
