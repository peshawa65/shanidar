"""`shanidar agents sync`: a user's own copy of their agent runs (all steps) and chats, incremental, private."""
import json
import os
import stat

import pytest
from fastapi.testclient import TestClient

from shanidar.cli import history_cmd
from shanidar.cli import main as cli
from shanidar.coordinator import agents
from shanidar.coordinator.app import create_app
from shanidar.coordinator.db import now


@pytest.fixture
def env(tmp_path):
    app = create_app(tmp_path / "data", sweep=False)
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'data' / 'admin.key').read_text()}"}
        bob_key = c.post("/users", json={"name": "bob"}, headers=admin).json()["api_key"]
        yield c, app, admin, {"Authorization": f"Bearer {bob_key}"}


def add_run(app, user_id, goal, steps=("thinking",), state="succeeded"):
    conn = app.state.db.conn
    agents._ready(app.state)
    t = now()
    rid = conn.execute("INSERT INTO agent_runs(user_id, goal, model, tools, max_steps, max_seconds, state, answer,"
                       " created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (user_id, goal, "local/gemma3:4b", "[]", 10, 600, state, "42", t, t)).lastrowid
    for s in steps:
        agents._add_step(conn, rid, "model", content=s)
    return rid


def finished_chat(c, app, who, question, answer):
    jid = c.post("/chat", json={"messages": [{"role": "user", "content": question}], "model": "gemma3:4b"},
                 headers=who).json()["id"]
    app.state.storage.save_result(jid, {"message": {"role": "assistant", "content": answer}, "eval_count": 3})
    app.state.db.conn.execute("UPDATE jobs SET state = 'succeeded', finished_at = ? WHERE id = ?", (now(), jid))
    return jid


def files(d, kind):
    return {p.name: json.loads(p.read_text(encoding="utf-8")) for p in (d / kind).glob("*.json")}


def test_sync_downloads_runs_with_all_steps_and_chats(env, tmp_path):
    c, app, admin, bob = env
    rid = add_run(app, 2, "summarise sales", steps=("plan", "call tool", "answer"))
    jid = finished_chat(c, app, bob, "سڵاو, what is 6*7?", "42")
    c.post("/chat", json={"messages": [{"role": "user", "content": "still running"}]}, headers=bob)  # not finished
    out = tmp_path / "copy"
    r = history_cmd.sync(AsUser(c, bob), out, "test")
    assert r["agents"] == 1 and r["chats"] == 1
    run = files(out, "agents")[f"run-{rid}.json"]
    assert run["goal"] == "summarise sales" and [s["content"] for s in run["steps"]] == ["plan", "call tool", "answer"]
    chat = files(out, "chats")[f"chat-{jid}.json"]
    assert chat["messages"][0]["content"] == "سڵاو, what is 6*7?" and chat["answer"]["content"] == "42"


def test_sync_is_incremental_and_picks_up_changes(env, tmp_path):
    c, app, admin, bob = env
    rid = add_run(app, 2, "long task", steps=("step 1",), state="running")
    out = tmp_path / "copy"
    assert history_cmd.sync(AsUser(c, bob), out, "test")["agents"] == 1
    assert history_cmd.sync(AsUser(c, bob), out, "test") == {"to": out, "agents": 0, "saved-chats": 0, "chats": 0}     # nothing new: nothing written
    agents._add_step(app.state.db.conn, rid, "answer", content="done")                  # the run moved on
    second = add_run(app, 2, "another")
    r = history_cmd.sync(AsUser(c, bob), out, "test")
    assert r["agents"] == 2
    assert [s["content"] for s in files(out, "agents")[f"run-{rid}.json"]["steps"]] == ["step 1", "done"]
    assert f"run-{second}.json" in files(out, "agents")


def test_sync_pages_through_many_items(env, tmp_path):
    c, app, admin, bob = env
    ids = [finished_chat(c, app, admin, f"q{i}", f"a{i}") for i in range(130)]   # > one page (100); admin: no daily limit
    r = history_cmd.sync(AsUser(c, admin), tmp_path / "copy", "test")
    assert r["chats"] == 130 and set(files(tmp_path / "copy", "chats")) == {f"chat-{i}.json" for i in ids}


def test_only_your_own_history_even_for_the_admin(env, tmp_path):
    c, app, admin, bob = env
    add_run(app, 1, "admin's run")
    finished_chat(c, app, admin, "admin question", "x")
    bob_run = add_run(app, 2, "bob's run")
    bobs = history_cmd.sync(AsUser(c, bob), tmp_path / "bob", "test")
    assert bobs["agents"] == 1 and bobs["chats"] == 0
    assert list(files(tmp_path / "bob", "agents")) == [f"run-{bob_run}.json"]
    admins = c.get("/history/agents", headers=admin).json()["runs"]
    assert [r["goal"] for r in admins] == ["admin's run"]                     # the admin doesn't get bob's
    assert c.get("/history/agents", params={"after": "garbage"}, headers=admin).status_code == 422
    assert c.get("/history/chats").status_code == 401


class AsUser:
    """The same in-process app, as another user."""

    def __init__(self, c, headers):
        self.c, self.h = c, headers

    def get(self, path, params=None):
        return self.c.get(path, params=params, headers=self.h)


def test_copies_are_private_and_never_half_written(env, tmp_path):
    c, app, admin, bob = env
    add_run(app, 1, "private thoughts")
    out = tmp_path / "copy"
    history_cmd.sync(AsUser(c, admin), out, "test")
    f = next((out / "agents").glob("*.json"))
    if os.name != "nt":
        assert stat.S_IMODE(f.stat().st_mode) == 0o600
    assert not list(out.rglob(".*.tmp"))
    (out / "sync-state.json").write_text("{damaged")                          # a damaged state just starts over
    assert history_cmd.sync(AsUser(c, admin), out, "test")["agents"] == 0


def test_late_commit_inside_the_overlap_is_not_missed(env, tmp_path):
    """A chat whose finish time is just before the last cursor (it committed a moment late) still arrives."""
    c, app, admin, bob = env
    first = finished_chat(c, app, bob, "first", "1")
    out = tmp_path / "copy"
    history_cmd.sync(AsUser(c, bob), out, "test")
    late = finished_chat(c, app, bob, "late", "2")
    t_first = app.state.db.conn.execute("SELECT finished_at FROM jobs WHERE id = ?", (first,)).fetchone()[0]
    app.state.db.conn.execute("UPDATE jobs SET finished_at = ? WHERE id = ?", (t_first - 5, late))
    assert history_cmd.sync(AsUser(c, bob), out, "test")["chats"] == 1
    assert f"chat-{late}.json" in files(out, "chats")


def test_cli_command(env, tmp_path, capsys):
    c, app, admin, bob = env
    add_run(app, 1, "via the cli")
    cli.main(["agents", "sync", "--to", str(tmp_path / "h")], client=_Auth(c, admin))
    assert "1 agent run(s)" in capsys.readouterr().out


class _Auth:
    """A client that adds the admin's key, as the real CLI client does."""

    def __init__(self, c, h):
        self.c, self.h = c, h

    def get(self, path, params=None):
        return self.c.get(path, params=params, headers=self.h)
