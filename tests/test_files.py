"""Workspaces and files: upload/download, checksums, rename/delete, quota and size limits, path safety,
isolation between users, and the agent workspace tools."""
import hashlib

import pytest
from fastapi.testclient import TestClient

from shanidar.coordinator import files
from shanidar.coordinator.app import create_app
from tests.test_agents import FakeModel, headers, make_app, tool_call, wait_for


@pytest.fixture
def env(tmp_path):
    app = create_app(tmp_path, sweep=False)
    with TestClient(app) as c:
        admin = headers(tmp_path)

        def user(name):
            return {"Authorization": f"Bearer {c.post('/users', json={'name': name}, headers=admin).json()['api_key']}"}
        yield c, user, tmp_path


def ws_id(c, h, name="My files"):
    return next(w["id"] for w in c.get("/files/workspaces", headers=h).json() if w["name"] == name)


def upload(c, h, ws, name, data: bytes, **params):
    return c.post(f"/files/workspaces/{ws}/upload", params={"name": name, **params}, content=data, headers=h)


def test_upload_list_download_rename_delete(env):
    c, user, root = env
    a = user("alice")
    ws = ws_id(c, a)  # a default workspace exists from the first look
    data = b"city,people\nErbil,1500000\nSuli,900000\n"
    r = upload(c, a, ws, "cities.csv", data)
    assert r.status_code == 200, r.text
    f = r.json()
    assert f["size"] == len(data) and f["sha256"] == hashlib.sha256(data).hexdigest() and f["kind"] == "csv"
    assert [x["name"] for x in c.get(f"/files/workspaces/{ws}/files", headers=a).json()] == ["cities.csv"]

    d = c.get(f"/files/{f['id']}/content", headers=a)
    assert d.content == data and "attachment" in d.headers["content-disposition"]
    assert d.headers["x-content-type-options"] == "nosniff" and "sandbox" in d.headers["content-security-policy"]

    assert c.patch(f"/files/{f['id']}", json={"name": "towns.csv"}, headers=a).json()["name"] == "towns.csv"
    assert c.get("/me", headers=a).json()["storage"]["used_bytes"] == len(data)

    assert c.delete(f"/files/{f['id']}", headers=a).json()["ok"]
    assert c.get(f"/files/workspaces/{ws}/files", headers=a).json() == []
    assert not list((root / "files" / str(f["user_id"])).iterdir())  # bytes gone too
    assert c.get("/me", headers=a).json()["storage"]["used_bytes"] == 0


def test_name_conflicts(env):
    c, user, _ = env
    a = user("alice")
    ws = ws_id(c, a)
    upload(c, a, ws, "a.txt", b"one")
    assert upload(c, a, ws, "a.txt", b"two").status_code == 409
    assert upload(c, a, ws, "a.txt", b"three", conflict="rename").json()["name"] == "a (2).txt"
    rep = upload(c, a, ws, "a.txt", b"four!", conflict="replace").json()
    assert rep["size"] == 5 and c.get(f"/files/{rep['id']}/content", headers=a).content == b"four!"
    b = upload(c, a, ws, "b.txt", b"x").json()
    assert c.patch(f"/files/{b['id']}", json={"name": "a.txt"}, headers=a).status_code == 409


@pytest.mark.parametrize("bad", ["../../admin.key", "..", "a/b.txt", "a\\b.txt", "x\x00y", "con:", "trail.", "  "])
def test_unsafe_names_rejected(env, bad):
    c, user, root = env
    a = user("alice")
    ws = ws_id(c, a)
    assert upload(c, a, ws, bad, b"x").status_code == 422
    ok = upload(c, a, ws, "fine.txt", b"x").json()
    assert c.patch(f"/files/{ok['id']}", json={"name": bad}, headers=a).status_code == 422
    assert c.post("/files/workspaces", json={"name": bad}, headers=a).status_code == 422
    # nothing was written outside the user's folder
    assert sorted(p.name for p in (root / "files").iterdir()) == [str(ok["user_id"])]


def test_files_are_stored_by_id_not_name(env):
    c, user, root = env
    a = user("alice")
    f = upload(c, a, ws_id(c, a), "report final.txt", b"hello").json()
    assert (root / "files" / str(f["user_id"]) / str(f["id"])).read_bytes() == b"hello"


def test_users_cannot_touch_each_other(env):
    c, user, _ = env
    a, b = user("alice"), user("bob")
    ws = ws_id(c, a)
    f = upload(c, a, ws, "secret.txt", b"alice only").json()
    for method, url, kw in [
        ("get", f"/files/{f['id']}", {}), ("get", f"/files/{f['id']}/content", {}),
        ("patch", f"/files/{f['id']}", {"json": {"name": "mine.txt"}}), ("delete", f"/files/{f['id']}", {}),
        ("get", f"/files/workspaces/{ws}/files", {}), ("delete", f"/files/workspaces/{ws}", {}),
        ("patch", f"/files/workspaces/{ws}", {"json": {"name": "taken"}}),
        ("post", f"/files/workspaces/{ws}/text", {"json": {"name": "x.txt", "content": "hi"}}),
    ]:
        assert getattr(c, method)(url, headers=b, **kw).status_code == 404, (method, url)
    assert upload(c, b, ws, "drop.txt", b"x").status_code == 404
    assert c.get(f"/files/{f['id']}/content", headers=a).content == b"alice only"
    assert [w["name"] for w in c.get("/files/workspaces", headers=b).json()] == ["My files"]  # bob's own


def test_quota_and_size_limits(env, monkeypatch):
    c, user, root = env
    a = user("alice")
    ws = ws_id(c, a)
    monkeypatch.setattr(files, "QUOTA_MB", 1 / 1024 / 1024 * 100)    # 100 bytes
    assert upload(c, a, ws, "a.bin", b"x" * 60).status_code == 200
    r = upload(c, a, ws, "b.bin", b"x" * 60)
    assert r.status_code == 413 and "space" in r.json()["detail"]
    assert upload(c, a, ws, "a.bin", b"y" * 90, conflict="replace").status_code == 200  # old copy's space counts
    assert c.post(f"/files/workspaces/{ws}/text", json={"name": "t.txt", "content": "z" * 50},
                  headers=a).status_code == 413
    monkeypatch.setattr(files, "QUOTA_MB", 1024)
    monkeypatch.setattr(files, "MAX_FILE_MB", 1 / 1024 / 1024 * 10)  # 10 bytes per file
    r = upload(c, a, ws, "big.bin", b"x" * 11)
    assert r.status_code == 413 and "per file" in r.json()["detail"]

    def chunks():  # no content-length: the limit is enforced while streaming
        yield b"x" * 8
        yield b"x" * 8
    r = c.post(f"/files/workspaces/{ws}/upload", params={"name": "s.bin"}, content=chunks(), headers=a)
    assert r.status_code == 413
    assert not [p for p in (root / "files").rglob(".upload-*")]  # partial uploads are cleaned up
    assert [x["name"] for x in c.get(f"/files/workspaces/{ws}/files", headers=a).json()] == ["a.bin"]


def test_workspaces_create_rename_delete(env):
    c, user, root = env
    a = user("alice")
    w = c.post("/files/workspaces", json={"name": "Thesis"}, headers=a).json()
    assert c.post("/files/workspaces", json={"name": "Thesis"}, headers=a).status_code == 409
    assert c.patch(f"/files/workspaces/{w['id']}", json={"name": "Thesis data"}, headers=a).json()["name"] == "Thesis data"
    f = upload(c, a, w["id"], "x.csv", b"1,2").json()
    assert c.delete(f"/files/workspaces/{w['id']}", headers=a).json()["deleted_files"] == 1
    assert not (root / "files" / str(f["user_id"]) / str(f["id"])).exists()
    assert c.get(f"/files/{f['id']}", headers=a).status_code == 404


def test_save_text(env):
    c, user, _ = env
    a = user("alice")
    ws = ws_id(c, a)
    s = c.post(f"/files/workspaces/{ws}/text", json={"name": "answer.md", "content": "# 42"}, headers=a).json()
    assert s["source"] == "saved" and s["size"] == 4
    assert c.post(f"/files/workspaces/{ws}/text", json={"name": "answer.md", "content": "again"},
                  headers=a).json()["name"] == "answer (2).md"


def test_agent_reads_csv_and_writes_summary(tmp_path):
    fake = FakeModel(
        tool_call("list_workspace_files", {}, 0),
        tool_call("read_workspace_file", {"name": "cities.csv"}, 1),
        tool_call("write_workspace_file", {"name": "summary.md", "content": "2 cities, 2.4M people"}, 2),
        tool_call("finish", {"answer": "Saved summary.md"}, 3),
    )
    app = make_app(tmp_path, fake)
    with TestClient(app) as c:
        a = headers(tmp_path)
        ws = ws_id(c, a)
        upload(c, a, ws, "cities.csv", b"city,people\nErbil,1500000\nSuli,900000\n")
        assert f"workspace:{ws}" in [t["id"] for t in c.get("/agents/tools", headers=a).json()]
        run = c.post("/agents", json={"goal": "summarise my csv", "model": "local/x", "tools": [f"workspace:{ws}"]},
                     headers=a).json()
        done = wait_for(lambda: (d := c.get(f"/agents/{run['id']}", headers=a).json())["state"] != "running" and d,
                        what="agent to finish")
        assert done["state"] == "succeeded", done
        assert set(fake.calls[0]["tools"]) >= {"list_workspace_files", "read_workspace_file", "write_workspace_file"}
        results = [s["content"] for s in done["steps"] if s["kind"] == "tool"]
        assert "cities.csv" in results[0] and "Erbil,1500000" in results[1]
        fs = {f["name"]: f for f in c.get(f"/files/workspaces/{ws}/files", headers=a).json()}
        assert fs["summary.md"]["source"] == f"agent:{run['id']}"
        assert c.get(f"/files/{fs['summary.md']['id']}/content", headers=a).text == "2 cities, 2.4M people"


def test_agent_read_pages_and_errors(env):
    c, user, root = env
    a = user("alice")
    ws = ws_id(c, a)
    upload(c, a, ws, "long.txt", ("abcdefghij" * 1000).encode())
    upload(c, a, ws, "pic.png", b"\x89PNG\r\n\x1a\n\xff\xfe\x00")
    conn = c.app.state.db.conn
    u = dict(conn.execute("SELECT * FROM users WHERE name = 'alice'").fetchone())
    call = lambda op, **args: files.agent_call(conn, root, u, {"id": 1}, [ws], op, args)
    first = call("workspace:read", name="long.txt")
    assert "characters 0-3600 of 10000" in first and "offset=3600" in first
    assert "characters 9000-10000 of 10000; this is the end" in call("workspace:read", name="long.txt", offset=9000)
    assert "end of file" in call("workspace:read", name="long.txt", offset=10000)
    upload(c, a, ws, "short.txt", b"tiny")
    assert call("workspace:read", name="short.txt").startswith("[short.txt: the whole file, 4 characters]")
    assert "isn't a text file" in call("workspace:read", name="pic.png")
    assert "no file called" in call("workspace:read", name="nope.txt")
    assert "error" in call("workspace:write", name="../escape.txt", content="x")
    assert "error" in call("workspace:read", name="../../admin.key")


def test_agent_cannot_reach_other_workspaces(tmp_path):
    app = make_app(tmp_path, FakeModel())
    with TestClient(app) as c:
        admin = headers(tmp_path)
        bob = {"Authorization": f"Bearer {c.post('/users', json={'name': 'bob'}, headers=admin).json()['api_key']}"}
        bob_ws = ws_id(c, bob)
        # admin can't give an agent someone else's workspace
        r = c.post("/agents", json={"goal": "read bob's files", "model": "local/x", "tools": [f"workspace:{bob_ws}"]},
                   headers=admin)
        assert r.status_code == 404
        # and within a run, only the granted workspaces are reachable by name
        mine = ws_id(c, admin)
        other = c.post("/files/workspaces", json={"name": "Private"}, headers=admin).json()
        upload(c, admin, other["id"], "keep.txt", b"not for the agent")
        conn = c.app.state.db.conn
        u = dict(conn.execute("SELECT * FROM users WHERE is_admin = 1").fetchone())
        out = files.agent_call(conn, tmp_path, u, {"id": 1}, [mine], "workspace:read",
                               {"workspace": "Private", "name": "keep.txt"})
        assert "error" in out and "not for the agent" not in out


def test_agent_cannot_write_or_finish_blind(tmp_path):
    """A model that reads and writes/answers in the same turn has the write and answer held back until it has
    seen what it read (small models do this and then invent the data)."""
    both = {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
        {"id": "r", "type": "function", "function": {"name": "read_workspace_file", "arguments": '{"name": "n.csv"}'}},
        {"id": "w", "type": "function", "function": {"name": "write_workspace_file",
                                                     "arguments": '{"name": "s.md", "content": "made up"}'}},
        {"id": "f", "type": "function", "function": {"name": "finish", "arguments": '{"answer": "made up"}'}}]}}]}
    fake = FakeModel(both, tool_call("write_workspace_file", {"name": "s.md", "content": "sum is 6"}, 1),
                     tool_call("finish", {"answer": "sum is 6"}, 2))
    app = make_app(tmp_path, fake)
    with TestClient(app) as c:
        a = headers(tmp_path)
        ws = ws_id(c, a)
        upload(c, a, ws, "n.csv", b"x\n1\n2\n3\n")
        run = c.post("/agents", json={"goal": "sum the csv", "model": "local/x", "tools": [f"workspace:{ws}"]},
                     headers=a).json()
        done = wait_for(lambda: (d := c.get(f"/agents/{run['id']}", headers=a).json())["state"] != "running" and d,
                        what="agent to finish")
        assert done["state"] == "succeeded" and done["answer"] == "sum is 6"
        held = [s for s in done["steps"] if s["kind"] == "tool" and s["state"] == "failed"]
        assert [s["tool"] for s in held] == ["write_workspace_file", "finish"]
        second_call = fake.calls[1]["messages"]
        assert any(m.get("role") == "tool" and "1\n2\n3" in m["content"] for m in second_call)
        f = next(x for x in c.get(f"/files/workspaces/{ws}/files", headers=a).json() if x["name"] == "s.md")
        assert c.get(f"/files/{f['id']}/content", headers=a).text == "sum is 6"


def test_agent_runs_at_most_a_few_calls_per_turn(tmp_path):
    many = {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"r{i}", "type": "function", "function": {"name": "list_workspace_files", "arguments": "{}"}}
        for i in range(30)]}}]}
    app = make_app(tmp_path, FakeModel(many, tool_call("finish", {"answer": "ok"}, 1)))
    with TestClient(app) as c:
        a = headers(tmp_path)
        ws = ws_id(c, a)
        run = c.post("/agents", json={"goal": "list", "model": "local/x", "tools": [f"workspace:{ws}"]}, headers=a).json()
        done = wait_for(lambda: (d := c.get(f"/agents/{run['id']}", headers=a).json())["state"] != "running" and d,
                        what="agent to finish")
        tools = [s for s in done["steps"] if s["kind"] == "tool"]
        assert done["state"] == "succeeded" and len(tools) == 30
        assert sum(s["state"] == "done" for s in tools) == 8


@pytest.mark.parametrize("moment", ["before the old bytes go", "after"])
def test_deleting_one_file_never_removes_a_new_one(tmp_path, monkeypatch, moment):
    """SQLite gives a freed number to the next file at once. If that new file is saved while the old one is being deleted, the delete
    must not take the new file's bytes (seen once in a backup test, 2026-12-22)."""
    from pathlib import Path

    from shanidar.coordinator import files
    from shanidar.coordinator.db import Database
    conn = Database(tmp_path / "shanidar.db").conn
    conn.execute("INSERT INTO users(name, api_key_hash, created_at) VALUES ('a', 'x', 1)")
    files._ready(__import__("types").SimpleNamespace(db=__import__("types").SimpleNamespace(conn=conn)))
    user = {"id": 1}
    ws = files.workspaces(conn, user)[0]
    old = files.save_text(conn, tmp_path, user, ws, "old.txt", "old")
    real, new = Path.unlink, {}

    def unlink(self, missing_ok=False):
        def save():
            if not new and not self.name.startswith(".upload"):
                new.update(files.save_text(conn, tmp_path, user, ws, "new.txt", "precious"))
        if moment.startswith("before"):
            save()
        real(self, missing_ok=missing_ok)
        save()
    monkeypatch.setattr(Path, "unlink", unlink)
    files.delete_file(conn, tmp_path, {**old, "user_id": 1})
    assert new and new["id"] == old["id"]                                       # the number really is given out again
    assert files._path(tmp_path, {"id": new["id"], "user_id": 1}).read_text() == "precious"
    assert [p.name for p in (tmp_path / "files" / "1").iterdir()] == [str(new["id"])]          # and nothing is left over


def test_a_delete_that_fails_keeps_the_file(tmp_path, monkeypatch):
    from shanidar.coordinator import files
    from shanidar.coordinator.db import Database
    import types
    conn = Database(tmp_path / "shanidar.db").conn
    conn.execute("INSERT INTO users(name, api_key_hash, created_at) VALUES ('a', 'x', 1)")
    files._ready(types.SimpleNamespace(db=types.SimpleNamespace(conn=conn)))
    ws = files.workspaces(conn, {"id": 1})[0]
    f = files.save_text(conn, tmp_path, {"id": 1}, ws, "a.txt", "keep me")
    from contextlib import contextmanager
    real = files.tx

    @contextmanager
    def failing(c):
        with real(c):
            yield
            raise OSError("disk full")
    monkeypatch.setattr(files, "tx", failing)
    with pytest.raises(OSError, match="disk full"):
        files.delete_file(conn, tmp_path, {**f, "user_id": 1})
    assert files._path(tmp_path, {"id": f["id"], "user_id": 1}).read_text() == "keep me"
    assert conn.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 1


def test_deleting_a_workspace_erases_its_files_and_a_crash_leaves_none(env):
    import os

    from shanidar.coordinator import files
    c, user, _ = env
    a = user("alice")
    ws = c.post("/files/workspaces", json={"name": "gone soon"}, headers=a).json()["id"]
    for n in ("a.txt", "b.txt"):
        assert upload(c, a, ws, n, b"secret plans").status_code == 200
    root = c.app.state.storage.root
    assert c.delete(f"/files/workspaces/{ws}", headers=a).json()["deleted_files"] == 2
    left = [p for p in (root / "files").rglob("*") if p.is_file()]
    assert not any(b"secret plans" in p.read_bytes() for p in left)
    assert left == [] or all(".deleted-" not in p.name for p in left)


class Died(BaseException):
    """The program ends here: nothing after this line runs, no cleaning up either."""


@pytest.mark.parametrize("moment", ["before the delete is saved", "after"])
def test_a_crash_while_deleting_loses_nothing_and_leaves_nothing(tmp_path, monkeypatch, moment):
    import os
    import types

    from shanidar.coordinator import files
    from shanidar.coordinator.db import Database

    def start():
        state = types.SimpleNamespace(db=Database(tmp_path / "shanidar.db"), storage=types.SimpleNamespace(root=tmp_path))
        files._ready(state)
        return state.db.conn
    conn = start()
    conn.execute("INSERT INTO users(name, api_key_hash, created_at) VALUES ('a', 'x', 1)")
    ws = files.workspaces(conn, {"id": 1})[0]
    f = {**files.save_text(conn, tmp_path, {"id": 1}, ws, "a.txt", "precious"), "user_id": 1}
    here = files._path(tmp_path, f)
    os.utime(here, (1, 1))                                       # saved long ago: that must not decide anything
    # die at that moment: stop there, and undo what the clean-up in Python did, since a dead program does none
    aside = []
    real_replace, real_unlink = os.replace, files.Path.unlink

    def replace(a, b):
        if ".deleted-" in str(a):
            return None                                          # the putting back never happens
        real_replace(a, b)
        aside.append(b)
        if moment.startswith("before"):
            raise Died()
    monkeypatch.setattr(files.os, "replace", replace)
    monkeypatch.setattr(files.Path, "unlink", lambda self, missing_ok=False: (_ for _ in ()).throw(Died()))
    with pytest.raises(Died):
        files.delete_file(conn, tmp_path, f)
    monkeypatch.setattr(files.os, "replace", real_replace)
    monkeypatch.setattr(files.Path, "unlink", real_unlink)
    assert aside[0].exists() and not here.exists()
    conn = start()                                               # the next start
    names = [p.name for p in here.parent.iterdir()]
    if moment.startswith("before"):
        assert names == [str(f["id"])] and here.read_text() == "precious"
        assert conn.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 1
    else:
        assert names == [] and conn.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 0


def test_after_a_crash_a_new_file_with_the_same_number_is_never_touched(tmp_path):
    import types

    from shanidar.coordinator import files
    from shanidar.coordinator.db import Database
    db = Database(tmp_path / "shanidar.db")
    state = types.SimpleNamespace(db=db, storage=types.SimpleNamespace(root=tmp_path))
    files._ready(state)
    db.conn.execute("INSERT INTO users(name, api_key_hash, created_at) VALUES ('a', 'x', 1)")
    ws = files.workspaces(db.conn, {"id": 1})[0]
    new = files.save_text(db.conn, tmp_path, {"id": 1}, ws, "new.txt", "new")
    lost = files.save_text(db.conn, tmp_path, {"id": 1}, ws, "lost.txt", "lost")
    folder = tmp_path / "files" / "1"
    (folder / str(lost["id"])).unlink()                                         # this row's own bytes are gone for good
    for n in (new["id"], lost["id"], 99):
        (folder / f".deleted-{n}-00ff").write_text("someone's old file")
    (folder / ".deleted-0123456789abcdef").write_text("named by an earlier version")
    state.files_ready = False
    files._ready(state)
    assert {p.name: p.read_text() for p in folder.iterdir()} == {str(new["id"]): "new"}      # and "lost" isn't given a stranger's text
