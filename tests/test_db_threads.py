"""Regression: GET /jobs/94 -> 500 "InterfaceError: bad parameter or other API misuse", heartbeat 500s
"cannot start a transaction within a transaction", and a false 404 for an existing job. Cause: one sqlite3
connection used by two threads at once (FastAPI resolves a sync dependency in one thread-pool thread and runs
the endpoint in another). db.conn is now a proxy that always uses the calling thread's own connection."""
import threading

from fastapi.testclient import TestClient

from shanidar.coordinator import db
from shanidar.coordinator.app import create_app

CAPS = {"job_types": ["echo"], "models": [], "ram_gb": 16}


def test_conn_passed_between_threads_uses_each_threads_own_connection(tmp_path):
    d = db.Database(tmp_path / "t.db")
    conn = d.conn                                   # fetched here, used in other threads below
    conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)")
    seen, errors = set(), []

    def work(k):
        try:
            seen.add(id(d.thread_conn()))
            for i in range(200):
                with db.tx(conn):                    # BEGIN IMMEDIATE ... COMMIT on this thread's connection
                    conn.execute("INSERT INTO t (n) VALUES (?)", (k * 1000 + i,))
                assert conn.execute("SELECT n FROM t WHERE n = ?", (k * 1000 + i,)).fetchone()["n"] == k * 1000 + i
        except Exception as e:                       # noqa: BLE001 - collected and asserted below
            errors.append(repr(e))

    ts = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert errors == []
    assert len(seen) == 8                            # every thread had its own connection
    assert conn.execute("SELECT COUNT(*) AS c FROM t").fetchone()["c"] == 1600


def test_parallel_job_reads_and_heartbeats_never_500_or_false_404(tmp_path):
    """The browser's parallel Labs refresh + worker heartbeats, hammered from several threads."""
    app = create_app(tmp_path, sweep=False)
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        ids = [c.post("/jobs", json={"type": "echo", "spec": {"message": str(i)}}, headers=admin).json()["id"]
               for i in range(5)]
        w = c.post("/workers/register", json={"name": "pc", "caps": CAPS}, headers=admin).json()
        wh = {"Authorization": f"Bearer {w['token']}"}
        bad = []

        def reader(k):
            for i in range(40):
                jid = ids[(k + i) % len(ids)]
                for path in (f"/jobs/{jid}", "/jobs?limit=200", "/groups"):
                    r = c.get(path, headers=admin)
                    if r.status_code != 200:
                        bad.append((path, r.status_code, r.text[:120]))

        def beater():
            for _ in range(60):
                r = c.post("/worker/heartbeat", json={"caps": CAPS}, headers=wh)
                if r.status_code != 200:
                    bad.append(("heartbeat", r.status_code, r.text[:120]))

        ts = [threading.Thread(target=reader, args=(k,)) for k in range(6)] + \
             [threading.Thread(target=beater) for _ in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert bad == []


def files_in(folder):
    return sorted(p.name for p in folder.glob("shanidar.db*"))


def test_a_normal_end_leaves_one_database_file(tmp_path):
    """No -wal file stays behind, so the folder can be copied as it is. Several threads have used the database by then."""
    app = create_app(tmp_path, sweep=True)
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        ts = [threading.Thread(target=lambda i=i: c.post("/jobs", json={"type": "echo", "spec": {"message": str(i)}}, headers=admin)) for i in range(6)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert "shanidar.db-wal" in files_in(tmp_path)
    assert files_in(tmp_path) == ["shanidar.db"]
    with TestClient(create_app(tmp_path, sweep=False)) as c:                    # and everything is in it
        assert len(c.get("/jobs", headers=admin).json()) == 6


def test_ending_while_an_agent_waits_for_its_model(tmp_path):
    from test_agents import FakeModel, tool_call, wait_for
    app = create_app(tmp_path, sweep=True)
    app.state.agent_model = fake = FakeModel("hang")
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        run = c.post("/agents", json={"goal": "wait for it", "model": "local/x"}, headers=admin).json()
        wait_for(lambda: fake.calls)
    assert files_in(tmp_path) == ["shanidar.db"]
    app = create_app(tmp_path, sweep=False)
    app.state.agent_model = FakeModel(tool_call("finish", {"answer": "went on"}))
    with TestClient(app) as c:                                                  # it goes on at the next start
        done = wait_for(lambda: (lambda r: r if r["state"] != "running" else None)(c.get(f"/agents/{run['id']}", headers=admin).json()))
        assert done["state"] == "succeeded" and done["steps_used"] == 1


def test_connections_of_finished_threads_are_closed(tmp_path):
    d = db.Database(tmp_path / "t.db")
    for _ in range(30):
        t = threading.Thread(target=lambda: d.conn.execute("SELECT 1").fetchone())
        t.start()
        t.join()
    assert len(d._open) <= 2
    d.close()
    d.close()                                                                   # twice does no harm
    assert d.conn.execute("SELECT COUNT(*) AS n FROM users").fetchone()["n"] == 0       # and someone who is late still gets an answer


def test_a_crash_is_as_before(tmp_path):
    """Killed without closing anything: the -wal file stays, and the next start reads it."""
    import subprocess
    import sys
    code = ("import os, sys; from pathlib import Path; from shanidar.coordinator import db; d = db.Database(Path(sys.argv[1]) / 'shanidar.db'); "
            "d.conn.execute(\"INSERT INTO users(name, api_key_hash, created_at) VALUES ('sara', 'x', 1)\"); os._exit(1)")
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], timeout=60)
    assert "shanidar.db-wal" in files_in(tmp_path)
    d = db.Database(tmp_path / "shanidar.db")
    assert d.conn.execute("SELECT name FROM users").fetchone()["name"] == "sara"
    d.close()
    assert files_in(tmp_path) == ["shanidar.db"]
