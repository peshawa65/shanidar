"""What someone deletes must be gone from the files on the server's disk, not only from the lists. Everything here reads the raw bytes."""
import asyncio
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from shanidar import backup, config
from shanidar.coordinator import app as server
from shanidar.coordinator import files, knowledge
from shanidar.coordinator.db import Database, now

WORD = "Zimtstern"
LONG = f"{WORD} " * 3000                                    # over many pages of the database


@pytest.fixture(autouse=True)
def never_the_real_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "unused")
    monkeypatch.setattr(config, "SHANIDAR_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(backup, "DEFAULT_DIR", tmp_path / "backups")


def where(folder: Path, word: str = WORD) -> list[str]:
    """Every file below this folder that has the word in it, also as UTF-16. Not -shm: Windows locks it at times, and it holds SQLite's index of the -wal, no text."""
    forms = (word.encode(), word.encode("utf-16-le"))
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and not p.name.endswith("-shm") and any(f in p.read_bytes() for f in forms))


def in_archive(path: Path) -> list[str]:
    with zipfile.ZipFile(path) as z:
        return [n for n in z.namelist() if WORD.encode() in z.read(n)]


def chat(c, app, h, text: str = LONG) -> str:
    """A finished chat of two messages, as the page and a worker leave it."""
    cid = c.post("/chats", json={"share": False}, headers=h).json()["id"]
    conn = app.state.db.conn
    uid = conn.execute("SELECT id FROM users").fetchone()["id"]
    job = conn.execute("INSERT INTO jobs(user_id, type, spec, max_attempts, created_at, queued_at, finished_at, state, error) VALUES (?,?,?,?,?,?,?,?,?)",
                       (uid, "chat", json.dumps({"model": "m", "messages": [{"role": "user", "content": text}]}), 3, now(), now(), now(), "succeeded", f"an error about {WORD}")).lastrowid
    conn.execute("INSERT INTO chat_turns(job_id, chat_id, candidate) VALUES (?,?,0)", (job, cid))
    conn.execute("INSERT INTO events(at, kind, job_id, detail) VALUES (?,?,?,?)", (now(), "requeued", job, f"about {WORD}"))
    st = app.state.storage
    st.save_result(job, {"message": {"role": "assistant", "content": text}})
    st.append_log(job, text)
    st.save_checkpoint(job, text.encode())
    return cid


def test_a_deleted_chat_is_gone_from_the_disk(tmp_path):
    app = server.create_app(tmp_path / "data", sweep=False)
    with TestClient(app) as c:
        h = {"Authorization": f"Bearer {(tmp_path / 'data' / 'admin.key').read_text()}"}
        cid = chat(c, app, h)
        assert where(tmp_path / "data")
        assert c.delete(f"/chats/{cid}", headers=h).json()["deleted"]
        assert app.state.db.empty_wal()
        assert where(tmp_path / "data") == []


def test_the_server_empties_the_wal_by_itself(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "WAL_EMPTY_S", 0.5)
    app = server.create_app(tmp_path / "data")
    with TestClient(app) as c:
        h = {"Authorization": f"Bearer {(tmp_path / 'data' / 'admin.key').read_text()}"}
        c.delete(f"/chats/{chat(c, app, h)}", headers=h)
        end = time.monotonic() + 20
        while where(tmp_path / "data") and time.monotonic() < end:
            time.sleep(0.3)
        assert where(tmp_path / "data") == []


def test_a_reader_is_never_kept_waiting(tmp_path):
    db = Database(tmp_path / "t.db")
    db.conn.execute("CREATE TABLE t(s TEXT)")
    db.conn.execute("INSERT INTO t VALUES (?)", (LONG,))
    reader = sqlite3.connect(tmp_path / "t.db", isolation_level=None)
    reader.execute("BEGIN")
    assert reader.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 1
    db.conn.execute("DELETE FROM t")
    t = time.monotonic()
    assert db.empty_wal() is False and time.monotonic() - t < 2                             # someone reads: later
    assert db.conn.execute("PRAGMA busy_timeout").fetchone()[0] == 30000
    assert reader.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 1
    reader.execute("COMMIT")
    assert db.empty_wal() and where(tmp_path) == []
    assert db.empty_wal()                                                                   # nothing to do
    reader.close()
    db.close()


def test_every_thread_overwrites(tmp_path):
    db, got = Database(tmp_path / "t.db"), []
    ts = [threading.Thread(target=lambda: got.append(db.conn.execute("PRAGMA secure_delete").fetchone()[0])) for _ in range(3)]
    for t in ts:
        t.start()
        t.join()
    assert got == [1, 1, 1] and db.conn.execute("PRAGMA secure_delete").fetchone()[0] == 1
    db.close()


@pytest.mark.parametrize("whole", [False, True])
def test_a_deleted_file_takes_its_text_out_of_knowledge(tmp_path, whole):
    app = server.create_app(tmp_path / "data", sweep=False)
    with TestClient(app) as c:
        h = {"Authorization": f"Bearer {(tmp_path / 'data' / 'admin.key').read_text()}"}
        conn, st = app.state.db.conn, app.state.storage
        files._ready(app.state)
        knowledge.init(conn)
        user = dict(conn.execute("SELECT * FROM users").fetchone())
        ws = c.post("/files/workspaces", json={"name": "w"}, headers=h).json()
        ws = dict(conn.execute("SELECT * FROM workspaces WHERE id = ?", (ws["id"],)).fetchone())
        gone, stays = (files.save_text(conn, st.root, user, ws, n, t) for n, t in (("a.txt", LONG), ("b.txt", "other")))
        k = conn.execute("INSERT INTO knowledge_collections(user_id, name, workspace_id, embed_model, state, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
                         (user["id"], "k", ws["id"], "e", "ready", now(), now())).lastrowid
        for f, text in ((gone, LONG), (stays, "other")):
            conn.execute("INSERT INTO knowledge_chunks(collection_id, file_id, ord, text, vec) VALUES (?,?,0,?,?)", (k, f["id"], text, b"\0" * 8))
            conn.execute("INSERT INTO knowledge_files(collection_id, file_id, name, sha256, chunks, status, indexed_at) VALUES (?,?,?,?,1,'indexed',?)", (k, f["id"], f["name"], "x", now()))
        assert c.delete(f"/files/workspaces/{ws['id']}" if whole else f"/files/{gone['id']}", headers=h).status_code == 200
        assert conn.execute("SELECT COUNT(*) FROM knowledge_chunks").fetchone()[0] == (0 if whole else 1)
        assert app.state.db.empty_wal() and where(tmp_path / "data") == []


@pytest.mark.parametrize("again", [False, True])
def test_a_file_deleted_while_it_is_read_in_is_not_added(tmp_path, monkeypatch, again):
    """`again`: a new file has its number already."""
    app = server.create_app(tmp_path / "data", sweep=False)
    with TestClient(app) as c:
        h = {"Authorization": f"Bearer {(tmp_path / 'data' / 'admin.key').read_text()}"}
        conn, st = app.state.db.conn, app.state.storage
        files._ready(app.state)
        knowledge.init(conn)
        user = dict(conn.execute("SELECT * FROM users").fetchone())
        wid = c.post("/files/workspaces", json={"name": "w"}, headers=h).json()["id"]
        ws = dict(conn.execute("SELECT * FROM workspaces WHERE id = ?", (wid,)).fetchone())
        f = files.save_text(conn, st.root, user, ws, "a.txt", LONG)
        k = conn.execute("INSERT INTO knowledge_collections(user_id, name, workspace_id, embed_model, state, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
                         (user["id"], "k", wid, "e", "ready", now(), now())).lastrowid

        async def embed(app_, user_, texts, *a):
            assert c.delete(f"/files/{f['id']}", headers=h).status_code == 200
            if again:
                time.sleep(0.05)
                assert files.save_text(conn, st.root, user, ws, "b.txt", "other")["id"] == f["id"]
            return [[1.0, 0.0] for _ in texts]
        monkeypatch.setattr(knowledge, "embed", embed)
        asyncio.run(knowledge.index(app, user, k))
        assert conn.execute("SELECT COUNT(*) FROM knowledge_chunks").fetchone()[0] == 0 == conn.execute("SELECT COUNT(*) FROM knowledge_files").fetchone()[0]


# ---- what was deleted before this existed ----------------------------------------------------------------------------------
def old_data(data: Path) -> None:
    """A database in which text was deleted the old way: still there, in free space. Made in a process that ends, like a stopped server."""
    code = ("import sys; from pathlib import Path; from shanidar.coordinator.db import Database; d = Path(sys.argv[1]); db = Database(d / 'shanidar.db'); c = db.conn; "
            "c.execute('PRAGMA secure_delete=OFF'); c.execute('CREATE TABLE t(id INTEGER PRIMARY KEY, s TEXT)'); "
            f"[c.execute('INSERT INTO t(s) VALUES (?)', (s,)) for s in ({WORD!r} * 9000, 'stays')]; c.execute('DELETE FROM t WHERE id = 1'); db.close()")
    r = subprocess.run([sys.executable, "-c", code, str(data)], capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1], timeout=60)
    assert r.returncode == 0, r.stderr
    assert where(data) == ["shanidar.db"]


def test_a_backup_has_no_old_leftovers(tmp_path):
    old_data(tmp_path / "data")
    r = backup.create(tmp_path / "data")
    assert in_archive(r["path"]) == [] and r["warnings"] == []
    assert where(tmp_path / "data") == ["shanidar.db"]                                      # a backup never changes the original


def test_the_host_cleans_up_once(tmp_path):
    data = tmp_path / "data"
    old_data(data)
    said = backup.erase_command(data, None, ask=lambda q: "n")
    assert said == "Nothing was changed." and where(data) == ["shanidar.db"] and not (tmp_path / "backups").exists()
    said = backup.erase_command(data, None, ask=lambda q: "y")
    assert where(data) == [] and "SSD" in said and "Older backups can still contain it" in said
    assert len(list((tmp_path / "backups").glob("*.zip"))) == 1
    db = Database(data / "shanidar.db")
    assert [r["s"] for r in db.conn.execute("SELECT s FROM t")] == ["stays"]
    db.close()


def test_not_while_the_server_runs_and_not_without_room(tmp_path, monkeypatch):
    data = tmp_path / "data"
    old_data(data)
    monkeypatch.setattr(backup.shutil, "disk_usage", lambda p: type("U", (), {"free": 10_000_000})())
    with pytest.raises(backup.BackupError, match="not enough free space"):
        backup.erase_leftovers(data)
    monkeypatch.undo()
    monkeypatch.setattr(backup, "DEFAULT_DIR", tmp_path / "backups")
    assert where(data) == ["shanidar.db"] and not (tmp_path / "backups").exists()
    db = Database(data / "shanidar.db")
    db.conn.execute("SELECT 1").fetchone()
    with pytest.raises(backup.BackupError, match="is running"):
        backup.erase_leftovers(data)
    db.close()
    with pytest.raises(backup.BackupError, match="no coordinator data"):
        backup.erase_leftovers(tmp_path / "nothing")


def test_a_cut_off_backup_is_cleared_later(tmp_path):
    data = tmp_path / "data"
    old_data(data)
    names = {".backup-0123456789ab": 90000, ".backup-ba9876543210": 60, ".backup-mine": 90000}
    for n, age in names.items():
        (data / n).mkdir()
        (data / n / "x").write_text("x")
        os.utime(data / n, (time.time() - age,) * 2)
    backup.create(data)
    assert sorted(p.name for p in data.glob(".backup-*")) == [".backup-ba9876543210", ".backup-mine"]


def test_the_command(tmp_path, capsys):
    from shanidar.cli import main
    old_data(tmp_path / "data")
    main.main(["erase-deleted", "--data", str(tmp_path / "data"), "--to", str(tmp_path / "b"), "--yes"])
    assert "The database was rewritten" in capsys.readouterr().out and where(tmp_path / "data") == [] and len(list((tmp_path / "b").glob("*.zip"))) == 1
    with pytest.raises(SystemExit, match="erase-deleted failed: no coordinator data"):
        main.main(["erase-deleted", "--data", str(tmp_path / "nothing"), "--yes"])
