"""Backup and restore of the coordinator's data. Temp folders only: never the real data/."""
import atexit
import gc
import hashlib
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from shanidar import backup, config
from shanidar.backup import BackupError
from shanidar.cli import main as cli
from shanidar.coordinator import files as user_files
from shanidar.coordinator import providers
from shanidar.coordinator.app import create_app
from shanidar.coordinator.db import Database


@pytest.fixture(autouse=True)
def never_the_real_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "unused-default-data")
    monkeypatch.setattr(config, "SHANIDAR_URL", "http://127.0.0.1:9")  # nothing listens there
    monkeypatch.setattr(backup, "DEFAULT_DIR", tmp_path / "default-backups")


_SEEDS: list = []                        # [(folder, what is in it)]


def seed(data: Path) -> dict:
    """A copy of one small but real coordinator data folder. Making it takes 4 seconds, so that happens once."""
    if not _SEEDS:
        made = Path(tempfile.mkdtemp(prefix="shanidar-test-seed-"))
        atexit.register(shutil.rmtree, made, ignore_errors=True)
        _SEEDS.append((made / "data", fresh(made / "data")))
    folder, out = _SEEDS[0]
    shutil.copytree(folder, data, dirs_exist_ok=True)
    return dict(out)


def fresh(data: Path) -> dict:
    """Another coordinator, with keys of its own. Made through the app itself in a separate process that then
    exits, like a coordinator that was stopped (in this process, pool threads would keep connections open)."""
    code = ("import json, runpy, sys; from pathlib import Path; "
            "print(json.dumps(runpy.run_path(sys.argv[1])['_seed'](Path(sys.argv[2]))))")
    r = subprocess.run([sys.executable, "-c", code, __file__, str(data)], capture_output=True, text=True,
                       cwd=Path(__file__).resolve().parents[1], timeout=120)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    out["sealed"] = out["sealed"].encode()
    return out


def _seed(data: Path) -> dict:
    app = create_app(data, sweep=False)
    with TestClient(app) as c:
        key = (data / "admin.key").read_text()
        h = {"Authorization": f"Bearer {key}"}
        conn, root = app.state.db.conn, app.state.storage.root
        user = dict(conn.execute("SELECT * FROM users").fetchone())
        ws = c.get("/workspaces", headers=h)
        ws = user_files.workspaces(conn, user)[0] if ws.status_code != 200 else user_files.workspaces(conn, user)[0]
        f = user_files.save_text(conn, root, user, ws, "notes.txt", "سڵاو hello")
        done = c.post("/jobs", json={"type": "echo", "spec": {"message": "a"}}, headers=h).json()["id"]
        waiting = c.post("/jobs", json={"type": "echo", "spec": {"message": "b"}}, headers=h).json()["id"]
        app.state.storage.save_result(done, {"echo": "a"})
        app.state.storage.append_log(done, "ran")
        conn.execute("UPDATE jobs SET state = 'succeeded' WHERE id = ?", (done,))
        (app.state.storage.job_dir(waiting) / "result.json").write_text('{"half wri')  # caught mid-write
        app.state.storage.save_checkpoint(waiting, b"ckpt")
        app.state.storage.append_log(999, "left over from a job that no longer exists")
        sealed = app.state.keybox.seal("sk-provider").decode()
    (data / "logs").mkdir()
    (data / "logs" / "coordinator.log").write_text("not part of a backup")
    return {"key": key, "file": f"files/{user['id']}/{f['id']}", "done": done, "waiting": waiting, "sealed": sealed}


def tree(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def rewrite(src: Path, dst: Path, change) -> Path:
    """Copy an archive, letting `change(entries)` edit the {name: bytes} in between."""
    with zipfile.ZipFile(src) as z:
        entries = {n: z.read(n) for n in z.namelist()}
    change(entries)
    with zipfile.ZipFile(dst, "w") as z:
        for n, b in entries.items():
            z.writestr(n, b)
    return dst


# ---- round trip -----------------------------------------------------------------------------------------------------

def test_round_trip_into_an_empty_folder(tmp_path):
    s = seed(tmp_path / "data")
    r = backup.create(tmp_path / "data", tmp_path / "out")
    assert r["warnings"] == [] and not list((tmp_path / "data").glob(".backup-*"))
    with zipfile.ZipFile(r["path"]) as z:
        names = set(z.namelist())
    assert {"shanidar.db", "secret.key", "admin.key", s["file"], f"jobs/{s['done']}/result.json",
            f"jobs/{s['done']}/log.txt", f"jobs/{s['waiting']}/checkpoint.bin", "manifest.json"} == names

    new = tmp_path / "new-pc" / "data"
    out = backup.restore(r["path"], new)
    assert out["aside"] is None and (new / s["file"]).read_text(encoding="utf-8") == "سڵاو hello"
    assert providers.KeyBox(new).open(s["sealed"]) == "sk-provider"      # members' provider keys still decrypt
    with TestClient(create_app(new, sweep=False)) as c:                   # the old admin key logs in
        h = {"Authorization": f"Bearer {s['key']}"}
        assert c.get("/me", headers=h).json()["name"] == "admin"
        assert c.get(f"/jobs/{s['done']}", headers=h).json()["result"] == {"echo": "a"}
        assert c.get(f"/jobs/{s['waiting']}", headers=h).status_code == 200


def test_existing_data_is_moved_aside_not_overwritten(tmp_path):
    data = tmp_path / "data"
    s = seed(data)
    archive = backup.create(data, tmp_path / "out")["path"]
    (data / s["file"]).write_text("changed after the backup")
    (data / "files" / "1" / "777").write_text("new after the backup")
    (data / "secret.key").write_bytes(b"another key")
    before = tree(data)
    out = backup.restore(archive, data)
    kept = tree(out["aside"])
    for name in (s["file"], "files/1/777", "secret.key", "admin.key", "jobs/999/log.txt"):
        assert kept[name] == before[name]
    assert sqlite3.connect(out["aside"] / "shanidar.db").execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 2
    assert (data / s["file"]).read_text(encoding="utf-8") == "سڵاو hello"
    assert not (data / "files" / "1" / "777").exists() and not (data / "jobs" / "999").exists()
    assert (data / "logs" / "coordinator.log").exists()                   # things we don't manage stay put
    assert backup.restore(archive, data)["aside"] != out["aside"]         # a second restore keeps both


# ---- while the server is working --------------------------------------------------------------------------------------

def test_backup_during_concurrent_writes_is_one_consistent_moment(tmp_path):
    data = tmp_path / "data"
    s = seed(data)
    db, stop, errors, rounds = Database(data / "shanidar.db"), threading.Event(), [], [0]
    user = {"id": 1}
    ws = user_files.workspaces(db.conn, user)[0]

    def writer(k):
        i = 0
        try:
            while not stop.is_set():
                i += 1
                # replaces the same name over and over, creates others, deletes some: every way files change
                user_files.save_text(db.conn, data, user, ws, f"w{k}.txt", f"{k}-{i}" * 500, conflict="replace")
                f = user_files.save_text(db.conn, data, user, ws, f"x{k}-{i}.txt", f"{i}")
                if i % 2:
                    user_files.delete_file(db.conn, data, {**f, "user_id": 1})
                rounds[0] += 1
        except Exception as e:  # noqa: BLE001 - the backup must never make the server's writes fail
            errors.append(repr(e))

    ts = [threading.Thread(target=writer, args=(k,)) for k in range(3)]
    for t in ts:
        t.start()
    try:
        made = []
        while len(made) < 4 or (rounds[0] <= 10 and len(made) < 16):       # a slow computer writes less during four backups
            made.append(backup.create(data, tmp_path / "out"))
    finally:
        stop.set()
        for t in ts:
            t.join()
    assert errors == [] and rounds[0] > 10
    for i, r in enumerate(made):
        assert r["warnings"] == []
        new = tmp_path / f"restored{i}"
        backup.restore(r["path"], new)
        rows = sqlite3.connect(new / "shanidar.db").execute("SELECT id, sha256 FROM files").fetchall()
        assert rows and {str(fid) for fid, _ in rows} == {p.name for p in (new / "files" / "1").iterdir()}
        for fid, sha in rows:  # every file is exactly the version its row describes
            assert hashlib.sha256((new / "files" / "1" / str(fid)).read_bytes()).hexdigest() == sha
    assert s["file"] in zipfile.ZipFile(made[0]["path"]).namelist()


def test_missing_user_file_is_reported_not_hidden(tmp_path):
    s = seed(tmp_path / "data")
    (tmp_path / "data" / s["file"]).unlink()
    r = backup.create(tmp_path / "data", tmp_path / "out")
    assert len(r["warnings"]) == 1 and s["file"] in r["warnings"][0]


def test_restore_is_refused_while_another_process_uses_the_data(tmp_path):
    data = tmp_path / "data"
    seed(data)
    archive = backup.create(data, tmp_path / "out")["path"]
    code = ("import sys; from pathlib import Path; from shanidar.coordinator.db import Database; "
            "d = Database(Path(sys.argv[1]) / 'shanidar.db'); print('up', flush=True); sys.stdin.read()")
    child = subprocess.Popen([sys.executable, "-c", code, str(data)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             text=True, cwd=Path(__file__).resolve().parents[1])
    try:
        assert child.stdout.readline().strip() == "up"
        with pytest.raises(BackupError, match="coordinator is running"):
            backup.restore(archive, data)
        assert not list(data.glob("before-restore-*")) and not list(data.glob(".restore-*"))
    finally:
        child.stdin.close()
        child.wait(10)
    assert backup.restore(archive, data)["aside"]                          # fine once it has stopped


# ---- bad archives ------------------------------------------------------------------------------------------------------

def refused(archive, data, match):
    before = tree(data)
    with pytest.raises(BackupError, match=match):
        backup.restore(archive, data)
    assert tree(data) == before and not list(data.glob("*restore-*"))      # nothing touched, nothing left behind


def test_damaged_archives_are_refused_and_change_nothing(tmp_path):
    data = tmp_path / "data"
    s = seed(data)
    good = backup.create(data, tmp_path / "out")["path"]
    assert not backup.coordinator_running(data)                            # settles the old db into one file

    refused(rewrite(good, tmp_path / "a.zip", lambda e: e.update({s["file"]: b"tampered"})), data, "checksum")
    refused(rewrite(good, tmp_path / "b.zip", lambda e: e.pop(s["file"])), data, "incomplete")
    refused(rewrite(good, tmp_path / "c.zip", lambda e: e.pop("manifest.json")), data, "not a Shanidar backup")
    refused(rewrite(good, tmp_path / "d.zip", lambda e: e.update({"manifest.json": b"{"})), data, "manifest is damaged")
    raw = bytearray(good.read_bytes())
    raw[len(raw) // 3] ^= 0xFF                                             # one flipped byte on a bad disk
    (tmp_path / "e.zip").write_bytes(raw)
    refused(tmp_path / "e.zip", data, "damaged")
    (tmp_path / "f.zip").write_bytes(good.read_bytes()[:-400])             # a copy that was cut short
    refused(tmp_path / "f.zip", data, "damaged")
    (tmp_path / "g.zip").write_text("hello")
    refused(tmp_path / "g.zip", data, "damaged")
    refused(tmp_path / "nope.zip", data, "no such file")


@pytest.mark.parametrize("evil", ["../evil.txt", "files/../../evil.txt", "/tmp/evil.txt", "C:/evil.txt", "C:evil.txt",
                                  "..\\evil.txt", "files/1/2:stream", "jobs/1/../../evil", "files/1/2\n", "worker.json"])
def test_path_traversal_is_refused(tmp_path, evil):
    data = tmp_path / "data"
    seed(data)
    good = backup.create(data, tmp_path / "out")["path"]
    assert not backup.coordinator_running(data)

    def plant(e):  # a well-formed archive: the evil entry is listed with a correct checksum
        m = json.loads(e["manifest.json"])
        m["files"][evil] = {"sha256": hashlib.sha256(b"x").hexdigest(), "size": 1}
        e[evil], e["manifest.json"] = b"x", json.dumps(m).encode()

    refused(rewrite(good, tmp_path / "evil.zip", plant), data, "refused|incomplete")
    assert not list(tmp_path.rglob("evil.txt"))


def test_failed_swap_puts_the_current_data_back(tmp_path, monkeypatch):
    data = tmp_path / "data"
    seed(data)
    archive = backup.create(data, tmp_path / "out")["path"]
    assert not backup.coordinator_running(data)
    real, calls = os.rename, []

    def flaky(src, dst):
        calls.append(src)
        if len(calls) == 7:  # after everything moved aside and some of the new files are in place
            raise PermissionError("in use")
        return real(src, dst)

    monkeypatch.setattr(backup.os, "rename", flaky)
    refused(archive, data, "your current data is back in place")


# ---- where it goes, who can read it, rotation ---------------------------------------------------------------------------

def test_default_location_is_outside_the_repo_and_the_data_folder():
    repo = Path(backup.__file__).resolve().parents[1]
    default = Path.home() / ".shanidar" / "backups"
    assert repo not in default.resolve().parents
    src = Path(backup.__file__).read_text(encoding="utf-8")
    assert 'DEFAULT_DIR = Path.home() / ".shanidar" / "backups"' in src


def test_archive_is_readable_by_its_owner_only(tmp_path):
    seed(tmp_path / "data")
    r = backup.create(tmp_path / "data", tmp_path / "out")
    assert r["private"] is True
    if os.name != "nt":
        assert stat.S_IMODE(r["path"].stat().st_mode) == 0o600
    else:
        want = backup.owner_only_sddl()
        assert want and backup.dacl_sddl(r["path"]) == backup.canonical_sddl(want)   # exactly: this user, protected
        acl = subprocess.run(["icacls", str(r["path"])], capture_output=True, text=True).stdout.lower()
        for broad in ("everyone", "\\users:", "authenticated users", "owner rights", "administrators"):
            assert broad not in acl, f"the backup is readable by {broad}: {acl}"


@pytest.mark.skipif(os.name != "nt", reason="Windows access lists")
def test_extra_explicit_entries_are_removed_too(tmp_path):
    """As on Windows Server (e.g. GitHub's runners): a new file can carry explicit entries, which removing
    inheritance doesn't touch. The backup's access list must still end up as exactly one entry."""
    f = tmp_path / "secret.zip"
    f.write_bytes(b"x")
    assert backup.set_dacl(f, "D:P(A;;FR;;;BU)(A;;FA;;;OW)(A;;FA;;;BA)(A;;FA;;;SY)")   # Users, OWNER RIGHTS, admins
    assert "(A;;FR;;;BU)" in backup.dacl_sddl(f)
    want = backup.owner_only_sddl()
    assert backup.set_dacl(f, want) and backup.dacl_sddl(f) == backup.canonical_sddl(want)
    assert f.read_bytes() == b"x"                                                    # and we can still read it


@pytest.mark.skipif(os.name != "nt", reason="Windows access lists")
def test_canonical_sddl_uses_windows_short_names(tmp_path):
    """GitHub's runners run as the built-in Administrator; Windows writes that SID back as "LA"."""
    sid = backup.current_user_sid()
    admin = sid.rsplit("-", 1)[0] + "-500" if sid.startswith("S-1-5-21-") else sid
    assert backup.canonical_sddl(f"D:P(A;;FA;;;{admin})") in (f"D:P(A;;FA;;;{admin})", "D:P(A;;FA;;;LA)")
    assert backup.canonical_sddl("D:P(A;;FA;;;S-1-5-32-545)") == "D:P(A;;FA;;;BU)"


def test_unsafe_targets_are_refused(tmp_path):
    data = tmp_path / "data"
    seed(data)
    for to in (data, data / "backups"):
        with pytest.raises(BackupError, match="outside the data folder"):
            backup.create(data, to)
    with pytest.raises(BackupError, match="no coordinator data"):
        backup.create(tmp_path / "empty", tmp_path / "out")
    with pytest.raises(BackupError, match="at least 1"):
        backup.create(data, tmp_path / "out", keep=0)
    assert not (tmp_path / "empty").exists() and not (tmp_path / "out").exists()


def test_keep_only_deletes_archives_this_command_made_for_this_coordinator(tmp_path):
    data, other, out = tmp_path / "data", tmp_path / "other", tmp_path / "out"
    seed(data)
    fresh(other)
    theirs = backup.create(other, out)["path"]                             # another coordinator, same folder
    bystanders = [out / "holiday.zip", out / "shanidar-backup-20200101-000000.zip", out / "notes.txt"]
    for p in bystanders:
        p.write_text("not ours")
    ours = [backup.create(data, out)["path"] for _ in range(3)]
    r = backup.create(data, out, keep=2)
    assert sorted(r["removed"]) == sorted(ours[:2])
    assert ours[2].exists() and r["path"].exists() and theirs.exists() and all(p.exists() for p in bystanders)


# ---- command line --------------------------------------------------------------------------------------------------------

def test_cli_warns_about_secrets_and_asks_before_restoring(tmp_path, monkeypatch, capsys):
    data = tmp_path / "data"
    seed(data)
    cli.main(["backup", "--data", str(data)])
    out = capsys.readouterr().out
    assert "CONTAINS SECRETS" in out and "not encrypted" in out and str(backup.DEFAULT_DIR.resolve()) in out
    archive = next(backup.DEFAULT_DIR.glob("*.zip"))
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(backup.restore_command, "__defaults__", (False, lambda _: "n"))
    cli.main(["restore", str(archive), "--data", str(data)])
    assert "cancelled" in capsys.readouterr().out and not list(data.glob("before-restore-*"))
    cli.main(["restore", str(archive), "--data", str(data), "--yes"])
    out = capsys.readouterr().out
    assert "previous data was kept in" in out and len(list(data.glob("before-restore-*"))) == 1
    with pytest.raises(SystemExit, match="restore failed: no such file"):
        cli.main(["restore", str(tmp_path / "nope.zip"), "--data", str(data), "--yes"])


def test_cli_warns_when_the_target_is_in_a_git_repo(tmp_path):
    seed(tmp_path / "data")
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    assert "inside a git repository" in backup.backup_command(tmp_path / "data", tmp_path / "repo" / "b", None)
