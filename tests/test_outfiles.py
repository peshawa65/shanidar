"""What a stranger's job leaves in its folders is opened by the worker on the owner's PC. The job decides what stands there."""
import io
import json
import os
import subprocess
import threading
import time
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from shanidar.coordinator import bodylimit, scheduler
from shanidar.coordinator import storage as storage_mod
from shanidar.coordinator.app import create_app
from shanidar.worker import agent, outfiles, runners

SECRET = "PRIVATE-KEY-OF-THE-OWNER"
posix = pytest.mark.skipif(os.name == "nt", reason="Linux and macOS")


@pytest.fixture
def job(tmp_path):
    owner, folder = tmp_path / "owner", tmp_path / "job" / "out"
    owner.mkdir()
    folder.mkdir(parents=True)
    (owner / "id_rsa").write_text(SECRET)
    (owner / "result.json").write_text(json.dumps({"x": SECRET}))
    return types.SimpleNamespace(owner=owner, folder=folder)


def link(target, at, folder=False):
    try:
        os.symlink(target, at, target_is_directory=folder)
    except OSError:
        pytest.skip("links need a right this account doesn't have")


def junction(target, at):
    subprocess.run(["cmd", "/c", "mklink", "/J", str(at), str(target)], check=True, capture_output=True)


def refused(folder, name="result.json", limit=1000):
    with pytest.raises(outfiles.Unsafe) as e:
        outfiles.read(folder, name, limit)
    assert SECRET not in str(e.value) and str(folder.parent) not in str(e.value)                  # the text goes to whoever sent the job
    return str(e.value)


# ---- reading ---------------------------------------------------------------------------------------------------------------
def test_an_ordinary_file(job):
    assert outfiles.read(job.folder, "result.json", 1000) is None
    (job.folder / "result.json").write_bytes(b"{}")
    data, when = outfiles.read(job.folder, "result.json", 1000)
    assert data == b"{}" and outfiles.read(job.folder, "result.json", 1000, newer_than=when) is None
    assert outfiles.read(job.folder, "result.json", 2)[0] == b"{}"


def test_a_link_to_the_owners_file(job):
    link(job.owner / "id_rsa", job.folder / "result.json")
    refused(job.folder)
    (job.folder / "result.json").unlink()
    link(job.owner / "not there", job.folder / "result.json")
    refused(job.folder)
    assert (job.owner / "id_rsa").read_text() == SECRET


@pytest.mark.parametrize("how", ["symlink", "junction"])
def test_a_link_in_place_of_the_folder(job, how):
    job.folder.rmdir()
    if how == "junction":
        if os.name != "nt":
            pytest.skip("Windows")
        junction(job.owner, job.folder)
    else:
        link(job.owner, job.folder, folder=True)
    refused(job.folder)


def test_a_second_name_for_the_owners_file(job):
    os.link(job.owner / "id_rsa", job.folder / "result.json")
    refused(job.folder)


def test_a_folder_with_that_name(job):
    (job.folder / "result.json").mkdir()
    refused(job.folder)


@posix
def test_a_pipe_and_devices_do_not_hold_us(job):
    os.mkfifo(job.folder / "result.json")
    t = time.monotonic()
    refused(job.folder)
    assert time.monotonic() - t < 2
    for dev in ("/dev/zero", "/dev/tty"):
        with pytest.raises(outfiles.Unsafe):
            outfiles.read(Path("/dev"), Path(dev).name, 1000)


@posix
def test_a_socket(tmp_path):
    import socket
    d = Path("/tmp") / f"sh-{os.getpid()}"
    d.mkdir()
    s = socket.socket(socket.AF_UNIX)
    try:
        s.bind(str(d / "result.json"))
        refused(d)
    finally:
        s.close()
        (d / "result.json").unlink(missing_ok=True)
        d.rmdir()


def test_huge_and_sparse_files(job):
    f = job.folder / "result.json"
    f.write_bytes(b"x" * 1001)
    assert "bigger than" in refused(job.folder)
    with open(f, "wb") as h:
        if os.name == "nt":
            subprocess.run(["fsutil", "sparse", "setflag", str(f)], capture_output=True)
        h.truncate(1 << 33)                                                                       # 8 GB that take no room
    t = time.monotonic()
    assert "bigger than" in refused(job.folder)
    assert time.monotonic() - t < 20


def test_a_file_that_grows_while_it_is_read(job, monkeypatch):
    f = job.folder / "result.json"
    f.write_bytes(b"x" * 10)
    real = os.fstat

    def fstat(fd):
        st = real(fd)
        with open(f, "ab") as h:
            h.write(b"y" * 5000)
        return st
    monkeypatch.setattr(outfiles.os, "fstat", fstat)
    assert "bigger than" in refused(job.folder)


def test_a_file_that_is_swapped_all_the_time(job):
    """One thread puts an ordinary file and a link to the owner's file there in turns. Never may the owner's text come out.
    Only symbolic links: a job can make them to any path. A second name (hard link) for the owner's file it can't make from its container."""
    f, stop = job.folder / "result.json", threading.Event()
    link(job.owner / "id_rsa", f)

    def swap():
        n = 0
        while not stop.is_set():
            n += 1
            for make in (lambda p: p.write_text("mine"), lambda p: os.symlink(job.owner / "id_rsa", p)):
                tmp = job.folder / f"t{n}"
                try:
                    make(tmp)
                    os.replace(tmp, f)
                except OSError:
                    tmp.unlink(missing_ok=True)
    t = threading.Thread(target=swap)
    t.start()
    got, end = [], time.monotonic() + 2
    try:
        while time.monotonic() < end:
            try:
                r = outfiles.read(job.folder, "result.json", 1000)
                got.append(r and r[0])
            except outfiles.Unsafe:
                got.append("refused")
    finally:
        stop.set()
        t.join()
    assert len(got) > 50 and SECRET.encode() not in got and "refused" in got


def test_a_job_that_saves_by_renaming_is_no_problem(job):
    """That is how careful programs save. The file we have open may be gone from the folder a moment later."""
    f, stop, errors = job.folder / "result.json", threading.Event(), []
    f.write_bytes(b"0" * 100)

    def save():
        n = 0
        while not stop.is_set():
            n += 1
            tmp = job.folder / "tmp"
            tmp.write_bytes(str(n % 10).encode() * 100)
            try:
                os.replace(tmp, f)
            except PermissionError:                                                               # Windows, while we have it open
                pass
            time.sleep(0.001)
    t = threading.Thread(target=save)
    t.start()
    try:
        for _ in range(300):
            try:
                data = outfiles.read(job.folder, "result.json", 1000)[0]
                assert len(data) == 100 and len(set(data)) == 1
            except outfiles.Unsafe as e:
                errors.append(str(e))
    finally:
        stop.set()
        t.join()
    assert not errors


@posix
def test_the_owners_file_whose_second_name_was_just_taken_away(job, monkeypatch):
    """Opened while it had two names; when we look, the owner's own name is the only one left."""
    f, real = job.folder / "result.json", os.open
    os.link(job.owner / "id_rsa", f)

    def opened(path, *a, **kw):
        fd = real(path, *a, **kw)
        if path == "result.json" and f.stat().st_ino == (job.owner / "id_rsa").stat().st_ino:
            f.unlink()
            f.write_bytes(b"mine")
        return fd
    monkeypatch.setattr(outfiles.os, "open", opened)
    assert outfiles.read(job.folder, "result.json", 1000)[0] == b"mine"


# ---- writing and deleting --------------------------------------------------------------------------------------------------
def test_nothing_is_written_through_a_link(job):
    link(job.owner / "id_rsa", job.folder / "state.npz")
    with pytest.raises(OSError):
        outfiles.write_new(job.folder, "state.npz", b"evil")
    link(job.owner / "new file", job.folder / "other")
    with pytest.raises(OSError):
        outfiles.write_new(job.folder, "other", b"evil")
    assert (job.owner / "id_rsa").read_text() == SECRET and not (job.owner / "new file").exists()


def test_emptying_a_folder_deletes_only_what_is_in_it(job):
    link(job.owner, job.folder / "a", folder=True)
    link(job.owner / "id_rsa", job.folder / "b")
    (job.folder / "deep" / "er").mkdir(parents=True)
    if os.name == "nt":
        junction(job.owner, job.folder / "deep" / "j")
    outfiles.fresh_folder(job.folder)
    assert list(job.folder.iterdir()) == [] and (job.owner / "id_rsa").read_text() == SECRET
    link(job.owner, job.folder / "a", folder=True)
    assert agent.remove_workdir(job.folder.parent) and (job.owner / "id_rsa").read_text() == SECRET
    link(job.owner, job.folder.parent, folder=True)                                                # the folder itself is a link
    with pytest.raises(outfiles.Unsafe):
        outfiles.fresh_folder(job.folder.parent)
    assert (job.owner / "id_rsa").read_text() == SECRET


# ---- the result ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text", ["[1]", '"x"', "7", "null", "{", "", "\ufeff{}", "[" * 100_000, '{"a":' * 60 + "1" + "}" * 60])
def test_results_that_are_refused(job, text):
    (job.folder / "result.json").write_text(text, encoding="utf-8")
    with pytest.raises(outfiles.Unsafe):
        outfiles.result(job.folder)
    (job.folder / "result.json").write_bytes(b'{"a": "\xff"}')
    with pytest.raises(outfiles.Unsafe):
        outfiles.result(job.folder)


def test_brackets_in_text_are_only_text(job):
    good = {"a": "[" * 500 + '"\\', "b": [[1, {"c": "}"}]]}
    (job.folder / "result.json").write_text(json.dumps(good))
    assert outfiles.result(job.folder) == good


def test_a_log_without_end():
    said = []
    outfiles.log_lines(io.StringIO("hello\n" + "x" * 25_000 + "\nend\n"), said.append)
    assert said[0] == "hello" and said[-1] == "end" and max(map(len, said)) <= outfiles.MAX_LOG_LINE and "".join(said).count("x") == 25_000

    class Endless:
        n = 0

        def readline(self, most):
            self.n += 1
            return "y" * most if self.n < 2000 else ""
    said.clear()
    outfiles.log_lines(Endless(), said.append)
    assert sum(map(len, said)) < outfiles.MAX_LOG + 200 and said[-1].startswith("(the job prints more than")


# ---- a whole job -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("evil", ["result", "checkpoint", "big checkpoint", "none"])
def test_a_hostile_job_gets_nothing(tmp_path, monkeypatch, evil):
    (tmp_path / "id_rsa").write_text(SECRET)
    ran, sent = [], []

    class Container:
        returncode, stdout = 0, io.StringIO("working\n")

        def __init__(self, args, **kw):
            ran.append(args)
            ckpt, out = (Path(args[i + 1].rsplit(":", 1)[0]) for i, a in enumerate(args) if a == "-v")
            if evil == "result":
                link(tmp_path / "id_rsa", out / "result.json")
            else:
                (out / "result.json").write_text('{"ok": 1}')
            if evil == "checkpoint":
                link(tmp_path / "id_rsa", ckpt / "state.npz")
            elif evil != "result":
                (ckpt / "state.npz").write_bytes(b"w" * (50 if evil == "none" else 5000))

        def poll(self):
            return 0
    monkeypatch.setattr(runners.subprocess, "Popen", Container)
    monkeypatch.setattr(runners.subprocess, "run", lambda args, **kw: ran.append(args))
    monkeypatch.setattr(outfiles, "MAX_CHECKPOINT", 1000)
    ctx = types.SimpleNamespace(workdir=tmp_path / "jobs" / "7", job_id=7, worker_id=1, tag="t", log=lambda t: None, should_stop=lambda: False, download_checkpoint=lambda: None,
                                upload_checkpoint=sent.append, requirements={}, cpu_score=1.0)
    spec = {"image": runners.ALLOWED_IMAGES[0], "command": ["x"]}
    if evil == "none":
        assert runners.run_batch(spec, ctx)["ok"] == 1 and sent == [b"w" * 50]
        return
    with pytest.raises(runners.JobError, match="because of a file it wrote") as e:
        runners.run_batch(spec, ctx)
    assert SECRET not in str(e.value) and not any(SECRET.encode() in s for s in sent) and ran[-1][:3] == ["docker", "rm", "-f"]


# ---- the coordinator -------------------------------------------------------------------------------------------------------
CAPS = {"job_types": ["batch", "chat", "echo"], "models": ["m:1"], "images": ["i"], "cpu_cores": 8, "ram_gb": 16}


@pytest.mark.parametrize("os_,new,theirs,ok", [("linux", None, True, False), ("darwin", None, True, False), ("linux", 1, True, True), ("windows", None, True, True),
                                               ("linux", None, False, True)])
def test_an_old_linux_or_mac_worker_gets_no_code_of_others(os_, new, theirs, ok):
    w = {"id": 1, "owner_user_id": 5, "state": "online", "trusted": 1, "caps": {**CAPS, "os": os_, **({"safe_job_files": new} if new else {})}}
    job = {"id": 1, "type": "batch", "user_id": 6 if theirs else 5, "requirements": {"image": "i"}, "may_use_volunteers": True}
    assert scheduler.feasible(job, w)[0] is ok
    assert scheduler.feasible({**job, "user_id": 5, "verifies_job_id": 3}, w)[0] is (ok and (theirs or bool(new)))   # the host's account, a stranger's code
    assert scheduler.feasible({**job, "type": "chat", "requirements": {"model": "m:1"}}, w)[0]


@pytest.fixture
def server(tmp_path):
    with TestClient(create_app(tmp_path, sweep=False), raise_server_exceptions=False) as c:
        h = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        wh = {"Authorization": "Bearer " + c.post("/workers/register", json={"name": "pc", "caps": CAPS}, headers=h).json()["token"]}
        job = c.post("/jobs", json={"type": "echo", "spec": {"message": "x"}}, headers=h).json()["id"]
        assert c.post("/worker/lease", params={"wait": 0}, headers=wh).status_code == 200
        yield types.SimpleNamespace(c=c, h=h, wh=wh, job=f"/worker/jobs/{job}", id=job, dir=tmp_path)


def test_the_server_has_its_own_limits(server, monkeypatch):
    monkeypatch.setattr(bodylimit, "CHECKPOINT", 1000)
    monkeypatch.setattr(bodylimit, "OTHER", 5000)
    c, wh, job = server.c, server.wh, server.job
    assert c.put(f"{job}/checkpoint", content=b"x" * 1000, headers=wh).status_code == 200
    assert c.put(f"{job}/checkpoint", content=b"x" * 1001, headers=wh).status_code == 413
    assert c.put(f"{job}/checkpoint", content=(b"x" * 400 for _ in range(4)), headers=wh).status_code == 413            # without a length
    assert c.post(f"{job}/log", json={"text": "x" * 6000}, headers=wh).status_code == 413
    assert c.post(f"{job}/complete", json={"result": {"x": "y" * 6000}}, headers=wh).status_code == 413
    assert c.post(f"{job}/complete", json={"result": {"x": 1}}, headers=wh).status_code == 200


def test_a_deep_result_and_a_full_log(server, monkeypatch):
    c, wh, job = server.c, server.wh, server.job
    for n in (100, 100_000):
        r = c.post(f"{job}/complete", content=b'{"result": {"a": ' + b"[" * n + b"]" * n + b"}}", headers={**wh, "Content-Type": "application/json"})
        assert 400 <= r.status_code < 500, (n, r.status_code)
    monkeypatch.setattr(storage_mod, "MAX_LOG", 1000)
    for _ in range(30):
        assert c.post(f"{job}/log", json={"text": "x" * 100}, headers=wh).status_code < 300
    log = c.get(f"/jobs/{server.id}", headers=server.h).json()["log"]
    assert len(log) < 1200 and log.count("this log is full") == 1
