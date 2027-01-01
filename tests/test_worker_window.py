"""The worker's window: only one at a time, `worker status` says what is true at this moment, and everything is in plain words."""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from shanidar.cli import worker_cmd
from shanidar.worker import agent, window

FOLDER = window._folder
ROOT = Path(__file__).resolve().parents[1]
HOLD = "import sys, time; from shanidar.worker import window; print(window.Alone(sys.argv[1]).take(), flush=True); time.sleep(60)"


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "worker"
    h.mkdir()
    (h / "worker.json").write_text(json.dumps({"url": "https://g.example", "worker_id": 7, "token": "t", "user": "sara"}))
    monkeypatch.setattr(worker_cmd.idle, "low_memory", lambda **k: None)
    monkeypatch.setattr(window, "_folder", lambda: None)
    return h


def other_window(home):
    """Another program that holds this PC's worker, like a second window."""
    p = subprocess.Popen([sys.executable, "-c", HOLD, str(home)], stdout=subprocess.PIPE, text=True, cwd=ROOT)
    assert p.stdout.readline().strip() == "True"
    return p


def first(text: str) -> str:
    return next(ln for ln in text.splitlines() if ln.startswith("Sharing now"))


# ---- only one ----------------------------------------------------------------------------------------------------------------
def test_a_second_window_stops_with_a_sentence(home, monkeypatch):
    made = []
    monkeypatch.setattr(agent, "Worker", lambda *a, **k: made.append(a) or SimpleNamespace(run=lambda: None, stop=threading.Event()))
    p = other_window(home)
    try:
        with pytest.raises(SystemExit, match="already runs for this PC, in another window"):
            agent.main(["--url", "https://g.example", "--home", str(home)])
        assert not made and window.is_running(home)
        agent.main(["--url", "https://g.example", "--home", str(home.parent / "second")])                       # another worker folder is another worker
        assert len(made) == 1
    finally:
        for c in __import__("psutil").Process(p.pid).children(recursive=True):
            c.kill()
        p.kill()                                                                                              # however it ends
        p.wait(10)
    end = time.monotonic() + 5
    while window.is_running(home) and time.monotonic() < end:
        time.sleep(0.1)
    agent.main(["--url", "https://g.example", "--home", str(home)])
    assert len(made) == 2 and not window.is_running(home)                                                       # given back at a normal end


def test_looking_never_stops_a_start(home):
    a = window.Alone(home)
    assert a.take()
    a.free()
    looking, go = [], threading.Event()

    def look():
        while not go.is_set():
            looking.append(window.is_running(home))
    t = threading.Thread(target=look)
    t.start()
    try:
        for _ in range(20):
            assert a.take()
            a.free()
    finally:
        go.set()
        t.join()


def test_leaving_deletes_the_folder_while_it_runs(home):
    a = window.Alone(home)
    assert a.take()
    ok = SimpleNamespace(post=lambda *x, **k: SimpleNamespace(status_code=200))
    assert "was deleted" in worker_cmd.leave(home, yes=True, http=ok) and not home.exists()
    a.free()
    assert worker_cmd.status(home, docker=None) == worker_cmd.NOT_JOINED                                        # not "whole PC available to jobs"


# ---- now -----------------------------------------------------------------------------------------------------------------------
def test_status_when_it_does_not_run(home):
    window.note(home, {"connected": True, "job": 5, "for_owner": False, "owner": None, "low_memory": None})     # left over from the last time
    out = worker_cmd.status(home, docker=None)
    assert first(out) == "Sharing now: no, Shanidar isn't running for this PC. Start it: shanidar worker start"
    assert "Computer 7 in the group https://g.example, account sara  (a volunteer's PC)" in out


BASE = {"connected": True, "job": None, "for_owner": False, "owner": None, "low_memory": None}


@pytest.mark.parametrize("change,says", [
    ({}, "Sharing now: yes, waiting for work"), ({"job": 5}, "Sharing now: yes. It is working on job 5, for someone in the group"),
    ({"job": 5, "for_owner": True}, "Sharing now: yes. It is working on job 5, for you"), ({"connected": False}, "Sharing now: no, the group can't be reached. It keeps trying"),
    ({"owner": "owner active (3s since last input)"}, "Sharing now: no, because you need this PC (you are using it). Your own jobs run"),
    ({"low_memory": "low memory: 900 MB RAM free (needs 1500 MB)"}, "Sharing now: no AI jobs, low memory: 900 MB RAM free (needs 1500 MB)")])
def test_status_while_it_runs(home, change, says):
    a = window.Alone(home)
    assert a.take()
    assert window.note(home, {**BASE, **change})
    assert first(worker_cmd.status(home, docker=None)) == says
    (home / "paused").touch()
    out = worker_cmd.status(home, docker=None)
    assert first(out) == "Sharing now: no" and "paused by you (shanidar worker resume to continue)" in out
    (home / "paused").unlink()
    (home / "limits.json").write_text('{"only_my_jobs": true}')
    assert first(worker_cmd.status(home, docker=None)).startswith(("Sharing now: no, it works only for you", "Sharing now: no, the group"))
    (home / window.NOW).write_text("{broken")
    assert first(worker_cmd.status(home, docker=None)) == "Sharing now: no, it works only for you"
    a.free()


def test_commands_as_they_can_be_typed(home, monkeypatch, tmp_path):
    monkeypatch.setattr(window, "_folder", FOLDER)
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "Shanidar" / "venv"))
    monkeypatch.setattr(window.shutil, "which", lambda n: None)
    assert window.command("worker status") == "shanidar worker status" and window.start_command() == "shanidar worker start"
    (tmp_path / "Shanidar").mkdir()
    short, start = ("shanidar.cmd", "start-worker.cmd") if os.name == "nt" else ("shanidar", "start-worker.sh")
    for n in (short, start):
        (tmp_path / "Shanidar" / n).write_text("x")
    assert window.command("worker status") == (".\\" if os.name == "nt" else "./") + "shanidar worker status" and start in window.start_command()
    monkeypatch.setattr(window.shutil, "which", lambda n: "/usr/bin/shanidar")                                     # installed for every folder
    assert window.command("worker status") == "shanidar worker status"


# ---- what the window says ----------------------------------------------------------------------------------------------------
def worker(home, answer):
    w = object.__new__(agent.Worker)
    w.home, w.id, w.bench, w.lost_jobs, w.current_job, w.caps_unsent, w.low_memory_reason, w._caps_lock = home, 7, {}, set(), None, False, None, threading.Lock()
    w.http = w.hb_http = httpx.Client(base_url="http://g", transport=httpx.MockTransport(answer))
    return w


def test_a_job_in_plain_words(home, monkeypatch, capsys):
    seen = []
    w = worker(home, lambda r: httpx.Response(200, json={"credit": {"delta": 0.1, "kind": "earn"}}))
    monkeypatch.setitem(agent.RUNNERS, "echo", lambda spec, ctx: seen.append(json.loads((home / window.NOW).read_text())) or {})
    w.run_job({"id": 5, "type": "echo", "attempts": 1, "spec": {"message": "VERY PRIVATE"}, "owner_job": False})
    out = capsys.readouterr().out
    assert "Job 5: a test, for someone in the group…" in out and "Job 5 is done." in out
    assert not [x for x in ("credit", "attempt", "{", "PRIVATE") if x in out]
    assert seen[0]["job"] == 5 and json.loads((home / window.NOW).read_text())["job"] is None and "PRIVATE" not in (home / window.NOW).read_text()


def test_a_lost_connection_is_said_once(home, capsys):
    up = []

    def answer(r):
        if not up:
            raise httpx.ConnectError("x")
        return httpx.Response(200, json={"jobs": [], "approved": None})
    w = worker(home, answer)
    for _ in range(4):
        assert not w.heartbeat_once()
    assert json.loads((home / window.NOW).read_text())["connected"] is False
    up.append(1)
    for _ in range(3):
        assert w.heartbeat_once()
    out = capsys.readouterr().out
    assert out.count("can't be reached") == 1 and out.count("can be reached again") == 1 and json.loads((home / window.NOW).read_text())["connected"] is True


def test_a_mistyped_account_name_can_be_corrected(monkeypatch, capsys):
    tried = []

    def post(url, timeout, json):
        tried.append((json["name"], json["password"]))
        return httpx.Response(200, json={"api_key": "K"}) if json["name"] == "sara" else httpx.Response(401, json={})
    monkeypatch.setattr(agent.httpx, "post", post)
    names, asked = iter(["", "sara"]), []
    assert agent.sign_in("http://g", "sarra", ask=lambda q: "pass word 1", ask_name=lambda q: asked.append(q) or next(names)) == "K"
    assert [n for n, _ in tried] == ["sarra", "sarra", "sara"] and asked[0] == "Your account name [sarra] "           # Enter keeps it
