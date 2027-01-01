"""What a new volunteer meets first. Each of these went wrong in the pilot rehearsal (2026-12-22)."""
import json
import os
import re
import subprocess
import sys
import threading
import types
from pathlib import Path

import httpx
import psutil
import pytest
from fastapi.testclient import TestClient

from shanidar.coordinator import scheduler
from shanidar.coordinator.app import create_app
from shanidar.runner import engine
from shanidar.worker import agent, idle, limits, runners
from tests.test_runner import FAKE, install

ROOT = Path(__file__).resolve().parents[1]
PS1 = (ROOT / "scripts/install-worker.ps1").read_text(encoding="utf-8")
SH = (ROOT / "scripts/install-worker.sh").read_text(encoding="utf-8")
CAPS = {"job_types": ["chat", "batch"], "models": ["gemma3:4b"], "ram_gb": 16, "cpu_cores": 8, "isolation": "vm",
        "isolation_ai": "os-sandbox", "ai_sandbox": {"kind": "os-sandbox", "models": ["gemma3:4b"], "gpu": True}}


# ---- the installers -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [PS1, SH])
def test_installers_can_be_run_again_and_tell_the_truth(text):
    assert re.search(r"uv venv .*--clear", text)                    # a failed first try must not block the next one
    assert "--refresh-package shanidar" in text                     # never an old cached copy of the group's code
    assert "Ollama" not in text                                     # others' questions never go to it; it isn't needed
    # the system's own sandbox is tested first; Docker's download is only offered when that one can't be used
    assert text.index("sandbox status --json") < text.index("os_sandbox.ok") < text.index("sandbox pull")
    assert text.index("graphics driver") < text.index("allow-gpu-programs --yes")        # the risk is said before the question
    assert "--account" in text


def test_windows_installer_survives_any_user_name():
    PS1.encode("ascii")                                             # PowerShell 5.1 reads it in the PC's old encoding
    start = PS1[PS1.index("# 4. Start script"):PS1.index("# 5.")]
    assert "%~dp0" in start and "%USERPROFILE%" in start            # no typed-out paths with non-English letters
    assert "Path(r'" not in PS1                                     # nor paths pasted into Python code


# ---- the PC belongs to the account made on the web page ----------------------------------------------------------------

@pytest.fixture
def env(tmp_path):
    app = create_app(tmp_path, sweep=False)
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        yield c, app, admin


def test_joining_with_the_web_account(env, monkeypatch, capsys):
    c, _, admin = env
    c.post("/auth/signup", json={"name": "sara", "password": "correct horse 1"})
    monkeypatch.setattr(httpx, "post", lambda url, timeout, json: c.post(url.removeprefix("http://group"), json=json))
    asked = iter(["nope", "wrong password", "correct horse 1"])     # too short (422), wrong (401), right
    key = agent.sign_in("http://group/", "sara", ask=lambda _: next(asked))
    assert capsys.readouterr().out.count("Wrong name or password") == 2
    code = c.post("/admin/join-codes", json={}, headers=admin).json()["code"]
    out = c.post("/workers/join", json={"code": code, "name": "saras-pc", "caps": CAPS},
                 headers={"Authorization": f"Bearer {key}"}).json()
    assert out["user"] == "sara" and "api_key" not in out           # her account, not a second one
    with pytest.raises(SystemExit, match="Could not sign in as 'sara'"):
        agent.sign_in("http://group", "sara", ask=lambda _: "still wrong")


# ---- using your own PC while it shares ----------------------------------------------------------------------------------

def test_a_pc_in_use_runs_only_its_owners_jobs(env):
    c, app, admin = env
    keys = {n: {"Authorization": "Bearer " + c.post("/users", json={"name": n}, headers=admin).json()["api_key"]}
            for n in ("sara", "karwan")}
    w = c.post("/workers/register", json={"name": "pc", "caps": CAPS}, headers=keys["sara"]).json()
    wh = {"Authorization": f"Bearer {w['token']}"}

    def ask(who, model):
        return c.post("/v1/chat/completions", headers=keys[who], json={
            "model": model, "stream": True, "messages": [{"role": "user", "content": "hi"}]}).status_code
    assert c.post("/worker/heartbeat", json={"in_use": True}, headers=wh).json()["state"] == "in_use"
    assert ask("karwan", "community/gemma3:4b") == 404                # told at once, not left waiting
    ids = [m["id"] for m in c.get("/v1/models", headers=keys["sara"]).json()["data"]]
    assert "local/gemma3:4b" in ids                                   # she still sees her own model
    job = {"type": "chat", "spec": {"model": "gemma3:4b", "messages": [{"role": "user", "content": "hi"}]}}
    theirs = c.post("/jobs", json=job, headers=keys["karwan"]).json()["id"]
    hers = c.post("/jobs", json=job, headers=keys["sara"]).json()["id"]
    got = c.post("/worker/lease", params={"wait": 0, "in_use": True}, headers=wh).json()
    assert got["id"] == hers != theirs and got["owner_job"] is True
    c.post(f"/worker/jobs/{hers}/release", json={"error": "test"}, headers=wh)
    c.post("/worker/heartbeat", json={"in_use": False}, headers=wh)
    assert app.state.db.conn.execute("SELECT state FROM workers WHERE id = ?", (w["worker_id"],)).fetchone()[0] == "online"


def test_in_use_blocks_every_kind_of_job_from_others():
    w = {"id": 1, "owner_user_id": 10, "state": "in_use", "caps": {"job_types": ["echo", "chat", "batch"]}}
    for t in ("echo", "chat", "batch"):                               # stricter than low_memory, which still takes echo
        assert scheduler.feasible({"type": t, "user_id": 99}, w) == (
            False, "its owner is using this PC (only the owner's jobs)")
        assert scheduler.feasible({"type": t, "user_id": 10}, w)[0]


def _worker(tmp_path, reason):
    w = object.__new__(agent.Worker)
    w.home, w.auto_reason, w.low_memory_reason, w.lost_jobs, w.id = tmp_path, reason, None, set(), 1
    w.live_limits, w.stop, w.current_job, w.bench = limits.LiveLimits(tmp_path, every=0), threading.Event(), None, None
    return w


def test_the_owners_long_job_is_not_stopped_when_they_touch_the_keyboard(tmp_path):
    w = _worker(tmp_path, "owner active (1s since last input)")
    assert not w.paused                                               # it keeps asking for work: the owner's own
    mine = agent.JobContext(w, {"id": 1, "attempts": 1, "owner_job": True})
    theirs = agent.JobContext(w, {"id": 2, "attempts": 1, "owner_job": False})
    assert not mine.should_stop() and theirs.should_stop()
    agent.paused_flag(tmp_path).touch()
    assert w.paused and mine.should_stop()                            # `worker pause` still means everything


def test_a_strangers_job_that_arrives_as_the_owner_returns_is_handed_back(tmp_path, monkeypatch):
    w = _worker(tmp_path, None)
    monkeypatch.setattr(idle, "low_memory", lambda **kw: None)
    ran, posts = [], []

    class Http:
        def post(self, url, **kw):
            posts.append((url, kw))
            if url == "/worker/lease":
                w.auto_reason = "owner active"                        # they sat down during the long poll
                return httpx.Response(200, json=job, request=httpx.Request("POST", "http://x"))
            return httpx.Response(200, request=httpx.Request("POST", "http://x"))
    w.http = Http()
    monkeypatch.setattr(w, "run_job", ran.append)
    job = {"id": 5, "type": "batch", "owner_job": False}
    w.poll_once()
    assert not ran and posts[-1][0] == "/worker/jobs/5/release"
    job, w.auto_reason = {"id": 6, "type": "batch", "owner_job": True}, None
    w.poll_once()
    assert [j["id"] for j in ran] == [6]


def test_share_while_in_use_is_the_owners_choice(tmp_path, monkeypatch):
    monkeypatch.setattr(idle, "owner_busy", lambda running_job: "owner active")
    for on, expected in ((False, "owner active"), (True, None)):
        w = _worker(tmp_path, "start")
        (tmp_path / "limits.json").write_text(json.dumps({"share_while_in_use": on}))
        w.live_limits = limits.LiveLimits(tmp_path, every=0)
        monkeypatch.setattr(w.stop, "wait", lambda s, w=w: w.stop.set())
        w.watch_owner()
        assert w.auto_reason == expected
    (tmp_path / "limits.json").write_text('{"share_while_in_use": "yes"}')
    assert limits.load(tmp_path)[1] == ["share_while_in_use must be true or false (the last good value stays in use)"]


# ---- limits.json also binds the AI engine -------------------------------------------------------------------------------

def test_use_gpu_false_keeps_ai_questions_off_the_graphics_card(monkeypatch, tmp_path):
    monkeypatch.setenv("SHANIDAR_LLAMA_SERVER", str(FAKE))
    monkeypatch.setattr(engine, "gpu_free_mb", lambda b: 8000)
    install("gemma3:4b")
    e = engine.Engine(backend="vulkan", idle_s=0)
    args = []
    real = e._spawn
    monkeypatch.setattr(e, "_spawn", lambda a, *rest: args.append(a) or real(a, *rest))
    try:
        e.ensure("gemma3:4b")
        assert e.status()["backend"] == "vulkan"
        e.set_limits(use_gpu=False, max_cpus=2)                       # the owner edits limits.json
        assert not e.status()["running"]                              # so what was on the GPU leaves it
        e.ensure("gemma3:4b")
        assert e.status()["backend"] == "cpu" and "use_gpu: false" in e.status()["note"]
        assert args[-1][args[-1].index("-ngl") + 1] == "0" and args[-1][args[-1].index("-t") + 1] == "2"
        e.set_limits(use_gpu=False, max_cpus=2)
        assert e.status()["running"]                                  # unchanged limits don't reload the model
    finally:
        e.stop()


@pytest.mark.parametrize("sandboxed", [True, False])
def test_the_worker_passes_the_limits_to_the_engine(monkeypatch, sandboxed):
    from shanidar.runner.ossandbox import engine as os_engine
    seen = []
    monkeypatch.setattr(engine.Engine, "set_limits", lambda self, g, c: seen.append((type(self), g, c)))
    ctx = types.SimpleNamespace(needs_vm_here=sandboxed, caps=CAPS, limits=limits.Limits(use_gpu=False, max_cpus=3))
    runners.model_engine(ctx)
    assert seen == [(os_engine.OsSandboxEngine if sandboxed else engine.Engine, False, 3)]


@pytest.mark.skipif(os.name != "nt", reason="on Linux/macOS a closed terminal ends the engine itself (SIGHUP)")
def test_closing_the_worker_window_ends_the_owners_model_too(monkeypatch, tmp_path):
    """The worker is killed, not asked to stop: that is what closing its window does."""
    code = """import os, sys
from pathlib import Path
from shanidar.runner import engine
e = engine.Engine(idle_s=0)
p, _ = e._spawn([sys.executable, "-c", "import time; time.sleep(60)"], Path(sys.executable), 1, [])
print(p.pid, flush=True)
import time; time.sleep(60)"""
    parent = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, cwd=ROOT)
    child = psutil.Process(int(parent.stdout.readline()))
    assert child.is_running()
    child.parent().kill()                    # the worker's own Python (a venv's python.exe is only a launcher)
    assert not psutil.wait_procs([child], timeout=10)[1]
    parent.kill()


# ---- plain words ------------------------------------------------------------------------------------------------------

def test_status_and_leave_say_what_is_true(tmp_path, monkeypatch):
    from shanidar.cli import worker_cmd
    from shanidar.runner import store
    home = tmp_path / "w"
    home.mkdir()
    assert "State:" not in worker_cmd.status(home, docker=None)       # not joined: it isn't "active"
    (home / "worker.json").write_text(json.dumps({"url": "http://c", "worker_id": 1, "token": "t", "user": "sara"}))
    assert "while you use this PC, only your own jobs run" in worker_cmd.status(home, docker=None)
    big = store.HOME / "models" / "m" / "m.gguf"
    big.parent.mkdir(parents=True)
    with open(big, "wb") as f:
        f.truncate(60 * 2**20)
    ok = types.SimpleNamespace(post=lambda *a, **k: types.SimpleNamespace(status_code=200))
    msg = worker_cmd.leave(home, yes=True, http=ok)
    assert "Still on this PC: your AI models" in msg and big.exists()


def test_invites_come_as_links(env, monkeypatch, capsys):
    from shanidar.cli import main as cli
    c, _, admin = env
    monkeypatch.setattr(httpx, "Client", lambda **kw: c)
    monkeypatch.setenv("SHANIDAR_API_KEY", admin["Authorization"].split()[1])
    c.headers.update(admin)
    cli.main(["--url", "https://group.example", "admin", "invite", "--count", "2", "--pilot", "Club"])
    out = capsys.readouterr().out
    assert len(re.findall(r"https://group\.example/\?invite=[A-Z0-9-]{14}", out)) == 2 and "only open on this PC" not in out


def test_an_emoji_in_an_answer_never_crashes_the_program():
    """Output that goes to a file or another program on Windows uses an old encoding."""
    code = "from shanidar.cli import main as m; m.main(['list']); print('\\U0001f642 done')"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, cwd=ROOT,
                       env={**os.environ, "PYTHONIOENCODING": "cp1252", "SHANIDAR_RUNNER_HOME": str(ROOT / "does-not-exist")})
    assert r.returncode == 0 and b"? done" in r.stdout, r.stderr.decode()


def test_sandbox_check_downloads_nothing(monkeypatch, capsys):
    """`docker run` fetches a missing image by itself: up to 2.5 GB that nobody asked for."""
    from shanidar.cli import main as cli
    from shanidar.runner import ossandbox, sandbox
    from shanidar.worker import probe
    ran = []
    monkeypatch.setattr(probe, "docker_info", lambda: {"isolation": "vm", "docker_gpu": False, "isolation_detail": "x"})
    monkeypatch.setattr(ossandbox, "selftest", lambda: {"ok": True, "checks": {}})
    monkeypatch.setattr(sandbox, "_docker", lambda *a, **k: ran.append(a) or subprocess.CompletedProcess(a, 1, "", "no such image"))
    cli.main(["sandbox", "check"])
    assert "not downloaded, so not checked" in capsys.readouterr().out and all(a[:2] == ("image", "inspect") for a in ran)
    with pytest.raises(sandbox.SandboxError):
        sandbox.egress_blocked("img", [])
    assert ran[-1][:4] == ("run", "--rm", "--pull", "never")


def test_worker_join_and_start_from_the_command_line(tmp_path, monkeypatch):
    from shanidar.cli import main as cli
    from shanidar.cli import worker_cmd
    seen = []
    monkeypatch.setattr(agent, "main", seen.append)
    home = tmp_path / "w"
    with pytest.raises(SystemExit, match="hasn't joined"):
        cli.main(["worker", "start", "--home", str(home)])
    with pytest.raises(SystemExit, match="join code is needed"):
        cli.main(["--url", "https://g.example", "worker", "join", "--home", str(home)])
    cli.main(["--url", "https://g.example", "worker", "join", "--home", str(home), "--code", "A-B-C", "--account", "sara"])
    assert seen[0] == ["--url", "https://g.example", "--home", str(home), "--join", "A-B-C", "--register-only", "--account", "sara"]
    assert limits.load(home)[0].max_ram_gb                              # limits first, so even the first message respects them
    (home / "worker.json").write_text(json.dumps({"url": "https://g.example", "token": "t", "worker_id": 1}))
    cli.main(["worker", "start", "--home", str(home)])
    assert seen[1] == ["--url", "https://g.example", "--home", str(home), "--auto-pause"]
    with pytest.raises(SystemExit, match="already joined"):
        worker_cmd.agent_args("join", home, "https://g.example", "A-B-C", None, None)
