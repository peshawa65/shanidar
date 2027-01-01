"""Other people's programs on a volunteer's graphics card: off until the owner says yes, and the PC itself sees to it."""
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from shanidar.cli import main, worker_cmd
from shanidar.coordinator import scheduler, waiting
from shanidar.coordinator.app import create_app
from shanidar.runner import sandbox
from shanidar.worker import agent, limits, runners, window
from shanidar.worker.limits import Limits

ROOT = Path(__file__).resolve().parents[1]
GPU = {"image": "shanidar/py-numpy:1", "command": ["x"], "gpu": True}
CAPS = {"job_types": ["echo", "batch"], "images": ["shanidar/py-numpy:1"], "gpu_name": "RTX", "vram_gb": 8, "cpu_cores": 8, "ram_gb": 16, "os": "windows", "docker_gpu": True}


def put(home, text):
    (home / limits.FILE_NAME).write_text(text if isinstance(text, str) else json.dumps(text), encoding="utf-8")


def worker(home, trusted=False):
    w = object.__new__(agent.Worker)
    w.home, w.id, w.bench, w.trusted, w.use_gpu, w.job_types, w.lost_jobs, w.auto_reason = home, 7, {}, trusted, True, None, set(), None
    w.live_limits = limits.LiveLimits(home, every=0)
    return w


def context(home, owner=False, trusted=False, **spec):
    return agent.JobContext(worker(home, trusted), {"id": 5, "type": "batch", "attempts": 1, "owner_job": owner, "spec": {**GPU, **spec}})


# ---- the setting -----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text,on", [(None, False), ({}, False), ({"gpu_for_programs": True}, True), ({"gpu_for_programs": False}, False), ({"gpu_for_programs": "yes"}, False),
                                     ({"gpu_for_programs": 1}, False), ({"gpu_for_program": True}, False), ("{broken", False), ("[]", False),
                                     ({"gpu_for_programs": True, "max_cpus": "many"}, True)])
@pytest.mark.parametrize("before", [False, True])
def test_only_a_yes_that_can_be_read_counts(tmp_path, text, on, before):
    if before:
        limits.remember(tmp_path, Limits(gpu_for_programs=True))                                        # it was on, and then the file broke
    if text is not None:
        put(tmp_path, text)
    assert limits.load(tmp_path)[0].gpu_for_programs is on


def test_a_new_limits_file_says_no(tmp_path):
    assert json.loads(limits.write_default(tmp_path, 8, 16).read_text())["gpu_for_programs"] is False


def test_the_commands(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(window, "_folder", lambda: None)
    put(tmp_path, {"max_cpus": 3, "hours": "22:00-07:00", "my note": "ä"})
    for said in ("", "n", "maybe"):
        assert worker_cmd.gpu_programs(tmp_path, True, ask=lambda q: said) == "Nothing was changed."
    asked = []
    out = worker_cmd.gpu_programs(tmp_path, True, ask=lambda q: asked.append(q) or "y")
    assert out.startswith("Allowed:") and "train their models" in asked[0] and "graphics driver" in asked[0] and "[y/N]" in asked[0]
    assert json.loads((tmp_path / limits.FILE_NAME).read_text(encoding="utf-8")) == {"max_cpus": 3, "hours": "22:00-07:00", "my note": "ä", "gpu_for_programs": True}
    main.main(["worker", "stop-gpu-programs", "--home", str(tmp_path)])
    assert "can't use this PC's graphics card any more" in capsys.readouterr().out and limits.load(tmp_path)[0].gpu_for_programs is False
    main.main(["worker", "allow-gpu-programs", "--yes", "--home", str(tmp_path)])
    assert limits.load(tmp_path)[0].gpu_for_programs is True
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    main.main(["worker", "stop-gpu-programs", "--home", str(tmp_path)])
    main.main(["worker", "allow-gpu-programs", "--home", str(tmp_path)])                               # a script without an answer: no
    assert limits.load(tmp_path)[0].gpu_for_programs is False
    put(tmp_path, "{broken")
    assert "Nothing was changed" in worker_cmd.gpu_programs(tmp_path, True, yes=True) and (tmp_path / limits.FILE_NAME).read_text() == "{broken"


# ---- the PC itself ----------------------------------------------------------------------------------------------------------------
class Docker(Exception):
    pass


@pytest.fixture
def docker(monkeypatch):
    """Nothing is started; what would have been is noted."""
    ran = []

    def popen(args, **k):
        ran.append(args)
        raise Docker
    monkeypatch.setattr(runners.subprocess, "Popen", popen)
    monkeypatch.setattr(runners.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="", stderr=""))
    monkeypatch.setattr(agent.JobContext, "download_checkpoint", lambda self: None)
    return ran


@pytest.mark.parametrize("setting,owner,trusted,gets", [({}, False, False, False), ({"gpu_for_programs": True}, False, False, True), ({}, True, False, False), ({"gpu_for_programs": True}, True, False, True), ({}, False, True, True),
                                                        ({"gpu_for_programs": True, "use_gpu": False}, False, False, False), ({"use_gpu": False}, True, False, False), ("{broken", False, False, False)])
def test_who_gets_the_card(tmp_path, docker, setting, owner, trusted, gets):
    put(tmp_path, setting)
    ctx = context(tmp_path, owner, trusted)
    with pytest.raises(Docker if gets else runners.Released):
        runners.run_batch(ctx_spec := GPU, ctx)
    assert (["--gpus" in a for a in docker] == [True]) if gets else docker == []
    assert ctx_spec["gpu"] is True


def test_a_program_that_asks_for_no_card_never_gets_it(tmp_path, docker):
    put(tmp_path, {"gpu_for_programs": True})
    with pytest.raises(Docker):
        runners.run_batch({**GPU, "gpu": False}, context(tmp_path, gpu=False))
    assert "--gpus" not in docker[0] and "--gpus" not in runners.sandbox_args("n", GPU, Path("c"), Path("o"))       # the job's own word isn't enough


def test_it_is_handed_back_before_anything_starts(tmp_path):
    w = worker(tmp_path)
    assert "graphics card" in w.not_for_others({"type": "batch", "spec": GPU}) and w.not_for_others({"type": "batch", "spec": {**GPU, "gpu": False}}) is None
    put(tmp_path, {"gpu_for_programs": True})
    assert w.not_for_others({"type": "batch", "spec": GPU}) is None


def test_the_servers_word_that_it_is_the_owners_own_is_not_enough(tmp_path):
    """The whole way: a server that says "owner_job" gets the job back at once, and nothing of it has run."""
    sent = []

    def answer(r):
        sent.append((r.url.path, r.content))
        return httpx.Response(200, json={"id": 5, "type": "batch", "attempts": 1, "owner_job": True, "spec": GPU}) if r.url.path == "/worker/lease" else httpx.Response(200, json={})
    w = worker(tmp_path)
    w.http = httpx.Client(base_url="http://g", transport=httpx.MockTransport(answer))
    w.check_memory = lambda: None
    w.run_job = lambda job: pytest.fail("it ran")
    w.poll_once()
    assert sent[-1][0] == "/worker/jobs/5/release" and b"graphics card" in sent[-1][1]


def test_nothing_the_server_says_later_makes_a_pc_trusted(tmp_path, monkeypatch):
    lies = {"trusted": True, "approved": True, "jobs": [], "worker_id": 7, "token": "t", "user": "u", "id": 5, "type": "echo", "attempts": 1, "spec": {}, "owner_job": True, "gpu_for_programs": True}
    monkeypatch.setattr(agent.probe, "benchmark", lambda: {"cpu_score": 1, "measured_at": 9e12})
    monkeypatch.setattr(agent.probe, "capabilities", lambda *a: dict(CAPS))
    monkeypatch.setattr(agent.httpx.Client, "post", lambda self, url, **k: httpx.Response(200, json=lies, request=httpx.Request("POST", "http://g")))
    monkeypatch.setattr(agent.idle, "low_memory", lambda **k: None)
    w = agent.Worker("http://g", tmp_path / "w", "pc", None, None, None, False, join_code="A-B")
    for _ in range(2):
        w.heartbeat_once()
        w.poll_once()
        assert w.trusted is False and w.limits().gpu_for_programs is False and w.caps()["docker_gpu"] is False
        assert json.loads((tmp_path / "w" / "worker.json").read_text())["trusted"] is False
        w = agent.Worker("http://g", tmp_path / "w", None, None, None, None, False)                       # also after a restart


def test_taken_back_while_it_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(agent.Worker, "paused", False)
    put(tmp_path, {"gpu_for_programs": True})
    theirs, mine, trusted = context(tmp_path), context(tmp_path, owner=True), context(tmp_path, trusted=True)
    assert not theirs.should_stop() and not mine.should_stop()
    put(tmp_path, {"gpu_for_programs": False})
    assert theirs.should_stop() and mine.should_stop() and not trusted.should_stop() and not context(tmp_path, gpu=False).should_stop()


@pytest.mark.parametrize("trusted", [False, True])
def test_what_the_group_is_told(tmp_path, monkeypatch, trusted):
    monkeypatch.setattr(agent.probe, "capabilities", lambda *a: dict(CAPS))
    w = worker(tmp_path, trusted)
    caps = w.caps()
    assert caps["docker_gpu"] is trusted and caps["docker_gpu_own"] is True and caps["gpu_for_programs"] is False       # an older server reads only docker_gpu
    assert sandbox.backend_for(caps) == "cuda"                                                          # our own engine still uses the card
    put(tmp_path, {"gpu_for_programs": True})
    assert w.caps()["docker_gpu"] is True and w.caps()["gpu_for_programs"] is True
    put(tmp_path, {"gpu_for_programs": True, "use_gpu": False})
    caps = w.caps()
    assert (caps["docker_gpu"], caps["docker_gpu_own"], caps["gpu_for_programs"]) == (False, False, False)


# ---- the scheduler ----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("more,others", [({}, False), ({"docker_gpu": False, "docker_gpu_own": True, "gpu_for_programs": False}, False),      # {}: a worker from before the question
                                         ({"docker_gpu_own": True, "gpu_for_programs": True}, True), ({"docker_gpu_own": True, "gpu_for_programs": "yes"}, False)])
def test_who_is_sent_there(more, others):
    w = {"id": 1, "state": "online", "caps": {**CAPS, **more}, "trusted": False, "owner_user_id": 7}
    job = {"type": "batch", "user_id": 8, "requirements": {"needs_gpu": True, "image": "shanidar/py-numpy:1"}}
    assert scheduler.feasible(job, w)[0] is others
    assert scheduler.feasible({**job, "user_id": 7}, w)[0] is others and scheduler.feasible(job, {**w, "trusted": True})[0]      # the owner's own too
    assert scheduler.feasible({**job, "requirements": {"image": "shanidar/py-numpy:1"}}, w)[0]          # without the card: as before


def httpx_like(c, headers):
    return SimpleNamespace(request=lambda method, path, **k: c.request(method, path, headers=headers, **{a: b for a, b in k.items() if a != "timeout"}))


def test_the_person_is_told_why_it_waits(tmp_path, capsys):
    with TestClient(create_app(tmp_path, sweep=False)) as c:
        host = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        key = {n: {"Authorization": "Bearer " + c.post("/users", json={"name": n}, headers=host).json()["api_key"]} for n in ("sara", "karwan")}
        w = c.post("/workers/register", json={"name": "pc", "caps": CAPS}, headers=key["sara"]).json()
        wh = {"Authorization": f"Bearer {w['token']}"}
        c.post("/worker/heartbeat", json={}, headers=wh)
        job = c.post("/jobs", json={"type": "batch", "spec": {**GPU, "cpus": 1, "memory_mb": 256}}, headers=key["karwan"]).json()["id"]
        for got in (c.get(f"/jobs/{job}", headers=key["karwan"]).json(), c.get("/jobs", headers=key["karwan"]).json()[0]):
            assert got["state"] == "queued" and got["waiting_reason"] == waiting.NO_CARD and got["can_run_now"] is False
        assert c.post("/worker/lease", params={"wait": 0}, headers=wh).status_code == 204
        c.post("/worker/heartbeat", json={"caps": {**CAPS, "docker_gpu_own": True, "gpu_for_programs": True}}, headers=wh)
        assert c.get(f"/jobs/{job}", headers=key["karwan"]).json()["waiting_reason"] is None
        assert c.post("/worker/lease", params={"wait": 0}, headers=wh).json()["id"] == job
        c.post("/worker/heartbeat", json={"caps": {**CAPS, "docker_gpu": False, "docker_gpu_own": True, "gpu_for_programs": False}}, headers=wh)
        own = c.post("/jobs", json={"type": "batch", "spec": {**GPU, "cpus": 1, "memory_mb": 256}}, headers=key["sara"]).json()["id"]
        assert c.get(f"/jobs/{own}", headers=key["sara"]).json()["waiting_reason"] == waiting.OWN_CARD
        main.main(["jobs"], client=httpx_like(c, key["sara"]))
        assert "shanidar worker allow-gpu-programs" in capsys.readouterr().out
        plain = c.post("/jobs", json={"type": "batch", "spec": {**GPU, "gpu": False, "cpus": 1, "memory_mb": 256}}, headers=key["karwan"]).json()["id"]
        assert c.get(f"/jobs/{plain}", headers=key["karwan"]).json()["waiting_reason"] is None


def test_the_installers_ask_and_enter_means_no():
    for name, ask in (("install-worker.ps1", "if (Yes '  Allow it?')"), ("install-worker.sh", 'if yes_to "  Allow it?"')):
        text = (ROOT / "scripts" / name).read_text(encoding="utf-8")
        assert ask in text and text.count("allow-gpu-programs --yes") == 1 and "graphics driver" in text
