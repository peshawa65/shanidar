"""Nothing about a job is kept on the PC that ran it: no job folder, checkpoint or output afterwards, and no job
content (programs, prompts, outputs) in the worker's own output/log. Only ids, timings and errors."""
import subprocess as sp
import threading

import httpx
import pytest

from shanidar.worker import agent, runners

SECRET = "PATIENT-RECORD-7781"   # stands in for anything private a job carries


class FakeHttp:
    """The coordinator, as the worker sees it. Records what it was sent (that's where content belongs)."""

    def __init__(self):
        self.sent = []

    def post(self, path, json=None, params=None, timeout=None, **kw):
        self.sent.append((path, json))
        return httpx.Response(200, json={"credit": 0}, request=httpx.Request("POST", "http://c" + path))

    def put(self, path, content=None, headers=None, timeout=None):
        self.sent.append((path, content))
        return httpx.Response(200, json={}, request=httpx.Request("PUT", "http://c" + path))

    def get(self, path, timeout=None):
        return httpx.Response(200, content=f"checkpoint with {SECRET}".encode(), request=httpx.Request("GET", "http://c" + path))


def make_worker(home):
    w = object.__new__(agent.Worker)
    w.home, w.stop, w.current_job, w.lost_jobs = home, threading.Event(), None, set()
    w.auto_reason, w.low_memory_reason, w.trusted, w.bench, w.id = None, None, False, {}, 3
    w.latest_caps, w.http = {"isolation": "vm"}, FakeHttp()
    return w


def fake_docker(monkeypatch, fail=False):
    """`docker run` that behaves like the sandboxed job: prints, writes a checkpoint and a result."""
    monkeypatch.setattr(runners, "ALLOWED_IMAGES", ["img"])
    monkeypatch.setattr(runners.subprocess, "run", lambda *a, **kw: sp.CompletedProcess(a, 0, "", ""))

    class Proc:
        def __init__(self, args, **kw):
            mounts = [args[i + 1] for i, a in enumerate(args) if a == "-v"]
            ckpt, out = (m.rsplit(":", 1)[0] for m in mounts)
            from pathlib import Path
            (Path(ckpt) / "state.npz").write_text(f"weights for {SECRET}")
            if not fail:
                (Path(out) / "result.json").write_text(f'{{"answer": "{SECRET}"}}')
            self.stdout = iter([f"processing {SECRET}\n", "done\n"])
            self.returncode = 1 if fail else 0

        def poll(self):
            return self.returncode

    monkeypatch.setattr(runners.subprocess, "Popen", Proc)


def traces(home):
    return [str(p) for p in home.rglob("*") if p.is_file() and SECRET in p.read_text(errors="ignore")]


@pytest.mark.parametrize("fail", [False, True])
def test_batch_job_leaves_nothing_on_the_pc(tmp_path, monkeypatch, capsys, fail):
    home = tmp_path / "worker-home"
    home.mkdir()
    (home / "worker.json").write_text('{"worker_id": 3}')       # the worker's own settings stay
    fake_docker(monkeypatch, fail)
    w = make_worker(home)
    w.run_job({"id": 41, "type": "batch", "attempts": 1, "requirements": {}, "owner_job": False,
               "spec": {"image": "img", "command": [f"python -c 'print(\"{SECRET}\")'"], "cpus": 1}})
    printed = capsys.readouterr()
    assert SECRET not in printed.out + printed.err                 # not in the worker's own output / log
    assert "Job 41" in printed.out                                 # ids and outcomes are still shown
    assert not (home / "jobs" / "41").exists() and traces(home) == []
    assert (home / "worker.json").exists()
    sent = " ".join(str(x) for x in w.http.sent)
    assert SECRET in sent                                          # the content went to the coordinator instead
    assert ("/worker/jobs/41/fail" in sent) == fail


def test_chat_job_leaves_nothing_on_the_pc(tmp_path, monkeypatch, capsys):
    import json

    class Stream:
        status_code = 200

        def __enter__(self): return self

        def __exit__(self, *a): return False

        def iter_lines(self):
            return iter([json.dumps({"message": {"content": f"the answer is {SECRET}"}}),
                         json.dumps({"message": {"content": ""}, "done": True, "eval_count": 5})])

    monkeypatch.setattr(runners, "open_stream", lambda *a, **kw: Stream())
    home = tmp_path / "h"
    home.mkdir()
    w = make_worker(home)
    # the owner's own chat (someone else's would go to the sandboxed engine: see test_sandbox.py)
    w.run_job({"id": 42, "type": "chat", "attempts": 1, "requirements": {}, "owner_job": True,
               "spec": {"model": "m", "messages": [{"role": "user", "content": f"tell me about {SECRET}"}]}})
    printed = capsys.readouterr()
    assert SECRET not in printed.out + printed.err and traces(home) == []
    assert not (home / "jobs" / "42").exists()
    assert any(SECRET in str(x) for x in w.http.sent)              # the answer went to the coordinator


def test_leftovers_from_a_crash_are_removed_at_startup(tmp_path, monkeypatch):
    home = tmp_path / "h"
    (home / "jobs" / "7" / "out").mkdir(parents=True)
    (home / "jobs" / "7" / "out" / "result.json").write_text(SECRET)
    monkeypatch.setattr(agent.subprocess, "run", lambda *a, **kw: sp.CompletedProcess(a, 0, "", ""))
    w = make_worker(home)
    w.cleanup_orphans()
    assert traces(home) == [] and not (home / "jobs" / "7").exists()


def test_remove_workdir_retries_then_reports(tmp_path, monkeypatch, capsys):
    d = tmp_path / "busy"
    d.mkdir()
    calls = []
    monkeypatch.setattr(agent.shutil, "rmtree", lambda *a, **kw: calls.append(a))
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    assert agent.remove_workdir(d, tries=3) is False and len(calls) == 3
    assert "retried when the worker next starts" in capsys.readouterr().out
