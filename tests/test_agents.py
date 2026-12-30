"""Autonomous agents: the loop with a fake model, durable resume after a restart, pause/cancel, limits, quota.

Every wait in this file has a deadline, and fake workers are daemon threads with a bounded number of tries,
so a broken agent loop fails a test instead of hanging the suite."""
import asyncio
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from shanidar import config
from shanidar.coordinator import gateway
from shanidar.coordinator.app import create_app

BATCH_CAPS = {"job_types": ["batch"], "images": ["shanidar/py-numpy:1"], "cpu_cores": 8, "ram_gb": 16}
CHAT_CAPS = {"job_types": ["chat"], "models": ["llama3.1:8b"], "vram_gb": 8, "ram_gb": 16, "gpu_name": "RTX"}
PRIMES = "p=[n for n in range(2,80) if all(n%d for d in range(2,n))][:20]\nprint(sum(p))"


def wait_for(fn, timeout=10.0, what="condition"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        v = fn()
        if v:
            return v
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def tool_call(name, args, i=0):
    return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"call_{name}_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


class FakeModel:
    """Scripted model: replies[i] is the response to the i-th call; 'hang' waits until the run is stopped."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    async def __call__(self, model, messages, tools, stop):
        self.calls.append({"model": model, "messages": messages, "tools": [t["function"]["name"] for t in tools or []]})
        reply = self.replies.pop(0) if self.replies else "hang"
        if reply == "hang":
            try:
                await asyncio.wait_for(stop.wait(), 15)
            except asyncio.TimeoutError:
                pass
            return None, "stopped"
        return reply, None


def make_app(tmp_path, fake=None):
    app = create_app(tmp_path, sweep=False)
    if fake is not None:
        app.state.agent_model = fake
    return app


def headers(tmp_path):
    return {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}


def fake_worker(c, admin, caps, result, log=None, tries=300):
    """A daemon worker that leases one job, optionally logs a line, and completes it with `result`."""
    w = c.post("/workers/register", json={"name": "pc", "caps": caps}, headers=admin).json()
    wh = {"Authorization": f"Bearer {w['token']}"}
    seen = {}

    def run():
        for _ in range(tries):
            r = c.post("/worker/lease", params={"wait": 0}, headers=wh)
            if r.status_code == 200:
                job = r.json()
                seen["job"] = job
                if log:
                    c.post(f"/worker/jobs/{job['id']}/log", json={"text": log}, headers=wh)
                c.post(f"/worker/jobs/{job['id']}/complete", json={"result": result}, headers=wh)
                return
            time.sleep(0.05)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return seen, t


def run_state(c, h, run_id, states=("succeeded", "failed", "cancelled"), timeout=10.0):
    return wait_for(lambda: (lambda r: r if r["state"] in states else None)(c.get(f"/agents/{run_id}", headers=h).json()),
                    timeout, f"run {run_id} to reach {states}")


def whose(c, h, seen) -> str:
    """"private" or "public". The PC that does the job isn't told."""
    return c.get(f"/jobs/{seen['job']['id']}", headers=h).json()["classification"]


def test_tool_call_then_result_then_finish(tmp_path):
    fake = FakeModel(tool_call("run_python", {"code": PRIMES}), tool_call("finish", {"answer": "The sum is 639."}))
    with TestClient(make_app(tmp_path, fake)) as c:
        h = headers(tmp_path)
        seen, t = fake_worker(c, h, BATCH_CAPS, {}, log="639")
        run = c.post("/agents", json={"goal": "Sum the first 20 primes", "model": "local/llama3.1:8b"}, headers=h).json()
        done = run_state(c, h, run["id"])
        t.join(5)
        kept = whose(c, h, seen)
    assert done["state"] == "succeeded" and done["answer"] == "The sum is 639."
    assert [s["kind"] for s in done["steps"]] == ["model", "tool", "model", "answer"]
    tool = done["steps"][1]
    assert tool["tool"] == "run_python" and tool["state"] == "done" and json.loads(tool["content"])["printed"] == "639"
    # a run without Files: its code may use volunteers, but only in a VM sandbox; it runs exactly the model's code
    assert kept == "public" and seen["job"]["requirements"]["isolation"] == "vm"
    assert seen["job"]["spec"]["isolation"] == "vm" and repr(PRIMES) in seen["job"]["spec"]["command"][2]
    # the second model call saw the tool result; tools offered were run_python + finish
    assert fake.calls[1]["messages"][-1]["role"] == "tool" and "639" in fake.calls[1]["messages"][-1]["content"]
    assert fake.calls[0]["tools"] == ["run_python", "finish"]
    assert done["steps_used"] == 2


def test_resume_after_restart_waits_for_the_same_job(tmp_path):
    # first life: the model asks for code; no worker yet, so the tool step is left 'running' with its job
    with TestClient(make_app(tmp_path, FakeModel(tool_call("run_python", {"code": PRIMES})))) as c:
        h = headers(tmp_path)
        run_id = c.post("/agents", json={"goal": "primes", "model": "local/llama3.1:8b"}, headers=h).json()["id"]
        step = wait_for(lambda: next((s for s in c.get(f"/agents/{run_id}", headers=h).json()["steps"]
                                      if s["kind"] == "tool" and s["job_id"]), None), what="tool job")
    # second life (same data dir): the run resumes by itself, waits for the SAME job, then finishes
    fake2 = FakeModel(tool_call("finish", {"answer": "639"}))
    with TestClient(make_app(tmp_path, fake2)) as c:
        h = headers(tmp_path)
        assert c.get(f"/agents/{run_id}", headers=h).json()["state"] == "running"
        seen, t = fake_worker(c, h, BATCH_CAPS, {}, log="639")
        done = run_state(c, h, run_id)
        t.join(5)
        batch_jobs = [j for j in c.get("/jobs", headers=h).json() if j["type"] == "batch"]
    assert done["state"] == "succeeded" and done["answer"] == "639"
    assert seen["job"]["id"] == step["job_id"] and len(batch_jobs) == 1  # no second sandbox job
    assert [s["kind"] for s in done["steps"]] == ["model", "tool", "model", "answer"]


def test_pause_resume_and_cancel(tmp_path):
    fake = FakeModel("hang", tool_call("finish", {"answer": "done"}))
    with TestClient(make_app(tmp_path, fake)) as c:
        h = headers(tmp_path)
        run_id = c.post("/agents", json={"goal": "wait", "model": "local/llama3.1:8b"}, headers=h).json()["id"]
        wait_for(lambda: fake.calls, what="first model call")
        assert c.post(f"/agents/{run_id}/pause", headers=h).json()["state"] == "paused"
        time.sleep(0.3)
        assert c.get(f"/agents/{run_id}", headers=h).json()["state"] == "paused"
        assert c.post(f"/agents/{run_id}/resume", headers=h).json()["state"] == "running"
        done = run_state(c, h, run_id)
        assert done["state"] == "succeeded" and done["steps_used"] == 1  # the aborted call didn't count
        assert c.post(f"/agents/{run_id}/pause", headers=h).status_code == 409

        fake.replies = ["hang"]
        run2 = c.post("/agents", json={"goal": "wait", "model": "local/llama3.1:8b"}, headers=h).json()["id"]
        wait_for(lambda: len(fake.calls) >= 3, what="second run's model call")
        assert c.post(f"/agents/{run2}/cancel", headers=h).json()["state"] == "cancelled"
        time.sleep(0.3)
        r = c.get(f"/agents/{run2}", headers=h).json()
        assert r["state"] == "cancelled" and r["steps"][-1]["kind"] == "note"
        assert c.post(f"/agents/{run2}/resume", headers=h).status_code == 409


def test_cancel_stops_the_sandbox_job(tmp_path):
    with TestClient(make_app(tmp_path, FakeModel(tool_call("run_python", {"code": "print(1)"})))) as c:
        h = headers(tmp_path)
        run_id = c.post("/agents", json={"goal": "test task", "model": "local/llama3.1:8b"}, headers=h).json()["id"]
        step = wait_for(lambda: next((s for s in c.get(f"/agents/{run_id}", headers=h).json()["steps"]
                                      if s["kind"] == "tool" and s["job_id"]), None), what="tool job")
        c.post(f"/agents/{run_id}/cancel", headers=h)
        job = c.get(f"/jobs/{step['job_id']}", headers=h).json()
    assert job["state"] == "cancelled"


def test_step_limit_and_unknown_tool(tmp_path):
    fake = FakeModel(*[tool_call("does_not_exist", {}, i) for i in range(5)])
    with TestClient(make_app(tmp_path, fake)) as c:
        h = headers(tmp_path)
        run = c.post("/agents", json={"goal": "test task", "model": "local/llama3.1:8b", "max_steps": 2}, headers=h).json()
        done = run_state(c, h, run["id"])
    assert done["state"] == "failed" and done["error"] == "step limit reached" and done["steps_used"] == 2
    assert "no tool called does_not_exist" in done["steps"][1]["content"]


def test_plain_answer_without_finish_is_accepted(tmp_path):
    fake = FakeModel({"choices": [{"message": {"role": "assistant", "content": "Paris."}}]})
    with TestClient(make_app(tmp_path, fake)) as c:
        h = headers(tmp_path)
        done = run_state(c, h, c.post("/agents", json={"goal": "Capital of France?", "model": "local/x"}, headers=h).json()["id"])
    assert done["state"] == "succeeded" and done["answer"] == "Paris."


def test_validation(tmp_path):
    with TestClient(make_app(tmp_path, FakeModel())) as c:
        h = headers(tmp_path)
        assert c.post("/agents", json={"goal": "test task", "model": "local/m", "tools": ["shell"]}, headers=h).status_code == 422
        assert c.post("/agents", json={"goal": "test task", "model": "local/m", "tools": ["plugin:nope"]}, headers=h).status_code == 404
        assert c.post("/agents", json={"goal": "test task", "model": "local/m", "max_steps": 500}, headers=h).status_code == 422
        tools = c.get("/agents/tools", headers=h).json()
        assert tools[0]["id"] == "run_python"
        assert c.get("/agents/999", headers=h).status_code == 404


def test_community_model_calls_count_against_the_free_quota(tmp_path, monkeypatch):
    """Real in-process gateway path (no fake model): each model call is a community chat job."""
    monkeypatch.setattr(config, "FREE_CHATS_PER_DAY", 1)
    app = make_app(tmp_path)
    with TestClient(app) as c:
        admin = headers(tmp_path)
        bob = {"Authorization": f"Bearer {c.post('/users', json={'name': 'bob'}, headers=admin).json()['api_key']}"}
        finish = {"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "finish", "arguments": {"answer": "hi"}}}]}, "prompt_eval_count": 5, "eval_count": 3}
        seen, t = fake_worker(c, admin, CHAT_CAPS, finish)
        run = c.post("/agents", json={"goal": "Say hi", "model": "community/llama3.1:8b"}, headers=bob).json()
        done = run_state(c, bob, run["id"])
        t.join(5)
        assert done["state"] == "succeeded" and done["answer"] == "hi"
        assert seen["job"]["spec"]["tools"][-1]["function"]["name"] == "finish"  # tools went through the gateway
        bob_id = c.get("/me", headers=bob).json()["id"]
        assert gateway.community_chats_today(app.state.db.conn, bob_id) == 1
        # the free limit is now used up: the next run fails with the gateway's quota message
        run2 = c.post("/agents", json={"goal": "Again", "model": "community/llama3.1:8b"}, headers=bob).json()
        done2 = run_state(c, bob, run2["id"])
    assert done2["state"] == "failed" and "free tier limit" in done2["error"]


def test_other_users_cannot_see_or_control_a_run(tmp_path):
    with TestClient(make_app(tmp_path, FakeModel("hang"))) as c:
        admin = headers(tmp_path)
        bob = {"Authorization": f"Bearer {c.post('/users', json={'name': 'bob'}, headers=admin).json()['api_key']}"}
        carol = {"Authorization": f"Bearer {c.post('/users', json={'name': 'carol'}, headers=admin).json()['api_key']}"}
        run_id = c.post("/agents", json={"goal": "test task", "model": "local/m"}, headers=bob).json()["id"]
        assert c.get(f"/agents/{run_id}", headers=carol).status_code == 404
        assert c.post(f"/agents/{run_id}/cancel", headers=carol).status_code == 404
        assert c.get("/agents", headers=carol).json() == []
        c.post(f"/agents/{run_id}/cancel", headers=bob)


def test_agent_code_wrapper_always_writes_a_result(tmp_path):
    """Run the wrapped code for real: printing only -> {} result; an exception -> error with traceback."""
    import subprocess
    import sys
    from shanidar.coordinator import agents, plugins
    out = tmp_path / "out"
    out.mkdir()
    for code, check in [("print(6*7)", lambda r, p: r == {} and "42" in p),
                        ("output({'x': 1})", lambda r, p: r == {"x": 1}),
                        ("1/0", lambda r, p: "ZeroDivisionError" in r["error"])]:
        script = (plugins.PRELUDE + agents.agent_code(code)).replace("/out/result.json", str(out / "result.json").replace("\\", "/"))
        (out / "result.json").unlink(missing_ok=True)
        p = subprocess.run([sys.executable, "-c", script, "null"], capture_output=True, text=True, timeout=30)
        assert p.returncode == 0, p.stderr
        assert check(json.loads((out / "result.json").read_text()), p.stdout), (code, p.stdout)


# ---------- big results are saved, and read on with read_result ----------

BIG = "".join(f"line {i:05d}\n" for i in range(1200))                       # 12 characters a line


def big_run(c, h, fake, tools=None, log=BIG, result=None):
    """A run whose first tool call printed a lot; the rest of the fake model's replies follow."""
    seen, t = fake_worker(c, h, BATCH_CAPS, result or {}, log=log)
    run = c.post("/agents", json={"goal": "look at it", "model": "local/x", **({"tools": tools} if tools else {})}, headers=h).json()
    done = run_state(c, h, run["id"])
    t.join(5)
    return done, seen


def shown(fake, call=-1):
    return fake.calls[call]["messages"][-1]["content"]


def test_a_big_result_is_saved_and_can_be_read_on(tmp_path):
    fake = FakeModel(tool_call("run_python", {"code": "x"}), tool_call("read_result", {"id": 1, "offset": 1496}, 1),
                     tool_call("read_result", {"id": 1, "offset": 12000}, 2), tool_call("read_result", {"id": 2}, 3),
                     tool_call("finish", {"answer": "ok"}))
    with TestClient(make_app(tmp_path, fake)) as c:
        h = headers(tmp_path)
        done, _ = big_run(c, h, fake)
        full = BIG.strip()
        first = fake.calls[1]["messages"][-1]["content"]
        assert full[:1495] in first and full[-494:] in first and "read_result with id 1 and offset 1496" in first and len(first) < 2500
        assert "read_result" not in fake.calls[0]["tools"] and fake.calls[1]["tools"] == ["run_python", "read_result", "finish"]
        second = fake.calls[2]["messages"][-1]["content"]
        body, last = second.split("\n", 1)[1].rsplit("\n[This is not the end", 1)
        assert f"offset {1496 + len(body)}]" in last
        assert full[1496:1496 + len(body)] == body and f"read on with offset {1496 + len(body)}" in second and 1000 < len(second) <= 4000
        assert "this is the end" in fake.calls[3]["messages"][-1]["content"]
        assert "no saved result 2. It has: 1" in fake.calls[4]["messages"][-1]["content"]
        saved = done["steps"][1]["data"]["saved"]
        assert (saved["n"], saved["chars"]) == (1, len(full))
        ws = {w["name"]: w["id"] for w in c.get("/files/workspaces", headers=h).json()}
        assert set(ws) == {"My files", "Agent results"} and saved["workspace_id"] == ws["Agent results"]
        [f] = c.get(f"/files/workspaces/{ws['Agent results']}/files", headers=h).json()
        assert f["name"] == saved["name"] and c.get(f"/files/{f['id']}/content", headers=h).text == full
        assert c.get("/files/usage", headers=h).json()["used_bytes"] == f["size"]           # it counts toward the storage


def test_an_error_with_a_lot_of_output_stays_an_error(tmp_path):
    fake = FakeModel(tool_call("run_python", {"code": "x"}), tool_call("finish", {"answer": "ok"}))
    with TestClient(make_app(tmp_path, fake)) as c:
        done, _ = big_run(c, headers(tmp_path), fake, result={"error": "Traceback: boom"})
    step = done["steps"][1]
    seen = json.loads(shown(fake))
    assert step["state"] == "failed" and seen["error"] == "Traceback: boom" and "read_result with id 1" in seen["note"]
    assert seen["printed"].endswith("line 01199") and step["data"]["saved"]["chars"] == len(BIG.strip())


def test_a_full_storage_cuts_the_result_and_says_so(tmp_path, monkeypatch):
    from shanidar.coordinator import files
    monkeypatch.setattr(files, "QUOTA_MB", 0.001)
    fake = FakeModel(tool_call("run_python", {"code": "x"}), tool_call("finish", {"answer": "ok"}))
    with TestClient(make_app(tmp_path, fake)) as c:
        done, _ = big_run(c, headers(tmp_path), fake)
    assert "only part of this result" in shown(fake) and "not enough space" in shown(fake) and len(shown(fake)) <= 4000
    assert "line 01199" in shown(fake) and "saved" not in done["steps"][1]["data"] and "not enough space" in done["steps"][1]["data"]["not_saved"]
    assert "read_result" not in fake.calls[1]["tools"] and done["state"] == "succeeded"


@pytest.mark.parametrize("what", ["deleted", "changed", "its number is another file's now", "another run's", "another person's"])
def test_read_result_never_opens_another_file(tmp_path, what):
    from shanidar.coordinator import agents, files
    fake = FakeModel(tool_call("run_python", {"code": "x"}), tool_call("finish", {"answer": "ok"}))
    with TestClient(make_app(tmp_path, fake)) as c:
        h = headers(tmp_path)
        done, _ = big_run(c, h, fake)
        conn, root = c.app.state.db.conn, c.app.state.storage.root
        run, saved = agents._run(conn, done["id"]), done["steps"][1]["data"]["saved"]
        assert "line 00000" in agents.read_result(conn, root, run, {"id": 1})
        url = f"/files/workspaces/{saved['workspace_id']}/upload"
        if what == "another run's":
            assert "no saved result 1" in agents.read_result(conn, root, {**run, "id": run["id"] + 1}, {"id": 1})
            return
        if what == "another person's":
            bob = c.post("/users", json={"name": "bob"}, headers=h).json()["id"]
            conn.execute("UPDATE files SET user_id = ? WHERE id = ?", (bob, saved["file_id"]))
        elif what == "changed":
            assert c.post(url, params={"name": saved["name"], "conflict": "replace"}, content=b"SECRET", headers=h).json()["id"] == saved["file_id"]
        else:
            assert c.delete(f"/files/{saved['file_id']}", headers=h).status_code == 200
            if what.startswith("its number"):
                assert c.post(url, params={"name": "diary.txt"}, content=b"SECRET", headers=h).json()["id"] == saved["file_id"]
        out = agents.read_result(conn, root, run, {"id": 1})
        assert "is gone" in json.loads(out)["error"] and "SECRET" not in out
        for odd in ({}, {"id": "x"}, {"id": None}, {"id": -1}, {"id": 1, "offset": "a"}, {"id": f"1 OR 1=1"}):
            assert "error" in json.loads(agents.read_result(conn, root, run, odd))
        if what != "another person's":                                      # deleting the run leaves the user's own file alone
            assert c.delete(f"/agents/{run['id']}", headers=h).json()["deleted_files"] == 0
            if what != "deleted":
                assert files.get_file(conn, saved["file_id"], {"id": run["user_id"]})


def test_saved_results_keep_the_runs_own_privacy_rule(tmp_path):
    """The run that made them goes on as before. Another run that is given the workspace is private, like with any files."""
    from shanidar.coordinator import agents
    fake = FakeModel(tool_call("run_python", {"code": "x"}), tool_call("run_python", {"code": "y"}, 1), tool_call("finish", {"answer": "ok"}))
    with TestClient(make_app(tmp_path, fake)) as c:
        h = headers(tmp_path)
        _, t = fake_worker(c, h, BATCH_CAPS, {}, log=BIG)
        run = c.post("/agents", json={"goal": "look at it", "model": "local/x"}, headers=h).json()
        t.join(10)
        seen, t = fake_worker(c, h, BATCH_CAPS, {}, log="1")
        done = run_state(c, h, run["id"])
        t.join(5)
        assert whose(c, h, seen) == "public" and not agents.run_is_private(agents._run(c.app.state.db.conn, run["id"]))
        ws = done["steps"][1]["data"]["saved"]["workspace_id"]
        fake.replies = [tool_call("run_python", {"code": "z"}), tool_call("finish", {"answer": "ok"})]
        done, seen = big_run(c, h, fake, tools=["run_python", f"workspace:{ws}"], log="1")
        assert done["state"] == "succeeded" and whose(c, h, seen) == "private"
        assert agents.run_is_private(agents._run(c.app.state.db.conn, done["id"]))


def test_deleting_a_run(tmp_path):
    fake = FakeModel(tool_call("run_python", {"code": "x"}), tool_call("finish", {"answer": "ok"}))
    with TestClient(make_app(tmp_path, fake)) as c:
        h = headers(tmp_path)
        bob = {"Authorization": f"Bearer {c.post('/users', json={'name': 'bob'}, headers=h).json()['api_key']}"}
        done, _ = big_run(c, h, fake)
        url, conn = f"/agents/{done['id']}", c.app.state.db.conn
        assert c.delete(url, headers=bob).status_code == 404
        assert c.delete(url, headers=h).json() == {"id": done["id"], "deleted": True, "deleted_files": 1, "cleared_jobs": 1,
                                                       "jobs_cleared_when_they_end": 0}
        assert c.get(url, headers=h).status_code == 404 and c.delete(url, headers=h).status_code == 404
        for table in ("agent_steps", "agent_results", "files"):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
        assert not [p for p in (tmp_path / "files").rglob("*") if p.is_file()]
        fake.replies = [tool_call("finish", {"answer": "ok"})]                       # copies on people's PCs go by number
        assert c.post("/agents", json={"goal": "next", "model": "local/x"}, headers=h).json()["id"] == done["id"] + 1
        run_state(c, h, done["id"] + 1)
        fake.replies = ["hang"]
        theirs = c.post("/agents", json={"goal": "wait", "model": "local/x"}, headers=bob).json()["id"]
        assert c.delete(f"/agents/{theirs}", headers=h).status_code == 404                   # not the host's to delete either
        r = c.delete(f"/agents/{theirs}", headers=bob)
        assert r.status_code == 409 and "cancel it first" in r.json()["detail"]
        c.post(f"/agents/{theirs}/pause", headers=bob)
        assert c.delete(f"/agents/{theirs}", headers=bob).status_code == 409
        c.post(f"/agents/{theirs}/cancel", headers=bob)
        assert c.delete(f"/agents/{theirs}", headers=bob).json()["deleted"] is True
        assert conn.execute("SELECT COUNT(*) FROM agent_steps WHERE run_id = ?", (theirs,)).fetchone()[0] == 0


def test_deleting_a_run_clears_what_was_in_its_jobs_and_nothing_else(tmp_path):
    """Real model calls through the gateway, code, and a check of the volunteer's result by a second computer."""
    from shanidar.coordinator import agents
    secret = "the secret plan"
    with TestClient(make_app(tmp_path)) as c:
        h, conn, st = headers(tmp_path), c.app.state.db.conn, c.app.state.storage
        w = c.post("/workers/register", json={"name": "pc", "caps": {**BATCH_CAPS, **CHAT_CAPS, "job_types": ["chat", "batch"]}}, headers=h).json()
        wh = {"Authorization": f"Bearer {w['token']}"}

        def work(result, log=None):
            job = wait_for(lambda: (lambda r: r.json() if r.status_code == 200 else None)(c.post("/worker/lease", params={"wait": 0}, headers=wh)))
            if log:
                c.post(f"/worker/jobs/{job['id']}/log", json={"text": log}, headers=wh)
            assert c.post(f"/worker/jobs/{job['id']}/complete", json={"result": result}, headers=wh).status_code == 200
            return job["id"]
        call = lambda name, args: {"message": {"content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]},  # noqa: E731
                                   "eval_count": 7, "prompt_eval_count": 11}
        c.post("/jobs", json={"type": "echo", "spec": {"message": secret}}, headers=h)
        other = conn.execute("SELECT id FROM jobs").fetchone()["id"]
        conn.execute("UPDATE jobs SET state = 'succeeded' WHERE id = ?", (other,))                  # not the run's: must stay as it is
        st.save_result(other, {"text": secret})
        run = c.post("/agents", json={"goal": f"Work on {secret}", "model": "local/llama3.1:8b"}, headers=h).json()
        mine = [work(call("run_python", {"code": f"print({secret!r})"})), work({"printed": secret}, log=secret), work(call("finish", {"answer": secret}))]
        assert run_state(c, h, run["id"])["state"] == "succeeded"
        assert [r["job_id"] for r in conn.execute("SELECT job_id FROM agent_jobs ORDER BY job_id")] == mine
        copy = conn.execute("INSERT INTO jobs(user_id, type, spec, max_attempts, created_at, queued_at, verifies_job_id, state) "
                            "VALUES (1, 'batch', ?, 1, 1, 1, ?, 'queued')", (json.dumps({"command": [secret]}), mine[1])).lastrowid
        before = {r["id"]: tuple(r) for r in conn.execute("SELECT id, type, state, worker_id, created_at, finished_at FROM jobs")}
        usage = [tuple(r) for r in conn.execute("SELECT * FROM usage")]
        r = c.delete(f"/agents/{run['id']}", headers=h).json()
        assert (r["cleared_jobs"], r["jobs_cleared_when_they_end"]) == (2, 1) and "older_calls_kept" not in r
        conn.execute("UPDATE jobs SET state = 'failed', error = ? WHERE id = ?", (secret, copy))
        assert agents.clear_jobs(conn, st) == 1 and agents.clear_jobs(conn, st) == 0
        for j in [*mine, copy]:
            view = c.get(f"/jobs/{j}", headers=h).json()
            assert secret not in json.dumps(view) and view["result"] is None and view["log"] == "" and view["spec"]["cleared"]
            assert not list((tmp_path / "jobs" / str(j)).glob("*"))
        assert c.get(f"/jobs/{mine[0]}", headers=h).json()["spec"]["model"] == "llama3.1:8b"
        assert {k: v for k, v in before.items() if k != copy} == {r["id"]: tuple(r) for r in conn.execute(
            "SELECT id, type, state, worker_id, created_at, finished_at FROM jobs") if r["id"] != copy}
        assert usage and usage == [tuple(r) for r in conn.execute("SELECT * FROM usage")]
        untouched = c.get(f"/jobs/{other}", headers=h).json()
        assert untouched["spec"]["message"] == secret and untouched["result"] == {"text": secret}
        assert c.get("/history/chats", headers=h).json()["chats"] == []                              # no empty chats for people's own copies
        assert c.get("/agents", headers=h).json() == []
