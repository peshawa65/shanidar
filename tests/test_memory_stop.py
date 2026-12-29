"""A PC runs out of memory while a model works: the model is closed, the job handed back and counted, and everybody learns what they may.
Only made-up numbers for free memory: nothing here fills this PC."""
import json
import threading
import time
import types

import httpx
import pytest
from test_hand_back import env, hand_back, lease, say  # noqa: F401  (env is a fixture)

from shanidar.coordinator import waiting
from shanidar.runner import engine as eng
from shanidar.worker import agent, idle, memguard, runners
from shanidar.worker.limits import Limits

MODEL = "gemma3:4b"
ASK = {"messages": [{"role": "user", "content": "hi"}]}


def stop(c, wh, job, why="low memory: 300 MB free, Quentin's game is running"):
    r = c.post(f"/worker/jobs/{job['id']}/release", json={"error": why, "code": "out_of_memory", "memory_stop": True}, headers=wh)
    assert r.status_code == 200


# ---- the coordinator -------------------------------------------------------------------------------------------------------
def test_after_three_stops_the_job_fails_with_a_clear_code(env):
    c, wh, asker = env.c, env.pc(env.admin), env.user("asker")
    job = c.post("/chat", json={**ASK, "model": MODEL}, headers=asker).json()
    for n in (1, 2):
        stop(c, wh, lease(c, wh))
        d = c.get(f"/jobs/{job['id']}", headers=asker).json()
        assert (d["state"], d["memory_stops"], d["waiting_reason"], d["can_run_now"], d["on_your_pc"], d["attempts"]) == ("queued", n, "out_of_memory", False, False, 0)
        assert d["error_code"] is None and d["has_checkpoint"] is False
    stop(c, wh, lease(c, wh))                                                      # the only PC may try again, but not for ever
    d = c.get(f"/jobs/{job['id']}", headers=asker).json()
    assert (d["state"], d["error_code"], d["memory_stops"], d["waiting_reason"], d["can_run_now"]) == ("failed", "out_of_memory", 3, None, None)
    assert d["error"] == waiting.TOO_MUCH_MEMORY and "Quentin" not in json.dumps(d)
    assert [e["kind"] for e in d["events"]].count("out_of_memory") == 3
    assert lease(c, wh, tries=1) is None
    assert "Quentin" in json.dumps(c.get(f"/jobs/{job['id']}", headers=env.admin).json())      # the host may know


def test_the_pc_steps_aside_and_keeps_its_good_name(env):
    c, small, big = env.c, env.pc(env.admin), env.pc(env.admin)
    job = c.post("/chat", json={**ASK, "model": MODEL}, headers=env.admin).json()
    stop(c, small, lease(c, small))
    assert c.get(f"/jobs/{job['id']}", headers=env.admin).json()["can_run_now"] is True
    assert lease(c, small, tries=1) is None                                        # the other one can do it
    assert lease(c, big)["id"] == job["id"]
    d = c.get(f"/jobs/{job['id']}", headers=env.admin).json()
    assert d["waiting_reason"] is None and d["can_run_now"] is None and d["memory_stops"] == 1
    assert all(w["reliability"] == 1 for w in c.get("/workers", headers=env.admin).json())


def test_a_busy_pc_counts_as_one_that_can(env):
    c, a, b = env.c, env.pc(env.admin), env.pc(env.admin)
    first = c.post("/chat", json={**ASK, "model": MODEL}, headers=env.admin).json()
    assert lease(c, b)["id"] == first["id"]
    second = c.post("/chat", json={**ASK, "model": MODEL}, headers=env.admin).json()
    stop(c, a, lease(c, a))
    assert c.get(f"/jobs/{second['id']}", headers=env.admin).json()["can_run_now"] is True


def test_handed_back_before_it_started_is_not_a_stop(env):
    c, wh = env.c, env.pc(env.admin)
    job = c.post("/chat", json={**ASK, "model": MODEL}, headers=env.admin).json()
    for _ in range(5):
        hand_back(c, wh, lease(c, wh))
    d = c.get("/jobs", headers=env.admin).json()[0]
    assert (d["id"], d["state"], d["memory_stops"], d["waiting_reason"]) == (job["id"], "queued", 0, "out_of_memory")


def test_the_owners_own_jobs_are_counted_too_and_only_they_see_their_pc(env):
    c, me, other = env.c, env.user("me"), env.user("other")
    wh = env.pc(me)
    job = c.post("/jobs", json={"type": "chat", "spec": {**ASK, "model": MODEL}, "requirements": {"model": MODEL}}, headers=me).json()
    for _ in range(3):
        stop(c, wh, lease(c, wh))
    d = c.get(f"/jobs/{job['id']}", headers=me).json()
    assert d["state"] == "failed" and d["on_your_pc"] is True
    mine, theirs = (c.get("/workers", headers=h).json()[0] for h in (me, other))
    assert mine["memory_stops_24h"] == 3 and mine["last_memory_stop_model"] == MODEL and time.time() - mine["last_memory_stop_at"] < 60
    assert not [k for k in theirs if "memory_stop" in k]


def test_a_sweep_says_it_for_each_piece(env):
    c, wh = env.c, env.pc(env.admin)
    base = {"image": "shanidar/py-numpy:1", "command": ["python"], "cpus": 1, "memory_mb": 256}
    g = c.post("/groups", json={"name": "g", "base": base, "grid": {"--a": [1, 2]}}, headers=env.admin)
    assert g.status_code == 200, g.text
    hand_back(c, wh, lease(c, wh), "the PC's owner is using it")
    kids = c.get(f"/groups/{g.json()['id']}", headers=env.admin).json()["children"]
    assert sorted(str(k["waiting_reason"]) for k in kids) == ["None", "owner_needs_pc"]
    assert all({"error_code", "memory_stops", "on_your_pc", "can_run_now"} <= set(k) for k in kids)


# ---- the chat stream -------------------------------------------------------------------------------------------------------
def chat(env, wh, script, page=True):
    """Starts a chat and a worker that follows `script`; returns the parsed chunks."""
    c = env.c
    t = threading.Thread(target=script, daemon=True)
    t.start()
    r = c.post("/v1/chat/completions", json={"model": f"community/{MODEL}", "stream": True, **ASK}, headers={**env.admin, **({"X-Shanidar-Status": "1"} if page else {})})
    t.join(10)
    return [json.loads(x[6:]) for x in r.text.split("\n\n") if x.startswith("data: {")]


def done(c, wh, j, text):
    c.post(f"/worker/jobs/{j['id']}/complete", json={"result": {"message": {"role": "assistant", "content": text}, "eval_count": 2}}, headers=wh)


def test_the_page_is_told_why_and_gets_the_new_answer_from_its_beginning(env):
    c, wh = env.c, env.pc(env.admin)

    def work():
        j = lease(c, wh)
        say(c, wh, j, "Old half ")
        time.sleep(0.4)
        stop(c, wh, j)
        time.sleep(0.4)
        j = lease(c, wh)
        say(c, wh, j, "New ")
        time.sleep(0.4)
        done(c, wh, j, "New answer")
    chunks = chat(env, wh, work)
    status = [x["shanidar_status"] for x in chunks if "shanidar_status" in x]
    assert status == [{"waiting_reason": "out_of_memory", "can_run_now": False, "on_your_pc": True, "restarted": True},
                      {"waiting_reason": None, "can_run_now": None, "on_your_pc": True, "restarted": True}]
    last = max(i for i, x in enumerate(chunks) if "shanidar_status" in x)
    text = "".join(ch["delta"].get("content") or "" for x in chunks[last:] for ch in x["choices"])
    assert text == "New answer" and not any("error" in x for x in chunks)


def test_a_quick_hand_over_is_told_too(env):
    c, a, b = env.c, env.pc(env.admin), env.pc(env.admin)

    def work():
        j = lease(c, a)
        say(c, a, j, "Old half ")
        time.sleep(0.4)
        stop(c, a, j)
        say(c, b, j2 := lease(c, b), "New answer")
        time.sleep(0.4)
        done(c, b, j2, "New answer")
    chunks = chat(env, a, work)
    at = [i for i, x in enumerate(chunks) if "shanidar_status" in x]
    assert at and chunks[at[-1]]["shanidar_status"]["restarted"] is True and chunks[at[-1]]["shanidar_status"]["waiting_reason"] is None
    assert "".join(ch["delta"].get("content") or "" for x in chunks[at[-1]:] for ch in x["choices"]) == "New answer"


@pytest.mark.parametrize("page", [True, False])
def test_the_final_error(env, page):
    c, wh = env.c, env.pc(env.admin)
    chunks = chat(env, wh, lambda: [stop(c, wh, lease(c, wh)) for _ in range(3)], page)
    e = chunks[-1]["error"]
    assert e["message"] == waiting.TOO_MUCH_MEMORY
    assert {k: e.get(k) for k in ("code", "memory_stops", "on_your_pc")} == ({"code": "out_of_memory", "memory_stops": 3, "on_your_pc": True} if page else
                                                                             {"code": None, "memory_stops": None, "on_your_pc": None})
    assert page or (set(e) == {"message", "type"} and not any("shanidar_status" in x for x in chunks))      # other programs get what they always got


# ---- agents ----------------------------------------------------------------------------------------------------------------
def test_an_agent_pauses_and_can_go_on(env):
    c, wh = env.c, env.pc(env.admin)
    run = c.post("/agents", json={"goal": "say hello", "model": f"community/{MODEL}", "tools": []}, headers=env.admin).json()
    stop(c, wh, lease(c, wh))
    time.sleep(0.1)
    for r in (c.get(f"/agents/{run['id']}", headers=env.admin).json(), c.get("/agents", headers=env.admin).json()[0]):
        assert (r["state"], r["waiting_reason"], r["can_run_now"], r["on_your_pc"], r["error_code"]) == ("running", "out_of_memory", False, True, None)
    for _ in range(2):
        stop(c, wh, lease(c, wh))

    def until(state):
        for _ in range(100):
            r = c.get(f"/agents/{run['id']}", headers=env.admin).json()
            if r["state"] == state:
                return r
            time.sleep(0.05)
        raise AssertionError(r)
    r = until("paused")
    assert (r["error_code"], r["memory_stops"], r["waiting_reason"], r["steps_used"], r["error"]) == ("out_of_memory", 3, None, 0, None)
    r = c.post(f"/agents/{run['id']}/resume", headers=env.admin).json()
    assert (r["state"], r["error_code"], r["memory_stops"]) == ("running", None, 0)
    done(c, wh, lease(c, wh), "hello")
    assert until("succeeded")["answer"] == "hello"


# ---- the worker ------------------------------------------------------------------------------------------------------------
def test_the_guard_needs_three_checks_in_a_row():
    g = memguard.Guard(16_000)
    assert [g.must_stop(n) for n in (600, 600, 900, 600, 600, 600)] == [False, False, False, False, False, True]
    assert memguard.Guard(4_000).stop_mb == 400                                    # a small PC lives closer to the edge


def test_the_pc_rests_until_clearly_more_is_free_for_a_minute():
    g = memguard.Guard(16_000)
    assert g.resting(0, 100, 1500) is None
    g.stopped(100, 1500, 5000)
    assert "5500 MB" in g.resting(110, 5200, 1500)                                 # 5000 MB weren't enough before
    assert g.resting(120, 6000, 1500) and g.resting(170, 6000, 1500) and g.resting(175, 5000, 1500)     # a dip starts the minute again
    assert g.resting(180, 6000, 1500) and g.resting(239, 6000, 1500)
    assert g.resting(240, 6000, 1500) is None and g.resting(241, 100, 1500) is None
    g.stopped(1000, 1500, 15_000)                                                  # something else took the memory: not barred for ever
    assert "11700 MB" in g.resting(1010, 9000, 1500)
    assert g.resting(1000 + memguard.GIVE_UP_S, 9000, 1500) and g.resting(1061 + memguard.GIVE_UP_S, 9000, 1500) is None


class Http:
    def __init__(self):
        self.sent = []

    def post(self, path, json=None, **kw):
        self.sent.append((path, json))
        return httpx.Response(200, json={"credit": 0}, request=httpx.Request("POST", "http://c" + path))


@pytest.fixture
def worker(tmp_path, monkeypatch):
    w = object.__new__(agent.Worker)
    w.home, w.stop, w.current_job, w.lost_jobs, w.id = tmp_path, threading.Event(), None, set(), 3
    w.auto_reason, w.low_memory_reason, w.trusted, w.bench, w.latest_caps, w.http = None, None, False, {}, {}, Http()
    w.guard, w.running, w.memory_stops = memguard.Guard(16_000), None, set()
    w.free = 6000
    monkeypatch.setattr(idle, "free_ram_mb", lambda: w.free)
    monkeypatch.setattr(agent.Worker, "limits", lambda self: Limits())
    return w


JOB = {"id": 7, "type": "chat", "attempts": 1, "spec": {"model": MODEL, **ASK}}


def test_the_worker_closes_the_model_hands_back_and_rests(worker, monkeypatch, capsys):
    gone = threading.Event()
    monkeypatch.setattr(agent, "close_model", lambda ctx: gone.set())

    def model(spec, ctx):
        worker.free = 300
        for i in range(3):
            assert not gone.is_set()
            worker.guard_memory()
        assert gone.is_set() and ctx.should_stop()
        raise httpx.RemoteProtocolError("server disconnected")                     # what a request sees when its server is ended
    monkeypatch.setitem(agent.RUNNERS, "chat", model)
    worker.run_job(JOB)
    path, body = worker.http.sent[-1]
    assert path.endswith("/7/release") and body["memory_stop"] is True and body["code"] == "out_of_memory"
    assert "closed and its job handed back" in capsys.readouterr().out
    worker.free = 6100
    assert worker.check_memory()                                                   # 6000 MB weren't enough, so 6100 aren't clearly more
    assert worker.memory_stops == set() and worker.running is None and worker.current_job is None


def test_a_model_that_finds_no_memory_while_loading_is_the_same(worker, monkeypatch):
    monkeypatch.setattr(agent, "close_model", lambda ctx: None)

    def model(spec, ctx):
        raise runners.Released("this PC ran out of memory while loading", memory=True)
    monkeypatch.setitem(agent.RUNNERS, "chat", model)
    worker.run_job(JOB)
    assert worker.http.sent[-1][1]["memory_stop"] is True and worker.guard.enough_mb


@pytest.mark.parametrize("kind,error,path", [("chat", RuntimeError("x"), "fail"), ("chat", runners.Released("chat stopped"), "release"), ("echo", RuntimeError("x"), "fail")])
def test_other_ends_stay_as_they_were(worker, monkeypatch, kind, error, path):
    def model(spec, ctx):
        worker.free = 100
        worker.guard_memory()
        raise error
    monkeypatch.setitem(agent.RUNNERS, kind, model)
    worker.run_job({**JOB, "type": kind})
    assert worker.http.sent[-1][0].endswith("/" + path) and "memory_stop" not in worker.http.sent[-1][1] and worker.guard.enough_mb is None


@pytest.mark.parametrize("loaded,unloads", [([], True), ([MODEL], False), (None, False)])
def test_in_ollama_only_a_model_this_job_loaded_is_unloaded(monkeypatch, loaded, unloads):
    sent = []

    def get(url, **kw):
        if loaded is None:
            raise httpx.ConnectError("no answer")                                  # can't be found out: then it counts as the owner's
        return httpx.Response(200, json={"models": [{"name": m} for m in loaded]})
    monkeypatch.setattr(runners.httpx, "get", get)
    monkeypatch.setattr(runners.httpx, "post", lambda url, json, **kw: sent.append(json))
    ended = []
    monkeypatch.setattr(eng, "_ENGINE", types.SimpleNamespace(end_now=lambda: ended.append(1)))
    ctx = types.SimpleNamespace()
    runners.note_ollama(ctx, MODEL)
    runners.close_model(ctx)
    assert sent == ([{"model": MODEL, "keep_alive": 0}] if unloads else [])


# ---- the engine ------------------------------------------------------------------------------------------------------------
class Dead:
    def __init__(self):
        self.ended = 0

    def poll(self):
        return 1

    def terminate(self):
        self.ended += 1


@pytest.mark.parametrize("free,said,ended,memory", [(400, "cudaMalloc failed: out of memory", False, True), (9000, "got exception: bad allocation", False, True),
                                                    (9000, "", True, True), (9000, "vulkan: failed to allocate device memory", False, False)])
def test_low_memory_is_never_remembered_as_a_broken_graphics_card(monkeypatch, tmp_path, free, said, ended, memory):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    monkeypatch.setattr(eng, "gguf_metadata", lambda f: {})
    monkeypatch.setattr(eng, "free_ram_mb", lambda: free)
    monkeypatch.setattr(eng.store, "HOME", tmp_path)
    monkeypatch.setattr(eng.store, "installed", lambda n: {"name": "m", "caps": [], "files": [{"path": "m.gguf", "role": "model"}]})
    monkeypatch.setattr(eng.store, "is_pinned", lambda m: True)
    monkeypatch.setattr(eng.store, "model_path", lambda n: tmp_path)
    monkeypatch.setattr(eng.store, "server_binary", lambda b: tmp_path / "x")
    e, starts = eng.Engine(backend="cuda", idle_s=0), []
    monkeypatch.setattr(e, "gpu_devices", lambda b, download=True: ["CUDA0"])

    def spawn(args, *a):
        starts.append(args[args.index("-ngl") + 1])
        e.errors.append(said)
        if ended:
            e.end_now()
        return Dead(), "http://127.0.0.1:1"
    monkeypatch.setattr(e, "_spawn", spawn)
    with pytest.raises(eng.OutOfMemory if memory else eng.EngineError):
        e.ensure("m")
    assert bool(eng.gpu_failures(e.FAILURES)) is not memory and starts == (["999"] if memory else ["999", "0"])


def test_a_model_can_be_ended_while_it_is_loading():
    e, p = eng.Engine(backend="cpu", idle_s=0), Dead()
    e.proc = p
    with e.lock:                                                                   # held by the thread that loads
        t = threading.Thread(target=e.end_now)
        t.start()
        t.join(2)
        assert not t.is_alive() and p.ended == 1


def test_the_sandbox_is_ended_without_closing_its_handles():
    from shanidar.runner.ossandbox.engine import _Proc
    did = []
    p = _Proc(types.SimpleNamespace(terminate=lambda: did.append("end"), close=lambda: did.append("close"), poll=lambda: 1), None)
    p.end()
    p.end()
    assert did == ["end", "end"]
    p.terminate()
    assert did[-1] == "close"


def test_a_pc_with_little_memory_still_recognises_a_broken_graphics_card(monkeypatch):
    import types

    import psutil

    from shanidar.runner import engine
    for total_mb, want in ((4096, 512), (8192, 1000), (16384, 1000)):
        monkeypatch.setattr(psutil, "virtual_memory", lambda t=total_mb: types.SimpleNamespace(total=t * 2**20, available=0))
        assert engine.low_ram_mb() == want
