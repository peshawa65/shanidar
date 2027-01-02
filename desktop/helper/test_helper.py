"""python -m pytest desktop/helper   (not part of the main suite; no internet, model or window needed)"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import helper  # noqa: E402


@pytest.mark.parametrize("typed, address", [
    ("lab.example.org", "https://lab.example.org"), (" https://Lab.example.org/ ", "https://lab.example.org"),
    ("http://10.0.0.5:8000/#chat", "http://10.0.0.5:8000"), ("https://lab.example.org:443", "https://lab.example.org"),
    ("http://[::1]:8000", "http://[::1]:8000")])
def test_addresses_people_type(typed, address):
    assert helper.group_url(typed) == (address, None)


@pytest.mark.parametrize("typed", ["", "ftp://x", "file:///c:/x", "javascript:alert(1)", "https://user:pw@x.org", "http://x:99999", "a b"])
def test_bad_addresses(typed):
    url, problem = helper.group_url(typed)
    assert url is None and problem


class App:
    """What the Rust side does: one process, one line per command."""

    def __init__(self, home, env=None):
        path = os.pathsep.join([str(Path(helper.__file__).parents[2]), os.environ.get("PYTHONPATH", "")])
        self.p = subprocess.Popen([sys.executable, str(HERE / "helper.py"), str(home)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, env={**os.environ, "PYTHONPATH": path, **(env or {})})

    def call(self, cmd, **args):
        self.p.stdin.write(json.dumps({"id": 7, "cmd": cmd, "args": args}).encode() + b"\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def leave(self):
        self.p.stdin.close()
        return self.p.wait(10)


def get(url, key=None):
    r = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    return urllib.request.urlopen(r, timeout=10)


def test_this_pc_from_start_to_finish(tmp_path):
    other = tmp_path / "somebody-elses-gateway"
    app = App(tmp_path / "app", {"SHANIDAR_DATA": str(other), "SHANIDAR_URL": "http://127.0.0.1:8000"})
    try:
        r = app.call("start_local")["ok"]
        assert r["url"].startswith("http://127.0.0.1:") and not r["url"].endswith(":8000") and r["can_chat"] is False
        assert app.call("start_local")["ok"]["url"] == r["url"]             # a second time changes nothing
        page = get(r["url"])
        assert "connect-src 'self'" in page.headers["Content-Security-Policy"]
        assert json.load(get(r["url"] + "/me", r["key"]))["is_admin"]
        assert json.load(get(r["url"] + "/chats/info", r["key"]))["place"] == "this_pc"
        assert json.load(get(r["url"] + "/training", r["key"])) == {"enabled": False}      # no notice about sharing chats here
        with pytest.raises(urllib.error.HTTPError):                          # other people on this PC can't make accounts
            urllib.request.urlopen(urllib.request.Request(
                r["url"] + "/auth/signup", json.dumps({"name": "someone", "password": "long-enough"}).encode(),
                {"Content-Type": "application/json"}), timeout=10)
        s = app.call("state")["ok"]
        assert len(s["models"]) > 3 and all(m["size"] and m["license"] for m in s["models"])
        assert app.call("download", name="../evil")["ok"]["error"]
        assert not other.exists()                                            # a terminal's settings can't redirect the app
        log = (tmp_path / "app" / "helper.log").read_text(encoding="utf-8")
        assert r["key"] not in log
    finally:
        assert app.leave() == 0
    with pytest.raises(OSError):
        get(r["url"] + "/health")


def test_only_public_commands(tmp_path):
    app = App(tmp_path)
    for cmd in ("_need_shanidar", "__init__", "__class__", "nope"):
        assert "error" in app.call(cmd)
    assert app.call("model_page", name="https://evil.example")["ok"] is None
    assert app.leave() == 0


@pytest.fixture
def group(tmp_path):
    """A real gateway, as someone else's group: (address, admin's key)."""
    g = App(tmp_path / "their-group")
    r = g.call("start_local")["ok"]
    yield r["url"], r["key"]
    g.leave()


def ask(url, key, path, body=None):
    r = urllib.request.Request(url + path, None if body is None else json.dumps(body).encode(),
                               {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=30))


def test_a_pc_in_a_group_is_off_then_its_owners_then_shared_with_a_code(tmp_path, group):
    url, admin = group
    me = ask(url, admin, "/users", {"name": "maya"})["api_key"]
    app = App(tmp_path / "app")

    def mine(want, name="maya-pc"):
        for _ in range(100):
            pcs = [w for w in ask(url, admin, "/workers") if w["name"] == name and w["state"] != "left"]
            if pcs and want(pcs[0]):
                assert len(pcs) == 1
                return pcs[0]
            time.sleep(0.2)
        raise AssertionError(pcs)
    try:
        assert app.call("state", url=url)["ok"]["pc"] is None
        assert app.call("use_pc", url=url, key=me, use="own", name="maya-pc")["ok"] == {}
        # every member can read the list of computers: for own use it holds no name this PC or its owner has
        pc = mine(lambda w: True, helper.PERSONAL)
        assert pc["shares"] is False and not pc["trusted"]
        # a broken limits.json must not turn "only mine" into sharing
        (tmp_path / "app/worker/group/limits.json").write_text("{ broken")
        time.sleep(7)
        assert mine(lambda w: True, helper.PERSONAL)["shares"] is False
        (tmp_path / "app/worker/group/limits.json").unlink()
        # without a code it asks to share, but works only for its owner until the host agrees
        assert app.call("state", url=url)["ok"]["pc_name"] == helper.platform.node()[:64]       # suggested, and shown before it's sent
        assert app.call("use_pc", url=url, key=me, use="share", name="maya-pc")["ok"] == {}
        waits = mine(lambda w: not w["caps"].get("only_my_jobs"))
        assert waits["approved"] is False and waits["shares"] is False
        for _ in range(50):
            if app.call("state", url=url)["ok"]["pc"]["approved"] is False:
                break
            time.sleep(0.2)
        pc = app.call("state", url=url)["ok"]["pc"]
        assert pc["approved"] is False and pc["said_no"] is False
        ask(url, admin, f"/admin/pcs/{waits['id']}/approve", {"approved": True})
        assert mine(lambda w: w["shares"])
        ask(url, admin, f"/admin/pcs/{waits['id']}/approve", {"approved": False})
        assert mine(lambda w: not w["shares"])
        for _ in range(100):                                                 # taken back: that is a no, not a "wait"
            if app.call("state", url=url)["ok"]["pc"]["said_no"]:
                break
            time.sleep(0.2)
        assert app.call("state", url=url)["ok"]["pc"]["said_no"] is True
        # another name must not turn the host's no into a new question; the settings show the name the group sees
        assert "maya-pc" in app.call("use_pc", url=url, key=me, use="share", name="other")["ok"]["error"]
        assert app.call("state", url=url)["ok"]["pc_name"] == "maya-pc" and mine(lambda w: True)
        code = ask(url, admin, "/admin/join-codes", {"note": "maya", "uses": 1, "expires_in_hours": 1})["code"]
        assert app.call("use_pc", url=url, key=me, use="share", code=code, name="maya-pc")["ok"] == {}
        assert mine(lambda w: w["shares"])["shares"] is True
        # back again at once, while sharing may still be starting: stopping always wins
        assert app.call("use_pc", url=url, key=me, use="own")["ok"] == {}
        assert app.call("state", url=url)["ok"]["pc"]["use"] == "own"
        assert mine(lambda w: not w["shares"])
        assert app.call("use_pc", url=url, key=me, use="share")["ok"] == {}     # no new code needed
        assert app.call("use_pc", url=url, key=me, use="off")["ok"] == {}
        time.sleep(3)
        pc = app.call("state", url=url)["ok"]["pc"]
        assert not pc["on"] and not pc["starting"] and pc["use"] is None
    finally:
        assert app.leave() == 0


def test_the_page_opens_only_when_the_model_is_known(tmp_path, monkeypatch):
    """Right after a download the gateway doesn't know the model yet, and its page would say there is none."""
    import httpx
    h, asked = helper.Helper(tmp_path), []
    h._pc = helper.PC(tmp_path / "pc")
    h._gateway.url = "http://127.0.0.1:1"

    def answer(*a, **k):
        asked.append(1)
        return httpx.Response(200, json={"data": [{"id": "local/m"}] if len(asked) > 2 else [{"id": "community/m"}]})
    monkeypatch.setattr(httpx, "get", answer)
    h._wait_for_model("key", 5)
    assert len(asked) == 3
    monkeypatch.setattr(httpx, "get", lambda *a, **k: httpx.Response(500, json=[]))
    began = time.monotonic()
    h._wait_for_model("key", 0.5)                                        # never for ever
    assert time.monotonic() - began < 3


def test_a_missing_part_of_windows_is_said_before_a_model_is_chosen(tmp_path, monkeypatch):
    from shanidar.runner import msvc
    h, looked = helper.Helper(tmp_path), []
    monkeypatch.setattr(h, "_need_shanidar", lambda: None)
    said = [f"Missing. Get it: {msvc.INSTALLER} (open it)."] * 2 + [None]
    monkeypatch.setattr(msvc, "problem", lambda: (looked.append(1), said[len(looked) - 1])[1])
    now = [100.0]
    monkeypatch.setattr(helper.time, "monotonic", lambda: now[0])
    for _ in range(3):                                                   # the page asks every second, we look every three
        assert h._cant_run() == {"text": said[0], "url": msvc.INSTALLER}
    assert len(looked) == 1
    now[0] += 4
    assert h._cant_run() and len(looked) == 2
    now[0] += 4
    assert h._cant_run() is None and len(looked) == 3
    now[0] += 60
    assert h._cant_run() is None and len(looked) == 3                    # it's there: nobody looks again
    assert h.model_page(helper.RUNTIME) == msvc.INSTALLER


def test_a_password_is_never_sent_unprotected_without_a_yes(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(helper, "sign_in", lambda url, *a, client="program": (sent.append(url), (client, None))[1])
    monkeypatch.setattr(helper, "_through_tailscale", lambda to: False)
    h = helper.Helper(tmp_path)
    for address in ("http://192.0.2.7:8000", "http://100.100.1.2:8000", "http://no-such-host.invalid"):
        assert "unprotected" in h.sign_in(address, "maya", "secret-word")["ask"]
    assert sent == []
    assert h.sign_in("http://192.0.2.7:8000", "maya", "secret-word", accept_http=True)["key"] == "program"
    assert h.sign_in("https://lab.example.org", "maya", "secret-word")["key"] == "program"
    assert h.sign_in("http://127.0.0.1:8010", "maya", "secret-word")["key"] == "program"
    monkeypatch.setattr(helper, "_through_tailscale", lambda to: str(to) == "100.100.1.2")
    assert helper.private_way("http://100.100.1.2:8000") and not helper.private_way("http://192.0.2.7:8000")


def test_signing_out_in_the_page_leaves_the_app_in_the_group(tmp_path, group):
    url, admin = group
    made = ask(url, admin, "/admin/invites", {"count": 1, "pilot": "p"})["codes"][0]
    h = helper.Helper(tmp_path / "app")
    r = h.sign_in(url, "maya", "secret-word", made, new=True)
    assert r["url"] == url and r["key"] != r["page_key"] and ask(url, r["key"], "/me")["name"] == ask(url, r["page_key"], "/me")["name"] == "maya"
    logins = ask(url, r["key"], "/me/logins")
    assert {x["kind"] for x in logins} == {"program", "browser"}
    assert {x["label"] for x in logins} <= {"Shanidar app on Windows", "Shanidar app on macOS", "Shanidar app on Linux", "signup"}      # never the computer's name
    ask(url, r["page_key"], "/auth/logout", {})                             # what the page does
    assert ask(url, r["key"], "/me")["name"] == "maya"
    with pytest.raises(urllib.error.HTTPError):
        ask(url, r["page_key"], "/me")


def test_an_address_that_only_looks_like_tailscale_is_not_trusted(monkeypatch):
    """100.64.0.0/10 is also used by ordinary internet providers. Here the system would send from a Wi-Fi address."""
    class Wifi:
        def __init__(self, *a): pass
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def connect(self, to): pass
        def getsockname(self): return ("192.168.1.20", 5000)
    monkeypatch.setattr(helper.socket, "socket", Wifi)
    assert not helper._through_tailscale(helper.ipaddress.ip_address("100.100.1.2"))


def test_only_the_file_picker_can_name_a_file(tmp_path):
    model = tmp_path / "secret.gguf"
    model.write_bytes(b"not a model")
    app = App(tmp_path / "app")
    try:
        typed = app.call("look_up", text=str(model))["ok"]["error"]
        picked = app.call("look_up_file", path=str(model))["ok"]["error"]
        assert "on that PC itself" in typed and typed != picked            # refused for being a path, never opened
        assert app.call("download", name="hf.co/some/model:Q4_K_M")["ok"]["error"]          # not without looking it up
        assert app.call("download", lookup_id="../../x")["ok"]["error"]
        assert "pickle" in app.call("look_up", text="model.pt")["ok"]["error"]
        assert app.call("model_page", name="hf.co/org/repo-GGUF:Q4_K_M")["ok"] == "https://huggingface.co/org/repo-GGUF"
        for bad in ("hf.co/../../x", "hf.co/a/b/c", "url/x", "https://evil.example"):
            assert app.call("model_page", name=bad)["ok"] is None
    finally:
        assert app.leave() == 0


@pytest.mark.parametrize("model", ["ready", "loading"])
@pytest.mark.parametrize("how", ["signal", "pipe", "both"])
def test_every_way_out_ends_the_model_engine(tmp_path, how, model):
    """The app was killed: Linux signals the helper and the pipe closes, in any order. "signal" leaves the pipe open, so the
    signal always comes first. On Windows there is no such signal: the helper is ended at once, and Windows ends the engine. So
    what the helper and together.py do after a signal is checked on Linux and macOS only."""
    import psutil
    home = tmp_path / "app"
    path = os.pathsep.join([str(HERE.parents[1]), os.environ.get("PYTHONPATH", "")])
    p = subprocess.Popen([sys.executable, str(HERE / "stand_in_app.py"), str(home), model], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, env={**os.environ, "PYTHONPATH": path})
    engines, too_long = [], threading.Timer(40, p.kill)
    too_long.start()
    try:
        p.stdin.write(b'{"id": 1, "cmd": "start_local"}\n')
        p.stdin.flush()
        assert "ok" in json.loads(p.stdout.readline())
        for _ in range(200):
            if (home / "engines").exists() and (model == "loading" or (home / "ready").exists()):
                break
            time.sleep(0.1)
        engines = [psutil.Process(int(n)) for n in (home / "engines").read_text().split()]
        assert len(engines) == 1 and engines[0].is_running()
        if how != "pipe":
            p.terminate()
        if how != "signal":
            p.stdin.close()
        p.wait(15)
        left = psutil.wait_procs(engines, timeout=3)[1]
        assert not left, "the model engine is still running"
        assert len((home / "engines").read_text().split()) == 1                 # not started again on the way out
        assert not list(home.rglob("runner-gpu-failures*.json"))                # nor remembered as failing on this GPU
        if how == "pipe" or os.name != "nt":
            assert "[gateway] closed" in (home / "helper.log").read_text(encoding="utf-8")
    finally:
        too_long.cancel()
        for x in [p, *engines]:
            if x.is_running() if isinstance(x, psutil.Process) else x.poll() is None:
                x.kill()


# ---- memory ran out: the note for the PC's owner ----
@pytest.mark.parametrize("broken", [None, "", "{ broken", "7", "[1, 2]", '{"ab": 1}', '[["x", "m"]]', "[[NaN, 1], [1e999, 2]]", "[" * 100000, b"\xff\xfe\x00"])
def test_a_broken_or_missing_note_file_changes_nothing(tmp_path, broken):
    f = tmp_path / "memory-stops.json"
    if broken is not None:
        f.write_bytes(broken if isinstance(broken, bytes) else broken.encode())
    none = {"memory_stops_24h": 0, "last_memory_stop_at": None, "last_memory_stop_model": None}
    assert helper.PC(tmp_path).view().items() >= none.items()
    m = helper.MemoryStops(f)
    m.add("gemma3:4b")
    assert m.view()["memory_stops_24h"] == 1 and helper.MemoryStops(f).view() == m.view()       # and the next one is kept


def test_the_note_is_a_day_old_at_most_and_goes_with_the_group(tmp_path):
    f, t = tmp_path / "worker/group/memory-stops.json", time.time()
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps([[t - 90000, "old"], [t - 80000, "a"], [t - 5, "b"], [t + 9999, "clock was wrong"]]))
    v = helper.PC(f.parent).view()
    assert (v["memory_stops_24h"], v["last_memory_stop_model"]) == (2, "b")
    assert [m for _, m in json.loads(f.read_text())] == ["a", "b"]                              # the file forgets too
    h = helper.Helper(tmp_path)
    h._end()                                                                                    # quitting the app
    assert f.exists()
    h.stop()                                                                                    # "Change how I use Shanidar"
    assert not f.exists()
    f.write_text(json.dumps([[t, "a"]]))
    pc = helper.PC(f.parent)
    pc.leave("http://127.0.0.1:9")                                                              # joins again with a code
    assert not f.exists() and pc.view()["memory_stops_24h"] == 0


@pytest.fixture
def working_pc(tmp_path, monkeypatch):
    """The app's own worker class on top of the real one, without a group: (pc, its worker, what it sent)."""
    from shanidar.worker import agent
    from shanidar.worker.limits import Limits
    sent = []

    class Http:
        def post(self, url, json=None, **kw):
            sent.append((url, json))

    class Base(agent.Worker):
        def __init__(self, url, home, *a, **kw):
            self.id, self.home, self.http, self.bench, self.trusted = 1, home, Http(), None, False
            self.stop, self.lost_jobs, self.memory_stops, self.current_job, self.running = threading.Event(), set(), set(), None, None
            self.guard, self.low_memory_reason, self.auto_reason = agent.memguard.Guard(16000), None, None
            self.approved, self.said_no, self.latest_caps = True, False, {}

        def limits(self):
            return Limits()

        def caps(self):
            return {}

        def heartbeat_once(self):
            return True

        def run(self):
            self.stop.wait(20)
    monkeypatch.setattr(agent, "Worker", Base)
    monkeypatch.setattr(agent, "close_model", lambda ctx: None)

    class Full(Exception):
        memory = True

    def runner(spec, ctx):
        raise Full("no memory")
    monkeypatch.setitem(agent.RUNNERS, "chat", runner)
    pc = helper.PC(tmp_path)
    pc.start("http://127.0.0.1:9", "pc", "key", use="share")
    for _ in range(200):
        if pc.worker:
            break
        time.sleep(0.02)
    yield pc, pc.worker, sent
    pc.worker and pc.worker.stop.set()
    pc.thread.join(5)


JOB = {"id": 5, "type": "chat", "attempts": 1, "spec": {"model": "gemma3:4b", "messages": [{"role": "user", "content": "a private question"}]}}


def test_a_closed_model_is_noted_with_its_time_and_name_only(working_pc):
    """Goes through the real worker's run_job: if it stops calling rest(), this fails."""
    pc, w, sent = working_pc
    w.run_job(JOB)
    v = pc.view()
    assert (v["memory_stops_24h"], v["last_memory_stop_model"], v["low_memory"]) == (1, "gemma3:4b", True) and time.time() - v["last_memory_stop_at"] < 10
    assert len(sent) == 1 and sent[0][0] == "/worker/jobs/5/release" and sent[0][1]["memory_stop"] is True
    (at, model), = json.loads((pc.home / "memory-stops.json").read_text())
    assert at == v["last_memory_stop_at"] and model == "gemma3:4b"


@pytest.mark.parametrize("trouble", ["add", "disk"])
def test_trouble_with_the_note_never_stops_the_worker(working_pc, monkeypatch, trouble):
    pc, w, sent = working_pc
    if trouble == "add":
        monkeypatch.setattr(pc.memory_stops, "add", lambda model: 1 / 0)
    else:
        pc.memory_stops.file.mkdir()                                                            # can't be written
    w.run_job(JOB)
    assert sent[0][1]["memory_stop"] is True and w.guard.enough_mb and w.current_job is None
    assert pc.view()["low_memory"] is True


def test_a_worker_that_was_stopped_leaves_no_note_behind(working_pc):
    pc, w, sent = working_pc
    pc.worker = None                                                                            # what PC.stop() does first
    w.run_job(JOB)
    assert pc.view()["memory_stops_24h"] == 0 and sent[0][1]["memory_stop"] is True
