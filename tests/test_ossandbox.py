"""The OS sandbox for AI jobs (shanidar/runner/ossandbox): relay, per-OS launch rules, the fail-closed self-test,
the engine, worker caps, scheduling and routing. The live self-test changes folder permissions (Windows ACLs), so it
runs only when SHANIDAR_LIVE_SANDBOX=1 (CI sets it on its sandbox jobs)."""
import ast
import io
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
import types
from pathlib import Path, PurePosixPath as P

import httpx
import pytest

from shanidar.coordinator import scheduler
from shanidar.runner import engine as eng
from shanidar.runner import ossandbox, sandbox, store
from shanidar.runner.ossandbox import engine as os_engine
from shanidar.runner.ossandbox import relay
from shanidar.worker import probe, runners

REAL_STATUS = ossandbox.status          # conftest replaces it for every other test
LIVE = os.environ.get("SHANIDAR_LIVE_SANDBOX") == "1"


# ---------- relay + broker, end to end through real pipes (no sandbox needed) ----------
FAKE_SERVER = textwrap.dedent('''
    import sys, http.server, socketserver
    port = int(sys.argv[sys.argv.index("--port") + 1])
    assert sys.argv[sys.argv.index("--host") + 1] == "127.0.0.1"
    sys.stderr.write("loading model\\nerror: this line must reach the worker\\n"); sys.stderr.flush()
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = ("hello " + self.path).encode() * 2000          # bigger than one frame chunk
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers()
            self.wfile.write(body)
            if self.path == "/quit":
                import threading; threading.Thread(target=self.server.shutdown).start()
        def log_message(self, *a): pass
    # not HTTPServer: it looks up the host's name between bind and listen, which can take many seconds on macOS
    socketserver.TCPServer(("127.0.0.1", port), H).serve_forever()
    sys.exit(3)
''')


@pytest.fixture()
def brokered(tmp_path):
    server = tmp_path / "fake_llama.py"
    server.write_text(FAKE_SERVER)
    # the broker runs `<exe> <args...>`: here exe is Python and the first arg the fake server
    proc = subprocess.Popen([sys.executable, "-I", "-S", str(ossandbox.PKG / "broker.py"), sys.executable,
                             str(server)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    tunnel = relay.Tunnel(proc.stdin, proc.stdout)
    yield proc, tunnel
    tunnel.close()
    try:                        # close the pipe, so the broker stops its child; killing the broker would orphan it
        proc.stdin.close()
        proc.wait(10)
    except (OSError, subprocess.TimeoutExpired):
        proc.kill()
        proc.wait(10)


def _get(url, tries=50, tunnel=None):
    last = None
    for _ in range(tries):                  # the fake server needs a moment to start
        try:
            return httpx.get(url, timeout=10)
        except httpx.HTTPError as e:
            last = e
            time.sleep(0.1)
    extra = f"; broker errors: {tunnel.errors}, exit code: {tunnel.exit_code}" if tunnel else ""
    raise AssertionError(f"no answer from {url} ({type(last).__name__}: {last}){extra}")


def test_relay_carries_http_both_ways(brokered):
    _, tunnel = brokered
    r = _get(tunnel.url + "/a")
    assert r.status_code == 200 and r.text == "hello /a" * 2000
    # several connections at once, each gets its own answer
    out = {}
    ts = [threading.Thread(target=lambda p=p: out.__setitem__(p, httpx.get(f"{tunnel.url}/{p}", timeout=10).text))
          for p in ("x", "y", "z")]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert out == {p: f"hello /{p}" * 2000 for p in ("x", "y", "z")}


def test_relay_forwards_only_error_lines_and_the_exit_code(brokered):
    proc, tunnel = brokered
    _get(tunnel.url + "/quit")
    deadline = time.time() + 10
    while tunnel.exit_code is None and time.time() < deadline:
        time.sleep(0.05)
    assert tunnel.exit_code == 3
    # error lines are forwarded, other output ("loading model") is not; while the fake server was still starting
    # the broker may also have reported "can't reach llama-server", which is fine
    assert "error: this line must reach the worker" in tunnel.errors
    assert not any("loading model" in e for e in tunnel.errors)
    assert all(e == "error: this line must reach the worker" or "can't reach llama-server" in e
               for e in tunnel.errors)


def test_broker_stops_llama_server_when_the_worker_goes_away(brokered):
    proc, tunnel = brokered
    _get(tunnel.url + "/a")
    proc.stdin.close()                       # the worker side closes the pipe
    assert proc.wait(10) is not None


def test_tunnel_rejects_oversized_frames():
    from shanidar.runner.ossandbox.broker import DATA, HEAD, MAX_FRAME
    r = io.BytesIO(HEAD.pack(1, DATA, MAX_FRAME + 1) + b"x" * 10)
    t = relay.Tunnel(io.BytesIO(), r)
    assert t.closed.wait(5)                  # stops reading instead of allocating whatever the frame claims


def test_strip_host_port():
    assert os_engine._strip_host_port(["-m", "f.gguf", "--host", "0.0.0.0", "--port", "9", "-ngl", "999"]) == \
        ["-m", "f.gguf", "-ngl", "999"]


# ---------- Linux: bubblewrap command line ----------
def _binds(a: list[str]) -> list[str]:
    return [a[i + 1] for i, x in enumerate(a) if x in ("--ro-bind", "--dev-bind", "--bind")]


def test_bwrap_starts_empty_and_binds_only_what_is_listed(monkeypatch):
    monkeypatch.setattr(ossandbox.os.path, "islink", lambda p: p == "/bin")
    monkeypatch.setattr(ossandbox.os, "readlink", lambda p: "usr/bin")
    monkeypatch.setattr(ossandbox.os.path, "exists", lambda p: p in ("/usr", "/sys", "/etc/ld.so.cache"))
    a = ossandbox.bwrap_args(["llama-server", "-m", "x"], [P("/home/v/.shanidar/models/gemma")],
                             ["/dev/dri", "/dev/kfd"], P("/home/v"))
    joined = " ".join(a)
    assert a[:6] == ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL"]
    assert "--share-net" not in a and "--bind" not in a              # no network namespace shared, nothing writable
    assert _binds(a) == ["/usr", "/sys", "/etc/ld.so.cache", "/home/v/.shanidar/models/gemma", "/dev/dri", "/dev/kfd"]
    assert "--symlink usr/bin /bin" in joined
    assert "--tmpfs /tmp " in joined and "--tmpfs /home/v " in joined
    # the tmpfs over the home folder comes BEFORE the model bind, or the bind would be hidden again
    assert a.index("/home/v") < a.index("/home/v/.shanidar/models/gemma")
    assert a[a.index("--"):] == ["--", "llama-server", "-m", "x"]


def test_the_linux_system_list_opens_no_one_elses_folder():
    """Another disk, the PC's service sockets (Docker's works even on a read-only mount), its users and settings: never listed."""
    for p in ossandbox.LINUX_SYSTEM:
        assert p not in ("/", "/etc", "/run", "/var", "/opt", "/home", "/root", "/mnt", "/media", "/srv", "/tmp")
        assert not p.startswith(("/var", "/home", "/root", "/mnt", "/media", "/srv", "/tmp"))
    assert [p for p in ossandbox.LINUX_SYSTEM if p.startswith("/run")] == ["/run/opengl-driver"]


def test_bwrap_never_empties_the_whole_system_for_a_user_without_a_home():
    assert "--tmpfs /srv/volunteer" in " ".join(ossandbox.bwrap_args(["x"], [], [], P("/srv/volunteer")))
    a = ossandbox.bwrap_args(["x"], [], [], P("/"))
    assert "/" not in a


def test_linux_problem_explains_missing_bwrap(monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "which", lambda n: None)
    assert "bubblewrap isn't installed" in ossandbox.linux_problem()


def test_linux_problem_explains_apparmor_without_asking_to_weaken_it(monkeypatch, tmp_path):
    import shutil
    monkeypatch.setattr(shutil, "which", lambda n: "/usr/bin/bwrap")
    flag = tmp_path / "apparmor_restrict_unprivileged_userns"
    monkeypatch.setattr(ossandbox, "APPARMOR_USERNS", flag)
    flag.write_text("1\n")
    why = ossandbox.linux_problem()
    assert "AppArmor" in why and "won't ask you to switch that protection off" in why
    assert "sysctl" not in why                                       # no instructions to turn it off
    flag.write_text("0\n")
    assert ossandbox.linux_problem() is None
    flag.unlink()                                                    # kernels without the knob
    assert ossandbox.linux_problem() is None


# ---------- macOS: sandbox-exec profile ----------
def _mac_rules(profile: str) -> list[tuple[str, str, str]]:
    """(allow or deny, operation, filter) in order; the last one that matches decides."""
    import re
    out = []
    for verb, body in re.findall(r"^\((allow|deny) (.*?)\)$(?=\n\(|\s*\Z)", profile, re.M | re.S):
        ops = re.match(r"[\w\-* ]+", body)[0].split()
        paths = re.findall(r'\((literal|subpath) "([^"]*)"\)', body + ")")
        out += [(verb, op, f"{k} {v}") for op in ops for k, v in (paths or [("all", "")])]
    return out


def _mac_can(profile: str, op: str, path: str) -> bool:
    ok = True
    for verb, rule_op, flt in _mac_rules(profile):
        kind, _, where = flt.partition(" ")
        hit = kind == "all" or path == where or (kind == "subpath" and path.startswith(where + "/"))
        if hit and (rule_op in (op, "default") or (rule_op == "file-read*" and op.startswith("file-read"))):
            ok = verb == "allow"
    return ok


def test_macos_profile_closes_every_file_except_the_listed_ones():
    model, app = "/Users/v/.shanidar/models/gemma", "/Users/v/Downloads/shanidar"
    p = ossandbox.macos_profile([P(model), P(app)], [])
    lines = [ln.strip() for ln in p.splitlines()]
    assert "(deny network*)" in lines and "(deny file-read*)" in lines and "(deny file-write*)" in lines
    assert '(allow network-bind (local ip "localhost:*"))' in lines
    assert '(allow network-inbound (local ip "localhost:*"))' in lines
    assert not any("network-outbound" in ln and "allow" in ln for ln in lines)   # nothing may connect out
    for path in (f"{model}/m.gguf", f"{app}/_internal/x.dylib", "/usr/lib/dyld", "/dev/null",
                 "/System/Library/Frameworks/Metal.framework/Metal"):
        assert _mac_can(p, "file-read-data", path), path
    for path in ("/Users/v", "/Users/v/Documents/a.txt", "/Users/v/Downloads", "/Users/v/Downloads/tax.pdf", "/Users", "/Users/other/a",
                 "/private/tmp/a", "/private/tmp", "/private/var/folders/x/T/a", "/Volumes", "/Volumes/USB/a", "/private/etc/passwd",
                 f"/System/Volumes/Data{model}/m.gguf", "/System/Volumes/Data/Users/v/a", "/Library/Preferences/a", "/opt/homebrew/etc/a",
                 "/Applications/Other.app/a", "/dev/ttys001", "/dev/disk0"):
        assert not _mac_can(p, "file-read-data", path), path
    # it can see that the folders above its own exist, never what is in them
    assert _mac_can(p, "file-read-metadata", "/Users/v/Downloads") and _mac_can(p, "file-read-metadata", "/tmp")
    assert not _mac_can(p, "file-read-metadata", "/Users/v/Downloads/tax.pdf")
    for path in (f"{model}/m.gguf", "/private/tmp/a", "/private/var/folders/x/C/a", "/Users/v/a"):
        assert not _mac_can(p, "file-write*", path), path


def test_macos_profile_writable_folder_and_odd_names():
    p = ossandbox.macos_profile([], [P("/Users/v/out")])
    assert _mac_can(p, "file-write*", "/Users/v/out/a") and _mac_can(p, "file-read-data", "/Users/v/out/a")
    assert not _mac_can(p, "file-write*", "/Users/v/a")
    assert '(subpath "/Volumes/a\\" b")' in ossandbox.macos_profile([P('/Volumes/a" b')], [])     # a name can't end the rule


def test_macos_profile_opens_homebrew_only_for_homebrews_python():
    brew = P("/opt/homebrew/Cellar/python@3.12/3.12.9/Frameworks/Python.framework/Versions/3.12")
    p = ossandbox.macos_profile([brew], [])
    assert _mac_can(p, "file-read-data", "/opt/homebrew/opt/gettext/lib/libintl.8.dylib")
    assert not _mac_can(p, "file-read-data", "/opt/homebrew/etc/a") and not _mac_can(p, "file-read-data", "/opt/homebrew/var/db")
    assert not _mac_can(ossandbox.macos_profile([P("/opt/homebrew/share/x")], []), "file-read-data", "/opt/homebrew/opt/a")


# ---------- Windows: permissions once per folder ----------
@pytest.mark.skipif(sys.platform != "win32", reason="Windows access lists")
def test_permissions_are_given_once_and_again_when_needed(monkeypatch, tmp_path):
    import shutil

    from shanidar.runner.ossandbox import windows as w
    _, sid = w.container_sid()
    folder, ran, real = tmp_path / "python", [], subprocess.run
    allowed = lambda f: sid in real(["icacls", str(f)], capture_output=True, text=True).stdout  # noqa: E731
    monkeypatch.setattr(w, "subprocess", types.SimpleNamespace(run=lambda a, **k: ran.append("/T" in a) or real(a, **k)))

    def fresh():
        (folder / "lib").mkdir(parents=True)
        (folder / "lib" / "a.py").write_text("x")
    fresh()
    w.grant_read(sid, folder)
    w.grant_read(sid, folder)
    assert ran == [True, False] and allowed(folder / "lib" / "a.py")          # the second time only a quick look
    (folder / "lib" / "new.py").write_text("y")
    assert allowed(folder / "lib" / "new.py")                                 # what comes later inherits it
    shutil.rmtree(folder)
    fresh()                                                                   # the same path, but another folder (an update)
    ran.clear()
    w.grant_read(sid, folder)
    assert ran == [False, True] and allowed(folder / "lib" / "a.py")
    w.forget_grants()                                                         # what the self-test does
    ran.clear()
    w.grant_read(sid, folder)
    assert ran == [True]


# ---------- the fail-closed self-test ----------
class FakeProc:
    def __init__(self, line: bytes = b"", block=False, more: list[bytes] | None = None):
        self.stdout = types.SimpleNamespace(readline=self._readline)
        self.lines = [line, *(more or [])]
        self.block, self.killed = block, False
        self.ev = threading.Event()

    def _readline(self):
        if self.block:
            self.ev.wait(30)
        return self.lines.pop(0) if len(self.lines) > 1 else self.lines[0]

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.killed = True
        self.ev.set()


def _selftest_with(monkeypatch, proc=None, exc=None):
    seen = {}

    def fake_launch(command, read_only, cwd, writable=None, stderr=None):
        seen["command"], seen["read_only"] = command, read_only
        seen["marker"] = ossandbox.ENV_MARKER in os.environ and ossandbox.ENV_MARKER not in ossandbox.clean_env()
        seen["closed"] = json.loads(next(a for a in command if a.startswith("[")))
        seen["canaries"] = [p for p in seen["closed"] if "canary" in p and "/System/Volumes" not in p]
        seen["canary_exists"] = all(Path(p).read_text() == ossandbox.CANARY for p in seen["canaries"])
        if exc:
            raise exc
        return proc
    monkeypatch.setattr(ossandbox, "launch", fake_launch)
    elsewhere = store.HOME.parent / "elsewhere"
    elsewhere.mkdir(exist_ok=True)
    monkeypatch.setattr(ossandbox, "_outside_folders", lambda: [store.HOME / "no such folder", elsewhere])
    monkeypatch.setattr(ossandbox.tempfile, "gettempdir", lambda: str(elsewhere))
    return ossandbox.selftest(), seen


@pytest.mark.parametrize("checks,ok,reason", [
    ({"internet": False, "host_loopback": False, "read_outside": False, "environment": False, "read_model": True, "loopback_inside": True, "spawn_child": True}, True, None),
    ({"internet": False, "host_loopback": False, "environment": False, "read_model": True, "loopback_inside": True, "spawn_child": True}, False, "read_outside"),
    ({"internet": False, "host_loopback": False, "read_outside": False, "environment": True, "read_model": True, "loopback_inside": True, "spawn_child": True}, False, "environment"),
    ({"internet": False, "host_loopback": False, "read_outside": False, "read_model": True, "loopback_inside": True, "spawn_child": True}, False, "environment"),
    ({"internet": True, "host_loopback": False, "read_outside": False, "environment": False, "read_model": True, "loopback_inside": True, "spawn_child": True}, False, "internet"),
    ({"internet": False, "host_loopback": True, "read_outside": False, "environment": False, "read_model": True, "loopback_inside": True, "spawn_child": True}, False, "host_loopback"),
    ({"internet": False, "host_loopback": False, "read_outside": True, "environment": False, "read_model": True, "loopback_inside": True, "spawn_child": True}, False, "read_outside"),
    ({"internet": False, "host_loopback": False, "read_outside": False, "environment": False, "read_model": False, "loopback_inside": True, "spawn_child": True}, False, "model folder"),
    ({"internet": False, "host_loopback": False, "read_outside": False, "environment": False, "read_model": True, "loopback_inside": False, "spawn_child": True}, False, "loopback"),
    ({"internet": False, "host_loopback": False, "read_outside": False, "environment": False, "read_model": True, "loopback_inside": True, "spawn_child": False}, False, "can't start another"),
    ({"internet": False, "host_loopback": False, "read_outside": False, "environment": False, "read_model": True}, False, "loopback"),
])
def test_selftest_trusts_the_sandbox_only_if_every_check_passes(monkeypatch, checks, ok, reason):
    monkeypatch.setattr(ossandbox, "SYSTEM", "linux")     # Windows/Linux rules, also when the tests run on a Mac
    res, seen = _selftest_with(monkeypatch, FakeProc(json.dumps(checks).encode() + b"\n"))
    assert res["ok"] is ok and res["checks"] == checks
    if reason:
        assert reason in res["reason"]
    assert seen["canary_exists"] and len(seen["canaries"]) == 2      # both canaries were there during the test
    assert [Path(p).parent for p in seen["canaries"]] == [store.HOME, store.HOME.parent / "elsewhere"]
    assert not any(Path(p).exists() for p in seen["canaries"])       # and removed afterwards
    assert seen["marker"] and ossandbox.ENV_MARKER not in os.environ
    assert json.loads((store.HOME / "ai-sandbox.json").read_text())["ok"] is ok


@pytest.mark.parametrize("inbound,ok", [(True, True), (False, False)])
def test_selftest_on_macos_needs_the_worker_to_reach_inside(monkeypatch, inbound, ok):
    """macOS has no broker: the worker connects straight to llama-server, so THAT is what must work there."""
    monkeypatch.setattr(ossandbox, "SYSTEM", "darwin")
    first = {"listen_port": 0, "internet": False, "host_loopback": False, "read_outside": False, "environment": False, "other_programs": False,
             "read_model": True}
    proc = FakeProc(json.dumps(first).encode() + b"\n", more=[json.dumps({"inbound": inbound}).encode() + b"\n"])
    res, seen = _selftest_with(monkeypatch, proc)
    assert seen["command"][-2:] == ["inbound", str(os.getpid())]
    assert res["ok"] is ok and res["checks"]["inbound"] is inbound and "listen_port" not in res["checks"]
    if not ok:
        assert "can't connect to a program listening inside the sandbox" in res["reason"]


@pytest.mark.parametrize("answer", [{"other_programs": True}, {}])
def test_selftest_on_macos_fails_if_other_programs_can_be_seen(monkeypatch, answer):
    monkeypatch.setattr(ossandbox, "SYSTEM", "darwin")
    first = {"listen_port": 0, "internet": False, "host_loopback": False, "read_outside": False, "environment": False, "read_model": True, **answer}
    res, _ = _selftest_with(monkeypatch, FakeProc(json.dumps(first).encode() + b"\n", more=[b'{"inbound": true}\n']))
    assert not res["ok"] and res["reason"] == "the sandbox is NOT closed: other_programs"


def test_macos_profile_lets_a_program_look_only_at_itself():
    lines = ossandbox.macos_profile([P("/Users/v/m")], []).strip().splitlines()
    assert lines[-5:] == ["(deny process-info*)", "(allow process-info* (target self))", '(deny sysctl-read (sysctl-name-prefix "kern.proc"))',
                          "(deny signal)", "(allow signal (target self))"]


def test_metal_is_asked_once_and_the_answer_is_kept(monkeypatch, tmp_path):
    """Asking compiles every shader (30 s on a small Mac): once for each engine, macOS and set of rules, not at every start."""
    exe = tmp_path / "b1-metal" / "llama-server"
    monkeypatch.setattr(store, "server_installed", lambda b: True)
    monkeypatch.setattr(store, "server_binary", lambda b=None, progress=None: exe)
    monkeypatch.setattr(os_engine.platform, "mac_ver", lambda: ("26.1", ("", "", ""), "arm64"))
    monkeypatch.setattr(ossandbox, "SYSTEM", "darwin")
    asked, answer = [], ["Available devices:\n  MTL0: Apple M1 (5000 MiB, 4900 MiB free)\n"]
    monkeypatch.setattr(os_engine.OsSandboxEngine, "_list_devices", lambda self, exe, wait=30: asked.append(wait) or answer[0])
    ask = lambda: os_engine.OsSandboxEngine(idle_s=0).gpu_devices("metal")  # noqa: E731
    assert ask() == ["MTL0"] and ask() == ["MTL0"] and asked == [os_engine.METAL_ASK_S] and os_engine.metal_missing() is None
    assert eng.Engine(idle_s=0).gpu_devices("metal") is None and len(asked) == 1           # outside the sandbox it isn't asked at all
    answer[0] = "Available devices:\n  (none)\n"
    monkeypatch.setattr(os_engine.platform, "mac_ver", lambda: ("26.2", ("", "", ""), "arm64"))       # after a macOS update: asked again
    assert ask() == [] and ask() == [] and len(asked) == 2
    assert "runs on the processor" not in str(os_engine.metal_missing()) and "processor (slower)" in os_engine.metal_missing()
    answer[0] = "crash"
    exe = tmp_path / "b2-metal" / "llama-server"                                            # a new engine, and no answer
    monkeypatch.setattr(store, "server_binary", lambda b=None, progress=None: exe)
    assert ask() is None and ask() is None and len(asked) == 3 and os_engine.metal_missing() is None
    f = store.HOME / os_engine.METAL_FILE
    f.write_text(json.dumps({**json.loads(f.read_text()), "at": time.time() - 90_000}))                 # a day later it is tried again
    assert ask() is None and len(asked) == 4
    f.write_text("{broken")
    assert os_engine.metal_answer() == {} and ask() is None


def test_the_owner_is_told_when_the_sandbox_has_no_metal(monkeypatch):
    from shanidar.cli import worker_cmd
    monkeypatch.setattr(ossandbox, "SYSTEM", "darwin")
    monkeypatch.setattr(ossandbox, "status", lambda run_if_stale=True: {"ok": True})
    monkeypatch.setattr(store, "list_models", lambda: [{"name": "gemma3:4b"}])
    assert "processor" not in worker_cmd.ai_jobs_line({}, docker=None)
    (store.HOME / os_engine.METAL_FILE).write_text(json.dumps({"devices": []}))
    assert os_engine.METAL_MISSING in worker_cmd.ai_jobs_line({}, docker=None)


def test_selftest_on_macos_says_what_went_wrong(monkeypatch):
    monkeypatch.setattr(ossandbox, "SYSTEM", "darwin")
    proc = FakeProc(b"")
    proc.stderr = io.BytesIO(b"[PYI-1:ERROR] could not find myself\x1b[2J\nmore\n")
    res, _ = _selftest_with(monkeypatch, proc)
    assert not res["ok"] and res["reason"] == "the self-test produced no answer inside the sandbox ([PYI-1:ERROR] could not find myself [2J)"


def test_test_files_of_a_killed_selftest_are_cleared_and_nothing_else(monkeypatch):
    """A program killed in the middle of its self-test left them in C:\\Users\\Public (nine found on 2026-12-24)."""
    monkeypatch.setattr(ossandbox, "SYSTEM", "linux")
    place = store.HOME.parent / "elsewhere"
    place.mkdir(exist_ok=True)
    files = {"shanidar-sandbox-canary-old.txt": ossandbox.CANARY, "shanidar-sandbox-canary-mine.txt": "my own notes", "other.txt": ossandbox.CANARY,
             "shanidar-sandbox-canary-new.txt": ossandbox.CANARY}
    for name, text in files.items():
        (place / name).write_text(text)
        if "new" not in name:                                          # a new one may belong to a self-test that is running now
            os.utime(place / name, (1, 1))
    _selftest_with(monkeypatch, FakeProc(b"{}"))
    assert {p.name for p in place.iterdir()} == set(files) - {"shanidar-sandbox-canary-old.txt"}


def test_selftest_says_which_file_was_open(monkeypatch):
    monkeypatch.setattr(ossandbox, "SYSTEM", "linux")
    good = {"internet": False, "host_loopback": False, "environment": False, "read_model": True, "loopback_inside": True, "spawn_child": True}
    res, seen = _selftest_with(monkeypatch, FakeProc(json.dumps({**good, "read_outside": True, "opened": [1]}).encode() + b"\n"))
    assert not res["ok"] and seen["canaries"][1] in res["reason"] and seen["canaries"][0] not in res["reason"]
    assert "opened" not in res["checks"]
    for nonsense in ({"opened": [99]}, {"opened": 3}, {"opened": ["x"]}):
        assert not _selftest_with(monkeypatch, FakeProc(json.dumps({**good, "read_outside": False, "environment": False, **nonsense}).encode() + b"\n"))[0]["ok"]
    assert not _selftest_with(monkeypatch, FakeProc(b"[]\n"))[0]["ok"]


def test_selftest_fails_if_it_can_put_no_file_outside_the_home_folder(monkeypatch):
    monkeypatch.setattr(ossandbox, "launch", lambda *a, **kw: pytest.fail("must not be started"))
    monkeypatch.setattr(ossandbox, "_outside_folders", lambda: [store.HOME / "no such folder"])
    res = ossandbox.selftest()
    assert not res["ok"] and "outside your home folder" in res["reason"]
    assert not (store.HOME / "sandbox-canary.txt").exists()


def test_a_folder_above_our_own_is_not_expected_to_be_empty(monkeypatch):
    monkeypatch.setattr(ossandbox, "SYSTEM", "linux")
    monkeypatch.setattr(ossandbox.os, "access", lambda p, mode: True)
    monkeypatch.setattr(ossandbox, "Path", lambda p: types.SimpleNamespace(resolve=lambda: P(p)))
    closed = ossandbox._must_stay_closed([], ["/mnt/disk/.shanidar/sandbox-check"])
    assert "/mnt" not in closed and {"/media", "/etc/passwd", "/run/systemd"} <= set(closed)


def test_macos_must_not_list_the_folders_above_our_own(monkeypatch):
    """The profile lets the sandbox see that those folders exist, so the self-test shows that it can't list them."""
    monkeypatch.setattr(ossandbox, "SYSTEM", "darwin")
    monkeypatch.setattr(ossandbox.os, "access", lambda p, mode: True)
    monkeypatch.setattr(ossandbox, "Path", lambda p: types.SimpleNamespace(resolve=lambda: P(p)))
    canary, py = "/private/tmp/canary.txt", "/Users/v/.local/python"
    folders = [py, f"{py}/lib/site-packages/shanidar", "/Users/v/.shanidar/sandbox-check", "/opt/homebrew/Cellar/python@3.12/3.12.9/x"]
    closed = ossandbox._must_stay_closed([canary], folders)
    assert closed[0] == canary and f"/System/Volumes/Data{canary}" in closed and len(closed) == len(set(closed))
    assert {"/Users", "/Users/v", "/Users/v/.local", "/Users/v/.shanidar", "/Volumes", "/private/etc/passwd", "/opt/homebrew"} <= set(closed)
    assert "/" not in closed and not any(p.startswith((py + "/", "/opt/homebrew/Cellar")) or p == py for p in closed)
    p = ossandbox.macos_profile([P(f) for f in folders], [])
    assert not [c for c in closed if _mac_can(p, "file-read-data", c)]          # the profile and the check agree


SECRETS = {"OPENAI_API_KEY": "sk-1", "HF_TOKEN": "hf_1", "SHANIDAR_KEY": "k", "HTTPS_PROXY": "http://me:pw@proxy", "http_proxy": "http://p",
           "LLAMA_API_KEY": "k", "LLAMA_ARG_API_KEY": "k", "AWS_SECRET_ACCESS_KEY": "k", "USERNAME": "v", "SSH_AUTH_SOCK": "/run/x",
           "PYTHONPATH": "/x", "LD_PRELOAD": "/x.so", "DYLD_INSERT_LIBRARIES": "/x"}


@pytest.mark.parametrize("system,own", [("windows", {"SystemRoot", "windir", "SystemDrive", "PATH", "LOCALAPPDATA"}),
                                        ("linux", {"PATH", "HOME", "LANG", "LD_LIBRARY_PATH"}), ("darwin", {"PATH", "HOME", "LANG"})])
def test_only_the_listed_variables_go_into_the_sandbox(monkeypatch, system, own):
    monkeypatch.setattr(ossandbox, "SYSTEM", system)
    for k in ossandbox.ENV_KEPT:
        monkeypatch.delenv(k, raising=False)
    for k, v in {**SECRETS, "LD_LIBRARY_PATH": "/opt/driver", "CUDA_VISIBLE_DEVICES": "1", "PATH": "/home/v/secret-project/bin"}.items():
        monkeypatch.setenv(k, v)
    env = ossandbox.clean_env()
    assert set(env) == own | {"CUDA_VISIBLE_DEVICES"} and env["CUDA_VISIBLE_DEVICES"] == "1"
    assert "secret-project" not in env["PATH"]


@pytest.mark.parametrize("system,program", [("linux", "/usr/bin/bwrap"), ("darwin", "/usr/bin/sandbox-exec")])
def test_every_launch_uses_the_short_list(monkeypatch, tmp_path, system, program):
    started = {}
    monkeypatch.setattr(ossandbox, "SYSTEM", system)
    monkeypatch.setattr(ossandbox, "linux_problem", lambda: None)
    monkeypatch.setattr(ossandbox.shutil, "which", lambda n: f"/usr/bin/{n}")
    monkeypatch.setattr(ossandbox.subprocess, "Popen", lambda args, **kw: started.update(kw, program=args[0]))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-1")
    ossandbox.launch(["x"], [tmp_path], tmp_path)
    assert started["env"] == ossandbox.clean_env() and "OPENAI_API_KEY" not in started["env"]
    assert started["program"] == program                              # found with the worker's PATH, not the short one


@pytest.mark.skipif(not LIVE, reason="the real OS sandbox")
def test_live_no_key_reaches_llama_server(real_home, monkeypatch):
    """What a program started inside the real sandbox, the way the broker starts llama-server, has in its environment."""
    for k, v in SECRETS.items():
        monkeypatch.setenv(k, v)
    folder = store.HOME / "look"
    folder.mkdir()
    (folder / "look.py").write_text("import json, os, subprocess, sys\nchild = 'import json, os; print(json.dumps(sorted(os.environ)))'\n"
                                    ""
                                    "p = subprocess.Popen([sys.executable, '-I', '-S', '-c', child], stdin=subprocess.PIPE, stdout=subprocess.PIPE, "
                                    "stderr=subprocess.PIPE)\np.stdin.close()\n"
                                    "print(json.dumps([sorted(os.environ), json.loads(p.stdout.read())]), flush=True)\n")
    proc = ossandbox.launch([str(ossandbox.python_exe()), "-I", "-S", str(folder / "look.py")],
                            [*ossandbox.own_folders(), folder], folder)
    try:
        seen = json.loads(ossandbox._readline(proc, 60))
    finally:
        (getattr(proc, "close", None) or proc.kill)()
    print("\nSANDBOX-ENVIRONMENT " + json.dumps(seen))
    for names in seen:
        assert names and not {n.upper() for n in names} & {n.upper() for n in SECRETS}


# What a program in the macOS sandbox can find out about another program of the same user. Run with that program's process id.
LOOK = """
import ctypes, json, os, subprocess, sys
pid, c, out = int(sys.argv[1]), ctypes.CDLL(None, use_errno=True), {}
def sysctl(name, *mib):
    room = 1 << (20 if mib[1] == 49 else 22)          # procargs2 refuses a buffer over its limit of 1 MB (EINVAL)
    size, buf = ctypes.c_size_t(room), ctypes.create_string_buffer(room)
    if c.sysctl((ctypes.c_int * len(mib))(*mib), len(mib), buf, ctypes.byref(size), None, ctypes.c_size_t(0)):
        out[name] = 'refused ' + str(ctypes.get_errno())
    else:
        out[name] = size.value
        if b'MARKER-IN-ANOTHER-PROGRAM' in buf.raw[:size.value]:
            out[name + ' shows its environment'] = True
sysctl('procargs2', 1, 49, pid)
sysctl('proc.pid', 1, 14, 1, pid)
sysctl('proc.all', 1, 14, 0)
sysctl('own procargs2', 1, 49, os.getpid())
buf = ctypes.create_string_buffer(4096)
out['pidpath'] = c.proc_pidpath(pid, buf, 4096)
out['listallpids'] = c.proc_listallpids(ctypes.create_string_buffer(1 << 16), 1 << 16)
try:
    os.kill(pid, 0); out['signal'] = 'allowed'
except OSError as e:
    out['signal'] = 'refused ' + str(e.errno)
try:
    r = subprocess.run(['/bin/ps', 'eww', '-p', str(pid)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)
    out['ps'] = [r.returncode, len(r.stdout), b'MARKER-IN-ANOTHER-PROGRAM' in r.stdout]
except Exception as e:
    out['ps'] = type(e).__name__
print(json.dumps(out), flush=True)
"""

@pytest.fixture()
def someone_else():
    """Another program of the same user, with a "key" in its environment."""
    p = subprocess.Popen([sys.executable, "-c", "import time; print('up', flush=True); time.sleep(600)"], stdout=subprocess.PIPE,
                         env={**os.environ, "MY_API_KEY": "MARKER-IN-ANOTHER-PROGRAM"})
    p.stdout.readline()
    yield p
    p.kill()
    p.wait()


def _look(folder: Path, pid: int) -> dict:
    proc = ossandbox.launch([str(ossandbox.python_exe()), "-I", "-S", str(folder / "look.py"), str(pid)],
                            [*ossandbox.own_folders(), folder], folder, stderr=subprocess.PIPE)
    line = ossandbox._readline(proc, 30)
    proc.kill()
    if not line.strip():
        return {"no answer": proc.stderr.read(400).decode("utf-8", "replace")}
    return json.loads(line)


@pytest.mark.skipif(not LIVE or ossandbox.SYSTEM != "darwin", reason="macOS: other programs, for real")
def test_live_macos_shows_no_other_program(real_home, someone_else):
    folder = store.HOME / "look"
    folder.mkdir()
    (folder / "look.py").write_text(LOOK)
    outside = json.loads(subprocess.run([sys.executable, str(folder / "look.py"), str(someone_else.pid)], capture_output=True, timeout=30).stdout)
    inside = _look(folder, someone_else.pid)
    print("\nMACOS-OTHER-PROGRAMS " + json.dumps({"outside": outside, "inside": inside}))
    assert outside.get("procargs2 shows its environment"), outside            # or this test would prove nothing
    assert "MARKER" not in json.dumps(inside) and "no answer" not in inside, inside
    assert not [k for k in inside if "shows its environment" in k] and inside["ps"] != [0, inside["ps"][1], True], inside
    for way in ("procargs2", "proc.pid", "proc.all"):
        assert str(inside[way]).startswith("refused") or inside[way] == 0, (way, inside)
    assert inside["pidpath"] <= 0 and outside["signal"] == "allowed" and inside["signal"].startswith("refused"), inside


def _files(folder: Path) -> dict[str, tuple[int, int]]:
    out = {}
    for p in folder.rglob("*"):
        try:
            if p.is_file():
                out[str(p.relative_to(folder))] = (p.stat().st_size, p.stat().st_mtime_ns)
        except OSError:
            pass
    return out


@pytest.mark.skipif(not LIVE or ossandbox.SYSTEM != "darwin", reason="macOS: can one start have a shader cache of its own?")
def test_live_macos_report_a_private_shader_cache(real_home, monkeypatch):
    """No pass or fail: Metal compiles its shaders again at every start unless it can WRITE its cache (found 2026-12-24), and that cache is
    shared by all of the user's programs, so a job must never write there. This tries a cache folder of its own for one start, with
    DIRHELPER_USER_DIR_SUFFIX (undocumented; in Apple's Libc, darwin/_dirhelper.c). The sandbox opens only that folder, so if macOS
    ignores the variable, Metal just compiles as now."""
    import shutil
    exe = store.server_binary("metal")
    ask = [str(exe), "--list-devices"]
    monkeypatch.setenv("LLAMA_ARG_LOG_VERBOSITY", "4")
    cache = Path(subprocess.run(["/usr/bin/getconf", "DARWIN_USER_CACHE_DIR"], capture_output=True, text=True).stdout.strip()).resolve()
    names = {n: f"shanidar-probe-{n}" for n in ("master", "copy", "copy2", "empty")}
    where = {n: cache / d for n, d in names.items()}
    temp = Path(subprocess.run(["/usr/bin/getconf", "DARWIN_USER_TEMP_DIR"], capture_output=True, text=True).stdout.strip()).resolve()
    temps = {n: temp / d for n, d in names.items()}                       # the variable moves the temp folder as well
    shared, plain_env, closed = cache / "com.apple.metal", ossandbox.clean_env, ossandbox.MACOS_OTHER_PROGRAMS

    def report(name: str, seconds: float, text: str, own: Path, own_before: dict, shared_before: dict) -> None:
        a, b = _files(own), _files(shared)
        gpu = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("MTL")]
        print(f"\nMACOS-PRIVATE-CACHE {name}: " + json.dumps({
            "seconds": round(seconds, 1), "metal": gpu[:1] or "NOT FOUND",
            "compiled": [ln.strip()[:200] for ln in text.splitlines() if "compile" in ln.lower()][:2],
            "own_folder": {k: v[0] for k, v in sorted(a.items())[:12]}, "own_changed": sorted(k for k in a if a[k] != own_before.get(k))[:12],
            "shared_folder_changed": sorted(k for k in {**b, **shared_before} if b.get(k) != shared_before.get(k))[:12]}))

    def outside(name: str) -> None:
        own, sh, t0 = _files(where[name]), _files(shared), time.time()
        r = subprocess.run(ask, capture_output=True, timeout=120, cwd=exe.parent, env={**os.environ, "DIRHELPER_USER_DIR_SUFFIX": names[name]})
        report(f"outside, folder {name}", time.time() - t0, (r.stdout + r.stderr).decode("utf-8", "replace"), where[name], own, sh)

    def inside(name: str) -> None:
        d = where[name]
        above = "\n".join(f'(allow file-read-metadata (literal "{p}"))' for p in [cache, temp, *cache.parents] if str(p) != "/")
        monkeypatch.setattr(ossandbox, "MACOS_OTHER_PROGRAMS",
                            f'{closed}\n{above}\n(allow file-read* file-write* (subpath "{d}") (subpath "{temps[name]}"))')
        monkeypatch.setattr(ossandbox, "clean_env", lambda: {**plain_env(), "DIRHELPER_USER_DIR_SUFFIX": names[name]})
        own, sh, t0, out = _files(d), _files(shared), time.time(), []
        proc = ossandbox.launch(ask, [exe.parent], exe.parent, stderr=subprocess.PIPE)
        errors = threading.Thread(target=lambda: out.append(proc.stderr.read()), daemon=True)      # or a full pipe would stop it
        errors.start()
        killer = threading.Timer(75, proc.kill)
        killer.start()
        listing = proc.stdout.read()
        killer.cancel()
        errors.join(5)
        report(f"sandbox, folder {name}", time.time() - t0, (listing + b"\n" + b"".join(out)).decode("utf-8", "replace"), d, own, sh)
    try:
        for n in ("master", "empty"):
            where[n].mkdir(mode=0o700)
        for d in temps.values():
            d.mkdir(mode=0o700)
        asked = subprocess.run([sys.executable, "-c", "import ctypes; b = ctypes.create_string_buffer(1024); ctypes.CDLL(None).confstr(65538, b, 1024); print(b.value.decode())"],
                               capture_output=True, text=True, env={**os.environ, "DIRHELPER_USER_DIR_SUFFIX": names["master"]}).stdout.strip()
        print("\nMACOS-PRIVATE-CACHE redirected: " + json.dumps(asked.rstrip("/").endswith(names["master"])))
        outside("master")                    # Shanidar fills it: no model, no job
        outside("master")
        for n in ("copy", "copy2"):          # every start gets a fresh copy
            t0 = time.time()
            shutil.copytree(where["master"], where[n])
            print(f"\nMACOS-PRIVATE-CACHE copying took {time.time() - t0:.2f} s")
            inside(n)
        inside("empty")                      # and what it is without a master: compile once ...
        inside("empty")                      # ... then not again
    finally:
        for d in (*where.values(), *temps.values()):
            shutil.rmtree(d, ignore_errors=True)
    print("\nMACOS-REFUSED " + _mac_refused("6m"))


def test_the_check_itself_sees_files_and_full_folders(tmp_path):
    """selftest.py without a sandbox: everything is open, and it must say so for a file and for a folder, not for an empty one."""
    (tmp_path / "empty").mkdir()
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "a.txt").write_text("x")
    closed = [str(tmp_path / n) for n in ("full/a.txt", "full", "empty", "missing")]
    out = subprocess.run([sys.executable, "-I", "-S", str(ossandbox.PKG / "selftest.py"), json.dumps(closed), closed[0], "1"],
                         capture_output=True, text=True, timeout=60, env={**os.environ, ossandbox.ENV_MARKER: "1"})
    res = json.loads(out.stdout)
    assert res["environment"] is True
    assert res["opened"] == [0, 1] and res["read_outside"] is True and res["read_model"] is True


def test_selftest_fails_closed(monkeypatch):
    assert _selftest_with(monkeypatch, FakeProc(b""))[0]["ok"] is False                       # no answer
    assert _selftest_with(monkeypatch, FakeProc(b"not json\n"))[0]["ok"] is False             # garbage
    res, _ = _selftest_with(monkeypatch, exc=ossandbox.SandboxUnavailable("no bwrap"))
    assert res == {**res, "ok": False, "reason": "no bwrap"}
    monkeypatch.setattr(ossandbox, "SELFTEST_TIMEOUT_S", 0.3)
    hung = FakeProc(b'{"internet": false}', block=True)
    res, _ = _selftest_with(monkeypatch, hung)
    assert res["ok"] is False and hung.killed                        # never waits forever on the sandbox


def test_status_reuses_a_recent_result_and_reruns_a_stale_one(monkeypatch):
    runs = []
    monkeypatch.setattr(ossandbox, "selftest", lambda: runs.append(1) or {"ok": True, "at": time.time()})
    assert REAL_STATUS(run_if_stale=False) == {"ok": False, "reason": "not checked yet"} and not runs
    saved = {"ok": True, "at": time.time(), "version": ossandbox.SELFTEST_VERSION}
    (store.HOME / "ai-sandbox.json").write_text(json.dumps(saved))
    assert REAL_STATUS()["ok"] and not runs
    (store.HOME / "ai-sandbox.json").write_text(json.dumps({**saved, "at": time.time() - 8 * 86400}))
    assert REAL_STATUS()["ok"] and runs == [1]
    # a pass from before a check was added doesn't count: this PC never ran that check
    old = {k: v for k, v in saved.items() if k != "version"}
    (store.HOME / "ai-sandbox.json").write_text(json.dumps(old))
    assert REAL_STATUS(run_if_stale=False)["ok"] is False
    assert REAL_STATUS()["ok"] and runs == [1, 1]
    monkeypatch.setattr(ossandbox, "selftest", lambda: 1 / 0)
    (store.HOME / "ai-sandbox.json").write_text("{broken")
    assert REAL_STATUS()["ok"] is False                              # never raises


# ---------- no model engine without its program (here, because CI runs this file on macOS too) ----------
STARTER = """
import subprocess, sys, threading, time
from shanidar.runner import together
def start():
    global engine
    engine = subprocess.Popen(["sleep", "120"])
    together.end_with_this_process(engine)
t = threading.Thread(target=start); t.start(); t.join()        # the thread that started it is gone, the program isn't
print(engine.pid, flush=True)
if sys.stdin.readline().strip() == "end the engine":
    engine.terminate()
    print(engine.wait(5), flush=True)
    sys.stdin.readline()
"""


def _alive(pid: int) -> bool:
    import psutil
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.mark.skipif(sys.platform == "win32", reason="Linux and macOS; Windows does it with a job object")
@pytest.mark.parametrize("how", ["killed", "engine ends first"])
def test_an_engine_never_outlives_its_program(how):
    import psutil
    p = subprocess.Popen([sys.executable, "-c", STARTER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        engine = int(p.stdout.readline())
        watcher = [c for c in psutil.Process(p.pid).children() if c.pid != engine]
        assert len(watcher) == 1
        time.sleep(1)
        assert _alive(engine)                                        # the end of the starting thread changes nothing
        if how == "killed":
            p.kill()
        else:
            p.stdin.write("end the engine\n")
            p.stdin.flush()
            assert int(p.stdout.readline()) == -15                   # ended by us, normally
        for _ in range(50):
            if not _alive(engine) and not _alive(watcher[0].pid):
                break
            time.sleep(0.1)
        assert not _alive(engine) and not _alive(watcher[0].pid)     # and the watcher doesn't stay behind either
        assert p.poll() is None or how == "killed"
    finally:
        p.kill()


# ---------- the engine ----------
def test_engine_refuses_without_a_passed_selftest():
    e = os_engine.OsSandboxEngine()
    with pytest.raises(eng.EngineError, match="isn't ready"):
        e._start("gemma3:4b")


def test_engine_spawns_the_broker_in_the_sandbox(monkeypatch, tmp_path):
    seen = {}

    class FakeTunnel:
        def __init__(self, w, r):
            self.url, self.errors, self.exit_code = "http://127.0.0.1:5555", ["x"], None
            self.device_lines = ["d"]

        def close(self):
            seen["tunnel_closed"] = True

    def fake_launch(command, read_only, cwd, writable=None):
        seen.update(command=command, read_only=read_only)
        return types.SimpleNamespace(stdin=None, stdout=None, poll=lambda: None, close=lambda: seen.update(closed=1))
    monkeypatch.setattr(ossandbox, "SYSTEM", "linux")
    monkeypatch.setattr(ossandbox, "launch", fake_launch)
    monkeypatch.setattr(relay, "Tunnel", FakeTunnel)
    e = os_engine.OsSandboxEngine()
    exe, models = tmp_path / "bin" / "llama-server", tmp_path / "models" / "gemma"
    proc, url = e._spawn([str(exe), "-m", str(models / "m.gguf"), "--host", "127.0.0.1", "--port", "8123"],
                         exe, 8123, [models])
    assert url == "http://127.0.0.1:5555" and e.errors == ["x"] and e.device_lines == ["d"]
    cmd = seen["command"]
    assert cmd[1:4] == ["-I", "-S", str(ossandbox.PKG / "broker.py")]
    assert cmd[4:] == [str(exe), "-m", str(models / "m.gguf")]                 # no --host/--port: the broker sets them
    assert exe.parent in seen["read_only"] and models in seen["read_only"]
    proc.terminate()
    assert seen.get("tunnel_closed") and seen.get("closed")


def test_engine_on_macos_runs_llama_server_directly(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(ossandbox, "SYSTEM", "darwin")
    log = [b"load_backend: loaded Metal backend\n", b"ggml_metal_device_init: GPU name:   Apple M1 (Metal)\n",
           b"srv  load_model: error: failed to load something\n", b"main: model loaded\n"]
    monkeypatch.setattr(ossandbox, "launch", lambda c, ro, cwd, writable=None, stderr=None: seen.update(
        c=c, stderr=stderr) or types.SimpleNamespace(poll=lambda: None, stderr=iter(log)))
    monkeypatch.setattr(os_engine.together, "end_with_this_process", lambda proc: seen.update(watched=proc))
    exe = tmp_path / "llama-server"
    e = os_engine.OsSandboxEngine()
    _, url = e._spawn([str(exe), "--port", "8124"], exe, 8124, [])
    assert seen["watched"].stderr is not None                        # it ends with the worker, also if that is force-killed
    assert url == "http://127.0.0.1:8124" and seen["c"] == [str(exe), "--port", "8124"]
    assert seen["stderr"] == subprocess.PIPE
    deadline = time.time() + 5
    while (not e.errors or len(e.device_lines) < 2) and time.time() < deadline:
        time.sleep(0.01)
    assert list(e.device_lines) == ["load_backend: loaded Metal backend",
                                    "ggml_metal_device_init: GPU name:   Apple M1 (Metal)"]
    assert list(e.errors) == ["srv  load_model: error: failed to load something"]   # nothing else is kept


# ---------- worker caps ----------
def _caps(monkeypatch, ok, models=("gemma3:4b",), base=None):
    monkeypatch.setattr(ossandbox, "status", lambda run_if_stale=True: {"ok": ok})
    monkeypatch.setattr(store, "list_models", lambda: [{"name": m} for m in models])
    caps = dict(base or {"accelerator": "cuda"})
    probe.ai_sandbox_caps(caps)
    return caps


def test_caps_os_sandbox_when_the_selftest_passed(monkeypatch):
    monkeypatch.setattr(store, "pick_backend", lambda: "cuda")
    c = _caps(monkeypatch, True)
    assert c["isolation_ai"] == "os-sandbox"
    assert c["ai_sandbox"] == {"kind": "os-sandbox", "models": ["gemma3:4b"], "gpu": True}


def test_caps_fall_back_to_the_vm_sandbox_or_none(monkeypatch):
    vm = {"accelerator": "cuda", "sandbox_engine": {"backend": "cuda", "models": ["qwen3:4b"]}}
    assert _caps(monkeypatch, False, base=vm)["ai_sandbox"] == {"kind": "vm", "models": ["qwen3:4b"], "gpu": False}
    c = _caps(monkeypatch, False)
    assert c["isolation_ai"] == "none" and "ai_sandbox" not in c
    assert _caps(monkeypatch, True, models=())["isolation_ai"] == "none"         # no model: nothing to offer
    monkeypatch.setenv("SHANIDAR_AI_SANDBOX", "off")
    assert _caps(monkeypatch, True)["isolation_ai"] == "none"                    # the owner switched it off


# ---------- scheduling ----------
OS_CAPS = {"job_types": ["chat", "run_python"], "models": ["gemma3:4b"], "vram_gb": 8, "ram_gb": 16,
           "gpu_name": "RTX", "isolation": "container", "isolation_ai": "os-sandbox",
           "ai_sandbox": {"kind": "os-sandbox", "models": ["gemma3:4b"], "gpu": True}}


def test_others_ai_jobs_may_use_the_os_sandbox():
    assert scheduler.can_answer("chat", "gemma3:4b", OS_CAPS, False, False)
    assert scheduler.can_answer("embed", "gemma3:4b", OS_CAPS, False, False)
    assert not scheduler.can_answer("chat", "hermes3:8b", OS_CAPS, False, False)              # not in the sandbox
    assert not scheduler.can_answer("chat", "gemma3:4b", {**OS_CAPS, "isolation_ai": "none"}, False, False)
    mismatch = {**OS_CAPS, "ai_sandbox": {**OS_CAPS["ai_sandbox"], "kind": "vm"}}
    assert not scheduler.can_answer("chat", "gemma3:4b", mismatch, False, False)
    w = {"id": 1, "state": "online", "caps": OS_CAPS, "trusted": False, "owner_user_id": 7}
    job = {"type": "chat", "user_id": 8, "requirements": {"model": "gemma3:4b"}}
    assert scheduler.feasible(job, w) == (True, "ok")


def test_code_jobs_still_need_a_vm_on_a_volunteers_pc():
    w = {"id": 1, "state": "online", "caps": OS_CAPS, "trusted": False, "owner_user_id": 7}
    job = {"type": "run_python", "user_id": 8, "requirements": {"isolation": "vm"}}
    ok, why = scheduler.feasible(job, w)
    assert not ok and "VM sandbox" in why
    assert scheduler.feasible({**job, "user_id": 7}, w)[0]                           # own PC: as before


# ---------- routing on the worker ----------
def test_routing_picks_the_os_sandbox_and_stops_the_others(monkeypatch):
    stopped = []
    plain = types.SimpleNamespace(stop=lambda: stopped.append("shanidar"))
    monkeypatch.setattr(eng, "_ENGINE", plain)
    monkeypatch.setattr(sandbox, "_SANDBOX", types.SimpleNamespace(stop=lambda: stopped.append("docker")))
    ctx = types.SimpleNamespace(needs_vm_here=True, caps=OS_CAPS, limits=None)
    e, where = runners.model_engine(ctx)
    assert where == "os-sandbox" and isinstance(e, os_engine.OsSandboxEngine)
    assert sorted(stopped) == ["docker", "shanidar"]                                   # one model at a time
    own = types.SimpleNamespace(needs_vm_here=False, caps=OS_CAPS, limits=None)
    monkeypatch.setattr(sandbox, "_SANDBOX", None)
    monkeypatch.setattr(eng, "_ENGINE", None)
    assert runners.model_engine(own)[1] == "shanidar"                                  # owner's own job: plain engine
    vm = types.SimpleNamespace(needs_vm_here=True, caps={**OS_CAPS, "isolation_ai": "vm"}, limits=None)
    monkeypatch.setattr(sandbox, "sandbox", lambda caps, limits=None: "docker-engine")
    assert runners.model_engine(vm) == ("docker-engine", "sandbox")


def test_readiness_with_the_os_sandbox():
    st = sandbox.readiness(None, ["gemma3:4b"], os_sandbox={"ok": True})
    assert st["ready"] and st["isolation"] == "os-sandbox" and "in the OS sandbox, using gemma3:4b" in st["reason"]
    assert sandbox.readiness(None, [], os_sandbox={"ok": True})["missing"] == "model"
    assert sandbox.readiness(None, ["gemma3:4b"], os_sandbox={"ok": False})["missing"] == "docker"


# ---------- live, on this OS (opt-in: changes folder permissions) ----------
@pytest.fixture()
def real_home(monkeypatch):
    """Like a real worker: Shanidar's folder (and so the canary) inside the user's home, which the sandbox hides.
    (The other canary goes where the self-test puts it: outside the home folder.)"""
    import shutil
    import uuid
    home = Path.home() / f".shanidar-sandbox-test-{uuid.uuid4().hex[:8]}"
    home.mkdir()
    monkeypatch.setattr(store, "HOME", home)
    yield home
    for _ in range(40):         # Windows keeps a stopped llama-server's files locked for a moment
        shutil.rmtree(home, ignore_errors=True)
        if not home.exists():
            break
        time.sleep(0.25)


@pytest.mark.skipif(not LIVE, reason="set SHANIDAR_LIVE_SANDBOX=1 to run the real OS sandbox self-test")
def test_live_selftest_proves_the_sandbox_closed(real_home):
    res = ossandbox.selftest()
    assert res["ok"], (res, _mac_refused() if ossandbox.SYSTEM == "darwin" else "")
    inside = {"inbound": True, "other_programs": False} if ossandbox.SYSTEM == "darwin" else {"loopback_inside": True, "spawn_child": True}
    assert res["checks"] == {"internet": False, "host_loopback": False, "read_outside": False, "environment": False, "read_model": True,
                             **inside}


@pytest.mark.skipif(not LIVE or ossandbox.SYSTEM == "darwin", reason="live broker test (Windows/Linux)")
def test_live_broker_inside_the_sandbox(real_home):
    """The relay through the REAL sandbox: a fake llama-server (Python) answers HTTP from inside it."""
    folder = store.HOME / "fake-llama"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "fake_llama.py").write_text(FAKE_SERVER)
    py = str(ossandbox.python_exe())
    proc = ossandbox.launch([py, "-I", "-S", str(ossandbox.PKG / "broker.py"), py, str(folder / "fake_llama.py")],
                            [folder, *ossandbox.own_folders()], folder)
    tunnel = relay.Tunnel(proc.stdin, proc.stdout)
    try:
        try:
            r = _get(tunnel.url + "/live", tries=20, tunnel=tunnel)
        except AssertionError as e:
            raise AssertionError(f"{e}; sandboxed process exit code: {proc.poll()}") from None
        assert r.text == "hello /live" * 2000
    finally:
        tunnel.close()
        (getattr(proc, "close", None) or proc.kill)()


def test_worker_status_explains_why_the_os_sandbox_is_off(monkeypatch):
    from shanidar.cli import worker_cmd
    monkeypatch.setattr(ossandbox, "SYSTEM", "linux")
    monkeypatch.setattr(ossandbox, "linux_problem", lambda: "this system (e.g. Ubuntu 24.04+) restricts ... AppArmor")
    line = worker_cmd.ai_jobs_line({}, docker=None)
    assert "AI jobs from others: no" in line and "OS sandbox (AI jobs, full GPU): not in use" in line
    assert "AppArmor" in line
    monkeypatch.setattr(ossandbox, "status", lambda run_if_stale=True: {"ok": True})
    monkeypatch.setattr(store, "list_models", lambda: [{"name": "gemma3:4b"}])
    assert worker_cmd.ai_jobs_line({}, docker=None).startswith("AI jobs from others: yes - ready: answers others' "
                                                               "AI jobs in the OS sandbox")


def test_code_on_a_volunteers_pc_never_gets_the_gpu():
    """WSL2 GPU-PV / nvproxy / Venus would hand strangers' code the host GPU driver: not approved, so CPU-only."""
    caps = {**OS_CAPS, "job_types": ["batch"], "isolation": "vm", "docker_gpu": True}
    w = {"id": 1, "state": "online", "caps": caps, "trusted": False, "owner_user_id": 7}
    job = {"type": "batch", "user_id": 8, "requirements": {"isolation": "vm", "needs_gpu": True}}
    ok, why = scheduler.feasible(job, w)
    assert not ok and "CPU-only" in why
    assert scheduler.feasible({**job, "requirements": {"isolation": "vm"}}, w)[0]          # CPU code: fine
    assert scheduler.feasible(job, {**w, "trusted": True})[0]                              # trusted PC: GPU ok
    assert scheduler.feasible({**job, "user_id": 7}, w)[0]                                 # own PC: GPU ok
    plain = {**job, "requirements": {"needs_gpu": True}}                                   # not VM-only code
    assert scheduler.feasible(plain, w)[0]


def test_worker_status_says_plainly_when_strangers_code_can_use_the_gpu():
    from shanidar.cli import worker_cmd
    from shanidar.worker.limits import Limits
    line = worker_cmd.gpu_code_line({}, Limits(), docker={"docker_gpu": True})
    assert "can use your NVIDIA GPU" in line and "not a documented security boundary" in line
    assert '"use_gpu": false' in line
    assert worker_cmd.gpu_code_line({}, Limits(use_gpu=False), docker={"docker_gpu": True}) is None
    assert worker_cmd.gpu_code_line({"trusted": True}, Limits(), docker={"docker_gpu": True}) is None
    assert worker_cmd.gpu_code_line({}, Limits(), docker={"docker_gpu": False}) is None
    assert worker_cmd.gpu_code_line({}, Limits(), docker=None) is None


@pytest.mark.skipif(not LIVE or ossandbox.SYSTEM != "darwin", reason="live llama-server in sandbox-exec (macOS)")
def test_live_llama_server_in_the_macos_sandbox(real_home, monkeypatch):
    """The pinned macOS llama-server and a tiny model, inside sandbox-exec: does it answer, and on which device?
    The engine falls back to the CPU by itself if Metal fails, and "backend" is only what it asked for. So when it
    says metal, llama.cpp's own log must name the GPU it uses (log level 4: only here, never for jobs)."""
    import collections
    from shanidar.runner import chat
    res = ossandbox.selftest()
    assert res["ok"], res
    monkeypatch.setattr(ossandbox, "status", lambda run_if_stale=True: res)
    store.pull("smollm2:135m")
    monkeypatch.setenv("LLAMA_ARG_LOG_VERBOSITY", "4")
    e = os_engine.OsSandboxEngine(idle_s=0)
    e.device_lines = collections.deque(maxlen=2000)       # level 4 is chatty: keep the early device lines too
    try:
        t0 = time.time()
        try:
            url = e.ensure("smollm2:135m")
        except eng.EngineError as err:
            raise AssertionError(f"{err}\n{list(e.device_lines)}\n{_mac_refused()}") from None
        load_s = round(time.time() - t0, 1)
        out = chat.stream_chat(url, "smollm2:135m", {"messages": [{"role": "user", "content": "Name one colour."}],
                                                      "options": {"num_predict": 16, "temperature": 0}}, lambda s: None)
        st = e.status()
        lines = list(e.device_lines)
        offload = [ln for ln in lines if "using device" in ln.lower() or "layers to gpu" in ln.lower()]
        report = {"backend": st.get("backend"), "note": st.get("note"), "load_s": load_s, "tokens_per_s": out.get("tokens_per_s"),
                  "offload": offload, "metal_lines": lines[:15], "errors": list(e.errors),
                  "answer": out["message"]["content"].strip()[:60]}
        print("\nMACOS-SANDBOX-REPORT " + json.dumps(report))
        assert report["answer"], report
        # closing more files must not quietly cost people their graphics card
        if report["backend"] != "metal" or not _on_gpu(lines):
            pytest.fail(f"not on the Metal GPU: {report}\n{_mac_refused()}")
    finally:
        e.stop()


def _mac_refused(last: str = "3m") -> str:
    """What sandbox-exec refused in the last minutes, from macOS's own log: says which rule is missing."""
    r = subprocess.run(["/usr/bin/log", "show", "--last", last, "--style", "compact", "--predicate",
                        'eventMessage CONTAINS "deny(1)" AND (eventMessage CONTAINS "llama" OR eventMessage CONTAINS "python")'],
                       capture_output=True, text=True, timeout=120)
    return "refused by the sandbox:\n" + "\n".join(sorted({ln.split("Sandbox: ")[-1] for ln in r.stdout.splitlines()})[:60])


def _on_gpu(lines: list[str]) -> bool:
    """Did llama.cpp put the whole model on a GPU? "offloaded 31/31 layers to GPU" alone proves nothing: it is printed
    even with no GPU at all (seen 2026-12-22 with the Vulkan driver hidden). It must also name a device."""
    import re
    m = re.search(r"offloaded (\d+)/(\d+) layers to GPU", " ".join(lines))
    return bool(m and m[1] == m[2] != "0" and any("using device" in ln for ln in lines))


def test_offloaded_layers_without_a_named_device_is_no_proof():
    offloaded = "I load_tensors: offloaded 31/31 layers to GPU"
    assert not _on_gpu([offloaded])
    assert _on_gpu(["I llama_prepare_model_devices: using device Vulkan0 (AMD Radeon(TM) Graphics)", offloaded])
    assert not _on_gpu(["using device Vulkan0", "I load_tensors: offloaded 0/31 layers to GPU"])


@pytest.mark.skipif(not LIVE or ossandbox.SYSTEM != "windows", reason="live Vulkan llama-server in an AppContainer")
def test_live_vulkan_in_the_windows_sandbox(real_home, monkeypatch):
    """The pinned Vulkan llama-server in the AppContainer, on every GPU it sees outside (AMD, Intel, NVIDIA). On a PC
    without one (CI) it must answer on the CPU and say so. Downloads about 210 MB."""
    from shanidar.runner import chat
    res = ossandbox.selftest()
    assert res["ok"], res
    monkeypatch.setattr(ossandbox, "status", lambda run_if_stale=True: res)
    monkeypatch.setenv("SHANIDAR_LLAMA_BACKEND", "vulkan")
    monkeypatch.setenv("LLAMA_ARG_LOG_VERBOSITY", "4")
    store.pull("smollm2:135m")

    def ask():
        e = os_engine.OsSandboxEngine(idle_s=0)
        try:
            url = e.ensure("smollm2:135m")
            out = chat.stream_chat(url, "smollm2:135m", {
                "messages": [{"role": "user", "content": "Name one colour."}],
                "options": {"num_predict": 16, "temperature": 0}}, lambda s: None)
            st = e.status()
            report = {"backend": st["backend"], "note": st["note"], "tokens_per_s": out.get("tokens_per_s"),
                      "device": list(e.device_lines), "answer": out["message"]["content"].strip()[:60]}
            print("\nVULKAN-SANDBOX-REPORT " + json.dumps(report))
            assert report["answer"], report
            return report
        finally:
            e.stop()
    devices = eng.Engine(idle_s=0).gpu_devices("vulkan")
    assert devices is not None
    for d in devices:
        monkeypatch.setenv("LLAMA_ARG_DEVICE", d)
        r = ask()
        assert r["backend"] == "vulkan" and _on_gpu(r["device"]) and f"using device {d} " in " ".join(r["device"]), r
    monkeypatch.delenv("LLAMA_ARG_DEVICE", raising=False)
    # the GPU driver out of reach: it must say CPU, not claim a GPU
    monkeypatch.setenv("VK_DRIVER_FILES", str(real_home / "none.json"))
    monkeypatch.setenv("VK_ICD_FILENAMES", str(real_home / "none.json"))
    r = ask()
    assert r["backend"] == "cpu" and "sees no vulkan GPU inside the sandbox" in r["note"], r


# ---------- "which GPUs does llama.cpp see in there?" ----------
def test_parse_devices():
    out = """load_backend: loaded Vulkan backend
Available devices:
  Vulkan0: AMD Radeon(TM) Graphics (8143 MiB, 7735 MiB free)
  Vulkan1: NVIDIA GeForce RTX 3070 Laptop GPU (8017 MiB, 7249 MiB free)
"""
    assert eng.parse_devices(out) == ["Vulkan0", "Vulkan1"]
    assert eng.parse_devices("Available devices:\n  (none)\n") == []
    assert eng.parse_devices("Available devices:\n") == []
    assert eng.parse_devices("") is None and eng.parse_devices("some crash") is None      # can't tell


@pytest.mark.parametrize("listing,backend", [
    ("Available devices:\n  Vulkan0: AMD Radeon\n", "vulkan"),
    ("Available devices:\n  (none)\n", "cpu"),            # llama.cpp would silently use the CPU: say so
    ("", "vulkan"),                                         # can't tell: the normal start (and its CPU retry) decides
])
def test_engine_never_claims_a_gpu_llama_cpp_cannot_see(monkeypatch, tmp_path, listing, backend):
    monkeypatch.setattr(ossandbox, "status", lambda run_if_stale=True: {"ok": True})
    monkeypatch.setattr(store, "installed", lambda n: {"files": [{"path": "m.gguf", "role": "model"}], "caps": []})
    monkeypatch.setattr(store, "pick_backend", lambda: "vulkan")
    monkeypatch.setattr(store, "server_binary", lambda b=None, progress=None: tmp_path / "llama-server")
    asked = []

    def fake_launch(command, read_only, cwd, writable=None, stderr=None):
        asked.append(command[1:])
        return types.SimpleNamespace(stdout=io.BytesIO(listing.encode()), kill=lambda: None)
    monkeypatch.setattr(ossandbox, "launch", fake_launch)
    monkeypatch.setattr(store, "nvidia_driver", lambda: None)       # an AMD or Intel PC (NVIDIA would fall back to CUDA)
    e = os_engine.OsSandboxEngine(idle_s=0)
    launched = []
    monkeypatch.setattr(e, "_launch", lambda name, meta, mf, mm, b, on_gpu: launched.append((b, on_gpu)))
    e._start("gemma3:4b")
    e._start("gemma3:4b")
    assert launched == [(backend, backend == "vulkan")] * 2
    assert asked == [["--list-devices"]]                    # asked inside the sandbox, and only once an hour
    assert (e.note is None) if backend == "vulkan" else "sees no vulkan GPU inside the sandbox" in e.note
    assert not eng.gpu_failures() and not eng.gpu_failures(eng.SANDBOX_FAILURES)   # a missing driver isn't remembered


def test_caps_do_not_advertise_a_gpu_the_sandbox_cannot_use(monkeypatch):
    monkeypatch.setattr(store, "pick_backend", lambda: "vulkan")
    seen = {}
    monkeypatch.setattr(os_engine.OsSandboxEngine, "gpu_devices", lambda self, b, download=True:
                        seen.update(download=download) or seen["devices"])
    for devices, gpu in ((["Vulkan0"], True), ([], False), (None, True)):
        seen["devices"] = devices
        assert _caps(monkeypatch, True, base={"accelerator": "vulkan"})["ai_sandbox"]["gpu"] is gpu
    assert seen["download"] is False                        # a probe never downloads the engine
    eng.remember_gpu_failure("gemma3:4b", "vulkan", "boom")                 # the owner's own engine: not the sandbox's
    assert _caps(monkeypatch, True, base={"accelerator": "vulkan"})["ai_sandbox"]["gpu"] is True
    eng.remember_gpu_failure("gemma3:4b", "vulkan", "boom", eng.SANDBOX_FAILURES)
    assert _caps(monkeypatch, True, base={"accelerator": "vulkan"})["ai_sandbox"]["gpu"] is False
    two = _caps(monkeypatch, True, models=("gemma3:4b", "qwen3:4b"), base={"accelerator": "vulkan"})
    assert two["ai_sandbox"]["gpu"] is True                 # one model still works on it


@pytest.fixture()
def both_engines(monkeypatch, tmp_path):
    """(sandboxed, owner's) engines with a GPU both can see; `broken` holds the ones whose GPU start fails."""
    monkeypatch.setattr(ossandbox, "status", lambda run_if_stale=True: {"ok": True})
    monkeypatch.setattr(store, "installed", lambda n: {"files": [{"path": "m.gguf", "role": "model"}], "caps": []})
    monkeypatch.setattr(store, "pick_backend", lambda: "vulkan")
    broken = set()

    def make(cls):
        e = cls(idle_s=0)
        e.ran = []
        monkeypatch.setattr(e, "gpu_devices", lambda b, download=True: ["Vulkan0"])

        def launch(name, meta, mf, mm, backend, on_gpu):
            if on_gpu and e in broken:
                raise eng.EngineError("failed to allocate")
            e.ran.append(backend)
        monkeypatch.setattr(e, "_launch", launch)
        return e
    return make(os_engine.OsSandboxEngine), make(eng.Engine), broken


@pytest.mark.parametrize("sandbox_fails", [True, False])
def test_a_gpu_failure_stays_with_the_engine_that_had_it(both_engines, sandbox_fails):
    boxed, own, broken = both_engines
    bad, good = (boxed, own) if sandbox_fails else (own, boxed)
    broken.add(bad)
    bad._start("gemma3:4b")
    good._start("gemma3:4b")
    assert bad.ran == ["cpu"] and good.ran == ["vulkan"] and good.note is None
    broken.clear()
    bad._start("gemma3:4b")
    assert bad.ran == ["cpu", "cpu"]                        # remembered, by the one that failed
    # each note names the command that clears ITS record
    assert ("shanidar sandbox check --retry-gpu" in bad.note) is sandbox_fails
    assert ("shanidar run gemma3:4b --retry-gpu" in bad.note) is not sandbox_fails
    assert ("inside the sandbox" in bad.note) is sandbox_fails


def test_an_existing_failure_file_still_counts_for_the_owners_engine_only(both_engines):
    boxed, own, _ = both_engines
    (store.HOME / "runner-gpu-failures.json").write_text(     # written before the records were split
        json.dumps({"gemma3:4b": {"backend": "vulkan", "error": "old driver", "at": 1}}))
    own._start("gemma3:4b")
    boxed._start("gemma3:4b")
    assert own.ran == ["cpu"] and "old driver" in own.note
    assert boxed.ran == ["vulkan"] and boxed.note is None


def test_each_retry_gpu_clears_its_own_record(monkeypatch, capsys):
    from shanidar.cli import main as cli
    from shanidar.runner import cli as runner_cli

    def fail_both():
        eng.remember_gpu_failure("gemma3:4b", "vulkan", "own")
        eng.remember_gpu_failure("gemma3:4b", "vulkan", "boxed", eng.SANDBOX_FAILURES)
    monkeypatch.setattr(probe, "docker_info", lambda: None)
    monkeypatch.setattr(ossandbox, "selftest", lambda: {"ok": True, "checks": {}})
    fail_both()
    cli.main(["sandbox", "check"])                          # only shows it
    assert "gemma3:4b (to try again: shanidar sandbox check --retry-gpu)" in capsys.readouterr().out
    assert eng.gpu_failures(eng.SANDBOX_FAILURES)
    cli.main(["sandbox", "check", "--retry-gpu"])
    assert "will try the GPU again in the OS sandbox: gemma3:4b" in capsys.readouterr().out
    assert not eng.gpu_failures(eng.SANDBOX_FAILURES) and eng.gpu_failures()["gemma3:4b"]["error"] == "own"
    with pytest.raises(SystemExit, match="goes with check"):
        cli.main(["sandbox", "status", "--retry-gpu"])
    fail_both()
    monkeypatch.setattr(store, "installed", lambda n: {"caps": []})
    monkeypatch.setattr(eng.Engine, "ensure", lambda self, m: "http://127.0.0.1:1")
    runner_cli.run("gemma3:4b", inp=io.StringIO("/exit\n"), out=io.StringIO(), retry_gpu=True)
    assert not eng.gpu_failures() and eng.gpu_failures(eng.SANDBOX_FAILURES)["gemma3:4b"]["error"] == "boxed"


@pytest.mark.parametrize("system,packaged", [("linux", False), ("windows", False), ("linux", True), ("windows", True)])
def test_the_selftest_and_the_engine_get_the_same_folders(monkeypatch, tmp_path, system, packaged):
    """2026-12-22: on Linux the engine got only Python's bin folder, so the self-test passed and every real job failed."""
    from shanidar import frozen
    monkeypatch.setattr(ossandbox, "SYSTEM", system)
    monkeypatch.setattr(frozen, "packaged", lambda: packaged)
    seen = []

    def fake_launch(command, read_only, cwd, writable=None, stderr=None):
        seen.append([Path(p) for p in read_only])
        raise ossandbox.SandboxUnavailable("only looking")
    monkeypatch.setattr(ossandbox, "launch", fake_launch)
    monkeypatch.setattr(ossandbox, "_outside_folders", lambda: [tmp_path])
    ossandbox.selftest()
    exe = tmp_path / "llama-server"
    with pytest.raises(ossandbox.SandboxUnavailable):
        os_engine.OsSandboxEngine(idle_s=0)._spawn([str(exe)], exe, 1, [])
    own = ossandbox.own_folders()
    assert all(f in seen[0] and f in seen[1] for f in own)
    library = own[0] / ("Lib" if system == "windows" else "lib")
    if not packaged and system == ossandbox.platform.system().lower():
        assert (library / "os.py").exists() or list(library.glob("python3*/os.py"))              # the library is really in there
    if packaged:
        assert own[0] == ossandbox.python_exe().parent == Path(sys.executable).resolve().parent       # never a folder above it


@pytest.mark.skipif(not LIVE or ossandbox.SYSTEM != "linux", reason="live llama-server in bubblewrap (Linux)")
def test_live_llama_server_in_the_linux_sandbox(real_home, monkeypatch):
    """The pinned engine and a tiny model, on the CPU, through the real bubblewrap and the relay. Downloads about 170 MB."""
    from shanidar.runner import chat
    res = ossandbox.selftest()
    assert res["ok"], res
    monkeypatch.setattr(ossandbox, "status", lambda run_if_stale=True: res)
    monkeypatch.setenv("SHANIDAR_LLAMA_BACKEND", "cpu")
    store.pull("smollm2:135m")
    e = os_engine.OsSandboxEngine(idle_s=0)
    try:
        out = chat.stream_chat(e.ensure("smollm2:135m"), "smollm2:135m", {
            "messages": [{"role": "user", "content": "Name one colour."}], "options": {"num_predict": 8, "temperature": 0}}, lambda s: None)
        assert out["message"]["content"].strip()
    finally:
        e.stop()


def test_nothing_inside_the_sandbox_opens_nul():
    """Windows Server denies opening NUL inside an AppContainer (CI, 2026-12-22): the broker and the self-test
    start children with pipes only. A unit test can't reproduce that denial on Windows 11, so guard the source."""
    for name in ("broker.py", "selftest.py"):
        tree = ast.parse((ossandbox.PKG / name).read_text(encoding="utf-8"))
        used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        assert not used & {"DEVNULL", "devnull"}, name
