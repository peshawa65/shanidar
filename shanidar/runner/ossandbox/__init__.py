"""The OS sandbox for AI jobs: Shanidar's own pinned llama-server, on a volunteer's PC, with the full GPU.

Used ONLY for AI jobs (chat, embeddings, Knowledge, agents' model calls), which run nothing but the pinned,
sha256-checked llama-server on a sha256-checked model. Code jobs (Run Python, plugins, Labs) still need the VM
sandbox. Strong, but weaker than a VM: it shares the PC's kernel and GPU driver, so a bug there could let a job out.

  Windows  AppContainer with no capabilities + a job object (windows.py). No admin rights.
  Linux    bubblewrap: own empty network namespace, own PID/IPC/UTS namespaces, the home folders hidden, only the
           needed folders mounted read-only, /dev/dri (and NVIDIA/AMD compute devices) passed in. Landlock and a
           seccomp filter are NOT added yet.
  macOS    sandbox-exec profile: no outgoing network at all, only accepting the worker's connection on localhost;
           reads limited outside system folders; no writes outside its own folder. Metal works.

On Windows and Linux the worker reaches llama-server through broker.py over pipes, because the sandbox can't be
reached over the network at all. Before anyone's job uses the sandbox, selftest.py runs inside it and must show:
no internet, no way to the worker's own ports, no reading outside the allowed folders, and the model readable.
If that can't be shown, this PC takes no AI jobs from others (fail closed).
"""
import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

from shanidar import frozen
from shanidar.runner import gguf, store

PKG = Path(__file__).resolve().parent
SYSTEM = platform.system().lower()
SELFTEST_TTL_S = 7 * 86400
SELFTEST_VERSION = 3        # raise it when the checks change: a pass saved by an older version no longer counts


class SandboxUnavailable(Exception):
    pass


def python_exe() -> Path:
    """The base Python (its real folder, not a junction/symlink): the broker needs only the standard library."""
    if frozen.packaged():                    # this program plays Python inside the sandbox (shanidar/frozen.py)
        return Path(sys.executable).resolve()
    base = Path(sys.base_prefix).resolve()
    return base / ("python.exe" if SYSTEM == "windows" else "bin/python3")


def own_folders() -> list[Path]:
    """What every sandboxed process of ours needs to read besides the model and the engine: Python with its library, and the
    scripts here. The self-test and the engine both use this, so the test can't pass with folders the engine doesn't get."""
    exe = python_exe()
    return [exe.parent if SYSTEM == "windows" or frozen.packaged() else exe.parent.parent, PKG]


# ---------- Linux: bubblewrap ----------
APPARMOR_USERNS = Path("/proc/sys/kernel/apparmor_restrict_unprivileged_userns")
GPU_DEVICES = ("/dev/dri", "/dev/kfd", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools", "/dev/nvidia0",
               "/dev/nvidia1", "/dev/nvidia-modeset")


def bwrap_args(command: list[str], read_only: list[Path], devices: list[str], home: Path) -> list[str]:
    """bubblewrap command line: the system read-only, every home folder hidden, then only what's needed back."""
    args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL",
            "--ro-bind", "/", "/",                     # system libraries and drivers, read-only
            "--tmpfs", "/home", "--tmpfs", "/root", "--tmpfs", "/tmp", "--tmpfs", "/var/tmp",   # no one's files
            "--proc", "/proc", "--dev", "/dev"]
    if home and not str(home).startswith("/home/"):
        args += ["--tmpfs", str(home)]
    for p in read_only:
        args += ["--ro-bind", str(p), str(p)]
    for d in devices:
        args += ["--dev-bind", d, d]                  # the GPU (render node, AMD compute, NVIDIA)
    return args + ["--", *command]


def linux_problem() -> str | None:
    """Why bubblewrap can't work here, in words for the PC's owner (we never ask them to weaken their system)."""
    import shutil
    if not shutil.which("bwrap"):
        return "bubblewrap isn't installed (sudo apt install bubblewrap, or your distribution's package)"
    try:
        if APPARMOR_USERNS.read_text().strip() == "1":
            return ("this system (e.g. Ubuntu 24.04+) restricts unprivileged user namespaces with AppArmor, which "
                    "bubblewrap needs. Shanidar won't ask you to switch that protection off; this PC can still take "
                    "AI jobs from others through the Docker VM sandbox, or use only your own models")
    except OSError:
        pass
    return None


# ---------- macOS: sandbox-exec ----------
def macos_profile(read_only: list[Path], writable: list[Path], home: Path) -> str:
    """Seatbelt profile: no outgoing network at all (also not to this Mac's own services), only accepting the
    worker's connection on localhost; nothing in the user's home folder readable except what's listed."""
    ro = "\n".join(f'  (subpath "{p}")' for p in read_only)
    # A program started from inside the home folder looks at the folders above itself to find out where it is. It may see THAT they
    # exist (type, size, dates), one by one, but not what is in them: no list of files, no contents.
    above = sorted({str(q) for p in read_only for q in p.parents if q == home or home in q.parents})
    up = "\n".join(f'  (literal "{q}")' for q in above)
    up = f"(allow file-read-metadata\n{up})" if above else ""
    rw = "\n".join(f'  (subpath "{p}")' for p in writable)
    return f"""(version 1)
(allow default)
(deny network*)
(allow network-bind (local ip "localhost:*"))
(allow network-inbound (local ip "localhost:*"))
(deny file-read* (subpath "{home}"))
(allow file-read*
{ro})
{up}
(deny file-write*)
(allow file-write*
{rw}
  (subpath "/private/var/folders")
  (literal "/dev/null"))
"""


# ---------- launching, per OS ----------
def launch(command: list[str], read_only: list[Path], cwd: Path, writable: list[Path] | None = None,
           stderr=subprocess.DEVNULL):
    """Start `command` in this OS's sandbox. Returns a Popen-like object with stdin/stdout pipes (and stderr as
    asked, on Linux/macOS; on Windows the broker forwards error lines itself)."""
    read_only = [Path(p).resolve() for p in read_only]
    if SYSTEM == "windows":
        from shanidar.runner.ossandbox import windows as w
        try:
            _, sid = w.container_sid()
            for p in read_only:
                w.grant_read(sid, p)
            return w.Sandboxed(command, str(cwd))
        except w.SandboxUnavailable as e:
            raise SandboxUnavailable(str(e))
    if SYSTEM == "linux":
        why = linux_problem()
        if why:
            raise SandboxUnavailable(why)
        devices = [d for d in GPU_DEVICES if os.path.exists(d)]
        return subprocess.Popen(bwrap_args(command, read_only, devices, Path.home()), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=stderr, cwd=str(cwd))
    if SYSTEM == "darwin":
        profile = macos_profile(read_only, [Path(p).resolve() for p in (writable or [])], Path.home().resolve())
        return subprocess.Popen(["sandbox-exec", "-p", profile, *command], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=stderr, cwd=str(cwd))
    raise SandboxUnavailable(f"no OS sandbox for {SYSTEM}")


# ---------- the fail-closed self-test ----------
def _state_file() -> Path:
    return store.HOME / "ai-sandbox.json"


SELFTEST_TIMEOUT_S = 60


def _readline(proc, timeout: float) -> bytes:
    """One line from the sandboxed process, or b"" (and the process killed) if none comes in time."""
    out = []
    t = threading.Thread(target=lambda: out.append(proc.stdout.readline()), daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        proc.kill()
        return b""
    return out[0] if out else b""


def _check_inbound(proc, line: bytes) -> bytes:
    """macOS: connect to the port the sandboxed self-test listens on, then merge its second line into the first."""
    try:
        first = json.loads(line)
        if first.get("listen_port"):
            try:
                socket.create_connection(("127.0.0.1", first["listen_port"]), timeout=5).close()
            except OSError:
                pass
        second = _readline(proc, 15)
        first.update(json.loads(second) if second.strip() else {"inbound": False})
        first.pop("listen_port", None)
        return json.dumps(first).encode()
    except ValueError:
        return line


def selftest(model_file: Path | None = None) -> dict:
    """Run selftest.py inside the sandbox. ok only if: no internet, no way to a port this worker listens on,
    no reading a canary file outside the allowed folders, the allowed file readable, and loopback working inside
    the sandbox (the broker reaches llama-server that way)."""
    allowed_dir = store.HOME / "sandbox-check"
    allowed_dir.mkdir(parents=True, exist_ok=True)
    allowed = allowed_dir / "allowed.txt"
    allowed.write_text("ok")
    canary = store.HOME / "sandbox-canary.txt"            # next to the worker's settings: must stay unreadable
    canary.write_text("this must not be readable from the sandbox")
    host = socket.socket()
    host.bind(("127.0.0.1", 0))
    host.listen(1)
    result = {"ok": False, "system": SYSTEM, "at": time.time(), "version": SELFTEST_VERSION}
    try:
        if SYSTEM == "windows":
            from shanidar.runner.ossandbox import windows
            windows.forget_grants()      # so a permission that got lost is put back before it is relied on
        inbound = SYSTEM == "darwin"     # macOS: the worker connects straight to llama-server, no broker
        proc = launch([str(python_exe()), "-I", "-S", str(PKG / "selftest.py"), str(canary), str(allowed),
                       str(host.getsockname()[1]), *(["inbound"] if inbound else [])],
                      [*own_folders(), allowed_dir],
                      PKG, **({"stderr": subprocess.PIPE} if SYSTEM == "darwin" else {}))
        line = _readline(proc, SELFTEST_TIMEOUT_S)          # fail closed if the sandbox never answers
        if inbound and line.strip():
            line = _check_inbound(proc, line)
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        if hasattr(proc, "close"):
            proc.close()
        checks = json.loads(line) if line.strip() else None
        if checks is None:
            said = _readline(types.SimpleNamespace(stdout=proc.stderr, kill=proc.kill), 2) if SYSTEM == "darwin" and proc.stderr else b""
            result["reason"] = "the self-test produced no answer inside the sandbox" + (
                f" ({gguf.plain(said.decode('utf-8', 'replace').strip(), 200)})" if said.strip() else "")
        else:
            result["checks"] = checks
            bad = [k for k in ("internet", "host_loopback", "read_outside") if checks.get(k)]
            if bad:
                result["reason"] = "the sandbox is NOT closed: " + ", ".join(bad)
            elif not checks.get("read_model"):
                result["reason"] = "the sandbox can't read the model folder"
            elif inbound and not checks.get("inbound"):
                result["reason"] = ("the worker can't connect to a program listening inside the sandbox on this Mac, "
                                    "so it couldn't reach llama-server")
            elif not inbound and not checks.get("loopback_inside"):
                result["reason"] = ("programs inside the sandbox can't talk to each other over loopback on this PC, "
                                    "so the relay can't reach llama-server")
            elif not inbound and not checks.get("spawn_child"):
                result["reason"] = ("a program inside the sandbox can't start another one on this PC, so the relay "
                                    "can't start llama-server")
            else:
                result["ok"] = True
    except (SandboxUnavailable, OSError, ValueError, subprocess.SubprocessError) as e:
        result["reason"] = str(e)
    finally:
        host.close()
        canary.unlink(missing_ok=True)
    try:
        _state_file().write_text(json.dumps(result), encoding="utf-8")
    except OSError:
        pass
    return result


def status(run_if_stale: bool = True) -> dict:
    """The last self-test (re-run weekly, or when there's none). Never raises."""
    try:
        s = json.loads(_state_file().read_text(encoding="utf-8"))
        if s.get("version") == SELFTEST_VERSION and time.time() - s.get("at", 0) < SELFTEST_TTL_S:
            return s
    except (OSError, ValueError):
        pass
    if not run_if_stale:
        return {"ok": False, "reason": "not checked yet"}
    try:
        return selftest()
    except Exception as e:      # never let a probe crash the worker
        return {"ok": False, "reason": str(e)}
