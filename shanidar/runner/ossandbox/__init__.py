"""The OS sandbox for AI jobs: Shanidar's own pinned llama-server, on a volunteer's PC, with the full GPU.

Used ONLY for AI jobs (chat, embeddings, Knowledge, agents' model calls), which run nothing but the pinned,
sha256-checked llama-server on a sha256-checked model. Code jobs (Run Python, plugins, Labs) still need the VM
sandbox. Strong, but weaker than a VM: it shares the PC's kernel and GPU driver, so a bug there could let a job out.

  Windows  AppContainer with no capabilities + a job object (windows.py). No admin rights.
  Linux    bubblewrap: own empty network namespace, own PID/IPC/UTS namespaces, only the system's programs, libraries
           and drivers and the needed folders mounted, read-only, /dev/dri (and NVIDIA/AMD compute devices) passed in.
           Landlock and a seccomp filter are NOT added yet.
  macOS    sandbox-exec profile: no outgoing network at all, only accepting the worker's connection on localhost;
           reads only macOS's own libraries and the needed folders; writes nothing.

On Linux and macOS reading is closed by default: a folder nobody thought of (another disk, a USB stick, the temp folder) is
closed too. On Windows an AppContainer has the same rule, but see docs/isolation.md for disks without access lists.

On Windows and Linux the worker reaches llama-server through broker.py over pipes, because the sandbox can't be
reached over the network at all. Before anyone's job uses the sandbox, selftest.py runs inside it and must show:
no internet, no way to the worker's own ports, no reading outside the allowed folders (in the home folder and elsewhere), and the model readable.
If that can't be shown, this PC takes no AI jobs from others (fail closed).
"""
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

from shanidar import frozen
from shanidar.runner import gguf, store

PKG = Path(__file__).resolve().parent
SYSTEM = platform.system().lower()
SELFTEST_TTL_S = 7 * 86400
SELFTEST_VERSION = 7        # raise it when the checks change: a pass saved by an older version no longer counts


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


# All of the system a sandboxed process gets to see: programs, libraries, drivers and what is needed to find them. NOT the rest of
# /etc, and not /run: the PC's service sockets are there (Docker's, for example), and a socket works even on a read-only mount.
LINUX_SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/nix/store", "/run/opengl-driver",
                "/opt/rocm", "/opt/amdgpu", "/sys",
                "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/alternatives", "/etc/vulkan", "/etc/glvnd",
                "/etc/drirc", "/etc/nvidia", "/etc/OpenCL", "/etc/localtime")


def _system_mounts() -> list[str]:
    args = []
    for p in LINUX_SYSTEM:
        if os.path.islink(p) and p.count("/") == 1:       # /bin -> usr/bin on most systems: the same link inside
            args += ["--symlink", os.readlink(p), p]
        elif os.path.exists(p):
            args += ["--ro-bind", p, p]
    return args


def bwrap_args(command: list[str], read_only: list[Path], devices: list[str], home: Path) -> list[str]:
    """bubblewrap command line. It starts from an empty file system: only what is listed here exists inside."""
    args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", *_system_mounts(),
            "--tmpfs", "/tmp", "--tmpfs", "/var/tmp",
            "--proc", "/proc", "--dev", "/dev"]
    if home and str(home) != "/":
        args += ["--tmpfs", str(home)]                    # an empty one, for programs that expect a home folder
    for p in read_only:
        args += ["--ro-bind", str(p), str(p)]
    for d in devices:
        args += ["--dev-bind", d, d]                  # the GPU (render node, AMD compute, NVIDIA)
    return args + ["--", *command]


def linux_problem() -> str | None:
    """Why bubblewrap can't work here, in words for the PC's owner (we never ask them to weaken their system)."""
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
# All of macOS a sandboxed process gets to read: its libraries, frameworks, graphics drivers and time zones. /System is not opened
# whole, because /System/Volumes/Data is a second way to everybody's files.
MACOS_SYSTEM = ("/System/Library", "/System/Cryptexes", "/System/Volumes/Preboot/Cryptexes", "/System/iOSSupport", "/usr/lib", "/usr/share",
                "/Library/Apple", "/Library/GPUBundles", "/private/var/db/dyld", "/private/var/db/timezone", "/dev/fd")
MACOS_FILES = ("/", "/dev/null", "/dev/zero", "/dev/random", "/dev/urandom", "/dev/dtracehelper", "/dev/autofs_nowait",
               "/private/etc/localtime")
MACOS_LINKS = ("/etc", "/tmp", "/var", "/private", "/private/etc", "/private/var", "/private/var/db")


# Other programs of this Mac: which ones run, how they were started and their environment variables (people keep keys there). Two
# ways lead to them, process-info and sysctl (kern.proc.*, kern.procargs2.*), and each needs its own rule (tried on a Mac in CI,
# 2026-12-24, with Metal still working). Only looking at itself is allowed, and only itself can be ended.
MACOS_OTHER_PROGRAMS = """(deny process-info*)
(allow process-info* (target self))
(deny sysctl-read (sysctl-name-prefix "kern.proc"))
(deny signal)
(allow signal (target self))"""


def _homebrew(read_only: list[Path]) -> list[Path]:
    """Homebrew's Python loads libraries from Homebrew's other programs. They are opened only if that is the Python in use."""
    roots = {p for own in read_only for p in own.parents if str(p) in ("/opt/homebrew", "/usr/local") and p / "Cellar" in own.parents}
    return [r / d for r in sorted(roots) for d in ("Cellar", "opt")]


def macos_profile(read_only: list[Path], writable: list[Path]) -> str:
    """Seatbelt profile (the later rule wins): no outgoing network at all (also not to this Mac's own services), only accepting
    the worker's connection on localhost. Every file is closed, then macOS's own libraries and the listed folders are opened."""
    def rules(kind, paths):
        return "\n".join('  ({} "{}")'.format(kind, str(p).replace("\\", "\\\\").replace('"', '\\"')) for p in paths)
    # A program looks at the folders above itself to find out where it is. It may see THAT they exist (type, size, dates), one by
    # one, but not what is in them: no list of files, no contents. ("/" itself is listed: macOS programs don't start without it.)
    folders = [*read_only, *_homebrew(read_only)]
    above = sorted({*MACOS_LINKS, *(str(q) for p in folders for q in p.parents)} - {"/"})
    rw = f"(allow file-read* file-write*\n{rules('subpath', writable)})" if writable else ""
    return f"""(version 1)
(allow default)
(deny network*)
(allow network-bind (local ip "localhost:*"))
(allow network-inbound (local ip "localhost:*"))
(deny file-read*)
(allow file-read-metadata
{rules("literal", above)})
(allow file-read*
{rules("subpath", MACOS_SYSTEM)}
{rules("literal", MACOS_FILES)}
{rules("subpath", folders)})
(deny file-write*)
(allow file-write* (literal "/dev/null"))
{rw}
{MACOS_OTHER_PROGRAMS}
"""


# ---------- launching, per OS ----------
# The only environment variables of the worker that a sandboxed process gets: which graphics card to use and where its driver is.
# Everything else stays outside, because people keep keys and tokens in theirs. Our own settings (SHANIDAR_*) aren't read inside.
ENV_KEPT = {"CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "GGML_VK_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
            "HSA_OVERRIDE_GFX_VERSION", "ONEAPI_DEVICE_SELECTOR", "VK_ICD_FILENAMES", "VK_DRIVER_FILES", "MESA_VK_DEVICE_SELECT",
            "LLAMA_ARG_DEVICE", "LLAMA_ARG_LOG_VERBOSITY"}         # (the last one: only our live tests set it)
ENV_MARKER = "SHANIDAR_SANDBOX_TEST_MARKER"             # the self-test puts it in the worker's own environment


def clean_env() -> dict[str, str]:
    """The whole environment of a sandboxed process."""
    kept = {k: v for k, v in os.environ.items() if k.upper() in ENV_KEPT}
    if SYSTEM == "windows":
        root = os.environ.get("SystemRoot") or r"C:\Windows"
        kept["LOCALAPPDATA"] = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData/Local")    # Windows starts no AppContainer
        # without it, and gives the process its own empty folder in its place
        return {**kept, "SystemRoot": root, "windir": root, "SystemDrive": root[:2], "PATH": rf"{root}\System32;{root}"}
    if SYSTEM == "linux" and os.environ.get("LD_LIBRARY_PATH"):
        kept["LD_LIBRARY_PATH"] = os.environ["LD_LIBRARY_PATH"]             # some systems find the graphics driver through it
    # llama.cpp expects a home folder. This one is empty (Linux) or closed (macOS)
    return {**kept, "PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": "/tmp" if SYSTEM == "linux" else "/private/tmp", "LANG": "C.UTF-8"}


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
            return w.Sandboxed(command, str(cwd), clean_env())
        except w.SandboxUnavailable as e:
            raise SandboxUnavailable(str(e))
    if SYSTEM == "linux":
        why = linux_problem()
        if why:
            raise SandboxUnavailable(why)
        devices = [d for d in GPU_DEVICES if os.path.exists(d)]
        args = bwrap_args(command, read_only, devices, Path.home())
        return subprocess.Popen([shutil.which(args[0]) or args[0], *args[1:]], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=stderr, cwd=str(cwd), env=clean_env())
    if SYSTEM == "darwin":
        profile = macos_profile(read_only, [Path(p).resolve() for p in (writable or [])])
        return subprocess.Popen(["/usr/bin/sandbox-exec", "-p", profile, *command], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=stderr, cwd=str(cwd), env=clean_env())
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


CANARY = "Shanidar sandbox test: this must not be readable from the sandbox. You can delete this file."


def _outside_folders() -> list[Path]:
    """Folders outside the user's home where anyone on this PC may put a file."""
    if SYSTEM == "windows":
        return [Path(os.environ.get("PUBLIC") or r"C:\Users\Public"), Path(os.environ.get("ProgramData") or r"C:\ProgramData")]
    if SYSTEM == "darwin":
        return [Path("/private/tmp")]
    return [Path("/var/tmp"), Path("/tmp")]


def _sweep(place: Path) -> None:
    """Remove test files that an earlier self-test left because it was killed: only our own, known by name, age and their exact text."""
    try:
        for p in place.glob("shanidar-sandbox-canary-*.txt"):
            if not p.is_symlink() and time.time() - p.stat().st_mtime > 600 and p.stat().st_size < 200 and p.read_text() == CANARY:
                p.unlink()
    except (OSError, ValueError):
        pass                                             # another user's, for example: leave it


def _put_canaries() -> list[Path]:
    """Files the sandbox must not be able to read: next to the worker's settings, and outside the home folder. OSError if none can
    be put outside the home folder: then that part can't be shown, and the test fails."""
    first = store.HOME / "sandbox-canary.txt"
    first.write_text(CANARY)
    made = [first]
    try:
        wanted = [_outside_folders()]
        if SYSTEM == "darwin":
            wanted.append([Path(tempfile.gettempdir()).resolve()])        # this user's own temp folder, under /private/var/folders
        for places in wanted:
            for place in places:
                _sweep(place)
                try:
                    fd, name = tempfile.mkstemp(prefix="shanidar-sandbox-canary-", suffix=".txt", dir=place)
                except OSError:
                    continue
                made.append(Path(name))
                with os.fdopen(fd, "w") as f:
                    f.write(CANARY)
                break
            else:
                raise OSError("couldn't put a test file outside your home folder, so the sandbox can't be shown to be closed there")
        return made
    except BaseException:
        _remove(made)
        raise


def _remove(files: list[Path]) -> None:
    for p in files:
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass


def _must_stay_closed(canaries: list[Path], allowed: list[Path]) -> list[str]:
    """The canaries, and things that are on every PC of this kind and that the user can read (else they would prove nothing)."""
    folders = [Path(p).resolve() for p in allowed]
    above = {q for p in folders for q in p.parents}
    # macOS lets the sandbox see that these exist (macos_profile), so show that it can't list what is in them
    seen = [str(q) for q in sorted(above) if q != q.parent and not any(o == q or o in q.parents for o in [*folders, *_homebrew(folders)])]
    more = {"darwin": [*seen, "/private", "/private/var", "/Volumes", "/Users", "/private/etc/passwd", *(f"/System/Volumes/Data{p}" for p in canaries)],
            "linux": ["/etc/passwd", "/run/systemd", "/run/user", "/mnt", "/media", "/srv"]}.get(SYSTEM, [])
    if SYSTEM == "linux":       # a folder above an allowed one exists inside too, holding only that (Shanidar's folder on another disk)
        more = [p for p in more if p not in map(str, above)]
    return [*map(str, canaries), *(p for p in dict.fromkeys(more) if os.access(p, os.R_OK))]


def selftest(model_file: Path | None = None) -> dict:
    """Run selftest.py inside the sandbox. ok only if: no internet, no way to a port this worker listens on,
    no reading canary files outside the allowed folders (one in the home folder, one elsewhere), nothing of the worker's
    environment variables, on macOS no looking at or ending other programs either, the allowed file readable,
    and loopback working inside the sandbox (the broker reaches llama-server that way)."""
    allowed_dir = store.HOME / "sandbox-check"
    allowed_dir.mkdir(parents=True, exist_ok=True)
    allowed = allowed_dir / "allowed.txt"
    allowed.write_text("ok")
    canaries: list[Path] = []
    host = socket.socket()
    host.bind(("127.0.0.1", 0))
    host.listen(1)
    result = {"ok": False, "system": SYSTEM, "at": time.time(), "version": SELFTEST_VERSION}
    try:
        if SYSTEM == "windows":
            from shanidar.runner.ossandbox import windows
            windows.forget_grants()      # so a permission that got lost is put back before it is relied on
        os.environ[ENV_MARKER] = "this must not be visible in the sandbox"
        canaries = _put_canaries()
        folders = [*own_folders(), allowed_dir]
        closed = _must_stay_closed(canaries, folders)
        inbound = SYSTEM == "darwin"     # macOS: the worker connects straight to llama-server, no broker
        proc = launch([str(python_exe()), "-I", "-S", str(PKG / "selftest.py"), json.dumps(closed), str(allowed),
                       str(host.getsockname()[1]), *(["inbound", str(os.getpid())] if inbound else [])],
                      folders,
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
            opened = [closed[i] for i in checks.pop("opened", [])]
            result["checks"] = checks
            closed_ways = ("internet", "host_loopback", "read_outside", "environment", *(["other_programs"] if inbound else []))
            bad = [k for k in closed_ways if checks.get(k) is not False]        # not answered counts as open
            if bad:
                result["reason"] = "the sandbox is NOT closed: " + ", ".join(bad) + (f" ({', '.join(opened)})" if opened else "")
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
    except (SandboxUnavailable, OSError, ValueError, LookupError, TypeError, AttributeError, subprocess.SubprocessError) as e:
        result["reason"] = str(e)
    finally:
        host.close()
        os.environ.pop(ENV_MARKER, None)
        _remove(canaries)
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
