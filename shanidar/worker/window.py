"""The worker that runs in a window on this PC: only one for each worker folder, what it does right now (for `worker status`, a program of its own), and what
it says in the window."""
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

NOW = "now.json"


def _lock(home: Path) -> Path:
    """Next to the folder, not in it: Windows couldn't delete the folder (worker leave) while the worker still holds this."""
    home = Path(home).resolve()
    return home.with_name(home.name + ".lock")


class Alone:
    """Held as long as this program runs. The system gives it back when the program ends, however it ends, so nothing old can block a new start."""

    def __init__(self, home: Path):
        self.path, self.fd = _lock(home), None

    def take(self, wait: float = 1.0) -> bool:
        """`wait`: someone who only looks (is_running) holds it for a moment too."""
        until = time.monotonic() + wait
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError:
            return True                      # no such file can be made here: then it can't be told, and nobody is kept from starting
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.fd = fd
                return True
            except OSError:
                if time.monotonic() >= until:
                    os.close(fd)
                    return False
                time.sleep(0.05)

    def free(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def is_running(home: Path) -> bool:
    if not _lock(home).exists():
        return False
    look = Alone(home)
    if look.take(wait=0):
        look.free()
        return False
    return True


def note(home: Path, state: dict) -> bool:
    """What the worker does now. Numbers and yes/no only: never what a job is about."""
    p = Path(home) / NOW
    tmp = p.with_name(f"{NOW}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(state), encoding="utf-8")
        os.replace(tmp, p)
        return True
    except OSError:
        tmp.unlink(missing_ok=True)
        return False


def now(home: Path) -> dict | None:
    """None: no worker runs for this folder."""
    if not is_running(home):
        return None
    try:
        d = json.loads((Path(home) / NOW).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def why(reason: str) -> str:
    """idle.owner_busy() in words for the window."""
    return "you are using it" if reason.startswith("owner active") else "another program uses the graphics card" if reason.startswith("GPU in use") else reason


def sentence(text: str) -> str:
    return f"{text[:1].upper()}{text[1:]}."


def say(text: str) -> None:
    print(f"{time.strftime('%H:%M')}  {text}", flush=True)


def _folder() -> Path | None:
    """The folder our installer made, if this program runs from it: it isn't in PATH, so its commands need the path in front."""
    folder = Path(sys.prefix).parent
    return folder if (folder / ("shanidar.cmd" if os.name == "nt" else "shanidar")).is_file() and not shutil.which("shanidar") else None


def command(rest: str) -> str:
    """A command as the person can type it here."""
    if not _folder():
        return f"shanidar {rest}"
    return (".\\" if os.name == "nt" else "./") + f"shanidar {rest}"


def start_command() -> str:
    folder = _folder()
    script = folder / ("start-worker.cmd" if os.name == "nt" else "start-worker.sh") if folder else None
    return f'"{script}"' if script and script.is_file() else command("worker start")
