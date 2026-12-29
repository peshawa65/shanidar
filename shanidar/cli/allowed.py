"""Commands the user allowed to run again without a question, for `shanidar code`. Only for this session, only this exact command.

The limit to know: a test runner runs the project's own code as the user, and that code can do anything the user can. So what counts is that
nothing the user hasn't seen decides what runs. A command is only offered if every part of it is on a list here (programs, options, characters), it
runs without a shell, and it asks again when anything changed that the user didn't approve as a diff.

A permission exists only in this running program: no text can create one, not AGENTS.md, a tool result, a plan, the model or a saved session.
"""
import hashlib
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPEATS = 20                    # in a row, without the user typing anything
MAX_FILES, MAX_BYTES = 5000, 200_000_000
WARNING = "This runs the project's code as you, each time, without asking. What the assistant changes, you still see first."

_PLAIN = re.compile(r"[A-Za-z0-9 ._/=:+\-]+" if os.name != "nt" else r"[A-Za-z0-9 ._/\\=:+\-]+")
_MODULE = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*")
_PYTEST_FLAGS = {"-q", "-v", "-vv", "-x", "-s", "--lf", "--ff", "--tb=short", "--tb=long", "--tb=no"}
# they decide WHAT a command does, so a change in one of them asks again, also if the user approved it
_DECIDING = {"conftest.py", "pytest.ini", ".pytest.ini", "pyproject.toml", "setup.cfg", "tox.ini", "sitecustomize.py", "usercustomize.py"}
_STANDARD = sys.stdlib_module_names - {"test"}              # a folder "test" is where many projects keep their tests; nothing imports the standard one
_TOOLS = {"pytest", "_pytest", "pluggy", "iniconfig", "packaging", "pygments", "colorama", "exceptiongroup", "tomli"}


def decides(path: str) -> bool:
    """Is this a project file that can change what an allowed command does? `python -m` and pytest look into the project's folders first, so a
    file or folder there with the name of a standard module takes its place."""
    parts = path.replace("\\", "/").lower().split("/")
    return (parts[-1] in _DECIDING or parts[-1].endswith(".pth")
            or any(p.split(".")[0] in _STANDARD or p.split(".")[0] in _TOOLS for p in parts))


def find_program(name: str, root: Path) -> Path | None:
    """The program as the user's PATH gives it, never from the current folder (where cmd.exe looks first). On Windows only a real .exe: a .cmd or .bat
    would bring the shell back."""
    exts = [e.lower() for e in os.environ.get("PATHEXT", ".EXE").split(os.pathsep) if e] if os.name == "nt" else [""]
    for d in os.environ.get("PATH", "").split(os.pathsep):
        d = d.strip('"')
        if not d or not os.path.isabs(d):
            continue
        for e in exts:
            p = Path(d) / (name + e)
            if not os.path.lexists(p) or p.is_dir():
                continue
            real = Path(os.path.abspath(p))
            if root in real.parents and not {"venv", ".venv"} & set(real.relative_to(root).parts):
                return None                                  # a program lying around in the project
            return p if (e == ".exe" if os.name == "nt" else os.access(p, os.X_OK)) else None
    return None


def _inside(arg: str, root: Path, secret) -> bool:
    """A file or folder of the project, that exists, isn't reached through a link and doesn't look secret."""
    if not arg or arg.startswith("-") or ".." in re.split(r"[/\\]", arg) or os.path.isabs(arg) or Path(arg).drive or arg.startswith(("/", "\\")):
        return False
    p = root / arg
    return p.exists() and p.resolve() == Path(os.path.abspath(p)) and not secret(arg.replace("\\", "/"))


def _own_module(name: str, root: Path) -> bool:
    """A dotted name that starts with a module of the project. unittest CALLS what it is given, so `os.abort` would be run."""
    first = name.split(".")[0]
    return bool(_MODULE.fullmatch(name)) and not decides(first) and ((root / f"{first}.py").is_file() or (root / first).is_dir())


def parse(command: str, root: Path, secret=lambda rel: False) -> list[str] | None:
    """The command as a program and its arguments, to be started without a shell; None if it can't be offered."""
    command = command.strip()
    if ".shanidar" in command.lower():                       # scripts that came with a skill: asked every time
        return None
    if not _PLAIN.fullmatch(command) or os.environ.get("PYTEST_ADDOPTS") or os.environ.get("PYTEST_PLUGINS"):
        return None
    words = command.split(" ")
    if "" in words:
        return None                                          # two spaces: nobody needs them, and "the same" stays simple
    name, args = words[0], words[1:]
    if name in ("python", "python3"):
        if args[:2] == ["-m", "pytest"]:
            ok = _pytest(args[2:], root, secret)
        elif args[:2] == ["-m", "unittest"]:
            ok = all(a in ("-v", "-q", "discover") or _own_module(a, root) for a in args[2:])
        else:
            ok = len(args) == 1 and args[0].endswith(".py") and _inside(args[0], root, secret) and (root / args[0]).is_file()
    else:
        ok = name == "pytest" and _pytest(args, root, secret)
    program = find_program(name, root) if ok else None
    return [str(program), *args] if program else None


def _pytest(args: list[str], root: Path, secret) -> bool:
    i = 0
    while i < len(args):
        a = args[i]
        if a == "-k":
            i += 1
            if i >= len(args) or not re.fullmatch(r"[A-Za-z0-9_]+", args[i]):
                return False
        elif not (a in _PYTEST_FLAGS or re.fullmatch(r"--maxfail=\d{1,4}", a)):
            path, *names = a.split("::")
            if not _inside(path, root, secret) or not all(re.fullmatch(r"\w+", n) for n in names):
                return False
        i += 1
    return True


def snapshot(root: Path, skip: set[str]) -> dict[str, str] | None:
    """Every file of the project with a hash of its content (a link: where it leads). None if that is too much to look at."""
    out: dict[str, str] = {}
    total = 0
    for d, dirs, files in os.walk(root, followlinks=False):
        here = Path(d)
        for n in [n for n in dirs if (here / n).is_symlink()]:
            out[(here / n).relative_to(root).as_posix()] = "link " + os.readlink(here / n)
        dirs[:] = [n for n in dirs if n not in skip and not (here / n).is_symlink()]
        for n in files:
            p, rel = here / n, (here / n).relative_to(root).as_posix()
            try:
                if p.is_symlink():
                    out[rel] = "link " + os.readlink(p)
                    continue
                total += p.stat().st_size
                if len(out) >= MAX_FILES or total > MAX_BYTES:
                    return None
                out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
            except OSError:
                out[rel] = "unreadable"
    return out


def _identity(program: str) -> tuple | None:
    try:
        s = os.lstat(program)
        return s.st_size, s.st_mtime_ns
    except OSError:
        return None


@dataclass
class Permission:
    command: str
    argv: list[str]
    timeout: int
    program: tuple | None
    files: dict[str, str]
    serial: int                          # which run of a command this was: any other one in between asks again
    since: float = field(default_factory=time.time)
    runs: int = 1
    in_a_row: int = 0


class Allowed:
    def __init__(self, root: Path, skip: set[str], secret):
        self.root, self.skip, self.secret = root, skip, secret
        self.permissions: dict[str, Permission] = {}
        self.serial = 0
        self.approved: dict[str, str] = {}      # file -> hash of what the user approved as a diff, since the start

    def parse(self, command: str) -> list[str] | None:
        return parse(command, self.root, self.secret)

    def clear(self) -> None:
        self.permissions.clear()

    def user_is_here(self) -> None:
        for p in self.permissions.values():
            p.in_a_row = 0

    def note_change(self, path: str, content: bytes) -> None:
        self.approved[path] = hashlib.sha256(content).hexdigest()

    def why_ask(self, command: str) -> str | None:
        """None: run it. Otherwise why the user is asked again, in words ("" if it was never allowed)."""
        p = self.permissions.get(command.strip())
        if p is None:
            return ""
        if self.parse(command) != p.argv or _identity(p.argv[0]) != p.program:
            return "the program behind it isn't the same any more"
        if self.serial != p.serial:
            return "another command ran in between"
        if p.in_a_row >= REPEATS:
            return f"it ran {REPEATS} times without a word from you"
        now = snapshot(self.root, self.skip)
        if now is None:
            return "the project has too many files to check for changes"
        changed = sorted(f for f in {*now, *p.files} if now.get(f) != p.files.get(f))
        for f in changed:
            if decides(f):
                return f"{f} changed, and it can decide what this command does"
            if f not in now or self.approved.get(f) != now[f]:
                return f"{f} changed, and not through a change you approved"
        return None

    def ran(self, command: str, argv: list[str] | None, timeout: int, how: str) -> bool:
        """After every command. how: "once" (the user said yes, just now), "always" (and may be repeated) or "repeat" (wasn't asked).
        Returns whether it may be repeated."""
        self.serial += 1
        command = command.strip()
        files = snapshot(self.root, self.skip) if argv and how != "once" else None
        if files is None:                                    # a plain yes to a question that came back ends the permission as well
            self.permissions.pop(command, None)
            return False
        if how == "always":
            self.permissions[command] = Permission(command, argv, timeout, _identity(argv[0]), files, self.serial)
        else:
            p = self.permissions[command]
            p.files, p.serial, p.runs, p.in_a_row = files, self.serial, p.runs + 1, p.in_a_row + 1
        return True

    def may_run_it(self, path: str) -> str | None:
        """For the question under a diff: the allowed command that may run this file next, without a question."""
        live = [p.command for p in self.permissions.values() if p.serial == self.serial]
        return live[0] if live and not decides(path) else None

    def lines(self) -> str:
        return "".join(f"  {p.command}   (since {time.strftime('%H:%M', time.localtime(p.since))}, ran {p.runs} time{'s' if p.runs != 1 else ''})\n"
                       for p in self.permissions.values()) or "no command is allowed to run again without a question\n"
