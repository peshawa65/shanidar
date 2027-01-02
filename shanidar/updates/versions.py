"""Several versions of Shanidar side by side, and the switch from one to another. Nothing here decides whether a version may be installed (release.py, keylist.py).

    <folder>/versions/12/          one version, complete: a Python environment of its own. Never changed after it was built
    <folder>/versions/12/complete.json     written last. Without it the folder is a try that was cut off, and nothing starts from it
    <folder>/current               the number that counts, nothing else
    <folder>/bin/shanidar(.exe)    what people type; start-worker in <folder> does the same for the worker

The switch is the replacement of `current`, one small file: before it the old version starts, after it the new one. On Windows `shanidar` is also an .exe, so that Ctrl+C
works as in every program. An .exe can't be replaced while it runs, only renamed. If the power goes between the two renames there is none, and then Windows finds
shanidar.cmd next to it, which reads `current`.

Whoever can run programs as the same user can change these folders. Nothing here protects against that."""
import json
import os
import re
import secrets
import shutil
import subprocess
from pathlib import Path

from shanidar.updates.keylist import _store
from shanidar.worker.window import Alone

WINDOWS = os.name == "nt"
COMPLETE, CURRENT, NAMES = "complete.json", "current", ("shanidar", "shan")
ROOM = 200 * 2**20                            # free space before a build: a version takes 30 MB (measured on Windows), uv's downloads as much again
KEEP = 2                                      # the one that counts, and the one before


class VersionError(Exception):
    """A sentence for the person. The version that was there still is."""


def _number(text: str) -> int | None:
    return int(text) if re.fullmatch(r"[1-9][0-9]{0,6}", text) else None


class Versions:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.all, self.bin = self.folder / "versions", self.folder / "bin"

    # ---------- what is here ----------
    def path(self, n: int) -> Path:
        return self.all / str(int(n))

    def python(self, n: int) -> Path:
        return self.path(n) / ("Scripts/python.exe" if WINDOWS else "bin/python")

    def about(self, n: int) -> dict | None:
        """{"number", "version"} of a complete one."""
        try:
            d = json.loads((self.path(n) / COMPLETE).read_text(encoding="ascii"))
            return d if d["number"] == n and isinstance(d["version"], str) else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def complete(self) -> list[int]:
        found = (_number(p.name) for p in (self.all.iterdir() if self.all.is_dir() else ()))
        return sorted(n for n in found if n and self.about(n))

    def current(self) -> int | None:
        """Without a usable `current` (that shouldn't happen): the newest complete one, as the start scripts do."""
        try:
            n = _number((self.folder / CURRENT).read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            n = None
        return n if n and self.about(n) else max(self.complete(), default=None)

    def before(self) -> int | None:
        now = self.current()
        return max((n for n in self.complete() if now and n < now), default=None)

    # ---------- one at a time ----------
    def alone(self) -> Alone:
        """Held while something changes here. The system gives it back however the program ends."""
        return Alone(self.folder / "update")

    # ---------- building ----------
    def build(self, n: int, version: str, make) -> None:
        """`make(folder)` fills the new, empty folder. Afterwards the version is started once; only if it says that it is `version` does it count as complete."""
        if self.about(n):
            return                                          # built already, for example before the power went
        self.all.mkdir(parents=True, exist_ok=True, mode=0o700)
        free = shutil.disk_usage(self.all).free
        if free < ROOM:
            raise VersionError(f"not enough free space: a new version needs about {ROOM / 2**20:.0f} MB for a while, and {free / 2**20:.0f} MB are free. Nothing was changed")
        d = self.path(n)
        self._remove(d)
        if d.exists():
            raise VersionError(f"{d} is in use and can't be replaced. Close Shanidar and try again")
        try:
            make(d)
            said = self.says(n)
            if said != version:
                raise VersionError(f"the new version doesn't start as it should ({said or 'it said nothing'}), so it isn't used")
            _store(d / COMPLETE, json.dumps({"number": n, "version": version}).encode("ascii"))
        except BaseException:                               # also Ctrl+C
            self._remove(d)
            raise

    def says(self, n: int) -> str | None:
        """Start it once. It has to load its command line, not only to know its number."""
        code = "import importlib.metadata as m, shanidar.cli.main; print('version', m.version('shanidar'))"
        try:                                                # -I: nothing from the folder we happen to be in, or from PYTHON... variables
            r = subprocess.run([str(self.python(n)), "-I", "-c", code], capture_output=True, text=True, timeout=120, cwd=self.path(n), stdin=subprocess.DEVNULL,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired):
            return None
        last = (r.stdout.strip().splitlines() or [""])[-1]
        return last.removeprefix("version ") if r.returncode == 0 and last.startswith("version ") else None

    # ---------- the switch ----------
    def switch(self, n: int) -> None:
        if not self.about(n):
            raise VersionError(f"version {n} isn't complete on this PC")
        self.start_files()                                  # first: they read `current`, so with them everything starts at every moment
        _store(self.folder / CURRENT, f"{n}\n".encode("ascii"))
        self.repair()

    def back(self) -> int:
        """To the version before. Only a person at this PC decides that. The highest number this PC has accepted stays what it is (keylist.Accepted)."""
        n = self.before()
        if n is None:
            raise VersionError("there is no older version on this PC")
        self.switch(n)
        return n

    def repair(self) -> bool:
        """Is the .exe that of the current version? After a power loss it may be missing or old. Returns whether it had to be replaced."""
        n, did = self.current(), False
        if not WINDOWS or n is None:
            return False
        for name in NAMES:
            want, there = self.path(n) / "Scripts" / f"{name}.exe", self.bin / f"{name}.exe"
            if not want.is_file() or _same(want, there):
                continue
            new, old = self.bin / f"{name}.new", self.bin / f"{name}.{secrets.token_hex(4)}.old"
            _store(new, want.read_bytes())
            if there.exists():
                os.rename(there, old)
            os.rename(new, there)                           # between these two lines shanidar.cmd is what starts
            did = True
        for old in self.bin.glob("*.old") if self.bin.is_dir() else ():
            try:
                old.unlink()
            except OSError:
                pass                                        # it still runs: next time
        return did

    def start_files(self) -> None:
        self.bin.mkdir(parents=True, exist_ok=True, mode=0o700)
        for name in NAMES:
            self._script(self.bin / (f"{name}.cmd" if WINDOWS else name), "..", "-m shanidar.cli.main")

    def _script(self, p: Path, up: str, run: str) -> None:
        """Only relative paths: a name like C:\\Users\\<not English> must survive cmd's old encodings."""
        if WINDOWS:
            at = f"%~dp0{up}\\" if up else "%~dp0"
            text = "\r\n".join(["@echo off", "setlocal", "set V=", f'if exist "{at}{CURRENT}" set /p V=<"{at}{CURRENT}"', f'if not exist "{at}versions\\%V%\\{COMPLETE}" set V=',
                                f'if not defined V for /d %%D in ("{at}versions\\*") do if exist "%%D\\{COMPLETE}" set "V=%%~nxD"',
                                "if not defined V echo Shanidar isn't complete on this PC. Run the installer again. & exit /b 1", f'"{at}versions\\%V%\\Scripts\\python.exe" -I {run} %*', ""])
        else:
            at = f'"$(dirname "$0")"/{up}' if up else '"$(dirname "$0")"'
            text = "\n".join(["#!/bin/sh", f"cd_=$(cd {at} && pwd) || exit 1", f'V=$(cat "$cd_/{CURRENT}" 2>/dev/null)', f'if [ -z "$V" ] || [ ! -f "$cd_/versions/$V/{COMPLETE}" ]; then V=',
                              f'  for d in "$cd_"/versions/*/; do [ -f "${{d}}{COMPLETE}" ] && V=$(basename "$d"); done', "fi",
                              "[ -n \"$V\" ] || { echo \"Shanidar isn't complete on this PC. Run the installer again.\" >&2; exit 1; }", f'exec "$cd_/versions/$V/bin/python" -I {run} "$@"', ""])
        data = text.encode("ascii")
        if not p.is_file() or p.read_bytes() != data:
            _store(p, data)
        if not WINDOWS:
            os.chmod(p, 0o755)

    # ---------- tidying ----------
    def tidy(self) -> list[int]:
        """Keep the current one and the one before; remove the rest, and tries that were cut off. What is in use stays until next time."""
        now, gone = self.current(), []
        keep = {now, *[n for n in self.complete() if now and n < now][-(KEEP - 1):]}
        for p in self.all.iterdir() if self.all.is_dir() else ():
            n = _number(p.name)
            if (n and n not in keep) or re.fullmatch(r"[1-9][0-9]{0,6}\.gone", p.name):
                self._remove(p)
                if n and not p.exists():
                    gone.append(n)
        return sorted(gone)

    def _remove(self, d: Path) -> None:
        """First under another name: Windows refuses that while a program runs from it, and then nothing of it is touched."""
        if not d.exists():
            return
        aside = d if d.name.endswith(".gone") else d.with_name(f"{d.name}.gone")
        try:
            if aside != d:
                shutil.rmtree(aside, ignore_errors=True)
                os.rename(d, aside)
            shutil.rmtree(aside, ignore_errors=True)
        except OSError:
            pass


def _same(a: Path, b: Path) -> bool:
    try:
        return a.stat().st_size == b.stat().st_size and a.read_bytes() == b.read_bytes()
    except OSError:
        return False


def with_uv(uv: str, wheel: Path, packages: Path, python: str = "3.12"):
    """How a real version is built: everything else only with its checksum and only ready-made, so that no code of theirs runs while installing; then our own wheel,
    without asking anyone for anything. "copy": else the files would be the same ones as in uv's own store and in the other versions. "managed": uv's own
    Python, whose checksum is in uv itself, and not one that happens to be on this PC. Both files were checked before, and nobody else can change them (see the module that calls this)."""
    def make(d: Path) -> None:
        py = d / ("Scripts/python.exe" if WINDOWS else "bin/python")
        for args in (["venv", "--quiet", "--managed-python", "--python", python, str(d)],
                     ["pip", "install", "--quiet", "--link-mode", "copy", "--python", str(py), "--require-hashes", "--only-binary", ":all:", "--no-deps", "-r", str(packages)],
                     ["pip", "install", "--quiet", "--link-mode", "copy", "--python", str(py), "--offline", "--no-index", "--no-deps", str(wheel)]):
            r = subprocess.run([uv, "--no-config", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL,
                               env={k: v for k, v in os.environ.items() if not k.startswith(("UV_", "PIP_", "PYTHON")) or k == "UV_CACHE_DIR"})
            if r.returncode:
                raise VersionError(f"building the new version failed: {' '.join(r.stderr.split())[-400:]}")
    return make
