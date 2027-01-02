"""Versions side by side: at every moment, also when the power goes, typing `shanidar` starts a complete one."""
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from shanidar.updates import versions
from shanidar.updates.versions import VersionError, Versions

WINDOWS = os.name == "nt"


def fake(version, says=None, code="", exe=True):
    """A small environment: a real Python with a package `shanidar` that says its version, without the real thing."""
    def make(d: Path) -> None:
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(d)], check=True, capture_output=True)
        site = next(p for p in d.rglob("site-packages"))
        for p, text in (("shanidar/__init__.py", ""), ("shanidar/cli/__init__.py", ""),
                        ("shanidar/cli/main.py", f"{code}\nif __name__ == '__main__':\n    import sys\n    print('I am {version}', sys.argv[1:])\n    sys.exit(7 if 'seven' in sys.argv else 0)\n"),
                        (f"shanidar-{says or version}.dist-info/METADATA", f"Metadata-Version: 2.1\nName: shanidar\nVersion: {says or version}\n")):
            (site / p).parent.mkdir(parents=True, exist_ok=True)
            (site / p).write_text(textwrap.dedent(text))
        if WINDOWS and exe:
            for n in versions.NAMES:
                shutil.copyfile(Path(os.environ["SystemRoot"]) / "System32" / "where.exe", d / "Scripts" / f"{n}.exe")
                with open(d / "Scripts" / f"{n}.exe", "ab") as f:
                    f.write(version.encode())                # a program that differs from version to version
    return make


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Versions 9, 10 and 11, complete. Each test gets a folder of its own with them (an environment can be copied here, because its Python is found by its path)."""
    v = Versions(tmp_path_factory.mktemp("built") / "app")
    for n in (9, 10, 11):
        v.build(n, f"0.{n}.0", fake(f"0.{n}.0"))
    return v


@pytest.fixture
def v(built, tmp_path):
    folder = tmp_path / "Zoë's app"                           # a space, an accent and a quote
    shutil.copytree(built.folder, folder, symlinks=True)
    return Versions(folder)


def typed(v, *args, name="shanidar"):
    """What someone gets who types it, by the .cmd or the script."""
    p = v.bin / (f"{name}.cmd" if WINDOWS else name)
    line = f'cmd /s /c "{subprocess.list2cmdline([str(p), *args])}"' if WINDOWS else [str(p), *args]         # /s: cmd takes off the outer quotes, and only those
    return subprocess.run(line, capture_output=True, text=True, timeout=60, cwd=v.folder.parent)


# ---- building ----------------------------------------------------------------------------------------------------------------------
def test_a_version_is_built_and_started_once(built):
    assert built.complete() == [9, 10, 11] and built.about(10) == {"number": 10, "version": "0.10.0"} and built.says(10) == "0.10.0"


@pytest.mark.parametrize("make,why", [(fake("0.5.0", says="0.4.0"), "0.4.0"), (fake("0.5.0", code="raise SystemExit(3)"), "said nothing"), (fake("0.5.0", code="import nothing_like_this"), "said nothing"),
                                      (lambda d: d.mkdir(), "said nothing")])
def test_a_version_that_does_not_start_is_not_used(tmp_path, make, why):
    v = Versions(tmp_path / "app")
    with pytest.raises(VersionError, match=why):
        v.build(5, "0.5.0", make)
    assert v.complete() == [] and not v.path(5).exists() and v.current() is None


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_a_build_that_is_cut_off(v, error):
    v.switch(10)

    def make(d):
        d.mkdir()
        (d / "half").write_text("x")
        raise error
    with pytest.raises(error):
        v.build(12, "0.12.0", make)
    assert not v.path(12).exists() and v.current() == 10
    make2 = v.path(12)
    make2.mkdir()                                              # the power went: what was there stays
    (make2 / "half").write_text("x")
    assert v.complete() == [9, 10, 11] and v.current() == 10
    v.build(12, "0.12.0", fake("0.12.0"))
    assert v.complete()[-1] == 12 and not (v.path(12) / "half").exists()
    v.build(12, "0.12.0", lambda d: pytest.fail("it is there already"))


def test_without_room_nothing_begins(v, monkeypatch):
    monkeypatch.setattr(versions.shutil, "disk_usage", lambda p: type("U", (), {"free": 100 * 2**20})())
    with pytest.raises(VersionError, match="not enough free space.*200 MB.*100 MB"):
        v.build(12, "0.12.0", lambda d: pytest.fail("it began"))


# ---- the switch ----------------------------------------------------------------------------------------------------------------------
def test_switching_and_back(v):
    v.switch(10)
    r = typed(v, "a b", "seven", 'c"d' if not WINDOWS else "c")
    assert "I am 0.10.0 ['a b', 'seven'" in r.stdout and r.returncode == 7
    v.switch(11)
    assert v.current() == 11 and "I am 0.11.0" in typed(v, name="shan").stdout
    assert v.back() == 10 and "I am 0.10.0" in typed(v).stdout
    assert v.back() == 9
    with pytest.raises(VersionError, match="no older version"):
        v.back()
    assert v.current() == 9
    with pytest.raises(VersionError, match="isn't complete"):
        v.switch(13)


@pytest.mark.parametrize("text", [None, "", "13", "0", "-1", "abc", "..\\..", "10 & calc", "9" * 20])
def test_a_damaged_current(v, text):
    v.switch(10)
    f = v.folder / versions.CURRENT
    f.unlink() if text is None else f.write_text(text)
    n = v.current()
    assert n == 11 and "I am 0." in typed(v).stdout            # some complete one starts, never nothing


def test_nothing_complete(tmp_path):
    v = Versions(tmp_path / "app")
    v.start_files()
    r = typed(v)
    assert r.returncode == 1 and "Run the installer again" in r.stdout + r.stderr


@pytest.mark.parametrize("fails_at", range(1, 12))
def test_the_power_goes_at_any_moment_of_the_switch(v, monkeypatch, fails_at):
    """Each rename, each new file: everything after it never happens."""
    v.switch(10)
    done = []

    def step(real):
        def f(*a, **k):
            done.append(a)
            if len(done) >= fails_at:
                raise OSError("no power")
            return real(*a, **k)
        return f
    with monkeypatch.context() as m:
        m.setattr(versions.os, "rename", step(os.rename))
        m.setattr(versions.os, "replace", step(os.replace))
        try:
            v.switch(11)
        except OSError:
            pass
    after = Versions(v.folder)
    n = after.current()
    assert n in (10, 11) and f"I am 0.{n}.0" in typed(after).stdout
    if WINDOWS:
        exe = after.bin / "shanidar.exe"
        assert not exe.exists() or exe.read_bytes() in [(after.path(k) / "Scripts" / "shanidar.exe").read_bytes() for k in (10, 11)]       # a whole one or none
    after.repair()
    after.switch(11)
    assert "I am 0.11.0" in typed(after).stdout
    if WINDOWS:
        assert (after.bin / "shanidar.exe").read_bytes() == (after.path(11) / "Scripts" / "shanidar.exe").read_bytes() and not after.repair()


@pytest.mark.skipif(not WINDOWS, reason="how Windows finds a program")
def test_windows_takes_the_cmd_while_there_is_no_exe(v):
    v.switch(10)
    env = {**os.environ, "PATH": str(v.bin) + os.pathsep + os.environ["PATH"]}
    which = lambda: subprocess.run(["where", "shanidar"], capture_output=True, text=True, env=env, cwd=v.folder).stdout.splitlines()[0].lower()  # noqa: E731
    assert which().endswith("shanidar.exe") or which().endswith("shanidar.cmd")
    (v.bin / "shanidar.exe").rename(v.bin / "shanidar.x.old")
    for shell in (["cmd", "/c", "shanidar hi"], ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", "shanidar hi"]):
        r = subprocess.run(shell, capture_output=True, text=True, env=env, cwd=v.folder.parent, timeout=60)
        assert "I am 0.10.0 ['hi']" in r.stdout, r.stderr
    assert v.repair() and (v.bin / "shanidar.exe").exists() and not list(v.bin.glob("*.old"))


@pytest.mark.skipif(not WINDOWS, reason="only Windows keeps a running program from being replaced")
def test_while_the_old_exe_runs(v):
    v.switch(10)
    shutil.copyfile(Path(os.environ["SystemRoot"]) / "System32" / "ping.exe", v.bin / "shanidar.exe")
    p = subprocess.Popen([str(v.bin / "shanidar.exe"), "-n", "30", "127.0.0.1"], stdout=subprocess.DEVNULL)
    try:
        v.switch(11)
        assert p.poll() is None and len(list(v.bin.glob("shanidar.*.old"))) == 1 and (v.bin / "shanidar.exe").read_bytes().endswith(b"0.11.0")
    finally:
        p.kill()
        p.wait(10)
    v.repair()
    assert not list(v.bin.glob("*.old"))


# ---- one at a time, tidying ------------------------------------------------------------------------------------------------------------
def test_only_one_update_at_a_time(v):
    a, b = v.alone(), v.alone()
    assert a.take() and not b.take(wait=0)
    a.free()
    assert b.take(wait=0)
    b.free()


def test_the_last_two_stay(v):
    (v.all / "12").mkdir()                                     # a try that was cut off
    (v.all / "8.gone").mkdir()
    (v.all / "notes").mkdir()                                  # not ours
    v.switch(11)
    assert v.tidy() == [9, 12] and v.complete() == [10, 11] and sorted(p.name for p in v.all.iterdir()) == ["10", "11", "notes"]
    v.back()
    assert v.tidy() == [11] and v.complete() == [10]           # someone who went back doesn't keep the one they didn't want


@pytest.mark.skipif(not WINDOWS, reason="other systems let go of a folder that is in use")
def test_a_version_that_still_runs_is_left_whole(v):
    v.switch(11)
    p = subprocess.Popen([str(v.python(9)), "-c", "import time; print('x', flush=True); time.sleep(30)"], stdout=subprocess.PIPE, cwd=v.path(9))
    try:
        p.stdout.readline()
        assert v.tidy() == [] and v.about(9) and v.says(9) == "0.9.0"
    finally:
        for c in __import__("psutil").Process(p.pid).children(recursive=True):
            c.kill()
        p.kill()
        p.wait(10)


def test_what_uv_is_told(tmp_path, monkeypatch):
    """Nothing may be built from source, nothing looked up without a checksum, and no setting of this PC may point somewhere else."""
    ran = []
    monkeypatch.setenv("UV_INDEX_URL", "http://evil")
    monkeypatch.setenv("PIP_INDEX_URL", "http://evil")
    monkeypatch.setattr(versions.subprocess, "run", lambda args, **k: ran.append((args, k["env"])) or type("R", (), {"returncode": 0, "stderr": ""})())
    versions.with_uv("uv", Path("x.whl"), Path("req.txt"))(tmp_path / "1")
    (venv, _), (rest, env), (ours, _) = ran
    assert venv[:3] == ["uv", "--no-config", "venv"] and "--managed-python" in venv and {"--require-hashes", "--only-binary", "--no-deps"} <= set(rest) and rest[rest.index("--only-binary") + 1] == ":all:"
    assert all(x[x.index("--link-mode") + 1] == "copy" for x in (rest, ours))
    assert {"--offline", "--no-index", "--no-deps"} <= set(ours) and ours[-1] == "x.whl" and not [k for k in env if "INDEX" in k]
    monkeypatch.setattr(versions.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 2, "stderr": "no\n  such thing"})())
    with pytest.raises(VersionError, match="no such thing"):
        versions.with_uv("uv", Path("x.whl"), Path("req.txt"))(tmp_path / "2")
