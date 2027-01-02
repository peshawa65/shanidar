"""Macs with an Intel chip: told at the very beginning, before anything is downloaded."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _bash() -> str | None:
    """Git's own on Windows: what Windows itself calls "bash" would start WSL."""
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    for d in Path(git).resolve().parents if git else ():
        for p in (d / "bin" / "bash.exe", d / "usr" / "bin" / "bash.exe"):
            if p.is_file():
                return str(p)
    return None


BASH = _bash()


@pytest.mark.skipif(not BASH, reason="no bash here")
@pytest.mark.parametrize("script,args", [("install.sh", ""), ("install-worker.sh", "--url https://g.example --code ABCD-EFGH-JKMN")])
@pytest.mark.parametrize("system,chip,really_arm,says", [("Darwin", "x86_64", "0", "Intel chip aren't supported yet"), ("Darwin", "x86_64", "", "Intel chip aren't supported yet"),
                                                         ("Darwin", "x86_64", "1", "Rosetta"), ("Darwin", "arm64", "1", None), ("Linux", "x86_64", "", None)])
def test_who_is_told(script, args, system, chip, really_arm, says):
    """The real script, with a pretended computer. Every program that could load or install something only says that it was called."""
    pretend = (f'uname() {{ case "$1" in -s) echo {system};; -m) echo {chip};; *) echo {system};; esac; }}; sysctl() {{ [ -n "{really_arm}" ] && echo "{really_arm}"; }}; '
               'curl() { echo WENT-ON >&2; exit 9; }; uv() { echo WENT-ON >&2; exit 9; }; docker() { return 1; }; export -f uname sysctl curl uv docker; ')
    text = (ROOT / "scripts" / script).read_text(encoding="utf-8")
    r = subprocess.run([BASH, "-c", pretend + text, script, *args.split()], capture_output=True, text=True, encoding="utf-8", timeout=60, stdin=subprocess.DEVNULL)
    out = r.stdout + r.stderr
    if says:
        assert r.returncode == 1 and says in out and "WENT-ON" not in out, out
    else:
        assert "Intel" not in out and "WENT-ON" in out, out
