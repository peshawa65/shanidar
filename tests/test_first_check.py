"""The check at the first installation: five small files and plain Python, nothing else. And it says the same as the check in the installed program."""
import ast
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from test_signed_release import REAL_KEY, REAL_SIGNATURE, Throwaway, listing, raw

from shanidar.updates import check, minisign, release

UPDATES = Path(check.__file__).parent
FILES = ("ed25519.py", "minisign.py", "keys.py", "release.py", "check.py")


@pytest.fixture
def key():
    return Throwaway()


@pytest.fixture
def download(tmp_path, key):
    """What the installer has downloaded."""
    d = tmp_path / "download"
    d.mkdir()
    files = {n: n.encode() * 50 for n in ("shanidar-0.2.0-py3-none-any.whl", "requirements.txt", "install.sh")}
    for n, b in files.items():
        (d / n).write_bytes(b)
    data = raw(listing(files=[{"name": n, "size": len(b), "sha256": hashlib.sha256(b).hexdigest()} for n, b in files.items()]))
    (d / "release.json").write_bytes(data)
    (d / "release.json.minisig").write_bytes(key.sign(data))
    return d


@pytest.fixture
def alone(tmp_path, key):
    """The files as the installer writes them, in a folder of their own, with the throwaway key instead of ours."""
    to = tmp_path / "check" / "shanidar" / "updates"
    to.mkdir(parents=True)
    for n in FILES:
        shutil.copyfile(UPDATES / n, to / n)
    text = (to / "keys.py").read_text(encoding="ascii")
    assert text.count("RELEASE_KEYS: tuple[str, ...] = ") == 1
    (to / "keys.py").write_text(text.split("RELEASE_KEYS: tuple")[0] + f"RELEASE_KEYS = ({key.public!r},)\n", encoding="ascii")
    return to / "check.py"


def run(alone, folder, cwd=None):
    return subprocess.run([sys.executable, "-I", "-S", str(alone), str(folder)], capture_output=True, text=True, timeout=60, cwd=cwd)     # -S: no installed packages at all


def test_it_says_yes_without_anything_installed(alone, download):
    r = run(alone, download)
    assert (r.returncode, r.stdout.splitlines(), r.stderr) == (0, ["good", "0.2.0", "12", "shanidar-0.2.0-py3-none-any.whl"], "")


@pytest.mark.parametrize("damage", ["wheel", "packages", "list", "signature", "other key", "no signature", "no wheel", "minisign 2"])
def test_it_says_no(alone, download, damage):
    f = {"wheel": "shanidar-0.2.0-py3-none-any.whl", "packages": "requirements.txt", "list": "release.json", "signature": "release.json.minisig"}.get(damage)
    if f:
        b = bytearray((download / f).read_bytes())
        b[len(b) // 2] ^= 1
        (download / f).write_bytes(b)
    elif damage == "other key":
        (download / "release.json.minisig").write_bytes(Throwaway().sign((download / "release.json").read_bytes()))
    elif damage == "minisign 2":
        (download / "release.json.minisig").write_bytes(b"untrusted comment: x\n" + b"A" * 400 + b"\ntrusted comment: x\n" + b"A" * 88 + b"\n")
    else:
        (download / ("release.json.minisig" if damage == "no signature" else "shanidar-0.2.0-py3-none-any.whl")).unlink()
    r = run(alone, download)
    assert r.returncode == 1 and r.stdout == "" and r.stderr.startswith("This download isn't used: ") and "Traceback" not in r.stderr


def test_nothing_in_the_folder_is_run(alone, download):
    """Python files next to the download, or in the folder someone happens to be in, with the names of Python's own."""
    for n in ("json.py", "hashlib.py", "shanidar.py", "sitecustomize.py"):
        (download / n).write_text("raise SystemExit('I ran')")
    assert run(alone, download, cwd=download).returncode == 0


def test_with_our_own_keys_it_refuses_strangers(tmp_path, download):
    to = tmp_path / "ours" / "shanidar" / "updates"
    to.mkdir(parents=True)
    for n in FILES:
        shutil.copyfile(UPDATES / n, to / n)
    assert run(to / "check.py", download).returncode == 1


def test_it_needs_nothing_but_python():
    for n in FILES:
        text = (UPDATES / n).read_text(encoding="ascii")                # Windows PowerShell 5.1 reads an installer in an old encoding
        for node in ast.parse(text).body:                               # what is loaded at the start; inside functions it may look for more
            for name in ([a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) else []):
                assert name.split(".")[0] in sys.stdlib_module_names or name == "shanidar.updates" or name == "shanidar.updates.keys", (n, name)
        assert "'@" not in text and "\nEOF\n" not in text                # it can stand in both installers as it is


def test_both_checks_must_say_yes(monkeypatch):
    """With `cryptography` installed it is asked too, and a no of either one counts."""
    assert minisign.verify(b"test", REAL_SIGNATURE, [REAL_KEY])
    from cryptography.hazmat.primitives.asymmetric import ed25519 as theirs

    from shanidar.updates import ed25519 as ours
    with monkeypatch.context() as m:
        m.setattr(ours, "verify", lambda *a: False)
        with pytest.raises(minisign.BadSignature):
            minisign.verify(b"test", REAL_SIGNATURE, [REAL_KEY])

    class No:
        @staticmethod
        def from_public_bytes(b):
            raise ValueError
    monkeypatch.setattr(theirs, "Ed25519PublicKey", No)
    with pytest.raises(minisign.BadSignature):
        minisign.verify(b"test", REAL_SIGNATURE, [REAL_KEY])
    assert release.MAX_LIST > 0
