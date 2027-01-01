"""Signed releases: only what the key's owner signed is accepted, in exactly the form they signed it. The keys here are made new for each run and thrown away."""
import base64
import hashlib
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from shanidar.updates import keys, minisign, release
from shanidar.updates.release import ReleaseError, good_name, open_release, read

ROOT = Path(__file__).resolve().parents[1]
# An example made by the real minisign, over the text "test": ED25519_PREHASHED_SIG in rust-minisign-verify, src/lib.rs (compared on 2 January 2027).
# Everyone knows this key
REAL_KEY = "RWQf6LRCGA9i53mlYecO4IzT51TGPpvWucNSCh1CBM0QTaLn73Y7GFO3"
REAL_SIGNATURE = (b"untrusted comment: signature from minisign secret key\n"
                  b"RUQf6LRCGA9i559r3g7V1qNyJDApGip8MfqcadIgT9CuhV3EMhHoN1mGTkUidF/z7SrlQgXdy8ofjb7bNJJylDOocrCo8KLzZwo=\n"
                  b"trusted comment: timestamp:1556193335\tfile:test\n"
                  b"y/rUw2y8/hOUYjZU71eHp/Wo1KZ40fGy2VJEDl34XMJM+TX48Ss/17u3IvIfbVR1FkZZSNCisQbuQY+bHwhEBg==\n")


class Throwaway:
    def __init__(self, name: bytes = b"THROWAWY"):
        self.k, self.id = Ed25519PrivateKey.generate(), name
        raw = self.k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        self.public = base64.b64encode(b"Ed" + self.id + raw).decode()

    def sign(self, data: bytes, comment: bytes = b"timestamp:1", old: bool = False) -> bytes:
        s = self.k.sign(data if old else hashlib.blake2b(data).digest())
        return b"\n".join([b"untrusted comment: x", base64.b64encode((b"Ed" if old else b"ED") + self.id + s), b"trusted comment: " + comment,
                           base64.b64encode(self.k.sign(s + comment)), b""])


@pytest.fixture
def key():
    return Throwaway()


def listing(**change) -> dict:
    files = [{"name": n, "size": len(n), "sha256": hashlib.sha256(n.encode()).hexdigest()} for n in ("shanidar-0.2.0-py3-none-any.whl", "requirements.txt", "install.sh")]
    return {"kind": "shanidar release", "format": 1, "number": 12, "version": "0.2.0", "date": "2027-01-10", "commit": "a" * 40, "files": files, **change}


def raw(d) -> bytes:
    return json.dumps(d).encode()


# ---- the signature ---------------------------------------------------------------------------------------------------------------
def test_a_signature_of_the_real_minisign():
    assert minisign.verify(b"test", REAL_SIGNATURE, [REAL_KEY]) == "timestamp:1556193335\tfile:test"
    assert minisign.verify(b"test", REAL_SIGNATURE.replace(b"\n", b"\r\n"), [REAL_KEY])
    for data, sig in ((b"Test", REAL_SIGNATURE), (b"test", REAL_SIGNATURE.replace(b"file:test", b"file:best")), (b"test", REAL_SIGNATURE.replace(b"RUQf", b"RWQf"))):
        with pytest.raises(minisign.BadSignature):
            minisign.verify(data, sig, [REAL_KEY])


def test_good(key):
    r = open_release(raw(listing()), key.sign(raw(listing())), 12, [Throwaway().public, key.public])
    assert r.number == 12 and r.wheel in r.files and len(r.files) == 3


def test_every_single_changed_bit_is_noticed(key):
    data = raw(listing())
    sig = key.sign(data)
    for i in range(0, len(data) * 8, 37):
        b = bytearray(data)
        b[i // 8] ^= 1 << i % 8
        with pytest.raises(ReleaseError):
            open_release(bytes(b), sig, 0, [key.public])
    start = len(b"untrusted comment: x\n")
    for i in range(start, len(sig) - 1):
        b = bytearray(sig)
        b[i] ^= 1
        with pytest.raises(ReleaseError):
            open_release(data, bytes(b), 0, [key.public])


@pytest.mark.parametrize("make", [
    lambda k, d: Throwaway().sign(d),                                                      # the same key id, another key
    lambda k, d: k.sign(d, old=True), lambda k, d: k.sign(d + b" "), lambda k, d: k.sign(raw(listing(number=13))), lambda k, d: b"", lambda k, d: b"\n\n\n\n", lambda k, d: b"\xff" * 300,
    lambda k, d: k.sign(d)[:-30], lambda k, d: k.sign(d) + b"more\n", lambda k, d: k.sign(d) * 2, lambda k, d: b"x" * 5000, lambda k, d: k.sign(d).replace(b"trusted comment: timestamp", b"trusted comment: Timestamp"),
    lambda k, d: k.sign(d, b"\xff\xfe"), lambda k, d: k.sign(d).replace(b"\n", b" \n")])
def test_signatures_that_are_none(key, make):
    d = raw(listing())
    with pytest.raises(ReleaseError):
        open_release(d, make(key, d), 0, [key.public])


def test_base64_has_only_one_form():
    """Of the last letter before "=" some bits mean nothing. Python ignores them, so several spellings would count as the same signature."""
    letters = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    lines = REAL_SIGNATURE.split(b"\n")
    for line, usual in ((1, b"o="), (3, b"g==")):
        good = 0
        for c in letters:
            other = list(lines)
            other[line] = lines[line].removesuffix(usual) + bytes([c]) + usual[1:]
            try:
                minisign.verify(b"test", b"\n".join(other), [REAL_KEY])
                good += 1
            except minisign.BadSignature:
                pass
        assert good == 1


def test_without_a_key_nothing_is_accepted(key):
    d = raw(listing())
    with pytest.raises(ReleaseError, match="knows no key"):
        open_release(d, key.sign(d), 0, [])


def test_no_throwaway_key_in_the_program(key):
    """A test key among the built-in ones would let anyone who has read this file sign for everybody."""
    ours = (*keys.RELEASE_KEYS, *keys.SPARE_KEYS)
    ids = [minisign.public_key(k)[0] for k in ours]
    assert len(set(ids)) == len(ids) and REAL_KEY not in ours and key.id not in ids and minisign.public_key(REAL_KEY)[0] not in ids
    for f in (ROOT / "tests").rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        assert not [k for k in ours if k in text], f"{f.name} has a key that the program trusts"
    source = (ROOT / "shanidar" / "updates" / "keys.py").read_text(encoding="utf-8")
    assert "environ" not in source and "import" not in source                               # nothing from outside can add one
    d = raw(listing())
    with pytest.raises(ReleaseError):
        open_release(d, key.sign(d))                                                        # with the built-in ones


def test_the_signature_comes_first(key, monkeypatch):
    """Nothing reads the list before it is known whose it is."""
    monkeypatch.setattr(release, "read", lambda d: pytest.fail("it was read"))
    with pytest.raises(ReleaseError, match="isn't signed|changed"):
        open_release(raw(listing()), Throwaway().sign(raw(listing())), 0, [key.public])


# ---- the list ----------------------------------------------------------------------------------------------------------------------
def test_older_releases(key):
    d = raw(listing())
    with pytest.raises(ReleaseError, match="older than what this PC has had"):
        open_release(d, key.sign(d), 13, [key.public])
    assert open_release(d, key.sign(d), 11, [key.public])


F = listing()["files"]
BAD = {
    "another kind": listing(kind="shanidar keys"), "an extra field": listing(hint="x"), "a missing field": {k: v for k, v in listing().items() if k != "date"}, "a list": [], "nothing": None,
    "number 0": listing(number=0), "minus": listing(number=-1), "true": listing(number=True), "a text": listing(number="12"), "half": listing(number=12.0), "huge": listing(number=10**9),
    "version": listing(version="1.0"), "version with a path": listing(version="0.2.0/../x"), "version, line end": listing(version="0.2.0\n"), "date": listing(date="2027-02-30"), "commit": listing(commit="A" * 40),
    "no files": listing(files=[]), "files": listing(files={}), "too many": listing(files=F + [{**F[0], "name": f"f{i}"} for i in range(200)]),
    "file field": listing(files=[*F, {**F[0], "name": "x", "run": True}]), "size": listing(files=[*F, {**F[0], "name": "x", "size": -1}]), "size true": listing(files=[*F, {**F[0], "name": "x", "size": True}]),
    "checksum": listing(files=[*F, {**F[0], "name": "x", "sha256": "A" * 64}]), "twice": listing(files=[*F, F[0]]), "only other letters": listing(files=[*F, {**F[0], "name": "INSTALL.sh"}]),
    "no wheel": listing(files=F[1:]), "no packages": listing(files=[F[0], F[2]]), "wheel of another version": listing(version="0.3.0")}


@pytest.mark.parametrize("what", BAD)
def test_lists_that_are_refused(what):
    with pytest.raises(ReleaseError):
        read(raw(BAD[what]))


@pytest.mark.parametrize("data", [b"", b"{", b"\xff", raw(listing())[:-1], raw(listing()).replace(b'"number": 12', b'"number": 12, "number": 13'), b"\xef\xbb\xbf" + raw(listing()),
                                  raw(listing()).replace(b'"number": 12', b'"number": NaN'), b"[" * 100_000, raw(listing()).replace(b'"size"', b'"size": 1, "size"', 1)])
def test_lists_that_are_no_json_of_ours(data):
    with pytest.raises(ReleaseError):
        read(data)


def test_a_newer_form_says_what_to_do():
    with pytest.raises(ReleaseError, match="newer form"):
        read(raw(listing(format=2, something="new")))


@pytest.mark.parametrize("name", ["../x", "..", ".", "", "a/b", "a\\b", "C:x", "/etc/x", "x:stream", "con", "NUL.txt", "com1.whl", "x.", "a..b", ".hidden", "x\n", "x y", "é", "x" * 121, "release.json", "Release.JSON.minisig", 5, None,
                                  "a\0b", "-rf"])
def test_names(name):
    assert not good_name(name)
    if isinstance(name, str):
        with pytest.raises(ReleaseError):
            read(raw(listing(files=[*F, {**F[0], "name": name}])))


# ---- the files -----------------------------------------------------------------------------------------------------------------------
def test_files(tmp_path):
    r = read(raw(listing()))
    p = tmp_path / "install.sh"
    p.write_bytes(b"install.sh")
    assert r.check(p) == p
    (tmp_path / "other").write_bytes(b"install.sh")
    assert r.check(tmp_path / "other", "install.sh")
    for content in (b"install.sH", b"install.s", b"install.shh", b""):
        p.write_bytes(content)
        with pytest.raises(ReleaseError, match="isn't the file that was signed"):
            r.check(p)
    for missing in (tmp_path / "requirements.txt", tmp_path / "unknown.exe", tmp_path):
        with pytest.raises(ReleaseError):
            r.check(missing)


# ---- making one ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def maker(tmp_path, monkeypatch):
    """scripts/make_release.py on a small project of its own. uv is a stand-in: it would load the build tools from the internet."""
    spec = importlib.util.spec_from_file_location("make_release", ROOT / "scripts" / "make_release.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "pyproject.toml").write_bytes(b'[project]\nversion = "0.2.0"\n')
    (repo / "code.py").write_bytes(b"a\nb\n")
    for n in (*m.INSTALLERS, m.TOOLS):
        (repo / "scripts" / n).write_bytes(f"{n}\nline\n".encode())
    git = lambda *a: subprocess.run(["git", "-c", "user.name=x", "-c", "user.email=x@example.org", "-c", "core.autocrlf=false", *a], cwd=repo, check=True, capture_output=True)  # noqa: E731
    git("init", "-b", "master")
    git("add", ".")
    git("commit", "-m", "x")
    monkeypatch.setattr(m, "REPO", repo)
    real = m.run

    def run(*cmd, cwd=None, text=True):
        if cmd[0] != "uv":
            return real(*cmd, cwd=cwd, text=text)
        if cmd[1] == "export":
            return m.packages
        out, src = Path(cmd[cmd.index("--out-dir") + 1]), Path(cmd[-1])
        out.mkdir()
        (out / "shanidar-0.2.0-py3-none-any.whl").write_bytes((src / "code.py").read_bytes())
    m.packages = "x==1 \\\n    --hash=sha256:" + "0" * 64 + "\n"
    monkeypatch.setattr(m, "run", run)
    m.repo, m.git = repo, git
    return m


def test_from_the_commit_to_the_check(maker, tmp_path, key, capsys):
    out = tmp_path / "out"
    (maker.repo / "code.py").write_bytes(b"not committed")                                   # what lies around here doesn't get in
    data = maker.build("master", 12, out)
    r = read(data)
    assert (r.number, r.version, len(r.files)) == (12, "0.2.0", 6) and (out / r.wheel).read_bytes() == b"a\nb\n" and b"\r" not in (out / "install.ps1").read_bytes()
    maker.main(["same", str(out)])
    with pytest.raises(SystemExit, match="NOT good"):
        maker.main(["check", str(out)])                                                       # no signature yet
    (out / "release.json.minisig").write_bytes(key.sign(data))
    maker.main(["check", str(out), "--key", key.public])
    assert "The same, byte by byte: 6 files" in (said := capsys.readouterr().out) and "Good: release 12" in said
    with pytest.raises(SystemExit, match="older"):
        maker.main(["check", str(out), "--key", key.public, "--highest", "13"])
    with pytest.raises(SystemExit, match="NOT good"):
        maker.main(["check", str(out)])                                                       # the built-in keys don't know this one
    (out / "extra.exe").write_bytes(b"x")
    with pytest.raises(SystemExit, match="more in the folder than was signed: extra.exe"):
        maker.main(["check", str(out), "--key", key.public])
    (out / "extra.exe").unlink()
    (out / "install.sh").write_bytes(b"evil")
    with pytest.raises(SystemExit, match="install.sh isn't the file"):
        maker.main(["check", str(out), "--key", key.public])
    with pytest.raises(SystemExit, match="isn't empty"):
        maker.build("master", 13, out)


def test_another_commit_is_not_the_same(maker, tmp_path):
    out = tmp_path / "out"
    maker.build("master", 12, out)
    (maker.repo / "code.py").write_bytes(b"changed\n")
    maker.git("commit", "-am", "y")
    with pytest.raises(SystemExit, match="NOT the same: shanidar-0.2.0"):
        maker.main(["same", str(out), "--commit", "master"])
    maker.main(["same", str(out)])                                                            # its own commit


def test_a_package_without_a_checksum_stops_it(maker, tmp_path):
    maker.packages += "y==2\n"
    with pytest.raises(SystemExit, match="without a checksum"):
        maker.build("master", 12, tmp_path / "out")


@pytest.mark.parametrize("line", [b"x" * 10, b"A" * 400, b"RWxx", b""])
def test_a_key_of_minisign_2_is_named(line, maker, tmp_path, key):
    """Without -E, minisign 2 makes keys and signatures of a kind we can't check. That must not look like a broken file."""
    other = line == b"A" * 400
    with pytest.raises(minisign.BadSignature, match="-G -E" if other else "damaged"):
        minisign.public_key(line.decode())
    d = raw(listing())
    with pytest.raises(ReleaseError, match="-G -E" if other else "damaged|old form"):
        open_release(d, key.sign(d).replace(key.sign(d).split(b"\n")[1], line), 0, [key.public])
    maker.build("master", 12, out := tmp_path / f"out{len(line)}")
    with pytest.raises(SystemExit, match="isn't signed yet"):
        maker.main(["check", str(out), "--key", key.public])
    (out / "release.json.minisig2").write_bytes(b"x")
    with pytest.raises(SystemExit, match="release.json.minisig2 is a signature of a kind.*-G -E"):
        maker.main(["check", str(out), "--key", key.public])


def test_nothing_private_in_the_scripts_we_publish():
    """uv writes the path of its input into a list; such a path holds the name of whoever made it."""
    home = re.compile(r"(?:[A-Za-z]:[\\/]+Users|/home|/Users)[\\/]+(?![<%{$*.])[\w-]+", re.I)
    assert home.search("-r C:/Users/sara/x") and home.search(r"C:\\Users\\sara") and home.search("/home/sara/x") and not home.search(r"C:\Users\<you>")
    for f in (ROOT / "scripts").rglob("*"):
        if f.is_file() and "__pycache__" not in f.parts:
            assert not (m := home.search(f.read_text(encoding="utf-8", errors="replace"))), f"{f.name}: {m[0]}"


def test_the_real_list_of_tools_is_exact():
    lines = [ln for ln in (ROOT / "scripts" / "release-build.txt").read_text(encoding="ascii").splitlines() if ln and not ln.startswith(("#", " "))]
    assert any(ln.startswith("hatchling==") for ln in lines) and all("==" in ln and ln.endswith("\\") for ln in lines)
