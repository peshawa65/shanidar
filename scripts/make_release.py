"""Builds a release and the list of its files (release.json), or checks a finished one. Needs git and uv. It never signs: that happens on a computer without a
network, with minisign (docs/releasing.md). What a release is and how a PC checks it: shanidar/updates/release.py.

    uv run python scripts/make_release.py build --number 12 --out D:\\release-12 [--commit master]
    uv run python scripts/make_release.py same D:\\release-12 [--commit master]           build it again and compare every byte
    uv run python scripts/make_release.py check D:\\release-12 [--key RW...] [--highest 11]     signed, whole, and nothing else in the folder?

If the main key was lost or stolen (docs/releasing.md):
    uv run python scripts/make_release.py keys --number 1 --main new-main.pub --spare new-spare.pub --last-release 14 --out D:\\keys
    uv run python scripts/make_release.py check-keys D:\\keys\\keys-1.json --spare-now shanidar-spare.pub

Everything comes from one commit, not from the files that lie around here. Nothing depends on the time or the computer, so two people get the same bytes."""
import argparse
import datetime
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from shanidar.updates import keylist, minisign, release  # noqa: E402

INSTALLERS = ("install.ps1", "install.sh", "install-worker.ps1", "install-worker.sh")
TOOLS = "release-build.txt"                       # the exact versions that build the wheel


def run(*cmd, cwd=None, text=True):
    r = subprocess.run([str(c) for c in cmd], cwd=cwd or REPO, capture_output=True, text=text, **({"encoding": "utf-8"} if text else {}),
                       env={**os.environ, "SOURCE_DATE_EPOCH": "1580601600"})
    if r.returncode:
        err = r.stderr if text else r.stderr.decode("utf-8", "replace")
        raise SystemExit(f"{cmd[0]} {cmd[1]} failed:\n{err.strip()[-2000:]}")
    return r.stdout


def source(commit: str, to: Path) -> None:
    """The commit's files exactly as git has them. Without these settings Windows would change the line ends."""
    tar = run("git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "archive", "--format=tar", commit, text=False)
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(to, filter="data")


def build(commit: str, number: int, out: Path) -> bytes:
    """Puts the files of the release into `out` (new or empty). Returns release.json, which is there too."""
    commit = run("git", "rev-parse", "--verify", f"{commit}^{{commit}}").strip()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} isn't empty")
    out.mkdir(parents=True, exist_ok=True)
    when = datetime.datetime.fromtimestamp(int(run("git", "show", "-s", "--format=%ct", commit)), datetime.timezone.utc).date().isoformat()
    with tempfile.TemporaryDirectory(prefix="shanidar-release-") as tmp:
        src, wheels = Path(tmp) / "src", Path(tmp) / "wheels"
        source(commit, src)
        version = tomllib.loads((src / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
        run("uv", "build", "--wheel", "--quiet", "--build-constraints", src / "scripts" / TOOLS, "--require-hashes", "--out-dir", wheels, src, cwd=src)
        made = list(wheels.glob("*.whl"))
        if len(made) != 1:
            raise SystemExit(f"expected one wheel, got {len(made)}")
        shutil.copyfile(made[0], out / made[0].name)
        packages = run("uv", "export", "--frozen", "--quiet", "--no-dev", "--no-emit-project", "--no-header", "--no-annotate", "--format", "requirements-txt", cwd=src)
        bare = [ln for ln in packages.splitlines() if "==" in ln and not ln.rstrip().endswith("\\")]
        if not packages.strip() or bare or "--hash=sha256:" not in packages:
            raise SystemExit("the list of packages has one without a checksum")
        (out / release.PACKAGES).write_bytes(packages.replace("\r\n", "\n").encode("ascii"))
        for name in INSTALLERS:
            shutil.copyfile(src / "scripts" / name, out / name)
    data = release.write(number, version, when, commit, out, [made[0].name, release.PACKAGES, *INSTALLERS])
    (out / release.LIST).write_bytes(data)
    return data


def same(folder: Path, commit: str | None) -> None:
    old = (folder / release.LIST).read_bytes()
    r = release.read(old)
    with tempfile.TemporaryDirectory(prefix="shanidar-again-") as tmp:
        new = release.read(build(commit or r.commit, r.number, Path(tmp) / "out"))
    wrong = [n for n in sorted({*r.files, *new.files}) if r.files.get(n) != new.files.get(n)]
    if wrong or (r.version, r.date, r.commit) != (new.version, new.date, new.commit):
        raise SystemExit(f"NOT the same: {', '.join(wrong) or 'version, date or commit'}")
    for n in r.files:
        r.check(folder / n)
    print(f"The same, byte by byte: {len(r.files)} files of release {r.number} ({r.version}, commit {r.commit[:12]}).")


def signature_of(p: Path) -> bytes:
    good, other = p.with_name(p.name + ".minisig"), p.with_name(p.name + ".minisig2")
    if not good.is_file() and other.is_file():
        raise release.ReleaseError(f"{other.name} is a signature {minisign.OTHER_KIND}")
    if not good.is_file():
        raise release.ReleaseError(f"{good.name} is missing: {p.name} isn't signed yet")
    return good.read_bytes()


def pub(path: Path) -> str:
    try:
        return minisign.key_file(path.read_text(encoding="utf-8"))
    except (minisign.BadSignature, UnicodeDecodeError) as e:
        raise release.ReleaseError(f"{path.name}: {e}") from None


def new_keys(a) -> None:
    """A list of keys for the spare key to sign. It replaces all keys that count now."""
    p = a.out / f"keys-{a.number}.json"
    if p.exists():
        raise SystemExit(f"{p} is there already")
    data = keylist.write(a.number, a.date or datetime.datetime.now(datetime.timezone.utc).date().isoformat(), [pub(x) for x in a.main], [pub(x) for x in a.spare], a.last_release)
    a.out.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    print(data.decode("ascii"), end="")
    print(f"Written: {p}. Next: sign it with the spare key that counts now, and bring {p.name}.minisig back into this folder.", file=sys.stderr)


def check_keys(p: Path, spare_now: list[Path], number_now: int) -> None:
    now = keylist.in_program()
    if spare_now:
        now = keylist.Keys(number_now, (), tuple(pub(x) for x in spare_now), 0)
    k = keylist.next_keys(now, p.read_bytes(), signature_of(p))
    if p.name != f"keys-{k.number}.json":
        raise release.ReleaseError(f"it must be called keys-{k.number}.json")
    print(f"Good: list of keys {k.number} is signed by the spare key that counts now. From then on only these sign releases: {', '.join(k.release)}")


def check(folder: Path, keys: list[str] | None, highest: int) -> None:
    r = release.open_release((folder / release.LIST).read_bytes(), signature_of(folder / release.LIST), highest, keys)
    for n in r.files:
        r.check(folder / n)
    if extra := {p.name for p in folder.iterdir()} - {*r.files, release.LIST, release.SIGNATURE}:
        raise release.ReleaseError(f"there is more in the folder than was signed: {', '.join(sorted(extra))}")
    print(f"Good: release {r.number} ({r.version}, {r.date}, commit {r.commit[:12]}) is signed, and all {len(r.files)} files are whole.")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True)
    b = sub.add_parser("build")
    b.add_argument("--number", type=int, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--commit", default="master")
    s = sub.add_parser("same")
    s.add_argument("folder", type=Path)
    s.add_argument("--commit")
    c = sub.add_parser("check")
    c.add_argument("folder", type=Path)
    c.add_argument("--key", action="append", help="instead of the keys in shanidar/updates/keys.py")
    c.add_argument("--highest", type=int, default=0)
    k = sub.add_parser("keys")
    k.add_argument("--number", type=int, required=True)
    k.add_argument("--main", type=Path, action="append", required=True)
    k.add_argument("--spare", type=Path, action="append", required=True)
    k.add_argument("--last-release", type=int, required=True, help="the number of the last release that was really ours")
    k.add_argument("--out", type=Path, required=True)
    k.add_argument("--date")
    ck = sub.add_parser("check-keys")
    ck.add_argument("file", type=Path)
    ck.add_argument("--spare-now", type=Path, action="append", default=[], help="the spare key that counts now, if it isn't the one in the program")
    ck.add_argument("--number-now", type=int, default=0)
    a = p.parse_args(argv)
    try:
        if a.what == "build":
            print(build(a.commit, a.number, a.out).decode("ascii"), end="")
            print(f"Built in {a.out}. Next: take {release.LIST} to the computer that signs, and bring {release.SIGNATURE} back into this folder.", file=sys.stderr)
        elif a.what == "same":
            same(a.folder, a.commit)
        elif a.what == "keys":
            new_keys(a)
        elif a.what == "check-keys":
            check_keys(a.file, a.spare_now, a.number_now)
        else:
            check(a.folder, a.key, a.highest)
    except (release.ReleaseError, OSError) as e:
        raise SystemExit(f"NOT good: {e}") from None


if __name__ == "__main__":
    main()
