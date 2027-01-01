"""What a release consists of, and how a PC checks it.

A release is a folder with files, a list of them (release.json) and a signature of that list (release.json.minisig). Where the files come from doesn't matter for
safety: a group's server, GitHub or a USB stick can only pass them on.

    1. open_release()    the signature first, over the exact bytes of the list. Only then is the list read at all
    2.                   and it must be a release, in a form this version knows, and not older than what this PC has had
    3. Release.check()   every file before it is used: its size and its SHA-256

release.json is written so that a person can read it on the computer that signs:
    {"kind": "shanidar release", "format": 1, "number": 12, "version": "0.2.0", "date": "2027-01-10", "commit": "<40 digits of git>",
     "files": [{"name": "...", "size": 123, "sha256": "..."}]}
`number` goes up by one with each release and decides what is older. `version` is only for people."""
import datetime
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from shanidar.updates import minisign
from shanidar.updates.keys import RELEASE_KEYS

LIST, SIGNATURE, PACKAGES = "release.json", "release.json.minisig", "requirements.txt"
KIND, FORMAT = "shanidar release", 1
MAX_LIST, MAX_FILE, MAX_FILES, MAX_NUMBER = 256 * 1024, 2 * 1024 ** 3, 200, 1_000_000
FIELDS, FILE_FIELDS = {"kind", "format", "number", "version", "date", "commit", "files"}, {"name", "size", "sha256"}
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,119}")
_WINDOWS = re.compile(r"(?:con|prn|aux|nul|com[0-9]|lpt[0-9])(?:\..*)?", re.I)             # devices, not files


class ReleaseError(Exception):
    """Why this release isn't used, in a sentence for the person. Nothing was installed."""


@dataclass(frozen=True)
class File:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Release:
    number: int
    version: str
    date: str
    commit: str
    files: dict[str, File]

    @property
    def wheel(self) -> str:
        return f"shanidar-{self.version}-py3-none-any.whl"

    def check(self, path: Path, name: str | None = None) -> Path:
        """Is this really that file of the release? `name`: if it is stored under another one."""
        want = self.files.get(name or Path(path).name)
        if want is None:
            raise ReleaseError(f"{name or Path(path).name} isn't part of this release")
        h, size = hashlib.sha256(), 0
        try:
            with open(path, "rb") as f:
                while size <= want.size and (piece := f.read(1 << 20)):
                    size += len(piece)
                    h.update(piece)
        except OSError as e:
            raise ReleaseError(f"{want.name} can't be read: {e.strerror or e}") from None
        if size != want.size or h.hexdigest() != want.sha256:
            raise ReleaseError(f"{want.name} isn't the file that was signed (damaged on the way, or changed)")
        return Path(path)


def open_release(data: bytes, signature: bytes, highest: int = 0, keys=None) -> Release:
    """`highest`: the highest number this PC has ever accepted. Raises ReleaseError."""
    keys = RELEASE_KEYS if keys is None else keys
    if len(data) > MAX_LIST:
        raise ReleaseError("the list of files is too long to be one")
    if not keys:
        raise ReleaseError("this version of Shanidar knows no key for releases yet")
    try:
        minisign.verify(data, signature, keys)
    except minisign.BadSignature as e:
        raise ReleaseError(str(e)) from None
    r = read(data)
    if r.number < highest:
        raise ReleaseError(f"release {r.number} is older than what this PC has had already (release {highest})")
    return r


def _once(pairs: list) -> dict:
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("a field is there twice")
    return d


def _no_such_number(x):
    raise ValueError(f"{x} isn't a number")


def strict_json(data: bytes):
    """Raises ValueError (also for bytes that aren't UTF-8) or RecursionError."""
    return json.loads(data.decode("utf-8"), object_pairs_hook=_once, parse_constant=_no_such_number)


def read(data: bytes) -> Release:
    """The list itself. Strict: what this version doesn't know could matter, so it is refused. A later form gets another `format`."""
    try:
        d = strict_json(data)
        if not isinstance(d, dict) or d.get("kind") != KIND:
            raise ValueError("it isn't a release of Shanidar")
        if type(d.get("format")) is not int or d["format"] != FORMAT:
            raise ReleaseError("this release has a newer form than this version of Shanidar knows. Install it again with the command on our website")
        if set(d) != FIELDS:
            raise ValueError(f"unexpected fields: {', '.join(sorted(set(d) ^ FIELDS))}")
        if type(d["number"]) is not int or not 0 < d["number"] <= MAX_NUMBER:
            raise ValueError("its number isn't one")
        for field, form in (("version", r"[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,4}"), ("date", r"[0-9]{4}-[0-9]{2}-[0-9]{2}"), ("commit", r"[0-9a-f]{40}")):
            if not isinstance(d[field], str) or not re.fullmatch(form, d[field]):
                raise ValueError(f"its {field} isn't one")
        datetime.date.fromisoformat(d["date"])
        if not isinstance(d["files"], list) or not 0 < len(d["files"]) <= MAX_FILES:
            raise ValueError("it lists no files, or too many")
        files: dict[str, File] = {}
        for f in d["files"]:
            if not isinstance(f, dict) or set(f) != FILE_FIELDS:
                raise ValueError("a file in it has unexpected fields")
            if not good_name(f["name"]):
                raise ValueError("a file in it has a name that isn't allowed")
            if type(f["size"]) is not int or not 0 < f["size"] <= MAX_FILE or not isinstance(f["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", f["sha256"]):
                raise ValueError(f"the size or checksum of {f['name']} isn't one")
            files[f["name"]] = File(**f)
        if len({n.lower() for n in files}) != len(d["files"]):
            raise ValueError("two files have the same name")                # Windows and macOS don't tell "A" from "a"
    except (ValueError, RecursionError) as e:                                # also: not UTF-8, not JSON
        raise ReleaseError(f"the list of files can't be used: {e}") from None
    r = Release(d["number"], d["version"], d["date"], d["commit"], files)
    for need in (r.wheel, PACKAGES):
        if need not in files:
            raise ReleaseError(f"the release isn't complete: {need} is missing")
    return r


def good_name(name) -> bool:
    """Only a plain name: no folder, no drive, nothing a system reads in its own way."""
    return isinstance(name, str) and _NAME.fullmatch(name) is not None and ".." not in name and not name.endswith(".") and not _WINDOWS.fullmatch(name) \
        and name.lower() not in (LIST, SIGNATURE)


def write(number: int, version: str, date: str, commit: str, folder: Path, names: list[str]) -> bytes:
    """The list for these files. What comes out is read again, so nothing can be signed that no PC would accept."""
    files = []
    for n in sorted(names):
        p = Path(folder) / n
        files.append({"name": n, "size": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    head = {"kind": KIND, "format": FORMAT, "number": number, "version": version, "date": date, "commit": commit}
    data = (json.dumps({**head, "files": files}, indent=2) + "\n").encode("ascii")
    read(data)
    return data
