"""Which keys count, when that has to change: the main key was lost, or someone stole it.

There are two kinds of keys. The main key signs releases. The spare key signs only lists of keys (keys-1.json, keys-2.json ...), and lies somewhere else. A list
replaces all keys that counted before:
    {"kind": "shanidar keys", "format": 1, "number": 1, "date": "2027-05-01", "release": ["RW..."], "spare": ["RW..."], "last_release": 14}
`last_release` is the last one that was really ours. Whoever stole the main key could have signed a release with a huge number, and then a PC would take every later
one for an old one. So with a new list a PC counts on from `last_release`.

A PC starts from the keys in its program (keys.py) and goes from list to list. Each must be signed by a spare key that counted before it. So every list stays published.
What is stored here is checked again at every start, like something that has just been downloaded."""
import datetime
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from shanidar.updates import keys as built_in
from shanidar.updates import minisign, release
from shanidar.updates.release import ReleaseError

KIND, FORMAT, MAX_LIST, MAX_KEYS, MAX_NUMBER = "shanidar keys", 1, 16 * 1024, 3, 1000
FIELDS = {"kind", "format", "number", "date", "release", "spare", "last_release"}
STATE = "accepted.json"
_FILE = re.compile(r"keys-([1-9][0-9]{0,3})\.json")


@dataclass(frozen=True)
class Keys:
    number: int
    release: tuple[str, ...]
    spare: tuple[str, ...]
    last_release: int


def in_program() -> Keys:
    return Keys(built_in.NUMBER, built_in.RELEASE_KEYS, built_in.SPARE_KEYS, built_in.LAST_RELEASE)


def read(data: bytes) -> Keys:
    try:
        d = release.strict_json(data)
        if not isinstance(d, dict) or d.get("kind") != KIND:
            raise ValueError("it isn't a list of Shanidar's keys")
        if type(d.get("format")) is not int or d["format"] != FORMAT:
            raise ReleaseError("this list of keys has a newer form than this version of Shanidar knows. Install it again with the command on our website")
        if set(d) != FIELDS:
            raise ValueError(f"unexpected fields: {', '.join(sorted(set(d) ^ FIELDS))}")
        for field, least, most in (("number", 1, MAX_NUMBER), ("last_release", 0, release.MAX_NUMBER)):
            if type(d[field]) is not int or not least <= d[field] <= most:
                raise ValueError(f"its {field} isn't one")
        if not isinstance(d["date"], str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", d["date"]):
            raise ValueError("its date isn't one")
        datetime.date.fromisoformat(d["date"])
        seen = []
        for field in ("release", "spare"):
            if not isinstance(d[field], list) or not 0 < len(d[field]) <= MAX_KEYS or not all(isinstance(k, str) for k in d[field]):
                raise ValueError(f"its {field} keys aren't any")
            seen += [minisign.raw_key(k) for k in d[field]]
        if len({k[2:10] for k in seen}) != len(seen) or len({k[10:] for k in seen}) != len(seen):
            raise ValueError("a key is in it twice")                 # above all: the same one as main and as spare key
    except minisign.BadSignature as e:
        raise ReleaseError(f"the list of keys can't be used: {e}") from None
    except (ValueError, RecursionError) as e:
        raise ReleaseError(f"the list of keys can't be used: {e}") from None
    return Keys(d["number"], tuple(d["release"]), tuple(d["spare"]), d["last_release"])


def next_keys(now: Keys, data: bytes, signature: bytes) -> Keys:
    """The keys after this list, if a spare key that counts now has signed it. Otherwise ReleaseError, and nothing changes."""
    if len(data) > MAX_LIST:
        raise ReleaseError("the list of keys is too long to be one")
    if not now.spare:
        raise ReleaseError("this version of Shanidar knows no spare key yet")
    try:
        minisign.verify(data, signature, now.spare)
    except minisign.BadSignature as e:
        raise ReleaseError(f"the list of keys isn't accepted: {e}") from None
    new = read(data)
    if new.number <= now.number:
        raise ReleaseError(f"list of keys {new.number} is not newer than the one this PC has ({now.number})")
    return new


class Accepted:
    """What this PC has accepted: lists of keys, and the highest release number. In a folder of its own, for one user."""

    def __init__(self, folder: Path, start: Keys | None = None):
        self.folder, self.start = Path(folder), start or in_program()
        self.keys = self.start
        for n, p in sorted((int(m[1]), p) for p in (self.folder.iterdir() if self.folder.is_dir() else ()) if (m := _FILE.fullmatch(p.name))):
            if n <= self.keys.number:                               # the program has come further by itself
                continue
            try:
                new = next_keys(self.keys, _small(p), _small(p.with_name(p.name + ".minisig")))
            except (ReleaseError, OSError):
                continue                                            # half stored before the power went, or changed: as if it weren't here
            if new.number == n:
                self.keys = new
        self.highest, self.doubtful = self._numbers()

    def _numbers(self) -> tuple[int, bool]:
        """(the highest release number, was there one that nobody of us made?)"""
        try:
            d = json.loads(_small(self.folder / STATE))
            under, highest, doubtful = d["keys"], d["highest"], d["doubtful"]
            if type(under) is not int or type(highest) is not int or type(doubtful) is not bool or highest < 0:
                raise ValueError
        except (OSError, ValueError, KeyError, TypeError, ReleaseError):
            return self.keys.last_release, False
        if under < self.keys.number:                                # a new list came after that: count on from our last one
            return self.keys.last_release, doubtful or highest > self.keys.last_release
        return highest, doubtful

    def add_keys(self, data: bytes, signature: bytes) -> bool:
        """A list of keys from anywhere. True: it is new, and counts from now on. An older one is no mistake: servers pass on all of them."""
        if len(data) <= MAX_LIST:
            try:
                if read(data).number <= self.keys.number:           # not checked whose it is, and not used either
                    return False
            except ReleaseError:
                pass                                                # next_keys says what is wrong, after the signature
        new = next_keys(self.keys, data, signature)
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        name = f"keys-{new.number}.json"
        _store(self.folder / f"{name}.minisig", signature)
        _store(self.folder / name, data)                            # last: without it the other one is nothing
        self.keys = new
        self.highest, self.doubtful = self._numbers()
        self._save()
        return True

    def open(self, data: bytes, signature: bytes) -> release.Release:
        return release.open_release(data, signature, self.highest, self.keys.release)

    def installed(self, r: release.Release) -> None:
        """After the switch to this release. From now on nothing older is accepted."""
        self.highest, self.doubtful = max(self.highest, r.number), False
        self._save()

    def _save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        _store(self.folder / STATE, json.dumps({"keys": self.keys.number, "highest": self.highest, "doubtful": self.doubtful}).encode())


def _small(p: Path) -> bytes:
    with open(p, "rb") as f:
        data = f.read(MAX_LIST + 1)
    if len(data) > MAX_LIST:
        raise ReleaseError(f"{p.name} is too long")
    return data


def _store(p: Path, data: bytes) -> None:
    """Whole or not at all, also when the power goes."""
    tmp = p.with_name(p.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def write(number: int, date: str, main: list[str], spare: list[str], last_release: int) -> bytes:
    """A new list, for the spare key to sign. Read again, so nothing can be signed that no PC would accept."""
    data = (json.dumps({"kind": KIND, "format": FORMAT, "number": number, "date": date, "release": main, "spare": spare, "last_release": last_release}, indent=2) + "\n").encode("ascii")
    read(data)
    return data
