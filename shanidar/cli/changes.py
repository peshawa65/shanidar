"""What `shanidar code` changed in the project, so that it can be shown (/diff) and taken back (/undo), with or without git.

The one rule: a file is only put back if it is still exactly as the assistant left it. If you or a command changed it since, nothing is
overwritten. What commands did (run_command) is not recorded: only changes made with write_file and edit_file are.
"""
import base64
import difflib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from shanidar import plain


class CantUndo(Exception):
    pass


@dataclass
class Change:
    turn: int                       # which answer it belongs to
    path: str                       # inside the project, with /
    before: bytes | None            # None: the file didn't exist
    after: bytes
    new_dirs: list[str] = field(default_factory=list)       # folders that were made for it


def read(p: Path) -> bytes | None:
    try:
        return p.read_bytes()
    except FileNotFoundError:
        return None


def as_text(data: bytes | None) -> str:
    return (data or b"").decode("utf-8", errors="replace").replace("\r\n", "\n")


def _lines(text: str) -> list[str]:
    """Only a line break ends a line. str.splitlines also ends one at a lone CR and other characters, which then wouldn't be shown."""
    return re.findall(r"[^\n]*\n|[^\n]+", text)


def diff(path: str, old: bytes | None, new: bytes | None) -> str:
    path = plain.exact(path)
    lines = difflib.unified_diff(_lines(as_text(old)), _lines(as_text(new)),
                                 fromfile=f"a/{path}" if old is not None else "/dev/null", tofile=f"b/{path}" if new is not None else "/dev/null")
    text = "".join(ln if ln.endswith("\n") else ln + "\n" for ln in lines)
    return text or ("(only line endings or bytes differ)\n" if old != new else "")


class Changes:
    def __init__(self, root: Path):
        self.root, self.done, self.turn = root, [], 0

    def _file(self, path: str) -> Path:
        """The file, if it is still a real one inside the project (it could have been replaced by a link since)."""
        p = self.root / path
        if p.is_symlink() or (p.parent.exists() and self.root not in (p.resolve(), *p.resolve().parents)):
            raise CantUndo(f"{path} now leads outside the project")
        return p

    def write(self, p: Path, path: str, before: bytes | None, after: bytes) -> None:
        """Write the approved change and remember it. `before` is what the user saw in the diff: if the file changed since, it isn't touched."""
        if read(p) != before:
            raise CantUndo(f"{path} was changed by someone else just now; read it again")
        new_dirs = []
        for d in reversed(p.relative_to(self.root).parents):
            if str(d) != "." and not (self.root / d).exists():
                (self.root / d).mkdir()
                new_dirs.append(d.as_posix())
        p.write_bytes(after)
        self.done.append(Change(self.turn, path, before, after, new_dirs))

    def last(self, whole_answer: bool) -> list[Change]:
        """What an undo would take back, newest first."""
        if not self.done:
            return []
        return [c for c in reversed(self.done) if c.turn == self.done[-1].turn] if whole_answer else [self.done[-1]]

    def undo(self, whole_answer: bool = False) -> list[Change]:
        """All of it or, if one of the files was changed since, nothing at all."""
        todo, seen = self.last(whole_answer), set()
        for c in todo:
            if c.path not in seen and read(self._file(c.path)) != c.after:
                raise CantUndo(f"{c.path} was changed since, by you or by a command. Nothing was taken back, so nothing of that is lost. "
                               "/diff shows how it is now")
            seen.add(c.path)
        for c in todo:
            p = self._file(c.path)
            if c.before is None:
                p.unlink()
                for d in reversed(c.new_dirs):
                    try:
                        (self.root / d).rmdir()              # only if it is empty again
                    except OSError:
                        break
            else:
                p.write_bytes(c.before)
            self.done.remove(c)
        return todo

    def session_diff(self) -> str:
        """Every file the assistant changed: from how it was before the session to how it is now."""
        first, last = {}, {}
        for c in self.done:
            first.setdefault(c.path, c.before)
            last[c.path] = c.after
        out = []
        for path, before in first.items():
            now = read(self.root / path)
            if now != before:
                note = f"({path}: also changed by you or by a command)\n" if now != last[path] else ""
                out.append(note + diff(path, before, now))
        return "\n".join(out)

    # ---- for saved sessions ----
    def dump(self, leave_out) -> list[dict]:
        enc = lambda b: None if b is None else base64.b64encode(b).decode()  # noqa: E731
        return [{"turn": c.turn, "path": c.path, "before": enc(c.before), "after": enc(c.after), "new_dirs": c.new_dirs}
                for c in self.done if not leave_out(c.path)]

    def load(self, saved: list[dict]) -> None:
        dec = lambda s: None if s is None else base64.b64decode(s)  # noqa: E731
        for c in saved:
            parts = Path(c["path"]).parts
            if ".." in parts or os.path.isabs(c["path"]) or Path(c["path"]).drive:
                continue
            self.done.append(Change(int(c["turn"]), c["path"], dec(c["before"]), dec(c["after"]) or b"", list(c.get("new_dirs") or [])))
        self.turn = max((c.turn for c in self.done), default=0)
