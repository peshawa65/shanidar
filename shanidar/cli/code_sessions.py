"""Saved `shanidar code` sessions: files on this PC only, readable by you only, one per session, in ~/.shanidar/code.

A session holds the conversation, which includes the parts of your files the assistant read. What came from files that look like secrets
(.env, keys) is left out, and so are the values in them wherever they turn up again. Nothing here is ever sent anywhere by itself: it goes to
the model only if you continue the session.
"""
import json
import os
import re
import secrets
import time
from pathlib import Path

from shanidar.worker.agent import write_private

LEFT_OUT = "[left out of the saved session: it looks like a secret]"


def home() -> Path:
    return Path(os.environ.get("SHANIDAR_CODE_HOME") or Path.home() / ".shanidar" / "code")


def new_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)


def secret_values(text: str) -> set[str]:
    """The values in a secrets file: what stands after = or :, and long lines of keys."""
    out = set()
    for line in text.splitlines():
        line = line.strip()
        value = re.split(r"[=:]", line, maxsplit=1)[-1].strip().rstrip(",;").strip("\"'") if re.match(r"[\w.\- \"']+[=:]", line) else line
        if len(value) >= 6 and not value.startswith(("#", "-----")):
            out.add(value)
    return out


def without(obj, values: set[str]):
    """A copy of the messages in which none of these values appear any more."""
    if isinstance(obj, str):
        for v in sorted(values, key=len, reverse=True):
            for form in {v, json.dumps(v)[1:-1], json.dumps(v, ensure_ascii=False)[1:-1]}:         # tool arguments are JSON inside a string
                obj = obj.replace(form, LEFT_OUT)
        return obj
    if isinstance(obj, list):
        return [without(x, values) for x in obj]
    if isinstance(obj, dict):
        return {k: without(x, values) for k, x in obj.items()}
    return obj


def save(session: dict) -> None:
    d = home()
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = d / f".{session['id']}.tmp"
    write_private(tmp, json.dumps(session, ensure_ascii=False))
    os.replace(tmp, d / f"{session['id']}.json")               # never half a file


def _read(p: Path) -> dict | None:
    try:
        s = json.loads(p.read_text(encoding="utf-8"))
        return s if isinstance(s, dict) and s.get("id") == p.stem and isinstance(s.get("messages"), list) and s.get("root") else None
    except (OSError, ValueError):
        return None


def all_sessions(root: Path | None = None) -> list[dict]:
    """The newest first; with `root` only those of that project folder."""
    found = [s for p in home().glob("*.json") if (s := _read(p))]
    if root is not None:
        found = [s for s in found if os.path.normcase(s["root"]) == os.path.normcase(str(root))]
    return sorted(found, key=lambda s: s.get("updated", 0), reverse=True)


def forget(session_id: str) -> bool:
    if not re.fullmatch(r"[\w-]+", session_id):
        return False
    p = home() / f"{session_id}.json"
    if not p.is_file():
        return False
    p.unlink()
    return True


def line(n: int, s: dict) -> str:
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(s.get("updated", 0)))
    asked = sum(m.get("role") == "user" for m in s["messages"])
    return f"{n:>3}  {when}  {s['id']}  {s.get('model', '')}, {asked} message{'s' if asked != 1 else ''}: {s.get('title', '')}"
