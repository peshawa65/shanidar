"""`shanidar agents sync`: keep your own copy of your agent runs (every step) and chats on your PC.

  <dir>/agents/run-<id>.json    one file per agent run, rewritten when the run changes
  <dir>/saved-chats/chat-<id>.json    one file per chat of the web page, rewritten when it goes on. It stays when the chat is deleted in the group
  <dir>/chats/chat-<id>.json    one file per other finished request
  <dir>/sync-state.json         where the last sync stopped, per coordinator, so the next one is incremental

Files are readable by you only (they hold your conversations). Default folder: ~/.shanidar/history.
"""
import json
import os
import re
from pathlib import Path

import httpx

from shanidar.worker.agent import write_private

DEFAULT_DIR = Path.home() / ".shanidar" / "history"
STATE = "sync-state.json"


def _save(path: Path, obj) -> None:
    """Owner-only, and atomic: a sync that is interrupted never leaves a half-written file."""
    tmp = path.with_name(f".{path.name}.tmp")
    write_private(tmp, json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, path)


OVERLAP_S = 60  # each sync re-reads the last minute: a change that committed a moment late is never skipped


def _rewind(cursor: str | None) -> str | None:
    if not cursor:
        return None
    t, i = cursor.split(":", 1)
    return f"{max(0.0, float(t) - OVERLAP_S)!r}:0"


def sync(http: httpx.Client, to: Path | None = None, source: str = "") -> dict:
    to = Path(to or DEFAULT_DIR).expanduser()
    for sub in ("agents", "saved-chats", "chats"):
        (to / sub).mkdir(parents=True, exist_ok=True, mode=0o700)
    state_path = to / STATE
    try:
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    except ValueError:
        state = {}  # damaged state: start over (files are rewritten, nothing is lost)
    mine = state.setdefault(source or "default", {})
    counts = {"agents": 0, "saved-chats": 0, "chats": 0}
    for kind, path, key, name in (("agents", "/history/agents", "runs", "run"), ("saved-chats", "/history/saved-chats", "chats", "chat"),
                                  ("chats", "/history/chats", "chats", "chat")):
        after = _rewind(mine.get(kind))
        while True:
            r = http.get(path, params={k: v for k, v in {"after": after, "limit": 100}.items() if v})
            if kind == "saved-chats" and r.status_code == 404:
                break                          # a group from before saved chats
            if r.status_code >= 400:
                raise RuntimeError(f"{path}: {r.status_code} {r.text[:200]}")
            page = r.json()
            for item in page[key]:
                number = str(item["id"])
                if not re.fullmatch(r"[0-9A-Za-z_-]{1,40}", number):
                    raise RuntimeError(f"{path}: the group sent a number that isn't one")
                f = to / kind / f"{name}-{number}.json"
                if not f.exists() or json.loads(f.read_text(encoding="utf-8")) != json.loads(json.dumps(item, default=str)):
                    _save(f, item)
                    counts[kind] += 1
            after = page.get("next") or after
            if page.get("next"):
                mine[kind] = page["next"]
                _save(state_path, state)   # after each page: an interrupted sync resumes where it stopped
            if not page.get("more"):
                break
    _save(state_path, state)
    return {"to": to, **counts}


def sync_command(http: httpx.Client, to: Path | None, source: str) -> str:
    r = sync(http, to, source)
    total = len(list((r["to"] / "agents").glob("run-*.json"))), sum(len(list((r["to"] / d).glob("chat-*.json"))) for d in ("chats", "saved-chats"))
    return (f"Synced to {r['to']}: {r['agents']} agent run(s) and {r['chats'] + r['saved-chats']} chat(s) new or changed. "
            f"You now have {total[0]} run(s) and {total[1]} chat(s) on this PC (readable by you only).")
