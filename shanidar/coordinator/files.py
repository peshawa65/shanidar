"""Persistent files: named workspaces of files on trusted storage, separate from the computers doing the work.

Files live on the coordinator's disk under data/files/<user_id>/<file_id>. The name a user gives a file is only
stored in the database and never becomes part of a path, so a name like "../../admin.key" is just a (rejected)
name, not a way out of the folder. Files are private to their owner and are never sent to volunteer computers:
agents read and write them on the coordinator, and anything an agent passes on to code runs as a private job,
which only trusted computers take.

Limits (placeholders, change with env vars): SHANIDAR_STORAGE_QUOTA_MB per user (default 1024) and
SHANIDAR_MAX_FILE_MB per upload (default 200). Text written by agents or "Save to files" is capped at 1 MB.
"""
import asyncio
import hashlib
import json
import mimetypes
import os
import re
import secrets
import unicodedata
from contextlib import contextmanager
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from shanidar.coordinator import auth
from shanidar.fitting import weight
from shanidar.coordinator.db import now, tx

QUOTA_MB = float(os.environ.get("SHANIDAR_STORAGE_QUOTA_MB", "1024"))
MAX_FILE_MB = float(os.environ.get("SHANIDAR_MAX_FILE_MB", "200"))
MAX_TEXT_BYTES = 1_000_000      # text saved by agents or from results
READ_CHUNK = 3_600              # characters an agent gets per read (tool results are cut at 4,000)
DEFAULT_WORKSPACE = "My files"
CHUNK = 1 << 16

SCHEMA = """
CREATE TABLE IF NOT EXISTS workspaces (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    name TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE(user_id, name)
);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    workspace_id INTEGER NOT NULL REFERENCES workspaces(id),
    user_id INTEGER NOT NULL REFERENCES users(id),
    name TEXT NOT NULL,
    size INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'upload',   -- upload | saved | agent:<run id>
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE(workspace_id, name)
);
CREATE INDEX IF NOT EXISTS files_user ON files(user_id);
"""

BAD_CHARS = set('/\\:*?"<>|')
TEXT_EXT = {".txt", ".md", ".csv", ".tsv", ".json", ".jsonl", ".py", ".log", ".yaml", ".yml", ".toml", ".ini",
            ".xml", ".html", ".js", ".ts", ".sql", ".sh", ".r", ".tex"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp", ".avif"}


# ---------- helpers ----------

def init(conn) -> None:
    conn.executescript(SCHEMA)


def _ready(state) -> None:
    if not getattr(state, "files_ready", False):
        init(state.db.conn)
        state.files_ready = True
        root = getattr(getattr(state, "storage", None), "root", None)
        if root:
            _after_a_crash(state.db.conn, root)


def _after_a_crash(conn, root: Path) -> None:
    """Files that were moved aside to be deleted (_deleting) when the program died. If the delete was never saved, the file still has
    its row: its bytes go back. Otherwise they are erased. The row must match the bytes, because its number may be a new file's by
    now, and a file that is in its place is never touched."""
    aside = list((root / "files").glob("*/.deleted-*"))
    if not aside:
        return
    with tx(conn):                                       # so no delete is halfway while we look
        for p in aside:
            m = re.fullmatch(r"\.deleted-(\d+)-[0-9a-f]+", p.name)
            row = m and conn.execute("SELECT * FROM files WHERE id = ? AND user_id = ?", (int(m[1]), int(p.parent.name))).fetchone()
            try:
                if row and not (p.parent / m[1]).exists() and p.stat().st_size == row["size"] and _sha256(p) == row["sha256"]:
                    os.replace(p, p.parent / m[1])
                else:
                    p.unlink(missing_ok=True)
            except OSError:
                continue                                 # in use, or erased just now by the delete itself


def _sha256(p: Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def quota_bytes() -> int:
    return int(QUOTA_MB * 1024 * 1024)


def max_file_bytes() -> int:
    return int(MAX_FILE_MB * 1024 * 1024)


def clean_name(name: str, what: str = "file", max_len: int = 200) -> str:
    """A safe display name: no path separators, no control characters, nothing Windows can't store."""
    n = unicodedata.normalize("NFC", str(name or "")).strip()
    if not n:
        raise HTTPException(422, f"give the {what} a name")
    if len(n) > max_len:
        raise HTTPException(422, f"{what} names can be at most {max_len} characters")
    if n in (".", "..") or n.endswith(".") or any(c in BAD_CHARS or ord(c) < 32 or ord(c) == 127 for c in n):
        raise HTTPException(422, f"a {what} name can't contain / \\ : * ? \" < > | or end with a dot")
    return n


def kind_of(name: str) -> str:
    ext = Path(name).suffix.lower()
    if ext in (".csv", ".tsv"):
        return "csv"
    if ext in (".json", ".jsonl"):
        return "json"
    if ext in IMAGE_EXT:
        return "image"
    return "text" if ext in TEXT_EXT else "other"


def _user_dir(root: Path, user_id: int) -> Path:
    d = root / "files" / str(int(user_id))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _path(root: Path, f: dict) -> Path:
    return _user_dir(root, f["user_id"]) / str(int(f["id"]))


def usage(conn, user_id: int) -> dict:
    r = conn.execute("SELECT COALESCE(SUM(size), 0) AS b, COUNT(*) AS n FROM files WHERE user_id = ?",
                     (user_id,)).fetchone()
    return {"used_bytes": r["b"], "quota_bytes": quota_bytes(), "files": r["n"],
            "max_file_bytes": max_file_bytes()}


def _file_view(f) -> dict:
    d = dict(f)
    d["kind"] = kind_of(d["name"])
    return d


def _ws_view(conn, w) -> dict:
    d = dict(w)
    r = conn.execute("SELECT COUNT(*) AS n, COALESCE(SUM(size), 0) AS b FROM files WHERE workspace_id = ?",
                     (d["id"],)).fetchone()
    d["file_count"], d["bytes"] = r["n"], r["b"]
    return d


def get_workspace(conn, ws_id: int, user: dict) -> dict:
    w = conn.execute("SELECT * FROM workspaces WHERE id = ?", (ws_id,)).fetchone()
    if w is None or w["user_id"] != user["id"]:
        raise HTTPException(404, "workspace not found")  # same answer whether it exists or not
    return dict(w)


def get_file(conn, file_id: int, user: dict) -> dict:
    f = conn.execute("SELECT * FROM files WHERE id = ?", (file_id,)).fetchone()
    if f is None or f["user_id"] != user["id"]:
        raise HTTPException(404, "file not found")
    return dict(f)


def workspaces(conn, user: dict) -> list[dict]:
    rows = conn.execute("SELECT * FROM workspaces WHERE user_id = ? ORDER BY name COLLATE NOCASE", (user["id"],)).fetchall()
    if not rows:
        create_workspace(conn, user, DEFAULT_WORKSPACE)
        rows = conn.execute("SELECT * FROM workspaces WHERE user_id = ?", (user["id"],)).fetchall()
    return [_ws_view(conn, w) for w in rows]


def create_workspace(conn, user: dict, name: str) -> dict:
    name = clean_name(name, "workspace", 80)
    t = now()
    with tx(conn):
        if conn.execute("SELECT 1 FROM workspaces WHERE user_id = ? AND name = ?", (user["id"], name)).fetchone():
            raise HTTPException(409, f"you already have a workspace called {name}")
        cur = conn.execute("INSERT INTO workspaces(user_id, name, created_at, updated_at) VALUES (?,?,?,?)",
                           (user["id"], name, t, t))
    return _ws_view(conn, conn.execute("SELECT * FROM workspaces WHERE id = ?", (cur.lastrowid,)).fetchone())


def _free_name(conn, ws_id: int, name: str) -> str:
    """'data.csv' -> 'data (2).csv' -> 'data (3).csv' ... until unused."""
    if not conn.execute("SELECT 1 FROM files WHERE workspace_id = ? AND name = ?", (ws_id, name)).fetchone():
        return name
    p = Path(name)
    stem, ext = (p.stem, p.suffix) if p.suffix and p.stem else (name, "")
    for i in range(2, 10_000):
        cand = f"{stem} ({i}){ext}"
        if not conn.execute("SELECT 1 FROM files WHERE workspace_id = ? AND name = ?", (ws_id, cand)).fetchone():
            return cand
    raise HTTPException(409, "too many files with that name")


def store(conn, root: Path, user: dict, ws: dict, name: str, tmp: Path, size: int, sha: str,
          conflict: str = "error", source: str = "upload") -> dict:
    """Moves a fully written temp file into place. Quota and name conflicts are checked in one transaction."""
    name = clean_name(name)
    t = now()
    try:
        with tx(conn):
            existing = conn.execute("SELECT * FROM files WHERE workspace_id = ? AND name = ?",
                                    (ws["id"], name)).fetchone()
            if existing and conflict == "rename":
                name, existing = _free_name(conn, ws["id"], name), None
            elif existing and conflict != "replace":
                raise HTTPException(409, f"{name} already exists in {ws['name']}")
            used = usage(conn, user["id"])["used_bytes"] - (existing["size"] if existing else 0)
            if used + size > quota_bytes():
                raise HTTPException(413, f"not enough space: this needs {_fmt(size)} and you have "
                                         f"{_fmt(max(0, quota_bytes() - used))} left of {_fmt(quota_bytes())}")
            if existing:
                fid = existing["id"]
                conn.execute("UPDATE files SET size = ?, sha256 = ?, source = ?, updated_at = ? WHERE id = ?",
                             (size, sha, source, t, fid))
            else:
                fid = conn.execute(
                    "INSERT INTO files(workspace_id, user_id, name, size, sha256, source, created_at, updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?)", (ws["id"], user["id"], name, size, sha, source, t, t)).lastrowid
            conn.execute("UPDATE workspaces SET updated_at = ? WHERE id = ?", (t, ws["id"]))
            os.replace(tmp, _user_dir(root, user["id"]) / str(fid))  # inside the tx: row and bytes land together
    finally:
        tmp.unlink(missing_ok=True)
    return _file_view(conn.execute("SELECT * FROM files WHERE id = ?", (fid,)).fetchone())


def _tmp(root: Path, user_id: int) -> Path:
    return _user_dir(root, user_id) / f".upload-{secrets.token_hex(8)}"


def save_text(conn, root: Path, user: dict, ws: dict, name: str, content: str, conflict: str = "rename",
              source: str = "saved") -> dict:
    data = content.encode("utf-8")
    if len(data) > MAX_TEXT_BYTES:
        raise HTTPException(413, f"text too large (max {_fmt(MAX_TEXT_BYTES)})")
    tmp = _tmp(root, user["id"])
    tmp.write_bytes(data)
    return store(conn, root, user, ws, name, tmp, len(data), hashlib.sha256(data).hexdigest(), conflict, source)


def _forget_text(conn, gone: list[dict]) -> None:
    """Knowledge keeps the text of files in pieces. It goes together with the file, not only when the collection is next brought up to date."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'knowledge_chunks'").fetchone():
        for f in gone:
            conn.execute("DELETE FROM knowledge_chunks WHERE file_id = ?", (f["id"],))
            conn.execute("DELETE FROM knowledge_files WHERE file_id = ?", (f["id"],))


@contextmanager
def _deleting(conn, root: Path, gone: list[dict]):
    """A transaction that deletes the rows of these files (in its body) and their bytes. SQLite gives a freed number to the next new
    file as soon as this commits, so the old bytes leave their place before that: otherwise the delete could take a new file."""
    aside: list[tuple[Path, Path]] = []

    def put_back():
        while aside:
            here, there = aside.pop()
            if not here.exists():
                os.replace(there, here)
    try:
        with tx(conn):
            try:
                yield
                _forget_text(conn, gone)
                for f in gone:
                    here = _path(root, f)
                    there = here.with_name(f".deleted-{here.name}-{secrets.token_hex(8)}")     # its number: see _after_a_crash
                    try:
                        os.replace(here, there)
                    except FileNotFoundError:
                        continue
                    except PermissionError:                 # Windows: someone is reading it right now
                        raise HTTPException(409, "a file is being used at the moment. Try again in a few seconds") from None
                    aside.append((here, there))
            except BaseException:
                put_back()                                  # while no one else can save a file in its place
                raise
    except BaseException:
        put_back()                                          # saving the delete itself failed: nothing was deleted
        raise
    for _, there in aside:
        there.unlink(missing_ok=True)


def delete_file(conn, root: Path, f: dict) -> None:
    with _deleting(conn, root, [f]):
        conn.execute("DELETE FROM files WHERE id = ?", (f["id"],))


def _fmt(b: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if b < 1024 or unit == "GB":
            return f"{b:.0f} {unit}" if unit == "B" else f"{b:.3g} {unit}"
        b /= 1024
    return f"{b:.3g} TB"


# ---------- agent tools ----------

AGENT_FUNCS = {
    "list_workspace_files": "workspace:list",
    "read_workspace_file": "workspace:read",
    "write_workspace_file": "workspace:write",
}


def agent_schemas(conn, user: dict, ws_ids: list[int]) -> list[dict]:
    names = [get_workspace(conn, i, user)["name"] for i in ws_ids]  # 404 if one is gone or not the user's
    ws_prop = {"type": "string", "enum": names, "description": "Workspace name" +
               ("" if len(names) > 1 else f" (only one: {names[0]})")}
    req = ["workspace"] if len(names) > 1 else []
    return [
        {"type": "function", "function": {
            "name": "list_workspace_files", "description": "List the files in the user's workspace (name, size).",
            "parameters": {"type": "object", "properties": {"workspace": ws_prop}, "required": req}}},
        {"type": "function", "function": {
            "name": "read_workspace_file",
            "description": f"Read a text file (CSV, JSON, text, code) from the user's workspace. Returns the whole "
                           f"file when it is under {READ_CHUNK} characters; for a longer file the result says which "
                           f"offset to read next. Read a file once, then use what it returned.",
            "parameters": {"type": "object", "properties": {
                "workspace": ws_prop, "name": {"type": "string", "description": "File name"},
                "offset": {"type": "integer", "description": "Leave out, unless a previous read told you an offset"}},
                "required": req + ["name"]}}},
        {"type": "function", "function": {
            "name": "write_workspace_file",
            "description": "Save a text file in the user's workspace (replaces a file with the same name).",
            "parameters": {"type": "object", "properties": {
                "workspace": ws_prop, "name": {"type": "string", "description": "File name, e.g. summary.md"},
                "content": {"type": "string", "description": "Full text of the file"}},
                "required": req + ["name", "content"]}}},
    ]


def piece(text: str, off: int, room: int | None) -> str:
    """The next part of a long text for a model: at most READ_CHUNK characters, no more than fits, and ending with a whole line. Half a
    line is dangerous: a model took the end of one for a value (2026-12-24)."""
    part = text[off:off + READ_CHUNK]
    while room and len(part) > 600 and weight(part) > room:
        part = part[:max(600, int(len(part) * room / weight(part)) - 1)]
    if off + len(part) < len(text) and (cut := part.rfind("\n") + 1) > len(part) // 3:
        part = part[:cut]
    return part


def more_follows(offset: int) -> str:
    """At the end of a piece, because that is what a model sees last: else it takes the nearest thing it saw for the answer."""
    return f"\n[This is not the end. If what you need isn't above, don't guess: read on with offset {offset}]"


def agent_call(conn, root: Path, user: dict, run: dict, ws_ids: list[int], op: str, args: dict, room: int | None = None) -> str:
    """Runs one workspace tool for an agent. Only the workspaces the user gave this run are reachable."""
    allowed = []
    for i in ws_ids:
        try:
            allowed.append(get_workspace(conn, i, user))
        except HTTPException:
            pass
    if not allowed:
        return json.dumps({"error": "the workspace given to this task no longer exists"})
    wanted = args.get("workspace")
    ws = next((w for w in allowed if w["name"] == wanted), None) if wanted else (allowed[0] if len(allowed) == 1 else None)
    if ws is None:
        return json.dumps({"error": f"choose a workspace: {', '.join(w['name'] for w in allowed)}"})
    if op == "workspace:list":
        rows = conn.execute("SELECT name, size, updated_at FROM files WHERE workspace_id = ? ORDER BY name",
                            (ws["id"],)).fetchall()
        return json.dumps({"workspace": ws["name"], "files": [{"name": r["name"], "size": r["size"]} for r in rows]})
    try:
        name = clean_name(args.get("name", ""))
    except HTTPException as e:
        return json.dumps({"error": e.detail})
    if op == "workspace:read":
        f = conn.execute("SELECT * FROM files WHERE workspace_id = ? AND name = ?", (ws["id"], name)).fetchone()
        if f is None:
            return json.dumps({"error": f"no file called {name} in {ws['name']}"})
        if f["size"] > 20 * MAX_TEXT_BYTES:
            return json.dumps({"error": f"{name} is too large to read here ({_fmt(f['size'])})"})
        try:
            text = _path(root, dict(f)).read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            return json.dumps({"error": f"{name} isn't a text file"})
        try:
            off = max(0, int(args.get("offset") or 0))
        except (TypeError, ValueError):
            off = 0
        if off and off >= len(text):
            return f"[{name}: end of file. It has {len(text)} characters and you have read all of them.]"
        part = piece(text, off, room)
        end = off + len(part)
        if off == 0 and end == len(text):
            return f"[{name}: the whole file, {len(text)} characters]\n{part}"
        more = f"; call again with offset={end} for the rest" if end < len(text) else "; this is the end of the file"
        return f"[{name}: characters {off}-{end} of {len(text)}{more}]\n{part}" + (more_follows(end) if end < len(text) else "")
    if op == "workspace:write":
        content = args.get("content")
        if not isinstance(content, str):
            content = json.dumps(content, indent=2)
        try:
            f = save_text(conn, root, user, ws, name, content, conflict="replace", source=f"agent:{run['id']}")
        except HTTPException as e:
            return json.dumps({"error": e.detail})
        return json.dumps({"saved": f["name"], "workspace": ws["name"], "size": f["size"]})
    return json.dumps({"error": f"unknown workspace tool {op}"})


# ---------- routes ----------

class NameBody(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class TextBody(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    content: str
    conflict: str = Field("rename", pattern="^(error|replace|rename)$")


def register(app: FastAPI) -> None:
    r = APIRouter(prefix="/files", tags=["files"])
    user_dep = Depends(auth.current_user)

    def conn_of(request: Request):
        _ready(request.app.state)
        return request.app.state.db.conn

    def root_of(request: Request) -> Path:
        return request.app.state.storage.root

    @r.get("/usage")
    def get_usage(request: Request, user=user_dep):
        return usage(conn_of(request), user["id"])

    @r.get("/workspaces")
    def list_workspaces(request: Request, user=user_dep):
        return workspaces(conn_of(request), user)

    @r.post("/workspaces")
    def new_workspace(body: NameBody, request: Request, user=user_dep):
        return create_workspace(conn_of(request), user, body.name)

    @r.patch("/workspaces/{ws_id}")
    def rename_workspace(ws_id: int, body: NameBody, request: Request, user=user_dep):
        conn = conn_of(request)
        ws = get_workspace(conn, ws_id, user)
        name = clean_name(body.name, "workspace", 80)
        with tx(conn):
            if conn.execute("SELECT 1 FROM workspaces WHERE user_id = ? AND name = ? AND id != ?",
                            (user["id"], name, ws_id)).fetchone():
                raise HTTPException(409, f"you already have a workspace called {name}")
            conn.execute("UPDATE workspaces SET name = ?, updated_at = ? WHERE id = ?", (name, now(), ws["id"]))
        return _ws_view(conn, conn.execute("SELECT * FROM workspaces WHERE id = ?", (ws_id,)).fetchone())

    @r.delete("/workspaces/{ws_id}")
    def delete_workspace(ws_id: int, request: Request, user=user_dep):
        conn, root = conn_of(request), root_of(request)
        ws = get_workspace(conn, ws_id, user)
        fs: list[dict] = []
        with _deleting(conn, root, fs):
            fs += [dict(f) for f in conn.execute("SELECT * FROM files WHERE workspace_id = ?", (ws["id"],))]
            conn.execute("DELETE FROM files WHERE workspace_id = ?", (ws["id"],))
            conn.execute("DELETE FROM workspaces WHERE id = ?", (ws["id"],))
        return {"ok": True, "deleted_files": len(fs)}

    @r.get("/workspaces/{ws_id}/files")
    def list_files(ws_id: int, request: Request, user=user_dep):
        conn = conn_of(request)
        ws = get_workspace(conn, ws_id, user)
        return [_file_view(f) for f in conn.execute(
            "SELECT * FROM files WHERE workspace_id = ? ORDER BY name COLLATE NOCASE", (ws["id"],))]

    @r.post("/workspaces/{ws_id}/upload")
    async def upload(ws_id: int, name: str, request: Request, conflict: str = "error", user=user_dep):
        """The request body is the file itself (streamed to disk; no multipart). ?name=…&conflict=error|replace|rename"""
        conn, root = conn_of(request), root_of(request)
        ws = get_workspace(conn, ws_id, user)
        name = clean_name(name)
        if conflict not in ("error", "replace", "rename"):
            raise HTTPException(422, "conflict must be error, replace or rename")
        u = usage(conn, user["id"])
        limit = min(max_file_bytes(), max(0, u["quota_bytes"] - u["used_bytes"]))
        if conflict == "replace":  # replacing frees the old file's space
            old = conn.execute("SELECT size FROM files WHERE workspace_id = ? AND name = ?", (ws["id"], name)).fetchone()
            limit = min(max_file_bytes(), limit + (old["size"] if old else 0))
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            raise HTTPException(413, _too_big(int(declared), u))
        tmp, h, size = _tmp(root, user["id"]), hashlib.sha256(), 0
        out = await asyncio.to_thread(open, tmp, "wb")  # disk writes off the event loop: big uploads
        try:                                            # mustn't hold up heartbeats and other requests
            async for chunk in request.stream():
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, _too_big(size, u))
                h.update(chunk)
                await asyncio.to_thread(out.write, chunk)
            await asyncio.to_thread(out.close)
        except BaseException:
            out.close()
            tmp.unlink(missing_ok=True)
            raise
        return await asyncio.to_thread(store, conn, root, user, ws, name, tmp, size, h.hexdigest(), conflict, "upload")

    @r.post("/workspaces/{ws_id}/text")
    def save(ws_id: int, body: TextBody, request: Request, user=user_dep):
        conn = conn_of(request)
        ws = get_workspace(conn, ws_id, user)
        return save_text(conn, root_of(request), user, ws, body.name, body.content, body.conflict, "saved")

    @r.get("/{file_id}")
    def meta(file_id: int, request: Request, user=user_dep):
        return _file_view(get_file(conn_of(request), file_id, user))

    @r.get("/{file_id}/content")
    def content(file_id: int, request: Request, user=user_dep):
        f = get_file(conn_of(request), file_id, user)
        p = _path(root_of(request), f)
        if not p.exists():
            raise HTTPException(410, "the stored copy of this file is missing")
        media = mimetypes.guess_type(f["name"])[0] or "application/octet-stream"
        # Always a download, never rendered as a page from our origin (an uploaded .html or .svg can't run here).
        return FileResponse(p, media_type=media, filename=f["name"], content_disposition_type="attachment",
                            headers={"X-Content-Type-Options": "nosniff",
                                     "Content-Security-Policy": "sandbox; default-src 'none'",
                                     "X-Checksum-SHA256": f["sha256"]})

    @r.patch("/{file_id}")
    def rename(file_id: int, body: NameBody, request: Request, user=user_dep):
        conn = conn_of(request)
        f = get_file(conn, file_id, user)
        name = clean_name(body.name)
        with tx(conn):
            if conn.execute("SELECT 1 FROM files WHERE workspace_id = ? AND name = ? AND id != ?",
                            (f["workspace_id"], name, file_id)).fetchone():
                raise HTTPException(409, f"{name} already exists here")
            conn.execute("UPDATE files SET name = ?, updated_at = ? WHERE id = ?", (name, now(), file_id))
        return _file_view(conn.execute("SELECT * FROM files WHERE id = ?", (file_id,)).fetchone())

    @r.delete("/{file_id}")
    def remove(file_id: int, request: Request, user=user_dep):
        conn = conn_of(request)
        delete_file(conn, root_of(request), get_file(conn, file_id, user))
        return {"ok": True}

    app.include_router(r)


def _too_big(size: int, u: dict) -> str:
    left = max(0, u["quota_bytes"] - u["used_bytes"])
    if size > u["max_file_bytes"] and u["max_file_bytes"] <= left:
        return f"file too large: the limit is {_fmt(u['max_file_bytes'])} per file"
    return f"not enough space: you have {_fmt(left)} left of {_fmt(u['quota_bytes'])}"

