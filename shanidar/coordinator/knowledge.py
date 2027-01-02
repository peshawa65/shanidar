"""Knowledge: an AI that answers from your own documents.

A knowledge collection is a Files workspace made searchable. Its text, Markdown, PDF and CSV files are cut into
chunks and turned into vectors (nomic-embed-text, through the /v1/embeddings route). The vectors stay here on the
coordinator. Asking a question finds the closest chunks and has a model answer from them, with citations (file +
page/rows). If nothing relevant is found, it says so instead of guessing.

Privacy is the Files rule: workspace text never goes to volunteers. Every embedding and every model call made for a
collection carries the gateway's private flag, so it only runs on trusted computers or the user's own.

  POST   /knowledge                    {name, workspace_id}            create
  GET    /knowledge                    your collections
  GET    /knowledge/{id}               one collection, with its files
  POST   /knowledge/{id}/index         (?wait=true) index new/changed files, drop deleted ones
  POST   /knowledge/{id}/ask           {question, top_k?, model?}      answer + citations
  DELETE /knowledge/{id}
"""
import asyncio
import csv
import heapq
import io
import json
import os
import re
import time
import unicodedata

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from shanidar.coordinator import auth, files, gateway, vectors
from shanidar.coordinator.db import now, tx

EMBED_MODEL = os.environ.get("SHANIDAR_KNOWLEDGE_EMBED_MODEL", "community/nomic-embed-text")
ANSWER_MODEL = os.environ.get("SHANIDAR_KNOWLEDGE_MODEL", "community/qwen2.5:7b")
MIN_SCORE = float(os.environ.get("SHANIDAR_KNOWLEDGE_MIN_SCORE", "0.5"))   # below this a chunk is "not relevant"
MAX_COLLECTIONS = int(os.environ.get("SHANIDAR_KNOWLEDGE_MAX_COLLECTIONS", "20"))
MAX_CHUNKS = int(os.environ.get("SHANIDAR_KNOWLEDGE_MAX_CHUNKS", "20000"))        # per collection
MAX_USER_CHUNKS = int(os.environ.get("SHANIDAR_KNOWLEDGE_MAX_USER_CHUNKS", "60000"))
CHUNK_CHARS, OVERLAP = 1000, 150
EMBED_BATCH = 32
SUPPORTED = {".txt": "text", ".md": "text", ".markdown": "text", ".csv": "csv", ".tsv": "csv", ".pdf": "pdf"}
NOT_FOUND = "I couldn't find this in your documents."

SCHEMA = """
CREATE TABLE IF NOT EXISTS knowledge_collections (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    name TEXT NOT NULL,
    workspace_id INTEGER NOT NULL,
    embed_model TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'new',          -- new | indexing | ready | error
    progress TEXT,                              -- json: {"files_done", "files_total"}
    error TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    indexed_at REAL,
    UNIQUE(user_id, name)
);
CREATE TABLE IF NOT EXISTS knowledge_files (
    collection_id INTEGER NOT NULL REFERENCES knowledge_collections(id),
    file_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    chunks INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,                       -- indexed | skipped | error
    note TEXT,
    indexed_at REAL NOT NULL,
    reread INTEGER NOT NULL DEFAULT 0,          -- 1: an older version read it badly; reading it again helps
    PRIMARY KEY (collection_id, file_id)
);
CREATE TABLE IF NOT EXISTS knowledge_chunks (
    id INTEGER PRIMARY KEY,
    collection_id INTEGER NOT NULL REFERENCES knowledge_collections(id),
    file_id INTEGER NOT NULL,
    ord INTEGER NOT NULL,
    loc TEXT,                                   -- "page 3", "rows 21-40", a heading
    text TEXT NOT NULL,
    vec BLOB NOT NULL                           -- float32, unit length
);
CREATE INDEX IF NOT EXISTS knowledge_chunks_coll ON knowledge_chunks(collection_id, file_id);
"""


class KnowledgeError(Exception):
    pass


def init(conn) -> None:
    conn.executescript(SCHEMA)
    if "reread" not in {r["name"] for r in conn.execute("PRAGMA table_info(knowledge_files)")}:
        with tx(conn):                                     # once: find the files read before letters() existed
            if "reread" in {r["name"] for r in conn.execute("PRAGMA table_info(knowledge_files)")}:
                return
            conn.execute("ALTER TABLE knowledge_files ADD COLUMN reread INTEGER NOT NULL DEFAULT 0")
            bad = {(r["collection_id"], r["file_id"]) for r in conn.execute("SELECT collection_id, file_id, text FROM knowledge_chunks")
                   if letters(r["text"]) != r["text"]}
            conn.executemany("UPDATE knowledge_files SET reread = 1 WHERE collection_id = ? AND file_id = ? AND name LIKE '%.pdf'", bad)


def _ready_conn(conn) -> None:
    """For callers that only have a connection (agents): make sure the tables exist (cheap, idempotent)."""
    files.init(conn)
    init(conn)


def _ready(state) -> None:
    if not getattr(state, "knowledge_ready", False):
        files._ready(state)
        init(state.db.conn)
        state.knowledge_ready = True
        state.knowledge_locks = {}


# ---------- reading files into text ----------
# Many PDFs store Arabic and Kurdish text as the shapes that were drawn (a letter at the start, middle or end of a word), which are
# other characters than the ones people type, so no question would match them.
FORMS = re.compile("[\ufb50-\ufdff\ufe70-\ufefc]+")
LONE_MARK = re.compile("[ \u0640](?=[\u064b-\u0652\u0670])")          # a vowel sign's shape becomes "space + sign": not a new word


def letters(text: str) -> str:
    """Arabic presentation forms as ordinary letters. Everything else stays exactly as it is."""
    return FORMS.sub(lambda m: LONE_MARK.sub("", unicodedata.normalize("NFKC", m[0])), text)


def extract(name: str, data: bytes) -> list[tuple[str, str]]:
    """(location, text) sections of a file. Raises KnowledgeError for files it can't read."""
    kind = SUPPORTED.get(os.path.splitext(name)[1].lower())
    if kind is None:
        raise KnowledgeError("this kind of file isn't read yet (text, Markdown, PDF and CSV are)")
    if kind == "text":
        return [("", data.decode("utf-8", errors="replace"))]
    if kind == "csv":
        text = data.decode("utf-8-sig", errors="replace")
        dialect = "excel-tab" if name.lower().endswith(".tsv") else "excel"
        rows = list(csv.reader(io.StringIO(text), dialect))
        if not rows:
            return []
        header, body, out, per = rows[0], rows[1:], [], 20
        for i in range(0, len(body), per):
            lines = ["; ".join(f"{h}: {v}" for h, v in zip(header, r) if v != "") for r in body[i:i + per]]
            out.append((f"rows {i + 2}-{i + 1 + len(body[i:i + per])}", "\n".join(l for l in lines if l)))
        return out
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                raise KnowledgeError("the PDF is password-protected")
        pages = [(f"page {i}", letters(p.extract_text() or "")) for i, p in enumerate(reader.pages, 1)]
    except (PdfReadError, ValueError, KeyError) as e:
        raise KnowledgeError(f"the PDF couldn't be read ({e})")
    if not any(t.strip() for _, t in pages):
        raise KnowledgeError("the PDF has no text in it (a scanned image? reading scans isn't supported yet)")
    return pages


_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")


def chunk(sections: list[tuple[str, str]], size: int = CHUNK_CHARS, overlap: int = OVERLAP) -> list[tuple[str, str]]:
    """Cut sections into overlapping chunks of about `size` characters at paragraph (then sentence) boundaries.
    A Markdown heading travels with the chunks under it, so a chunk knows which section it came from."""
    out = []
    for loc, text in sections:
        # 1. units: paragraphs; long ones by sentence; very long sentences cut hard. Each knows its heading.
        units, heading = [], ""
        for para in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
            para = para.strip()
            if not para:
                continue
            m = _HEADING.match(para.splitlines()[0])
            if m:
                heading = m.group(1)
            for piece in ([para] if len(para) <= size else re.split(r"(?<=[.!?])\s+", para)):
                units += [(heading, piece[i:i + size]) for i in range(0, len(piece), size)]
        # 2. pack units into chunks of about `size`, overlapping by `overlap` characters within a section
        cur, head, carry = "", None, ""

        def emit():
            body = cur.strip()
            where = ", ".join(x for x in (loc, head) if x)
            out.append((where, (f"[{head}]\n" if head and not body.startswith("#") else "") + body))

        for h, piece in units:
            if cur and (h != head or len(cur) + len(piece) + 2 > size):
                emit()
                carry = cur[-overlap:] if (h == head and overlap) else ""
                cur = carry
            head = h
            cur = f"{cur}\n\n{piece}" if cur else piece
        if cur.strip() and cur != carry:
            emit()
    return out


# ---------- vectors ----------
def _prefix(model: str, kind: str) -> str:
    # nomic-embed-text was trained with task prefixes; other models get the text as it is
    return ("search_query: " if kind == "query" else "search_document: ") if "nomic" in model else ""


async def embed(app, user: dict, texts: list[str], kind: str, model: str = EMBED_MODEL) -> list[list[float]]:
    """Vectors for texts, in-process through the gateway, always private (trusted or the user's own PCs)."""
    fake = getattr(app.state, "knowledge_embed", None)   # tests can inject an embedder
    if fake is not None:
        return await fake(texts, kind)
    out = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = [_prefix(model, kind) + t for t in texts[i:i + EMBED_BATCH]]
        resp = await _call(app, user, "/v1/embeddings", {"model": model, "input": batch})
        data = json.loads(resp.body or b"{}")
        if resp.status_code >= 400:
            msg = (data.get("error") or {}).get("message") if isinstance(data.get("error"), dict) else str(data)
            raise KnowledgeError(f"embedding failed: {msg}")
        out += [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
    return out


def _handler(app, path: str):
    for r in app.router.routes:
        if getattr(r, "path", None) == path and "POST" in getattr(r, "methods", ()):
            return r.endpoint
    raise KnowledgeError(f"no {path} route")


async def _call(app, user: dict, path: str, body: dict):
    from starlette.requests import Request as StarletteRequest
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
        await asyncio.Event().wait()   # never "disconnects"
    scope = {"type": "http", "method": "POST", "path": path, "raw_path": path.encode(), "query_string": b"",
             "headers": [(b"content-type", b"application/json")], "app": app, "client": ("knowledge", 0),
             "server": ("coordinator", 0), "scheme": "http", "root_path": "",
             gateway.PRIVATE_SCOPE_KEY: True}   # workspace text: trusted or own PCs only
    return await _handler(app, path)(StarletteRequest(scope, receive), user=user)


# ---------- collections ----------
def _collection(conn, cid: int, user: dict) -> dict:
    c = conn.execute("SELECT * FROM knowledge_collections WHERE id = ?", (cid,)).fetchone()
    if c is None or c["user_id"] != user["id"]:
        raise HTTPException(404, "collection not found")   # the same answer whether it exists or not
    return dict(c)


REREAD = "read by an earlier version that couldn't search its text in Arabic script. Index this collection again to fix that"


def view(conn, c: dict, with_files: bool = False) -> dict:
    d = {k: c[k] for k in ("id", "name", "workspace_id", "embed_model", "state", "error", "created_at",
                           "updated_at", "indexed_at")}
    d["progress"] = json.loads(c["progress"]) if c["progress"] else None
    r = conn.execute("SELECT COUNT(*) AS n, COALESCE(SUM(chunks), 0) AS ch, "
                     "SUM(CASE WHEN status = 'indexed' THEN 1 ELSE 0 END) AS ok, COALESCE(SUM(reread), 0) AS again FROM knowledge_files "
                     "WHERE collection_id = ?", (c["id"],)).fetchone()
    d.update(files=r["n"], files_indexed=r["ok"] or 0, chunks=r["ch"], files_to_reread=r["again"])
    if with_files:
        d["file_list"] = [{**dict(f), "note": f["note"] or (REREAD if f["reread"] else None)} for f in conn.execute(
            "SELECT file_id, name, chunks, status, note, indexed_at, reread FROM knowledge_files WHERE collection_id = ? "
            "ORDER BY name", (c["id"],))]
    return d


def _set(conn, cid: int, **kw) -> None:
    if "progress" in kw and not isinstance(kw["progress"], (str, type(None))):
        kw["progress"] = json.dumps(kw["progress"])
    kw["updated_at"] = now()
    with tx(conn):
        conn.execute(f"UPDATE knowledge_collections SET {', '.join(f'{k} = ?' for k in kw)} WHERE id = ?",
                     (*kw.values(), cid))


async def index(app, user: dict, cid: int) -> dict:
    """Bring a collection up to date with its workspace: new and changed files are (re)read, deleted ones dropped,
    unchanged ones (same sha256) left alone, unless an earlier version read them badly."""
    conn, root = app.state.db.conn, app.state.storage.root
    c = _collection(conn, cid, user)
    ws_files = {f["id"]: dict(f) for f in conn.execute("SELECT * FROM files WHERE workspace_id = ? AND user_id = ?",
                                                       (c["workspace_id"], user["id"]))}
    known = {f["file_id"]: dict(f) for f in conn.execute("SELECT * FROM knowledge_files WHERE collection_id = ?", (cid,))}
    todo = [f for fid, f in ws_files.items() if known.get(fid, {}).get("sha256") != f["sha256"] or known[fid]["reread"]]
    _set(conn, cid, state="indexing", error=None, progress={"files_done": 0, "files_total": len(todo)})
    try:
        with tx(conn):   # files no longer in the workspace
            for fid in set(known) - set(ws_files):
                conn.execute("DELETE FROM knowledge_chunks WHERE collection_id = ? AND file_id = ?", (cid, fid))
                conn.execute("DELETE FROM knowledge_files WHERE collection_id = ? AND file_id = ?", (cid, fid))
        for n, f in enumerate(todo, 1):
            status, note, pieces = "indexed", None, []
            try:
                pieces = await asyncio.to_thread(lambda f=f: chunk(extract(f["name"], files._path(root, f).read_bytes())))
                if not pieces:
                    status, note = "skipped", "no text in this file"
            except KnowledgeError as e:
                status, note = ("skipped" if "isn't read yet" in str(e) else "error"), str(e)
            if pieces:
                have = conn.execute("SELECT COUNT(*) FROM knowledge_chunks WHERE collection_id = ? AND file_id != ?",
                                    (cid, f["id"])).fetchone()[0]
                mine = conn.execute("SELECT COUNT(*) FROM knowledge_chunks k JOIN knowledge_collections c ON "
                                    "k.collection_id = c.id WHERE c.user_id = ? AND NOT (k.collection_id = ? AND "
                                    "k.file_id = ?)", (user["id"], cid, f["id"])).fetchone()[0]
                if have + len(pieces) > MAX_CHUNKS or mine + len(pieces) > MAX_USER_CHUNKS:
                    status, note, pieces = "error", (f"over the limit ({MAX_CHUNKS:,} pieces per collection, "
                                                     f"{MAX_USER_CHUNKS:,} per person): not added"), []
            vecs = await embed(app, user, [t for _, t in pieces], "document", c["embed_model"]) if pieces else []
            packed = await asyncio.to_thread(lambda vecs=vecs: [vectors.unit(v) for v in vecs])
            with tx(conn):
                if not conn.execute("SELECT 1 FROM files WHERE id = ? AND created_at = ?", (f["id"], f["created_at"])).fetchone():
                    continue                             # deleted while it was being read. A new file may already have its number
                conn.execute("DELETE FROM knowledge_chunks WHERE collection_id = ? AND file_id = ?", (cid, f["id"]))
                for i, ((loc, text), v) in enumerate(zip(pieces, packed)):
                    conn.execute("INSERT INTO knowledge_chunks(collection_id, file_id, ord, loc, text, vec) "
                                 "VALUES (?,?,?,?,?,?)", (cid, f["id"], i, loc, text, v))
                conn.execute("INSERT OR REPLACE INTO knowledge_files(collection_id, file_id, name, sha256, chunks, "
                             "status, note, indexed_at) VALUES (?,?,?,?,?,?,?,?)",
                             (cid, f["id"], f["name"], f["sha256"], len(pieces), status, note, now()))
            _set(conn, cid, progress={"files_done": n, "files_total": len(todo)})
        _set(conn, cid, state="ready", indexed_at=now())
    except Exception as e:
        _set(conn, cid, state="error", error=str(e)[:300])
        raise
    return view(conn, _collection(conn, cid, user), with_files=True)


async def search(app, user: dict, cids: list[int], query: str, top_k: int = 5,
                 min_score: float | None = None) -> list[dict]:
    """The chunks closest to the question, best first, only those that clear min_score (a property of the
    embedding model: SHANIDAR_KNOWLEDGE_MIN_SCORE)."""
    min_score = MIN_SCORE if min_score is None else min_score
    conn = app.state.db.conn
    cols = [_collection(conn, cid, user) for cid in cids]
    if not query.strip():
        return []
    by_model: dict[str, list[int]] = {}
    for c in cols:
        by_model.setdefault(c["embed_model"], []).append(c["id"])
    hits: list[tuple[float, int]] = []
    for model, ids in by_model.items():
        q = vectors.unit((await embed(app, user, [query], "query", model))[0])
        hits += await asyncio.to_thread(_closest, conn, ids, q, top_k, min_score)       # other requests go on meanwhile
    hits.sort(key=lambda h: (-h[0], h[1]))
    out = []
    for score, chunk_id in hits[:top_k]:
        r = conn.execute(f"SELECT k.collection_id, k.file_id, k.loc, k.text, f.name {FROM_CHUNKS} WHERE k.id = ?", (chunk_id,)).fetchone()
        if r:                                             # not if it was deleted a moment ago
            out.append({"score": score, "collection_id": r["collection_id"], "file_id": r["file_id"], "file": r["name"],
                        "loc": r["loc"] or "", "text": r["text"], "chunk_id": chunk_id})
    return out


FROM_CHUNKS = ("FROM knowledge_chunks k JOIN knowledge_files f ON f.collection_id = k.collection_id AND f.file_id = k.file_id")


def _closest(conn, ids: list[int], q: bytes, top_k: int, min_score: float) -> list[tuple[float, int]]:
    """(score, chunk id) of the best chunks. Runs in a thread, on that thread's own database connection. Only the vectors are
    read, a few at a time: a big collection is hundreds of MB."""
    marks = ",".join("?" * len(ids))
    seen: list[int] = []

    def stored():
        for r in conn.execute(f"SELECT k.id, k.vec {FROM_CHUNKS} WHERE k.collection_id IN ({marks})", ids):
            seen.append(r["id"])
            yield r["vec"]
    good = ((round(score, 3), -seen[n]) for n, score in enumerate(vectors.scores(q, stored())) if score is not None and score >= min_score)
    return [(score, -minus_id) for score, minus_id in heapq.nlargest(top_k, good)]


SYSTEM = ("You answer questions using ONLY the numbered sources below, which come from the user's own documents. "
          "Cite the sources you use like [1] or [2] right after the facts they support. If the sources don't "
          "contain the answer, reply exactly: \"This isn't in your documents.\" Don't use outside knowledge, don't "
          "guess, and keep the answer short and plain.")


async def ask(app, user: dict, cid: int, question: str, top_k: int = 5, model: str | None = None) -> dict:
    from shanidar.coordinator import agents
    hits = await search(app, user, [cid], question, top_k)
    if not hits:   # honest and cheap: no model call when nothing relevant was found
        return {"answer": NOT_FOUND, "found": False, "citations": [], "model": None}
    sources = "\n\n".join(f"[{i}] ({h['file']}{', ' + h['loc'] if h['loc'] else ''})\n{h['text']}"
                          for i, h in enumerate(hits, 1))
    data, err = await agents.call_model(app, user, model or ANSWER_MODEL,
                                        [{"role": "system", "content": SYSTEM},
                                         {"role": "user", "content": f"Sources:\n{sources}\n\nQuestion: {question}"}],
                                        None, asyncio.Event(), private=True)
    if err:
        raise KnowledgeError(f"the model couldn't answer: {err}")
    answer = (data["choices"][0]["message"].get("content") or "").strip()
    used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 0 < int(n) <= len(hits)})
    not_in = "isn't in your documents" in answer.lower() or "not in your documents" in answer.lower()
    cites = [{"n": i, "file_id": h["file_id"], "file": h["file"], "loc": h["loc"], "score": h["score"],
              "excerpt": h["text"][:300], "cited": i in used} for i, h in enumerate(hits, 1)]
    return {"answer": answer, "found": not not_in, "citations": [] if not_in else cites,
            "model": (data.get("shanidar") or {}).get("model") or model or ANSWER_MODEL}


# ---------- agent tool ----------
def agent_schema(conn, user: dict, cids: list[int]) -> dict:
    names = [_collection(conn, cid, user)["name"] for cid in cids]
    props = {"query": {"type": "string", "description": "What to look for, in plain words"}}
    if len(names) > 1:
        props["collection"] = {"type": "string", "enum": names}
    return {"type": "function", "function": {
        "name": "search_knowledge",
        "description": "Search the user's own documents (" + ", ".join(names) + ") and get the most relevant "
                       "passages with their file name and page. Cite them in your answer.",
        "parameters": {"type": "object", "properties": props, "required": ["query"]}}}


async def agent_call(app, user: dict, cids: list[int], args: dict) -> str:
    conn = app.state.db.conn
    if len(cids) > 1 and args.get("collection"):
        cids = [c for c in cids if _collection(conn, c, user)["name"] == args["collection"]] or cids
    hits = await search(app, user, cids, str(args.get("query") or ""), 5)
    if not hits:
        return json.dumps({"results": [], "note": "nothing relevant found in the user's documents"})
    return json.dumps({"results": [{"source": f"{h['file']}{', ' + h['loc'] if h['loc'] else ''}",
                                    "text": h["text"][:1200], "score": h["score"]} for h in hits]})


# ---------- routes ----------
class NewCollection(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    workspace_id: int


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(5, ge=1, le=12)
    model: str | None = Field(None, max_length=120)
    web: object = None                                   # refused: see websearch.py


def register(app: FastAPI) -> None:
    def conn_of(request: Request):
        _ready(request.app.state)
        return request.app.state.db.conn

    @app.post("/knowledge")
    def create(body: NewCollection, request: Request, user=Depends(auth.current_user)):
        conn = conn_of(request)
        files.get_workspace(conn, body.workspace_id, user)              # 404 unless it's yours
        name = files.clean_name(body.name, "collection", 80)
        if conn.execute("SELECT COUNT(*) FROM knowledge_collections WHERE user_id = ?",
                        (user["id"],)).fetchone()[0] >= MAX_COLLECTIONS:
            raise HTTPException(409, f"you already have {MAX_COLLECTIONS} collections (the limit)")
        t = now()
        try:
            with tx(conn):
                cur = conn.execute("INSERT INTO knowledge_collections(user_id, name, workspace_id, embed_model, "
                                   "created_at, updated_at) VALUES (?,?,?,?,?,?)",
                                   (user["id"], name, body.workspace_id, EMBED_MODEL, t, t))
        except Exception:
            raise HTTPException(409, f"you already have a collection called {name}")
        return view(conn, _collection(conn, cur.lastrowid, user))

    @app.get("/knowledge")
    def list_(request: Request, user=Depends(auth.current_user)):
        conn = conn_of(request)
        return [view(conn, dict(c)) for c in conn.execute(
            "SELECT * FROM knowledge_collections WHERE user_id = ? ORDER BY name COLLATE NOCASE", (user["id"],))]

    @app.get("/knowledge/{cid}")
    def get(cid: int, request: Request, user=Depends(auth.current_user)):
        conn = conn_of(request)
        return view(conn, _collection(conn, cid, user), with_files=True)

    @app.delete("/knowledge/{cid}")
    def delete(cid: int, request: Request, user=Depends(auth.current_user)):
        conn = conn_of(request)
        _collection(conn, cid, user)
        with tx(conn):
            for t in ("knowledge_chunks", "knowledge_files"):
                conn.execute(f"DELETE FROM {t} WHERE collection_id = ?", (cid,))
            conn.execute("DELETE FROM knowledge_collections WHERE id = ?", (cid,))
        return {"id": cid, "deleted": True}

    @app.post("/knowledge/{cid}/index")
    async def start_index(cid: int, request: Request, wait: bool = False, user=Depends(auth.current_user)):
        """Starts indexing (one run per collection at a time). wait=true answers when it's finished."""
        conn = conn_of(request)
        _collection(conn, cid, user)
        locks = request.app.state.knowledge_locks
        task = locks.get(cid)
        if task is None or task.done():
            task = locks[cid] = asyncio.create_task(index(request.app, user, cid))
        if wait:
            try:
                await asyncio.shield(task)
            except KnowledgeError as e:
                raise HTTPException(502, str(e))
            return view(conn, _collection(conn, cid, user), with_files=True)
        await asyncio.sleep(0)
        return view(conn, _collection(conn, cid, user), with_files=True)

    @app.post("/knowledge/{cid}/ask")
    async def ask_(cid: int, body: Question, request: Request, user=Depends(auth.current_user)):
        conn = conn_of(request)
        c = _collection(conn, cid, user)
        if c["state"] in ("new",) or not conn.execute("SELECT 1 FROM knowledge_chunks WHERE collection_id = ? LIMIT 1",
                                                       (cid,)).fetchone():
            raise HTTPException(409, "this collection has nothing indexed yet: index it first")
        from shanidar.coordinator import brief, chats, jobs, training, websearch
        st, turn = request.app.state, None
        chat, web = training.own_chat(conn, request.headers.get(training.CHAT_HEADER), user["id"]), None if body.web is False else body.web
        websearch.note(conn, chat, web, True)            # from now on this chat has parts of documents
        if web is not None:
            no = websearch.not_with_knowledge()
            raise HTTPException(no.status, str(no), headers={"X-Shanidar-Error": no.kind})
        if chat:
            try:
                turn = chats.begin(conn, st.storage, st.streams, chat, request.headers.get(chats.LENGTH_HEADER), [{"role": "user", "content": body.question}], st)
            except chats.Refused as e:
                raise HTTPException(e.status, str(e), headers={"X-Shanidar-Error": e.kind})
        elif request.headers.get(training.CHAT_HEADER):
            raise HTTPException(404, "this chat is gone: open a new one", headers={"X-Shanidar-Error": "chat_gone"})
        if turn and turn.brief:                          # the jobs it makes belong to this chat, and lose their text with it
            jobs.on_created.set(lambda job_id: brief.attach(conn, chat, job_id))
        try:
            out = await ask(request.app, user, cid, body.question, body.top_k, body.model)
        except BaseException as e:
            if turn:
                chats.drop(conn, turn)
            if isinstance(e, KnowledgeError):
                raise HTTPException(502, str(e))
            raise
        if turn:
            chats.not_saved(conn, turn, out.get("model"), "documents")
            out["chat"] = {"id": chat, **({} if turn.brief else {"length": chats.length(conn, chat)})}
        return out
