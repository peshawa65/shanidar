"""Autonomous agents: give a goal, leave, come back to the progress, the log and the answer.

An agent run is a loop on the coordinator:
    model call (through the gateway, in-process, with tools) -> tool calls -> results -> model call -> ... -> finish
Every step is written to the database as it happens, so a run survives a coordinator restart: runs that were
'running' pick up from their last saved step (a tool that had already started a job waits for that same job
instead of starting a second one).

Tools (MVP, no internet, nothing runs on the coordinator itself):
  * run_python  - Python in the sandbox (a batch job on a *trusted* computer, same wrapper as script plugins)
  * plugin_*    - the user's installed or own plugins (script -> sandbox job on a trusted computer,
                  prompt -> a model call with the plugin's instructions)
  * workspace:<id> - read/list/write text files in one of the user's file workspaces (on trusted storage;
                  the files never go to a volunteer computer)
  * read_result - reads on in a big result this same run got earlier (offered once there is one)
  * finish      - ends the run with the final answer

Big results (over RESULT_CHARS) are saved as a file in the user's own "Agent results" workspace. The model gets the beginning,
the end and read_result. That opens nothing but this run's own results, so it shows the model only what this run already produced,
and the run's own privacy rule goes on. The files count toward the user's storage and are deleted with the run.

Privacy: a run that can read the user's files sends its model calls as PRIVATE jobs, so file contents only
ever reach trusted PCs or the user's own (never a volunteer). Runs without file tools are public: a volunteer's PC
answers their model calls only inside its AI sandbox.

Long histories: before a model call wouldn't fit in the model's context any more, the oldest tool results, and then the oldest
whole steps, are sent as one line each (shorten()). This is done by rules, not by a model, and only to what is sent: the saved
steps never change, and a note in the run says so. The goal is always sent as the user wrote it.

Limits: max_steps model calls (hard cap 50) and max_minutes of active time (hard cap 120). Model calls go through
the normal gateway, so community calls count against the free chat quota exactly like chats do.
"""
import asyncio
import json
import re
import time
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.requests import Request as StarletteRequest

from shanidar.coordinator import auth, contexts, files, gateway, groups, jobs, plugins, providers
from shanidar.coordinator.db import TERMINAL, now, row, tx

SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_runs (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    goal TEXT NOT NULL,
    model TEXT NOT NULL,
    tools TEXT NOT NULL,                 -- JSON list: "run_python", "plugin:<slug>"
    max_steps INTEGER NOT NULL,
    max_seconds REAL NOT NULL,
    state TEXT NOT NULL,                 -- running | paused | succeeded | failed | cancelled
    answer TEXT,
    error TEXT,
    steps_used INTEGER NOT NULL DEFAULT 0,   -- model calls made
    active_s REAL NOT NULL DEFAULT 0,        -- running time banked before the current stretch
    run_started_at REAL,                     -- start of the current running stretch (null when not running)
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS agent_runs_user ON agent_runs(user_id, id);
CREATE TABLE IF NOT EXISTS agent_steps (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES agent_runs(id),
    kind TEXT NOT NULL,                  -- model | tool | answer | error | note
    content TEXT,                        -- model text, tool result text, answer, message
    tool TEXT,                           -- tool name (kind=tool)
    tool_call_id TEXT,
    input TEXT,                          -- tool arguments (JSON)
    data TEXT,                           -- JSON: model message, usage, route, job ids ...
    state TEXT NOT NULL DEFAULT 'done',  -- running | done | failed  (kind=tool)
    job_id INTEGER,
    started_at REAL NOT NULL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS agent_steps_run ON agent_steps(run_id, id);
CREATE TABLE IF NOT EXISTS agent_results (   -- big tool results, saved as files
    run_id INTEGER NOT NULL REFERENCES agent_runs(id),
    n INTEGER NOT NULL,                  -- the number the model uses: 1, 2, 3 ... within its run
    step_id INTEGER NOT NULL UNIQUE,
    file_id INTEGER NOT NULL,            -- file numbers are given out again, so sha256 must match too
    sha256 TEXT NOT NULL,
    PRIMARY KEY (run_id, n)
);
CREATE TABLE IF NOT EXISTS agent_jobs (      -- every job a run made: model calls, code, plugins, searches
    job_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL,             -- (the run may be gone: see clear)
    clear INTEGER NOT NULL DEFAULT 0     -- 1: the run was deleted, so this job's content goes as soon as it has ended
);
CREATE INDEX IF NOT EXISTS agent_jobs_run ON agent_jobs(run_id);
CREATE TABLE IF NOT EXISTS agent_last_deleted (id INTEGER NOT NULL);   -- so a deleted run's number is never given out again
"""

HARD_MAX_STEPS = 50
HARD_MAX_MINUTES = 120
RESULT_CHARS = 4000          # tool output fed back to the model
RESULT_START, RESULT_END = 1500, 500   # what the model gets of a longer one that was saved
RESULTS_WORKSPACE = "Agent results"
MAX_TOKENS = 2048            # per model call, so a model that rambles on can't hold a GPU indefinitely
MAX_CALLS_PER_TURN = 8       # tool calls run per model turn; small models sometimes emit dozens of copies
SYSTEM = (
    "You are an autonomous agent working for a Shanidar user. Work step by step towards the goal using the tools. "
    "Each tool call costs a step, so be efficient. Tools run in a sandbox without internet access. "
    "In run_python, print what you need or call output({...}); numpy is available. "
    "When a task needs arithmetic on data, compute it with run_python if available instead of doing it in your head. "
    "Long results are shown to you in full only for a few steps, so write down in your reply what you need from them. "
    "Never make up data: use only what the tools return, and wait for a tool's result before using it. "
    "When the goal is reached, call finish with a clear, complete final answer for the user."
)
RUN_PYTHON = {"type": "function", "function": {
    "name": "run_python",
    "description": "Run Python 3 code in a sandbox (no internet, numpy available). Returns what the code printed "
                   "and anything passed to output({...}).",
    "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python code to run"}},
                   "required": ["code"]}}}
FINISH = {"type": "function", "function": {
    "name": "finish", "description": "Finish the task and give the user the final answer.",
    "parameters": {"type": "object", "properties": {"answer": {"type": "string", "description": "The final answer"}},
                   "required": ["answer"]}}}
READ_RESULT = {"type": "function", "function": {
    "name": "read_result",
    "description": "Read on in a big tool result of this task that was saved. You were told its id and which offset comes next.",
    "parameters": {"type": "object", "properties": {
        "id": {"type": "integer", "description": "The result's id"},
        "offset": {"type": "integer", "description": "First character to read"}}, "required": ["id"]}}}


class NewRun(BaseModel):
    goal: str = Field(min_length=3, max_length=4000)
    model: str = Field(min_length=1, max_length=200)
    tools: list[str] = Field(default_factory=lambda: ["run_python"])
    max_steps: int = Field(15, ge=1, le=HARD_MAX_STEPS)
    max_minutes: float = Field(20, gt=0, le=HARD_MAX_MINUTES)


# ---------- storage helpers ----------

def init(conn) -> None:
    conn.executescript(SCHEMA)


def _ready(state) -> None:
    if not getattr(state, "agents_ready", False):
        init(state.db.conn)
        plugins.init(state.db.conn)
        files.init(state.db.conn)
        contexts.init(state.db.conn)
        state.agents_ready = True


def _run(conn, run_id: int) -> dict | None:
    r = conn.execute("SELECT * FROM agent_runs WHERE id = ?", (run_id,)).fetchone()
    if r is None:
        return None
    d = dict(r)
    d["tools"] = json.loads(d["tools"])
    return d


def _steps(conn, run_id: int) -> list[dict]:
    out = []
    for s in conn.execute("SELECT * FROM agent_steps WHERE run_id = ? ORDER BY id", (run_id,)):
        d = dict(s)
        d["data"] = json.loads(d["data"]) if d["data"] else None
        out.append(d)
    return out


def _add_step(conn, run_id: int, kind: str, **kw) -> int:
    t = now()
    cols = {"run_id": run_id, "kind": kind, "started_at": kw.pop("started_at", t),
            "finished_at": kw.pop("finished_at", t if kw.get("state", "done") != "running" else None), **kw}
    if isinstance(cols.get("data"), (dict, list)):
        cols["data"] = json.dumps(cols["data"])
    with tx(conn):
        cur = conn.execute(f"INSERT INTO agent_steps({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                           tuple(cols.values()))
        conn.execute("UPDATE agent_runs SET updated_at = ? WHERE id = ?", (t, run_id))
    return cur.lastrowid


def _update_step(conn, step_id: int, **kw) -> None:
    if isinstance(kw.get("data"), (dict, list)):
        kw["data"] = json.dumps(kw["data"])
    with tx(conn):
        conn.execute(f"UPDATE agent_steps SET {', '.join(f'{k} = ?' for k in kw)} WHERE id = ?", (*kw.values(), step_id))


def _active_seconds(run: dict, t: float | None = None) -> float:
    t = t or now()
    return run["active_s"] + ((t - run["run_started_at"]) if run["run_started_at"] else 0)


def _set_state(conn, run_id: int, state: str, **kw) -> None:
    """Moves the run between states and banks running time when it stops running."""
    t = now()
    run = _run(conn, run_id)
    fields = {"state": state, "updated_at": t, **kw}
    if state == "running":
        fields["run_started_at"] = t
    elif run and run["run_started_at"]:
        fields["active_s"] = _active_seconds(run, t)
        fields["run_started_at"] = None
    if state in ("succeeded", "failed", "cancelled"):
        fields["finished_at"] = t
    with tx(conn):
        conn.execute(f"UPDATE agent_runs SET {', '.join(f'{k} = ?' for k in fields)} WHERE id = ?",
                     (*fields.values(), run_id))


def _user(conn, user_id: int) -> dict:
    return row(conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())


# ---------- tools ----------

def _tool_name(slug: str) -> str:
    return "plugin_" + slug.replace("-", "_")


def _plugin_for(conn, user: dict, slug: str) -> tuple[dict, dict]:
    p = plugins._get(conn, slug)
    v = plugins._visible(conn, p, user)
    return p, v


def tool_schemas(conn, user: dict, tools: list[str]) -> tuple[list[dict], dict]:
    """OpenAI function schemas for the model, plus name -> tool id for dispatch."""
    schemas, names = [], {}
    for t in tools:
        if t == "run_python":
            schemas.append(RUN_PYTHON)
            names["run_python"] = t
        elif t.startswith("plugin:"):
            p, _ = _plugin_for(conn, user, t[7:])
            name = _tool_name(p["slug"])
            kind_hint = ("Input: text to work on." if p["kind"] == "prompt"
                         else "Input: a JSON string the script receives as INPUT.")
            schemas.append({"type": "function", "function": {
                "name": name, "description": f"{p['name']}: {p['description'] or 'a community plugin'} {kind_hint}"[:500],
                "parameters": {"type": "object", "properties": {"input": {"type": "string"}}, "required": ["input"]}}})
            names[name] = t
    ws_ids = _workspace_ids(tools)
    if ws_ids:
        for sch in files.agent_schemas(conn, user, ws_ids):
            schemas.append(sch)
            names[sch["function"]["name"]] = files.AGENT_FUNCS[sch["function"]["name"]]
    kn_ids = _knowledge_ids(tools)
    if kn_ids:
        from shanidar.coordinator import knowledge
        knowledge._ready_conn(conn)
        schemas.append(knowledge.agent_schema(conn, user, kn_ids))   # 404 for a collection that isn't yours
        names["search_knowledge"] = "knowledge"
    schemas.append(FINISH)
    names["finish"] = "finish"
    return schemas, names


def _workspace_ids(tools: list[str]) -> list[int]:
    return [int(t[10:]) for t in tools if t.startswith("workspace:") and t[10:].isdigit()]


def _knowledge_ids(tools: list[str]) -> list[int]:
    return [int(t[10:]) for t in tools if t.startswith("knowledge:") and t[10:].isdigit()]


def _uses_own_data(tools: list[str]) -> bool:
    """Files or Knowledge: the run can see the user's documents, so its code stays on trusted or own PCs."""
    return bool(_workspace_ids(tools) or _knowledge_ids(tools))


def sandbox_placement(run: dict, spec: dict) -> tuple[str, dict]:
    """Where an agent's code (run_python, script plugins) may run. A run with Files stays private: trusted PCs
    or the user's own only. Without Files it may also go to volunteers, but there only inside a VM-level
    sandbox (requirements.isolation = "vm", spec.isolation tells the worker to use its VM runtime)."""
    req = jobs.batch_requirements(spec)
    if _uses_own_data(run["tools"]):
        return "private", req
    spec["isolation"] = "vm"
    return "public", {**req, "isolation": "vm"}


def available_tools(conn, user: dict) -> list[dict]:
    out = [{"id": "run_python", "name": "Run Python", "kind": "builtin",
            "description": "Runs Python code in a sandbox on a trusted computer. No internet."}]
    rows = conn.execute(
        "SELECT p.* FROM plugins p WHERE p.archived = 0 AND (p.owner_user_id = :u OR EXISTS"
        " (SELECT 1 FROM plugin_installs i WHERE i.plugin_id = p.id AND i.user_id = :u)) ORDER BY p.name",
        {"u": user["id"]})
    for p in rows:
        try:
            plugins._visible(conn, dict(p), user)
        except HTTPException:
            continue
        out.append({"id": f"plugin:{p['slug']}", "name": p["name"], "kind": p["kind"],
                    "description": p["description"] or ""})
    for w in files.workspaces(conn, user):
        out.append({"id": f"workspace:{w['id']}", "name": f"Files: {w['name']}", "kind": "files",
                    "description": f"Read and write text files in your {w['name']} workspace."})
    from shanidar.coordinator import knowledge
    knowledge._ready_conn(conn)
    for c in conn.execute("SELECT id, name FROM knowledge_collections WHERE user_id = ? AND state = 'ready' "
                          "ORDER BY name COLLATE NOCASE", (user["id"],)):
        out.append({"id": f"knowledge:{c['id']}", "name": f"Knowledge: {c['name']}", "kind": "knowledge",
                    "description": f"Search your {c['name']} documents and cite them."})
    return out


async def _wait_job(app, job_id: int, stop: asyncio.Event) -> dict:
    conn, st = app.state.db.conn, app.state.storage
    while True:
        j = jobs.job_view(conn, st, job_id)
        if j["state"] in TERMINAL:
            return jobs.job_view(conn, st, job_id, with_detail=True)
        if stop.is_set():
            raise asyncio.CancelledError
        await asyncio.sleep(0.5)


def agent_code(code: str) -> str:
    """The model's code, wrapped so the sandbox job always ends with a result: printing alone is fine, and an
    exception comes back to the model as an error with its traceback (one try, instead of the job failing and
    being retried on other computers)."""
    return "\n".join([
        "import os as _os, traceback as _tb",
        "try:",
        f"    exec(compile({code!r}, '<agent code>', 'exec'), {{'output': output, '__name__': '__main__'}})",
        "except BaseException:",
        "    _tb.print_exc()",
        "    output({'error': _tb.format_exc()[-1500:]})",
        "if not _os.path.exists('/out/result.json'):",
        "    output({})",
        "",
    ])


def _sandbox_result(j: dict) -> tuple[str, str | None]:
    """(what the model gets, everything if that is more)."""
    lines = [ln.split("] ", 1)[-1] for ln in (j.get("log") or "").splitlines()]
    if j["state"] != "succeeded":
        log = j.get("log") or ""
        return json.dumps({"error": j.get("error") or j["state"], "log": log[-1500:]}), log if len(log) > 1500 else None
    res = {k: v for k, v in (j.get("result") or {}).items()
           if k not in ("normalized_seconds", "cpu_score", "wall_seconds")}
    printed = "\n".join(ln for ln in lines if ln and not ln.startswith(("downloaded", "uploading"))).strip()
    if isinstance(res.get("error"), str) and set(res) == {"error"}:  # the code raised (see agent_code)
        return json.dumps({"error": res["error"], "printed": printed[-1500:]}), printed if len(printed) > 1500 else None
    short = json.dumps({"printed": printed[-2500:], **({"output": res} if res else {})})
    if not printed and not res:                         # (seen: the same silent code again and again until the steps were used up)
        return json.dumps({"printed": "", "note": "the code ran but printed nothing. Use print(...) for what you want to see"}), None
    if len(printed) <= 2500 and len(short) <= RESULT_CHARS:
        return short, None
    return short, "\n\n".join(x for x in (printed, "output: " + json.dumps(res, ensure_ascii=False, indent=1) if res else "") if x)


# ---------- big results ----------

def fit_result(conn, root, user: dict, run: dict, step_id: int, tool: str, short: str, full: str | None) -> tuple[str, dict]:
    """What the model gets of a result, and what to note in the step. A long one is saved as a file first."""
    full = full if full is not None else short if len(short) > RESULT_CHARS else None
    if full is None:
        return short, {}
    chars = len(full)
    whole = full.encode("utf-8")
    if len(whole) > files.MAX_TEXT_BYTES:
        full = whole[:files.MAX_TEXT_BYTES].decode("utf-8", "ignore")
    try:
        ws = next((w for w in files.workspaces(conn, user) if w["name"] == RESULTS_WORKSPACE), None) or files.create_workspace(conn, user, RESULTS_WORKSPACE)
        f = files.save_text(conn, root, user, ws, f"task {run['id']}, step {step_id}, {tool}.txt"[-200:], full, source="agent")
    except HTTPException as e:                           # most often: no storage left
        note = f"only part of this result ({chars:,} characters); the rest couldn't be saved: {e.detail}"
        cut = _with_note(short, note) or f"[{note}]\n{short[:RESULT_CHARS - len(note) - 10]}"
        return cut, {"not_saved": str(e.detail), "chars": chars}
    sha = conn.execute("SELECT sha256 FROM files WHERE id = ?", (f["id"],)).fetchone()["sha256"]
    with tx(conn):
        n = conn.execute("SELECT COALESCE(MAX(n), 0) + 1 FROM agent_results WHERE run_id = ?", (run["id"],)).fetchone()[0]
        conn.execute("INSERT OR REPLACE INTO agent_results(run_id, n, step_id, file_id, sha256) VALUES (?,?,?,?,?)",
                     (run["id"], n, step_id, f["id"], sha))
    saved = {"saved": {"n": n, "file_id": f["id"], "workspace_id": f["workspace_id"], "name": f["name"], "chars": len(full)},
             **({"cut_at_bytes": files.MAX_TEXT_BYTES} if len(full) < chars else {})}
    first = " (only its first part could be kept)" if len(full) < chars else ""
    asked = _with_note(short, f"everything it printed, {len(full):,} characters{first}, is saved: read_result with id {n}")
    if asked:
        return asked, saved
    start, end = full[:RESULT_START], full[-RESULT_END:]             # whole lines, where there are lines
    start = start[:start.rfind("\n") + 1] if start.rfind("\n") > RESULT_START // 2 else start
    end = end[end.find("\n") + 1:] if 0 <= end.find("\n") < RESULT_END // 2 else end
    return (f"[big result, {len(full):,} characters{first}, saved as result {n}. Here are its beginning and its end. To read on, call "
            f"read_result with id {n} and offset {len(start)}]\n{start.rstrip()}\n[... {len(full) - len(start) - len(end):,} "
            f"characters left out ...]\n{end}"), saved


def _with_note(short: str, note: str) -> str | None:
    """An error stays an error (the model must see that first), with a note. None if this result isn't one."""
    if '"error"' not in short[:12]:
        return None
    try:
        d = json.loads(short)
        return json.dumps({"error": str(d.pop("error"))[:1800], "note": note, **d})
    except (ValueError, AttributeError, KeyError):
        return None


def _own_result_file(conn, run: dict, r) -> dict | None:
    """The file of a saved result, if it is still that file: the user may have deleted or changed it, and its number may be another
    file's by now."""
    f = conn.execute("SELECT * FROM files WHERE id = ? AND user_id = ? AND sha256 = ?", (r["file_id"], run["user_id"], r["sha256"])).fetchone()
    return dict(f) if f else None


def read_result(conn, root, run: dict, args: dict, room: int | None = None) -> str:
    try:
        n, off = int(args.get("id") or 0), max(0, int(args.get("offset") or 0))
    except (TypeError, ValueError):
        return json.dumps({"error": "give the result's id and the offset as numbers"})
    r = conn.execute("SELECT * FROM agent_results WHERE run_id = ? AND n = ?", (run["id"], n)).fetchone()
    if r is None:
        have = [x["n"] for x in conn.execute("SELECT n FROM agent_results WHERE run_id = ? ORDER BY n", (run["id"],))]
        return json.dumps({"error": f"this task has no saved result {n}. It has: {', '.join(map(str, have)) or 'none'}"})
    gone = json.dumps({"error": f"result {n} is gone: the user deleted or changed its file. Run the tool again if you need it"})
    f = _own_result_file(conn, run, r)
    if f is None:
        return gone
    try:
        text = files._path(root, f).read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return gone
    if off >= len(text):
        return f"[result {n}: end. It has {len(text)} characters.]"
    part = files.piece(text, off, room)
    end = off + len(part)
    return (f"[result {n}: characters {off}-{end} of {len(text)}" + (f"; read on with offset {end}" if end < len(text) else "; this is the end")
            + f"]\n{part}" + (files.more_follows(end) if end < len(text) else ""))


def _highest_deleted(conn) -> int:
    return conn.execute("SELECT COALESCE(MAX(id), 0) FROM agent_last_deleted").fetchone()[0]


def clear_jobs(conn, storage) -> int:
    """Clear the content of deleted runs' jobs, those that have ended. A volunteer's result may still be being checked by a second
    computer: then it waits for that, and the copy is cleared too."""
    done = 0
    for a in conn.execute("SELECT job_id FROM agent_jobs WHERE clear = 1").fetchall():
        both = conn.execute("SELECT id, state FROM jobs WHERE id = ? OR verifies_job_id = ?", (a["job_id"], a["job_id"])).fetchall()
        if any(j["state"] not in TERMINAL for j in both):
            continue
        for j in both:
            jobs.clear_content(conn, storage, j["id"])
        with tx(conn):
            conn.execute("DELETE FROM agent_jobs WHERE job_id = ?", (a["job_id"],))
        done += 1
    return done


def delete_run(conn, storage, run: dict) -> dict:
    """The run, its steps, its saved results and the content of the jobs it made. A result file the user changed since is theirs now,
    and stays."""
    n, root = 0, storage.root
    for r in conn.execute("SELECT * FROM agent_results WHERE run_id = ?", (run["id"],)).fetchall():
        f = _own_result_file(conn, run, r)
        if f:
            files.delete_file(conn, root, f)             # 409 if it is being read right now: the run is still there to try again
            n += 1
    steps = _steps(conn, run["id"])
    with tx(conn):
        for s in steps:                                  # (jobs from before agent_jobs existed are known only by their step)
            if s["job_id"]:
                conn.execute("INSERT OR IGNORE INTO agent_jobs(job_id, run_id) VALUES (?,?)", (s["job_id"], run["id"]))
        conn.execute("UPDATE agent_jobs SET clear = 1 WHERE run_id = ?", (run["id"],))
        calls = conn.execute("SELECT COUNT(*) FROM agent_jobs a JOIN jobs j ON j.id = a.job_id WHERE a.run_id = ? AND j.type = 'chat'",
                             (run["id"],)).fetchone()[0]
        for table in ("agent_results", "agent_steps"):
            conn.execute(f"DELETE FROM {table} WHERE run_id = ?", (run["id"],))
        conn.execute("DELETE FROM agent_runs WHERE id = ?", (run["id"],))
        # people keep copies of their runs on their own PC (shanidar sync), by number: a new run must not take the place of an old one
        conn.execute("INSERT INTO agent_last_deleted SELECT ?", (max(run["id"], _highest_deleted(conn)),))
        conn.execute("DELETE FROM agent_last_deleted WHERE rowid < (SELECT MAX(rowid) FROM agent_last_deleted)")
    cleared = clear_jobs(conn, storage)
    left = conn.execute("SELECT COUNT(*) FROM agent_jobs WHERE run_id = ?", (run["id"],)).fetchone()[0]
    unknown = sum(1 for s in steps if s["kind"] == "model" and (s["data"] or {}).get("worker_id")) - calls
    return {"deleted_files": n, "cleared_jobs": cleared, "jobs_cleared_when_they_end": left,
            **({"older_calls_kept": unknown} if unknown > 0 else {})}        # made before we noted which run a model call belongs to


async def run_tool(app, run: dict, user: dict, tool_id: str, args: dict, step_id: int, stop: asyncio.Event,
                   existing_job: int | None = None, room: int | None = None) -> tuple[str | tuple[str, str | None], dict]:
    """Executes one tool call. Returns (result text for the model, or that and everything, see fit_result; extra data to store)."""
    conn = app.state.db.conn
    if tool_id == "read_result":
        return read_result(conn, app.state.storage.root, run, args, room), {}
    if tool_id.startswith("workspace:"):
        return files.agent_call(conn, app.state.storage.root, user, run, _workspace_ids(run["tools"]), tool_id,
                                args, room), {}
    if tool_id == "knowledge":
        from shanidar.coordinator import knowledge
        try:
            return await knowledge.agent_call(app, user, _knowledge_ids(run["tools"]), args), {}
        except knowledge.KnowledgeError as e:
            return json.dumps({"error": str(e)}), {}
    if tool_id == "run_python" or (tool_id.startswith("plugin:") and existing_job):
        if existing_job:
            job_id = existing_job
        else:
            code = args.get("code")
            if not isinstance(code, str) or not code.strip():
                return json.dumps({"error": "give the Python code to run in 'code'"}), {}
            spec = {"image": plugins.SCRIPT_IMAGE, "command": plugins.script_command(agent_code(code), None), "cpus": 1,
                    "memory_mb": 512, "gpu": False}
            classification, req = sandbox_placement(run, spec)
            try:
                job_id = jobs.create_job(conn, user, "batch", spec, req, classification, f"agent:{run['id']}")["id"]
            except HTTPException as e:               # e.g. this account may not use volunteers' computers: tell the agent
                return json.dumps({"error": e.detail}), {}
            _update_step(conn, step_id, job_id=job_id)
        j = await _wait_job(app, job_id, stop)
        return _sandbox_result(j), {"job_id": job_id, "worker_id": j.get("worker_id")}
    if tool_id.startswith("plugin:"):
        p, v = _plugin_for(conn, user, tool_id[7:])
        inp = args.get("input", "")
        if p["kind"] == "script":
            try:
                parsed = json.loads(inp) if isinstance(inp, str) else inp
            except ValueError:
                parsed = inp
            s = v["settings"]
            spec = {"image": plugins.SCRIPT_IMAGE, "command": plugins.script_command(v["body"], parsed),
                    "cpus": s.get("cpus", 1), "memory_mb": s.get("memory_mb", 512), "gpu": s.get("gpu", False)}
            classification, req = sandbox_placement(run, spec)
            try:
                job = jobs.create_job(conn, user, "batch", spec, req, classification, f"plugin:{p['slug']}@v{v['version']}")
            except HTTPException as e:
                return json.dumps({"error": e.detail}), {}
            with tx(conn):
                conn.execute("INSERT INTO plugin_runs(job_id, plugin_id, version, user_id, created_at)"
                             " VALUES (?,?,?,?,?)", (job["id"], p["id"], v["version"], user["id"], now()))
            _update_step(conn, step_id, job_id=job["id"])
            j = await _wait_job(app, job["id"], stop)
            return _sandbox_result(j), {"job_id": job["id"], "worker_id": j.get("worker_id")}
        text = inp if isinstance(inp, str) else json.dumps(inp)
        data, err = await call_model(app, user, run["model"], [{"role": "system", "content": v["body"]},
                                                              {"role": "user", "content": text}], None, stop,
                                     private=run_is_private(run))
        if err:
            return json.dumps({"error": err}), {}
        msg = data["choices"][0]["message"]
        return msg.get("content") or "", {"route": data.get("shanidar")}
    return json.dumps({"error": f"unknown tool {tool_id}"}), {}


# ---------- model calls (in-process gateway) ----------

def _gateway_handler(app):
    for r in app.router.routes:
        if getattr(r, "path", None) == "/v1/chat/completions" and "POST" in getattr(r, "methods", ()):
            return r.endpoint
    raise RuntimeError("gateway not registered")


def run_is_private(run: dict) -> bool:
    """A run that can read the user's Files keeps its model calls on trusted PCs or the user's own: file contents
    never go to a volunteer. Without Files its model calls are ordinary community AI jobs (decision 2026-12-21),
    and a volunteer's PC answers those only inside a sandbox (OS sandbox or VM, scheduler.can_answer), never
    with its own Ollama. Agent CODE still needs a VM sandbox on volunteers (sandbox_placement)."""
    return _uses_own_data(run["tools"])


async def call_model(app, user: dict, model: str, messages: list, tools: list | None,
                     stop: asyncio.Event, private: bool = False,
                     extra_body: dict | None = None) -> tuple[dict | None, str | None]:
    """One non-streaming chat completion through the gateway, in-process. Returns (response, error).
    Setting `stop` looks like a client disconnect to the gateway, so a pause/cancel doesn't wait for the model."""
    fake = getattr(app.state, "agent_model", None)  # tests inject a fake model here
    if fake is not None:
        return await fake(model, messages, tools, stop)
    worker_route = providers.route(model).kind in (providers.LOCAL, providers.COMMUNITY)
    body = {"model": model, "messages": messages, "stream": False, "temperature": 0.2, "max_tokens": MAX_TOKENS,
            **(NO_THINKING if worker_route else {}), **(extra_body or {})}
    if tools:
        body["tools"] = tools
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
        if not stop.is_set():
            await stop.wait()
        return {"type": "http.disconnect"}

    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
             "query_string": b"", "headers": [(b"content-type", b"application/json")], "app": app,
             "client": ("agent", 0), "server": ("coordinator", 0), "scheme": "http", "root_path": "",
             gateway.PRIVATE_SCOPE_KEY: private}
    resp = await _gateway_handler(app)(StarletteRequest(scope, receive), user=user)
    try:
        data = json.loads(resp.body or b"{}")
    except Exception:
        data = {}
    if resp.status_code >= 400:
        e = data.get("error") if isinstance(data, dict) else None
        return None, (e.get("message") if isinstance(e, dict) else str(e or data)) or f"model error {resp.status_code}"
    if not data.get("choices"):
        return None, "the model returned no answer"
    return data, None


# ---------- the loop ----------

def _step_messages(s: dict) -> list[dict]:
    if s["kind"] == "model" and s["data"]:
        return [s["data"]["message"]]
    if s["kind"] == "tool" and s["state"] != "running":
        return [{"role": "tool", "tool_call_id": s["tool_call_id"], "content": (s["content"] or "")[:RESULT_CHARS]}]
    if s["kind"] == "note" and (s["data"] or {}).get("nudge"):
        return [{"role": "user", "content": {"empty": NUDGE_EMPTY, "long": NUDGE_LONG, "go on": NUDGE_GO_ON}.get(s["data"]["nudge"], NUDGE)}]
    return []


def _messages(run: dict, steps: list[dict]) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": run["goal"]}, *(m for s in steps for m in _step_messages(s))]


# ---------- histories that no longer fit ----------

FULL = 0.8                       # start shortening at this part of the context, because the count of tokens is an estimate
KEEP_TURNS = 3                   # the last model steps with their results stay whole, if they fit
TOKENS_PER_CHAR = 0.3            # per character as files.weight counts, until this run's own calls tell
SHORTENED = "Older steps were shortened for the model, because its memory is full. Everything is still saved here."


def _size(msgs: list[dict], schemas: list[dict]) -> int:
    return files.weight(json.dumps([msgs, schemas], ensure_ascii=False))


def _tokens_per_char(steps: list[dict]) -> float:
    """Measured at the last model call that says how many tokens it read."""
    for s in reversed(steps):
        d = s["data"] if s["kind"] == "model" and s["data"] else {}
        used, chars = (d.get("usage") or {}).get("prompt_tokens"), d.get("prompt_chars")
        if used and chars and chars > 500:
            return min(1.5, max(0.15, used / chars))
    return TOKENS_PER_CHAR


GIST_CHARS = 260


def _gist(text: str, goal: str) -> str:
    """The parts of a result that have most to do with the goal, word for word: those with the goal's words that are rare in this
    result. Without such words, its beginning. (Seen 2026-12-24: with only the beginning left, llama3.1:8b made up the rest.)"""
    text = re.sub(r"\A\[[^\n]*\]\n", "", text)                      # our own line about offsets
    parts = [" ".join(p.split()) for p in re.split(r"(?<=[.!?\u061f])\s+|\n|(?<=\}),\s*", text)]
    parts = [p for p in parts if p]
    words = [set(re.findall(r"\w{3,}", p.lower())) for p in parts]
    seen: dict[str, int] = {}
    for w in (w for ws in words for w in ws):
        seen[w] = seen.get(w, 0) + 1
    wanted = {w for w in re.findall(r"\w{3,}", goal.lower()) if seen.get(w, 0) <= max(1, len(parts) // 4)}
    score = [sum(1 / seen[w] for w in ws & wanted) for ws in words]
    chosen, left = [], GIST_CHARS
    for n in sorted(range(len(parts)), key=lambda n: (-score[n], n)):
        if (score[n] <= 0 and chosen) or left < 40:
            break
        chosen.append((n, parts[n][:left]))
        left -= len(parts[n]) + 5
    return " ... ".join(p for _, p in sorted(chosen))


def _line(s: dict, goal: str) -> str:
    """One tool step in one line."""
    given = " ".join((s["input"] or "").split())
    what = "failed" if s["state"] == "failed" else f"{len(s['content'] or ''):,} characters"
    again = (s["data"] or {}).get("saved")
    return (f"{s['tool']}({given[:120]}{'...' if len(given) > 120 else ''}): {what}"
            + (f", all of it: read_result with id {again['n']}" if again else "") + f". Part of it: {_gist(s['content'] or '', goal)}")


def _room(steps: list[dict], ctx: int) -> int:
    """How many characters a model call may have, the answer's own room left out."""
    return int((ctx - min(MAX_TOKENS, ctx // 4)) * FULL / _tokens_per_char(steps))


def room_for_results(run: dict, steps: list[dict], schemas: list[dict], ctx: int) -> int:
    """How much the results of ONE model step may be together, so that the model really gets to see them. (Seen 2026-12-24: llama3.1:8b
    asked for eight files at once; cut to fit, they were useless, and it answered nonsense.) One result always goes."""
    asked = [s for s in steps if s["kind"] == "model"][-1:]
    fixed = _size(_messages(run, asked), schemas) + 260 * len(asked and asked[0]["data"]["message"].get("tool_calls") or [])
    return max(1500, int((_room(steps, ctx) - fixed) * 0.8))


READ_ABOUT = 1500        # a next result is likely to be at least this long
NO_ROOM = "not done yet: there was no room for this result. Call this tool again in your next step, with fewer calls at once."


def shorten(run: dict, steps: list[dict], schemas: list[dict], ctx: int, harder: bool = False) -> tuple[list[dict], dict | None]:
    """The messages for the next model call, made to fit. Second: what was shortened, or None if nothing was.
    From the oldest on: first results become one line each, then whole steps do. A tool call and its results always go together. The
    last KEEP_TURNS steps are touched only if they alone are too much, and the very last one keeps at least the start of each result."""
    msgs = _messages(run, steps)
    room = int(_room(steps, ctx) * (0.6 if harder else 1))
    if _size(msgs, schemas) <= room:
        return msgs, None
    turns: list[list[dict]] = []                                 # a model step with everything up to the next one
    for s in steps:
        if s["kind"] == "model" and s["data"]:
            turns.append([])
        if turns:
            turns[-1].append(s)
    results: dict[int, str] = {}                                 # step id -> what is sent instead
    dropped = 0

    def build() -> list[dict]:
        goal = run["goal"]
        if dropped:
            lines = []
            for n, turn in enumerate(turns[:dropped], 1):
                said = " ".join((turn[0]["data"]["message"].get("content") or "").split())[:150]
                lines += [f"{n}. {said}".rstrip()] + [f"   {_line(s, run['goal'])}" for s in turn if s["kind"] == "tool"]
            total = "\n".join(lines)
            if len(total) > room // 3:                           # many steps: the newest of these lines matter most
                total = "(the first ones are left out)\n" + total[-(room // 3):].split("\n", 1)[-1]
            goal += (f"\n\n[Your first {dropped} steps, shortened because there was no room for all of it. Never guess what is missing: call "
                     f"the tool again if you need more.\n{total}\n]")
        out = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": goal}]
        for turn in turns[dropped:]:
            for s in turn:
                out += [{**m, "content": results[s["id"]]} for m in _step_messages(s)] if s["id"] in results else _step_messages(s)
        return out

    def fits() -> bool:
        return _size(build(), schemas) <= room
    for keep in (KEEP_TURNS, 1):
        older = turns[:-keep]
        for s in (s for turn in older for s in turn if s["kind"] == "tool" and len(s["content"] or "") > 300):
            if s["id"] not in results:
                results[s["id"]] = f"[shortened: {_line(s, run['goal'])}. Never guess the rest: call the tool again if you need it]"
                if fits():
                    break
        while not fits() and dropped < len(older):
            dropped += 1
        if fits():
            break
    if not fits() and turns:                                     # the last step alone is too much
        last = [s for s in turns[-1] if s["kind"] == "tool" and len(s["content"] or "") > 300]
        over = _size(build(), schemas) - room
        each = max(150, (sum(len(s["content"][:RESULT_CHARS]) for s in last) - over) // max(1, len(last)) - 80)
        for s in last:
            if len(s["content"]) > each:
                results[s["id"]] = f"[shortened: the first {each} of {len(s['content']):,} characters]\n{s['content'][:each]}"
    gone = {s["id"] for turn in turns[:dropped] for s in turn if s["kind"] == "tool"}
    return build(), {"results": len(set(results) - gone), "steps": dropped, "step_ids": sorted(set(results) | gone)}


def _note_shortened(conn, run_id: int, steps: list[dict], cut: dict) -> None:
    """One note in the run, at the place where it first happened; it always tells the present state."""
    text = (f"{SHORTENED} Now as one line each: {cut['steps']} whole step{'s' if cut['steps'] != 1 else ''} and the results of "
            f"{cut['results']} more tool call{'s' if cut['results'] != 1 else ''}. Your goal is always sent in full.")
    old = next((s for s in steps if s["kind"] == "note" and (s["data"] or {}).get("shortened")), None)
    if old is None:
        _add_step(conn, run_id, "note", content=text, data={"shortened": cut})
    elif old["data"]["shortened"] != cut:
        _update_step(conn, old["id"], content=text, data={"shortened": cut})


CUT_OFF = "the model kept writing until its reply was cut off, without giving an answer"
EMPTY_ANSWER = "the model stopped without answering; thinking models may need more room"
# Agent calls to Ollama models turn "thinking" off: a thinking model (qwen3, deepseek-r1) can spend the whole
# MAX_TOKENS budget reasoning and return neither text nor a tool call. Sent only on local/community routes;
# outside providers get the body unchanged (many reject reasoning_effort on non-reasoning models).
NO_THINKING = {"reasoning_effort": "none"}


NUDGE = ("That was not an answer: you wrote a tool call as text. Call a tool properly, or call finish with your "
         "final answer in plain words.")
# Ollama drops a tool call it can't read (most often code with quotes that weren't escaped) and hands over an empty reply.
NUDGE_EMPTY = ("Your last reply arrived empty. If you called a tool, its arguments were not valid JSON: inside a JSON string write "
               "every double quote as \\\" and every new line as \\n, or use single quotes in code. Try again, or call finish.")
NUDGE_LONG = ("Your last reply was cut off because it was too long, so it doesn't count as an answer. Don't think out loud. Call the next "
              "tool now, or call finish with a short final answer.")
NUDGE_GO_ON = ("Good. But you are not finished: some of what you asked for was not done, because there was no room for it. Ask for it again now "
               "by calling the tools. When you have everything, call finish.")
MAX_NUDGES = 2
_TOOL_TEXT = re.compile(r'^\s*[{}\[\]]?\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"(parameters|arguments)"\s*:')


def looks_like_tool_call(text: str) -> bool:
    """Small models sometimes 'answer' with a tool call written out as JSON text instead of calling it."""
    lines = [ln for ln in (text or "").splitlines() if ln.strip()]
    return bool(lines) and sum(bool(_TOOL_TEXT.match(ln)) for ln in lines) * 2 >= len(lines)


ALREADY_IN_PARTS = {"workspace:read", "read_result"}      # these have an offset of their own: nothing to save again
COMMITTING = {"finish", "write_workspace_file"}
HELD_BACK = ("not done: you asked for this in the same step as reading data, so it couldn't use what you read. "
             "Look at the results above, then call it again.")


def _call_index(steps: list[dict], call: dict) -> int:
    """Position of a tool call within its model turn."""
    last = next((s for s in reversed(steps) if s["kind"] == "model"), None)
    calls = (last["data"]["message"].get("tool_calls") or []) if last and last["data"] else []
    return next((i for i, c in enumerate(calls) if c["id"] == call["id"]), 0)


def _lookup_key(name: str, args: dict) -> str:
    """Identity of a lookup, so re-reading the same thing counts as already seen (offset 0 = no offset)."""
    a = {k: v for k, v in (args or {}).items() if not (k == "offset" and v in (0, "0", None, ""))}
    return name + json.dumps(a, sort_keys=True, default=str)


def _seen_before(steps: list[dict]) -> set[str]:
    """Lookups that finished in EARLIER turns: the model has seen their results already."""
    last = max((i for i, s in enumerate(steps) if s["kind"] == "model"), default=0)
    out = set()
    # a result that was shortened isn't known any more: reading it again is a new lookup
    shortened = {i for s in steps if s["kind"] == "note" for i in ((s["data"] or {}).get("shortened") or {}).get("step_ids", [])}
    for s in steps[:last]:
        if s["id"] not in shortened and s["kind"] == "tool" and s["state"] == "done" and (s["tool"] or "") not in COMMITTING:
            try:
                out.add(_lookup_key(s["tool"], json.loads(s["input"] or "{}")))
            except ValueError:
                pass
    return out


def _read_before(steps: list[dict], args: dict) -> bool:
    """Did this run read from this file already? Small models carry the offset of one file over to the next, and would see only its end."""
    for s in steps:
        if s["kind"] == "tool" and s["state"] == "done" and s["tool"] == "read_workspace_file":
            try:
                a = json.loads(s["input"] or "{}")
            except ValueError:
                continue
            if a.get("name") == args.get("name") and a.get("workspace") == args.get("workspace"):
                return True
    return False


def _looked_this_turn(steps: list[dict]) -> bool:
    """True if a NEW lookup of the last model turn already ran (so a resumed turn keeps holding back writes).
    Re-reading something seen in an earlier turn doesn't count: the model already knows that data."""
    last = max((i for i, s in enumerate(steps) if s["kind"] == "model"), default=None)
    if last is None:
        return False
    seen = _seen_before(steps)
    for s in steps[last + 1:]:
        if s["kind"] == "tool" and s["state"] != "running" and (s["tool"] or "") not in COMMITTING:
            try:
                if _lookup_key(s["tool"], json.loads(s["input"] or "{}")) not in seen:
                    return True
            except ValueError:
                return True
    return False


def _pending_tools(steps: list[dict]) -> list[dict]:
    """Tool calls of the last model message that have no finished result yet."""
    last = next((s for s in reversed(steps) if s["kind"] == "model"), None)
    if not last or not last["data"]:
        return []
    done = {s["tool_call_id"] for s in steps if s["kind"] == "tool" and s["state"] != "running"}
    return [c for c in last["data"]["message"].get("tool_calls") or [] if c["id"] not in done]


def _args(call: dict) -> dict:
    a = call.get("function", {}).get("arguments")
    if isinstance(a, dict):
        return a
    try:
        v = json.loads(a or "{}")
        return v if isinstance(v, dict) else {"input": v}
    except ValueError:
        return {"input": a}


async def loop(app, run_id: int, stop: asyncio.Event) -> None:
    conn = app.state.db.conn
    # each run is a task of its own, so this holds for this run only
    jobs.on_created.set(lambda job_id: conn.execute("INSERT OR IGNORE INTO agent_jobs(job_id, run_id) VALUES (?,?)", (job_id, run_id)))
    while True:
        run = _run(conn, run_id)
        if run is None or run["state"] != "running" or stop.is_set():
            return
        user = _user(conn, run["user_id"])
        steps = _steps(conn, run_id)
        if _active_seconds(run) > run["max_seconds"]:
            _add_step(conn, run_id, "error", content=f"Stopped: the run used its {run['max_seconds'] / 60:g}-minute time limit.")
            _set_state(conn, run_id, "failed", error="time limit reached")
            return
        try:
            schemas, names = tool_schemas(conn, user, run["tools"])
            if conn.execute("SELECT 1 FROM agent_results WHERE run_id = ?", (run_id,)).fetchone():
                schemas.insert(-1, READ_RESULT)
                names["read_result"] = "read_result"
        except HTTPException as e:
            _add_step(conn, run_id, "error", content=f"A tool isn't available any more: {e.detail}")
            _set_state(conn, run_id, "failed", error=str(e.detail))
            return

        pending = _pending_tools(steps)
        if pending:
            looked, seen = _looked_this_turn(steps), _seen_before(steps)
            ctx = contexts.known(conn, user["id"], run["model"], run_is_private(run)) or contexts.assumed(run["model"])
            room = room_for_results(run, steps, schemas, ctx)
            at = max(i for i, s in enumerate(steps) if s["kind"] == "model")
            got = sum(files.weight(s["content"] or "") for s in steps[at + 1:] if s["kind"] == "tool")      # of this step, before a restart
            for call in pending:
                if stop.is_set():
                    return
                name, args = call["function"]["name"], _args(call)
                if _call_index(steps, call) >= MAX_CALLS_PER_TURN:
                    _add_step(conn, run_id, "tool", tool=name, tool_call_id=call["id"], input=json.dumps(args),
                              state="failed", content=json.dumps({"error": f"not done: at most {MAX_CALLS_PER_TURN} "
                                                                           "tool calls per step"}))
                    continue
                if looked and name in COMMITTING:
                    # The model asked for data and, in the same breath, wrote/answered without having seen it.
                    _add_step(conn, run_id, "tool", tool=name, tool_call_id=call["id"], input=json.dumps(args),
                              state="failed", content=json.dumps({"error": HELD_BACK}))
                    continue
                tool_id = names.get(name)
                only_reads = (tool_id or "").startswith(("workspace:list", "workspace:read", "read_result", "knowledge"))
                if name not in COMMITTING and not only_reads and got and got + READ_ABOUT > room:
                    _add_step(conn, run_id, "tool", tool=name, tool_call_id=call["id"], input=json.dumps(args),
                              state="failed", content=json.dumps({"error": NO_ROOM}))
                    looked = True
                    continue
                if name not in COMMITTING and _lookup_key(name, args) not in seen:
                    looked = True
                if name == "finish" or names.get(name) == "finish":
                    answer = str(args.get("answer") or args.get("input") or "").strip() or "(no answer given)"
                    _add_step(conn, run_id, "answer", content=answer, tool="finish", tool_call_id=call["id"])
                    _set_state(conn, run_id, "succeeded", answer=answer)
                    return
                existing = next((s for s in steps if s["kind"] == "tool" and s["tool_call_id"] == call["id"]), None)
                step_id = existing["id"] if existing else _add_step(
                    conn, run_id, "tool", tool=name, tool_call_id=call["id"], input=json.dumps(args), state="running")
                started = time.monotonic()
                try:
                    if tool_id is None:
                        result, extra = json.dumps({"error": f"there is no tool called {name}"}), {}
                    else:
                        if tool_id == "workspace:read" and args.get("offset") and not _read_before(steps, args):
                            args = {k: v for k, v in args.items() if k != "offset"}        # an offset it got from another file
                        result, extra = await run_tool(app, run, user, tool_id, args, step_id, stop,
                                                       existing_job=existing["job_id"] if existing else None, room=room)
                except asyncio.CancelledError:
                    return  # paused or cancelled mid-tool; the step stays 'running' and resumes later
                except HTTPException as e:
                    result, extra = json.dumps({"error": str(e.detail)}), {}
                short, full = result if isinstance(result, tuple) else (result, None)
                if tool_id in ALREADY_IN_PARTS:
                    result = short
                else:
                    result, saved = fit_result(conn, app.state.storage.root, user, run, step_id, name, short, full)
                    extra = {**extra, **saved}
                if only_reads and got and got + files.weight(result) > room:
                    result, extra = json.dumps({"error": NO_ROOM}), {}      # reading costs nothing: look first, then see if it fits
                    looked = True
                got += files.weight(result)
                failed = '"error"' in result[:12]
                _update_step(conn, step_id, content=result, state="failed" if failed else "done", finished_at=now(),
                             data={**extra, "seconds": round(time.monotonic() - started, 2)})
            continue

        if run["steps_used"] >= run["max_steps"]:
            _add_step(conn, run_id, "error", content=f"Stopped: the run used all {run['max_steps']} steps without finishing.")
            _set_state(conn, run_id, "failed", error="step limit reached")
            return
        started = time.monotonic()
        private = run_is_private(run)
        ctx = contexts.known(conn, user["id"], run["model"], private) or contexts.assumed(run["model"])
        for harder in (False, True):
            msgs, cut = shorten(run, steps, schemas, ctx, harder)
            if cut:
                _note_shortened(conn, run_id, steps, cut)
                steps = _steps(conn, run_id)
            data, err = await call_model(app, user, run["model"], msgs, schemas, stop, private=private)
            full, size = contexts.too_long(err)
            if not full or stop.is_set():
                break
            if size and providers.route(run["model"]).kind == "provider":
                contexts.note(conn, contexts.provider_id(run["model"], user["id"]), run["model"], size)
            ctx = min(ctx, size or int(_size(msgs, schemas) * _tokens_per_char(steps)))         # it didn't fit after all: once more, with less
        if stop.is_set():
            return  # paused/cancelled while the model was thinking; this call is simply redone on resume
        with tx(conn):  # count the model call against the step limit
            conn.execute("UPDATE agent_runs SET steps_used = steps_used + 1, updated_at = ? WHERE id = ?", (now(), run_id))
        if err:
            _add_step(conn, run_id, "error", content=err)
            _set_state(conn, run_id, "failed", error=err)
            return
        msg = data["choices"][0]["message"]
        message = {"role": "assistant", "content": msg.get("content") or "", "tool_calls": msg.get("tool_calls") or []}
        if not message["tool_calls"]:
            message.pop("tool_calls")
        info = data.get("shanidar") or {}
        _add_step(conn, run_id, "model", content=message["content"], data={
            "message": message, "usage": data.get("usage"), "prompt_chars": _size(msgs, schemas), "route": info.get("route"), "model": info.get("model"),
            "worker_id": info.get("worker_id"), "seconds": round(time.monotonic() - started, 2)})
        if not message.get("tool_calls"):
            if looks_like_tool_call(message["content"]):
                nudges = sum(1 for s in steps if s["kind"] == "note" and (s["data"] or {}).get("nudge"))
                if nudges >= MAX_NUDGES:
                    msg_ = ("Stopped: the model kept writing tool calls as text instead of using them or answering. "
                            "Try a model with better tool support, such as qwen2.5 or llama3.1.")
                    _add_step(conn, run_id, "error", content=msg_)
                    _set_state(conn, run_id, "failed", error="the model wrote tool calls as text instead of answering")
                    return
                _add_step(conn, run_id, "note", content="The model wrote a tool call as text; asked it to try again.",
                          data={"nudge": True})
                continue
            # a plain answer without calling finish: accept it as the final answer, unless it was cut off in the middle
            answer = message["content"].strip()
            wrote = (data.get("usage") or {}).get("completion_tokens") or 0
            last = max(i for i, s in enumerate(steps) if s["kind"] == "model") if any(s["kind"] == "model" for s in steps) else 0
            if answer and any(s["kind"] == "tool" and NO_ROOM in (s["content"] or "") for s in steps[last:]):
                # it wrote down what it saw, but there is more to read: these are notes, not the answer
                _add_step(conn, run_id, "note", content="Not everything it asked for fitted in one step; asked it to go on with the rest.",
                          data={"nudge": "go on"})
                continue
            if answer and (wrote >= MAX_TOKENS or data["choices"][0].get("finish_reason") == "length"):
                if any(s["kind"] == "note" and (s["data"] or {}).get("nudge") == "long" for s in steps):
                    _add_step(conn, run_id, "error", content=f"Stopped: {CUT_OFF}. What it wrote is in the steps above.")
                    _set_state(conn, run_id, "failed", error=CUT_OFF)
                    return
                _add_step(conn, run_id, "note", content="The model wrote on and on until its reply was cut off; asked it to be brief.",
                          data={"nudge": "long"})
                continue
            if not answer and 0 < wrote < MAX_TOKENS * 0.9 and sum(
                    1 for s in steps if s["kind"] == "note" and (s["data"] or {}).get("nudge")) < MAX_NUDGES:
                _add_step(conn, run_id, "note", content="The model's reply came out empty, probably a tool call that couldn't be read; "
                          "asked it to try again.", data={"nudge": "empty"})
                continue
            if not answer:
                # nothing at all: no text and no tool call (often a thinking model that used its whole budget)
                _add_step(conn, run_id, "error", content=f"Stopped: {EMPTY_ANSWER}.")
                _set_state(conn, run_id, "failed", error=EMPTY_ANSWER)
                return
            _add_step(conn, run_id, "answer", content=answer)
            _set_state(conn, run_id, "succeeded", answer=answer)
            return


# ---------- runner ----------

class Runner:
    """One asyncio task per running agent, in the coordinator's event loop."""

    def __init__(self, app):
        self.app, self.tasks, self.stops = app, {}, {}

    def start(self, run_id: int) -> None:
        if run_id in self.tasks and not self.tasks[run_id].done():
            return
        stop = asyncio.Event()
        self.stops[run_id] = stop

        async def go():
            try:
                await loop(self.app, run_id, stop)
            except Exception as e:  # never leave a run stuck in 'running' on a bug
                conn = self.app.state.db.conn
                _add_step(conn, run_id, "error", content=f"Internal error: {e}")
                _set_state(conn, run_id, "failed", error=f"internal error: {e}")
        self.tasks[run_id] = asyncio.get_running_loop().create_task(go())

    def stop(self, run_id: int) -> None:
        if run_id in self.stops:
            self.stops[run_id].set()

    def resume_all(self) -> None:
        conn = self.app.state.db.conn
        for r in conn.execute("SELECT id FROM agent_runs WHERE state = 'running'"):
            # time spent while the coordinator was down doesn't count against the run
            _set_state(conn, r["id"], "running")
            self.start(r["id"])


def _view(conn, run: dict, with_steps: bool = False) -> dict:
    out = dict(run)
    out["active_seconds"] = round(_active_seconds(run), 1)
    out["max_minutes"] = run["max_seconds"] / 60
    if with_steps:
        out["steps"] = _steps(conn, run["id"])
    return out


# ---------- routes ----------

def register(app: FastAPI) -> None:
    r = APIRouter(prefix="/agents", tags=["agents"])
    user_dep = Depends(auth.current_user)

    def conn_of(request: Request):
        _ready(request.app.state)
        return request.app.state.db.conn

    def runner(request: Request) -> Runner:
        return request.app.state.agent_runner

    def owned(conn, run_id: int, user: dict) -> dict:
        run = _run(conn, run_id)
        if run is None or (run["user_id"] != user["id"] and not user["is_admin"]):
            raise HTTPException(404, "agent run not found")
        return run

    @r.get("/tools")
    async def tools(request: Request, user=user_dep):
        return available_tools(conn_of(request), user)

    @r.post("")
    async def create(body: NewRun, request: Request, user=user_dep):
        conn = conn_of(request)
        tools_ = list(dict.fromkeys(body.tools))
        for t in tools_:
            if t != "run_python" and not t.startswith("plugin:") and not (
                    t.startswith(("workspace:", "knowledge:")) and t[10:].isdigit()):
                raise HTTPException(422, f"unknown tool '{t}'")
        tool_schemas(conn, user, tools_)  # raises 404 for a plugin the user can't use
        rt = providers.route(body.model)
        if rt.kind == "provider" and rt.provider not in providers.PROVIDERS:
            raise HTTPException(422, f"unknown model '{body.model}'")
        t = now()
        with tx(conn):
            cur = conn.execute(
                "INSERT INTO agent_runs(id, user_id, goal, model, tools, max_steps, max_seconds, state, run_started_at,"
                " created_at, updated_at) VALUES ((SELECT MAX(?, COALESCE(MAX(id), 0)) + 1 FROM agent_runs),?,?,?,?,?,?,'running',?,?,?)",
                (_highest_deleted(conn), user["id"], body.goal.strip(), body.model, json.dumps(tools_), body.max_steps,
                 body.max_minutes * 60, t, t, t))
        runner(request).start(cur.lastrowid)
        return _view(conn, _run(conn, cur.lastrowid))

    @r.get("")
    async def list_runs(request: Request, user=user_dep, limit: int = 50):
        conn = conn_of(request)
        rows = conn.execute("SELECT id FROM agent_runs WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                            (user["id"], min(limit, 200))).fetchall()
        return [_view(conn, _run(conn, x["id"])) for x in rows]

    @r.get("/{run_id}")
    async def detail(run_id: int, request: Request, user=user_dep):
        conn = conn_of(request)
        return _view(conn, owned(conn, run_id, user), with_steps=True)

    @r.delete("/{run_id}")
    async def delete(run_id: int, request: Request, user=user_dep):
        """Only your own, and only when it has ended. Removes its steps, the big results it saved in your files, and what was in
        the jobs it made (their bare rows stay, for credits and usage)."""
        conn = conn_of(request)
        run = owned(conn, run_id, user)
        if run["user_id"] != user["id"]:
            raise HTTPException(404, "agent run not found")
        task = runner(request).tasks.get(run_id)
        if run["state"] in ("running", "paused"):
            raise HTTPException(409, f"this run is {run['state']}: cancel it first, then delete it")
        if task and not task.done():                         # cancelled a moment ago: its last step is still being written
            await asyncio.wait([task], timeout=5)
            if not task.done():
                raise HTTPException(409, "this run is still stopping. Try again in a few seconds")
        return {"id": run_id, "deleted": True, **delete_run(conn, request.app.state.storage, run)}

    @r.post("/{run_id}/pause")
    async def pause(run_id: int, request: Request, user=user_dep):
        conn = conn_of(request)
        run = owned(conn, run_id, user)
        if run["state"] != "running":
            raise HTTPException(409, f"the run is {run['state']}, not running")
        _set_state(conn, run_id, "paused")
        runner(request).stop(run_id)
        _add_step(conn, run_id, "note", content="Paused by you.")
        return _view(conn, _run(conn, run_id))

    @r.post("/{run_id}/resume")
    async def resume(run_id: int, request: Request, user=user_dep):
        conn = conn_of(request)
        run = owned(conn, run_id, user)
        if run["state"] != "paused":
            raise HTTPException(409, f"the run is {run['state']}, not paused")
        _set_state(conn, run_id, "running")
        _add_step(conn, run_id, "note", content="Resumed.")
        runner(request).start(run_id)
        return _view(conn, _run(conn, run_id))

    @r.post("/{run_id}/cancel")
    async def cancel(run_id: int, request: Request, user=user_dep):
        conn = conn_of(request)
        run = owned(conn, run_id, user)
        if run["state"] not in ("running", "paused"):
            raise HTTPException(409, f"the run is already {run['state']}")
        _set_state(conn, run_id, "cancelled", error="cancelled by you")
        runner(request).stop(run_id)
        for s in _steps(conn, run_id):  # stop any sandbox job a tool started
            if s["kind"] == "tool" and s["state"] == "running":
                if s["job_id"]:
                    groups.cancel(conn, s["job_id"], "agent run cancelled")
                _update_step(conn, s["id"], state="failed", content=json.dumps({"error": "cancelled"}), finished_at=now())
        _add_step(conn, run_id, "note", content="Cancelled by you.")
        return _view(conn, _run(conn, run_id))

    app.include_router(r)

    # resume runs that were 'running' when the coordinator stopped (wraps the app's lifespan, no edits to it)
    inner = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(a):
        async with inner(a) as state:
            _ready(a.state)
            a.state.agent_runner = Runner(a)
            a.state.agent_runner.resume_all()
            yield state
            for run_id, ev in list(a.state.agent_runner.stops.items()):
                ev.set()  # stop loops quietly; their runs stay 'running' and resume on the next start
            if busy := [t for t in a.state.agent_runner.tasks.values() if not t.done()]:
                await asyncio.wait(busy, timeout=5)      # they still write to the database, which closes after this
    app.router.lifespan_context = lifespan
