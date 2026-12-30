"""SQLite storage. The only module that writes SQL, so moving to Postgres later touches one file."""
import json
import sqlite3
import threading
import time
import weakref
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    api_key_hash TEXT UNIQUE NOT NULL,
    is_admin INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS workers (
    id INTEGER PRIMARY KEY,
    owner_user_id INTEGER NOT NULL REFERENCES users(id),
    name TEXT NOT NULL,
    token_hash TEXT UNIQUE NOT NULL,
    trusted INTEGER NOT NULL DEFAULT 0,
    caps TEXT NOT NULL DEFAULT '{}',        -- json: cpu_cores, ram_gb, gpu_name, vram_gb, models, job_types
    state TEXT NOT NULL DEFAULT 'online',   -- online | low_memory | in_use | paused | offline
    reliability REAL NOT NULL DEFAULT 1.0,  -- 0..1, drops when leases expire
    last_seen REAL,
    last_poll REAL,                         -- when it last asked for work (idle signal)
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    type TEXT NOT NULL,                     -- chat | echo | batch
    spec TEXT NOT NULL,                     -- json input for the runner
    requirements TEXT NOT NULL DEFAULT '{}',-- json: model, needs_gpu, min_vram_gb, min_ram_gb
    classification TEXT NOT NULL DEFAULT 'public',  -- public | private (private => trusted workers only)
    state TEXT NOT NULL DEFAULT 'queued',   -- queued | leased | succeeded | failed
    attempts INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL,
    worker_id INTEGER REFERENCES workers(id),
    error TEXT,
    created_at REAL NOT NULL,
    queued_at REAL NOT NULL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS jobs_state ON jobs(state, queued_at);
CREATE TABLE IF NOT EXISTS leases (
    id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    worker_id INTEGER NOT NULL REFERENCES workers(id),
    granted_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'active'   -- active | completed | expired | released
);
CREATE INDEX IF NOT EXISTS leases_active ON leases(status, expires_at);
CREATE INDEX IF NOT EXISTS leases_job ON leases(job_id);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    job_id INTEGER,
    worker_id INTEGER,
    kind TEXT NOT NULL,
    detail TEXT,
    at REAL NOT NULL,
    code TEXT                               -- why a PC handed a job back (shown.CODES)
);
-- Append-only. Spendable = SUM(delta) over kind IN ('earn','release','spend','adjust'); 'held' = unverified.
CREATE TABLE IF NOT EXISTS ledger (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    delta REAL NOT NULL,
    kind TEXT NOT NULL,                     -- earn | held | spend | adjust
    job_id INTEGER REFERENCES jobs(id),
    worker_id INTEGER REFERENCES workers(id),
    work_units REAL,
    unit TEXT,
    rate_version TEXT,
    created_at REAL NOT NULL
);
-- Login sessions / extra keys. users.api_key_hash stays valid too (admin bootstrap key).
CREATE TABLE IF NOT EXISTS api_keys (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    key_hash TEXT UNIQUE NOT NULL,
    label TEXT,
    created_at REAL NOT NULL
);
-- Users' own keys for external AI providers (bring your own key). Encrypted at rest; never sent to workers.
CREATE TABLE IF NOT EXISTS provider_keys (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    provider TEXT NOT NULL,
    base_url TEXT,                          -- only for provider 'custom'
    key_enc BLOB NOT NULL,
    last4 TEXT NOT NULL,
    status TEXT NOT NULL,                   -- verified | unverified
    created_at REAL NOT NULL,
    UNIQUE(user_id, provider)
);
-- One row per gateway request, whichever route served it (for transparency and later billing).
CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    route TEXT NOT NULL,                    -- local | community | provider
    provider TEXT,
    model TEXT NOT NULL,
    job_id INTEGER,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    status INTEGER,
    created_at REAL NOT NULL
);
CREATE TRIGGER IF NOT EXISTS ledger_no_update BEFORE UPDATE ON ledger
    BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
CREATE TRIGGER IF NOT EXISTS ledger_no_delete BEFORE DELETE ON ledger
    BEGIN SELECT RAISE(ABORT, 'ledger is append-only'); END;
"""

# Indexes on the ledger. Kinds:
#   earn     +x  verified reward (trusted worker)          spendable
#   held     +x  unverified reward (volunteer)             not spendable
#   held     -x  hold cleared (released or forfeited)
#   release  +x  held reward released after verification   spendable
#   spend/adjust  manual or future checkout entries        spendable
LEDGER_INDEXES = """
DROP INDEX IF EXISTS ledger_one_reward_per_job;
-- At most one reward per job and at most one release per job, whatever happens with retries.
CREATE UNIQUE INDEX IF NOT EXISTS ledger_one_reward_per_job_v2
    ON ledger(job_id) WHERE kind IN ('earn', 'held') AND delta > 0;
CREATE UNIQUE INDEX IF NOT EXISTS ledger_one_release_per_job
    ON ledger(job_id) WHERE kind = 'release';
CREATE UNIQUE INDEX IF NOT EXISTS ledger_one_unhold_per_job
    ON ledger(job_id) WHERE kind = 'held' AND delta < 0;
"""

# Columns added after the first release; added in place so existing data survives.
ADDED_COLUMNS = {
    "events": {"code": "TEXT"},
    "users": {"password_hash": "TEXT",
              "mark": "TEXT"},                     # student | researcher | NULL: set by the host only (access.py)
    "workers": {"verified_ok": "INTEGER NOT NULL DEFAULT 0", "verified_bad": "INTEGER NOT NULL DEFAULT 0",
                "approved": "INTEGER"},             # the host's own word: 1 yes, 0 no, NULL: not said (scheduler.host_agreed)
    "jobs": {"verifies_job_id": "INTEGER REFERENCES jobs(id)",
             "verification": "TEXT",            # on a volunteer's job: pending | passed | failed
             "name": "TEXT",                    # human label (e.g. a Labs experiment name)
             "parent_id": "INTEGER REFERENCES jobs(id)",      # piece of a split job (group)
             "speculative_of": "INTEGER REFERENCES jobs(id)",  # backup copy of a slow piece
             "waiting_reason": "TEXT",          # why a PC handed it back, while it is queued again (waiting.py)
             "memory_stops": "INTEGER NOT NULL DEFAULT 0",    # how often a PC ran out of memory with it
             "error_code": "TEXT"},             # out_of_memory | NULL
}

# Job states: queued | leased | succeeded | failed | cancelled ; groups: running | succeeded | failed | cancelled
TERMINAL = ("succeeded", "failed", "cancelled")


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA secure_delete=ON")              # what is deleted is overwritten; otherwise its text stays in the file's free space
    return conn


def add_column(conn, table: str, col: str, decl: str) -> None:
    """ALTER TABLE ... ADD COLUMN, if it isn't there yet. Safe when two requests run the same lazy migration at once
    (both may see the column missing; the second ALTER then finds it already added)."""
    if col in {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}:
        return
    try:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
    except sqlite3.OperationalError as e:
        if "duplicate column" not in str(e):
            raise


def init(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    for table, cols in ADDED_COLUMNS.items():
        have = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
        for col, decl in cols.items():
            if col not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
    conn.executescript(LEDGER_INDEXES)
    from shanidar.coordinator import logins
    logins.init(conn)


class ThreadConn:
    """Stand-in for a sqlite3.Connection that, on every call, uses the CALLING thread's own connection.

    Why: FastAPI runs a sync dependency (`conn=Depends(db)`) and the sync endpoint in different thread-pool
    threads, so a connection fetched in thread A was used in thread B while another request in thread A used
    it too. Two threads on one connection gave "cannot start a transaction within a transaction" (heartbeat
    500s) and "InterfaceError: bad parameter or other API misuse" (GET /jobs/94 500). With this proxy the
    object can be passed between threads freely; each statement and transaction runs on its own thread's
    connection. A transaction (`tx`) must begin and end in one thread, which all callers do (no await inside)."""

    __slots__ = ("_db",)

    def __init__(self, db: "Database"):
        self._db = db

    def __getattr__(self, name):
        return getattr(self._db.thread_conn(), name)


class Database:
    """One SQLite connection per thread; `conn` is a proxy that always picks the calling thread's one."""

    def __init__(self, path: Path):
        self.path = path
        self._local = threading.local()
        self._open: list[tuple[weakref.ref, sqlite3.Connection]] = []        # (its thread, its connection)
        self._lock, self._closed = threading.Lock(), False
        self.conn = ThreadConn(self)
        init(self.conn)

    def thread_conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = connect(self.path)
            with self._lock:
                if self._closed:                         # too late: a thread that is still finishing gets one, but nobody waits for it
                    self._local.conn = c
                    return c
                for t, old in self._open:                # connections of threads that are gone
                    if t() is None or not t().is_alive():
                        old.close()
                self._open = [(t, old) for t, old in self._open if t() is not None and t().is_alive()]
                self._open.append((weakref.ref(threading.current_thread()), c))
            self._local.conn = c
        return c

    def empty_wal(self) -> bool:
        """Deleted text is also in the -wal file until that is emptied. The sweeper calls this about once a minute. While someone is reading it
        doesn't work, and it doesn't wait for them: False, then try again later."""
        wal = self.path.with_name(self.path.name + "-wal")
        try:
            if not wal.stat().st_size:
                return True
        except OSError:
            return True
        c = self.thread_conn()
        c.execute("PRAGMA busy_timeout=0")
        try:
            return c.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0] == 0
        except sqlite3.OperationalError:
            return False
        finally:
            c.execute("PRAGMA busy_timeout=30000")

    def close(self) -> None:
        """At a normal end: close every connection. The last one to close moves the -wal file into the database and removes it, so the
        folder can be copied as it is. (After a crash that happens at the next start.) Only when no request is running any more."""
        with self._lock:
            self._closed = True
            connections, self._open = [c for _, c in self._open], []
        for c in connections:
            try:
                c.close()
            except sqlite3.Error:                        # in use after all: then the -wal file stays, as after a crash. Nothing is lost
                pass
        self._local = threading.local()


@contextmanager
def tx(conn: sqlite3.Connection):
    """Write transaction that takes the write lock up front, so lease grants cannot race."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise


def now() -> float:
    return time.time()


def row(r: sqlite3.Row | None) -> dict | None:
    if r is None:
        return None
    d = dict(r)
    for k in ("caps", "spec", "requirements"):
        if k in d and isinstance(d[k], str):
            d[k] = json.loads(d[k])
    return d


def log_event(conn, kind: str, job_id=None, worker_id=None, detail: str | None = None, code: str | None = None) -> None:
    conn.execute(
        "INSERT INTO events(job_id, worker_id, kind, detail, at, code) VALUES (?,?,?,?,?,?)",
        (job_id, worker_id, kind, detail, now(), code),
    )
