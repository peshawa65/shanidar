"""How much text a model can take in at once (its context), as reported by whoever ran it: each PC picks it by its free memory, so
the same model can have different sizes on different PCs. Agents use it to shorten long histories in time, and not before."""
import re

from shanidar.coordinator import providers, scheduler
from shanidar.coordinator.db import now, row, tx

SCHEMA = """
CREATE TABLE IF NOT EXISTS model_contexts (
    worker_id INTEGER NOT NULL,          -- 0: an outside provider; below 0: this user's own custom provider (see provider_id)
    model TEXT NOT NULL,                 -- the name as the PC knows it; for a provider with its prefix
    tokens INTEGER NOT NULL,
    at REAL NOT NULL,
    PRIMARY KEY (worker_id, model)
);
"""
UNKNOWN_HERE, UNKNOWN_PROVIDER = 4096, 32_000     # until someone reported it: Ollama's usual size, and what about every provider offers
LOWEST, HIGHEST = 2048, 4_000_000                 # a report outside this is a mistake (or a joke by a volunteer's PC)


def init(conn) -> None:
    conn.executescript(SCHEMA)


def provider_id(model_id: str, user_id: int) -> int:
    """Everyone's "custom/..." is an address of their own, so what it reports says nothing about anybody else's."""
    return -user_id if model_id.startswith("custom/") else 0


def note(conn, worker_id: int, model: str, tokens) -> None:
    if not isinstance(tokens, int) or isinstance(tokens, bool) or not LOWEST <= tokens <= HIGHEST:
        return
    old = conn.execute("SELECT tokens FROM model_contexts WHERE worker_id = ? AND model = ?", (worker_id, model)).fetchone()
    if old and old["tokens"] == tokens:
        return
    with tx(conn):
        conn.execute("INSERT OR REPLACE INTO model_contexts VALUES (?,?,?,?)", (worker_id, model, tokens, now()))


def known(conn, user_id: int, model_id: str, private: bool) -> int | None:
    """The smallest size reported by a PC that could answer this next, or by the provider. None: nobody reported one yet."""
    r = providers.route(model_id)
    if r.kind == "provider":
        x = conn.execute("SELECT tokens FROM model_contexts WHERE worker_id = ? AND model = ?", (provider_id(model_id, user_id), model_id)).fetchone()
        return x["tokens"] if x else None
    from shanidar.coordinator import access
    may, sizes = access.may_use_volunteers(conn, user_id), []
    marks = ",".join("?" * len(scheduler.WORKING_STATES))
    for x in conn.execute(f"SELECT w.*, c.tokens FROM model_contexts c JOIN workers w ON w.id = c.worker_id "
                          f"WHERE c.model = ? AND w.state IN ({marks})", (r.model, *scheduler.WORKING_STATES)):
        w = row(x)
        own = w["owner_user_id"] == user_id
        if (own if r.kind == providers.LOCAL else (own or w["trusted"] or not private)) \
                and scheduler.has_model(w["caps"], r.model) and scheduler.open_to(w, w["caps"], user_id, may)[0]:
            sizes.append(w["tokens"])
    return min(sizes, default=None)


def assumed(model_id: str) -> int:
    return UNKNOWN_PROVIDER if providers.route(model_id).kind == "provider" else UNKNOWN_HERE


_TOO_LONG = re.compile(r"context[ _-]?(length|size|window)|too many tokens|(prompt|input|request|message)[^.]{0,40} too long|maximum.{0,20}tokens|n_ctx", re.I)
_SIZE = re.compile(r"(?:maximum context length is|context (?:size|length|window)(?: of)?[^0-9]{0,20}|n_ctx\W{0,4})\s*(\d[\d,]{3,8})", re.I)


def too_long(error: str) -> tuple[bool, int | None]:
    """Does this error say that the text didn't fit? And how much would have, if it says so."""
    if not _TOO_LONG.search(error or ""):
        return False, None
    m = _SIZE.search(error)
    size = int(m[1].replace(",", "")) if m else None
    return True, size if size and LOWEST <= size <= HIGHEST else None
