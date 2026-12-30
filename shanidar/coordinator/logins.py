"""Signing in: keys that end, passwords that can be changed and reset, and guessing that gets slow without locking the owner out.

Keys, table api_keys:
  browser   made by signing in on the web page. Ends when it isn't used for 90 days, on signing out, and when the password changes or is reset.
  program   made by signing in with a program (`shanidar login`, the desktop app, a worker that joins). Ends when its person ends it, or with a reset link.
  (none)    from before 30 December 2026, when nobody noted which it was. It gets its kind at its next use, from what a browser says about itself.
            Until then it doesn't end by itself. A new password ends it too: whoever changes a password wants strangers out.
The key an account was made with (users.api_key_hash, for the host data/admin.key) isn't a login: none of this ends it. Nor worker tokens.

A reset link is made by the host for one person who forgot the password: once, for 24 hours, kept only as a fingerprint, written down like a mark. Hosts
can't be reset this way, only on the server's own PC (`shanidar reset-password`).
"""
import secrets
import threading

from shanidar.coordinator import auth, names
from shanidar.coordinator.db import add_column, log_event, row, tx

BROWSER, PROGRAM = "browser", "program"
UNUSED_S, LINK_S = 90 * 86400, 24 * 3600
SCHEMA = """
CREATE TABLE IF NOT EXISTS password_resets (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    token_hash TEXT UNIQUE NOT NULL,
    made_by INTEGER REFERENCES users(id),
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    used_at REAL,
    ended_at REAL,                       -- replaced by a newer link, or the password was changed meanwhile
    seen INTEGER NOT NULL DEFAULT 0      -- the person said "that was me"
);
CREATE INDEX IF NOT EXISTS password_resets_user ON password_resets(user_id);
CREATE INDEX IF NOT EXISTS api_keys_user ON api_keys(user_id);
"""


def init(conn) -> None:
    conn.executescript(SCHEMA)
    for col, decl in (("kind", "TEXT"), ("last_used", "REAL")):
        add_column(conn, "api_keys", col, decl)
    for col in ("name_fold", "name_look"):
        add_column(conn, "users", col, "TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS users_name_fold ON users(name_fold)")
    conn.execute("CREATE INDEX IF NOT EXISTS users_name_look ON users(name_look)")
    note_names(conn)


def note_names(conn) -> None:
    """Accounts from before, or made by a part of the program that doesn't know these columns."""
    for u in conn.execute("SELECT id, name FROM users WHERE name_fold IS NULL").fetchall():
        conn.execute("UPDATE users SET name_fold = ?, name_look = ? WHERE id = ?", (names.fold(u["name"]), names.look(u["name"]), u["id"]))


# ---------- keys ----------
def kind_of(user_agent: str | None, said: str | None = None) -> str:
    """Every browser begins with "Mozilla/". A program may say so itself."""
    return said if said in (BROWSER, PROGRAM) else BROWSER if (user_agent or "").startswith("Mozilla/") else PROGRAM


def by_key(conn, key_hash: str, user_agent: str | None, t: float) -> dict | None:
    """The account a key belongs to, if it still counts."""
    k = conn.execute("SELECT * FROM api_keys WHERE key_hash = ?", (key_hash,)).fetchone()
    if k is None:
        return row(conn.execute("SELECT * FROM users WHERE api_key_hash = ?", (key_hash,)).fetchone())
    last = k["last_used"] or k["created_at"]
    if k["kind"] == BROWSER and t - last > UNUSED_S:
        conn.execute("DELETE FROM api_keys WHERE id = ?", (k["id"],))
        return None
    if k["kind"] is None or k["last_used"] is None or t - k["last_used"] > 3600:             # not a write for every request
        conn.execute("UPDATE api_keys SET last_used = ?, kind = COALESCE(kind, ?) WHERE id = ?", (t, kind_of(user_agent), k["id"]))
    return row(conn.execute("SELECT * FROM users WHERE id = ?", (k["user_id"],)).fetchone())


def end_browsers(conn, user_id: int, but: str | None = None) -> int:
    """All logins that are or may be a browser's. `but`: the key hash that stays."""
    return conn.execute("DELETE FROM api_keys WHERE user_id = ? AND kind IS NOT ? AND key_hash IS NOT ?", (user_id, PROGRAM, but)).rowcount


# ---------- passwords ----------
_NOBODY = auth.hash_password(secrets.token_hex(16))


def right_password(password: str, stored: str | None) -> bool:
    """Takes as long for an account that doesn't exist, or that has no password."""
    ok = auth.check_password(password, stored or _NOBODY)
    return ok and stored is not None


def set_password(conn, user_id: int, password: str, t: float, keep: str | None = None) -> int:
    """Inside a tx. Ends every browser login but `keep`, and links that are still open."""
    conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (auth.hash_password(password), user_id))
    conn.execute("UPDATE password_resets SET ended_at = ? WHERE user_id = ? AND used_at IS NULL AND ended_at IS NULL", (t, user_id))
    return end_browsers(conn, user_id, keep)


def make_link(conn, user: dict, host: dict, t: float) -> dict:
    token = "rs_" + secrets.token_urlsafe(32)
    with tx(conn):
        conn.execute("UPDATE password_resets SET ended_at = ? WHERE user_id = ? AND used_at IS NULL AND ended_at IS NULL", (t, user["id"]))
        conn.execute("INSERT INTO password_resets(user_id, token_hash, made_by, created_at, expires_at) VALUES (?,?,?,?,?)",
                     (user["id"], auth.hash_token(token), host["id"], t, t + LINK_S))
        log_event(conn, "reset_link", None, None, f"account {user['id']} ({user['name']}): a link to set a new password, by {host['name']}")
    return {"token": token, "expires_at": t + LINK_S}


_OPEN = "token_hash = ? AND used_at IS NULL AND ended_at IS NULL AND expires_at > ?"


def link_for(conn, token: str, t: float) -> dict | None:
    r = conn.execute(f"SELECT u.* FROM password_resets p JOIN users u ON u.id = p.user_id WHERE {_OPEN} AND u.is_admin = 0", (auth.hash_token(token), t)).fetchone()
    return row(r)


def use_link(conn, token: str, password: str, t: float) -> dict | None:
    """Sets the password. Of two at the same moment only one gets it: the UPDATE decides."""
    with tx(conn):
        u = link_for(conn, token, t)
        if u is None or conn.execute(f"UPDATE password_resets SET used_at = ? WHERE {_OPEN}", (t, auth.hash_token(token), t)).rowcount != 1:
            return None
        set_password(conn, u["id"], password, t)
        conn.execute("DELETE FROM api_keys WHERE user_id = ?", (u["id"],))       # programs as well: someone else may have signed one in
        log_event(conn, "password_reset", None, None, f"account {u['id']} ({u['name']}): a new password with the host's link")
        return u


def about(conn, user: dict) -> dict:
    """For GET /me. The times stay also after "that was me": whoever used the link sees the notice first."""
    used = conn.execute("SELECT used_at, seen FROM password_resets WHERE user_id = ? AND used_at IS NOT NULL ORDER BY used_at DESC", (user["id"],)).fetchall()
    return {"has_password": user["password_hash"] is not None, "password_resets": [r["used_at"] for r in used], "password_reset_unseen": any(not r["seen"] for r in used)}


# ---------- guessing ----------
class Guard:
    """Wrong passwords in the last minutes, in memory. Counted by name AND place together (few), by place (more), and by name alone (many): so a stranger
    who guesses at someone's name keeps out only themselves, and guessing from many places still gets slow. A place the account was signed in from before
    isn't stopped by what others do."""

    HERE, PLACE, NAME = (5, 60), (30, 300), (100, 3600)                      # (how many, in how many seconds)

    def __init__(self):
        self.wrong: dict[tuple, list[float]] = {}
        self.known: dict[tuple, float] = {}
        self.lock = threading.Lock()

    def _recent(self, key: tuple, within: float, t: float) -> int:
        left = [x for x in self.wrong.get(key, []) if t - x < within]
        if left:
            self.wrong[key] = left
        else:
            self.wrong.pop(key, None)
        return len(left)

    def wait(self, name: str, place: str, t: float) -> int:
        """Seconds until the next try, 0: now."""
        with self.lock:
            if self._recent(("here", name, place), self.HERE[1], t) >= self.HERE[0]:
                return self.HERE[1]
            if self._recent(("place", place), self.PLACE[1], t) >= self.PLACE[0]:
                return self.PLACE[1]
            if (name, place) not in self.known and self._recent(("name", name), self.NAME[1], t) >= self.NAME[0]:
                return 600
            return 0

    def failed(self, name: str, place: str, t: float) -> None:
        with self.lock:
            if len(self.wrong) > 50_000:                                     # someone tries endless names: forget what is oldest
                for key in sorted(self.wrong, key=lambda k: self.wrong[k][-1])[:25_000]:
                    del self.wrong[key]
            for key in (("here", name, place), ("place", place), ("name", name)):
                self.wrong.setdefault(key, []).append(t)

    def worked(self, name: str, place: str, t: float) -> None:
        with self.lock:
            self.wrong.pop(("here", name, place), None)
            if len(self.known) > 50_000:
                self.known.clear()
            self.known[name, place] = t


def place(request) -> str:
    """Where a request comes from. Behind a proxy on this PC (`tailscale serve`, a web server) every address is this PC's own, so then what the proxy adds
    counts: the last entry of X-Forwarded-For, which nobody outside can choose. From anywhere else that header is only a claim and is ignored."""
    host = request.client.host if request.client else "?"
    if host in ("127.0.0.1", "::1"):
        said = request.headers.get("x-forwarded-for", "").rpartition(",")[2].strip()
        return said[:64] or host
    return host
