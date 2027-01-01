"""`shanidar login` and `logout`, and which key goes where.

A key is sent only to the address it belongs to: a stored login to the address it was made for, the host's data/admin.key to this PC itself or to the
address in SHANIDAR_URL. What someone gives with --key or SHANIDAR_API_KEY goes to --url, SHANIDAR_URL or this PC, never to the address of the login. httpx follows no redirects here, so no answer can send a key elsewhere.
"""
import ipaddress
import json
import os
import platform
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from shanidar import config, plain

# what the list of your logins says. Not the computer's name: the host could read it, and nobody asked for that
SYSTEM = {"Darwin": "macOS"}.get(platform.system(), platform.system())
LOCAL = {"localhost", "127.0.0.1", "::1"}


def _file() -> Path:
    from shanidar.cli import code_sessions
    return code_sessions.home().parent / "login.json"


def address(url: str) -> str | None:
    """https://host:port in one form, or None if it isn't a web address of a server."""
    try:
        u = urlsplit(url.strip() if "://" in url else "https://" + url.strip())
        host, port = (u.hostname or "").lower().rstrip("."), u.port
    except ValueError:
        return None
    if u.scheme not in ("http", "https") or not host or u.username or u.password or any(c.isspace() for c in host):
        return None
    host = f"[{host}]" if ":" in host else host
    return f"{u.scheme}://{host}:{port or (443 if u.scheme == 'https' else 80)}"


def this_pc(url: str) -> bool:
    return address(url) is not None and urlsplit(address(url)).hostname in LOCAL


def shown(addr: str) -> str:
    return addr.removesuffix(":443") if addr.startswith("https") else addr.removesuffix(":80")


def _sendable(key) -> bool:
    """A key that fits in a request. One that doesn't would stop every command later, logout too."""
    return isinstance(key, str) and bool(key) and key.isascii() and key.isprintable() and " " not in key


def stored() -> dict | None:
    try:
        d = json.loads(_file().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) and all(isinstance(d.get(k), str) and d[k] for k in ("url", "name", "key")) and _sendable(d["key"]) else None
    except (OSError, ValueError):
        return None


def where(given: str | None, own_key: bool = False) -> str:
    """The server a command talks to: --url, SHANIDAR_URL, the one signed in to, or this PC. `own_key`: --key was given."""
    login = None if own_key or os.environ.get("SHANIDAR_API_KEY") else stored()
    return given or os.environ.get("SHANIDAR_URL") or (shown(login["url"]) if login else config.SHANIDAR_URL)


def is_login(url: str, key: str) -> bool:
    login = stored()
    return login is not None and login["key"] == key and address(login["url"]) == address(url)


def sent_on(url: str) -> str:
    return f"{plain.exact(url)} sends you on to another address. Shanidar doesn't follow that, so your key and password stay safe. Use the address your browser shows."


def key_for(url: str, given: str | None = None) -> str | None:
    """The key for this address, or None."""
    if given or os.environ.get("SHANIDAR_API_KEY"):
        return given or os.environ["SHANIDAR_API_KEY"]
    login, here = stored(), address(url)
    if login and here and address(login["url"]) == here:
        return login["key"]
    p = config.DATA_DIR / "admin.key"
    own = os.environ.get("SHANIDAR_URL")
    if (this_pc(url) or (own and here and address(own) == here)) and p.exists():
        return p.read_text().strip()
    return None


def _secret(ui, label: str) -> str | None:
    look = getattr(ui, "look", None)
    if look:
        return look.secret(label)
    import getpass
    try:
        return getpass.getpass(f"{label}: ") or None
    except (EOFError, KeyboardInterrupt):
        return None


def _unprotected(addr: str) -> bool:
    """http to somewhere else, where others on the way could read the password. Inside Tailscale (100.64.0.0/10) everything is encrypted already."""
    u = urlsplit(addr)
    if u.scheme == "https" or u.hostname in LOCAL:
        return False
    try:
        return ipaddress.ip_address(u.hostname) not in ipaddress.ip_network("100.64.0.0/10")
    except (ValueError, TypeError):
        return not u.hostname.endswith(".ts.net")


def login(ui, url: str | None, name: str | None, post=httpx.post) -> bool:
    """For a person at a terminal."""
    if not (ui.inp.isatty() and ui.out.isatty()):
        ui.write("Signing in needs a terminal, because it asks for your password. In a script use --key or SHANIDAR_API_KEY.\n")
        return False
    url = url or (ui.readline("The group's address, as in your browser: ") or "").strip()
    addr = address(url) if url else None
    if not addr:
        ui.write("That isn't an address of a server. It looks like this: https://group.example\n" if url else "Not signed in.\n")
        return False
    if _unprotected(addr) and not ui.ask(f"{shown(addr)} isn't encrypted: others on the way could read your password. Go on?"):
        ui.write("Not signed in.\n")
        return False
    name = name or (ui.readline("Your name in the group: ") or "").strip()
    for left in (2, 1, 0):
        password = _secret(ui, "Password") if name else None
        if not password:
            ui.write("Not signed in.\n")
            return False
        try:
            r = post(f"{addr}/auth/login", json={"name": name, "password": password, "client": "program", "label": f"shanidar on {SYSTEM}"}, timeout=20)
        except (httpx.HTTPError, httpx.InvalidURL):
            ui.write(f"Not signed in: can't reach {shown(addr)}. Is the address right, and is the server on?\n")
            return False
        if r.is_redirect:
            ui.write(f"Not signed in: {sent_on(shown(addr))}\n")
            return False
        if r.status_code == 200 and _sendable(_json(r).get("api_key")):
            _keep(addr, str(_json(r).get("name") or name), _json(r)["api_key"])
            ui.write(f"Signed in to {shown(addr)} as {plain.exact(stored()['name'])}. Sign out with: shanidar logout\n")
            for v in ("SHANIDAR_URL", "SHANIDAR_API_KEY"):
                if os.environ.get(v):
                    ui.write(f"{v} is set in this window and counts more than this login. Remove it, or open a new window.\n")
            return True
        if r.status_code not in (401, 422):
            said = _json(r).get("detail")
            ui.write(f"Not signed in: {plain.exact(said)[:200] if isinstance(said, str) else f'{shown(addr)} answered {r.status_code}. Is it the address of a Shanidar group?'}\n")
            return False
        ui.write("Wrong name or password." + (" Try again.\n" if left else " If you forgot it, ask the person who runs the group for a reset link.\n"))
    return False


def _json(r) -> dict:
    try:
        d = r.json()
        return d if isinstance(d, dict) else {}
    except ValueError:
        return {}


def _keep(addr: str, name: str, key: str) -> None:
    from shanidar.worker.agent import write_private
    old = stored()
    _file().parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = _file().with_suffix(".tmp")
    write_private(tmp, json.dumps({"url": addr, "name": name, "key": key}, ensure_ascii=False))
    os.replace(tmp, _file())
    if old and old["key"] != key:
        _end(old)                                            # one login at a time: the one before isn't needed any more


def _end(login: dict) -> bool:
    try:
        return httpx.post(f"{login['url']}/auth/logout", headers={"Authorization": f"Bearer {login['key']}"}, timeout=10).status_code in (200, 401)
    except (httpx.HTTPError, httpx.InvalidURL):
        return False


def logout(ui) -> bool:
    old = stored()
    if old is None:
        _file().unlink(missing_ok=True)
        ui.write("You aren't signed in to a group on this PC.\n")
        return False
    ended = _end(old)
    _file().unlink(missing_ok=True)
    ui.write(f"Signed out of {shown(old['url'])}.\n" if ended else
             f"Signed out on this PC. {shown(old['url'])} couldn't be reached, so the key still counts there: end it on the web page under \"Your account\".\n")
    return True


def reset_password(ui, data: Path, name: str) -> bool:
    """On the server's own PC: whoever can write its data is the host already. The only way for a host who forgot the password."""
    from shanidar.coordinator import logins, names
    from shanidar.coordinator.db import Database, log_event, now, tx
    if not (data / "shanidar.db").is_file():
        ui.write(f"There is no Shanidar data in {data}. This works only on the server's own PC; with --data you can name the folder.\n")
        return False
    db = Database(data / "shanidar.db")
    try:
        conn = db.conn
        u = conn.execute("SELECT * FROM users WHERE name = ? OR name_fold = ? ORDER BY name = ? DESC, id LIMIT 1", (name, names.fold(name), name)).fetchone()
        if u is None:
            ui.write(f"There is no account named {plain.exact(name)[:64]}.\n")
            return False
        for _ in range(3):
            first = _secret(ui, f"New password for {plain.exact(u['name'])} (at least 8 characters)")
            if not first:
                ui.write("Nothing was changed.\n")
                return False
            if len(first) < 8:
                ui.write("That is too short.\n")
            elif _secret(ui, "The same again") != first:
                ui.write("The two weren't the same.\n")
            else:
                with tx(conn):
                    logins.set_password(conn, u["id"], first, now())
                    conn.execute("DELETE FROM api_keys WHERE user_id = ?", (u["id"],))
                    log_event(conn, "password_reset", None, None, f"account {u['id']} ({u['name']}): a new password on the server's own PC")
                ui.write(f"{plain.exact(u['name'])} has a new password and is signed out everywhere. PCs in the group and data/admin.key are as before.\n")
                return True
        ui.write("Nothing was changed.\n")
        return False
    finally:
        db.close()
