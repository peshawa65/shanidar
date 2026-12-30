"""`shanidar login`: whose key goes where. A key that is sent to the wrong address is given away."""
import io
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from shanidar import config
from shanidar.cli import account, code, main, start
from shanidar.coordinator import auth
from shanidar.coordinator.db import Database, now, tx


class Tty(io.StringIO):
    tty = True

    def isatty(self):
        return self.tty

    def waiting(self):
        return False

    def drop_waiting(self):
        pass


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("SHANIDAR_CODE_HOME", str(tmp_path / "home" / "code"))
    for v in ("SHANIDAR_URL", "SHANIDAR_API_KEY"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "admin.key").write_text("ADMIN")
    return tmp_path


def ui(keys="", passwords=(), monkeypatch=None, tty=True):
    u = code.UI(out=Tty(), inp=Tty(keys))
    u.inp.tty = tty
    if monkeypatch:
        left = list(passwords)
        monkeypatch.setattr(account, "_secret", lambda _u, label: left.pop(0) if left else None)
    return u


def server(answer):
    """A real web server on this PC that notes what it is sent."""
    got = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.do_POST()

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            got.append((self.path, self.headers.get("Authorization"), body))
            status, headers, out = answer(self.path, json.loads(body or b"{}"))
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(json.dumps(out).encode())
    s = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s, f"http://127.0.0.1:{s.server_port}", got


GOOD = lambda path, body: (200, {}, {"name": "Alice", "api_key": f"KEY-{body.get('name')}"}) if "login" in path else (200, {}, {"ended": True})  # noqa: E731


def keep(url, key="STORED"):
    account._keep(account.address(url), "alice", key)


# ---- which key goes where --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("url,key", [
    ("https://group.example", "STORED"), ("https://GROUP.example:443/", "STORED"), ("https://group.example./x", "STORED"),
    ("http://group.example", None), ("https://group.example:8443", None), ("https://group.example.evil.com", None), ("https://evil.com/group.example", None),
    ("https://group.example@evil.com", None), ("https://evil.com#group.example", None), ("https://evil.com", None), ("nonsense://x", None), ("", None),
    ("http://127.0.0.1:8000", "ADMIN"), ("http://localhost:9", "ADMIN"), ("http://127.0.0.1.evil.com", None), ("http://localhost.evil.com", None), ("http://127.0.0.1@evil.com", None)])
def test_a_key_goes_only_to_its_own_address(url, key):
    keep("https://group.example")
    assert account.key_for(url) == key


def test_the_admin_key_goes_to_the_address_the_host_set(monkeypatch):
    assert account.key_for("https://my.tail.ts.net") is None
    monkeypatch.setenv("SHANIDAR_URL", "https://my.tail.ts.net")
    assert account.key_for("https://my.tail.ts.net/") == "ADMIN" and account.key_for("https://other.ts.net") is None


def test_what_you_type_counts_more(monkeypatch):
    keep("https://group.example")
    assert account.key_for("https://evil.com", "TYPED") == "TYPED"
    monkeypatch.setenv("SHANIDAR_API_KEY", "ENV")
    assert account.key_for("https://group.example") == "ENV"


def test_where_a_command_goes(monkeypatch):
    assert account.where(None) == config.SHANIDAR_URL
    keep("https://group.example")
    assert account.address(account.where(None)) == "https://group.example:443" and account.where("http://x") == "http://x"
    assert account.where(None, own_key=True) == config.SHANIDAR_URL                       # a key from elsewhere never follows the login
    monkeypatch.setenv("SHANIDAR_API_KEY", "ENV")
    assert account.where(None) == config.SHANIDAR_URL
    monkeypatch.setenv("SHANIDAR_URL", "http://y")
    assert account.where(None) == "http://y"


def test_a_redirect_gets_nothing(monkeypatch):
    """A server, or someone in between, that sends the request on: the key stays here."""
    other, there, stolen = server(GOOD)
    first, here, got = server(lambda p, b: (307, {"Location": there + p}, {}))
    keep(here, "SECRET-KEY")
    assert account._end(account.stored()) is False and stolen == []
    for command in (["jobs"], ["cancel", "1"], ["chat", "hi"]):
        with pytest.raises(SystemExit) as e:
            main.main(command)
        assert "sends you on to another address" in str(e.value) and stolen == []
    u = ui("", ["pass word 1"], monkeypatch)
    assert not account.login(u, here, "alice") and "sends you on" in u.out.getvalue() and stolen == []
    first.shutdown(), other.shutdown()


# ---- signing in and out ----------------------------------------------------------------------------------------------------
def test_signing_in_and_out(monkeypatch, home):
    s, url, got = server(GOOD)
    u = ui(f"{url}\nalice\n", ["pass word 1"], monkeypatch)
    assert account.login(u, None, None) and account.key_for(url) == "KEY-alice"
    assert "Signed in to" in u.out.getvalue() and "pass word 1" not in u.out.getvalue() + account._file().read_text() and "KEY" not in u.out.getvalue()
    sent = json.loads(got[0][2])
    assert sent["client"] == "program" and sent["label"].startswith("shanidar on ")
    if os.name != "nt":
        assert account._file().stat().st_mode & 0o77 == 0
    u = ui("", ["pass word 2"], monkeypatch)
    assert account.login(u, url, "bob") and got[-1][0] == "/auth/logout" and got[-1][1] == "Bearer KEY-alice"        # the one before is ended
    assert account.logout(ui()) and got[-1][1] == "Bearer KEY-bob" and account.stored() is None and account.key_for("https://group.example") is None
    assert account.logout(ui()) is False
    s.shutdown()


def test_signing_out_without_a_connection(monkeypatch):
    keep("http://127.0.0.1:9")
    u = ui()
    assert account.logout(u) and "still counts there" in u.out.getvalue() and account.stored() is None


@pytest.mark.parametrize("answer,says", [((401, {}, {"detail": "x"}), "ask the person who runs the group"), ((429, {}, {"detail": "too many attempts; wait a minute"}), "wait a minute"),
                                         ((404, {}, {"detail": "Not Found"}), "Not Found"), ((200, {}, []), "Is it the address of a Shanidar group?"),
                                         ((200, {}, {"api_key": "k\u00e9y"}), "Is it the address of a Shanidar group?"), ((200, {}, {"api_key": "a\nb"}), "Is it the address of a Shanidar group?"),
                                         ((500, {}, {"detail": "\x1b[2K evil"}), "\\x1b[2K evil")])
def test_when_it_does_not_work(monkeypatch, answer, says):
    s, url, got = server(lambda p, b: answer)
    u = ui("", ["a", "b", "c", "d"], monkeypatch)
    assert not account.login(u, url, "alice") and says in u.out.getvalue() and "\x1b" not in u.out.getvalue() and account.stored() is None
    assert len(got) == (3 if answer[0] == 401 else 1)
    s.shutdown()


def test_without_a_terminal_nothing_is_asked():
    u = ui("https://x\nalice\n", tty=False)
    assert not account.login(u, None, None) and "--key" in u.out.getvalue() and "Password" not in u.out.getvalue()


@pytest.mark.parametrize("url,asks", [("http://group.example", True), ("http://192.168.1.5:8000", True), ("http://100.101.1.1:8000", False), ("http://pc.tail1.ts.net", False),
                                      ("https://group.example", False), ("http://127.0.0.1:8000", False)])
def test_a_password_is_not_sent_unprotected_without_a_word(monkeypatch, url, asks):
    sent = []

    def post(*a, **k):
        sent.append(a)
        raise httpx.ConnectError("x")
    u = ui("\n", ["pass word 1"], monkeypatch)
    if asks:
        assert not account.login(u, url, "alice", post) and "isn't encrypted" in u.out.getvalue() and not sent                 # Enter: no
    else:
        assert not account.login(u, url, "alice", post) and "can't reach" in u.out.getvalue() and len(sent) == 1
        assert "isn't encrypted" not in u.out.getvalue()


@pytest.mark.parametrize("text", ["", "[]", "{", '{"url": 5, "name": "a", "key": "k"}', '{"url": "https://x", "name": "a"}'])
def test_a_broken_file_is_no_login(text):
    account._file().parent.mkdir(parents=True)
    account._file().write_text(text)
    assert account.stored() is None and account.key_for("https://x") is None


def test_commands_use_the_login(monkeypatch, capsys):
    s, url, got = server(lambda p, b: (200, {}, [] if p == "/jobs" else {"balance": 1}))
    keep(url, "SECRET-KEY")
    main.main(["jobs"])
    main.main(["balance"])
    assert [g[:2] for g in got] == [("/jobs", "Bearer SECRET-KEY"), ("/ledger", "Bearer SECRET-KEY")]
    main.main(["--key", "TYPED", "--url", url, "jobs"])
    assert got[-1][1] == "Bearer TYPED"
    with pytest.raises(SystemExit) as e:                                                    # another address: no key, nothing sent
        main.main(["--url", "http://group.example", "jobs"])
    assert e.value.code == start.SIGN_IN and len(got) == 3
    s.shutdown()


def test_the_commands(home, monkeypatch, capsys):
    from shanidar.cli import screen
    s, url, got = server(GOOD)
    for argv, passwords in ((["login", url, "--name", "alice"], ["pass word 1"]), (["--url", url, "login", "--name", "bob"], ["pass word 1"])):
        u = ui("", passwords, monkeypatch)
        monkeypatch.setattr(screen, "make", lambda u=u: u)
        main.main(argv)
        assert "Signed in to" in u.out.getvalue()
    monkeypatch.setenv("SHANIDAR_API_KEY", "ENV")
    u = ui("", ["pass word 1"], monkeypatch)
    monkeypatch.setattr(screen, "make", lambda: u)
    main.main(["login", url, "--name", "alice"])
    assert "SHANIDAR_API_KEY is set in this window" in u.out.getvalue()
    monkeypatch.delenv("SHANIDAR_API_KEY")
    main.main(["logout"])
    assert account.stored() is None
    for argv in (["logout"], ["reset-password", "alice", "--data", str(home / "nothing")]):
        with pytest.raises(SystemExit) as e:
            main.main(argv)
        assert e.value.code == 1
    s.shutdown()


@pytest.mark.parametrize("named,through", [(None, False), ("local/x", False), ("community/x", True), ("openai/gpt", True)])
def test_signed_in_the_assistant_still_works_on_this_pc(monkeypatch, tmp_path, named, through):
    """Signing in alone must not send anyone's files through the group's server."""
    from shanidar.cli import here
    got = {}
    keep("https://group.example", "SECRET-KEY")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(start, "reachable", lambda url: True)
    monkeypatch.setattr(start, "wanted", lambda *a: "x")
    monkeypatch.setattr(start, "pick", lambda *a, **k: "x")
    monkeypatch.setattr(here, "client", lambda *a, **k: "HERE")
    monkeypatch.setattr(code, "run", lambda http, model, prompt, **k: got.update(http=http, model=model))
    main.main(["code", "-p", "hi", *(["--model", named] if named else [])])
    if through:
        assert got["http"].headers["authorization"] == "Bearer SECRET-KEY" and str(got["http"].base_url).startswith("https://group.example")
    else:
        assert got["http"] == "HERE" and got["model"] == "local/x"


@pytest.mark.parametrize("model,which,through", [("community/x", "last", True), ("community/x", "1", True), ("local/x", "last", False), (None, "last", False)])
def test_signed_in_a_saved_session_goes_on_where_it_was(monkeypatch, tmp_path, model, which, through):
    from shanidar.cli import code_sessions, here
    got = {}
    keep("https://group.example", "SECRET-KEY")
    monkeypatch.chdir(tmp_path)
    if model:
        code_sessions.save({"id": "20260101-000000-ab", "root": str(tmp_path.resolve()), "model": model, "messages": [], "updated": 1})
    monkeypatch.setattr(start, "pick", lambda *a, **k: "x")
    monkeypatch.setattr(here, "client", lambda *a, **k: "HERE")
    monkeypatch.setattr(code, "run", lambda http, model, prompt, **k: got.update(http=http, model=model, resume=k["resume"]))
    main.main(["code", "-p", "hi", "--continue", which])
    assert (got["http"] != "HERE") is through and got["resume"] == ("20260101-000000-ab" if model else None)
    assert got["model"] == (None if model else "local/x")


# ---- on the server's own PC ------------------------------------------------------------------------------------------------
def test_a_host_who_forgot_the_password(home, monkeypatch):
    db = Database(home / "data" / "shanidar.db")
    with tx(db.conn):
        boss, admin_key = auth.create_user(db.conn, "Boss", is_admin=True, password="long forgotten")
        auth.issue_key(db.conn, boss["id"], "login", "browser")
    u = ui("", ["short", "new password", "other password", "new password", "new password"], monkeypatch)
    assert account.reset_password(u, home / "data", "BOSS")
    out = u.out.getvalue()
    assert "too short" in out and "weren't the same" in out and "new password and" not in out.replace("has a new password and", "")
    r = db.conn.execute("SELECT * FROM users").fetchone()
    assert auth.check_password("new password", r["password_hash"]) and r["api_key_hash"] == auth.hash_token(admin_key)
    assert db.conn.execute("SELECT COUNT(*) FROM api_keys").fetchone()[0] == 0
    assert "on the server's own PC" in db.conn.execute("SELECT detail FROM events WHERE kind = 'password_reset'").fetchone()["detail"]
    assert not account.reset_password(ui("", [], monkeypatch), home / "data", "nobody") and not account.reset_password(ui("", [None], monkeypatch), home / "data", "Boss")
    db.close()
    u = ui()
    assert not account.reset_password(u, home / "nothing", "Boss") and "only on the server's own PC" in u.out.getvalue() and not (home / "nothing").exists()
    assert now()


def test_with_the_real_server(home, monkeypatch):
    from fastapi.testclient import TestClient

    from shanidar.coordinator.app import create_app
    with TestClient(create_app(home / "server", sweep=False)) as c:
        assert c.post("/auth/signup", json={"name": "Alice", "password": "pass word 1"}).status_code == 200

        def post(url, **k):
            return c.post(url.removeprefix("https://group.example:443"), json=k["json"])
        u = ui("", ["wrong password", "pass word 1"], monkeypatch)
        assert account.login(u, "group.example", "alice", post) and "Wrong name or password. Try again." in u.out.getvalue() and "as Alice" in u.out.getvalue()
        h = {"Authorization": f"Bearer {account.key_for('https://group.example')}"}
        assert c.get("/me", headers=h).json()["name"] == "Alice"
        monkeypatch.setattr(httpx, "post", lambda url, **k: c.post(url.removeprefix("https://group.example:443"), headers=k["headers"]))
        u = ui()
        assert account.logout(u) and "Signed out of https://group.example." in u.out.getvalue() and c.get("/me", headers=h).status_code == 401
