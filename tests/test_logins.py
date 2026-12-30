"""Signing in, out, and getting back in: what a stranger, a former friend with an old key, and an impatient owner can and can't do."""
import json
import threading
import time
import types

import pytest
from fastapi.testclient import TestClient

from shanidar.coordinator import auth, logins, names
from shanidar.coordinator import app as app_mod
from shanidar.coordinator.app import create_app

BROWSER = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0) Firefox/140"}
OLD, NEW = "correct horse", "battery staple"
DAY = 86400


@pytest.fixture
def env(tmp_path, monkeypatch):
    app = create_app(tmp_path, sweep=False)
    clock = types.SimpleNamespace(t=time.time())
    for mod in (app_mod, auth):
        monkeypatch.setattr(mod, "now", lambda: clock.t)
    from shanidar.coordinator import pilot
    monkeypatch.setattr(pilot, "now", lambda: clock.t)
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}

        def signup(name, password=OLD, **h):
            r = c.post("/auth/signup", json={"name": name, "password": password}, headers={**BROWSER, **h})
            assert r.status_code == 200, r.text
            return r.json()

        def login(name, password=OLD, at=None, **body):
            return c.post("/auth/login", json={"name": name, "password": password, **body}, headers={**BROWSER, **({"X-Forwarded-For": at} if at else {})})

        def ok(key):
            return c.get("/me", headers={**BROWSER, "Authorization": f"Bearer {key}"}).status_code == 200

        def link(user_id):
            return c.post(f"/admin/users/{user_id}/reset-link", headers=admin)
        yield types.SimpleNamespace(c=c, app=app, conn=app.state.db.conn, admin=admin, signup=signup, login=login, ok=ok, link=link, clock=clock, dir=tmp_path)


def h(key):
    return {**BROWSER, "Authorization": f"Bearer {key}"}


@pytest.fixture(autouse=True)
def behind_a_proxy(monkeypatch):
    """TestClient has no address; as if everything came through a proxy on this PC."""
    real = logins.place
    monkeypatch.setattr(logins, "place", lambda r: real(types.SimpleNamespace(client=types.SimpleNamespace(host="127.0.0.1"), headers=r.headers)))


# ---- signing out -----------------------------------------------------------------------------------------------------------
def test_signing_out_ends_this_key_only(env):
    a, b = env.signup("alice")["api_key"], env.login("alice").json()["api_key"]
    assert env.c.post("/auth/logout", headers=h(a)).json() == {"ended": True}
    assert not env.ok(a) and env.ok(b)
    assert env.c.post("/auth/logout", headers=h(a)).status_code == 401
    assert env.c.post("/auth/logout", headers=env.admin).json() == {"ended": False} and env.c.get("/me", headers=env.admin).status_code == 200


def test_a_browser_that_is_not_used_ends_and_a_program_does_not(env):
    browser, program = env.signup("alice")["api_key"], env.login("alice", client="program", label="shanidar on laptop").json()["api_key"]
    env.clock.t += 80 * DAY
    assert env.ok(browser)                                                          # used: counted from now
    env.clock.t += 80 * DAY
    assert env.ok(browser)
    env.clock.t += 91 * DAY
    assert not env.ok(browser) and env.ok(program) and env.c.get("/me", headers=env.admin).status_code == 200
    [left] = env.c.get("/me/logins", headers=h(program)).json()
    assert left["kind"] == "program" and left["label"] == "shanidar on laptop" and left["this_one"] and "key_hash" not in left


@pytest.mark.parametrize("agent,kind", [("Mozilla/5.0 Chrome", "browser"), ("python-httpx/0.28", "program"), ("", "program")])
def test_keys_from_before_get_their_kind_when_they_are_used(env, agent, kind):
    u = env.signup("alice")
    env.conn.execute("UPDATE api_keys SET kind = NULL, last_used = NULL, created_at = ?", (env.clock.t - 400 * DAY,))
    r = env.c.get("/me", headers={"User-Agent": agent, "Authorization": f"Bearer {u['api_key']}"})
    assert r.status_code == 200                                                    # not ended silently, however old
    assert env.conn.execute("SELECT kind FROM api_keys").fetchone()["kind"] == kind
    env.clock.t += 100 * DAY
    assert env.ok(u["api_key"]) is (kind == "program")


def test_everywhere_means_every_browser(env):
    a, b = env.signup("alice")["api_key"], env.login("alice").json()["api_key"]
    program, other = env.login("alice", client="program").json()["api_key"], env.signup("bob")["api_key"]
    unknown = env.login("alice").json()["api_key"]
    env.conn.execute("UPDATE api_keys SET kind = NULL WHERE key_hash = ?", (auth.hash_token(unknown),))
    assert env.c.post("/me/sign-out-everywhere", headers=h(a)).json() == {"ended": 3}
    assert not any(map(env.ok, (a, b, unknown))) and env.ok(program) and env.ok(other)


def test_only_your_own_logins(env):
    a, b = env.signup("alice")["api_key"], env.signup("bob")["api_key"]
    [mine] = env.c.get("/me/logins", headers=h(a)).json()
    assert env.c.delete(f"/me/logins/{mine['id']}", headers=h(b)).status_code == 404 and env.ok(a)
    assert env.c.delete(f"/me/logins/{mine['id']}", headers=h(a)).status_code == 200 and not env.ok(a)


# ---- the password ----------------------------------------------------------------------------------------------------------
def test_changing_it_asks_for_the_old_one(env):
    a, b, program = env.signup("alice")["api_key"], env.login("alice").json()["api_key"], env.login("alice", client="program").json()["api_key"]
    for wrong in ({}, {"old_password": "nope nope"}, {"old_password": None}, {"old_password": ""}):
        r = env.c.post("/me/password", json={"password": NEW, **wrong}, headers=h(a))
        assert r.status_code == 403 and r.json()["detail"] == "wrong current password"
    assert env.login("alice").status_code == 200 and env.ok(b)
    assert env.c.post("/me/password", json={"password": "short", "old_password": OLD}, headers=h(a)).status_code == 422
    assert env.c.post("/me/password", json={"password": NEW, "old_password": OLD}, headers=h(a)).json()["ok"] is True
    assert env.ok(a) and not env.ok(b) and env.ok(program)
    assert env.login("alice").status_code == 401 and env.login("alice", NEW).status_code == 200


def test_the_first_password_needs_no_old_one(env):
    key = env.c.post("/users", json={"name": "Dana K"}, headers=env.admin).json()["api_key"]
    assert env.c.get("/me", headers=h(key)).json()["has_password"] is False
    assert env.c.post("/me/password", json={"password": NEW}, headers=h(key)).status_code == 200
    assert env.c.get("/me", headers=h(key)).json()["has_password"] is True and env.login("dana k", NEW).status_code == 200
    assert env.c.post("/me/password", json={"password": OLD}, headers=h(key)).status_code == 403


# ---- the link of the host --------------------------------------------------------------------------------------------------
def test_a_link_works_once_and_shows_it(env):
    u, program = env.signup("alice"), env.login("alice", client="program").json()["api_key"]
    r = env.link(u["id"]).json()
    assert r["expires_at"] == env.clock.t + DAY and env.ok(u["api_key"])            # nothing changes until it is used
    assert env.c.post("/auth/reset/check", json={"token": r["token"]}).json() == {"name": "alice"}
    assert env.c.post("/auth/reset/check", json={"token": r["token"]}).status_code == 200
    assert env.c.post("/auth/reset", json={"token": r["token"], "password": "short"}).status_code == 422
    got = env.c.post("/auth/reset", json={"token": r["token"], "password": NEW}, headers=BROWSER)
    assert got.status_code == 200 and got.json()["name"] == "alice" and env.ok(got.json()["api_key"])
    assert not env.ok(u["api_key"]) and not env.ok(program) and env.login("alice").status_code == 401 and env.login("alice", NEW).status_code == 200
    for path, body in (("/auth/reset", {"password": "another one"}), ("/auth/reset/check", {})):
        assert env.c.post(path, json={"token": r["token"], **body}).status_code == 404
    me = env.c.get("/me", headers=h(got.json()["api_key"])).json()
    assert me["password_resets"] == [env.clock.t] and me["password_reset_unseen"] is True
    env.c.post("/me/reset-seen", headers=h(got.json()["api_key"]))
    me = env.c.get("/me", headers=h(got.json()["api_key"])).json()
    assert me["password_resets"] == [env.clock.t] and me["password_reset_unseen"] is False      # the time stays
    said = json.dumps(env.c.get("/admin/marks/history", headers=env.admin).json())
    assert "reset_link" in said and "password_reset" in said and r["token"] not in said


def test_nothing_of_a_link_can_be_read_from_the_database(env):
    u = env.signup("alice")
    token = env.link(u["id"]).json()["token"]
    env.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert token.startswith("rs_") and len(token) > 40 and set(token) <= set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
    assert not any(token.encode() in f.read_bytes() for f in env.dir.rglob("*") if f.is_file())


@pytest.mark.parametrize("how", ["expired", "replaced", "password changed", "guessed", "became admin", "someone else's"])
def test_links_that_do_not_work(env, how):
    u, bob = env.signup("alice"), env.signup("bob")
    token = env.link(u["id"]).json()["token"]
    if how == "expired":
        env.clock.t += DAY + 1
    elif how == "replaced":
        second = env.link(u["id"]).json()["token"]
    elif how == "password changed":
        env.c.post("/me/password", json={"password": "my own idea", "old_password": OLD}, headers=h(u["api_key"]))
    elif how == "guessed":
        token = token[:-1] + ("A" if token[-1] != "A" else "B")
    elif how == "became admin":
        env.conn.execute("UPDATE users SET is_admin = 1 WHERE id = ?", (u["id"],))
    else:
        env.link(bob["id"])                                                         # a link for bob doesn't touch alice's
        assert env.c.post("/auth/reset", json={"token": token, "password": NEW}).json()["name"] == "alice" and env.login("bob").status_code == 200
        return
    r = env.c.post("/auth/reset", json={"token": token, "password": NEW})
    assert r.status_code == 404 and "alice" not in r.text and env.login("alice", NEW).status_code == 401
    if how == "replaced":
        assert env.c.post("/auth/reset", json={"token": second, "password": NEW}).status_code == 200


def test_only_a_host_makes_links_and_none_for_hosts(env):
    u, bob = env.signup("alice"), env.signup("bob")
    assert env.c.post(f"/admin/users/{u['id']}/reset-link", headers=h(bob["api_key"])).status_code == 403
    assert env.link(1).status_code == 403 and "server's own PC" in env.link(1).text and env.link(999).status_code == 404
    can = {x["name"]: x["can_reset"] for x in env.c.get("/admin/users", headers=env.admin).json()["users"]}
    assert can["alice"] is True and sum(v is False for v in can.values()) == 1


def test_two_at_the_same_moment(env):
    u = env.signup("alice")
    token, got, start = env.link(u["id"]).json()["token"], [], threading.Barrier(6)

    def go(i):
        start.wait()
        got.append((env.c.post("/auth/reset", json={"token": token, "password": f"password number {i}"}).status_code, i))
    ts = [threading.Thread(target=go, args=(i,)) for i in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    won = [i for code, i in got if code == 200]
    assert len(won) == 1 and env.login("alice", f"password number {won[0]}").status_code == 200


# ---- guessing --------------------------------------------------------------------------------------------------------------
def test_a_stranger_locks_out_only_themselves(env):
    env.signup("alice")
    for _ in range(5):
        assert env.login("alice", "wrong one", at="100.1.1.1").status_code == 401
    r = env.login("ALICE", OLD, at="100.1.1.1")
    assert r.status_code == 429 and r.headers["retry-after"] == "60"
    assert env.login("alice", at="100.2.2.2").status_code == 200                    # the real one, from another place
    env.clock.t += 61
    assert env.login("alice", at="100.1.1.1").status_code == 200


def test_one_place_cannot_try_many_names(env):
    codes = [env.login(f"name{i}", "wrong one", at="100.1.1.1").status_code for i in range(31)]
    assert codes == [401] * 30 + [429]


def test_guessing_from_many_places_gets_slow_but_not_for_the_owner(env):
    env.signup("alice")
    assert env.login("alice", at="100.9.9.9").status_code == 200
    env.app.state.login_guard.NAME = (12, 3600)
    codes = [env.login("alice", "wrong one", at=f"100.1.{i}.1").status_code for i in range(14)]
    assert codes == [401] * 12 + [429] * 2
    assert env.login("alice", at="100.9.9.9").status_code == 200


def test_nobody_can_block_the_links_of_others(env):
    u = env.signup("alice")
    token = env.link(u["id"]).json()["token"]
    codes = [env.c.post("/auth/reset/check", json={"token": f"guess-number-{i}"}, headers={"X-Forwarded-For": "100.1.1.1"}).status_code for i in range(7)]
    assert codes[-1] == 429
    assert env.c.post("/auth/reset", json={"token": token, "password": NEW}, headers={"X-Forwarded-For": "100.2.2.2"}).status_code == 200


def test_a_name_that_does_not_exist_looks_the_same(env, monkeypatch):
    env.signup("alice")
    env.c.post("/users", json={"name": "nopassword"}, headers=env.admin)
    checked, real = [], auth.check_password
    monkeypatch.setattr(auth, "check_password", lambda p, s: checked.append(s[:7]) or real(p, s))
    answers = {(r.status_code, r.text) for r in (env.login(n, "wrong one", at=f"100.3.{i}.1") for i, n in enumerate(("alice", "nobody", "nopassword", "\u202e???")))}
    assert len(answers) == 1 and checked == ["scrypt$"] * 4                         # the same work each time


def test_the_place_cannot_be_chosen_from_outside():
    def place(host, said=None):
        return logins_place(types.SimpleNamespace(client=types.SimpleNamespace(host=host), headers={"x-forwarded-for": said} if said else {}))
    assert place("100.5.5.5", "1.2.3.4") == "100.5.5.5"                              # only a claim
    assert place("127.0.0.1", "1.2.3.4, 100.7.7.7") == "100.7.7.7"                   # what the proxy on this PC added stands last
    assert place("127.0.0.1") == "127.0.0.1"


logins_place = logins.place


# ---- names -----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["کاوە", "شڤان", "李小龍", "田中さくら", "김철수", "नेहा", "Нина", "Ελένη", "José", "Bjørn", "a.b-c_1", "Li"])
def test_names_of_every_script(env, name):
    assert env.signup(name)["name"] == name and env.login(name).status_code == 200


@pytest.mark.parametrize("name", ["a", "a b", "x" * 33, "..", "x\u200dy", "ab\u202e", "😀😀", "e" + "\u0301" * 9, "аdmin", "Hину", " ", "a\nb", "<b>x"])
def test_names_that_are_refused(env, name):
    r = env.c.post("/auth/signup", json={"name": name, "password": OLD})
    assert r.status_code == 422, r.text


def test_nobody_can_look_like_someone_else(env):
    env.signup("Maria")
    for name in ("maria", "MARIA", "ＭＡＲＩＡ", "marіa".replace("і", "1"), "ma.ria", "Mаriа".translate({0x430: "á"})):
        assert env.c.post("/auth/signup", json={"name": name, "password": OLD}).status_code == 409, name
    env.signup("کاوه")
    assert env.c.post("/auth/signup", json={"name": "كاوە", "password": OLD}).status_code == 409
    assert env.login("ＭＡＲＩＡ").status_code == 200 and env.login("كاوه").status_code == 401           # typed another way: the same; only alike: not
    assert names.look("नेहा") != names.look("नाहा")                                   # vowels there are part of the word


def test_two_from_before_that_are_nearly_the_same(env):
    for i, name in enumerate(("Sam", "sam", "s.am", "two words", "аdmin")):              # the last with a Cyrillic letter: refused today
        env.conn.execute("INSERT INTO users(name, api_key_hash, created_at, password_hash) VALUES (?, ?, 1, ?)", (name, f"h{i}", auth.hash_password(f"password {i}")))
    logins.init(env.conn)
    for i, name in enumerate(("Sam", "sam", "s.am", "two words", "аdmin")):
        r = env.login(name, f"password {i}", at=f"100.4.{i}.1")
        assert r.status_code == 200 and r.json()["name"] == name


def test_a_link_works_in_spite_of_the_lock(env):
    u = env.signup("alice")
    env.app.state.login_guard.NAME = (3, 3600)
    for i in range(4):
        env.login("alice", "wrong one", at=f"100.1.{i}.1")
    assert env.login("alice", at="100.8.8.8").status_code == 429 and env.ok(u["api_key"])               # a new device waits, a signed-in one goes on
    token = env.link(u["id"]).json()["token"]
    assert env.c.post("/auth/reset", json={"token": token, "password": NEW}, headers={"X-Forwarded-For": "100.8.8.8"}).status_code == 200


def test_accounts_from_before_can_still_sign_in(env):
    env.conn.execute("INSERT INTO users(name, api_key_hash, created_at, password_hash) VALUES ('Old.Friend', 'x', 1, ?)", (auth.hash_password(OLD),))
    assert env.login("old.friend").status_code == 200
    assert env.c.post("/auth/signup", json={"name": "OldFriend", "password": OLD}).status_code == 409
