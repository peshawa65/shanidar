"""Chats the server promises not to keep. After an answer, however it ended, a marked word is nowhere in the data folder, nor in a backup, a copy or the log."""
import time
import zipfile

import pytest
from fastapi.testclient import TestClient
from test_saved_chats import M, ask, e, get, leaves, provider, u, waits_for  # noqa: F401

from shanidar import backup
from shanidar.coordinator import brief, chats
from shanidar.coordinator.app import create_app
from shanidar.coordinator.db import now

WORD, SAID = "Zimtstern", "Vanillekipferl"                       # in the question, in the answer


def new(e, kind="unsaved", who=None):
    r = e.c.post("/chats", json={"mode": kind, "share": True}, headers=who or e.dana)
    assert r.status_code == 200 and r.json()["mode"] == kind and r.json()["may_be_shared"] is False
    return r.json()["id"]


def where(folder, *words) -> list[str]:
    forms = [f for w in words for f in (w.encode(), w.encode("utf-16-le"))]
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file() and not p.name.endswith("-shm") and any(f in p.read_bytes() for f in forms))


def later(e, seconds=brief.WAIT_S + 1):
    """What the server does in this time, and its usual minute for the -wal."""
    st = e.c.app.state
    chats.sweep(e.db, e.st, st.streams, st)
    e.db.execute("UPDATE jobs SET finished_at = finished_at - ? WHERE finished_at IS NOT NULL", (seconds,))
    chats.sweep(e.db, e.st, st.streams, st)
    waits_for(st.db.empty_wal)                                   # the PCs of this test ask for work all the time


def asked(e, cid, n=1):
    """A job that runs, without a page that waits. Nobody answers it: the PCs are away."""
    user = dict(e.db.execute("SELECT * FROM users WHERE name = 'dana'").fetchone())
    from shanidar.coordinator import jobs
    chats.begin(e.db, e.st, {}, cid, None, [u(WORD)], e.c.app.state)
    token = jobs.on_created.set(lambda j: brief.attach(e.db, cid, j))
    try:
        return jobs.create_job(e.db, user, "chat", {"model": "gemma3:4b", "messages": [u(f"{WORD} " * 2000)]}, {"model": "gemma3:4b"}, "public")["id"]
    finally:
        jobs.on_created.reset(token)


def over(e, job, state="succeeded", error=None):
    e.st.save_result(job, {"message": {"role": "assistant", "content": f"{SAID} " * 2000}})
    e.st.append_log(job, f"about {WORD}")
    e.db.execute("INSERT INTO events(at, kind, job_id, detail) VALUES (?,?,?,?)", (now(), "worker_error", job, f"{WORD} {SAID}"))
    e.db.execute("UPDATE jobs SET state = ?, error = ?, finished_at = ? WHERE id = ?", (state, error, now(), job))


# ---- the promise -------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", brief.KINDS)
@pytest.mark.parametrize("how", ["done", "streamed", "own PC", "failed", "stopped", "page gone", "restart", "second check", "deleted", "another question", "fallback"])
def test_nothing_is_left(e, tmp_path, capfd, kind, how):
    cid, root = new(e, kind), e.st.root
    if how in ("done", "streamed", "own PC"):
        r = ask(e, cid, [u(f"{WORD} {SAID}")], model="local/gemma3:4b" if how == "own PC" else M, stream=how == "streamed")
        assert r.status_code == 200 and SAID in r.text and f'"chat": {{"id": "{cid}"}}' in r.text.replace('":"', '": "').replace('":{', '": {')
    else:
        e.leave()
        e.db.execute("UPDATE workers SET state = 'online', last_seen = ?", (now(),))
    if how in ("failed", "second check", "restart", "deleted"):
        job = asked(e, cid)
        assert where(root, WORD)
    if how == "failed":
        over(e, job, "failed", f"RuntimeError: {WORD}")
    elif how == "second check":
        over(e, job)
        copy = e.db.execute("INSERT INTO jobs(user_id, type, spec, max_attempts, created_at, queued_at, finished_at, state, verifies_job_id) SELECT 1, type, spec, 1, 1, 1, ?, 'succeeded', id FROM jobs WHERE id = ?",
                            (now(), job)).lastrowid
        e.st.save_result(copy, {"message": {"content": SAID}})
    elif how == "deleted":
        e.c.delete(f"/chats/{cid}", headers=e.dana)
    elif how in ("stopped", "page gone", "another question"):
        job = asked(e, cid)
        e.c.app.state.streams[job] = {"run": 1, "text": SAID}
        if how == "stopped":
            assert e.c.post(f"/chats/{cid}/stop", headers=e.dana).json() == {"stopped": True}
            assert get(e, cid).json()["messages"][0]["state"] == "stopped"
        elif how == "page gone":
            e.c.app.state.left[cid] = time.monotonic() - 1
        else:
            asked(e, cid)
            assert [r[0] for r in e.db.execute("SELECT state FROM jobs ORDER BY id")] == ["cancelled", "queued"]
            e.c.post(f"/chats/{cid}/stop", headers=e.dana)
    elif how == "fallback":
        r = ask(e, cid, [u(WORD)], fallback=["openai/gpt-4o-mini"], fallback_allow_less_private=True, fallback_wait_s=0.3)
        assert r.status_code == 200
    elif how == "restart":
        over(e, asked(e, new(e, kind)))                                                       # one had ended, the other (job) was still running
        brief.start(e.db, e.st)
        assert e.c.app.state.db.empty_wal() and where(root, WORD, SAID) == []                  # at once, not after the waiting time
    later(e)
    assert where(root, WORD, SAID) == [] and e.db.execute("SELECT COUNT(*) FROM chat_turns").fetchone()[0] == 0
    assert not [j for j in e.db.execute("SELECT 1 FROM jobs WHERE state NOT IN ('succeeded','failed','cancelled')")] and get(e, cid).json().get("messages", []) == []
    assert not [k for k in e.c.app.state.streams if k != (cid, 0)]
    said = capfd.readouterr()
    assert WORD not in said.out + said.err and SAID not in said.out + said.err


@pytest.mark.parametrize("when", ["waits", "runs", "ended"])
def test_a_backup_made_meanwhile(e, tmp_path_factory, when):
    tmp_path = tmp_path_factory.mktemp("elsewhere")
    e.leave()
    cid = new(e)
    job = asked(e, cid)
    kept = e.c.post("/chats", json={"mode": "saved"}, headers=e.dana).json()["id"]
    turn = chats.begin(e.db, e.st, {}, kept, "0", [u("KEPTWORD")])
    chats.attach(e.db, turn, None, "openai/x", "provider")
    chats.heard_all(e.db, turn, "answer", False)
    if when != "waits":
        e.db.execute("UPDATE jobs SET state = 'leased' WHERE id = ?", (job,))
        e.st.save_checkpoint(job, WORD.encode())
        e.st.append_log(job, WORD)
    if when == "ended":
        over(e, job, "failed", WORD)
    assert where(e.st.root, WORD)
    path = backup.create(e.st.root, tmp_path / "backups")["path"]
    with zipfile.ZipFile(path) as z:
        z.extractall(tmp_path / "x")
    assert where(tmp_path / "x", WORD, SAID) == [] and where(tmp_path / "x", "KEPTWORD") == ["shanidar.db"]
    assert where(e.st.root, WORD) and e.db.execute("SELECT state FROM jobs WHERE id = ?", (job,)).fetchone()[0] != "cancelled"           # the original goes on
    with TestClient(create_app(tmp_path / "x", sweep=False)) as c:                            # and after a restore nobody works on it
        conn = c.app.state.db.conn
        assert conn.execute("SELECT state FROM jobs WHERE id = ?", (job,)).fetchone()[0] == ("failed" if when == "ended" else "cancelled")
        assert conn.execute("SELECT COUNT(*) FROM chats WHERE kind != 'saved'").fetchone()[0] == 0 and conn.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0] == 2


@pytest.mark.parametrize("step", ["_clear_copies", "clear_job"])
def test_a_crash_while_it_is_taken_away(e, monkeypatch, step):
    e.leave()
    over(e, asked(e, new(e)))

    def crash(*a, **k):
        raise RuntimeError("no power")
    with monkeypatch.context() as m:
        m.setattr(*((chats, step) if step == "_clear_copies" else (e.st, step)), crash)
        with pytest.raises(RuntimeError):
            later(e)
    brief.start(e.db, e.st)                                                                    # the next start
    assert e.c.app.state.db.empty_wal() and where(e.st.root, WORD, SAID) == []


# ---- a page that comes back --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("comes_back", [True, False])
def test_the_connection_breaks(e, comes_back):
    e.leave()
    e.db.execute("UPDATE workers SET state = 'online', last_seen = ?", (now(),))
    cid, st = new(e), e.c.app.state
    leaves(e, cid, lambda: e.db.execute("SELECT 1 FROM chat_turns").fetchone(), {"model": M, "stream": True, "messages": [u(WORD)]})
    job = e.db.execute("SELECT id FROM jobs").fetchone()[0]
    chats.sweep(e.db, e.st, st.streams, st)
    assert e.db.execute("SELECT state FROM jobs").fetchone()[0] == "queued" and cid in st.left                       # it waits for the page
    st.left[cid] = time.monotonic() + 1
    if comes_back:
        c = get(e, cid).json()
        assert c["mode"] == "unsaved" and c["writing"] == {"job_id": job} and c["messages"][0]["state"] == "writing" and st.left[cid] > time.monotonic() + 20      # and so it goes on
        over(e, job)
        c = get(e, cid).json()
        assert c["writing"] is None and c["messages"][0]["text"].startswith(SAID) and c["messages"][0]["state"] == "done" and c["messages"][0]["model"] == M
    else:
        st.left[cid] = time.monotonic() - 1
        chats.sweep(e.db, e.st, st.streams, st)
        assert e.db.execute("SELECT state FROM jobs").fetchone()[0] == "cancelled" and st.left == {}
    later(e)
    assert where(e.st.root, WORD, SAID) == [] and get(e, cid).json()["messages"] == []


@pytest.mark.parametrize("comes_back", [True, False])
def test_the_connection_breaks_with_your_own_key(e, monkeypatch, comes_back):
    monkeypatch.setattr(brief, "WAIT_S", 1.5)
    s, cid, st = provider(e), new(e), e.c.app.state
    leaves(e, cid, lambda: (st.streams.get((cid, 0)) or {}).get("text") == "Half")
    assert where(e.st.root, "slow one", "Half") == []                                          # never on the disk at all
    if comes_back:
        for _ in range(8):                                                                     # longer than the waiting time
            m = get(e, cid).json()["messages"][0]
            assert m["state"] == "writing" and m["text"] == "Half" and m["where"]["route"] == "provider"
            time.sleep(0.3)
        s.go.set()
        waits_for(lambda: get(e, cid).json()["messages"][0]["state"] == "done")
        assert get(e, cid).json()["messages"][0]["text"] == "Half and hälf"
    else:
        waits_for(lambda: s.closed)                                                            # the provider isn't paid for more words
    waits_for(lambda: st.streams == {} and st.writers == {})
    assert where(e.st.root, "slow one", "Half") == [] and get(e, cid).json()["messages"] == []


def test_stop_with_your_own_key(e):
    s, cid = provider(e), new(e)
    leaves(e, cid, lambda: (e.c.app.state.streams.get((cid, 0)) or {}).get("text") == "Half")
    assert e.c.post(f"/chats/{cid}/stop", headers=e.dana).json() == {"stopped": True} and s.closed
    assert get(e, cid).json()["messages"][0]["state"] == "stopped"


def test_documents(e, monkeypatch):
    """The question, and the passages that were found for it, are in jobs of their own."""

    from shanidar.coordinator import jobs, knowledge
    e.leave()
    knowledge._ready_conn(e.db)
    user = dict(e.db.execute("SELECT * FROM users WHERE name = 'dana'").fetchone())
    ws = e.c.post("/files/workspaces", json={"name": "w"}, headers=e.dana).json()["id"]
    k = e.db.execute("INSERT INTO knowledge_collections(user_id, name, workspace_id, embed_model, state, created_at, updated_at) VALUES (?,?,?,?,?,?,?)", (user["id"], "k", ws, "e", "ready", 1, 1)).lastrowid
    e.db.execute("INSERT INTO knowledge_chunks(collection_id, file_id, ord, text, vec) VALUES (?,1,0,'t',?)", (k, b"\0" * 8))

    async def answer(*a):
        for kind, spec in (("embed", {"model": "m", "input": [WORD]}), ("chat", {"model": "m", "messages": [u(WORD)]})):
            over(e, jobs.create_job(e.db, user, kind, spec, {}, "private")["id"])
        return {"answer": SAID, "model": M}
    monkeypatch.setattr(knowledge, "ask", answer)
    cid = new(e)
    r = e.c.post(f"/knowledge/{k}/ask", json={"question": WORD}, headers={**e.dana, "X-Shanidar-Chat": cid})
    assert r.json()["chat"] == {"id": cid}
    later(e)
    assert where(e.st.root, WORD, SAID) == []
    assert e.c.post(f"/knowledge/{k}/ask", json={"question": WORD}, headers={**e.dana, "X-Shanidar-Chat": "gone"}).status_code == 404 and where(e.st.root, WORD) == []


# ---- it is in no list, and nobody else's ----------------------------------------------------------------------------------------------
def test_it_is_nowhere_to_be_seen(e):
    e.agree()
    cid = new(e, "browser")
    for known in (None, 0, 7):                                                                 # the page looks after its own chat
        r = ask(e, cid, [u("hi")], known)
        assert r.status_code == 200 and r.json()["shanidar"]["shared_for_training"] is False and r.json()["shanidar"]["chat"] == {"id": cid}
    assert e.marks() == 0 and e.c.get("/chats", headers=e.dana).json()["chats"] == [] and e.c.get("/training/chats", headers=e.dana).json() == []
    assert e.c.get("/history/saved-chats", headers=e.dana).json()["chats"] == [] and e.c.get("/chats/info", headers=e.dana).json()["chats"] == 0
    assert e.c.patch(f"/chats/{cid}", json={"title": "x"}, headers=e.dana).status_code == 409
    for who in (e.join("karwan"), e.admin):
        assert [r.status_code for r in (get(e, cid, who), e.c.post(f"/chats/{cid}/stop", headers=who), e.c.delete(f"/chats/{cid}", headers=who), ask(e, cid, [u("x")], who=who))] == [404] * 4
    assert e.c.delete("/chats?confirm=all", headers=e.dana).json()["deleted"] == 0 and get(e, cid).status_code == 200
    assert e.c.get("/chats/info", headers=e.dana).json()["jobs_without_chat"] == 0


def test_a_chat_we_do_not_know_any_more_is_refused(e):
    """Answered like a request without a chat, its text would stay."""
    cid = new(e)
    e.talk(cid, [], "hi")
    later(e)
    e.db.execute("UPDATE chats SET updated_at = updated_at - ?", (brief.ROW_S + 10,))
    keep = new(e)
    later(e)
    assert [r[0] for r in e.db.execute("SELECT id FROM chats")] == [keep]                      # rows don't pile up
    for gone in (cid, "never"):
        r = ask(e, gone, [u(WORD)])
        assert r.status_code == 404 and r.json()["error"]["type"] == "chat_gone"
    assert where(e.st.root, WORD) == []


def test_deleted_at_this_moment_makes_no_job(e, monkeypatch):
    cid, real = new(e), brief.attach

    def late(conn, c, j):
        conn.execute("DELETE FROM chats WHERE id = ?", (c,))
        real(conn, c, j)
    monkeypatch.setattr(brief, "attach", late)
    assert ask(e, cid, [u(WORD)]).status_code == 404 and where(e.st.root, WORD) == []


def test_on_ones_own_pc(e, monkeypatch):
    monkeypatch.setenv("SHANIDAR_PLACE", "this_pc")
    i = e.c.get("/chats/info", headers=e.dana).json()
    assert i["place"] == "this_pc" and i["modes"] == ["saved", "unsaved"]
    assert e.c.post("/chats", json={"mode": "browser"}, headers=e.dana).status_code == 422 and new(e, "unsaved")


def test_it_never_waits_for_ever(e):
    e.leave()
    job = asked(e, new(e))
    e.db.execute("UPDATE jobs SET queued_at = queued_at - 4000")
    later(e)
    assert e.db.execute("SELECT state FROM jobs WHERE id = ?", (job,)).fetchone()[0] == "cancelled" and where(e.st.root, WORD) == []


