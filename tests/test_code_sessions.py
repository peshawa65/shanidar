"""`shanidar code`: taking changes back, and sessions saved on this PC."""
import json
import os
import stat

import pytest

from shanidar.cli import code, code_sessions
from shanidar.cli.changes import CantUndo, Changes
from test_code_agent import done, scripted, tool_chunk, ui


@pytest.fixture(autouse=True)
def own_home(tmp_path, monkeypatch):
    monkeypatch.setenv("SHANIDAR_CODE_HOME", str(tmp_path / "saved"))
    return tmp_path / "saved"


@pytest.fixture
def proj(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "app.py").write_bytes(b"def add(a, b):\n    return a - b\n")
    return root


def edit(i, old, new, path="app.py"):
    return tool_chunk(i, "edit_file", {"path": path, "old_string": old, "new_string": new})


def write(i, path, content):
    return tool_chunk(i, "write_file", {"path": path, "content": content})


def session(proj, *replies, answers="y\n" * 20, **kw):
    sent = []
    s = code.Session(scripted(list(replies), sent), kw.pop("model", "local/x"), proj, ui(answers), **kw)
    s.sent = sent
    return s


# ---- undo ----------------------------------------------------------------------------------------------------------

def test_undo_one_change_or_the_whole_answer(proj):
    start = (proj / "app.py").read_bytes()
    s = session(proj, edit(1, "a - b", "a + b"), write(2, "docs/new/note.md", "hi"), edit(3, "def add", "def plus"), done(),
                edit(4, "plus", "total"), done(), done("I see."))
    s.send("first")
    s.send("second")
    s.undo(False)                                                                 # the only change of the second answer
    assert b"def plus" in (proj / "app.py").read_bytes()
    s.undo(False)
    assert (proj / "app.py").read_bytes() == start.replace(b"-", b"+") and (proj / "docs/new/note.md").exists()
    assert "2 more changes of that answer" in s.ui.out.getvalue()
    s.undo(True)                                                                  # the rest of the first one
    assert (proj / "app.py").read_bytes() == start and not (proj / "docs").exists()          # with the folders made for it
    s.undo(False)
    assert "nothing to take back" in s.ui.out.getvalue()
    s.send("go on")
    assert "I took back your last change" in s.messages[-2]["content"] and "I took back" not in s.ws.named        # the model hears it, once
    assert s.aside == ""


@pytest.mark.parametrize("whole", [False, True])
def test_undo_never_overwrites_what_someone_changed_since(proj, whole):
    s = session(proj, write(1, "other.py", "x = 1\n"), edit(2, "a - b", "a + b"), done())
    s.send("fix")
    (proj / "app.py").write_text("my own work\n")
    s.undo(whole)
    assert (proj / "app.py").read_text() == "my own work\n" and (proj / "other.py").exists()           # all of it or nothing
    assert "was changed since" in s.ui.out.getvalue() and len(s.ws.changes.done) == 2
    (proj / "app.py").unlink()
    s.undo(whole)
    assert not (proj / "app.py").exists()                                          # deleted by the user: that counts as a change as well


def test_undo_does_not_follow_a_link_that_took_the_files_place(proj, tmp_path):
    s = session(proj, edit(1, "a - b", "a + b"), done())
    s.send("fix")
    outside = tmp_path / "outside.py"
    outside.write_bytes((proj / "app.py").read_bytes())                            # even with the very same content
    (proj / "app.py").unlink()
    try:
        os.symlink(outside, proj / "app.py")
    except OSError:
        pytest.skip("this user can't make links")
    s.undo(False)
    assert "a + b" in outside.read_text() and "outside the project" in s.ui.out.getvalue()


def test_a_folder_with_something_else_in_it_stays(proj):
    s = session(proj, write(1, "docs/a.md", "x"), done())
    s.send("x")
    (proj / "docs/mine.md").write_text("mine")
    s.undo(False)
    assert [p.name for p in (proj / "docs").iterdir()] == ["mine.md"]


def test_a_change_made_while_the_question_was_open_is_not_lost(proj, monkeypatch):
    monkeypatch.setattr(code, "MAX_GO_ON", 0)                    # without the extra chance after a failed change
    s = session(proj, edit(1, "a - b", "a + b"), done())

    def ask(question):
        (proj / "app.py").write_text("saved in the editor meanwhile\n")
        return True
    s.ui.ask = ask
    s.send("fix")
    assert (proj / "app.py").read_text() == "saved in the editor meanwhile\n" and not s.ws.changes.done
    assert "changed by someone else just now" in s.messages[-2]["content"]


def test_diff_shows_the_session(proj):
    s = session(proj, edit(1, "a - b", "a * b"), edit(2, "a * b", "a + b"), write(3, "n.py", "new\n"), done())
    assert s.ws.changes.session_diff() == ""
    s.send("fix")
    d = s.ws.changes.session_diff()
    assert "-    return a - b" in d and "+    return a + b" in d and "a * b" not in d and "--- /dev/null\n+++ b/n.py" in d
    (proj / "app.py").write_text("mine\n")
    assert "(app.py: also changed by you or by a command)" in s.ws.changes.session_diff()
    (proj / "app.py").unlink()
    assert "+++ /dev/null" in s.ws.changes.session_diff()


# ---- files stay as they are ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("start", [b"a = 1\r\nb = 2\r\n", b"\xef\xbb\xbfa = 1\r\nb = 2\r\n", b"a = 1\nb = 2", b"a = 1\r\nx = 0\nb = 2\n"])
def test_line_ends_and_the_rest_of_the_file_stay(proj, start):
    """An edit used to turn every Windows line end of the file into a Unix one."""
    (proj / "win.py").write_bytes(start)
    s = session(proj, edit(1, "b = 2", "b = 3\nc = 4", "win.py"), done())
    s.send("x")
    end = b"\r\n" if start.count(b"\r\n") == start.count(b"\n") else b"\n"
    assert (proj / "win.py").read_bytes() == start.replace(b"b = 2", b"b = 3" + end + b"c = 4")
    s.undo(False)
    assert (proj / "win.py").read_bytes() == start


def test_a_file_that_is_not_utf8_is_not_damaged(proj):
    data = "na\xefve = 1\n".encode("latin-1")
    (proj / "old.py").write_bytes(data)
    s = session(proj, edit(1, "= 1", "= 2", "old.py"), tool_chunk(2, "read_file", {"path": "old.py"}), write(3, "old.py", "x"), done())
    s.send("x")
    assert (proj / "old.py").read_bytes() == data and sum("isn't UTF-8" in str(m["content"]) for m in s.messages) == 2


def test_a_file_the_model_has_not_read_is_not_overwritten(proj):
    """qwen2.5-coder wrote a new function over a whole file and lost the others in it (2026-12-26)."""
    s = session(proj, write(1, "app.py", "x"), tool_chunk(2, "read_file", {"path": "app.py"}), write(3, "app.py", "y"), write(4, "app.py", "z"), done())
    s.send("x")
    assert (proj / "app.py").read_text() == "z" and "you hadn't read it" in s.messages[3]["content"]
    assert s.ui.out.getvalue().count("apply this change") == 2


# ---- saved sessions ---------------------------------------------------------------------------------------------------

def test_a_session_goes_on_where_it_stopped(proj, own_home):
    s = session(proj, edit(1, "a - b", "a + b"), done("Fixed."), save=True)
    s.send("fix add")
    [f] = own_home.glob("*.json")
    if os.name != "nt":
        assert stat.S_IMODE(f.stat().st_mode) == 0o600
    sent = []
    u = ui("y\n")
    code.run(scripted([done("Yes.")], sent), None, "and now?", root=proj, ui=u, save=True, resume="last")
    msgs = sent[0]["messages"]
    assert sent[0]["model"] == "local/x" and [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert msgs[1]["content"] == "fix add" and "read a file again" in msgs[-1]["content"] and msgs[-1]["content"].endswith("and now?")
    assert "Continuing your session" in u.out.getvalue() and len(list(own_home.glob("*.json"))) == 1             # the same one, not a second
    again = code.Session(None, "local/x", proj, ui(), save=True, resume=code_sessions.all_sessions(proj)[0])
    again.undo(False)                                                              # also what the first part changed
    assert "a - b" in (proj / "app.py").read_text()


def test_nothing_is_saved_if_the_user_says_so_and_never_for_other_projects(proj, own_home, tmp_path):
    session(proj, done()).send("x")                                                # as a library: off unless asked for
    s = session(proj, save=True)
    s.save()
    assert not own_home.exists()                                                   # nothing asked yet: nothing to save
    session(proj, done(), save=True).send("private title")
    other = tmp_path / "other"
    other.mkdir()
    u = ui()
    code.run(scripted([done()], []), "local/x", "hi", root=other, ui=u, save=True, resume="last")
    assert "no saved session of this project" in u.out.getvalue() and "private title" not in u.out.getvalue()
    assert len(code_sessions.all_sessions()) == 2 and len(code_sessions.all_sessions(proj)) == 1


def test_choosing_and_deleting(proj, own_home, monkeypatch):
    for n, title in enumerate(["first", "second", "third"]):
        monkeypatch.setattr(code.time, "time", lambda n=n: 1000.0 + n)
        session(proj, done(), save=True).send(title)
    monkeypatch.undo()
    monkeypatch.setenv("SHANIDAR_CODE_HOME", str(own_home))
    u = ui("2\n")
    assert code.choose(proj, u, "?")["title"] == "second" and "third" in u.out.getvalue().splitlines()[0]
    assert code.choose(proj, ui("\n"), "?") is None and code.choose(proj, ui(), "3")["title"] == "first"
    for wrong in ("9", "0", "nope", "../../x"):
        with pytest.raises(SystemExit):
            code.choose(proj, ui(), wrong)
    code.list_or_forget("2", proj, ui())
    assert [s["title"] for s in code_sessions.all_sessions(proj)] == ["third", "first"]
    s = session(proj, done(), save=True)
    s.send("now")
    s.forget("1")                                                                  # the one that is open: then it isn't saved again either
    s.save()
    assert [x["title"] for x in code_sessions.all_sessions(proj)] == ["third", "first"]
    code.list_or_forget("all", proj, ui())
    assert list(own_home.iterdir()) == [] and not code_sessions.forget("../app")


def test_secrets_are_not_in_the_saved_session(proj, own_home):
    (proj / ".env").write_text('API_KEY="sk-12345-abcdef"\nDEBUG=1\n# a note\nDB_PASSWORD=hunter2hunter2\n')
    s = session(proj, tool_chunk(1, "read_file", {"path": ".env"}), tool_chunk(2, "run_command", {"command": "echo zz-from-env-zz & rem .env"}),
                write(3, "conf.py", "KEY = 'sk-12345-abcdef'\n"), edit(4, "hunter2hunter2", "better-password-9", ".env"),
                done("Your key is sk-12345-abcdef and the password hunter2hunter2."), save=True)
    s.send("look at my .env and explain it")
    assert "better-password-9" in (proj / ".env").read_text()
    [f] = own_home.glob("*.json")
    text = f.read_text(encoding="utf-8")
    import base64
    raw = text + "".join(base64.b64decode(c[k] or "").decode() for c in json.loads(text)["changes"] for k in ("before", "after"))
    for secret in ("sk-12345-abcdef", "hunter2hunter2", "zz-from-env-zz"):
        assert secret not in raw, secret
    assert code_sessions.LEFT_OUT in text and "look at my .env" in text
    assert s.ui.out.getvalue().count("without the content of the files that look like secrets") == 1      # said, and once
    assert "sk-12345-abcdef" in json.dumps(s.messages)                                                   # the running session has it
    s.undo(True)
    assert "hunter2hunter2" in (proj / ".env").read_text() and not (proj / "conf.py").exists()


def test_a_password_the_model_typed_into_a_secrets_file_is_not_saved_either(proj, own_home):
    s = session(proj, write(1, ".env", "TOKEN=brand-new-token-1\n"), done("I wrote brand-new-token-1."), save=True)
    s.send("make a .env with a token")
    assert (proj / ".env").exists() and "brand-new-token-1" not in next(own_home.glob("*.json")).read_text(encoding="utf-8")


def test_going_on_with_a_model_elsewhere_is_asked_first(proj):
    session(proj, done(), save=True).send("private question")
    u = ui("n\n")
    with pytest.raises(SystemExit, match="stays on this PC"):
        code.run(None, "openai/gpt", "x", root=proj, ui=u, save=True, resume="last")
    assert "So will this conversation so far" in u.out.getvalue()


def test_an_interrupted_step_can_go_on(proj):
    s = session(proj, tool_chunk(1, "read_file", {"path": "app.py"}), done("ok"), save=True)
    s.ws.call = lambda *a: (_ for _ in ()).throw(KeyboardInterrupt())
    s.send("look")
    assert s.messages[-1] == {"role": "tool", "tool_call_id": "call_1", "content": "interrupted by the user: not done"}
    del s.ws.call
    s.send("go on")
    assert s.messages[-1]["content"] == "ok"
    bad = [{"role": "user", "content": "x"}, {"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "b"}]}, {"role": "tool", "tool_call_id": "a", "content": "1"},
           {"role": "user", "content": "y"}]
    code.close_open_calls(bad)
    assert [m["role"] for m in bad] == ["user", "assistant", "tool", "tool", "user"] and bad[3]["tool_call_id"] == "b"


def test_a_failed_answer_does_not_make_two_messages_in_a_row(proj):
    import httpx

    def down(request):
        raise httpx.ConnectError("gateway is off")
    s = code.Session(httpx.Client(transport=httpx.MockTransport(down), base_url="http://c"), "local/x", proj, ui())
    s.send("one")
    s.send("two")
    assert [m["role"] for m in s.messages] == ["system", "user"] and s.messages[1]["content"] == "one\n\ntwo"


def test_damaged_or_foreign_files_are_ignored(proj, own_home):
    session(proj, done(), save=True).send("good")
    good = json.loads(next(own_home.glob("*.json")).read_text(encoding="utf-8"))
    for name, text in (("broken.json", "{"), ("list.json", "[]"), ("other.json", json.dumps({**good, "id": "not-its-name"})), ("half.json", json.dumps({"id": "half"}))):
        (own_home / name).write_text(text)
    assert [s["title"] for s in code_sessions.all_sessions(proj)] == ["good"]
    c = Changes(proj)
    c.load([{"turn": 1, "path": p, "before": None, "after": ""} for p in ("../x", "/etc/x", "C:/x", "a/../../x")])
    assert [x.path for x in c.done if ".." in x.path or x.path.startswith("/etc")] == [] and not [x for x in c.done if x.path == "../x"]


def test_commands_in_the_session(proj, own_home):
    u = ui("fix it\ny\n/diff\n/undo\n/diff\n/sessions\n/help\n/forget 7\n/clear\n/exit\n")
    s = code.Session(scripted([edit(1, "a - b", "a + b"), done("Done.")], []), "local/x", proj, u, save=True)
    s.repl()
    out = u.out.getvalue()
    assert "+    return a + b" in out and "app.py: as before" in out and "changed nothing in this session" in out
    assert "fix it  <- this one" in out and "/undo answer" in out and "no such session" in out and "conversation cleared" in out
    assert len(code_sessions.all_sessions(proj)) == 1


def test_cant_undo_twice(proj):
    c = Changes(proj)
    c.write(proj / "app.py", "app.py", (proj / "app.py").read_bytes(), b"new")
    c.undo()
    assert c.undo() == []
    with pytest.raises(CantUndo):
        c.write(proj / "app.py", "app.py", b"not what is there", b"x")
