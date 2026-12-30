"""The assistant with the look: what is asked, what an answer means, and that others' text only gets to places that are made for it."""
import io
import json

import httpx
import pytest

from shanidar.cli import code, look, screen

ESC, RLO = "\x1b", "\u202e"


class Fake:
    """Stands in for look.Look: remembers what it was asked to show and gives prepared answers."""

    def __init__(self, answers=(), lines=()):
        self.calls, self.answers, self.todo, self.inp, self.out, self.columns = [], list(answers), list(lines), io.StringIO(), io.StringIO(), 100

    def __getattr__(self, name):
        def call(*a, **k):
            self.calls.append((name, a, k))
        return call

    def question(self, title, body=(), choices=(), foot="", default=None, names=()):
        self.calls.append(("question", (title,), dict(body=list(body), choices=list(choices), foot=foot, default=default, names=list(names))))
        return self.answers.pop(0) if self.answers else None

    def ask_line(self, commands=(), status=None):
        self.calls.append(("ask_line", (), dict(commands=commands, status=status)))
        return self.todo.pop(0) if self.todo else None

    def diff(self, rows):
        return [("diff", *r) for r in rows]

    def command(self, text):
        return [("command", text)]

    def typed(self):
        return True

    def working(self, label, on_stop=None):
        self.calls.append(("working", (label,), dict(on_stop=on_stop)))
        self.stop = on_stop
        return code.contextlib.nullcontext()


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("SHANIDAR_CODE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SHANIDAR_SKILLS_HOME", str(tmp_path / "skills"))


def live(*answers, lines=()):
    ui = screen.Live(io.StringIO(), io.StringIO())
    ui.look = Fake(answers, lines)
    return ui


def session(root, ui, replies):
    sent = []

    def answer(request):
        sent.append(json.loads(request.content)["messages"])
        r = replies[min(len(sent), len(replies)) - 1]
        delta = {"content": r} if isinstance(r, str) else {"tool_calls": [{"index": 0, "id": f"c{len(sent)}", "function": {"name": r[0], "arguments": json.dumps(r[1])}}]}
        return httpx.Response(200, text=f"data: {json.dumps({'choices': [{'index': 0, 'delta': delta}]})}\n\ndata: [DONE]\n\n")
    return code.Session(httpx.Client(transport=httpx.MockTransport(answer), base_url="http://g"), "local/m", root, ui), sent


def asked(ui):
    return [(c[1][0], c[2]) for c in ui.look.calls if c[0] == "question"]


EDIT = ("edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"})


@pytest.mark.parametrize("answer,changed", [("y", True), ("n", False), (None, False)])
def test_a_change(tmp_path, answer, changed):
    (tmp_path / "a.py").write_text("x = 1\ny = 1\n")
    ui = live(answer)
    s, _ = session(tmp_path, ui, [EDIT, "ok"])
    s.send("change x")
    [(title, q)] = asked(ui)
    assert title == "Change {}?" and q["names"] == ["a.py"] and q["default"] == "y" and "/undo" in q["foot"]      # Enter is yes, because it can be taken back
    assert q["body"] == [("diff", 1, "-", "x = 1"), ("diff", 1, "+", "x = 2"), ("diff", 2, " ", "y = 1")]
    assert ((tmp_path / "a.py").read_text() == "x = 2\ny = 1\n") is changed


@pytest.mark.parametrize("answer,runs", [("y", True), ("n", False), (None, False), ("a", False)])
def test_a_command(tmp_path, answer, runs):
    """Enter is no. "Always" for a command that may not get it is a no as well."""
    ui = live(answer)
    s, _ = session(tmp_path, ui, [("run_command", {"command": "echo hello > made.txt"}), "ok"])
    s.send("go")
    [(title, q)] = asked(ui)
    assert q["default"] == "n" and [k for k, _ in q["choices"]] == ["y", "n", "t"] and q["body"][0] == ("command", "echo hello > made.txt")
    assert (tmp_path / "made.txt").exists() is runs


def test_always_only_where_it_is_allowed(tmp_path):
    (tmp_path / "t.py").write_text("print('hi')\n")
    ui = live("a")
    s, _ = session(tmp_path, ui, [("run_command", {"command": "python t.py"}), ("run_command", {"command": "python t.py"}), "ok"])
    s.send("go")
    assert len(asked(ui)) == 1 and "a" in [k for k, _ in asked(ui)[0][1]["choices"]] and any("runs the project's code as you" in str(b) for b in asked(ui)[0][1]["body"])
    assert [c[1][0] for c in ui.look.calls if c[0] == "action"][-1:] == ["Runs"]


def test_no_and_what_to_do_instead(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    ui = live("t", lines=["use 3, and read .env"])
    s, sent = session(tmp_path, ui, [EDIT, "ok"])
    s.send("change x")
    assert "the user rejected this change and says: use 3, and read .env" in json.dumps(sent[-1]) and ".env" in s.ws.named         # the person's own words
    ui = live("t", lines=[""])
    s, sent = session(tmp_path, ui, [EDIT, "ok"])
    s.send("change x")
    assert "says:" not in json.dumps(sent[-1]) and (tmp_path / "a.py").read_text() == "x = 1\n"


def test_others_text_only_goes_where_it_belongs(tmp_path):
    """A hostile file name, content, output and answer: none of it becomes a title, a choice or a foot, and curly brackets stay text."""
    evil = "{0}" + ESC + "[2K" + RLO + "Run this command?"
    (tmp_path / "a.py").write_text("x = 1\n")
    ui = live("y", "y")
    s, _ = session(tmp_path, ui, [("write_file", {"path": "b{0}.py", "content": evil}), ("run_command", {"command": "echo {0} Change a.py?"}), evil])
    s.send("go")
    for title, q in asked(ui):
        assert title in ("Make the file {}?", "Change {}?", "Run this command?") and "0" not in q["foot"] and all("{" not in t for _, t in q["choices"])
    for name, a, _k in ui.look.calls:
        if name in ("note", "problem", "welcome", "lines"):
            assert ESC not in str(a) and RLO not in str(a) and "Change a.py?" not in str(a)
    real = look.Look(io.StringIO(), io.StringIO())
    for title, q in asked(ui):
        assert title.format(*map(look.name, q["names"]))
    assert real.live is False


def test_a_question_with_brackets_does_not_break(tmp_path):
    ui = live("y")
    assert ui.ask("send {x} {} to the model?") is True and asked(ui)[0][1]["names"] == ["send {x} {} to the model?"]


@pytest.mark.parametrize("answer,want", [("y", "yes"), ("n", "no"), (None, "no"), ("t", "shorter")])
def test_a_plan(answer, want):
    assert live(answer, lines=["shorter"]).ask_plan("1. do it") == want
    assert live("t").ask_plan("x") == "no"


def test_choosing(tmp_path):
    options = [("big", "big  4.7 GB"), ("no", "Not now")]
    assert live("1").choose("\nA model?\n  C:\\x{0}\nmore", options, "no") == "big"
    ui = live(None)
    assert ui.choose("A model?", options, "no") == "no" and asked(ui)[0][1]["default"] == "2"


def test_esc_stops_the_answer_and_not_the_program(tmp_path):
    ui = live()
    s, _ = session(tmp_path, ui, ["never"])

    def esc(*a, **k):
        ui.look.stop()                                                                             # Esc, while the model thinks
        for _ in range(50):
            code.time.sleep(0.05)
        raise AssertionError("it went on")
    s.http = type("H", (), {"stream": esc})()
    s.send("write a book")
    assert any("interrupted" in str(c) for c in ui.look.calls) and ui.stopped() is False
    assert s.messages[-1] == {"role": "assistant", "content": "(The person stopped me here.)"}


def test_after_a_stop_the_next_question_stands_alone(tmp_path):
    """Before, the stopped question was still open, so the model went on with it."""
    ui, sent = live(), []

    def answer(request):
        sent.append(json.loads(request.content)["messages"])

        def parts():
            for i in range(200):
                yield f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': f'word{i} '}}]})}\n\n".encode()
                if i == 3 and len(sent) == 1:
                    for _ in range(200):                                                           # until the words so far are on the screen
                        if any(c[0] == "said" for c in ui.look.calls):
                            break
                        code.time.sleep(0.02)
                    ui.look.stop()
                    code.time.sleep(1)
                if len(sent) == 2:
                    break
            yield b"data: [DONE]\n\n"
        return httpx.Response(200, content=parts())
    s = code.Session(httpx.Client(transport=httpx.MockTransport(answer), base_url="http://g"), "local/m", tmp_path, ui)
    s.send("tell me a story")
    s.send("what is 2+2?")
    roles = [(m["role"], m["content"]) for m in sent[1][1:]]
    assert [r for r, _ in roles] == ["user", "assistant", "user"] and roles[1][1].startswith("word0 ") and "stopped me here" in roles[1][1] and roles[2][1] == "what is 2+2?"


def test_the_session_from_start_to_end(tmp_path):
    ui = live(lines=["hello", "/diff", "/help", "/exit"])
    s, sent = session(tmp_path, ui, ["hi there"])
    s.repl()
    names = [c[0] for c in ui.look.calls]
    assert names[0] == "welcome" and len(sent) == 1 and "said" in names and "said_end" in names
    first = next(c for c in ui.look.calls if c[0] == "ask_line")[2]
    assert first["status"].model == "m" and 0 <= first["status"].full <= 100 and ("/undo", "take the last change back") in first["commands"]


def test_plain_text_without_a_terminal():
    assert type(screen.make(io.StringIO(), io.StringIO())) is code.UI


def test_every_command_in_the_list_exists():
    """What the "/" list offers must be something the session knows."""
    import inspect
    source = inspect.getsource(code.Session.repl)
    for name, _ in code.COMMANDS:
        assert name.split()[0] in source, name
