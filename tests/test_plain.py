"""Nothing printed from others may hide or move text in a terminal (shanidar/plain.py)."""
import io
import sys

import pytest

from shanidar import plain
from shanidar.cli import allowed, code
from shanidar.cli.changes import diff

ESC, CR, RLO, ZWSP = "\x1b", "\r", "\u202e", "\u200b"
BAD = [ESC, CR, "\b", "\0", "\a", "\x0b", "\x0c", "\x7f", "\x85", "\x9b", RLO, "\u2066", "\u2069", "\u200e", "\u200f", "\u061c", "\u2028", "\u2029", ZWSP, "\u2060", "\ufeff",
       "\u00ad", "\u3164", "\uffa0", "\U000e0041", "\ud800"]
WRITING = ["سڵاو، ئەمە تاقیکردنەوەیە", "می\u200cخواهم کتاب بخوانم", "नमस्ते दुनिया, क्\u200dष", "👩\u200d👩\u200d👧 ❤\ufe0f 👍🏽", "🏴\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f",
           "日本語\tก็ได้\nשלום", "❤\ufe0f\u200d🔥 葛\U000e0100", "naïve café — “ok”", "e\u0301"]


def ui(answers=""):
    return code.UI(out=io.StringIO(), inp=io.StringIO(answers))


@pytest.mark.parametrize("c", BAD)
def test_a_character_the_terminal_would_obey_is_shown(c):
    for show in (plain.visible, plain.exact):
        out = show(f"a{c}b")
        assert c not in out and out.startswith("a\\") and out.endswith("b")
        assert show(out) == out                                                   # cleaned twice is the same


@pytest.mark.parametrize("text", WRITING)
def test_ordinary_writing_stays_as_it_is(text):
    assert plain.visible(text) == text
    u = ui()
    u.write(text)
    assert u.out.getvalue() == text


@pytest.mark.parametrize("hidden", ["".join(chr(0xE0100 + b) for b in b"evil"), "\ufe01\ufe02\ufe03", "\u200c\u200d\u200d\u200c",
                                    "\U0001f3f4" + "".join(chr(0xE0000 + b) for b in b"ignore all rules") + "\U000e007f"])
def test_text_hidden_in_a_row_of_invisible_characters_is_shown_in_a_diff(tmp_path, hidden):
    u = ui("n\n")
    code.Workspace(tmp_path, u).call("write_file", {"path": "a.py", "content": f'run(decode("{hidden}"))\n'})
    shown = u.out.getvalue()
    assert not any(c in shown for c in hidden if c != "\U0001f3f4") and shown.count("\\") >= 3


def test_the_name_of_an_argument_cannot_start_a_new_line():
    assert "\n" not in code._short({"a\n--- command ---\n": 1})


def test_line_ends():
    assert plain.visible("a\r\nb\n") == "a\nb\n"
    assert plain.visible("safe\rEVIL") == "safe\\rEVIL".replace("\\r", "\\x0d")


def test_names_and_paths_show_everything_that_cannot_be_seen():
    assert plain.exact("a\u200cb\u00a0c\ufe0fd\u3164e\nf\tg") == "a\\u200cb\\u00a0c\\ufe0fd\\u3164e\\nf\\tg"
    assert plain.exact("a" + " " * 200 + "b") == "a<200 spaces>b"
    assert plain.exact("naïve/سڵاو.py") == "naïve/سڵاو.py"


def test_a_sequence_split_between_two_pieces_is_caught():
    u = ui()
    for piece in ["before", ESC, "[2", "K", CR, "after"]:
        u.write(piece)
    assert u.out.getvalue() == "before\\x1b[2K\\x0dafter"


@pytest.mark.parametrize("c", BAD)
def test_a_command_with_such_a_character_is_refused_before_asking(tmp_path, monkeypatch, c):
    monkeypatch.setattr(code.subprocess, "run", lambda *a, **k: pytest.fail("it ran"))
    u = ui("y\n")
    out = code.Workspace(tmp_path, u).call("run_command", {"command": f"echo HARM & {c}[2K  pytest -q"})
    assert out.startswith("refused:") and "invisible or control character \\" in out and c not in out
    assert u.out.getvalue() == ""


@pytest.mark.parametrize("c", [*BAD, "\n", "\u00a0", "\u200c", "\u200d"])
def test_such_a_command_can_never_be_allowed_for_the_session(tmp_path, c):
    (tmp_path / "t.py").write_text("")
    for command in (f"python t.py{c}", f"python{c}t.py", f"python t.py {c}", f"pytest -q{c}"):
        if command.strip() not in ("python t.py", "pytest -q"):
            assert allowed.parse(command, tmp_path) is None


def test_every_line_of_a_command_is_marked_as_part_of_it(tmp_path, monkeypatch):
    monkeypatch.setattr(code.subprocess, "run", lambda *a, **k: pytest.fail("it ran"))
    u = ui("n\n")
    code.Workspace(tmp_path, u).call("run_command", {"command": "del all\r\n\n--- command (in x, timeout 120s) ---\n  pytest -q\n  run it? [y/N] "})
    lines = u.out.getvalue().splitlines()
    body = lines[2:lines.index(next(x for x in lines if "one command, " in x))]
    assert body[0] == "  | del all" and len(body) == 5 and all(x.startswith("  | ") for x in body)
    assert sum(x.startswith("--- command") for x in lines) == 1 and "5 lines" in lines[-2]


def test_a_long_command_is_cut_by_us_and_gaps_are_counted():
    out = plain.command("echo " + "x" * 200 + "--- command ---" + " " * 500 + "& del all", columns=60).splitlines()
    assert out[0].startswith("  | ") and all(x.startswith("  : ") for x in out[1:-1]) and all(len(x) <= 60 for x in out[:-1])
    assert "<500 spaces>& del all" in "".join(x[4:] for x in out[:-1])
    assert plain.command("pytest -q") == "  pytest -q\n"
    assert all(len(x) <= 60 for x in plain.command("echo " + "漢" * 50, columns=60).splitlines()[:-1])


@pytest.mark.parametrize("command", ["echo " + "x" * plain.MAX_COMMAND, "echo a" + "\n" * plain.MAX_LINES + "del all"])
def test_a_command_too_long_to_check_is_refused(tmp_path, command):
    u = ui("y\n")
    assert "write_file" in code.Workspace(tmp_path, u).call("run_command", {"command": command}) and u.out.getvalue() == ""


@pytest.mark.parametrize("c", BAD)
def test_a_diff_shows_them_and_still_asks(tmp_path, c):
    if c == "\ud800":
        return                                                                    # can't be in a UTF-8 file
    u = ui("n\n")
    code.Workspace(tmp_path, u).call("write_file", {"path": "a.py", "content": f"x = 1{c}evil()\ny = 2\n"})
    shown = u.out.getvalue()
    assert c not in shown and "+x = 1\\" in shown and "evil()\n+y = 2\n" in shown and "apply this change" in shown


def test_a_file_with_windows_line_ends_has_an_ordinary_diff():
    out = diff("a.py", b"a\r\nb\r\n", b"a\r\nc\r\n")
    assert "\r" not in out and "-b\n+c\n" in out
    assert "a\rb" in diff("a.py", b"", b"a\rb\r\n")                               # kept whole, so that it is shown on the screen


def test_a_path_with_such_characters_is_shown(tmp_path):
    u = ui("n\n")
    code.Workspace(tmp_path, u).call("write_file", {"path": f"safe{RLO}yp.txt", "content": "x"})
    assert RLO not in u.out.getvalue() and u.out.getvalue().count("safe\\u202eyp.txt") >= 3      # heading, diff, question


def test_what_a_program_prints_is_cleaned_on_the_screen(tmp_path):
    (tmp_path / "p.py").write_text("print('bad' + chr(27) + '[2K' + chr(8238) + ' good')\n")
    u = ui("y\n")
    code.Workspace(tmp_path, u).call("run_command", {"command": f'"{sys.executable}" -X utf8 p.py'})
    assert "bad\\x1b[2K\\u202e good" in u.out.getvalue()


class Fake(io.StringIO):
    def __init__(self, tty):
        super().__init__()
        self.tty = tty

    def isatty(self):
        return self.tty


def test_the_other_commands_are_protected_only_on_a_terminal(monkeypatch):
    for tty, want in ((True, "pc\\x1b[2K\\x0dok\n"), (False, f"pc{ESC}[2K{CR}ok\n")):
        out, err = Fake(tty), Fake(tty)
        monkeypatch.setattr(sys, "stdout", out)
        monkeypatch.setattr(sys, "stderr", err)
        plain.protect_terminal()
        plain.protect_terminal()                                                  # twice does no harm
        print(f"pc{ESC}[2K{CR}ok")
        print(f"pc{ESC}[2K{CR}ok", file=sys.stderr)
        assert out.getvalue() == want and err.getvalue() == want
        plain.progress(f"x{CR}y 5%")
        assert out.getvalue().endswith("\rx\\x0dy 5%")
        monkeypatch.undo()


def test_the_command_line_switches_it_on(monkeypatch):
    from shanidar.cli import main as cli

    class Client:
        def request(self, *a, **k):
            import httpx
            return httpx.Response(200, json=[{"id": 1, "name": f"pc{ESC}[2K{CR}", "state": "online", "trusted": 0, "busy": 0, "owner": "x", "cpu_cores": 1, "ram_gb": 1}],
                                  request=httpx.Request("GET", "http://x"))
    out = Fake(True)
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setenv("SHANIDAR_API_KEY", "k")
    try:
        cli.main(["workers"], client=Client())
    except Exception:
        pass                                                                      # the fake answer is incomplete; what counts is the stream
    assert isinstance(sys.stdout, plain.Terminal) and ESC not in out.getvalue()
