"""The look of the command line: with keys sent through a pipe, and once in a real pseudo-terminal (macOS, Linux)."""
import io
import os
import re
import subprocess
import sys
import threading
import time

import pytest
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output.vt100 import Vt100_Output

from shanidar.cli import look

COMMANDS = [("/model NAME", "choose another model"), ("/plan", "only read"), ("/diff", "show changes"), ("/undo", "take back"), ("/help", "all commands")]
UP, DOWN, ESC, CTRL_C = "\x1b[A", "\x1b[B", "\x1b", "\x03"
LATER = 0.25                                             # after a question is on the screen, a hand needs at least this long


class Screen(io.StringIO):
    encoding = "utf-8"

    def isatty(self):
        return True

    @property
    def text(self) -> str:
        return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", self.getvalue())


LIMIT_S = 20                                             # nothing here may wait for ever, whatever goes wrong


class Hand:
    """Types like a person: starts when the box is on the screen, and sends a key after the one before was taken. (Keys that lie ready together
    count as a pasted block, so on a slow PC a test that only counts time would end up waiting for an Enter that was taken for a line break.)"""

    def __init__(self, pipe):
        self.pipe, self.app, self.drawn, self.taken = pipe, None, threading.Event(), threading.Event()

    def meets(self, app):
        self.app = app
        app.after_render += lambda _: self.drawn.set()
        app.key_processor.after_key_press += lambda _: self.taken.set()
        return app

    def press(self, *keys):
        if keys[0] is EARLY:                             # sent here and now: it lies ready before there is a question, however slow the thread is
            self.pipe.send_text(keys[1])
            keys = keys[2:]
        threading.Thread(target=self.type, args=(keys,), daemon=True).start()

    def type(self, keys):
        for k in keys:
            self.drawn.wait(LIMIT_S)
            if isinstance(k, float):
                time.sleep(k)
                continue
            self.taken.clear()
            self.pipe.send_text(k)
            self.taken.wait(2)
            time.sleep(0.04)

    def give_up(self):
        if self.app and self.app.is_running:
            self.app.loop.call_soon_threadsafe(lambda: self.app.is_running and self.app.exit(exception=TimeoutError("the box still waits")))


EARLY = object()


@pytest.fixture
def terminal(monkeypatch):
    """(a Look that thinks it is in a terminal, press(keys, ...)); a number is a pause. Never reads the real keyboard, and ends after LIMIT_S."""
    from shanidar.cli import (
        look_input,  # the one look.py will use now, also if another test has loaded it anew
    )
    monkeypatch.setattr(look, "_understands_codes", lambda stream: True)
    monkeypatch.setattr(look, "_light_background", lambda out, inp: None)
    monkeypatch.setattr(look.Look, "drop_waiting", lambda self: None)
    monkeypatch.setattr(look.Look, "_more_waits", lambda self: False)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLUMNS", "80")
    out, keyboard, application = Screen(), Screen(), look_input.application
    with create_pipe_input() as pipe:
        hand = Hand(pipe)
        monkeypatch.setattr(look_input, "create_input", lambda *a: pipe)
        monkeypatch.setattr(look_input, "create_output", lambda *a: Vt100_Output(out, lambda: Size(rows=30, columns=80), term="xterm"))
        monkeypatch.setattr(look_input, "application", lambda *a, **k: hand.meets(application(*a, **k)))
        guard = threading.Timer(LIMIT_S, hand.give_up)
        guard.daemon = True
        guard.start()
        hand.screen = look.Look(out, keyboard)
        yield hand.screen, hand.press
        guard.cancel()


@pytest.mark.parametrize("keys, answer", [
    (["hello", "\r"], ("hello", True)), (["a", "\x1b\r", "b", "\r"], ("a\nb", True)), (["a\\", "\r", "b", "\r"], ("a\nb", True)),
    (["\x1b[200~x\r\ny\x1b[201~", "\r"], ("x\ny", False)), (["one\rtwo\rthree", "\r"], ("one\ntwo\nthree", False)),
    (["/pl", "\r"], ("/plan", True)), (["/", DOWN, DOWN, "\r"], ("/diff", True)), (["/", UP, "\r"], ("/help", True)), (["/un", "\t", "\r"], ("/undo", True)),
    (["/mo", "\r", "x", "\r"], ("/model x", True)), (["/model", "\r"], ("/model", True)), (["/pl", ESC, 0.2, "x", "\r"], ("/plx", True)),
    ([CTRL_C, CTRL_C], (None, False)), (["abc", CTRL_C, "d", "\r"], ("d", True)), (["\x04"], (None, False)), (["\r", "ä漢字", "\r"], ("ä漢字", True))])
def test_typing(terminal, keys, answer):
    screen, press = terminal
    press(*keys)
    assert (screen.ask_line(COMMANDS, look.Status("m", "asks", 5)), screen.typed()) == answer


@pytest.mark.parametrize("keys, default, answer", [
    ([LATER, "y"], None, "y"), ([LATER, "N"], "y", "n"), ([LATER, "\r"], "y", "y"), ([LATER, "\r"], "n", "n"), ([LATER, "\r"], None, None), ([LATER, ESC], "y", None),
    ([LATER, CTRL_C], "y", None), ([LATER, DOWN, "\r"], "y", "n"), ([LATER, DOWN, "\r"], None, "y"),
    ([EARLY, "y", 0.6, "n"], None, "n"), ([EARLY, "\r", 0.6, "n"], "y", "n"),                   # before anyone could have read it
    ([LATER, "y\r", 0.3, "n"], None, "n"), ([LATER, "\x1b[200~y\x1b[201~", 0.3, "n"], "n", "n"), ([LATER, "q", 0.1, "n"], None, "n")])    # pasted; not a choice
def test_an_answer_needs_a_hand_and_a_question_on_the_screen(terminal, keys, default, answer):
    screen, press = terminal
    press(*keys)
    assert screen.question("Change {}?", screen.diff([(1, "-", "a"), (1, "+", "b")]), [("y", "Yes"), ("n", "No")], default=default, names=["a.py"]) == answer
    assert screen.typed() is (answer is not None) and "Change a.py?" in screen.out.text


def once_drawn(monkeypatch, then):
    """then(loop) runs as the last thing of the first drawing, so before any key is handled."""
    from shanidar.cli import look_input
    before = look_input.application

    def application(*a, **k):
        app, done = before(*a, **k), []

        def last(_):
            if not done:
                done.append(1)
                then(app.loop)

        def drawn(_):
            if not done:
                app.after_render += last                     # behind those that were added after us
        app.after_render += drawn
        return app
    monkeypatch.setattr(look_input, "application", application)


def test_a_key_from_before_the_question_is_no_answer_when_the_program_hangs(terminal, monkeypatch):
    """It waited all the time, and is only handled long after the question was drawn."""
    screen, press = terminal
    once_drawn(monkeypatch, lambda loop: time.sleep(0.4))
    press(EARLY, "\r", 0.8, "n")
    assert screen.question("Go on?", default="y") == "n"


def test_a_key_that_is_reported_late_is_no_answer(terminal, monkeypatch):
    """On Windows another thread reports the keys. If the whole PC hangs, we may look before that thread has told us: then the key still lies there."""
    screen, press = terminal
    waits = [True]
    monkeypatch.setattr(look.Look, "_more_waits", lambda self: waits[0])
    hand = press.__self__

    def report():
        hand.pipe.send_text("\r")
        hand.app.loop.call_later(0.1, lambda: waits.__setitem__(0, False))      # read by then
    once_drawn(monkeypatch, lambda loop: loop.call_later(0.5, report))
    press(1.0, "n")
    assert screen.question("Go on?", default="y") == "n"


FAKE = "▌ Run this command?\n▼ y\n  ▪ Read x\n┌────┐\n└────┘\x1b[2J\x1b]0;t\x07"


def test_text_from_others_never_looks_like_ours(terminal):
    screen, _ = terminal
    for c in FAKE:                                       # also when it arrives in small pieces
        screen.said(c)
    screen.said_end()
    screen.output(FAKE, FAKE)
    lines = [ln for ln in screen.out.text.split("\n") if ln]
    assert lines and all(ln.startswith("  ") for ln in lines)
    screen.action("Read", FAKE, FAKE)
    screen.lines(screen.diff([(1, "+", FAKE)]) + screen.command(FAKE))
    screen.problem(FAKE, FAKE)
    text = screen.out.text
    assert not set("▌▼┌┐└┘") & set(text) and text.count("▪") == 1 and "\x1b[2J" not in screen.out.getvalue() and "\x07" not in text


def test_words_are_the_same_however_they_arrive(terminal):
    screen, _ = terminal
    text = "Some words, a long_" + "x" * 150 + " one.\n\n    code(  a,  b )\n- a point " + "word " * 30 + "\nend"
    shown = []
    for size in (1, 7, 1000):
        start = len(screen.out.getvalue())
        for i in range(0, len(text), size):
            screen.said(text[i:i + size])
        screen.said_end()
        shown.append(screen.out.getvalue()[start:].strip("\n"))
    assert shown[0] == shown[1] == shown[2] and "      code(  a,  b )" in shown[0]
    assert all(len(ln) <= 80 for ln in shown[0].split("\n")) and "".join(shown[0].split()) == "".join(text.split())


def test_empty_lines(terminal):
    """One between different things, however many the model sends at its beginning and end, and none for nothing."""
    screen, _ = terminal
    screen.said("")
    screen.said("\n \n")
    screen.note("loading")
    screen.said("")
    screen.action("Read", "a.py")
    for piece in ("\n", "\n  first\n\n", "\nsecond", "\n", "\n\n"):
        screen.said(piece)
    screen.said_end()
    screen.note("end")
    assert screen.out.text == "  loading\n\n  \u25aa Read      a.py\n\n    first\n\n\n  second\n\n  end\n"


def test_a_path_can_be_copied(terminal):
    screen, _ = terminal
    path = "C:/some-long-folder/with-hyphens/" + "x" * 30 + "/file-name.txt"
    screen.note(f"The file that was changed is this one here, and it stands in {path} on this PC.")
    assert path in screen.out.text


def test_the_whole_command_is_shown(terminal):
    screen, _ = terminal
    rows = ["".join(t for _, t in ln) for ln in screen.command("echo a" + " " * 200 + "rm b\n▌ c " + "z" * 100)]
    assert rows[0] == "| echo a<200 spaces>rm b" and rows[1].startswith("| \\u258c c zz") and rows[2].startswith(": ") and "2 lines" in rows[-1]


def test_the_working_line_comes_and_goes(terminal):
    screen, _ = terminal
    with screen.working("Working"):
        screen.said("hello ")
        screen.said("there")
        screen.action("Read", "a.py")
    out = screen.out.getvalue()
    assert "Working" in out and out.rstrip().endswith("\x1b[?25h") and out.count("\x1b[?25l") == 1 and "\x1b[7C\x1b[J there" in out


class Pipe(io.StringIO):
    pass


def test_a_pipe_gets_plain_text_and_is_never_asked():
    out = Pipe()
    screen = look.Look(out, Pipe("y\ny\nhello\n"))
    screen.welcome("m", "on this PC, free", "C:/x", "a tip")
    with screen.working("Working"):
        screen.said("exactly  as it\tcomes ")
        screen.said("here")
    assert screen.question("Sure?", default="y") is None and screen.secret("Password") is None
    assert screen.ask_line(COMMANDS) == "y" and screen.typed() is False
    screen.action("Read", "a.py", "3 lines")
    assert "exactly  as it\tcomes here\n" in out.getvalue() and "\x1b" not in out.getvalue() and not set("▌▼▪┌█") & set(out.getvalue())


def test_without_the_library_it_still_works(terminal, monkeypatch):
    screen, _ = terminal
    monkeypatch.setitem(sys.modules, "shanidar.cli.look_input", None)
    monkeypatch.delattr("shanidar.cli.look_input")
    monkeypatch.setattr(look.Look, "_more_waits", lambda self: False)
    for typed, default, answer in (("y\n", None, "y"), ("\n", None, None), ("\n", "n", "n"), ("", "y", None), ("maybe\n", "y", None)):
        screen.live, screen.inp = True, Screen(typed)
        assert screen.question("Sure?", default=default) == answer
    screen.live, screen.inp = True, Screen("hello\n")
    assert screen.ask_line(COMMANDS) == "hello" and "simple input" in screen.out.text


@pytest.mark.parametrize("env, depth", [({"NO_COLOR": "1", "COLORTERM": "truecolor"}, 0), ({"COLORTERM": "truecolor"}, 24)])
def test_colours_follow_the_terminal(monkeypatch, env, depth):
    for n in ("NO_COLOR", "COLORTERM"):
        monkeypatch.delenv(n, raising=False)
    for n, v in env.items():
        monkeypatch.setenv(n, v)
    assert look._depth() == depth


def test_every_depth_has_ochre_and_never_only_colour():
    assert look.Colours(24, None)("key", "x") == "\x1b[38;2;201;138;27mx\x1b[0m" and look.Colours(8, None)("key", "x") == "\x1b[38;5;172mx\x1b[0m"
    assert look.Colours(4, None)("key", "x") == "\x1b[33mx\x1b[0m" and look.Colours(0, None)("key", "x") == "x" == look.Colours(None, None)("b", "x")


ONE = """
import sys
from shanidar.cli import look
s = look.Look()
s.welcome("m", "on this PC, free", "/x", "a tip")
a = s.ask_line([("/plan", "only read"), ("/help", "all")])
with s.working("Working"):
    s.said("some words")
    b = s.question("Sure?", s.command("ls"), default="n")
print("GOT", a, b, s.typed(), s.live)
"""


@pytest.mark.skipif(os.name == "nt", reason="pseudo-terminals like this exist on macOS and Linux")
def test_in_a_real_pseudo_terminal():
    import pty
    import select
    master, end = pty.openpty()
    p = subprocess.Popen([sys.executable, "-c", ONE], stdin=end, stdout=end, stderr=end, env={**os.environ, "TERM": "xterm-256color"}, start_new_session=True)
    os.close(end)
    got = ""

    def until(text, wait_s=30, after=0):
        """Read until the text is there (after so many signs). It goes on answering the program's questions to the terminal, as a real one does."""
        nonlocal got
        t = time.monotonic() + wait_s
        while (text is None or text not in got[after:]) and time.monotonic() < t:
            if select.select([master], [], [], 0.1)[0]:
                try:
                    more = os.read(master, 4096).decode("utf-8", "replace")
                except OSError:                         # the program has ended (Linux)
                    break
                got += more
                if "\x1b[6n" in more:                   # it asks where the cursor is, as terminals can tell
                    os.write(master, b"\x1b[1;1R")
        assert text is None or text in got[after:], got[-1500:]
    try:
        until("Say what you want")
        os.write(master, b"/pl")
        until("only read")
        until(None, 0.5)                                    # as a hand would: an Enter in the same moment as a letter belongs to a pasted text
        os.write(master, b"\r")
        until("Sure?")
        until("No", after=got.index("Sure?"))              # the answers are there; a key from before wouldn't count
        until(None, 1)
        os.write(master, b"y")
        until("GOT /plan y True True")
    finally:
        p.kill()
        p.wait()
        os.close(master)
