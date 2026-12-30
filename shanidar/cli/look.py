"""How the command line looks: the welcome box, the input box, the lines while it works, the questions.

It only shows things and gives back what the person chose. It reads no files, runs nothing and knows nothing about models.

Two rules keep the screen honest:
  - Text from others (a model, a file, a command) is cleaned here again (plain.py), always starts two columns in, and can't contain the signs that
    mark our own lines: the bar beside a question, the keystone of the prompt, the square of an action, the corners of the input box.
  - Only this module writes colour codes. Nothing is told by colour alone.

Without a terminal (a pipe, a file, a test) or with TERM=dumb everything is plain text, and questions are asked with a line of text. The same happens
if prompt_toolkit can't be loaded or can't use this console.
"""
import os
import re
import shutil
import sys
import textwrap
import threading
import time
import unicodedata
from contextlib import contextmanager
from typing import NamedTuple

from shanidar import plain

OCHRE, CREAM, INK = (201, 138, 27), (244, 240, 230), (23, 25, 30)            # the colours of the logo
STONE = ("......kkkkk......", "...sss.kkk.sss...", "..ssss.kkk.ssss..", ".ssssss.k.ssssss.", ".sssssss.sssssss.",
         "ssss.sssssss.ssss", "ssss.sssssss.ssss", "sssssss...sssssss", "sssssssssssssssss", ".sssssssssssssss.")
BAR, KEYSTONE, SQUARE = "▌", "▼", "▪"
_OURS = str.maketrans({c: plain._code(c) for c in BAR + KEYSTONE + SQUARE})
_CORNERS = str.maketrans(dict.fromkeys("┌┐└┘╭╮╰╯╔╗╚╝┏┓┗┛", "+"))
WIDEST = 100                                                                  # longer lines are hard to read


class Status(NamedTuple):
    model: str
    mode: str = ""
    full: int | None = None                                                   # how full the conversation is, in percent


def width(text: str) -> int:
    return sum(0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def theirs(text: str, whole: bool = False) -> str:
    """Text from others, for the screen. whole: every character counts (a command, a diff), so corners are named instead of replaced."""
    text = plain.visible(text).translate(_OURS)
    return "".join(plain._code(c) if ord(c) in _CORNERS else c for c in text) if whole else text.translate(_CORNERS)


def name(text: str) -> str:
    """One path, name or command of others, in one line."""
    return theirs(plain.exact(text), whole=True)


def cut(text: str, room: int) -> str:
    """The end of a long path says more than its beginning."""
    while width(text) > max(room, 1):
        text = "…" + text[2 if text.startswith("…") else 1:]
    return text


def short(text: str, room: int) -> str:
    if width(text) <= room:
        return text
    while text and width(text) > room - 1:
        text = text[:-1]
    return text + "…"


def fold(text: str, room: int) -> list[str]:
    return [ln for part in text.split("\n") for ln in (textwrap.wrap(part, max(room, 10), break_on_hyphens=False) or [""])]      # a path stays in one piece


# ---------- colours ----------
def _light_background(out, inp) -> bool | None:
    """None: not known. Only terminals that surely understand the question are asked; an old one would print it."""
    env = os.environ
    if os.name == "nt" and not env.get("WT_SESSION") and "TERM_PROGRAM" not in env:
        return _old_console_light(out)
    if m := re.search(r";(\d+)$", env.get("COLORFGBG", "")):
        return int(m[1]) in (7, 15)
    if env.get("WT_SESSION") if os.name == "nt" else re.match(r"xterm|alacritty|foot|tmux|screen|rxvt", env.get("TERM", "")) and not env.get("SSH_TTY"):
        m = re.search(r"\]11;rgb:([0-9a-f]+)/([0-9a-f]+)/([0-9a-f]+)", _answer(out, inp, "\x1b]11;?\x1b\\"), re.I)
        if m:
            r, g, b = (int(x, 16) / (16 ** len(x) - 1) for x in m.groups())
            return 0.3 * r + 0.6 * g + 0.1 * b > 0.5
    return None


def _answer(out, inp, question: str, wait_s: float = 0.25) -> str:
    """Ask the terminal something. The second question (what are you?) is answered by every terminal, so its answer ends the waiting."""
    got, until = "", time.monotonic() + wait_s
    if os.name == "nt":
        import msvcrt
        if msvcrt.kbhit():
            return ""                                                        # someone is typing already: their keys are not for us
        out.write(question + "\x1b[c")
        out.flush()
        while time.monotonic() < until and not re.search(r"\x1b\[\?[\d;]*c", got):
            if msvcrt.kbhit():
                got += msvcrt.getwch()
            else:
                time.sleep(0.002)
        return got
    import select
    import termios
    import tty
    fd = inp.fileno()
    before = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        if select.select([fd], [], [], 0)[0]:
            return ""
        out.write(question + "\x1b[c")
        out.flush()
        while (left := until - time.monotonic()) > 0 and not re.search(r"\x1b\[\?[\d;]*c", got):
            if select.select([fd], [], [], left)[0]:
                got += os.read(fd, 256).decode("latin-1")
        return got
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, before)


def _old_console_light(out) -> bool | None:
    import ctypes
    from ctypes import wintypes

    class Info(ctypes.Structure):
        _fields_ = [("size", wintypes.ULONG), ("buffer", wintypes._COORD), ("cursor", wintypes._COORD), ("attributes", wintypes.WORD), ("window", wintypes.SMALL_RECT),
                    ("most", wintypes._COORD), ("popup", wintypes.WORD), ("full", wintypes.BOOL), ("colours", wintypes.DWORD * 16)]
    try:
        k32 = ctypes.WinDLL("kernel32")
        k32.GetStdHandle.restype = wintypes.HANDLE
        k32.GetConsoleScreenBufferInfoEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(Info)]
        i = Info(size=ctypes.sizeof(Info))
        out.write("\x1b[0m")                                                 # after the command "color" this gives other colours, and we use these
        out.flush()
        if not k32.GetConsoleScreenBufferInfoEx(k32.GetStdHandle(-11), ctypes.byref(i)):
            return None
        c = i.colours[i.attributes >> 4 & 15]
        return 0.3 * (c & 255) + 0.6 * (c >> 8 & 255) + 0.1 * (c >> 16 & 255) > 128
    except (OSError, AttributeError):
        return None


def _understands_codes(stream) -> bool:
    """Windows' console obeys colour codes only after it was asked to."""
    if os.name != "nt":
        return os.environ.get("TERM", "dumb") != "dumb"
    import ctypes
    import msvcrt
    from ctypes import wintypes
    try:
        k32, mode = ctypes.WinDLL("kernel32"), wintypes.DWORD()
        k32.GetConsoleMode.argtypes, k32.SetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)], [wintypes.HANDLE, wintypes.DWORD]
        h = msvcrt.get_osfhandle(stream.fileno())
        return bool(k32.GetConsoleMode(h, ctypes.byref(mode)) and k32.SetConsoleMode(h, mode.value | 4))
    except (OSError, AttributeError, ValueError):
        return False


class Colours:
    """style name -> the code for this terminal: 24-bit, 256 or 16 colours, 0: only bold, None: no codes at all."""

    def __init__(self, depth: int | None, light: bool | None):
        dim = (138, 138, 138) if light is False else (108, 108, 108) if light else (118, 118, 118)
        good, bad = ((95, 175, 95), (215, 112, 95)) if light is False else ((30, 122, 53), (185, 58, 34)) if light else ((64, 145, 80), (200, 80, 60))
        self.depth = depth
        self.rgb = {"key": OCHRE, "dim": dim, "add": good, "del": bad, "art": None if light is None else INK if light else CREAM}
        few = {"key": "33", "add": "32", "del": "31"}
        self.code = {} if depth is None else {"b": "1"}
        for n, c in self.rgb.items():
            if depth == 24 and c:
                self.code[n] = f"38;2;{c[0]};{c[1]};{c[2]}"
            elif depth == 8 and c:
                self.code[n] = "38;5;172" if n == "key" else f"38;5;{_near(c)}"
            elif depth == 4 and n in few:
                self.code[n] = few[n]
        if "art" in self.code:                                                # some terminals show bold in a brighter colour: pale on white
            self.code["b"] = "1;" + self.code["art"]

    def __call__(self, style: str, text: str) -> str:
        code = self.code.get(style)
        return f"\x1b[{code}m{text}\x1b[0m" if code and text else text

    def for_toolkit(self) -> dict:
        out = {n: f"#{bytes(c).hex()}" for n, c in self.rgb.items() if c} if self.depth > 4 else {"key": "ansiyellow"} if self.depth else {}
        return {**out, "b": "bold " + out.get("art", "")}


def _near(c: tuple) -> int:
    r, g, b = c
    if max(c) - min(c) < 12:
        return 232 + min(23, max(0, round((sum(c) / 3 - 8) / 10)))
    return 16 + sum(n * (0 if v < 48 else 1 if v < 115 else (v - 35) // 40) for n, v in zip((36, 6, 1), (r, g, b), strict=True))


def _depth() -> int:
    if os.environ.get("NO_COLOR"):
        return 0
    if os.name == "nt" or os.environ.get("COLORTERM", "").lower() in ("truecolor", "24bit"):
        return 24
    return 8 if "256" in os.environ.get("TERM", "") else 4


# ---------- the look ----------
class Look:
    def __init__(self, out=None, inp=None):
        out, self.inp = out or sys.stdout, inp or sys.stdin
        self.out = out.raw if isinstance(out, plain.Terminal) else out        # cleaned here, so our own codes come through
        tty = all(getattr(s, "isatty", lambda: False)() for s in (self.out, self.inp))
        self.live = tty and self._draws() and _understands_codes(self.out)    # may redraw what is there
        self.paint = Colours(_depth() if self.live else None, _light_background(self.out, self.inp) if self.live else None)
        self.lock = threading.RLock()
        self._typed, self._history = False, None
        self._last = None                                                     # what kind of lines came last: another kind starts after an empty line
        self._held, self._gap, self._col, self._hang = "", "", 0, 2           # the model's words: not complete yet, spaces before the next, where we are
        self._lead, self._saying, self._breaks = "", False, 0                  # empty lines at its beginning and end aren't shown
        self._work, self._bar = None, None

    def _draws(self) -> bool:
        try:
            (BAR + KEYSTONE + SQUARE + "┌─█▀▄·…").encode(self.out.encoding or "ascii")
            return True
        except (UnicodeError, LookupError, AttributeError):
            return False

    @property
    def columns(self) -> int:
        return max(20, shutil.get_terminal_size((80, 24)).columns - 1)       # never the last one: old consoles break the line there

    def _write(self, text: str) -> None:
        """Everything on the screen. The working line stands below the text: it goes before new text and comes back after it, in one write."""
        with self.lock:
            line = self._work.line() if self._work and self._work.shown else None
            if line is None:
                self.out.write(text)
            else:
                down = 2 if self._col else 1
                self.out.write(f"\x1b[J{text}" + "\n" * down + line + f"\x1b[{down}A\r" + (f"\x1b[{self._col}C" if self._col else ""))
            self.out.flush()

    def _begin(self, kind: str, together: bool = False) -> None:
        """An empty line between different things."""
        if self._saying:
            self.said_end()
        if self._last and not (together and self._last == kind):
            self._write("\n")
        self._last = kind

    def lines(self, lines: list) -> None:
        """Lines of (style, text) pieces."""
        self._write("".join("".join(self.paint(s, t) for s, t in ln).rstrip(" ") + "\n" for ln in lines))

    # ----- the start -----
    def _stone(self) -> list:
        out = []
        for a, b in zip(STONE[::2], STONE[1::2], strict=True):
            out.append([("key" if "k" in (x, y) else "art", " " if x == y == "." else "▀" if y == "." else "▄" if x == "." else "█") for x, y in zip(a, b, strict=True)])
        return out

    def welcome(self, model: str, place: str, folder, tip: str = "") -> None:
        model, folder = name(model), name(str(folder))
        if not self.live:
            self._last = "welcome"
            self._write(f"Shanidar\nModel: {model}{f' ({place})' if place else ''}\nFolder: {folder}\n" + (f"Tip: {tip}\n" if tip else ""))
            return
        w = min(self.columns, 84)
        beside = w >= 64
        room = w - (24 if beside else 4)
        info = [[("b", "Shanidar")], [], [("dim", "Model   "), ("", short(model, room - 8))]]
        if place and beside and room >= 10 + width(model) + width(place):
            info[2].append(("dim", "  " + place))
        elif place:
            info.append([("dim", "        " + short(place, room - 8))])
        info.append([("dim", "Folder  "), ("", cut(folder, room - 8))])
        art = self._stone()
        if beside:
            body = [(art[i] if i < len(art) else [("", " " * 17)]) + [("", "   ")] + (info[i] if i < len(info) else []) for i in range(max(len(art), len(info)))]
        else:
            body = art + [[]] + info
        rows = [[("dim", "┌" + "─" * (w - 2) + "┐")]]
        rows += [[("dim", "│ "), *ln, ("", " " * (w - 4 - sum(width(t) for _, t in ln))), ("dim", " │")] for ln in body]
        rows.append([("dim", "└" + "─" * (w - 2) + "┘")])
        if tip:
            rows += [[], *([("dim", "  " + ln)] for ln in fold("Tip: " + tip, w - 4))]
        self.lines([[], *rows])
        self._last = "welcome"

    # ----- typing -----
    def ask_line(self, commands=(), status: Status | None = None) -> str | None:
        """What the person typed. None: they want to leave (Ctrl+C twice, Ctrl+D, end of input). commands: (name, what it does); a name with a
        word after it, such as "/model NAME", is filled in and waits for that word."""
        self._begin("you")
        if self.live:
            try:
                from shanidar.cli import look_input
                got = look_input.ask_line(self, list(commands), status)
            except Exception as e:                                           # the library is missing or this console is too unusual
                self.live = False
                self._write(f"(the simple input is used here: {type(e).__name__})\n")
            else:
                self._typed = got is not None and got[1]
                if got is None:
                    return None
                self.lines([[("key", KEYSTONE + " " if i == 0 else "  "), ("b", ln)] for i, ln in enumerate(self._folded(got[0]))])
                return got[0]
        self._write("> ")
        line = self.inp.readline()
        self._typed = bool(line) and self.inp.isatty() and not self._more_waits()
        return line.rstrip("\r\n") if line else None

    def _folded(self, text: str) -> list[str]:
        return [p for ln in theirs(text, whole=True).split("\n") for p in plain._pieces(ln.expandtabs(4), min(self.columns, WIDEST) - 2)]

    # ----- what happens -----
    def said(self, piece: str) -> None:
        """The model's words as they arrive, broken between words."""
        if not self.live:
            self._last = "said"
            self._write(plain.visible(piece))
            self._col = 0 if piece.endswith("\n") else 1
            return
        if not self._saying:
            self._lead += piece
            piece = re.sub(r"\A(?:[^\S\n]*\n)+", "", self._lead)
            if not piece.strip():
                return
            self._begin("said")
            self._lead, self._saying = "", True
        words = re.findall(r"\n|[^\S\n]+|\S+", self._held + piece)
        self._held = "" if not words or words[-1] == "\n" else words.pop()     # a word may go on in the next piece
        self._say(words)

    def _say(self, words: list[str]) -> None:
        out, most = [], min(self.columns, WIDEST)
        for w in words:
            if w == "\n":
                self._gap, self._breaks = "", self._breaks + 1
                continue
            if w.isspace():
                self._gap += theirs(w).expandtabs(4)
                continue
            w = theirs(w)
            if self._breaks:
                out.append("\n" * self._breaks)
                self._breaks = self._col = 0
            if not self._col:
                self._hang = min(2 + len(self._gap), most // 2)
                out.append(" " * self._hang)
                self._col = self._hang
            elif self._col + len(self._gap) + width(w) > most:
                out.append("\n" + " " * self._hang)
                self._col = self._hang
            else:
                out.append(self._gap)
                self._col += len(self._gap)
            self._gap = ""
            parts = plain._pieces(w, most - self._hang) if width(w) > most - self._col else [w]
            out.append(("\n" + " " * self._hang).join(parts))
            self._col = (self._hang if len(parts) > 1 else self._col) + width(parts[-1])
        if out:
            self._write("".join(out))

    def said_end(self) -> None:
        if self.live and self._held:
            words, self._held = [self._held], ""
            self._say(words)
        self._held = self._gap = self._lead = ""
        self._saying, self._breaks = False, 0
        if self._col:
            self._col = 0
            self._write("\n")

    def action(self, verb: str, target: str = "", result: str = "", failed: bool = False) -> None:
        """One line for something that was done: action("Read", "src/cart.py", "48 lines")."""
        self._begin("action", together=True)
        target, result = name(target), ("failed" + (", " if result else "") if failed else "") + theirs(result).replace("\n", " ")
        room = self.columns - 4 - max(10, width(verb) + 1)
        result = short(result, max(12, room // 2))
        target = short(target, room - (width(result) + 2 if result else 0))
        self.lines([[("key", f"  {SQUARE if self.live else '-'} "), ("b", verb.ljust(9) + " "), ("", target), ("b" if failed else "dim", ("  " if target else "") + result)]])

    def output(self, text: str, foot: str = "", most: int = 24) -> None:
        """What a command printed: each line marked, the middle of a long one left out."""
        self._begin("output")
        rows = self._marked(text.rstrip("\n"))
        if len(rows) > most:
            rows[most // 4:most // 4 - most] = [[("dim", f"  ({len(rows) - most} lines not shown)")]]
        self.lines(rows + ([[("dim", "  " + theirs(foot).replace("\n", " "))]] if foot else []))

    def _marked(self, text: str, clean=theirs) -> list:
        room = min(self.columns, 200) - 4
        return [[("dim", "  | " if i == 0 else "  : "), ("", p)] for ln in clean(text).split("\n") for i, p in enumerate(plain._pieces(ln.expandtabs(4), room))]

    def note(self, text: str) -> None:
        """A short message of our own."""
        self._begin("note")
        self.lines([[("", "  " + ln)] for ln in fold(theirs(text), min(self.columns, WIDEST) - 2)])

    def problem(self, text: str, what_to_do: str = "") -> None:
        self._begin("note")
        room = min(self.columns, WIDEST) - 2
        self.lines([[("b", "  " + ln)] for ln in fold(theirs(text), room)] + ([[("", "  " + ln)] for ln in fold(theirs(what_to_do), room)] if what_to_do else []))

    def progress(self, label: str, done: float, total: float, unit: str = "GB") -> None:
        """One line that replaces itself, for a download. The last call has done == total."""
        text = f"{done:.1f} of {total:.1f} {unit}"
        if self._last != "progress":
            self._begin("progress")
            self.lines([[("b", "  " + theirs(label))]])
        if self.live:
            n = max(8, min(24, self.columns - width(text) - 6))
            full = min(n, int(n * done / total)) if total else 0
            self._write("\r\x1b[K  " + self.paint("key", "█" * full) + self.paint("dim", "░" * (n - full)) + "  " + text + ("\n" if done >= total else ""))
        elif done >= total:
            self._write(f"  {text}\n")
        if done >= total:
            self._last = "note"

    @contextmanager
    def working(self, label: str = "Working", on_stop=None):
        """Shows the seconds while something runs; on_stop() is called once when Esc is pressed. Write only through this Look meanwhile."""
        if not self.live or self._work:
            yield
            return
        self._work = work = _Working(self, label, on_stop)
        work.go_on()
        try:
            yield
        finally:
            work.rest()
            self._work = None

    # ----- asking -----
    def diff(self, rows) -> list:
        """The body of a question about a change. rows: (line number, " " or "-" or "+", text)."""
        style, room, out = {"-": "del", "+": "add"}, min(self.columns, 200) - 11, []
        for number, sign, text in rows:
            for i, p in enumerate(plain._pieces(theirs(text, whole=True).replace("\n", "\\n").expandtabs(4), room)):
                out.append([("dim", f"{number if i == 0 else ':':>5} "), (style.get(sign, "dim"), f"{sign} {p}")])
        return out

    def command(self, text: str) -> list:
        """The body of a question about a command: all of it, each line marked."""
        rows = [[(s, t[2:] if s == "dim" else t) for s, t in ln] for ln in self._marked(text, lambda t: "\n".join(name(x) for x in t.split("\n")))]
        n = text.count("\n") + 1
        return rows + ([[("dim", f"(one command, {n} lines, {len(text)} characters; ':' goes on with the line above)")]] if len(rows) > 1 else [])

    def question(self, title: str, body=(), choices=(("y", "Yes"), ("n", "No")), foot: str = "", default: str | None = None, names=()) -> str | None:
        """The key of the answer. None: no answer, so treat it as no. default is what Enter means; without it Enter is no answer.
        title, choices and foot are our own words; names of others go into the title's {} and are cleaned. body: from diff() or command(), or lines of text."""
        self._typed = False
        if not (self.inp.isatty() and self.out.isatty()):
            return None
        title, room = title.format(*map(name, names)), min(self.columns, WIDEST) - 2
        parts, body = body, []
        for before, b in zip([None, *parts], parts, strict=False):
            if isinstance(before, list) and not isinstance(b, list):
                body.append([])
            body += [b] if isinstance(b, list) else [[("", x)] for x in fold(theirs(b), room)]
        with self._resting():
            self._begin("question")
            self.drop_waiting()
            if self.live:
                bar = ("key", BAR + " ")
                rows = [[bar, ("b", ln)] for ln in fold(title, room)] + ([[bar]] + [[bar, *ln] for ln in body] if body else []) + [[bar]]
                self.lines(rows)
                try:
                    from shanidar.cli import look_input
                    again = title if len(rows) > shutil.get_terminal_size().lines - len(choices) - 5 else ""
                    key = look_input.ask_choice(self, choices, fold(foot, room) if foot else [], default, again)
                except Exception as e:
                    self.live = False
                    self._write(f"(the simple input is used here: {type(e).__name__})\n")
                else:
                    said = next((t for k, t in choices if k == key), "No answer, so nothing is done")
                    self.lines([[bar, ("key", "> "), ("b", said)]])
                    self._typed = key is not None
                    return key
            else:
                self._write("\n".join([title, *("".join(t for _, t in ln) for ln in body)]) + "\n")
            self._write("".join(f"  {k}  {t}\n" for k, t in choices) + (foot + "\n" if foot else "") + f"Your answer [{'/'.join(k for k, _ in choices)}]: ")
            line = self.inp.readline()
            key = (line.strip().lower() or default) if line else None
            self._typed = bool(line) and not self._more_waits()
            return key if self._typed and key in [k for k, _ in choices] else None

    def secret(self, label: str) -> str | None:
        """A password. Never shown, not even its length when the simple input is used. None: no answer."""
        if not (self.inp.isatty() and self.out.isatty()):
            return None
        with self._resting():
            self._begin("question")
            self.drop_waiting()
            if self.live:
                try:
                    from shanidar.cli import look_input
                    return look_input.ask_secret(self, label)
                except Exception:
                    self.live = False
            import getpass
            try:
                return getpass.getpass(f"{label}: ") or None
            except (EOFError, KeyboardInterrupt):
                return None

    @contextmanager
    def _resting(self):
        """The working line and its reading of keys stop while a person is asked."""
        work = self._work
        if work:
            work.rest()
        try:
            yield
        finally:
            if work:
                work.go_on()

    def drop_waiting(self) -> None:
        """What was typed or pasted before a question can't be its answer."""
        if os.name == "nt":
            import msvcrt
            while msvcrt.kbhit():
                msvcrt.getwch()
        else:
            import termios
            termios.tcflush(self.inp, termios.TCIFLUSH)

    def typed(self) -> bool:
        """Did a person at a terminal type the last answer? Not a pipe, a file or a pasted block."""
        return self._typed

    def _more_waits(self) -> bool:
        if os.name == "nt":
            import msvcrt
            return msvcrt.kbhit()
        import select
        return bool(select.select([self.inp], [], [], 0)[0])


class _Working:
    """The line with the seconds, and the only reader of keys while it is there."""

    def __init__(self, look: Look, label: str, on_stop):
        self.look, self.label, self.on_stop = look, label, on_stop
        self.before, self.since = 0.0, 0.0                                    # seconds; waiting for an answer doesn't count
        self.shown = self.stopped = False
        self.end, self.thread = threading.Event(), None

    def line(self) -> str:
        paint, s = self.look.paint, int(self.before + time.monotonic() - self.since)
        took = f"{s} s" if s < 60 else f"{s // 60} min {s % 60:02d} s"
        rest = "stopping" if self.stopped else "Esc to stop" if self.on_stop else ""
        text = short(f"  {took}" + (f" · {rest}" if rest else ""), max(6, self.look.columns - 5 - width(self.label)))
        return f"  {paint('key', KEYSTONE)} {self.label}{paint('dim', text)}"

    def go_on(self) -> None:
        self.since, self.shown = time.monotonic(), True
        self.end.clear()
        self.look._write("\x1b[?25l")
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def rest(self) -> None:
        if not self.shown:
            return
        self.end.set()
        self.thread.join(2)
        self.before += time.monotonic() - self.since
        with self.look.lock:
            self.shown = False
            self.look.out.write("\x1b[J\x1b[?25h")
            self.look.out.flush()

    def _run(self) -> None:
        second = time.monotonic() + 1
        try:
            with _keys(self.look.inp) as key:
                while not self.end.is_set():
                    if key(0.05) == "esc" and self.on_stop and not self.stopped:
                        self.stopped = True
                        self.look._write("")
                        self.on_stop()
                    if time.monotonic() >= second:
                        second += 1
                        self.look._write("")
        except (OSError, ValueError):                                         # no keys to read here: then Ctrl+C is the way to stop
            self.end.wait()


@contextmanager
def _keys(inp):
    """key(seconds) -> "esc", "other" or None. Ctrl+C stays what it is."""
    if os.name == "nt":
        import msvcrt

        def key(wait_s: float):
            if not msvcrt.kbhit():
                time.sleep(wait_s)
                return None
            c = msvcrt.getwch()
            if c in "\x00\xe0" and msvcrt.kbhit():                            # an arrow or function key comes as two
                msvcrt.getwch()
                return "other"
            return "esc" if c == "\x1b" else "other"
        yield key
        return
    import select
    import termios
    import tty
    fd = inp.fileno()
    before = termios.tcgetattr(fd)

    def key(wait_s: float):
        if not select.select([fd], [], [], wait_s)[0]:
            return None
        got = os.read(fd, 64)
        if got == b"\x1b" and select.select([fd], [], [], 0.03)[0]:           # an arrow key starts with the same sign
            got += os.read(fd, 64)
        return "esc" if got == b"\x1b" else "other"
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        yield key
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, before)
