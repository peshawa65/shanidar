"""Text from others, made safe to print in a terminal.

A terminal obeys some characters instead of showing them: one can erase the line, go back to its start or turn the reading direction around.
Text from a model, a file or another person could so hide a part of itself, also in a question like "run it?". Here every such character is
shown as text (`\\x1b`, `\\u202e`), so what is on the screen is what is there.

  visible(text)   for text and code: line breaks and tabs stay, and so do the joiners (U+200C, U+200D) that Persian, Hindi and emoji need
  exact(text)     for one name, path or line of a command, where every character counts: whatever can't be seen is shown, long gaps too
  command(text)   a whole command, every line marked as part of it
"""
import re
import shutil
import sys
import unicodedata

# control characters except line break and tab; soft hyphen; what turns the direction; separators; invisible ones; the "tags" (invisible copies of
# ASCII letters), which only flags such as Scotland's use; Hangul fillers, which are blank but allowed in names of variables; halves of characters
_HIDDEN = ("\x00-\x08\x0b-\x1f\x7f-\x9f\u00ad\u061c\u180e\u200b\u200e\u200f\u2028-\u202e\u2060-\u206f\u3164\uffa0\ufeff\ufff9-\ufffb"
           "\U000e0000-\U000e007f\ud800-\udfff")
_FLAG = "\U0001f3f4[\U000e0020-\U000e007e]{4,6}\U000e007f"
# Joiners and variation selectors belong to ordinary writing, one or two at a time. Three in a row are no writing: whole programs were hidden so.
_RUN = "[\u200c\u200d\ufe00-\ufe0f\U000e0100-\U000e01ef]{3,}"
_VISIBLE = re.compile(f"({_FLAG})|{_RUN}|[{_HIDDEN}]")
_BLANK = "\u034f\u115f\u1160\u17b4\u17b5\u2800\u3164\uffa0"                                    # look like nothing, but count as letters
_SELECTOR = re.compile("[\ufe00-\ufe0f\U000e0100-\U000e01ef]")
GAP = 4                                                                                  # more spaces than this are counted instead of printed
MAX_COMMAND, MAX_LINES = 2_000, 20


def _code(c: str) -> str:
    n = ord(c)
    return f"\\x{n:02x}" if n < 0x80 else f"\\u{n:04x}" if n < 0x10000 else f"\\U{n:08x}"


def visible(text: str) -> str:
    return _VISIBLE.sub(lambda m: m[1] or "".join(map(_code, m[0])), str(text).replace("\r\n", "\n"))


def exact(text: str) -> str:
    out = "".join(c if c.isprintable() and c not in _BLANK and not _SELECTOR.match(c) else {"\n": "\\n", "\t": "\\t"}.get(c) or _code(c) for c in str(text))
    return re.sub(rf" {{{GAP + 1},}}", lambda m: f"<{len(m[0])} spaces>", out)


def _pieces(line: str, width: int) -> list[str]:
    """Cut here and not by the terminal: a line it breaks itself goes on at the left edge, where our own headings stand."""
    out, now, used = [], "", 0
    for c in line:
        w = 0 if unicodedata.combining(c) else 2 if unicodedata.east_asian_width(c) in "WF" else 1
        if used + w > width:
            out, now, used = [*out, now], "", 0
        now, used = now + c, used + w
    return [*out, now]


def command(text: str, columns: int | None = None) -> str:
    """The lines to show for a command. More than one: each has a mark in front, and the last line says how many there were."""
    width = max(20, (columns or shutil.get_terminal_size((80, 24)).columns) - 6)
    lines = text.split("\n")
    shown = [_pieces(exact(ln), width) for ln in lines]
    if len(shown) == 1 and len(shown[0]) == 1:
        return f"  {shown[0][0]}\n"
    out = "".join(f"  {'|' if i == 0 else ':'} {p}\n" for ps in shown for i, p in enumerate(ps))
    return out + f"  (one command, {len(lines)} line{'s' if len(lines) > 1 else ''}, {len(text)} characters; ':' goes on with the line above)\n"


def quoted(text: str, columns: int | None = None) -> str:
    """Someone's text of several lines, each with a mark in front, also where it is cut to the window: none can look like a line of ours."""
    width = max(20, (columns or shutil.get_terminal_size((80, 24)).columns) - 6)
    return "".join(f"  {'|' if i == 0 else ':'} {p}\n" for ln in visible(text).split("\n") for i, p in enumerate(_pieces(ln.expandtabs(4), width)))


def wrong_command(text: str) -> str | None:
    """Why a command isn't even offered to the user, in words for the model. None: it can be shown completely."""
    if m := _VISIBLE.search(text):
        return f"the command contains the invisible or control character {_code(m[0][0])}. Write it again with only ordinary characters"
    if len(text) > MAX_COMMAND or text.count("\n") >= MAX_LINES:
        return (f"the command is too long to be checked on a screen (at most {MAX_COMMAND} characters and {MAX_LINES} lines). Put it into a file with write_file, "
                "then run that file")
    return None


class Terminal:
    """A terminal that shows such characters instead of obeying them. `raw` is for our own progress lines only."""

    def __init__(self, raw):
        self.raw = raw

    def write(self, text: str) -> int:
        self.raw.write(visible(text))
        return len(text)

    def writelines(self, lines) -> None:
        for ln in lines:
            self.write(ln)

    def __getattr__(self, name):
        return getattr(self.raw, name)


def protect_terminal() -> None:
    """For everything this program prints from now on. Output that goes to a file or another program stays as it is, to the byte."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream is not None and not isinstance(stream, Terminal) and stream.isatty():
            setattr(sys, name, Terminal(stream))


def progress(text: str) -> None:
    """A line that replaces itself. Only the way back to its start is ours, the rest is cleaned like everything else."""
    out = sys.stdout.raw if isinstance(sys.stdout, Terminal) else sys.stdout
    out.write("\r" + visible(text).replace("\n", " "))
    out.flush()
