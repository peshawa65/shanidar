"""A web page or a PDF -> its text. In a process of its own (apart()): such files come from strangers, and one that is made for it can keep a program busy for
ever or fill the memory. Then only that process is ended.

What can't be seen on the page is left out where the page says so itself (hidden parts, invisible characters): that is where orders to a model like to hide.
It doesn't find everything, and what can be seen may be an order too."""
import io
import json
import re
import subprocess
import sys
import threading
import time
from html.parser import HTMLParser

MAX_TEXT = 200_000                       # characters
MAX_TITLE = 200
PDF_PAGES = 30
MEMORY = 400 * 2**20                     # bytes
LOOK_S = 0.03
START = "from shanidar.web import read; read.main()"

LEFT_OUT = {"script", "style", "noscript", "template", "svg", "math", "nav", "footer", "aside", "form", "button", "select", "iframe", "object", "canvas", "dialog", "menu"}
ALONE = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}        # have no end
BLOCKS = {"p", "div", "section", "article", "main", "header", "li", "ul", "ol", "dl", "dt", "dd", "tr", "table", "blockquote", "pre", "figure", "figcaption", "br", "hr",
          "h1", "h2", "h3", "h4", "h5", "h6"}
HIDDEN = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0(?![.\d])|opacity\s*:\s*0(?![.\d])", re.I)
# control characters, ones of no width, ones that turn the direction round, and "tags", with which a whole text can be written that nobody sees
UNSEEN = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u00ad\u180e\u200b\u200e\u200f\u202a-\u202e\u2060-\u2069\ufeff\ufff9-\ufffc\U000e0000-\U000e007f]")


class Failed(Exception):
    """slow | size | unreadable | empty"""


class _Html(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.title, self.n = [], [], 0
        self.open: list[str] = []            # inside a part that is left out: its tags. Its end is where the first one is closed
        self.in_title = False

    def handle_starttag(self, tag, attrs):
        if self.open:
            if tag == self.open[0]:
                self.open.append(tag)
            return
        a = dict(attrs)
        if tag not in ALONE and tag not in ("html", "body") and (
                tag in LEFT_OUT or "hidden" in a or (a.get("aria-hidden") or "").lower() == "true" or HIDDEN.search((a.get("style") or "")[:2000])):
            self.open = [tag]
        elif tag == "title":
            self.in_title = not self.title
        elif tag in BLOCKS:
            self.out.append("\n\n" if tag != "br" else "\n")
        elif tag in ("td", "th"):
            self.out.append(" | ")

    def handle_startendtag(self, tag, attrs):
        if tag in BLOCKS and not self.open:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if self.open:
            if tag == self.open[0]:
                self.open.pop()
            return
        if tag == "title":
            self.in_title = False
        elif tag in BLOCKS:
            self.out.append("\n\n")

    def handle_data(self, data):
        if self.in_title:
            self.title.append(data[:1000])
        elif not self.open and self.n <= MAX_TEXT * 2:
            self.out.append(data)
            self.n += len(data)


def tidy(text: str) -> str:
    text = re.sub(r"[^\S\n]+", " ", UNSEEN.sub("", text.replace("\r\n", "\n").replace("\r", "\n")))
    return re.sub(r"\n{3,}", "\n\n", re.sub(r" ?\n ?", "\n", text)).strip()


def _decode(data: bytes, charset: str) -> str:
    if not charset and (m := re.search(rb"""<meta[^>]{0,200}charset\s*=\s*["']?\s*([A-Za-z0-9_:.-]{1,40})""", data[:4096], re.I)):
        charset = m[1].decode("ascii")
    for cs in (charset, "utf-8"):
        try:
            return data.decode(cs or "utf-8", "replace")
        except (LookupError, UnicodeError, ValueError):
            continue
    return ""


def text_of(kind: str, charset: str, data: bytes) -> tuple[str, str, bool]:
    """(title, text, was it cut). Only call this in the process of its own, except in tests."""
    title, cut = "", False
    if kind == "html":
        p = _Html()
        p.feed(_decode(data, charset))
        p.close()
        title, text = "".join(p.title), "".join(p.out)
    elif kind == "pdf":
        from pypdf import PdfReader
        r = PdfReader(io.BytesIO(data))
        if r.is_encrypted:
            r.decrypt("")
        parts, n = [], 0
        for i, page in enumerate(r.pages):
            if i >= PDF_PAGES or n > MAX_TEXT:
                cut = True
                break
            parts.append(page.extract_text() or "")
            n += len(parts[-1])
        title, text = str((r.metadata or {}).get("/Title") or ""), "\n\n".join(parts)
    else:
        text = _decode(data, charset)
    text = tidy(text)
    return " ".join(tidy(title).split())[:MAX_TITLE], text[:MAX_TEXT], cut or len(text) > MAX_TEXT


def main() -> None:
    """The process: one line that says what it is, then the file. Answers with one line of JSON."""
    import logging
    logging.disable(logging.CRITICAL)
    sys.setrecursionlimit(3000)
    try:                                         # Linux also gets a hard limit. Elsewhere only apart() watches
        import resource
        if sys.platform == "linux":
            resource.setrlimit(resource.RLIMIT_AS, (MEMORY * 3, MEMORY * 3))
    except (ImportError, ValueError, OSError):
        pass
    try:
        what = json.loads(sys.stdin.buffer.readline())
        out = text_of(what["kind"], what["charset"], sys.stdin.buffer.read())
    except BaseException:                        # whatever a hostile file brings about
        out = None
    sys.stdout.buffer.write(json.dumps(out).encode())
    sys.stdout.buffer.flush()


def _all(p) -> list:
    """The process and what it started. In a virtual environment on Windows, python.exe only starts the real one."""
    import psutil
    try:
        one = psutil.Process(p.pid)
        return [one, *one.children(recursive=True)]
    except psutil.Error:
        return []


def _memory(one) -> int:
    import psutil
    try:
        used = one.memory_info()
        return max(used.rss, getattr(used, "private", 0))
    except psutil.Error:
        return 0                                 # it has ended


def _end(p) -> None:
    import psutil
    for one in reversed(_all(p)):
        try:
            one.kill()
        except psutil.Error:
            pass


def apart(kind: str, charset: str, data: bytes, seconds: float) -> tuple[str, str, bool]:
    """text_of() in a process of its own, ended after `seconds` or when it takes more than MEMORY."""
    cmd = [sys.executable, "-I", *(["-S"] if getattr(sys, "frozen", False) else []), "-c", START]           # packaged: see frozen.py
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    said: list[bytes] = []

    def talk():
        try:
            said.append(p.communicate(json.dumps({"kind": kind, "charset": charset}).encode() + b"\n" + data)[0])
        except (OSError, ValueError):
            pass
    t, end, why = threading.Thread(target=talk, daemon=True), time.monotonic() + seconds, None
    t.start()
    try:
        while t.is_alive() and why is None:
            t.join(LOOK_S)
            if sum(map(_memory, _all(p))) > MEMORY:
                why = "size"
            elif time.monotonic() > end:
                why = "slow"
    finally:
        if t.is_alive():
            _end(p)
    t.join(5)
    if why:
        raise Failed(why)
    try:
        title, text, cut = json.loads(said[0])
    except (IndexError, ValueError, TypeError):
        raise Failed("unreadable") from None
    if not text:
        raise Failed("empty")
    return title, text, cut
