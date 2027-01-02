"""The search that needs no key: English Wikipedia, and the summaries of research papers from arXiv and Crossref. Not the whole web, and it is never called that.

What each of them asks for (read on 2 January 2027), kept for everybody who uses this program together (Pace):
  Wikipedia   one request at a time, at most 200 a minute for a program that says who it is. Its text is CC BY-SA
  arXiv       one request every 3 seconds, one connection. We link to its page about the paper, and don't pass papers on
  Crossref    one request a second
Of a paper we only ever have the summary. Result.summary_only says so, and it must reach the person: nobody has read the paper."""
import contextlib
import html
import re
import threading
import time
from dataclasses import dataclass, field
from urllib.parse import quote, urlencode
from xml.etree import ElementTree

from shanidar.web import read, side
from shanidar.web.fetch import Fetcher, Line, Page, Unread

NAME = "Wikipedia and research papers"
GENERAL = False                              # the whole web?
SEARCH_S = 12.0
LATE_S = 5.0
EACH = 5                                     # results from each
FITS = 0.6                                   # so many of the words must be in a paper's title or summary
WIKI = "https://en.wikipedia.org/w/api.php?"
SMALL = set("a an and are as at be by did do does for from had has have how in is it its of on or that the their there this to was were what when where which who why will with".split())


@dataclass(frozen=True)
class Result:
    url: str
    title: str
    site: str                                # Wikipedia | arXiv | Crossref
    text: str = ""                           # a summary that came along; of Wikipedia only a few words
    summary_only: bool = False
    licence: str = ""
    score: float = 0.0


@dataclass
class Found:
    results: list[Result] = field(default_factory=list)
    missed: list[str] = field(default_factory=list)          # these couldn't be asked


class Pace:
    """One request at a time, and `gap` seconds between two, for everybody in this program."""

    def __init__(self, gap: float):
        self.gap, self._next, self._lock = gap, 0.0, threading.Lock()

    @contextlib.contextmanager
    def turn(self, line: Line):
        if not self._lock.acquire(timeout=line.left()):
            raise Unread("busy")
        try:
            wait = self._next - time.monotonic()
            if wait >= line.left():
                raise Unread("busy")
            if wait > 0:
                time.sleep(wait)
            try:
                yield
            except Unread as e:
                if e.why == "busy":                          # it asks us to wait
                    self._next = time.monotonic() + min(e.wait or 30.0, 3600.0)
                raise
            finally:
                self._next = max(self._next, time.monotonic() + self.gap)
        finally:
            self._lock.release()


PACES = {"Wikipedia": Pace(0.3), "arXiv": Pace(3.0), "Crossref": Pace(1.0)}


def terms(text: str) -> list[str]:
    """The words that matter, in small letters, each once."""
    return list(dict.fromkeys(w for w in re.findall(r"\w+", text.lower()) if w not in SMALL and (len(w) > 1 or w.isdigit())))


def share(wanted: list[str], text: str) -> float:
    """How many of the words are in the text, 0 to 1. The beginning of a longer word is enough: "plant" and "plants"."""
    if not wanted:
        return 0.0
    have = set(re.findall(r"\w+", text.lower()))
    begin = {h[:6] for h in have}
    return sum(w in have or (len(w) > 4 and w[:6] in begin) or (w.endswith("s") and w[:-1] in have) for w in wanted) / len(wanted)


def _bare(text) -> str:
    return " ".join(read.tidy(html.unescape(re.sub(r"<[^<>]{0,300}>", " ", text if isinstance(text, str) else ""))).split())


# ---------- the three ----------
def _wikipedia(words: str, f: Fetcher, line: Line) -> list[Result]:
    with PACES["Wikipedia"].turn(line):
        d = f.api_json(WIKI + urlencode({"action": "query", "list": "search", "srsearch": words, "srlimit": EACH, "srprop": "snippet", "format": "json", "formatversion": 2}), line)
    if "error" in d:
        raise Unread("busy" if "maxlag" in str(d["error"]) or "ratelimited" in str(d["error"]) else "unreadable")
    hits = [h for h in (d.get("query") or {}).get("search") or [] if isinstance(h, dict) and isinstance(h.get("title"), str) and h["title"]]
    return [Result("https://en.wikipedia.org/wiki/" + quote(h["title"].replace(" ", "_"), safe="/:(),'!*"), _bare(h["title"]), "Wikipedia", _bare(h.get("snippet")), licence="CC BY-SA 4.0")
            for h in hits]


def _arxiv(words: str, f: Fetcher, line: Line) -> list[Result]:
    wanted = terms(words)[:8]
    if not wanted:
        return []
    with PACES["arXiv"].turn(line):
        data = f.api("https://export.arxiv.org/api/query?" + urlencode({"search_query": " AND ".join(f"all:{w}" for w in wanted), "max_results": EACH, "sortBy": "relevance"}), line)
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        raise Unread("unreadable")
    try:
        feed = ElementTree.fromstring(data)
    except (ElementTree.ParseError, ValueError, LookupError):
        raise Unread("unreadable") from None
    a, out = "{http://www.w3.org/2005/Atom}", []
    for e in feed.iter(a + "entry"):
        m = re.fullmatch(r"https?://arxiv\.org/abs/([A-Za-z0-9./-]{5,40})", (e.findtext(a + "id") or "").strip())
        if m:                                                # an error is an entry too, with another address
            out.append(_paper(f"https://arxiv.org/abs/{m[1]}", e.findtext(a + "title"), e.findtext(a + "summary"), "arXiv", (e.findtext(a + "published") or "")[:4]))
    return [r for r in out if r]


def _crossref(words: str, f: Fetcher, line: Line) -> list[Result]:
    with PACES["Crossref"].turn(line):
        d = f.api_json("https://api.crossref.org/works?" + urlencode({"query.bibliographic": words, "rows": EACH, "filter": "has-abstract:true", "select": "DOI,title,abstract,issued"}), line)
    out, items = [], (d.get("message") or {}).get("items") if isinstance(d.get("message"), dict) else None
    for i in items if isinstance(items, list) else []:
        if isinstance(i, dict) and isinstance(i.get("DOI"), str) and re.fullmatch(r"10\.[0-9]{4,9}/\S{1,200}", i["DOI"]):
            title, year = i.get("title"), ""
            with contextlib.suppress(KeyError, IndexError, TypeError):
                year = str(i["issued"]["date-parts"][0][0] or "")
            out.append(_paper("https://doi.org/" + quote(i["DOI"], safe="/:;().-_"), title[0] if isinstance(title, list) and title else "", i.get("abstract"), "Crossref", year))
    return [r for r in out if r]


def _paper(url: str, title, summary, site: str, year: str) -> Result | None:
    title, summary = _bare(title)[:read.MAX_TITLE], _bare(summary)[:6000]
    return Result(url, title + (f" ({year})" if year.isdigit() else ""), site, summary, summary_only=True) if title and len(summary) > 80 else None


ASK = {"Wikipedia": _wikipedia, "arXiv": _arxiv, "Crossref": _crossref}


class _Early:
    """A line that ends a little sooner."""

    def __init__(self, line: Line):
        self.line, self.end = line, line.end - 1.0

    @property
    def over(self) -> bool:
        return self.line.over


def _slow():
    raise Unread("slow")


# ---------- what the others use ----------
def search(words: str, f: Fetcher, line: Line) -> Found:
    """Ask all three at once, best first. Raises Unread only if none of them answered."""
    found, wanted, why, lists = Found(), terms(words), None, {}
    asked = {name: side.Job(ask, words, f, line) for name, ask in ASK.items()}
    early, done = _Early(line), set()
    for name, _ in side.first(asked, early):
        done.add(name)
        early.end = min(early.end, time.monotonic() + LATE_S)                # once one has answered, the others get a little more time
    for name, got in asked.items():
        try:
            try:
                lists[name] = got.get(line) if name in done else _slow()
            except (AttributeError, TypeError, KeyError, ValueError):           # not the form it should have
                raise Unread("unreadable") from None
        except Unread as e:
            found.missed.append(name)
            why = why if why and why.why == "busy" else e
    if not lists:
        raise why
    seen = set()
    for name, results in lists.items():
        for i, r in enumerate(results):
            fit, same = share(wanted, f"{r.title} {r.text}"), " ".join(terms(re.sub(r" \(\d{4}\)$", "", r.title)))
            if same in seen or (r.summary_only and fit < FITS):
                continue
            seen.add(same)
            found.results.append(Result(**{**r.__dict__, "score": fit + 0.4 * share(terms(r.title), words) + (0.3 if name == "Wikipedia" else 0.0) - 0.05 * i}))
    found.results.sort(key=lambda r: -r.score)
    return found


def open_(r: Result, f: Fetcher, line: Line) -> Page:
    """The text of one of the results."""
    if r.summary_only:
        return Page(r.url, r.title, r.text)
    with PACES["Wikipedia"].turn(line):
        d = f.api_json(WIKI + urlencode({"action": "query", "prop": "extracts", "explaintext": 1, "exsectionformat": "plain", "exlimit": 1, "redirects": 1, "titles": r.title,
                                         "format": "json", "formatversion": 2}), line)
    try:
        page = d["query"]["pages"][0]
        title, text = _bare(page["title"]), read.tidy(page["extract"])
    except (KeyError, IndexError, TypeError, AttributeError):
        raise Unread("empty") from None
    if not text or " may refer to" in text[:300]:            # only a list of pages with this name
        raise Unread("empty")
    return Page(r.url, title, text[:read.MAX_TEXT], len(text) > read.MAX_TEXT)
