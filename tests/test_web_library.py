"""The search without a key: what it asks, how it waits, and that a summary is called a summary. The services are made up here."""
import json
import threading
import time
from urllib.parse import parse_qs, urlsplit

import pytest

from shanidar.web import library
from shanidar.web.fetch import Fetcher, Line, Unread

WIKI = {"query": {"search": [{"title": "Cave (disambiguation)", "snippet": "x"}, {"title": "Cave", "snippet": "A <span class=\"searchmatch\">cave</span> &amp; more"}, {"title": 5}]}}
ATOM = """<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2501.15484v1</id><title>Cave\n  climate</title><published>2025-01-26T11:07:49Z</published>
<summary>%s</summary></entry><entry><id>http://arxiv.org/api/errors#x</id><title>Error</title><summary>%s</summary></entry>
<entry><id>http://evil.example/abs/1</id><title>Cave climate</title><summary>%s</summary></entry></feed>"""
LONG = "The climate inside a cave is steady. " * 5
CROSS = {"message": {"items": [
    {"DOI": "10.1000/x<y>", "title": ["Cave climate"], "abstract": f"<jats:p>{LONG}</jats:p>", "issued": {"date-parts": [[2019]]}},          # the same title as on arXiv
    {"DOI": "10.1000/b", "title": ["The climate of a cave, measured"], "abstract": f"<jats:title>Abstract</jats:title><jats:p>{LONG}</jats:p>", "issued": {"date-parts": [[None]]}},
    {"DOI": "10.1000/c", "title": ["Something else"], "abstract": "Nothing that was asked for, but long enough to count as a summary of a paper, really it is."},
    {"DOI": "javascript:x", "title": ["cave climate x"], "abstract": LONG}, {"DOI": "10.1000/d", "title": []}, {"DOI": "10.1000/e", "title": ["cave climate"], "abstract": "short"}, "odd", None]}}


class Made:
    """In place of a Fetcher."""

    def __init__(self, **say):
        self.say = {"en.wikipedia.org": WIKI, "export.arxiv.org": (ATOM % (LONG, LONG, LONG)).encode(), "api.crossref.org": CROSS, **{k.replace("_", "."): v for k, v in say.items()}}
        self.asked = []

    def api(self, url, line, limit=0):
        u = urlsplit(url)
        self.asked.append((u.hostname, {k: v[0] for k, v in parse_qs(u.query).items()}))
        said = self.say[u.hostname]
        if isinstance(said, Exception):
            raise said
        return said if isinstance(said, bytes) else json.dumps(said).encode()

    def api_json(self, url, line):
        return Fetcher.api_json(self, url, line)


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(library, "PACES", {n: library.Pace(0) for n in library.ASK})


def search(f, words="the climate in a cave"):
    with Line(5) as line:
        return library.search(words, f, line)


def test_what_is_asked_and_what_comes_back():
    f = Made()
    found = search(f)
    asked = dict(f.asked)
    assert asked["en.wikipedia.org"]["srsearch"] == asked["api.crossref.org"]["query.bibliographic"] == "the climate in a cave" and asked["export.arxiv.org"]["search_query"] == "all:climate AND all:cave"
    assert "mailto" not in str(f.asked) and found.missed == []
    got = {r.url: r for r in found.results}
    assert set(got) == {"https://en.wikipedia.org/wiki/Cave", "https://en.wikipedia.org/wiki/Cave_(disambiguation)", "https://arxiv.org/abs/2501.15484v1", "https://doi.org/10.1000/b"}
    paper, page = got["https://arxiv.org/abs/2501.15484v1"], got["https://en.wikipedia.org/wiki/Cave"]
    assert (paper.title, paper.site, paper.summary_only) == ("Cave climate (2025)", "arXiv", True) and paper.text.startswith("The climate inside")
    assert (page.text, page.summary_only, page.licence) == ("A cave & more", False, "CC BY-SA 4.0") and got["https://doi.org/10.1000/b"].title == "The climate of a cave, measured"


def test_some_or_none_can_be_asked():
    found = search(Made(export_arxiv_org=Unread("busy"), api_crossref_org=b"<html>"))
    assert found.missed == ["arXiv", "Crossref"] and [r.site for r in found.results] == ["Wikipedia"] * 2
    with pytest.raises(Unread, match="busy"):
        search(Made(export_arxiv_org=Unread("busy"), api_crossref_org=Unread("slow"), en_wikipedia_org=Unread("unreachable")))
    library.PACES["arXiv"] = library.Pace(0)                                 # it had asked us to wait
    none = search(Made(en_wikipedia_org={"query": {"search": []}}, export_arxiv_org=b"<feed/>", api_crossref_org={"message": {"items": []}}))
    assert none.results == [] == none.missed                                 # nothing found is a result


@pytest.mark.parametrize("odd", [b"", b"[]", b"null", b"{}", b'{"message": 5, "query": []}', b'{"message": {"items": 5}, "query": {"search": 5}}', b"[" * 100_000, b"\xff\xfe",
                                 b'<!DOCTYPE x [<!ENTITY a "b">]><feed/>'])
def test_odd_answers_break_nothing(odd):
    try:
        assert search(Made(en_wikipedia_org=odd, export_arxiv_org=odd, api_crossref_org=odd)).results == []
    except Unread:
        pass


def test_opening_a_result():
    results = {r.site: r for r in search(Made()).results}
    f = Made(en_wikipedia_org={"query": {"pages": [{"title": "Cave", "extract": "A cave is\n\n\n\na hole."}]}})
    with Line(5) as line:
        assert library.open_(results["arXiv"], f, line).text.startswith("The climate") and not f.asked                # the summary, and nothing is opened
        assert library.open_(results["Wikipedia"], f, line).text == "A cave is\n\na hole."
        for pages in ([], [{"title": "Cave", "missing": True}], [{"title": "Cave", "extract": ""}], [{"title": "Cave", "extract": "Cave may refer to: a, b"}], None):
            with pytest.raises(Unread, match="empty"):
                library.open_(results["Wikipedia"], Made(en_wikipedia_org={"query": {"pages": pages}}), line)


def test_everyone_waits_together():
    pace, at, now, most = library.Pace(0.15), [], [0], [0]

    def one():
        with Line(5) as line, pace.turn(line):
            now[0] += 1
            most[0] = max(most[0], now[0])
            at.append(time.monotonic())
            time.sleep(0.02)
            now[0] -= 1
    ts = [threading.Thread(target=one) for _ in range(5)]
    [t.start() for t in ts]
    [t.join(10) for t in ts]
    assert most == [1] and len(at) == 5 and all(b - a >= 0.14 for a, b in zip(at, at[1:]))


def test_when_a_service_says_wait():
    pace = library.Pace(0)
    with Line(1) as line:
        with pytest.raises(Unread), pace.turn(line):
            raise Unread("busy", 60)
        t = time.monotonic()
        with pytest.raises(Unread, match="busy"), pace.turn(line):           # it isn't asked again, and nobody waits for it
            raise AssertionError
        assert time.monotonic() - t < 0.5


@pytest.mark.parametrize("words,text,fit", [("caves", "A cave", 1), ("photosynthesis plants", "photosynthetic plant", 1), ("what is a cave", "cave", 1), ("iron age", "iron", 0.5), ("cat", "category", 0), ("", "x", 0),
                                            ("кошки", "Кошки", 1)])
def test_how_well_it_fits(words, text, fit):
    assert library.share(library.terms(words), text) == fit
