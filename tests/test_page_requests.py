"""The web page asks nobody but its own server for anything: no fonts, scripts, pictures or counters from elsewhere. Otherwise a stranger's
server would learn who uses Shanidar and when, even for a chat with a model on someone's own PC."""
import re

import pytest
from fastapi.testclient import TestClient

from shanidar.coordinator.app import STATIC, create_app

PAGES = [STATIC / "index.html", *(STATIC.parents[2] / "desktop" / "ui").glob("*.*")]
# whatever makes a browser fetch something by itself. An ordinary link (<a href>) loads nothing until someone clicks it
LOADS = [r"""<(?:link|script|img|iframe|source|video|audio|embed|object|track|input|image|use)\b[^>]*?\s(?:href|src|srcset|data|poster|xlink:href)\s*=\s*["']?([^"'\s>]+)""",
         r"""url\(\s*["']?([^"')]+)""", r"""@import\s+(?:url\()?["']?([^"')\s;]+)""",
         r"""\b(?:fetch|api|importScripts|import|EventSource|WebSocket|Worker|sendBeacon)\(\s*["'`]([^"'`]+)""",
         r"""\.open\(\s*["'][A-Z]+["']\s*,\s*["'`]([^"'`]+)""", r"""\.(?:src|href)\s*=\s*["'`]([^"'`]+)"""]


def outside(text: str) -> list[str]:
    asked = [m for pattern in LOADS for m in re.findall(pattern, text, re.I)]
    return [a for a in asked if re.match(r"(?:[a-z][a-z0-9+.-]*:)?//", a, re.I)]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_a_page_names_no_other_address_to_load_from(page):
    text = page.read_text(encoding="utf-8")
    assert outside(text) == []
    assert "preconnect" not in text and "dns-prefetch" not in text


@pytest.mark.parametrize("bad", ['<link rel="stylesheet" href="https://fonts.example/css">', "<script async src=//cdn.example/x.js></script>",
                                 "a{background:url('https://x.example/a.png')}", '@import "https://x.example/a.css";', "fetch('https://x.example/count')",
                                 "img.src = `https://x.example/${id}`", "new WebSocket('wss://x.example')"])
def test_this_check_would_notice(bad):
    assert outside(bad)


def test_the_browser_is_told_to_refuse_other_addresses_and_the_fonts_are_here(tmp_path):
    with TestClient(create_app(tmp_path, sweep=False)) as c:
        r = c.get("/")
        rules = {k: v for k, *v in (x.split() for x in r.headers["content-security-policy"].split(";"))}
        assert rules["connect-src"] == ["'self'"] and set(rules["default-src"]) == {"'self'", "'unsafe-inline'", "data:", "blob:"}
        assert not [k for k in rules if k.endswith("-src") and k not in ("default-src", "connect-src", "object-src")]      # no exception for anything
        named = re.findall(r"url\(/fonts/([^)]+)\)", r.text)
        assert len(named) == 21 and set(named) == {p.name for p in (STATIC / "fonts").glob("*.woff2")}
        for n in named:
            f = c.get(f"/fonts/{n}")
            assert f.content[:4] == b"wOF2" and f.headers["content-type"] == "font/woff2" and "immutable" in f.headers["cache-control"]
        assert "SIL Open Font License" in c.get("/fonts/OFL-Archivo.txt").text and "SIL Open Font License" in c.get("/fonts/OFL-IBM-Plex.txt").text
        assert c.get("/fonts/nope.woff2").status_code == 404 and c.get("/fonts/..%2Findex.html").status_code == 404
