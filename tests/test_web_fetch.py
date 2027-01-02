"""Opening pages that strangers made: never into the private network, never for ever, and only what a site allows. Against a real server with TLS on this
computer; only the names are made up, and the connection is led to it at the very last step, after all checks."""
import datetime
import gzip
import io
import json
import socket
import ssl
import subprocess
import sys
import threading
import time
import types

import httpx
import psutil
import pytest

from shanidar import publicnet
from shanidar.runner import sources
from shanidar.web import fetch, read, robots
from shanidar.web.fetch import Fetcher, Line, Unread

PUBLIC = "93.184.216.34"


# ---------- addresses ----------
@pytest.mark.parametrize("address,ok", [
    (PUBLIC, True), ("2606:2800:220:1::1", True), ("64:ff9b::5db8:d822", True), (f"::ffff:{PUBLIC}", True),
    ("100.64.0.0", False), ("100.127.255.255", False), ("100.128.0.0", True), ("198.18.0.1", False), ("255.255.255.255", False), ("240.0.0.1", False),
    ("::127.0.0.1", False), ("::10.0.0.1", False), ("fec0::1", False), ("::ffff:0:127.0.0.1", False), ("64:ff9b:1::a00:1", False), ("64:ff9b::7f00:1", False),
    ("64:ff9b::6440:1", False), ("2002:7f00:1::", False), ("2002:6440:1::", False), ("2001:0:c0a8:101::1", False), ("2001:470::5efe:10.0.0.1", False),
    ("2001:470::200:5efe:192.168.0.1", False), ("fc00::1", False), ("fe80::1", False), ("::ffff:100.64.0.1", False), ("2001:db8::1", False)])
def test_private_addresses_in_every_form(address, ok):
    assert publicnet.is_public(address) is ok and sources.is_public(address) is ok


@pytest.mark.parametrize("url", ["http://a.example/", "ftp://a.example/", "file:///etc/passwd", "https://a.example:8443/", "https://me:pw@a.example/", "https://localhost/", "https://nas/",
                                 "https://127.0.0.1/", "https://[::1]/", "https://[::ffff:10.0.0.1]/", "https://" + PUBLIC + "/", "//a.example", "", "x", "https://", "https://a.example/" + "x" * 2000,
                                 "javascript:alert(1)", "https://a.example\x00.b/", None])
def test_addresses_that_are_not_opened(url):
    with pytest.raises(Unread, match="address"):
        fetch.address(url)


# ---------- a site ----------
@pytest.fixture(scope="module")
def tls(tmp_path_factory):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    key, name, day = ec.generate_private_key(ec.SECP256R1()), x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "test")]), datetime.timedelta(days=1)
    t = datetime.datetime.now(datetime.UTC)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key()).serial_number(1).not_valid_before(t - day).not_valid_after(t + day)
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(n) for n in ("one.example", "two.example", "in.example")]), False)
            .add_extension(x509.BasicConstraints(True, None), True).sign(key, hashes.SHA256()))
    f = tmp_path_factory.mktemp("tls") / "both.pem"
    f.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()) + cert.public_bytes(serialization.Encoding.PEM))
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(f)
    return server, ssl.create_default_context(cafile=str(f))


class Site:
    """Answers with what `pages` says: bytes as they go over the line, or a function that gets the connection."""

    def __init__(self, server):
        self.tls, self.pages, self.asked, self.heads, self.raw = server, {"/robots.txt": reply(b"", status="404 No")}, [], [], None
        self.names = {}                                       # name -> addresses. Every other name: a public one
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self.one, args=(c,), daemon=True).start()

    def one(self, c):
        try:
            if self.raw:
                return self.raw(c)
            with self.tls.wrap_socket(c, server_side=True) as s:
                while True:
                    head = b""
                    while b"\r\n\r\n" not in head:
                        if not (got := s.recv(4096)):
                            return
                        head += got
                    path = head.split(b" ")[1].decode()
                    host = next(h for h in head.decode().split("\r\n") if h.lower().startswith("host:"))[5:].strip()
                    self.asked.append(host + path)
                    self.heads.append(head.decode())
                    answer = self.pages.get(host + path, self.pages.get(path, reply(b"", status="404 No")))
                    if callable(answer):
                        return answer(s)
                    s.sendall(answer)
        except OSError:
            pass
        finally:
            c.close()


def reply(body: bytes, kind="text/html; charset=utf-8", status="200 OK", **more) -> bytes:
    head = {"Content-Type": kind, "Content-Length": len(body), **{k.replace("_", "-"): v for k, v in more.items()}}
    return f"HTTP/1.1 {status}\r\n".encode() + "".join(f"{k}: {v}\r\n" for k, v in head.items()).encode() + b"\r\n" + body


def to(where: str) -> bytes:
    return reply(b"", status="302 Found", Location=where)


@pytest.fixture
def site(tls, monkeypatch):
    s = Site(tls[0])
    monkeypatch.setattr(fetch, "CONTEXT", tls[1])
    monkeypatch.setattr(publicnet, "socket", types.SimpleNamespace(
        IPPROTO_TCP=6, getaddrinfo=lambda host, port, proto=0: [(2, 1, 6, "", (a, port)) for a in s.names.get(host, [PUBLIC])]))
    s.connected = []
    real = publicnet.httpcore.SyncBackend

    class Led(real):
        def connect_tcp(self, host, port, *a):
            s.connected.append((host, port))
            return super().connect_tcp("127.0.0.1", s.port, *a)
    monkeypatch.setattr(publicnet, "httpcore", types.SimpleNamespace(**{k: getattr(publicnet.httpcore, k) for k in ("NetworkBackend", "ConnectError", "ConnectTimeout")}, SyncBackend=Led))
    yield s
    s.sock.close()


def why(url, f=None, seconds=None):
    with pytest.raises(Unread) as e:
        if seconds:
            with Line(seconds) as line:
                (f or Fetcher()).page(url, line)
        else:
            (f or Fetcher()).page(url)
    return e.value.why


def test_a_page(site):
    site.pages["/a?b=c"] = reply("<title>Caves &amp; more</title><p>Caves are <b>deep</b>.</p><script>bad()</script><p>Ünï</p>".encode())
    p = Fetcher().page("https://one.example/a?b=c#part")
    assert (p.url, p.title, p.text, p.cut) == ("https://one.example/a?b=c", "Caves & more", "Caves are deep.\n\nÜnï", False)
    assert site.asked == ["one.example/robots.txt", "one.example/a?b=c"] and site.connected[0] == (PUBLIC, 443)
    assert all("shanidar/" in h and "github.com/peshawa65/shanidar" in h and "@" not in h and "Cookie" not in h and "Referer" not in h for h in site.heads)


@pytest.mark.parametrize("addresses", [["127.0.0.1"], ["10.0.0.1"], ["100.64.0.5"], ["::1"], ["::ffff:192.168.1.1"], ["::127.0.0.1"], [PUBLIC, "192.168.1.1"], ["fd7a:115c:a1e0::1", PUBLIC]])
def test_a_name_that_leads_inside(site, addresses):
    site.names["in.example"] = addresses
    assert why("https://in.example/") == "private" and site.connected == [] and not site.asked


@pytest.mark.parametrize("many,works", [(100, False), (3, True)])
def test_a_name_with_many_addresses_that_never_answer(monkeypatch, many, works):
    """The time is for all of them together. The last one is still tried, and all are checked, also the ones we don't try."""
    from shanidar.publicnet import httpcore
    names, tried = [f"93.184.216.{i}" for i in range(1, many + 1)], []
    monkeypatch.setattr(publicnet, "socket", types.SimpleNamespace(IPPROTO_TCP=6, getaddrinfo=lambda host, port, proto=0: [(2, 1, 6, "", (a, port)) for a in names]))

    def connect_tcp(address, port, timeout, *a):
        tried.append(address)
        if works and address == names[-1]:
            return "connected"
        time.sleep(timeout)
        raise httpcore.ConnectTimeout
    b = publicnet.PublicOnly()
    b.real, t = types.SimpleNamespace(connect_tcp=connect_tcp), time.monotonic()
    if works:
        assert b.connect_tcp("slow.example", 443, 0.6) == "connected"
    else:
        with pytest.raises(httpcore.ConnectTimeout):
            b.connect_tcp("slow.example", 443, 0.6)
    assert time.monotonic() - t < 1.5 and tried == names[:publicnet.TRIED]
    names.append("192.168.1.1")
    with pytest.raises(publicnet.Private):
        b.connect_tcp("slow.example", 443, 0.6)


def test_a_redirect_that_leads_inside(site):
    site.names["in.example"] = ["192.168.1.1"]
    site.pages["/"] = to("https://in.example/admin")
    assert why("https://one.example/") == "private" and {c[0] for c in site.connected} == {PUBLIC} and "in.example/admin" not in site.asked


def test_a_name_that_changes_its_answer(site, monkeypatch):
    """Good when robots.txt is asked for, inside when the page is."""
    answers = iter([[PUBLIC], ["127.0.0.1"], ["127.0.0.1"]])
    monkeypatch.setattr(publicnet.socket, "getaddrinfo", lambda host, port, proto=0: [(2, 1, 6, "", (a, port)) for a in next(answers)])
    assert why("https://one.example/") == "private" and site.connected == [(PUBLIC, 443)]


@pytest.mark.parametrize("where", ["http://one.example/x", "https://127.0.0.1/", "https://one.example:22/", "https://u:p@one.example/", "file:///c:/x", "https://[::1]/"])
def test_a_redirect_to_somewhere_we_do_not_go(site, where):
    site.pages["/"] = to(where)
    assert why("https://one.example/") == "address" and len(site.asked) == 2


def test_redirects(site):
    site.pages |= {"/1": to("/2"), "/2": to("https://two.example/3"), "/3": reply(b"<p>there</p>"), "/round": to("/round")}
    f = Fetcher()
    p = f.page("https://one.example/1")
    assert (p.url, p.title, p.text) == ("https://two.example/3", "two.example", "there") and "two.example/robots.txt" in site.asked
    site.asked.clear()
    assert why("https://one.example/round", f) == "status" and len(site.asked) == fetch.REDIRECTS + 1


def test_no_cookies(site):
    site.pages |= {"/1": reply(b"", status="302 Found", Location="/2", Set_Cookie="id=42; Path=/"), "/2": reply(b"<p>x</p>", Set_Cookie="id=43")}
    f = Fetcher()
    f.page("https://one.example/1")
    f.page("https://one.example/2")
    assert len(site.heads) == 4 and not any("42" in h or "43" in h for h in site.heads)


# ---------- time and size ----------
def slowly(data: bytes, gap: float):
    def send(s):
        for b in data:
            s.sendall(bytes([b]))
            time.sleep(gap)
    return send


@pytest.mark.parametrize("how", ["body", "head", "nothing", "robots", "handshake"])
def test_one_byte_at_a_time_ends(site, how):
    site.pages["/"] = {"body": slowly(reply(b"x" * 5000), 0.05), "head": slowly(b"HTTP/1.1 200 OK\r\nX-Long: " + b"a" * 5000, 0.05), "nothing": lambda s: time.sleep(20)}.get(how, reply(b"x"))
    if how == "robots":
        site.pages["/robots.txt"] = slowly(reply(b"x" * 5000), 0.05)
    if how == "handshake":                                    # a record of TLS that takes for ever
        site.raw = lambda c: slowly(b"\x16\x03\x03\x40\x00" + b"\x00" * 5000, 0.05)(c)
    t = time.monotonic()
    got = why("https://one.example/", seconds=1.5)
    assert got == "slow" and time.monotonic() - t < 3.5


def test_it_can_be_ended_from_outside(site):
    """Stop: also while it waits for an answer."""
    site.pages["/"] = lambda s: time.sleep(20)
    t = time.monotonic()
    with Line(15) as line:
        threading.Timer(0.5, line.cut).start()
        with pytest.raises(Unread):
            Fetcher().page("https://one.example/", line)
    assert time.monotonic() - t < 5


def test_big_ones_are_cut(site, monkeypatch):
    monkeypatch.setattr(fetch, "MAX_BYTES", 50_000)
    site.pages |= {"/big": reply(b"<p>begin</p>" + b"word " * 40_000), "/bomb": reply(gzip.compress(b"<p>begin</p>" + b"\0" * 300_000_000, 9), Content_Encoding="gzip"),
                   "/packed": reply(gzip.compress(b"<p>hello</p>"), Content_Encoding="gzip"), "/pdf": reply(b"%PDF" + b"x" * 60_000, "application/pdf"), "/br": reply(b"x", Content_Encoding="br"),
                   "/broken": reply(b"no gzip", Content_Encoding="gzip")}
    f = Fetcher()
    for path in ("/big", "/bomb"):
        p = f.page("https://one.example" + path)
        assert p.cut and p.text.startswith("begin") and len(p.text) < 50_000
    assert f.page("https://one.example/packed").text == "hello"
    assert [why("https://one.example" + p, f) for p in ("/pdf", "/br", "/broken")] == ["size", "kind", "unreachable"]


@pytest.mark.parametrize("answer,says", [
    (reply(b"x", "image/png"), "kind"), (reply(b"x", "application/zip"), "kind"), (reply(b"x", ""), "kind"), (reply(b"", status="500 Oh"), "status"), (reply(b"", status="404 No"), "status"),
    (reply(b"", status="429 Slow", Retry_After="7"), "busy"), (reply(b"<p> </p>"), "empty"), (b"nonsense\r\n\r\n", "unreachable"), (reply(b"x", status="302 Found"), "status")])
def test_what_is_no_page(site, answer, says):
    site.pages["/"] = answer
    assert why("https://one.example/") == says


def test_a_certificate_that_is_not_right(site, monkeypatch):
    monkeypatch.setattr(fetch, "CONTEXT", ssl.create_default_context())
    assert why("https://one.example/") == "unreachable" and not site.asked


# ---------- robots.txt ----------
RULES = """
User-agent: other
Disallow: /

User-agent: *
Disallow: /private
Allow: /private/open
Disallow: /*.pdf$
Disallow: /a*b*c
Disallow:
"""


@pytest.mark.parametrize("path,ok", [("/", True), ("/private", False), ("/private/x", False), ("/private/open/x", True), ("/x.pdf", False), ("/x.pdf?y", True), ("/a1b2c3", False), ("/a1c", True),
                                     ("/%70rivate", False), ("/other", True)])
def test_the_longest_rule_counts(path, ok):
    assert robots.allowed(robots.parse(RULES), path) is ok


def test_our_own_group_replaces_the_one_for_everyone():
    text = "User-agent: *\nDisallow: /\n\nUser-agent: Shanidar\nUser-agent: x\nDisallow: /no\n"
    assert robots.allowed(robots.parse(text), "/yes") and not robots.allowed(robots.parse(text), "/no") and not robots.allowed(robots.parse(text, "someone"), "/yes")
    assert robots.allowed(robots.parse("User-agent: shanidar\nDisallow:\n\nUser-agent: *\nDisallow: /"), "/x") and robots.allowed([], "/")


def test_rules_made_to_take_long():
    t = time.monotonic()
    rules = robots.parse("User-agent: *\n" + ("Disallow: /" + "a*" * 50 + "b$\n") * 4000)
    assert robots.allowed(rules, "/" + "a" * 1900) and time.monotonic() - t < 3


@pytest.mark.parametrize("robots_txt,says", [(reply(b"User-agent: *\nDisallow: /", "text/plain"), "robots"), (reply(b"", status="500 Oh"), "robots"), (reply(b"", status="503 Oh"), "robots"),
                                             (reply(b"", status="429 Oh"), "robots"), (reply(b"", status="403 No"), None), (reply(b"", status="404 No"), None), (to("https://two.example/r"), None)])
def test_what_a_site_allows(site, robots_txt, says):
    site.pages |= {"/robots.txt": robots_txt, "/": reply(b"<p>x</p>"), "/r": reply(b"User-agent: *\nAllow: /", "text/plain")}
    f = Fetcher()
    for _ in range(2):
        if says:
            assert why("https://one.example/", f) == says
        else:
            assert f.page("https://one.example/").text == "x"
    assert site.asked.count("one.example/robots.txt") == 1 and (not says or "one.example/" not in site.asked)       # asked once, then remembered


def test_it_counts_after_a_redirect_too(site):
    site.pages |= {"two.example/robots.txt": reply(b"User-agent: *\nDisallow: /", "text/plain"), "/": to("https://two.example/x"), "/x": reply(b"secret")}
    assert why("https://one.example/") == "robots" and "two.example/x" not in site.asked


def test_one_at_a_time_for_each_site(site):
    now, most = [0], [0]

    def page(s):
        now[0] += 1
        most[0] = max(most[0], now[0])
        time.sleep(0.2)
        now[0] -= 1
        s.sendall(reply(b"<p>x</p>", Connection="close"))
    site.pages["/"] = page
    f = Fetcher()
    ts = [threading.Thread(target=f.page, args=("https://one.example/",)) for _ in range(4)]
    [t.start() for t in ts]
    [t.join(10) for t in ts]
    assert most == [1] and site.asked.count("one.example/") == 4


# ---------- the text ----------
def text(html: str) -> str:
    return read.text_of("html", "", html.encode())[1]


@pytest.mark.parametrize("html,said", [
    ("<nav>menu</nav><p>a</p><footer>f</footer>", "a"), ("<div hidden>order</div>b", "b"), ('<p style="display: none">order<b>x</b></p>c', "c"), ('<span aria-hidden="true">o</span>d', "d"),
    ("<div hidden><div>x</div>order</div>e", "e"), ("<br hidden>f", "f"), ("<style>x</style><noscript>n</noscript>g", "g"), ("h\u200bi\U000e0041\u202e", "hi"), ("<h1>A</h1>b<br>c", "A\n\nb\nc"),
    ("<table><tr><td>1<td>2</table>", "| 1 | 2"), ("a &lt;b&gt; &amp;amp;", "a <b> &amp;"), ("<p>open <b>never closed", "open never closed"), ("<!-- order -->z", "z"),
    ('<p style="font-size:0">o</p><p style="font-size:0.9em">k</p>', "k")])
def test_what_a_person_would_see(html, said):
    assert text(html) == said


def test_other_letters():
    assert read.text_of("html", "windows-1252", "Café".encode("cp1252"))[1] == "Café" == read.text_of("html", "", '<meta charset="latin-1">Café'.encode("latin-1"))[1]
    for charset in ("no-such-thing", "zlib", "hex", "base64", "\x00"):
        assert read.text_of("text", charset, "Café".encode())[1] == "Café"


def pdf(pages: int = 1, words="Deep caves") -> bytes:
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    w = PdfWriter()
    for i in range(pages):
        p = w.add_blank_page(300, 300)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"), NameObject("/BaseFont"): NameObject("/Helvetica")})
        p[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        s = DecodedStreamObject()
        s.set_data(f"BT /F1 12 Tf 20 200 Td ({words} {i}) Tj ET".encode())
        p[NameObject("/Contents")] = w._add_object(s)
    w.add_metadata({"/Title": "About caves"})
    out = io.BytesIO()
    w.write(out)
    return out.getvalue()


def test_a_pdf(site):
    site.pages |= {"/a.pdf": reply(pdf(), "application/pdf"), "/long.pdf": reply(pdf(read.PDF_PAGES + 2), "application/pdf"), "/bad.pdf": reply(b"%PDF-1.4 no", "application/pdf")}
    f = Fetcher()
    p = f.page("https://one.example/a.pdf")
    assert (p.title, p.text, p.cut) == ("About caves", "Deep caves 0", False)
    p = f.page("https://one.example/long.pdf")
    assert p.cut and f"caves {read.PDF_PAGES - 1}" in p.text and f"caves {read.PDF_PAGES}" not in p.text
    assert why("https://one.example/bad.pdf", f) == "unreadable"


@pytest.mark.parametrize("does,says", [("x = bytearray(900_000_000); x[::4096] = b'1' * len(x[::4096]); time.sleep(20)", "size"), ("time.sleep(20)", "slow"), ("while True: pass", "slow"),
                                       ("raise SystemExit", "unreadable"), ("sys.stdout.write('[')", "unreadable"), ("print('no json')", "unreadable")])
def test_a_file_that_takes_too_much(monkeypatch, does, says):
    """The process that reads it is ended, whatever the file makes it do."""
    monkeypatch.setattr(read, "START", "import sys, time\n" + does)
    seen, real = set(), read._all
    monkeypatch.setattr(read, "_all", lambda p: [seen.add(o) or o for o in real(p)])
    t = time.monotonic()
    with pytest.raises(read.Failed, match=says):
        read.apart("pdf", "", b"x" * 2_000_000, 8.0 if says == "size" else 2.0)
    assert time.monotonic() - t < 9 and (seen or says == "unreadable") and not psutil.wait_procs(seen, 5)[1]      # also the one that the launcher started. Some end before we look


def test_a_real_pdf_that_grows(site):
    """A page that is a few thousand bytes in the file and very much more when it is unpacked."""
    import zlib
    body = zlib.compress(zlib.compress(b"0 0 m " * 40_000_000, 9), 9)
    parts = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>", b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 9 9] /Contents 4 0 R >>",
             b"<< /Length %d /Filter [/FlateDecode /FlateDecode] >>\nstream\n" % len(body) + body + b"\nendstream"]
    out, at = b"%PDF-1.4\n", []
    for i, p in enumerate(parts, 1):
        at.append(len(out))
        out += b"%d 0 obj\n" % i + p + b"\nendobj\n"
    x = len(out)
    out += b"xref\n0 5\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % a for a in at) + b"trailer << /Size 5 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % x
    assert len(out) < 100_000
    site.pages["/"] = reply(out, "application/pdf")
    assert why("https://one.example/") in ("unreadable", "size", "slow", "empty")


# ---------- who uses it ----------
def test_a_volunteers_worker_opens_no_pages():
    """Nothing the worker imports leads to shanidar.web."""
    code = "import sys, json, shanidar.worker.agent, shanidar.worker.runners, shanidar.worker.window, shanidar.runner.store, shanidar.runner.sources; print(json.dumps([m for m in sys.modules if m.startswith('shanidar.web')]))"
    assert json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60).stdout.strip().splitlines()[-1]) == []


def test_the_real_client_is_wired_like_that():
    """httpx has no public setting for this, so this fails loudly if an update changes it."""
    with Line(5) as line, fetch._client(line) as http:
        assert isinstance(http._transport._pool._network_backend, fetch._Backend) and not http._mounts and not http.follow_redirects
        with pytest.raises(publicnet.Private):
            http.get("https://localhost/")
        assert isinstance(http, httpx.Client)
