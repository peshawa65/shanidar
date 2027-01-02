"""Opens one page. What keeps this safe, for the computer it runs on and for the sites:

  * only https, the usual port, and public addresses (publicnet.py). Checked again at each redirect, at the moment of connecting
  * robots.txt is respected, one connection at a time for each site
  * no cookies, no scripts, no sign-in, no proxy. We say who we are: the program's public address, nothing about the person
  * at most MAX_BYTES after unpacking, and an end for everything together, also for a site that sends one byte at a time (Line)
The text is taken out in another process (read.py)."""
import importlib.metadata
import ipaddress
import json
import ssl
import threading
import time
import zlib
from dataclasses import dataclass
from http.cookiejar import CookieJar, DefaultCookiePolicy

import certifi
import httpcore
import httpx

from shanidar import publicnet
from shanidar.web import read, robots

try:
    VERSION = importlib.metadata.version("shanidar")
except importlib.metadata.PackageNotFoundError:
    VERSION = "0"
AGENT = f"shanidar/{VERSION} (+https://github.com/peshawa65/shanidar)"
MAX_BYTES = 2_000_000
MAX_URL = 2000
REDIRECTS = 5
PAGE_S = 10.0
LOOK_S = 0.25
ROBOTS_KEEP_S, ROBOTS_SITES = 24 * 3600.0, 100          # the rules of one hostile site can take a megabyte
KINDS = {"text/html": "html", "application/xhtml+xml": "html", "text/plain": "text", "application/pdf": "pdf"}
CONTEXT = ssl.create_default_context(cafile=certifi.where())


class Unread(Exception):
    """This page wasn't read. `why`: address | private | robots | kind | size | slow | busy | unreachable | status | empty | unreadable"""

    def __init__(self, why: str, wait: float | None = None):
        super().__init__(why)
        self.why, self.wait = why, wait              # wait: so many seconds, says the site


@dataclass(frozen=True)
class Page:
    url: str                                         # where it really was, after redirects
    title: str
    text: str
    cut: bool = False                                # there was more


class Line:
    """All connections made for one thing, with one end. At the end, or with cut(), they are shut down from outside: a limit for each read alone would never
    end a site that keeps sending a little."""

    def __init__(self, seconds: float):
        self.end, self.over = time.monotonic() + seconds, False
        self._lock, self._held = threading.Lock(), []
        self._timer = threading.Timer(seconds, self.cut)
        self._timer.daemon = True
        self._timer.start()

    def left(self) -> float:
        """Seconds. Raises if there are none."""
        left = self.end - time.monotonic()
        if self.over or left <= 0:
            raise Unread("slow")
        return left

    def hold(self, sock) -> None:
        twin = sock.dup()                            # the same connection: it stays ours when TLS takes the first one over
        with self._lock:
            self._held.append(twin)
        if self.over:
            self.cut()

    def cut(self) -> None:
        self.over = True
        self._let_go(True)

    def _let_go(self, shut: bool) -> None:
        with self._lock:
            held, self._held = self._held, []
        for s in held:
            try:
                if shut:
                    s.shutdown(2)
            except OSError:
                pass
            s.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._timer.cancel()
        self._let_go(False)


class _Stream(httpcore.NetworkStream):
    """Waits in short pieces: shutting a connection down doesn't wake a read that already waits, on Windows."""

    def __init__(self, inner: httpcore.NetworkStream, line: Line):
        self.inner, self.line = inner, line

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        end = time.monotonic() + (PAGE_S if timeout is None else timeout)
        while True:
            try:
                return self.inner.read(max_bytes, min(LOOK_S, self.line.left()))
            except httpcore.ReadTimeout:
                if time.monotonic() > end:
                    raise

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        self.inner.write(buffer, self.line.left())

    def close(self) -> None:
        self.inner.close()

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        return _Stream(self.inner.start_tls(ssl_context, server_hostname, self.line.left()), self.line)

    def get_extra_info(self, info: str):
        return self.inner.get_extra_info(info)


class _Backend(publicnet.PublicOnly):
    def __init__(self, line: Line):
        super().__init__()
        self.line = line

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        stream = super().connect_tcp(host, port, min(timeout or PAGE_S, self.line.left()), local_address, socket_options)
        try:
            self.line.hold(stream.get_extra_info("socket"))
            self.line.left()
        except BaseException:
            stream.close()
            raise
        return _Stream(stream, self.line)


def _client(line: Line) -> httpx.Client:
    transport = httpx.HTTPTransport(verify=CONTEXT, trust_env=False)
    transport._pool = httpcore.ConnectionPool(ssl_context=CONTEXT, network_backend=_Backend(line), max_connections=1)
    return httpx.Client(transport=transport, trust_env=False, follow_redirects=False, cookies=CookieJar(DefaultCookiePolicy(allowed_domains=[])),
                        headers={"User-Agent": AGENT, "Accept-Encoding": "gzip"}, timeout=PAGE_S)


def address(url: str, base: httpx.URL | None = None) -> httpx.URL:
    """An address we would open. Nothing but https, a name with a dot, and the usual port."""
    try:
        u = base.join(url) if base is not None else httpx.URL(url)
        if len(str(u)) > MAX_URL or u.scheme != "https" or u.userinfo or u.port is not None or "." not in u.host.strip("."):
            raise Unread("address")
    except (httpx.InvalidURL, UnicodeError, ValueError, TypeError):
        raise Unread("address") from None
    try:
        ipaddress.ip_address(u.host)
    except ValueError:
        return u.copy_with(fragment=None)
    raise Unread("address")                          # a bare number: no site of the kind we look for


def _unpacked(r: httpx.Response, limit: int, line: Line) -> tuple[bytes, bool]:
    """(what came, is there more?). Unpacked piece by piece, so a small file can't grow without end."""
    how, out = r.headers.get("content-encoding", "").strip().lower(), bytearray()
    if how not in ("", "identity", "gzip", "x-gzip"):
        raise Unread("kind")
    z = zlib.decompressobj(31) if "gzip" in how else None
    for raw in r.iter_raw(65536):
        line.left()
        out += z.decompress(raw, limit + 1 - len(out)) if z else raw
        if len(out) > limit:
            return bytes(out[:limit]), True
    line.left()
    return bytes(out), False


def _wait(r: httpx.Response) -> float | None:
    s = r.headers.get("retry-after", "")
    return float(s) if s.isdigit() and len(s) < 6 else None


class Fetcher:
    """Keep one: it remembers what sites allow."""

    def __init__(self):
        self._rules: dict[str, tuple[float, list | None]] = {}              # site -> (until, rules; None: nothing may be opened)
        self._lock, self._sites = threading.Lock(), {}

    def _get(self, url: httpx.URL, line: Line, limit: int, accept: str, may=None, no_errors: bool = True):
        """(address, answer, data, was there more) after at most REDIRECTS redirects. `may` is asked before each address is opened."""
        try:
            with _client(line) as http:
                for _ in range(REDIRECTS + 1):
                    if may:
                        may(url)
                    with http.stream("GET", url, headers={"Accept": accept}, timeout=line.left()) as r:
                        if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("location"):
                            url = address(r.headers["location"], url)
                            continue
                        if r.status_code in (429, 503) and no_errors:
                            raise Unread("busy", _wait(r))
                        if r.status_code != 200:
                            if no_errors:
                                raise Unread("status")
                            return url, r, b"", False
                        return (url, r, *_unpacked(r, limit, line))
                raise Unread("status")                           # round and round
        except publicnet.Private:
            raise Unread("private") from None
        except (publicnet.Refused, httpx.HTTPError, httpx.InvalidURL, httpcore.NetworkError, zlib.error, OSError, UnicodeError) as e:
            raise Unread("slow" if line.over or isinstance(e, httpx.TimeoutException) else "unreachable") from None

    # ---------- robots.txt ----------
    def _allowed(self, url: httpx.URL, line: Line) -> None:
        with self._lock:
            until, rules = self._rules.get(url.host, (0.0, None))
        if time.monotonic() > until:
            until, rules = time.monotonic() + ROBOTS_KEEP_S, None
            # if this can't be asked, the page isn't opened either (RFC 9309), and the reason is the same
            _, r, data, _ = self._get(url.copy_with(raw_path=b"/robots.txt"), line, robots.MAX_BYTES, "text/plain", no_errors=False)
            if r.status_code == 200:
                rules = robots.parse(data.decode("utf-8", "replace"))
            elif 300 <= r.status_code < 500 and r.status_code != 429:
                rules = []                                       # there is none
            else:
                until = time.monotonic() + 600                   # the site has trouble: nothing now, and we ask again later
            with self._lock:
                while len(self._rules) >= ROBOTS_SITES:
                    del self._rules[next(iter(self._rules))]
                self._rules[url.host] = (until, rules)
        if rules is None or not robots.allowed(rules, url.raw_path.decode("ascii", "replace")):
            raise Unread("robots")

    # ---------- what the others use ----------
    def _turn(self, host: str, line: Line):
        """One at a time for each site."""
        with self._lock:
            if len(self._sites) > 1000:
                self._sites = {h: k for h, k in self._sites.items() if k.locked()}
            lock = self._sites.setdefault(host, threading.Lock())
        if not lock.acquire(timeout=line.left()):
            raise Unread("slow")
        return lock

    def page(self, url: str, line: Line | None = None) -> Page:
        """Only call this with an address a search returned. Otherwise a page could make us open an address with words of the person in it."""
        if line is None:
            with Line(PAGE_S) as line:
                return self.page(url, line)
        u = address(url)
        lock = self._turn(u.host, line)
        try:
            where, r, data, more = self._get(u, line, MAX_BYTES, ", ".join(KINDS), may=lambda a: self._allowed(a, line))
        finally:
            lock.release()
        kind, _, rest = r.headers.get("content-type", "").partition(";")
        kind = KINDS.get(kind.strip().lower())
        if kind is None:
            raise Unread("kind")
        if kind == "pdf" and more:
            raise Unread("size")                                 # half a PDF can't be read
        charset = rest.lower().partition("charset=")[2].split(";")[0].strip(" \"'")
        try:
            title, text, cut = read.apart(kind, charset, data, line.left())
        except read.Failed as e:
            raise Unread(str(e)) from None
        return Page(str(where), title or where.host, text, more or cut)

    def api(self, url: str, line: Line, limit: int = MAX_BYTES) -> bytes:
        """For the addresses of a service that are made for programs (library.py). robots.txt isn't about those."""
        return self._get(address(url), line, limit, "application/json, application/atom+xml")[2]

    def api_json(self, url: str, line: Line) -> dict:
        try:
            out = json.loads(self.api(url, line))
        except (ValueError, RecursionError):
            raise Unread("unreadable") from None
        if not isinstance(out, dict):
            raise Unread("unreadable")
        return out
