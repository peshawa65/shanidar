"""This PC's own models for the assistant, inside this program: no server, no key, nothing leaves the PC.

The assistant speaks to a gateway (/v1/chat/completions). `Here` answers these calls itself, with Shanidar's own engine (runner/). It opens no port:
llama-server's own one is on 127.0.0.1 and wants a key that is made new at every start (runner/engine.py)."""
import contextlib
import json
import queue
import threading

import httpx

from shanidar import plain

MAX_TOKENS = 4096                       # for one answer, as on a worker


def waited_for(items):
    """The items of an iterator that may be silent for long (a model that thinks), read in another thread. Windows handles Ctrl+C only between two
    steps of the program, never while it waits for the network: this way there is a step every tenth of a second."""
    got: queue.Queue = queue.Queue()

    def read():
        try:
            for x in items:
                got.put((x, None))
            got.put((None, StopIteration()))
        except BaseException as e:
            got.put((None, e))
    threading.Thread(target=read, daemon=True).start()
    while True:
        try:
            x, end = got.get(timeout=0.1)
        except queue.Empty:
            continue
        if isinstance(end, StopIteration):
            return
        if end is not None:
            raise end
        yield x


class _Answer(httpx.SyncByteStream):
    """llama-server's stream, passed on. Closing it early (Ctrl+C) closes the connection, and that stops the model."""

    def __init__(self, use, client, resp, ctx):
        self.use, self.client, self.resp, self.ctx = use, client, resp, ctx

    def __iter__(self):
        yield f"data: {json.dumps({'choices': [], 'shanidar': {'context': self.ctx}})}\n\n".encode()
        yield from waited_for(self.resp.iter_bytes())

    def close(self) -> None:
        use, self.use = self.use, None
        if use is not None:
            self.resp.close()
            self.client.close()
            use.__exit__(None, None, None)


def elsewhere(model: str) -> bool:
    """A model of a group or a provider, by its full name."""
    return "/" in model and not model.startswith(("local/", "hf.co/", "file/"))


def _through_the_group(request: httpx.Request, model: str) -> httpx.Response:
    """The person chose a model of their group with /model, and agreed that the conversation leaves this PC. Nothing else ever comes here."""
    from shanidar.cli import account, start
    url = account.where(None)
    key = account.key_for(url)
    if not key:
        return _error(401, start.SIGN_IN)
    client = httpx.Client(timeout=httpx.Timeout(600, connect=10))
    try:
        ask = client.build_request("POST", f"{url.rstrip('/')}/v1/chat/completions", content=request.content,
                                   headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        resp = next(waited_for(client.send(ask, stream=True) for _ in (1,)))
    except BaseException as ex:
        client.close()
        if isinstance(ex, (httpx.HTTPError, httpx.InvalidURL)):
            return _error(503, f"{plain.exact(url)} can't be reached, so {plain.exact(model)} can't answer. With /model you can go back to a model on this PC")
        raise
    if resp.is_redirect:
        resp.close()
        client.close()
        return _error(502, account.sent_on(url))
    return httpx.Response(resp.status_code, headers={"content-type": resp.headers.get("content-type", "")}, stream=_Plain(contextlib.nullcontext(), client, resp))


def _error(status: int, text: str) -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": text}})


class Here(httpx.BaseTransport):
    def __init__(self, tell=lambda text: None):
        self.loading: threading.Thread | None = None
        self.tell = tell                # one line for the person while a model is loaded: that takes some seconds

    def warm_up(self, name: str) -> None:
        """Load the model while the person is still typing: that takes 10 seconds, and much longer from a cold disk. What goes wrong here is said
        when it is really asked something."""
        def load():
            from shanidar.runner.ossandbox.engine import engine_for
            with contextlib.suppress(Exception):
                engine_for(name).ensure(name)
        self.loading = threading.Thread(target=load, daemon=True, name="preload")
        self.loading.start()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        from shanidar.runner import engine, store
        from shanidar.runner.ossandbox.engine import engine_for
        body = json.loads(request.content)
        if elsewhere(body["model"]):
            return _through_the_group(request, body["model"])
        name = store.canonical(body["model"].removeprefix("local/"))
        if not store.installed(name):
            return _error(404, f"{name} isn't on this PC. Download it with: shanidar pull {name}")
        e = engine_for(name)
        if e.model != name or not e.proc or e.proc.poll() is not None or (self.loading and self.loading.is_alive()):
            self.tell(f"(loading {name} ...)\n")
        use = e.use(name)
        try:
            url = use.__enter__()
        except engine.OutOfMemory:
            return _error(503, f"this PC has too little free memory for {name} right now. Close other programs, or use a smaller model")
        except (engine.EngineError, store.StoreError) as ex:
            return _error(503, f"{name} couldn't be started: {ex}")
        client = httpx.Client(timeout=httpx.Timeout(600, connect=5))
        ask = client.build_request("POST", f"{url}/v1/chat/completions", headers=engine.auth(url), json={
            "max_tokens": MAX_TOKENS, **body, "model": name, "stream_options": {"include_usage": True}})
        try:
            resp = next(waited_for(client.send(ask, stream=True) for _ in (1,)))
        except BaseException as ex:
            use.__exit__(None, None, None)
            client.close()
            if isinstance(ex, httpx.HTTPError):
                return _error(503, f"{name} stopped working. Try again")
            raise
        return httpx.Response(resp.status_code, headers={"content-type": resp.headers.get("content-type", "")}, stream=_Answer(use, client, resp, e.ctx)
                              if resp.status_code < 400 else _Plain(use, client, resp))


class _Plain(_Answer):
    """An error of llama-server, or what a group answers: as it is."""

    def __init__(self, use, client, resp):
        super().__init__(use, client, resp, None)

    def __iter__(self):
        yield from waited_for(self.resp.iter_bytes())


def client(tell=lambda text: None, soon: str | None = None) -> httpx.Client:
    """`soon`: a model that will be asked something in a moment."""
    here = Here(tell)
    if soon:
        here.warm_up(soon)
    return httpx.Client(transport=here, base_url="http://this-pc", timeout=httpx.Timeout(600, connect=10))
