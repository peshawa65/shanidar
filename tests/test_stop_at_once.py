"""Someone cancels, or the owner comes back, while the model says nothing: it loads, reads a long text, or thinks. The PC must be free within seconds."""
import socket
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from shanidar.runner import chat, engine
from shanidar.worker import runners

SOON = 4.0                               # seconds; before this it was up to three minutes


class Silent:
    """A model server that takes the question and then says nothing (or only its headers). Notes when the other side is gone."""

    def __init__(self, begins: bytes = b""):
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.url, self.begins, self.asked, self.gone = f"http://127.0.0.1:{self.sock.getsockname()[1]}", begins, threading.Event(), threading.Event()
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        c, _ = self.sock.accept()
        c.recv(65536)
        if self.begins:
            c.sendall(self.begins)
        self.asked.set()
        c.settimeout(20)
        try:
            while c.recv(65536):
                pass
            self.gone.set()
        except TimeoutError:
            pass
        except OSError:
            self.gone.set()


HEADERS = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
UNTIL_CLOSED = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"            # here a cut looks like an ordinary end of the answer


def context(stop: threading.Event):
    return SimpleNamespace(log=lambda t: None, stream=lambda t: None, should_stop=stop.is_set, caps={}, limits=None, needs_vm_here=False, owner_job=True, ollama_loaded=None)


def stop_when(event: threading.Event, stop: threading.Event):
    threading.Thread(target=lambda: (event.wait(20), stop.set()), daemon=True).start()


@pytest.mark.parametrize("begins", [b"", HEADERS, UNTIL_CLOSED])
@pytest.mark.parametrize("which", ["ours", "ollama"])
def test_while_it_reads_or_thinks(monkeypatch, which, begins):
    s, stop = Silent(begins), threading.Event()
    spec = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    monkeypatch.setattr(runners, "backend_for", lambda m: "ollama" if which == "ollama" else "shanidar")
    monkeypatch.setattr(runners, "OLLAMA_URL", s.url)
    eng = SimpleNamespace(ctx=1, end_now=lambda: pytest.fail("the model stays loaded"), use=lambda m: SimpleNamespace(__enter__=lambda: s.url, __exit__=lambda *a: None))
    monkeypatch.setattr(runners, "model_engine", lambda ctx, m: (eng, "shanidar"))
    stop_when(s.asked, stop)
    t = time.monotonic()
    with pytest.raises(runners.Released, match="stopped"):
        runners.run_chat(spec, context(stop))
    assert time.monotonic() - t < SOON and s.gone.wait(SOON)                                # and the model's server can see it


def test_embeddings_too(monkeypatch):
    s, stop = Silent(), threading.Event()
    eng = SimpleNamespace(end_now=lambda: None, use=lambda m: SimpleNamespace(__enter__=lambda: s.url, __exit__=lambda *a: None))
    monkeypatch.setattr(runners, "backend_for", lambda m: "shanidar")
    monkeypatch.setattr(runners, "model_engine", lambda ctx, m: (eng, "shanidar"))
    stop_when(s.asked, stop)
    t = time.monotonic()
    with pytest.raises(runners.Released):
        runners.run_embed({"model": "m", "input": ["a"]}, context(stop))
    assert time.monotonic() - t < SOON and s.gone.wait(SOON)


def test_while_it_loads():
    """end_now makes loading fail; whatever error that gives, it means: stopped. And the engine isn't left marked as busy."""
    ended, calls = threading.Event(), []

    class Use:
        def __enter__(self):
            calls.append("in")
            if not ended.wait(20):
                raise AssertionError("nobody ended it")
            raise engine.OutOfMemory("this PC ran out of memory")

        def __exit__(self, *a):
            calls.append("out")
    eng = SimpleNamespace(use=lambda m: Use(), end_now=ended.set)
    t = time.monotonic()
    with pytest.raises(InterruptedError), chat.loaded(eng, "m", lambda: True):
        raise AssertionError("never here")
    assert time.monotonic() - t < SOON and calls == ["in"]


def test_it_was_ready_at_that_very_moment():
    calls = []
    eng = SimpleNamespace(use=lambda m: SimpleNamespace(__enter__=lambda: time.sleep(1) or "url", __exit__=lambda *a: calls.append("out")), end_now=lambda: calls.append("end"))
    with pytest.raises(InterruptedError), chat.loaded(eng, "m", lambda: True):
        raise AssertionError("never here")
    assert "end" in calls and calls[-1] == "out"
    n = len(calls)
    time.sleep(1)
    assert len(calls) == n                                                                  # no late cut, which would hit the next job


def test_other_errors_stay_what_they_are():
    with pytest.raises(httpx.ConnectError), chat.open_stream("GET", "http://127.0.0.1:9/"):
        pass
    eng = SimpleNamespace(use=lambda m: SimpleNamespace(__enter__=lambda: 1 / 0, __exit__=lambda *a: None), end_now=lambda: None)
    with pytest.raises(ZeroDivisionError), chat.loaded(eng, "m"):
        pass

    def broken():
        raise RuntimeError("x")
    with chat.watched(broken, lambda: pytest.fail("no")):                                   # can't tell: go on
        time.sleep(0.7)


@pytest.mark.parametrize("slow", ["load", "answer"])
def test_with_a_real_process(monkeypatch, tmp_path, slow):
    """The stand-in for llama-server, loading or answering slowly. The real engine code around it."""
    from test_runner import FAKE, install
    install("gemma3:4b")
    monkeypatch.setenv("SHANIDAR_LLAMA_SERVER", str(FAKE))
    monkeypatch.setenv("SHANIDAR_LLAMA_BACKEND", "cpu")
    e, stop = engine.Engine(backend="cpu", idle_s=0), threading.Event()
    real = engine.httpx.get
    if slow == "load":
        monkeypatch.setattr(engine.httpx, "get", lambda url, **k: httpx.Response(503) if url.endswith("/health") else real(url, **k))
        threading.Timer(1.5, stop.set).start()
    else:
        e.ensure("gemma3:4b")
        stop.set()
    t = time.monotonic()
    with pytest.raises(InterruptedError), chat.loaded(e, "gemma3:4b", stop.is_set) as url:
        chat.stream_chat(url, "gemma3:4b", {"messages": [{"role": "user", "content": "hi"}]}, lambda t: None, stop.is_set)
    assert time.monotonic() - t < 1.5 + SOON and e.busy == 0
    monkeypatch.setattr(engine.httpx, "get", real)                                           # only this: undo() would also bring back the real folder of models
    with chat.loaded(e, "gemma3:4b") as url:                                                 # and the next job works
        assert chat.stream_chat(url, "gemma3:4b", {"messages": [{"role": "user", "content": "hi"}]}, lambda t: None)["message"]["content"]
    e.stop()


def test_from_the_cancel_button_to_a_free_pc(tmp_path, monkeypatch):
    """The whole way, with the real server and a real worker: someone cancels while the model thinks."""
    import json

    from fastapi.testclient import TestClient

    from shanidar.coordinator.app import create_app
    from shanidar.worker import agent
    s = Silent()
    monkeypatch.setattr(runners, "backend_for", lambda m: "ollama")
    monkeypatch.setattr(runners, "OLLAMA_URL", s.url)
    monkeypatch.setattr(runners, "note_ollama", lambda ctx, m: None)
    monkeypatch.setattr(agent.idle, "low_memory", lambda **k: None)
    monkeypatch.setattr(agent.probe, "capabilities", lambda *a: {"job_types": ["chat"], "models": ["m"], "cpu_cores": 4, "ram_gb": 16})
    with TestClient(create_app(tmp_path / "data", sweep=False)) as c:
        h = {"Authorization": f"Bearer {(tmp_path / 'data' / 'admin.key').read_text()}"}
        pc = c.post("/workers/register", json={"name": "pc", "caps": agent.probe.capabilities()}, headers=h).json()
        home = tmp_path / "w"
        home.mkdir()
        (home / "worker.json").write_text(json.dumps({"url": "http://g", "bench": {"cpu_score": 1, "measured_at": 9e12}, **pc}))
        w = agent.Worker("http://g", home, None, None, None, None, False)
        w.http = w.hb_http = TestClient(c.app, headers={"Authorization": f"Bearer {pc['token']}"})
        w.guard = None
        job = c.post("/jobs", json={"type": "chat", "spec": {"model": "m", "messages": [{"role": "user", "content": "hi"}]}, "requirements": {"model": "m"}}, headers=h).json()["id"]
        threading.Thread(target=w.heartbeat_loop, daemon=True).start()
        works = threading.Thread(target=w.poll_once, daemon=True)
        works.start()
        assert s.asked.wait(10) and w.current_job == job
        assert c.post(f"/jobs/{job}/cancel", headers=h).status_code == 200
        t = time.monotonic()
        works.join(12)
        took = time.monotonic() - t
        w.stop.set()
        assert not works.is_alive() and took < 8 and w.current_job is None                  # a heartbeat every 5 seconds brings the news
        assert c.get(f"/jobs/{job}", headers=h).json()["state"] == "cancelled" and s.gone.wait(SOON)
