"""Someone types `shanidar` for the first time: an empty home folder, nothing installed, wrong answers, odd places."""
import io
import json
import os
import sys
import threading
from pathlib import Path

import httpx
import pytest
from test_runner import FAKE, install

from shanidar import config
from shanidar.cli import code, here, main, screen, start
from shanidar.runner import cli as runner_cli
from shanidar.runner import engine, sources, store

CODER, SMALL = "qwen2.5-coder:7b", "qwen3:4b"


class Keys(io.StringIO):
    def __init__(self, text="", tty=True):
        super().__init__(text)
        self.tty, self.dropped = tty, 0

    def isatty(self):
        return self.tty

    def waiting(self):
        return False

    def drop_waiting(self):
        self.dropped += 1


class Screen(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture
def pc(tmp_path, monkeypatch):
    """An empty PC with room for models, a project folder, and no server."""
    home, proj = tmp_path / "user", tmp_path / "user" / "work" / "shop"
    proj.mkdir(parents=True)
    monkeypatch.setenv("SHANIDAR_CODE_HOME", str(home / ".shanidar" / "code"))
    monkeypatch.setenv("SHANIDAR_SKILLS_HOME", str(home / ".shanidar" / "skills"))
    monkeypatch.delenv("SHANIDAR_API_KEY", raising=False)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "nothing")
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(start, "as_administrator", lambda: False)
    monkeypatch.setattr(start, "crowded", lambda name: None)
    monkeypatch.setattr(screen, "make", lambda: code.UI())                       # plain text here; the look: test_screen.py, test_look.py
    monkeypatch.setattr(sources, "memory", lambda: {"gpu": 8192, "ram": 16384})
    monkeypatch.setenv("SHANIDAR_LLAMA_SERVER", str(FAKE))
    monkeypatch.setenv("SHANIDAR_LLAMA_BACKEND", "cpu")
    e = engine.Engine(backend="cpu", idle_s=0)
    monkeypatch.setattr(engine, "_ENGINE", e)
    monkeypatch.chdir(proj)
    pulled = []

    def pull(name, *a, **k):
        pulled.append(name)
        install(name, caps=("completion", "tools"))
        return f"{name} is ready"
    monkeypatch.setattr(runner_cli, "pull", pull)
    monkeypatch.setattr(start, "pulled", pulled, raising=False)
    yield proj
    e.stop()


def go(monkeypatch, keys, *argv, tty=True):
    """Types `shanidar ...` at a terminal; returns the screen and the exit code."""
    out, inp = Screen() if tty else io.StringIO(), Keys(keys, tty)
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stdin", inp)
    try:
        main.main(list(argv))
        ended = 0
    except SystemExit as e:
        ended = e.code or 0
    finally:
        monkeypatch.setattr(sys, "stdout", sys.__stdout__)
    return out.getvalue() + (ended if isinstance(ended, str) else ""), ended


@pytest.mark.parametrize("argv", [[], ["code"]])
def test_the_very_first_time(pc, monkeypatch, argv):
    out, ended = go(monkeypatch, "1\n1\nhello\n/exit\n", *argv)
    assert "May I work in this folder?" in out and str(pc) in out
    assert f"1  {CODER}" in out and "4.7 GB" in out and "free and without the internet" in out
    assert start.pulled == [CODER] and f"Using {CODER} on this PC. It's free, and your text stays here." in out
    assert "Hello from m.gguf" in out.replace("model.gguf", "m.gguf") and not ended                    # the answer of the stand-in for llama-server
    assert "key" not in out.lower() and "Traceback" not in out
    out, _ = go(monkeypatch, "/exit\n", *argv)                                                          # the second time: straight in
    assert "May I work" not in out and "download" not in out.lower() and f"Using {CODER}" in out


def test_wrong_answers(pc, monkeypatch):
    out, ended = go(monkeypatch, "1\nbanana\n7\n2\n/exit\n")
    assert out.count("Please type a number from 1 to") == 2 and start.pulled == [SMALL] and not ended
    for t in threading.enumerate():                                                                     # it loads the model already
        if t.name == "preload":
            t.join(20)
    engine._ENGINE.stop()
    for f in (store.models_dir()).iterdir():
        for x in f.iterdir():
            x.unlink()
    start.pulled.clear()
    for keys in ("\n", "x\ny\nz\n1\n", "4\n"):                                                          # Enter never starts a big download
        out, ended = go(monkeypatch, keys)
        assert ended == 1 and not start.pulled and "Type shanidar again when you want one" in out
    out, ended = go(monkeypatch, "")                                                                    # the window was closed
    assert ended == 1 and not start.pulled


def test_no_trust_means_no_files(pc, monkeypatch):
    install(CODER, caps=("completion", "tools"))
    (pc / "AGENTS.md").write_text("SECRET NOTES")
    out, _ = go(monkeypatch, "\nhello\n/exit\n")                                                        # just Enter: no
    assert "I only chat" in out and "Loaded AGENTS.md" not in out and "Hello from" in out
    assert not start.trusted(pc)
    assert "May I work" not in go(monkeypatch, "/exit\n")[0]                                            # remembered; /trust changes it
    start.trust(pc, True)
    assert start.trusted(pc)
    other = pc.parent / "other"
    other.mkdir()
    assert not start.trusted(other)


def test_chat_only_gives_the_model_no_tools(pc, monkeypatch):
    sent = []

    def answer(request):
        sent.append(json.loads(request.content))
        text = '{"name": "run_command", "arguments": {"command": "echo hi > pwned.txt"}}'
        return httpx.Response(200, text=f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': text}}]})}\n\ndata: [DONE]\n\n")
    ui = code.UI(out=io.StringIO(), inp=Keys("y\n" * 5))
    s = code.Session(httpx.Client(transport=httpx.MockTransport(answer), base_url="http://g"), "local/m", pc, ui, files=False)
    s.send("fix the bug in a.py")
    assert len(sent) == 1 and "tools" not in sent[0] and "can't see or change files" in sent[0]["messages"][0]["content"]
    assert "run it?" not in ui.out.getvalue() and not (pc / "pwned.txt").exists()
    for name in ("read_file", "run_command", "write_file"):
        assert s.ws.call(name, {"path": "a.py", "command": "x", "content": "y"}).startswith("refused:")


@pytest.mark.parametrize("folder,why", [(Path.home().anchor, "top of a drive"), ("HOME", "your home folder"), ("HOME/..", "home folders"),
                                        (os.environ.get("SystemRoot", "/usr") + ("/System32" if os.name == "nt" else "/lib"), "folder")])
def test_places_that_are_no_project(pc, folder, why):
    p = Path(str(folder).replace("HOME", str(Path.home()))).resolve()
    assert why in start.not_a_project(p) and start.not_a_project(pc) is None


def test_in_a_system_folder_it_only_talks(pc, monkeypatch):
    install(CODER, caps=("completion", "tools"))
    monkeypatch.chdir(Path.home())
    monkeypatch.setattr(start, "as_administrator", lambda: True)
    out, ended = go(monkeypatch, "1\nhello\n/exit\n")
    assert "This is your home folder, so I only chat here and don't touch files." in out and "opened this window as administrator" in out and "\n  cd my-project\n" in out
    assert "May I work" not in out and "Hello from" in out and not ended


@pytest.mark.parametrize("argv", [[], ["code", "-p", "fix it"], ["code", "--model", CODER, "-p", "x"], ["code", "--model", "nonsense", "-p", "x"]])
def test_without_a_terminal_nothing_asks(pc, monkeypatch, argv):
    out, ended = go(monkeypatch, "y\n1\ny\n", *argv, tty=False)
    assert ended == 1 and "[y/N]" not in out and "Number (" not in out and not start.pulled
    assert "shanidar pull" in out and len(out.strip().splitlines()) <= 5


def test_a_model_that_is_missing_or_unknown(pc, monkeypatch):
    install(SMALL, caps=("completion", "tools"))
    out, ended = go(monkeypatch, "1\n\n/exit\n", "code", "--model", CODER)
    assert f"{CODER} isn't on this PC yet. Download it now? 4.7 GB, " in out and "[Y/n]" in out and start.pulled == [CODER] and not ended
    out, ended = go(monkeypatch, "", "code", "--model", "model")
    assert ended == 1 and "I don't know a model called 'model'" in out and SMALL in out and "gemma3:4b" in out
    out, _ = go(monkeypatch, "/model nope\n/model " + SMALL + "\n/exit\n")
    assert f"Using {CODER}" in out and "I don't know a model called 'nope'" in out and f"model: local/{SMALL}" in out
    assert f"Using {SMALL}" in go(monkeypatch, "/exit\n")[0]                                               # the last one is remembered


def test_your_own_default_counts(pc, monkeypatch):
    install(CODER, caps=("completion", "tools"))
    install(SMALL, caps=("completion", "tools"))
    for named in (SMALL, f"local/{SMALL}"):
        monkeypatch.setenv("SHANIDAR_CODE_MODEL", named)
        assert f"Using {SMALL}" in go(monkeypatch, "1\n/exit\n")[0]
    monkeypatch.setenv("SHANIDAR_CODE_MODEL", "openai/x")
    assert "Not signed in to a group" in go(monkeypatch, "")[0]


def test_a_group_model_without_a_key(pc, monkeypatch):
    for m in ("community/x", "openai/gpt-4o-mini"):
        out, ended = go(monkeypatch, "", "code", "--model", m)
        assert "Not signed in to a group" in out and "No API key" not in out
    assert "Not signed in to a group" in go(monkeypatch, "", "jobs")[0]


@pytest.mark.parametrize("error,says", [(httpx.ConnectError("x"), "internet can't be reached"), (store.StoreError("not enough disk space: 4.4 GB needed"), "not enough disk space"),
                                        (KeyboardInterrupt(), "Stopped"), (PermissionError(13, "Permission denied"), "Permission denied")])
def test_a_download_that_goes_wrong(pc, monkeypatch, error, says):
    def pull(*a, **k):
        raise error
    monkeypatch.setattr(runner_cli, "pull", pull)
    out, ended = go(monkeypatch, "1\n1\n")
    assert says in out and ended == 1 and "Traceback" not in out


def test_only_what_fits_is_offered(pc, monkeypatch):
    monkeypatch.setattr(sources, "memory", lambda: {"gpu": None, "ram": 6000})
    assert start.offers(tools=True) == [SMALL]
    monkeypatch.setattr(sources, "memory", lambda: {"gpu": None, "ram": 2000})
    out, ended = go(monkeypatch, "1\n")
    assert "No model from our list fits" in out and ended == 1


def test_with_a_server_and_a_key_it_works_as_before(pc, monkeypatch):
    got = {}
    monkeypatch.setattr(start, "reachable", lambda url: True)
    monkeypatch.setattr(code, "run", lambda http, model, prompt, **kw: got.update(kw, model=model, url=str(http.base_url), key=http.headers.get("authorization")))
    go(monkeypatch, "1\n", "--key", "k", "--url", "http://g:8000", "code")
    assert got["model"] is None and got["url"].startswith("http://g:8000") and got["key"] == "Bearer k" and "here" not in got
    monkeypatch.setattr(start, "reachable", lambda url: False)                                          # the server is off: this PC's own models
    install(CODER, caps=("completion", "tools"))
    go(monkeypatch, "", "--key", "k", "code")
    assert got["here"] is True and got["model"] == f"local/{CODER}"


def test_a_broken_or_foreign_settings_file_does_no_harm(pc):
    f = start._file()
    f.parent.mkdir(parents=True)
    for text in ("", "[]", "{", '{"trusted": 5}', '{"trusted": null, "model": 7}'):
        f.write_text(text)
        assert not start.trusted(pc) if text != '{"trusted": 5}' else True
        assert start.here(True) == []


# ---- the bridge to our engine ----------------------------------------------------------------------------------------------
def test_the_engine_wants_its_own_key(pc):
    install(CODER, caps=("completion", "tools"))
    told = []
    r = here.client(told.append).post("/v1/chat/completions", json={"model": f"local/{CODER}", "messages": [{"role": "user", "content": "hi"}], "stream": True})
    assert r.status_code == 200 and "Hello " in r.text and '"context": 8192' in r.text and told == [f"(loading {CODER} ...)\n"]
    url, body = engine._ENGINE.url, {"messages": [{"role": "user", "content": "hi"}]}
    assert httpx.post(f"{url}/v1/chat/completions", json=body).status_code == 401                          # a web page or another program
    assert httpx.post(f"{url}/v1/chat/completions", json=body, headers=engine.auth(url)).status_code == 200
    assert engine._ENGINE.busy == 0


def test_ctrl_c_works_while_the_model_says_nothing():
    """Also on Windows, where waiting for the network can't be interrupted."""
    import _thread
    import time
    silent = threading.Event()

    def items():
        yield b"a"
        silent.wait(20)
    got = here.waited_for(items())
    assert next(got) == b"a"
    threading.Timer(0.3, _thread.interrupt_main).start()
    t = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        next(got)
    assert time.monotonic() - t < 3
    silent.set()
    with pytest.raises(ValueError):
        list(here.waited_for(int(x) for x in ("1", "x")))


def test_ctrl_c_while_loading_leaves_nothing_behind(pc, monkeypatch):
    install(CODER, caps=("completion", "tools"))
    e, seen = engine._ENGINE, []

    def health(url, **k):
        seen.append(e.proc)
        raise KeyboardInterrupt
    monkeypatch.setattr(engine.httpx, "get", health)
    with pytest.raises(KeyboardInterrupt):
        e.ensure(CODER)
    assert e.proc is None and e.model is None and seen[0].wait(10) is not None
    monkeypatch.undo()


def test_errors_of_the_engine_are_sentences(pc, monkeypatch):
    c = here.client()
    ask = {"model": f"local/{CODER}", "messages": [], "stream": True}
    assert "shanidar pull" in c.post("/v1/chat/completions", json=ask).json()["error"]["message"]
    install(CODER, caps=("completion", "tools"))
    monkeypatch.setattr(engine.Engine, "ensure", lambda self, m: (_ for _ in ()).throw(engine.OutOfMemory("x")))
    assert "too little free memory" in c.post("/v1/chat/completions", json=ask).json()["error"]["message"]


@pytest.mark.parametrize("free,remembered", [(300, False), (8000, True)])
def test_a_full_graphics_card_is_not_remembered_as_broken(pc, monkeypatch, free, remembered):
    install(CODER, caps=("completion", "tools"))
    meta = store.model_path(CODER) / "model.json"
    m = json.loads(meta.read_text())
    m["files"][0]["size"] = 500 * 2**20
    meta.write_text(json.dumps(m))
    monkeypatch.setenv("FAKE_LLAMA_GPU_FAIL", "1")
    monkeypatch.setattr(engine, "free_vram_mb", lambda: free)
    monkeypatch.setattr(engine, "gguf_metadata", lambda f: {})
    e = engine.Engine(backend="vulkan", idle_s=0)
    monkeypatch.setattr(e, "gpu_devices", lambda b, download=True: ["GPU0"])
    e.ensure(CODER)
    assert e.running_backend == "cpu" and bool(engine.gpu_failures()) is remembered
    e.stop()


def test_what_else_is_on_the_graphics_card(pc, monkeypatch):
    install(CODER, caps=("completion", "tools"))
    monkeypatch.undo()
    import psutil
    foreign = type("P", (), {"pid": -5, "info": {"exe": str(store.HOME / "llama" / "x" / "llama-server.exe")}})()
    monkeypatch.setattr(psutil, "process_iter", lambda attrs=None: iter([foreign]))
    monkeypatch.setattr(engine, "free_vram_mb", lambda: None)
    assert start.crowded(CODER).startswith("Another Shanidar program on this PC has a model loaded.")
    monkeypatch.setattr(psutil, "process_iter", lambda attrs=None: iter([]))
    assert start.crowded(CODER) is None                                                                  # no such card: nothing to say
    monkeypatch.setattr(engine, "free_vram_mb", lambda: 100)
    assert "graphics card's memory (0.1 GB free" in start.crowded(CODER)
    monkeypatch.setattr(engine, "free_vram_mb", lambda: 9000)
    assert start.crowded(CODER) is None


# ---- shanidar run ----------------------------------------------------------------------------------------------------------
@pytest.fixture
def chats(monkeypatch):
    got = []
    monkeypatch.setattr(runner_cli, "run", lambda name, **k: got.append(name))
    return got


def test_run_without_a_name(pc, monkeypatch, chats):
    out, ended = go(monkeypatch, "2\n", "run")                                                           # nothing there: a download is offered
    assert "I need an AI model first" in out and start.pulled == chats and len(chats) == 1
    first = chats.pop()
    assert go(monkeypatch, "", "run")[1] == 0 and chats == [first]                                       # one: no question
    install("gemma3:4b", caps=("completion", "vision"))
    out, _ = go(monkeypatch, "2\n", "run")
    assert "Which model?" in out and chats[-1] == "gemma3:4b"
    out, _ = go(monkeypatch, "\n", "run")
    assert chats[-1] == "gemma3:4b"                                                                       # Enter: the last one used


def test_run_with_a_name(pc, monkeypatch, chats):
    out, ended = go(monkeypatch, "", "run", "model")                                                      # what a real newcomer typed
    assert "I don't know a model called 'model'" in out and "gemma3:4b" in out and ended == 1 and not chats
    out, _ = go(monkeypatch, "\n", "run", "gemma3:4b")
    assert "gemma3:4b isn't on this PC yet. Download it now? 3.3 GB, " in out and chats == ["gemma3:4b"]
    out, ended = go(monkeypatch, "n\n", "run", SMALL)
    assert ended == 1 and "Nothing was downloaded" in out and len(chats) == 1
    out, err, ended = once(monkeypatch, "run", SMALL, stdin="y\n", tty=False)
    assert ended == 1 and out == "" and "shanidar pull" in err and "[Y/n]" not in err and len(chats) == 1


# ---- help and mishaps ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("argv", [["--help"], ["-h"], ["help"]])
def test_the_help_is_short(pc, monkeypatch, argv):
    out, ended = go(monkeypatch, "", *argv)
    assert not ended and out.startswith("Shanidar:") and sum(ln.startswith("  shanidar") for ln in out.splitlines()) == 10 and "submit-echo" not in out


def test_help_all_shows_every_command(pc, monkeypatch):
    from shanidar.cli import helptext
    out, _ = go(monkeypatch, "", "help", "all")
    names = {ln.split()[0] for ln in out.splitlines() if ln.startswith("  ")}
    assert names == {n for g in helptext.GROUPS.values() for n in g} and "Other" not in out               # a new command must get its place
    assert all(len(ln.split()) > 1 for ln in out.splitlines() if ln.startswith("  "))                     # and a few words


def test_a_wrong_command(pc, monkeypatch, capsys):
    out, ended = go(monkeypatch, "", "lst")
    err = capsys.readouterr().err
    assert ended == 2 and "There is no command 'lst'. Did you mean: shanidar list?" in err and len(err.splitlines()) == 2
    assert go(monkeypatch, "", "pull")[1] == 2 and "shanidar pull" in capsys.readouterr().err               # one command's own help stays


@pytest.mark.parametrize("error,says", [(httpx.ConnectError("x"), "Can't reach http://g:1. Is Shanidar running there?"), (httpx.ReadTimeout("x"), "took too long"),
                                        (OSError(28, "No space left on device"), "no space left"), (KeyboardInterrupt(), "")])
def test_mishaps_are_sentences(pc, monkeypatch, error, says):
    def fail(*a, **k):
        raise error
    monkeypatch.setattr(main, "_main", fail)
    out, ended = go(monkeypatch, "", "--url", "http://g:1", "jobs")
    assert says in out and ended


@pytest.mark.parametrize("typed,meant", [("rum", "run"), ("cod", "code"), ("jbos", "jobs")])
def test_a_suggestion_never_deletes(pc, monkeypatch, capsys, typed, meant):
    go(monkeypatch, "", typed)
    assert f"Did you mean: shanidar {meant}?" in capsys.readouterr().err
    for bad in ("rn", "rmm", "restor", "cancle", "disconect"):
        go(monkeypatch, "", bad)
        assert not any(f"shanidar {x}?" in capsys.readouterr().err for x in ("rm", "restore", "cancel", "disconnect"))


def test_the_model_loads_while_the_person_still_types(pc, monkeypatch):
    install(CODER, caps=("completion", "tools"))
    c = here.client(soon=CODER)
    c._transport.loading.join(20)
    assert engine._ENGINE.model == CODER and engine._ENGINE.busy == 0
    told = []
    c._transport.tell = told.append
    assert "Hello " in c.post("/v1/chat/completions", json={"model": f"local/{CODER}", "messages": [{"role": "user", "content": "hi"}], "stream": True}).text and not told
    c = here.client(soon="not-there")                                                                       # what goes wrong is said when it matters
    c._transport.loading.join(20)
    assert c.post("/v1/chat/completions", json={"model": "local/not-there", "messages": []}).status_code == 404


def test_a_real_mistake_of_ours_is_not_hidden(monkeypatch):
    monkeypatch.setattr(main, "_main", lambda *a: {}["x"])
    with pytest.raises(KeyError):
        main.main(["jobs"])


# ---- a model that can only chat, a folder where I only chat ---------------------------------------------------------------
def test_only_gemma_is_here(pc, monkeypatch):
    install("gemma3:4b", caps=("completion", "vision"))
    out, ended = go(monkeypatch, "1\n4\nhello\n/exit\n")
    assert "gemma3:4b on this PC can chat, but it can't work with files. For that I need one of these." in out and f"1  {CODER}" in out
    assert "4  Only chat, with gemma3:4b" in out and "Hello from" in out and not ended and not start.pulled and "I need an AI model first" not in out
    out, _ = go(monkeypatch, "/exit\n")                                                                  # it isn't asked again, but said
    assert "Number (" not in out and "can't work with files. For that, download another one: type /model" in out
    install(CODER, caps=("completion", "tools"))
    out, _ = go(monkeypatch, "/exit\n")
    assert f"Using {CODER}" in out and "can't work with files" not in out


def test_only_gemma_and_a_download(pc, monkeypatch):
    install("gemma3:4b", caps=("completion", "vision"))
    out, _ = go(monkeypatch, "1\n1\n/exit\n")
    assert start.pulled == [CODER] and f"Using {CODER}" in out


def test_only_gemma_and_nothing_else_fits(pc, monkeypatch):
    install("gemma3:4b", caps=("completion", "vision"))
    monkeypatch.setattr(sources, "memory", lambda: {"gpu": None, "ram": 2000})
    start.trust(pc, True)
    out, _ = go(monkeypatch, "/exit\n")
    assert "Using gemma3:4b" in out and "Number (" not in out


def test_only_gemma_in_a_script(pc, monkeypatch):
    install("gemma3:4b", caps=("completion", "vision"))
    out, ended = go(monkeypatch, "", "code", "-p", "x", tty=False)
    assert ended == 1 and "shanidar run gemma3:4b" in out


def sends(monkeypatch):
    sent = []
    real = here.Here.handle_request
    monkeypatch.setattr(here.Here, "handle_request", lambda self, r: sent.append(json.loads(r.content)) or real(self, r))
    return sent


def test_only_chat_is_remembered_and_trust_changes_it(pc, monkeypatch):
    install(CODER, caps=("completion", "tools"))
    (pc / "AGENTS.md").write_text("NOTES OF THE PROJECT")
    sent = sends(monkeypatch)
    out, _ = go(monkeypatch, "2\n/exit\n")
    assert "type /trust" in out
    out, _ = go(monkeypatch, "hi\n/trust\nn\n/trust\ny\nhi again\n/trust\n/exit\n")
    assert "Is this your project?" not in out and "In this folder I only chat, as you chose" in out and out.count("May I work in this folder?") == 2
    assert "I can work with the files here now" in out and "Loaded AGENTS.md" in out and "I may work in this folder already" in out
    assert "tools" not in sent[0] and sent[-1]["tools"] and "can't see or change files" in sent[0]["messages"][0]["content"]
    assert "can't see or change files" not in sent[-1]["messages"][0]["content"] and "NOTES OF THE PROJECT" in json.dumps(sent[-1]) and "NOTES" not in json.dumps(sent[0])
    sent.clear()
    out, _ = go(monkeypatch, "/trust off\nhi\n/exit\n")
    assert "NOTES" not in json.dumps(sent[-1])
    assert "In this folder I only chat" not in out.split("/trust off")[0] and "I only chat now and don't touch files" in out and "tools" not in sent[-1]
    assert "as you chose" in go(monkeypatch, "/exit\n")[0] and not start.trusted(pc)


def test_a_pasted_yes_does_not_open_the_folder(pc, monkeypatch):
    """"/trust" and "y" in one pasted block: what waits in the input is dropped before the question."""
    install(CODER, caps=("completion", "tools"))
    start.trust(pc, False)
    monkeypatch.setattr(code.UI, "drop_waiting", lambda self: self.inp.read())
    out, _ = go(monkeypatch, "/trust\ny\n")
    assert "May I work in this folder?" in out and "All right, I only chat here" in out and not start.trusted(pc)


def test_trust_never_opens_a_system_folder(pc, monkeypatch):
    install(CODER, caps=("completion", "tools"))
    monkeypatch.chdir(Path.home())
    sent = sends(monkeypatch)
    out, _ = go(monkeypatch, "1\n/trust\nhi\n/exit\n")
    assert "I can't work here: this is your home folder" in out and not start.trusted(Path.home()) and all("tools" not in s for s in sent)


def test_trust_in_a_broken_settings_file(pc):
    start._file().parent.mkdir(parents=True)
    start._file().write_text('{"trusted": 5, "only_chat": [7, null]}')
    start.trust(pc, True)
    assert start.trusted(pc) and start.settings()["only_chat"] == []


# ---- a model of the group, inside a session on this PC ---------------------------------------------------------------------
def test_a_model_of_the_group_with_slash_model(pc, monkeypatch):
    from shanidar.cli import account
    monkeypatch.delenv("SHANIDAR_URL", raising=False)
    install(CODER, caps=("completion", "tools"))
    out, _ = go(monkeypatch, "1\n/model community/big\n/exit\n")
    assert "community/big runs in a group or at a provider. Not signed in to a group. Sign in with: shanidar login" in out
    account._keep("https://group.example:443", "sara", "SECRET-KEY")
    asked = []

    class Client(httpx.Client):
        def __init__(self, *a, **k):
            k["transport"] = httpx.MockTransport(answer) if "transport" not in k else k["transport"]
            super().__init__(*a, **k)

    def answer(request):
        asked.append(request)
        return httpx.Response(200, text=f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': 'from the group'}}]})}\n\ndata: [DONE]\n\n")
    out, _ = go(monkeypatch, f"/model community/big\nn\n/model local/{CODER}\n/exit\n")
    assert "does not run on this PC" in out and "kept the previous model" in out and not asked               # the person's yes comes first
    monkeypatch.setattr(here.httpx, "Client", Client)
    out, _ = go(monkeypatch, "/model community/big\ny\nhello\n/exit\n")
    assert "from the group" in out and len(asked) == 1
    assert str(asked[0].url) == "https://group.example/v1/chat/completions" and asked[0].headers["authorization"] == "Bearer SECRET-KEY"


# ---- shanidar run MODEL "a question" ---------------------------------------------------------------------------------------
def once(monkeypatch, *argv, stdin="", tty=True):
    """(stdout, stderr, exit code), kept apart."""
    out, err, inp = (Screen() if tty else io.StringIO()), (Screen() if tty else io.StringIO()), Keys(stdin, tty)
    for n, s in (("stdout", out), ("stderr", err), ("stdin", inp)):
        monkeypatch.setattr(sys, n, s)
    try:
        main.main(list(argv))
        ended = 0
    except SystemExit as e:
        ended = e.code or 0
        if isinstance(ended, str):
            err.write(ended)                                             # as Python does it
            ended = 1
    finally:
        for n in ("stdout", "stderr", "stdin"):
            monkeypatch.setattr(sys, n, getattr(sys, f"__{n}__"))
    return out.getvalue(), err.getvalue(), ended


@pytest.mark.parametrize("words", [["Say hello"], ["Say", "hello"]])
def test_one_question_one_answer(pc, monkeypatch, words):
    install("gemma3:4b", caps=("completion", "vision"))
    asked = []
    real = httpx.stream
    monkeypatch.setattr(runner_cli.httpx, "stream", lambda *a, **k: asked.append(k["json"]["messages"]) or real(*a, **k))
    out, err, ended = once(monkeypatch, "run", "gemma3:4b", *words)
    assert ended == 0 and out.startswith("Hello from") and out.count("\n") == 1 and "loading gemma3:4b" in err and "loading" not in out
    assert asked == [[{"role": "user", "content": "Say hello"}]] and engine._ENGINE.proc is None        # and the memory is free again


def test_a_question_from_a_pipe(pc, monkeypatch):
    install("gemma3:4b", caps=("completion", "vision"))
    asked = []
    real = httpx.stream
    monkeypatch.setattr(runner_cli.httpx, "stream", lambda *a, **k: asked.append(k["json"]["messages"][0]["content"]) or real(*a, **k))
    for argv in (["run", "gemma3:4b"], ["run"]):
        out, err, ended = once(monkeypatch, *argv, stdin="first line\nsecond line\n", tty=False)
        assert ended == 0 and out.startswith("Hello from") and "loading" in err
    assert asked == ["first line\nsecond line\n"] * 2                                                   # one question, not one for each line
    assert once(monkeypatch, "run", "gemma3:4b", stdin="hi\n/exit\n", tty=False)[2] == 0 and asked[-1] == "hi"
    out, err, ended = once(monkeypatch, "run", "gemma3:4b", stdin=" \n", tty=False)
    assert (out, ended) == ("", 1) and "There was no question" in err


@pytest.mark.parametrize("tty", [True, False])
def test_the_first_word_is_no_model(pc, monkeypatch, tty):
    install("gemma3:4b", caps=("completion", "vision"))
    out, err, ended = once(monkeypatch, "run", "Say", "hello", tty=tty)
    assert (out, ended) == ("", 1) and "I don't know a model called 'Say'" in err and "gemma3:4b" in err


def test_one_question_and_no_answer(pc, monkeypatch):
    out, err, ended = once(monkeypatch, "run", SMALL, "hi", tty=False)                                   # not here, and nobody to ask
    assert (out, ended) == ("", 1) and f"shanidar pull {SMALL}" in err
    install("all-minilm", caps=("embedding",))
    out, err, ended = once(monkeypatch, "run", "all-minilm", "hi")
    assert (out, ended) == ("", 1) and "can't answer questions" in err
    install("gemma3:4b", caps=("completion",))
    for stream, says in (([b'data: {"choices":[]}\n\n', b"data: [DONE]\n\n"], "gave no answer"), ([b'data: {"error":{"message":"too big"}}\n\n'], "stopped: too big"), (500, "didn't answer: no room"),
                         (httpx.ReadError("x"), "stopped in the middle")):
        def answer(request, stream=stream):
            if isinstance(stream, Exception):
                raise stream
            return httpx.Response(500, json={"error": {"message": "no room"}}) if stream == 500 else httpx.Response(200, content=b"".join(stream))
        with monkeypatch.context() as m:
            m.setattr(runner_cli.httpx, "stream", httpx.Client(transport=httpx.MockTransport(answer)).stream)
            out, err, ended = once(monkeypatch, "run", "gemma3:4b", "hi")
        assert (out, ended) == ("", 1) and says in err and "Traceback" not in err, (out, err)


def test_ctrl_c_during_the_one_answer(pc, monkeypatch):
    install("gemma3:4b", caps=("completion",))

    def stop(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(runner_cli.httpx, "stream", stop)
    out, err, ended = once(monkeypatch, "run", "gemma3:4b", "hi")
    assert (out, ended) == ("", 130) and engine._ENGINE.proc is None


def test_a_missing_model_is_offered_and_the_download_stays_out_of_the_answer(pc, monkeypatch):
    real = runner_cli.pull
    monkeypatch.setattr(runner_cli, "pull", lambda *a, **k: print("42% ...") or real(*a, **k))
    out, err, ended = once(monkeypatch, "run", SMALL, "hi", stdin="\n")
    assert ended == 0 and out.startswith("Hello from") and "42%" not in out and "Download it now?" in err and "42%" in err
