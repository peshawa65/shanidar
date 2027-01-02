"""New models without leaving `shanidar`: the list, the download with Esc, models from elsewhere, and what the new one can do."""
import _thread
import io
import json
import threading
import time
from pathlib import Path

import httpx
import pytest
from test_runner import install
from test_start import CODER, SMALL, Keys, go, pc, sends  # noqa: F401

from shanidar.cli import code, models_cmd, start
from shanidar.runner import sources, store

GEMMA = "gemma3:4b"


@pytest.fixture
def web(monkeypatch):
    """The internet: what is asked for arrives in two steps. `web` notes it."""
    got = []

    def pull(name, progress=None, lookup=None):
        got.append(name)
        for done in (1, 2):
            progress(done * 10**9, 2 * 10**9)
        install(name, caps=tuple((lookup or {}).get("caps") or start.__dict__.get("x") or __import__("shanidar.runner.catalog", fromlist=["x"]).MODELS[name]["caps"]))
    monkeypatch.setattr(store, "pull", pull)
    monkeypatch.setattr(store, "server_binary", lambda *a, **k: Path("x"))
    return got


def options(out, n=0):
    """The lines "  1  ..." of the n-th question."""
    part = out.split("Which model?")[1 + n].split("Number (")[0]
    return [ln.strip().split("  ", 1)[1].strip() for ln in part.splitlines() if ln.strip()[:1].isdigit()]


def test_the_list(pc, monkeypatch, web):  # noqa: F811
    install(CODER, caps=("completion", "tools"))
    install(GEMMA, caps=("completion", "vision"))
    install("all-minilm", caps=("embedding",))
    start.trust(pc, True)
    out, _ = go(monkeypatch, "/model\n\n/exit\n")
    o = options(out)
    assert o[0].startswith(CODER) and "on this PC   files and chat (this one now)" in o[0] and o[1].startswith(GEMMA) and "only chat, pictures on the web page" in o[1]
    assert o[2].startswith(SMALL) and "2.5 GB to download   files and chat; smaller and faster" in o[2] and o[-2:] == ["Another one from Hugging Face", f"Keep {CODER}"]
    assert "minilm" not in out and "smollm" not in out and not web and f"model: local/{CODER}" in out             # Enter keeps it


def test_choosing_downloads_and_switches(pc, monkeypatch, web):  # noqa: F811
    install(CODER, caps=("completion", "tools"))
    start.trust(pc, True)
    sent = sends(monkeypatch)
    out, _ = go(monkeypatch, "/model\n2\nhello\n/exit\n")
    assert web == [SMALL] and f"{SMALL} can work with files and chat." in out and f"model: local/{SMALL}" in out and f"{SMALL}  2.00 of 2.00 GB, 100%" in out
    assert sent[-1]["model"] == f"local/{SMALL}" and sent[-1]["tools"] and start.settings()["model"] == SMALL
    out, _ = go(monkeypatch, "/exit\n")
    assert f"Using {SMALL}" in out                                                                       # and it is the one next time


def test_only_what_fits(pc, monkeypatch, web):  # noqa: F811
    monkeypatch.setattr(sources, "memory", lambda: {"gpu": None, "ram": 6000})
    assert models_cmd.downloadable() == [SMALL]
    install(SMALL, caps=("completion", "tools"))
    assert models_cmd.downloadable() == []


def test_by_name(pc, monkeypatch, web):  # noqa: F811
    install(CODER, caps=("completion", "tools"))
    start.trust(pc, True)
    out, _ = go(monkeypatch, f"/model {SMALL}\nn\n/model {SMALL}\n\n/model {CODER}\n/model all-minilm\n/model nonsense\n/exit\n")
    assert out.count(f"{SMALL} isn't on this PC yet. Download it now? 2.5 GB, ") == 2 and "Nothing was downloaded." in out and web == [SMALL]
    assert f"model: local/{CODER}" in out and out.count("I don't know a model called") == 2


def test_a_model_that_can_only_chat(pc, monkeypatch, web):  # noqa: F811
    """In a new conversation it is fine, and said. After steps with files it couldn't read the conversation."""
    install(CODER, caps=("completion", "tools"))
    install(GEMMA, caps=("completion", "vision"))
    start.trust(pc, True)
    sent = sends(monkeypatch)
    out, _ = go(monkeypatch, f"/model {GEMMA}\nhi\n/model {CODER}\nhi\n/exit\n")
    assert f"{GEMMA} can chat, but it can't work with files. It also understands pictures, on the web page." in out and "I only chat now" in out and "I can work with the files here now" in out
    assert "tools" not in sent[0] and sent[-1]["tools"]
    ui = code.UI(out=io.StringIO(), inp=Keys(""))
    s = code.Session(httpx.Client(), f"local/{CODER}", pc, ui, here=True)
    s.messages += [{"role": "user", "content": "x"}, {"role": "assistant", "content": None, "tool_calls": [{}]}, {"role": "tool", "content": "y"}]
    assert s._model_here(GEMMA) == "" and "Type /clear first" in ui.out.getvalue()


def test_more_than_fit_on_one_page(pc, monkeypatch, web):  # noqa: F811
    for i in range(12):
        install(f"hf.co/o/m{i:02d}:Q4_K_M", caps=("completion", "tools"))
    install(CODER, caps=("completion", "tools"))
    start.trust(pc, True)
    out, _ = go(monkeypatch, "/model\n7\n1\n/exit\n")
    assert "More (" in options(out)[6] and len(options(out)) == 9 and "More models" in out and "model: local/hf.co/o/m05:Q4_K_M" in out


# ---- from elsewhere ------------------------------------------------------------------------------------------------------------------
FOUND = {"name": "hf.co/org/Nice-GGUF:Q4_K_M", "source": "huggingface", "repo": "org/Nice-GGUF", "why": "the usual version", "size": 2 * 10**9, "fits": "gpu", "license": "MIT", "caps": ["completion", "tools"],
         "will_verify": "publisher", "files": [{}], "choices": [], "warnings": [], "problem": None, "quant": "Q4_K_M"}


@pytest.mark.parametrize("typed,asked", [("org/Nice-GGUF", "hf.co/org/Nice-GGUF"), ("hf.co/org/Nice-GGUF", "hf.co/org/Nice-GGUF"), ("https://huggingface.co/org/Nice-GGUF", "https://huggingface.co/org/Nice-GGUF")])
def test_one_from_hugging_face(pc, monkeypatch, web, typed, asked):  # noqa: F811
    looked = []
    monkeypatch.setattr(sources, "look_up", lambda text, *a, **k: looked.append((text, a, k)) or dict(FOUND))
    install(CODER, caps=("completion", "tools"))
    start.trust(pc, True)
    o = len(models_cmd.downloadable()) + 2
    out, _ = go(monkeypatch, f"/model\n{o}\n{typed}\nn\n/model\n{o}\n{typed}\ny\n/exit\n")
    assert looked == [(asked, (), {})] * 2 and web == [FOUND["name"]]                                # never allow_file, never allow_private
    assert "Licence:   MIT" in out and "inside the sandbox" in out and "Nothing was downloaded" in out and f"model: local/{FOUND['name']}" in out
    looked.clear()
    go(monkeypatch, f"/model {asked.replace('Nice', 'Other')}\nn\n/exit\n")
    assert len(looked) == 1 and looked[0][0].endswith("org/Other-GGUF")


@pytest.mark.parametrize("typed,says", [("", None), ("Nice-GGUF", "has no publisher in front"), ("C:\\models\\x.gguf", "has no publisher in front"), ("../../x/y", "ERR"), ("file:///etc/passwd", "ERR")])
def test_what_is_no_model(pc, monkeypatch, web, typed, says):  # noqa: F811
    real = sources.look_up
    monkeypatch.setattr(sources, "look_up", lambda text, *a, **k: real(text, *a, hf=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404))), **k))
    ui = code.UI(out=io.StringIO(), inp=Keys(typed + "\n" + "y\n" * 3))
    assert models_cmd.other(ui) is None and web == []
    assert says in (None, "ERR") or says in ui.out.getvalue()
    assert "Traceback" not in ui.out.getvalue() and "Download it?" not in ui.out.getvalue()


def test_a_problem_is_said_and_nothing_is_asked(pc, monkeypatch, web):  # noqa: F811
    monkeypatch.setattr(sources, "look_up", lambda *a, **k: {**FOUND, "fits": "no", "problem": "it needs about 90 GB of memory"})
    ui = code.UI(out=io.StringIO(), inp=Keys("org/x\ny\n"))
    assert models_cmd.other(ui) is None and "can't be used here: it needs about 90 GB" in ui.out.getvalue() and "Download it?" not in ui.out.getvalue() and web == []


# ---- a download that ends early ------------------------------------------------------------------------------------------------------
def test_esc_stops_at_once_and_the_program_goes_on(pc, monkeypatch, web):  # noqa: F811
    """Also while the internet says nothing. Esc reaches the program as an interruption of its main thread."""
    silent, arrived = threading.Event(), threading.Event()

    def pull(name, progress=None, lookup=None):
        progress(1, 10)
        arrived.set()
        silent.wait(8)
        progress(2, 10)                                                   # the next piece: here it ends
        pytest.fail("it went on")
    monkeypatch.setattr(store, "pull", pull)
    install(CODER, caps=("completion", "tools"))
    start.trust(pc, True)
    threading.Thread(target=lambda: (arrived.wait(60), time.sleep(0.3), _thread.interrupt_main()), daemon=True).start()
    t = time.monotonic()
    out, ended = go(monkeypatch, f"/model {SMALL}\n\n/model {SMALL}\n\nhello\n/exit\n")
    assert time.monotonic() - t < 15 and ended == 0 and models_cmd.STOPPED in out and f"model: local/{CODER}" in out and "Hello from" in out
    assert "still ending" in out                                                                         # not two downloads into one file
    silent.set()
    assert models_cmd._last[0].wait(5)


@pytest.mark.parametrize("error,says", [(httpx.ConnectError("x"), "internet can't be reached"), (store.StoreError("not enough disk space: 4.4 GB"), "not enough disk space"), (PermissionError(13, "Permission denied"), "Permission denied")])
def test_a_download_that_goes_wrong(pc, monkeypatch, web, error, says):  # noqa: F811
    def pull(*a, **k):
        raise error
    monkeypatch.setattr(store, "pull", pull)
    install(CODER, caps=("completion", "tools"))
    start.trust(pc, True)
    out, ended = go(monkeypatch, f"/model {SMALL}\n\n/exit\n")
    assert says in out and f"model: local/{CODER}" in out and "Traceback" not in out and ended == 0


def test_the_part_that_is_here_stays(tmp_path, monkeypatch):
    """With the real download code: stopped after the first piece, the second try asks only for the rest."""
    import hashlib
    data, ranges = bytes(range(256)) * 20000, []

    def answer(r):
        ranges.append(r.headers.get("range"))
        have = int(r.headers["range"][6:-1]) if "range" in r.headers else 0
        return httpx.Response(206 if have else 200, content=data[have:])
    monkeypatch.setattr(store, "CHUNK", 2**20)
    http = httpx.Client(transport=httpx.MockTransport(answer))

    def stop(done, total):
        raise models_cmd.Stop
    with pytest.raises(models_cmd.Stop):
        store.fetch("http://x/m", tmp_path / "m", len(data), hashlib.sha256(data).hexdigest(), stop, http)
    assert (tmp_path / "m.part").stat().st_size == 2**20 and store.fetch("http://x/m", tmp_path / "m", len(data), hashlib.sha256(data).hexdigest(), None, http).read_bytes() == data
    assert ranges == [None, f"bytes={2**20}-"]


# ---- through a server ----------------------------------------------------------------------------------------------------------------
def test_in_a_session_that_goes_through_a_server(pc, monkeypatch, web):  # noqa: F811
    """The host's own `shanidar`: the server learns about the new model from the worker on this PC."""
    monkeypatch.setattr(models_cmd.start, "crowded", lambda n: None)
    monkeypatch.setattr(code.time, "sleep", lambda s: None)
    install(CODER, caps=("completion", "tools"))
    lists = []

    def answer(r):
        lists.append(1)
        ids = [f"local/{CODER}", "community/big", "openai/gpt", "community/nomic-embed-text"] + ([f"local/{SMALL}"] if len(lists) > 3 else [])
        return httpx.Response(200, json={"data": [{"id": i} for i in ids]})
    ui = code.UI(out=io.StringIO(), inp=Keys(""))
    s = code.Session(httpx.Client(transport=httpx.MockTransport(answer), base_url="http://g"), f"local/{CODER}", pc, ui)
    ui.inp = Keys("2\n")
    assert s._model_here("") == f"local/{SMALL}" and web == [SMALL]
    o = options(ui.out.getvalue())
    assert any(x.startswith("community/big   not on this PC: your text and files would leave it") for x in o) and not any("embed" in x for x in o)
    asked = len(web)
    for typed in (CODER, f"local/{CODER}", "local/on-my-other-pc", "community/big"):                    # nothing to download: it is where the server says
        assert s._model_here(typed) == (typed if "/" in typed else f"local/{typed}")
    assert len(web) == asked
    monkeypatch.setattr(s, "_listed", lambda: [f"local/{CODER}"])
    monkeypatch.setattr(code.time, "monotonic", iter(range(0, 10**6, 50)).__next__)
    install(GEMMA, caps=("completion",))
    assert s._model_here(GEMMA) == "" and "the server this session goes through doesn't see it" in ui.out.getvalue()


# ---- the home folder --------------------------------------------------------------------------------------------------------------------
def test_a_project_folder_from_the_home_folder(pc, monkeypatch):  # noqa: F811
    install(CODER, caps=("completion", "tools"))
    monkeypatch.chdir(Path.home())
    sent = sends(monkeypatch)
    out, _ = go(monkeypatch, "2\n../up\nCON\nwork\nmy shop\nhi\n/exit\n")
    p = Path.home() / "my shop"
    assert p.is_dir() and start.trusted(p.resolve()) and not start.trusted(Path.home()) and sent[-1]["tools"] and str(p) in json.dumps(sent[-1]).replace("\\\\", "\\")
    assert out.count("can't be the name of a folder") == 2 and "work is there already" in out and '\n  cd "my shop"\n  shanidar\n' in out and not (Path.home().parent / "up").exists()


@pytest.mark.parametrize("keys", ["1\nhi\n/exit\n", "\nhi\n/exit\n", "2\n\nhi\n/exit\n", "2\n" + "a:b\n" * 5 + "hi\n/exit\n"])
def test_or_only_chat_there(pc, monkeypatch, keys):  # noqa: F811
    install(CODER, caps=("completion", "tools"))
    monkeypatch.chdir(Path.home())
    before, sent = set(Path.home().iterdir()), sends(monkeypatch)
    go(monkeypatch, keys)
    assert set(Path.home().iterdir()) - before <= {Path.home() / ".shanidar"} and sent and all("tools" not in s for s in sent)
