"""Models from outside our catalogue: understanding the name, looking it up, downloading exactly that, and never trusting
the file. The web is faked with httpx.MockTransport."""
import hashlib
import io
import json
import os
import random
import re
import struct
import threading
import time
import types

import httpx
import pytest
from fastapi.testclient import TestClient

from shanidar.coordinator import scheduler
from shanidar.coordinator.app import create_app
from shanidar.runner import catalog, cli, engine, gguf, ossandbox, sources, store
from shanidar.runner.ossandbox import engine as os_engine
from shanidar.worker import agent, limits, probe, runners

REAL_IS_PINNED = store.is_pinned                       # conftest replaces it for the other tests
COMMIT = "a" * 40
MEM = {"gpu": 8192, "ram": 16000}


def text(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def make_gguf(arch="llama", pad=0, extra: dict | None = None, tokens=3) -> bytes:
    kv = {"general.architecture": arch, f"{arch}.context_length": 4096, f"{arch}.block_count": 2, **(extra or {})}
    out = b""
    for k, v in kv.items():
        out += text(k) + (struct.pack("<I", 8) + text(v) if isinstance(v, str) else struct.pack("<II", 4, v))
    out += text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, tokens) + b"".join(text(f"t{i}") for i in range(tokens))
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv) + 1) + out + b"\0" * pad


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture(autouse=True)
def _real_rules(monkeypatch):
    monkeypatch.setattr(store, "is_pinned", REAL_IS_PINNED)
    monkeypatch.setattr(ossandbox, "status", lambda run_if_stale=True: {"ok": True})
    monkeypatch.setattr(sources, "memory", lambda: MEM)
    real = time.sleep                                        # only here: idle threads left by other tests would otherwise never rest
    monkeypatch.setattr(time, "sleep", lambda s: None if threading.current_thread() is threading.main_thread() else real(s))


class Web:
    """huggingface.co with one repository, and any other https links."""

    def __init__(self, files: dict[str, bytes], repo="Pub/Model-GGUF", gated=False, card=None, links=None, claim=None, **info):
        self.files, self.repo, self.links, self.gets = files, repo, links or {}, []
        self.info = {"id": repo, "sha": COMMIT, "gated": gated, "cardData": card if card is not None else {"license": "apache-2.0"},
                     "gguf": {"architecture": "llama", "context_length": 4096}, **info,
                     "siblings": [{"rfilename": n, "lfs": {"sha256": sha((claim or {}).get(n, b)), "size": len(b)}} for n, b in files.items()]}

    def __call__(self, req: httpx.Request) -> httpx.Response:
        self.gets.append(str(req.url))
        url = str(req.url)
        if url.startswith(f"{sources.HF_API}{self.repo}/revision/"):
            return httpx.Response(200, json=self.info)
        m = re.match(rf"https://huggingface\.co/{self.repo}/resolve/{COMMIT}/(.+)", url)
        body = self.files.get(m[1]) if m else self.links.get(url)
        if body is None:
            return httpx.Response(404)
        if isinstance(body, httpx.Response):
            return body
        rng = re.match(r"bytes=(\d+)-(\d*)", req.headers.get("range", ""))
        if rng:
            part = body[int(rng[1]):int(rng[2]) + 1 if rng[2] else None]
            return httpx.Response(206, content=part, headers={"content-range": f"bytes {rng[1]}-{int(rng[1]) + len(part) - 1}/{len(body)}"})
        return httpx.Response(200, content=body)


@pytest.fixture
def web(monkeypatch):
    def use(w: Web) -> Web:
        client = lambda *a, **k: httpx.Client(transport=httpx.MockTransport(w), follow_redirects=True,  # noqa: E731
                                              event_hooks={"request": [sources._https_only]})
        monkeypatch.setattr(sources, "hf_client", client)
        monkeypatch.setattr(sources, "web_client", client)
        return w
    return use


# ---- what the person typed ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("typed,kind,name,pick,revision", [
    ("gemma3:4b", "catalogue", "gemma3:4b", None, "main"),
    ("Gemma3:4B", "catalogue", "gemma3:4b", None, "main"),
    ("hf.co/Pub/Model-GGUF", "huggingface", "hf.co/Pub/Model-GGUF", None, "main"),
    ("hf.co/Pub/Model-GGUF:Q5_K_M", "huggingface", "hf.co/Pub/Model-GGUF", "Q5_K_M", "main"),
    ("https://huggingface.co/Pub/Model-GGUF?show_file_info=x", "huggingface", "hf.co/Pub/Model-GGUF", None, "main"),
    ("https://huggingface.co/Pub/M/blob/v2/sub/m-Q4_K_M.gguf", "huggingface", "hf.co/Pub/M", "sub/m-Q4_K_M.gguf", "v2"),
    ("https://example.org/a/My%20Model.gguf?x=1", "url", "url/My-Model", None, "main"),
    ("llama3.2:3b", "ollama", "llama3.2:3b", None, "main"),
])
def test_names_and_links_are_understood(typed, kind, name, pick, revision):
    r = sources.parse(typed)
    assert (r.kind, r.name, r.pick, r.revision) == (kind, name, pick, revision)


@pytest.mark.parametrize("typed,says", [
    ("hf.co/Pub/Model/resolve/main/pytorch_model.bin", "can run hidden programs"),
    ("https://example.org/model.pt", "can run hidden programs"),
    ("https://example.org/model.safetensors", "That format is safe, but"),
    ("https://example.org/model.zip", "is not a GGUF model file"),
    ("http://example.org/m.gguf", "must start with https://"),
    ("ftp://example.org/m.gguf", "only https:// links"),
    ("https://me:secret@example.org/m.gguf", "user name or password"),
    ("https://example.org/download?file=m.gguf", "ending in .gguf"),
    ("hf.co/onlyone", "write a Hugging Face model like this"),
    ("hf.co/../../etc/passwd", "write a Hugging Face model like this"),
    ("C:\\Users\\me\\m.gguf", "only be added on that PC itself"),
    ("/home/me/m.gguf", "only be added on that PC itself"),
    ("a\nb", "not a model name"), ("", "not a model name"),
])
def test_what_cannot_work_is_refused_in_plain_words(typed, says):
    with pytest.raises(sources.SourceError, match=re.escape(says)):
        sources.parse(typed)


# ---- links never lead into a private network --------------------------------------------------------------------------------

@pytest.mark.parametrize("address,ok", [
    ("93.184.216.34", True), ("2606:2800:220:1::1", True), ("::ffff:93.184.216.34", True), ("64:ff9b::5db8:d822", True),
    ("127.0.0.1", False), ("10.1.2.3", False), ("172.16.0.1", False), ("192.168.1.1", False), ("169.254.169.254", False),
    ("100.64.0.1", False), ("100.100.100.100", False), ("0.0.0.0", False), ("224.0.0.1", False),
    ("::1", False), ("fe80::1%eth0", False), ("fd7a:115c:a1e0::1", False), ("::ffff:192.168.1.1", False),
    ("64:ff9b::c0a8:101", False), ("2002:c0a8:0101::1", False), ("::", False), ("ff02::1", False),
])
def test_private_addresses_are_recognised(address, ok):
    assert sources.is_public(address) is ok


def test_the_checked_address_is_the_one_connected_to(monkeypatch):
    answers = [["93.184.216.34"], ["127.0.0.1"]]            # a name that changes its answer after the check
    asked, connected = [], []

    def resolve(host, port, proto=0, **kw):
        asked.append(host)
        return [(2, 1, 6, "", (a, port)) for a in answers[min(len(asked), 2) - 1]]
    monkeypatch.setattr(sources.socket, "getaddrinfo", resolve)
    b = sources._PublicOnly()
    b.real = types.SimpleNamespace(connect_tcp=lambda host, *a: connected.append(host))
    b.connect_tcp("evil.example", 443)
    assert asked == ["evil.example"] and connected == ["93.184.216.34"]       # resolved once, and that is where it went
    with pytest.raises(sources.PrivateAddress):
        b.connect_tcp("evil.example", 443)
    answers[1] = ["93.184.216.34", "10.0.0.1"]                                # one bad address among good ones
    with pytest.raises(sources.PrivateAddress):
        b.connect_tcp("evil.example", 443)
    assert connected == ["93.184.216.34"]


def test_the_real_client_really_uses_that_check():
    """httpx has no public setting for this, so this fails loudly if an update changes how it is wired."""
    http = sources.web_client()
    assert isinstance(http._transport._pool._network_backend, sources._PublicOnly) and not http._mounts
    for link in ("https://localhost/m.gguf", "https://127.0.0.1/m.gguf", "https://[::1]/m.gguf", "https://192.168.1.1/m.gguf"):
        with pytest.raises(sources.PrivateAddress):
            http.get(link)
        with pytest.raises(sources.PrivateAddress):
            sources.look_up(link, http=http)


def test_a_redirect_to_plain_http_is_not_followed(web):
    web(Web({}, links={"https://e.org/m.gguf": httpx.Response(302, headers={"location": "http://e.org/other.gguf"})}))
    with pytest.raises(sources.SourceError, match="without https"):
        sources.look_up("https://e.org/m.gguf")


# ---- choosing a version -----------------------------------------------------------------------------------------------------

def sib(name, gb):
    return {"rfilename": name, "lfs": {"sha256": sha(name.encode()), "size": int(gb * 2**30)}}


def test_a_sensible_version_for_this_pc():
    v, vision = sources._versions([sib("m-Q2_K.gguf", 3), sib("m-Q4_K_M.gguf", 5), sib("m-Q8_0.gguf", 8.5), sib("m-f16.gguf", 16),
                                   sib("mmproj-f16.gguf", 0.8), sib("m.imatrix.gguf", 0.1), sib("README.md", 0.1)])
    assert [x["quant"] for x in v] == ["Q2_K", "Q4_K_M", "Q8_0", "F16"] and len(vision) == 1
    pick = lambda gpu, ram: sources._pick(v, None, {"gpu": gpu, "ram": ram})[0]["quant"]  # noqa: E731
    assert pick(8192, 16000) == "Q4_K_M"                       # the usual choice
    assert pick(4500, 16000) == "Q2_K"                         # on the graphics card beats bigger but slow
    assert pick(None, 16000) == "Q4_K_M" and pick(None, 6500) == "Q2_K"
    small, _ = sources._versions([sib("s-Q4_K_M.gguf", 0.1), sib("s-Q8_0.gguf", 0.2)])
    assert sources._pick(small, None, MEM)[0]["quant"] == "Q8_0"
    assert sources._pick(v, "q8_0", MEM)[0]["quant"] == "Q8_0" and sources._pick(v, "m-f16.gguf", MEM)[0]["quant"] == "F16"
    with pytest.raises(sources.SourceError, match="no version 'Q5_K_M'. There are: F16, Q2_K, Q4_K_M, Q8_0"):
        sources._pick(v, "Q5_K_M", MEM)


def test_a_version_in_several_files_counts_once_and_only_if_complete():
    v, _ = sources._versions([sib("m-Q4_K_M-00001-of-00002.gguf", 3), sib("m-Q4_K_M-00002-of-00002.gguf", 2),
                              sib("m-Q8_0-00001-of-00003.gguf", 3)])
    assert [(x["quant"], len(x["files"])) for x in v] == [("Q4_K_M", 2)]


# ---- looking up and downloading ----------------------------------------------------------------------------------------------

BODY = make_gguf(pad=5000, extra={"tokenizer.chat_template": "{% if tools %}x{% endif %}<think>"})


def test_hugging_face_from_lookup_to_model(web):
    w = web(Web({"m-Q4_K_M.gguf": BODY, "mmproj-m.gguf": make_gguf("clip")}))
    f = sources.look_up("hf.co/pub/model-gguf") if False else sources.look_up("hf.co/Pub/Model-GGUF")
    assert (f["name"], f["revision"], f["license"], f["fits"], f["problem"]) == (
        "hf.co/Pub/Model-GGUF:Q4_K_M", COMMIT, "apache-2.0", "gpu", None)
    assert f["caps"] == ["completion", "vision", "tools", "thinking"] and f["will_verify"] == "publisher" and f["will_sandbox"]
    assert "verified" not in f and "sandboxed" not in f                 # nothing has happened yet, so nothing is claimed
    assert not store.list_models()
    m = store.pull(f["name"], lookup=sources.looked_up(f["lookup_id"]))
    assert all(COMMIT in u for u in w.gets if "/resolve/" in u)            # always the pinned commit, never "main"
    v = store.view(m)
    assert (v["verified"], v["sandboxed"], v["shared"], v["size"]) == ("publisher", True, False, f["size"])
    for typed in ("hf.co/Pub/Model-GGUF:Q4_K_M", "hf.co/pub/model-gguf:q4_k_m", "hf.co/Pub/Model-GGUF", "https://huggingface.co/Pub/Model-GGUF"):
        assert store.installed(typed)["name"] == f["name"], typed
    n = len(w.gets)
    store.pull(f["name"], lookup=f)                                        # already here: not downloaded again
    assert len(w.gets) == n
    assert store.remove("hf.co/Pub/Model-GGUF") and not store.list_models()


def test_a_file_that_is_not_what_the_publisher_listed_is_deleted(web):
    web(Web({"m-Q4_K_M.gguf": BODY}, claim={"m-Q4_K_M.gguf": BODY[:-1] + b"x"}))
    f = sources.look_up("hf.co/Pub/Model-GGUF")
    with pytest.raises(store.StoreError, match="does not match its pinned checksum"):
        store.pull(f["name"], lookup=f)
    assert not store.list_models() and not list(store.models_dir().rglob("*.gguf"))


def test_gated_models_say_what_to_do_and_never_ask_for_a_token(web):
    w = web(Web({"m-Q4_K_M.gguf": BODY}, gated="manual"))
    f = sources.look_up("hf.co/Pub/Model-GGUF")
    assert "accept their terms" in f["problem"] and f"--sha256 {sha(BODY)}" in f["problem"] and "token" not in f["problem"]
    assert not any("/resolve/" in u for u in w.gets)
    with pytest.raises(sources.SourceError, match="no longer known"):       # and it can't be downloaded by its id either
        sources.looked_up(f["lookup_id"])


def test_other_refusals(web, monkeypatch):
    web(Web({"model.safetensors": b"x"}))
    with pytest.raises(sources.SourceError, match="has no GGUF files"):
        sources.look_up("hf.co/Pub/Model-GGUF")
    with pytest.raises(sources.SourceError, match="no public model"):
        sources.look_up("hf.co/Nobody/Nothing")
    with pytest.raises(sources.SourceError, match="Ollama's library"):
        sources.look_up("llama3.2:3b")
    web(Web({"m-Q4_K_M.gguf": BODY}, card={}))
    f = sources.look_up("hf.co/Pub/Model-GGUF")
    assert f["license"] is None and any("states no licence" in w for w in f["warnings"])
    monkeypatch.setattr(sources.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=2 * 2**30 + 10))
    f = sources.look_up("hf.co/Pub/Model-GGUF")
    assert not f["disk_ok"] and "free disk space" in f["problem"]
    with pytest.raises(store.StoreError, match="not enough disk space"):    # checked again when it starts
        store.pull(f["name"], lookup=f)
    f = sources.look_up("hf.co/Pub/Model-GGUF", mem={"gpu": None, "ram": 500})
    assert f["fits"] == "no" and "more than this PC can give" in f["problem"]


def test_a_link_is_honest_about_what_was_not_checked(web):
    link = "https://e.org/My Model-Q4_0.gguf?key=private"
    web(Web({}, links={str(httpx.URL(link)): BODY}))
    f = sources.look_up(link)
    assert f["name"] == "url/My-Model-Q4_0" and f["will_verify"] == "no" and "Nobody vouches" in f["warnings"][0]
    m = store.pull(f["name"], lookup=f)
    assert store.view(m)["verified"] == "no" and m["files"][0]["sha256"] == sha(BODY)      # our own record
    assert "private" not in json.dumps(m)                                    # a key in the link isn't kept
    store.remove(f["name"])
    ok = sources.look_up(link, sha256=sha(BODY).upper())
    assert store.view(store.pull(ok["name"], lookup=ok))["verified"] == "yours"
    store.remove(f["name"])
    bad = sources.look_up(link, sha256="0" * 64)
    with pytest.raises(store.StoreError, match="does not match"):
        store.pull(bad["name"], lookup=bad)
    assert not store.list_models()


def test_the_size_shown_is_a_promise(web):
    w = web(Web({}, links={"https://e.org/m.gguf": BODY}))
    f = sources.look_up("https://e.org/m.gguf")
    w.links["https://e.org/m.gguf"] = httpx.Response(200, content=BODY * 50)
    with pytest.raises(store.StoreError, match="sent more than"):
        store.pull(f["name"], lookup=f)
    assert not list(store.models_dir().rglob("*")) or not list(store.models_dir().rglob("*.part"))


def test_a_page_instead_of_a_model(web):
    web(Web({}, links={"https://e.org/m.gguf": b"<html>sign in</html>"}))
    with pytest.raises(sources.SourceError, match="is not a GGUF model file"):
        sources.look_up("https://e.org/m.gguf")


def test_a_file_on_this_pc(tmp_path):
    p = tmp_path / "Some Model Q4_K_M.gguf"
    p.write_bytes(BODY)
    m = store.add_file(p, progress=lambda a, b: None)
    v = store.view(m)
    assert (v["name"], v["source"], v["verified"], v["quant"]) == ("file/Some-Model-Q4_K_M", "file", "no", "Q4_K_M")
    assert p.exists() and str(tmp_path) not in json.dumps(m)                  # copied, and its old place isn't recorded
    m = store.add_file(p, name="mine", sha256=sha(BODY), move=True)
    assert m["name"] == "file/mine" and store.view(m)["verified"] == "yours" and not p.exists()
    p.write_bytes(BODY)
    with pytest.raises(store.StoreError, match="does not match the SHA-256"):
        store.add_file(p, name="wrong", sha256="1" * 64)
    assert store.installed("file/wrong") is None and p.exists()
    for name, says in (("m.bin", "hidden programs"), ("m.safetensors", "can't run it"), ("m.txt", "not a .gguf file")):
        q = tmp_path / name
        q.write_bytes(b"x")
        with pytest.raises(sources.SourceError, match=says):
            store.add_file(q)
    q = tmp_path / "bad.gguf"
    q.write_bytes(b"GGUF" + b"\xff" * 40)
    with pytest.raises(sources.SourceError):
        store.add_file(q)


# ---- a hostile file -----------------------------------------------------------------------------------------------------------

def test_damaged_and_hostile_headers_only_ever_give_a_clear_error():
    """This reader runs outside the sandbox. Whatever the bytes are: a dict or GgufError, quickly, without huge memory."""
    rng, good = random.Random(7), make_gguf(extra={"general.license": "mit"}, tokens=40)
    huge = struct.pack("<Q", 2**62)
    cases = [b"", b"GGUF", b"GGUF" + struct.pack("<IQQ", 3, 0, 2**63), good[:24] + huge + good[32:],
             b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + text("a") + struct.pack("<II", 9, 8) + huge,
             b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + text("a") + struct.pack("<II", 9, 9) + huge]
    for _ in range(4000):
        b = bytearray(good[:rng.randrange(len(good))] if rng.random() < 0.3 else good)
        for _ in range(rng.randrange(1, 6)):
            if b:
                b[rng.randrange(len(b))] = rng.choice((0, 1, 8, 9, 127, 255, rng.randrange(256)))
        cases.append(bytes(b))
    t = time.monotonic()
    for c in cases:
        for partial in (True, False):
            try:
                assert isinstance(gguf.read(c, partial=partial), dict)
            except gguf.GgufError:
                pass
    assert time.monotonic() - t < 20


def test_a_header_cannot_fill_the_memory(monkeypatch, tmp_path):
    """Each text is allowed on its own; together they aren't. (A real one would be gigabytes, so the limit is lowered here.)"""
    many = make_gguf(extra={f"x.{i}": "a" * 1000 for i in range(60)})
    assert len(gguf.read(many)) > 60
    monkeypatch.setattr(gguf, "MAX_KEPT", 30_000)
    with pytest.raises(gguf.GgufError, match="far more text than a model needs"):
        gguf.read(many)
    assert gguf.read(many, want=("general.architecture",)) == {"general.architecture": "llama"}      # not kept, so not counted
    empty = make_gguf(extra={f"k{i}": "" for i in range(200)})                                       # many tiny ones count too
    with pytest.raises(gguf.GgufError, match="far more text"):
        gguf.read(empty)
    p = tmp_path / "m.gguf"
    p.write_bytes(many)
    with pytest.raises(sources.SourceError, match="far more text"):
        store.add_file(p)


def test_text_from_a_file_cannot_rewrite_the_terminal(tmp_path):
    p = tmp_path / "m.gguf"
    p.write_bytes(make_gguf(extra={"general.license": "\x1b[2Jfree\r\nVerified: yes"}))
    lic = store.add_file(p)["license"]
    assert "\x1b" not in lic and "\n" not in lic and "\r" not in lic and "free" in lic


def test_absurd_numbers_in_the_header_are_ignored():
    meta = {"general.architecture": "llama", "llama.block_count": 2**31, "llama.context_length": "many", "llama.embedding_length": -5,
            "llama.attention.head_count": 0}
    assert engine.kv_bytes_per_token(meta) >= 0
    assert engine.choose_ctx(10**9, 0, meta, free_mb=8000, on_gpu=True) <= engine.MAX_CTX


# ---- outside models only ever run in the sandbox, and only for their owner ---------------------------------------------------------

@pytest.fixture
def outside(web):
    web(Web({"m-Q4_K_M.gguf": BODY}))
    f = sources.look_up("hf.co/Pub/Model-GGUF")
    return store.pull(f["name"], lookup=f)["name"]


def test_the_plain_engine_refuses_them(outside):
    with pytest.raises(engine.EngineError, match="only runs inside the sandbox"):
        engine.Engine(idle_s=0).ensure(outside)
    assert isinstance(os_engine.engine_for(outside), os_engine.OsSandboxEngine)


def test_a_file_renamed_to_a_catalogue_name_is_not_trusted():
    d = store.model_path("gemma3:4b")
    d.mkdir(parents=True)
    (d / "m.gguf").write_bytes(BODY)
    (d / "model.json").write_text(json.dumps({"name": "gemma3:4b", "caps": ["completion"], "license": "x", "size": 1, "verified": "pinned",
                                              "files": [{"path": "m.gguf", "size": len(BODY), "sha256": sha(BODY), "role": "model"}]}))
    meta = store.installed("gemma3:4b")
    assert not store.is_pinned(meta) and store.view(meta)["sandboxed"] and not store.is_shared(meta)
    with pytest.raises(engine.EngineError, match="only runs inside the sandbox"):
        engine.Engine(idle_s=0).ensure("gemma3:4b")
    good = {"name": "gemma3:4b", "files": catalog.MODELS["gemma3:4b"]["files"]}
    assert store.is_pinned(good)


def test_without_a_working_sandbox_they_are_not_even_downloaded(web, monkeypatch):
    monkeypatch.setattr(ossandbox, "status", lambda run_if_stale=True: {"ok": False, "reason": "AppArmor blocks it"})
    web(Web({"m-Q4_K_M.gguf": BODY}))
    f = sources.look_up("hf.co/Pub/Model-GGUF")
    assert "AppArmor blocks it" in f["problem"] and "What still works here" in f["problem"] and "gemma3:4b" in f["problem"]
    assert sources.look_up("gemma3:4b")["problem"] is None


@pytest.mark.parametrize("strangers_job", [True, False])
def test_the_worker_uses_the_sandbox_even_for_the_owner(outside, strangers_job):
    ctx = types.SimpleNamespace(needs_vm_here=strangers_job, caps={"isolation_ai": "os-sandbox"}, limits=None)
    assert runners.model_engine(ctx, outside)[1] == "os-sandbox"


def test_others_get_them_only_if_the_owner_shares(outside, monkeypatch):
    monkeypatch.setattr(store, "pick_backend", lambda *a, **k: "cuda")

    def caps():
        c = {"job_types": ["echo"], "models": [], "runtimes": [], "accelerator": "none"}
        probe.runner_caps(c)
        probe.ai_sandbox_caps(c)
        return c
    w = types.SimpleNamespace(auto_reason=None, limits=limits.Limits, card_refused=lambda job: None)
    job = {"type": "chat", "spec": {"model": outside}}
    private = caps()
    assert private["models"] == private["private_models"] == [outside] and private["isolation_ai"] == "none"
    can = lambda c, trusted, own: scheduler.can_answer("chat", outside, c, trusted, own)  # noqa: E731
    assert can(private, False, True) and not can(private, False, False)
    assert not can(private, True, False)                                      # a trusted PC's owner decides too
    assert "keeps that model for themselves" in agent.Worker.not_for_others(w, job)      # and the PC checks it itself
    store.set_shared(outside, True)
    shared = caps()
    assert shared["ai_sandbox"]["models"] == [outside] and can(shared, False, False) and can(shared, True, False)
    assert agent.Worker.not_for_others(w, job) is None


# ---- the web page's API --------------------------------------------------------------------------------------------------------------

@pytest.fixture
def env(tmp_path):
    app = create_app(tmp_path, sweep=False)
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        who = {n: {"Authorization": "Bearer " + c.post("/users", json={"name": n}, headers=admin).json()["api_key"]} for n in ("sara", "ali")}
        caps = {"job_types": ["chat", "pull"], "models": ["gemma3:4b", "old:7b"], "model_sources": ["catalogue", "huggingface", "url"],
                "model_info": {"gemma3:4b": {"name": "gemma3:4b", "size": 5, "source": "catalogue"}}, "free_disk_gb": 90, "models_from_group": True}
        pcs = {n: c.post("/workers/register", json={"name": f"{n}-pc", "caps": caps}, headers=h).json() for n, h in who.items()}
        yield c, who, {n: p["worker_id"] for n, p in pcs.items()}, {n: {"Authorization": f"Bearer {p['token']}"} for n, p in pcs.items()}


def do_job(c, wh, allowed=True):
    """The PC takes its next job and answers it, as a real worker would."""
    job = c.post("/worker/lease", params={"wait": 0}, headers=wh).json()
    ctx = types.SimpleNamespace(owner_job=job["owner_job"], may_manage_models=allowed, log=lambda t: None, models_changed=lambda: None, should_stop=lambda: False,
                                progress=lambda p: None)
    try:
        r = c.post(f"/worker/jobs/{job['id']}/complete", json={"result": runners.run_pull(job["spec"], ctx)}, headers=wh)
    except runners.JobError as e:
        r = c.post(f"/worker/jobs/{job['id']}/fail", json={"error": str(e), "retryable": False}, headers=wh)
    assert r.status_code == 200, r.text
    return job


def test_look_up_then_download_exactly_that(env, web):
    c, who, pc, wh = env
    web(Web({"m-Q4_K_M.gguf": BODY}))
    mine = c.get("/models/mine", headers=who["sara"]).json()
    assert [(m["name"], m["source"]) for m in mine[0]["models"]] == [("gemma3:4b", "catalogue"), ("old:7b", "ollama")]
    assert len(mine) == 1 and mine[0]["can_add"] and mine[0]["free_disk_gb"] == 90
    ask = {"model": "hf.co/Pub/Model-GGUF", "worker_id": pc["sara"]}
    j = c.post("/models/lookup", json=ask, headers=who["sara"]).json()["job_id"]
    assert c.get(f"/models/lookup/{j}", headers=who["sara"]).json()["result"] is None
    do_job(c, wh["sara"])
    found = c.get(f"/models/lookup/{j}", headers=who["sara"]).json()["result"]
    assert found["name"] == "hf.co/Pub/Model-GGUF:Q4_K_M"
    assert c.get(f"/models/lookup/{j}", headers=who["ali"]).status_code == 404            # not someone else's
    get = {"model": found["name"], "worker_ids": [pc["sara"]], "lookup_id": found["lookup_id"]}
    assert c.post("/models/pull", json={**get, "worker_ids": [pc["ali"]]}, headers=who["ali"]).status_code == 409   # nor his PC
    assert c.post("/models/pull", json={k: v for k, v in get.items() if k != "lookup_id"}, headers=who["sara"]).status_code == 409
    assert c.post("/models/pull", json=get, headers=who["ali"]).status_code == 403
    r = c.post("/models/pull", json=get, headers=who["sara"]).json()
    do_job(c, wh["sara"])
    pulls = c.get("/models/pulls", headers=who["sara"]).json()
    assert [(p["job_id"], p["state"]) for p in pulls] == [(r["pulls"][0]["job_id"], "succeeded")]           # no lookups in the list
    assert store.installed(found["name"])
    for path, body in (("share", {"shared": True}), ("remove", {})):
        assert c.post(f"/models/{path}", json={"model": "gemma3:4b", "worker_id": pc["sara"], **body}, headers=who["ali"]).status_code == 403


def test_the_coordinator_never_follows_a_link_and_the_pc_refuses_private_ones(env, monkeypatch):
    c, who, pc, wh = env
    monkeypatch.setattr(sources, "look_up", lambda *a, **k: pytest.fail("the coordinator must not look anything up"))
    ask = lambda m: c.post("/models/lookup", json={"model": m, "worker_id": pc["sara"]}, headers=who["sara"])  # noqa: E731
    assert ask("C:\\secret\\m.gguf").status_code == 422 and ask("http://e.org/m.gguf").status_code == 422
    j = ask("https://192.168.1.1/m.gguf").json()["job_id"]                                            # the text alone looks fine
    monkeypatch.undo()
    monkeypatch.setattr(sources, "memory", lambda: MEM)
    do_job(c, wh["sara"])
    r = c.get(f"/models/lookup/{j}", headers=who["sara"]).json()
    assert r["state"] == "failed" and "inside a private network" in r["error"]


def test_an_older_pc_is_not_asked(env):
    c, who, pc, wh = env
    c.post("/worker/heartbeat", json={"caps": {"job_types": ["pull"], "models": []}}, headers=wh["sara"])
    r = c.post("/models/lookup", json={"model": "hf.co/Pub/Model-GGUF", "worker_id": pc["sara"]}, headers=who["sara"])
    assert r.status_code == 409 and "older Shanidar" in r.json()["detail"]


def test_a_groups_host_cannot_change_a_members_models(env, web, monkeypatch, tmp_path):
    """"The owner asked for it" is only the coordinator's word. Without the owner's yes in limits.json, the PC refuses."""
    c, who, pc, wh = env
    ran = []
    for f in ("pull", "remove", "set_shared"):
        monkeypatch.setattr(store, f, lambda *a, f=f, **k: ran.append(f))
    monkeypatch.setattr(sources, "look_up", lambda *a, **k: ran.append("look_up"))
    for spec in ({"model": "gemma3:4b"}, {"model": "m", "lookup_id": "0" * 16}, {"action": "lookup", "model": "m"},
                 {"action": "remove", "model": "m"}, {"action": "share", "model": "m", "shared": True}):
        with pytest.raises(runners.JobError, match="manage_models_from_group"):
            runners.run_pull(spec, types.SimpleNamespace(owner_job=True, may_manage_models=False))
    assert not ran
    # who may: the PC's own setting, or a PC the platform trusts (the host's own)
    for trusted, setting, expected in ((False, False, False), (False, True, True), (True, False, True)):
        w = object.__new__(agent.Worker)
        (tmp_path / "limits.json").write_text(json.dumps({"manage_models_from_group": setting}))
        w.home, w.trusted, w.bench, w.id, w.live_limits = tmp_path, trusted, None, 1, limits.LiveLimits(tmp_path, every=0)
        assert agent.JobContext(w, {"id": 1, "attempts": 1, "owner_job": True}).may_manage_models is expected
    # and the web page says so before anyone tries
    caps = {"job_types": ["pull"], "models": [], "model_sources": ["huggingface"], "models_from_group": False}
    c.post("/worker/heartbeat", json={"caps": caps}, headers=wh["sara"])
    mine = c.get("/models/mine", headers=who["sara"]).json()[0]
    assert mine["can_add"] is False and "manage_models_from_group" in mine["why_not"]
    for path, body in (("lookup", {"model": "hf.co/a/b", "worker_id": pc["sara"]}), ("pull", {"model": "gemma3:4b"})):
        r = c.post(f"/models/{path}", json=body, headers=who["sara"])
        assert r.status_code == 409 and "manage_models_from_group" in r.json()["detail"], path


def everything_stored(folder) -> str:
    return "".join(p.read_bytes().decode("latin-1") for p in folder.rglob("*") if p.is_file())


def test_a_secret_in_a_link_is_not_kept(env, web, tmp_path):
    c, who, pc, wh = env
    link = "https://e.org/m.gguf?X-Signature=SECRET123"
    w = web(Web({}, links={link: BODY}))
    j = c.post("/models/lookup", json={"model": link, "worker_id": pc["sara"]}, headers=who["sara"]).json()["job_id"]
    assert "SECRET123" not in everything_stored(tmp_path)                       # database, its journal and all job files
    assert do_job(c, wh["sara"])["spec"]["model"] == link                      # but the PC gets the whole link
    found = c.get(f"/models/lookup/{j}", headers=who["sara"]).json()["result"]
    assert found["problem"] is None and "SECRET123" not in json.dumps(found)
    c.post("/models/pull", json={"model": link, "worker_ids": [pc["sara"]], "lookup_id": found["lookup_id"]}, headers=who["sara"])
    do_job(c, wh["sara"])
    assert link in w.gets and store.installed("url/m")                         # downloaded with the key
    assert "SECRET123" not in everything_stored(tmp_path) + everything_stored(store.HOME)      # and then nowhere any more
    # an error message must not repeat it either
    w.links[link] = httpx.Response(403)
    with pytest.raises(store.StoreError) as e:
        store.fetch(link, tmp_path / "x", 5, None, client=sources.web_client())
    assert "SECRET123" not in str(e.value) and "https://e.org/m.gguf" in str(e.value)


def test_old_lookups_are_deleted(web):
    web(Web({"m-Q4_K_M.gguf": BODY}))
    f = sources.look_up("hf.co/Pub/Model-GGUF")
    p = store.HOME / "lookups" / f"{f['lookup_id']}.json"
    sources.prune()
    assert p.exists()
    os.utime(p, (time.time() - 3700,) * 2)
    with pytest.raises(sources.SourceError, match="no longer known"):
        sources.looked_up(f["lookup_id"])
    sources.prune()
    assert not p.exists()


def test_only_the_owner_manages_the_models_on_a_pc():
    with pytest.raises(runners.JobError, match="only a PC's owner"):
        runners.run_pull({"action": "remove", "model": "gemma3:4b"}, types.SimpleNamespace(owner_job=False))


# ---- the command line -----------------------------------------------------------------------------------------------------------------

def test_cli_shows_everything_and_asks(web, monkeypatch, capsys):
    web(Web({"m-Q4_K_M.gguf": BODY, "m-Q8_0.gguf": BODY + b"1"}))
    monkeypatch.setattr(store, "server_binary", lambda progress=None: store.HOME / "llama" / "b1-cpu" / "llama-server")
    asked = []
    out = cli.pull("hf.co/Pub/Model-GGUF:Q4_K_M", ask=lambda q: asked.append(q))
    shown = capsys.readouterr().out
    assert out.startswith("Nothing was downloaded") and asked[0].startswith("Download ") and not store.list_models()
    for part in ("https://huggingface.co/Pub/Model-GGUF", "apache-2.0", "inside the sandbox", "Q8_0", "not that the publisher can be trusted"):
        assert part in shown, part
    out = cli.pull("hf.co/Pub/Model-GGUF:Q4_K_M", ask=lambda q: True)
    assert "matches the publisher's checksum" in out
    assert "sandboxed; only for you" in cli.list_models()
    assert "may now answer other people's questions" in cli.share("hf.co/pub/model-gguf", True) and "shared with others" in cli.list_models()


def test_cli_may_follow_a_private_link_only_after_asking(monkeypatch):
    calls = []

    def look(model, sha256, allow_file, allow_private=False):
        calls.append(allow_private)
        raise sources.PrivateAddress("nas.home is an address inside a private network, so the link isn't followed") if not allow_private \
            else sources.SourceError("there is no file at that link")
    monkeypatch.setattr(sources, "look_up", look)
    with pytest.raises(store.StoreError, match="private network"):
        cli.pull("https://nas.home/m.gguf", ask=lambda q: False)
    assert calls == [False]
    with pytest.raises(store.StoreError, match="no file at that link"):
        cli.pull("https://nas.home/m.gguf", ask=lambda q: "your own network" in q)
    assert calls == [False, False, True]
