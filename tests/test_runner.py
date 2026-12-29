"""Shanidar's own model runner (llama.cpp): pinned downloads, safe unpacking, the GGUF reader, context sizing, the
engine's lifecycle, message conversion, and the worker using it. A fake llama-server stands in for the real one."""
import hashlib
import io
import json
import os
import struct
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path

import httpx
import pytest

from shanidar.runner import catalog, chat, engine, store
from shanidar.runner import gpu
from shanidar.worker import probe, runners

FAKE = Path(__file__).with_name("fake_llama_server.py")


# ---- the catalogue -------------------------------------------------------------------------------------------------

def test_catalogue_is_fully_pinned():
    for (host, backend), builds in catalog.LLAMA_BUILDS.items():
        for name, size, sha in builds:
            assert size > 0 and len(sha) == 64 and int(sha, 16) >= 0
            assert catalog.LLAMA_TAG in name or name.startswith("cudart-")
    for name, m in catalog.MODELS.items():
        assert len(m["revision"]) == 40 and m["license"] and m["caps"]
        assert sum(f["role"] == "model" for f in m["files"]) == 1
        for f in m["files"]:
            assert len(f["sha256"]) == 64 and f["size"] > 0
            assert f"/resolve/{m['revision']}/" in catalog.url(m, f)       # a commit, never "main"
    assert catalog.canonical("all-minilm:latest") == "all-minilm" and catalog.canonical("gemma3:4b") == "gemma3:4b"


@pytest.mark.parametrize("host,driver,vendor,want", [
    ("windows", "617.42", "nvidia", "vulkan"),     # NVIDIA: the small build, about 10% slower than CUDA
    ("windows", "531.10", "nvidia", "vulkan"),     # NVIDIA, driver too old for CUDA 12.4
    ("windows", None, "amd", "vulkan"),            # Radeon
    ("windows", None, "intel", "vulkan"),          # Intel Arc / iGPU
    ("windows", None, "none", "cpu"),
    ("linux", "575.51", "nvidia", "vulkan"), ("linux", "560.0", "nvidia", "vulkan"),
    ("linux", None, "amd", "vulkan"), ("linux", None, "none", "cpu"),
    ("darwin-arm64", None, "apple", "metal"),      # Apple Silicon
    ("darwin-x64", None, "none", "cpu")])          # Intel Mac
def test_backend_choice(host, driver, vendor, want, monkeypatch):
    monkeypatch.delenv("SHANIDAR_LLAMA_BACKEND", raising=False)
    assert store.pick_backend(host, driver, vendor) == want
    assert (host, want) in catalog.LLAMA_BUILDS                        # there is a pinned build for it


@pytest.mark.parametrize("tag", [catalog.LLAMA_TAG, "b10000"])            # also a build from before an update
@pytest.mark.parametrize("driver,want", [("617.42", "cuda"), ("531.10", "vulkan"), (None, "vulkan")])
def test_a_pc_that_has_cuda_keeps_it(monkeypatch, tag, driver, want):
    monkeypatch.delenv("SHANIDAR_LLAMA_BACKEND", raising=False)
    d = store.HOME / "llama" / f"{tag}-cuda"
    d.mkdir(parents=True)
    assert store.pick_backend("windows", "617.42", "nvidia") == "vulkan"          # an unfinished download doesn't count
    (d / ".complete").write_text(tag)
    assert store.pick_backend("windows", driver, "nvidia") == want
    monkeypatch.setenv("SHANIDAR_LLAMA_BACKEND", "vulkan")
    assert store.pick_backend("windows", "617.42", "nvidia") == "vulkan"           # the owner's choice wins


@pytest.mark.parametrize("vulkan_sees,driver,want", [(["Vulkan0"], "575.51", "vulkan"), ([], "575.51", "cuda"), ([], "560.0", "cpu"),
                                                     ([], None, "cpu"), (None, "575.51", "vulkan")])
def test_nvidia_without_a_working_vulkan_takes_cuda(monkeypatch, vulkan_sees, driver, want):
    """A Linux PC with NVIDIA's driver but no Vulkan loader must not end up on the slow processor without a word."""
    monkeypatch.delenv("SHANIDAR_LLAMA_BACKEND", raising=False)
    monkeypatch.setattr(store, "host_key", lambda: "linux")
    monkeypatch.setattr(store, "nvidia_driver", lambda: driver)
    monkeypatch.setattr(gpu, "detect", lambda: {"vendor": "nvidia", "memory_mb": 8192, "unified": False})
    install("gemma3:4b")
    e, ran = engine.Engine(idle_s=0), []
    monkeypatch.setattr(e, "gpu_devices", lambda b, download=True: vulkan_sees if b == "vulkan" else ["CUDA0"])
    monkeypatch.setattr(e, "_launch", lambda n, m, f, mm, backend, on_gpu: ran.append((backend, on_gpu)))
    e._start("gemma3:4b")
    assert ran == [(want, want != "cpu")]


def test_free_memory_is_measured_on_nvidia_with_vulkan_too(monkeypatch):
    monkeypatch.delenv("SHANIDAR_GPU_MEMORY_MB", raising=False)
    card = {"vendor": "nvidia", "memory_mb": 8192, "unified": False}
    monkeypatch.setattr(gpu, "detect", lambda: card)
    monkeypatch.setattr(engine, "free_vram_mb", lambda: 3100)                       # a game is using the rest
    assert engine.gpu_free_mb("vulkan") == engine.gpu_free_mb("cuda") == 3100
    monkeypatch.setattr(engine, "free_vram_mb", lambda: None)                       # NVIDIA's tool doesn't answer: estimate
    assert engine.gpu_free_mb("vulkan") == int(8192 * engine.VULKAN_HEADROOM)
    card["vendor"] = "amd"
    monkeypatch.setattr(engine, "free_vram_mb", lambda: 1)                          # another card's memory says nothing about this one
    assert engine.gpu_free_mb("vulkan") == int(8192 * engine.VULKAN_HEADROOM)


def test_forced_backend_must_exist(monkeypatch):
    monkeypatch.setenv("SHANIDAR_LLAMA_BACKEND", "vulkan")
    assert store.pick_backend("windows", None) == "vulkan"
    monkeypatch.setenv("SHANIDAR_LLAMA_BACKEND", "metal")
    with pytest.raises(store.StoreError):
        store.pick_backend("windows", None)


# ---- downloads ------------------------------------------------------------------------------------------------------

def blob_server(data: bytes, honour_range=True, fail_first=0):
    calls = []

    def handler(request: httpx.Request):
        calls.append(dict(request.headers))
        if len(calls) <= fail_first:
            raise httpx.ReadError("connection reset")
        rng = request.headers.get("range")
        if rng and honour_range:
            start = int(rng.split("=")[1].split("-")[0])
            return httpx.Response(206, content=data[start:])
        return httpx.Response(200, content=data)
    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_download_is_checked_and_resumed(tmp_path):
    data = os.urandom(3 * store.CHUNK + 123)
    sha = hashlib.sha256(data).hexdigest()
    dest = tmp_path / "m.gguf"
    (tmp_path / "m.gguf.part").write_bytes(data[:store.CHUNK])            # an earlier interrupted download
    client, calls = blob_server(data)
    store.fetch("http://x/m", dest, len(data), sha, client=client)
    assert dest.read_bytes() == data and calls[0]["range"] == f"bytes={store.CHUNK}-"
    client, calls = blob_server(data)
    store.fetch("http://x/m", dest, len(data), sha, client=client)
    assert calls == []                                                   # already there and correct: no download


def test_wrong_checksum_is_refused_and_deleted(tmp_path):
    data = b"not the pinned file" * 1000
    client, _ = blob_server(data)
    with pytest.raises(store.StoreError, match="does not match its pinned checksum"):
        store.fetch("http://x/m", tmp_path / "m.gguf", len(data), "0" * 64, client=client)
    assert not (tmp_path / "m.gguf").exists() and not (tmp_path / "m.gguf.part").exists()


def test_flaky_network_and_servers_that_ignore_range(tmp_path, monkeypatch):
    monkeypatch.setattr(store.time, "sleep", lambda s: None)
    data = os.urandom(store.CHUNK + 5)
    sha = hashlib.sha256(data).hexdigest()
    client, calls = blob_server(data, fail_first=2)
    store.fetch("http://x/a", tmp_path / "a", len(data), sha, client=client)
    assert (tmp_path / "a").read_bytes() == data and len(calls) == 3
    (tmp_path / "b.part").write_bytes(data[:100])
    client, _ = blob_server(data, honour_range=False)                    # sends the whole file again
    store.fetch("http://x/b", tmp_path / "b", len(data), sha, client=client)
    assert (tmp_path / "b").read_bytes() == data


def test_a_download_server_with_a_bad_moment_is_tried_again(tmp_path, monkeypatch):
    """GitHub answered 502 once in CI (2026-12-22) and the whole install failed. A 404 is final, though."""
    monkeypatch.setattr(store.time, "sleep", lambda s: None)
    data, answers, calls = b"x" * 1000, [502, 429, 200], []
    sha = hashlib.sha256(data).hexdigest()

    def client(codes):
        def handler(req):
            calls.append(codes.pop(0))
            return httpx.Response(calls[-1], content=data if calls[-1] == 200 else b"")
        return httpx.Client(transport=httpx.MockTransport(handler))
    store.fetch("http://x/c", tmp_path / "c", len(data), sha, client=client(answers))
    assert (tmp_path / "c").read_bytes() == data and calls == [502, 429, 200]
    calls.clear()
    with pytest.raises(store.StoreError, match="after 5 tries: HTTP 503"):
        store.fetch("http://x/d", tmp_path / "d", len(data), sha, client=client([503] * 9))
    assert len(calls) == 5
    calls.clear()
    with pytest.raises(store.StoreError, match="HTTP 404"):
        store.fetch("http://x/e", tmp_path / "e", len(data), sha, client=client([404] * 9))
    assert len(calls) == 1


def test_archives_cannot_escape_or_link(tmp_path):
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("../outside.txt", "x")
    with pytest.raises(store.StoreError, match="outside its folder"):
        store.extract(z, tmp_path / "out")
    t = tmp_path / "evil.tar.gz"
    with tarfile.open(t, "w:gz") as tf:
        info = tarfile.TarInfo("lib/link.so")
        info.type, info.linkname = tarfile.SYMTYPE, "../../../etc/passwd"
        tf.addfile(info)
    with pytest.raises(store.StoreError, match="outside its folder"):
        store.extract(t, tmp_path / "out2")
    assert not (tmp_path / "outside.txt").exists()
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as f:
        f.writestr("build/bin/llama-server.exe", b"MZ")
    store.extract(good, tmp_path / "ok")
    assert (tmp_path / "ok" / "build" / "bin" / "llama-server.exe").read_bytes() == b"MZ"


def test_unknown_model_and_names(tmp_path):
    with pytest.raises(store.StoreError, match="not in Shanidar's model catalogue"):
        store.pull("no-such-model:1b")
    assert store.safe_name("qwen2.5-coder:7b") == "qwen2.5-coder_7b"
    for bad in ("..", ".", ""):
        with pytest.raises(store.StoreError):
            store.safe_name(bad)


# ---- GGUF header and context size ----------------------------------------------------------------------------------

def gguf(path: Path, kv: dict, vocab: int = 50) -> Path:
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    body = b""
    items = list(kv.items()) + [("tokenizer.ggml.tokens", None)]
    for k, v in items:
        body += s(k)
        if v is None:                                       # a string array, like a real vocabulary
            body += struct.pack("<IIQ", 9, 8, vocab) + b"".join(s(f"tok{i}") for i in range(vocab))
        elif isinstance(v, str):
            body += struct.pack("<I", 8) + s(v)
        else:
            body += struct.pack("<II", 4, v)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(items)) + body + b"\0" * 64)
    return path


LLAMA_8B = {"general.architecture": "llama", "llama.context_length": 131072, "llama.block_count": 32,
            "llama.embedding_length": 4096, "llama.attention.head_count": 32, "llama.attention.head_count_kv": 8}


def test_gguf_reader_skips_the_vocabulary(tmp_path):
    meta = engine.gguf_metadata(gguf(tmp_path / "m.gguf", LLAMA_8B, vocab=5000))
    assert meta["llama.block_count"] == 32 and meta["llama.attention.head_count_kv"] == 8
    assert "tokenizer.ggml.tokens" in meta and meta["tokenizer.ggml.tokens"] is None
    assert engine.kv_bytes_per_token(meta) == 32 * 8 * (128 + 128) * 2            # 128 KB per token
    (tmp_path / "bad.gguf").write_bytes(b"NOPE")
    with pytest.raises(engine.EngineError, match="not a GGUF"):
        engine.gguf_metadata(tmp_path / "bad.gguf")


def test_context_fits_free_memory(monkeypatch):
    monkeypatch.delenv("SHANIDAR_CTX", raising=False)
    per_tok = engine.kv_bytes_per_token(LLAMA_8B)
    weights = 4_900 * 2**20
    ctx = engine.choose_ctx(weights, 0, LLAMA_8B, free_mb=8000, on_gpu=True)
    assert ctx % 256 == 0 and engine.MIN_CTX <= ctx <= engine.MAX_CTX
    assert weights + ctx * per_tok + 768 * 2**20 <= 8000 * 2**20                   # it really fits
    assert engine.choose_ctx(weights, 0, LLAMA_8B, free_mb=5000, on_gpu=True) == engine.MIN_CTX   # tight: minimum
    assert engine.choose_ctx(weights, 0, LLAMA_8B, free_mb=80_000, on_gpu=True) == engine.MAX_CTX
    small = {**LLAMA_8B, "llama.context_length": 4096}
    assert engine.choose_ctx(weights, 0, small, free_mb=80_000, on_gpu=True) == 4096                # never past training
    assert engine.choose_ctx(weights, 0, LLAMA_8B, free_mb=None, on_gpu=True) == 4096               # no measurement
    monkeypatch.setenv("SHANIDAR_CTX", "12288")
    assert engine.choose_ctx(weights, 0, LLAMA_8B, free_mb=5000, on_gpu=True) == 12288


# ---- message conversion ------------------------------------------------------------------------------------------------

def test_ollama_style_messages_become_openai():
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    out = chat.to_openai([
        {"role": "user", "content": "what's this?", "images": [png]},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Erbil"}}},
                                                            {"function": {"name": "get_time", "arguments": {}}}]},
        {"role": "tool", "content": "15:00", "tool_name": "get_time"},
        {"role": "tool", "content": "31C", "tool_name": "get_weather"},
    ])
    assert out[0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,iVBOR")
    calls = out[1]["tool_calls"]
    assert calls[0]["function"]["arguments"] == '{"city": "Erbil"}' and out[1]["content"] is None
    assert out[2]["tool_call_id"] == calls[1]["id"] and out[3]["tool_call_id"] == calls[0]["id"]   # matched by name


# ---- the engine with a (fake) llama-server --------------------------------------------------------------------------

def install(name: str, caps=("completion",), mmproj=False, model_file=None):
    """Put a model into the (test) store as `shanidar pull` would."""
    d = store.model_path(name)
    d.mkdir(parents=True, exist_ok=True)
    gguf(d / (model_file or "model.gguf"), LLAMA_8B)
    files = [{"path": model_file or "model.gguf", "size": 1, "sha256": "0" * 64, "role": "model"}]
    if mmproj:
        (d / "mmproj.gguf").write_bytes(b"x")
        files.append({"path": "mmproj.gguf", "size": 1, "sha256": "0" * 64, "role": "mmproj"})
    (d / "model.json").write_text(json.dumps({"name": name, "caps": list(caps), "files": files, "size": 1,
                                              "license": "test", "repo": "test/test"}))


@pytest.fixture
def fake_server(monkeypatch, tmp_path):
    log = tmp_path / "requests.jsonl"
    monkeypatch.setenv("SHANIDAR_LLAMA_SERVER", str(FAKE))
    monkeypatch.setenv("FAKE_LLAMA_LOG", str(log))
    monkeypatch.setenv("SHANIDAR_LLAMA_BACKEND", "cpu")
    e = engine.Engine(backend="cpu", idle_s=0)
    monkeypatch.setattr(engine, "_ENGINE", e)
    yield e, lambda: [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    e.stop()


def test_engine_starts_on_demand_switches_and_stops(fake_server):
    e, _ = fake_server
    install("smollm2:135m")
    install("gemma3:4b", caps=("completion", "vision"), mmproj=True, model_file="gemma.gguf")
    url = e.ensure("smollm2:135m")
    assert httpx.get(f"{url}/health").status_code == 200 and e.ctx >= engine.MIN_CTX
    first = e.proc
    assert e.ensure("smollm2:135m") == url and e.proc is first                    # reused while loaded
    e.ensure("gemma3:4b")                                                          # one model at a time
    assert first.poll() is not None and e.model == "gemma3:4b"
    e.stop()
    assert e.proc is None and e.status()["running"] is False


def test_engine_reports_a_failed_load(fake_server):
    e, _ = fake_server
    install("broken:1b", model_file="broken.gguf")
    with pytest.raises(engine.EngineError, match="failed to load model"):
        e.ensure("broken:1b")
    with pytest.raises(engine.EngineError, match="not downloaded"):
        e.ensure("llama3.1:8b")


def test_idle_model_is_unloaded_but_not_while_in_use(fake_server, monkeypatch):
    e, _ = fake_server
    install("smollm2:135m")
    e.idle_s = 0.2
    with e.use("smollm2:135m"):
        time.sleep(0.4)
        assert e.unload_if_idle() is False and e.proc.poll() is None              # busy: kept, however long
    assert e.unload_if_idle() is False                                             # just used: kept
    proc = e.proc
    time.sleep(0.4)
    assert e.unload_if_idle() is True and proc.poll() is not None and e.model is None
    e.idle_s = 0
    e.ensure("smollm2:135m")
    e.last_used -= 3600
    assert e.unload_if_idle() is False                                             # idle_s = 0: never unloaded


def test_engine_flags(fake_server):
    e, requests = fake_server
    install("all-minilm", caps=("embedding",))
    install("gemma3:4b", caps=("completion", "vision"), mmproj=True, model_file="gemma.gguf")
    url = e.ensure("all-minilm")
    assert chat.embed(url, "all-minilm", ["a", "b"])["embeddings"][1][0] == pytest.approx(0.2)
    argv = requests()[-1]["argv"]
    assert "--embeddings" in argv and "--jinja" in argv and argv[argv.index("-np") + 1] == "1"
    assert argv[argv.index("--host") + 1] == "127.0.0.1"                           # never on the network
    assert argv[argv.index("--cache-ram") + 1] == "1024"                           # not llama-server's own 8 GB
    e.ensure("gemma3:4b")
    chat.stream_chat(e.url, "gemma3:4b", {"messages": [{"role": "user", "content": "hi"}]}, lambda t: None)
    assert "--mmproj" in requests()[-1]["argv"] and "--embeddings" not in requests()[-1]["argv"]


# ---- the worker using the runner ----------------------------------------------------------------------------------------

class Ctx:
    may_manage_models = True
    def __init__(self):
        self.streamed, self.logs, self.prog = [], [], []

    def log(self, t): self.logs.append(t)

    def stream(self, t): self.streamed.append(t)

    def progress(self, p): self.prog.append(p)

    def should_stop(self): return False

    def models_changed(self): pass


def test_worker_chat_uses_the_runner_for_its_own_models(fake_server, monkeypatch):
    e, requests = fake_server
    install("llama3.1:8b", caps=("completion", "tools"))
    monkeypatch.setattr(runners, "run_chat_ollama", lambda *a: pytest.fail("should not use Ollama"))
    ctx = Ctx()
    res = runners.run_chat({"model": "llama3.1:8b", "messages": [{"role": "user", "content": "hi"}],
                            "options": {"num_predict": 10**6, "temperature": 0}, "think": False}, ctx)
    assert res["message"]["content"] == "Hello from model.gguf" and "".join(ctx.streamed) == "Hello from model.gguf"
    assert res["eval_count"] == 3 and res["prompt_eval_count"] == 11 and res["tokens_per_s"] == 42.5
    body = requests()[-1]["body"]
    assert body["max_tokens"] == runners.MAX_OUTPUT_TOKENS and body["temperature"] == 0     # same cap as Ollama
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    res = runners.run_chat({"model": "llama3.1:8b", "tools": tools,
                            "messages": [{"role": "user", "content": "weather in Erbil?"}]}, Ctx())
    assert res["message"]["tool_calls"] == [{"function": {"name": "get_weather", "arguments": {"city": "Erbil"}}}]


def test_image_to_a_model_without_vision_is_a_job_error(fake_server):
    install("llama3.1:8b", caps=("completion", "tools"))
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    with pytest.raises(runners.JobError, match="image input is not supported"):
        runners.run_chat({"model": "llama3.1:8b", "messages": [{"role": "user", "content": "?", "images": [png]}]}, Ctx())


def test_models_not_in_the_store_still_use_ollama(monkeypatch):
    called = []
    monkeypatch.setattr(runners, "run_chat_ollama", lambda spec, ctx: called.append(spec["model"]) or {"ok": 1})
    assert runners.run_chat({"model": "hermes3:8b", "messages": []}, Ctx()) == {"ok": 1} and called == ["hermes3:8b"]
    assert runners.backend_for("gemma3:4b", pulling=True) == "shanidar"           # in the catalogue
    assert runners.backend_for("hermes3:8b", pulling=True) == "ollama"            # only Ollama has it
    monkeypatch.setattr(runners, "MODEL_BACKEND", "ollama")
    install("smollm2:135m")
    assert runners.backend_for("smollm2:135m") == "ollama"                        # the owner chose Ollama


def test_worker_pull_and_embed_through_the_runner(fake_server, monkeypatch):
    e, _ = fake_server
    done = []

    def fake_pull(model, progress, found=None):
        progress(50, 100)
        progress(100, 100)
        install(model, caps=("embedding",))
        done.append(model)
        return {"size": 100}

    monkeypatch.setattr(store, "pull", fake_pull)
    ctx = Ctx()
    res = runners.run_pull({"model": "all-minilm"}, ctx)
    assert res["engine"] == "shanidar" and done == ["all-minilm"] and ctx.prog[-1]["status"] == "success"
    out = runners.run_embed({"model": "all-minilm", "input": ["x", "y", "z"]}, Ctx())
    assert out["dimensions"] == 3 and len(out["embeddings"]) == 3 and out["engine"] == "shanidar"


def test_worker_advertises_runner_models_and_caps(monkeypatch):
    install("gemma3:4b", caps=("completion", "vision"), mmproj=True, model_file="gemma.gguf")
    monkeypatch.setattr(probe, "_ollama_tags", lambda: None)                      # no Ollama on this PC
    monkeypatch.setattr(probe, "docker_info", lambda: None)
    caps = probe.capabilities(use_gpu=False)
    assert "gemma3:4b" in caps["models"] and caps["model_caps"]["gemma3:4b"] == ["completion", "vision"]
    assert {"chat", "embed", "pull"} <= set(caps["job_types"]) and "shanidar-runner" in caps["runtimes"]


# ---- serve ---------------------------------------------------------------------------------------------------------------

def test_serve_proxies_openai_requests(fake_server):
    from fastapi.testclient import TestClient
    from shanidar.runner.serve import app
    install("smollm2:135m")
    with TestClient(app) as c:
        assert [m["id"] for m in c.get("/v1/models").json()["data"]] == ["smollm2:135m"]
        with c.stream("POST", "/v1/chat/completions", json={"model": "smollm2:135m", "stream": True,
                                                            "messages": [{"role": "user", "content": "hi"}]}) as r:
            text = "".join(r.iter_lines())
        assert "Hello " in text and "[DONE]" in text
        assert c.post("/v1/chat/completions", json={"model": "nope:1b", "messages": []}).status_code == 404


def test_cli_list_and_rm(capsys):
    from shanidar.cli import main as cli
    cli.main(["list"])
    assert "No models yet" in capsys.readouterr().out
    install("smollm2:135m")
    cli.main(["list"])
    assert "smollm2:135m" in capsys.readouterr().out
    cli.main(["rm", "smollm2:135m"])
    assert "removed" in capsys.readouterr().out and not store.installed("smollm2:135m")


def test_warm_up_uses_the_engine_that_will_answer(fake_server, monkeypatch):
    e, _ = fake_server
    install("gemma3:4b", caps=("completion", "vision"), mmproj=True, model_file="gemma.gguf")
    ollama_calls = []
    monkeypatch.setattr(runners.httpx, "post", lambda *a, **kw: ollama_calls.append(a))
    runners.warm_up("gemma3:4b")
    assert e.model == "gemma3:4b" and ollama_calls == []                          # loaded once, on the runner
    runners.warm_up("hermes3:8b")                                                  # only Ollama has this one
    assert ollama_calls and "11434" in ollama_calls[0][0]
