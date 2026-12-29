"""The sandboxed engine: how a volunteer's PC answers other people's AI jobs. A fake `docker` (it starts the fake
llama-server for `docker run`) stands in for Docker, so these run without Docker."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from shanidar.coordinator import scheduler
from shanidar.coordinator.app import create_app
from shanidar.runner import engine, sandbox, store
from shanidar.worker import probe, runners
from tests.test_runner import FAKE, Ctx, install

VM_CAPS = {"isolation": "vm", "docker_gpu": False}


class FakeDocker:
    """Records docker commands; `run -d` starts the fake llama-server on the published port."""

    def __init__(self, leaks=False, image=True, network_opts=None):
        self.calls, self.leaks, self.image, self.containers = [], leaks, image, {}
        self.network_opts = network_opts

    def __call__(self, *args, timeout=120, check=True):
        a = list(args)
        self.calls.append(a)
        out, rc = "", 0
        if a[:2] == ["image", "inspect"]:
            rc = 0 if self.image else 1
        elif a[:2] == ["network", "inspect"]:
            if self.network_opts is None:
                rc = 1
            else:
                out = json.dumps(self.network_opts)
        elif a[:2] == ["network", "create"]:
            self.network_opts = {"com.docker.network.bridge.enable_ip_masquerade": "false"}
        elif a[0] == "run" and "--entrypoint" in a:            # the egress probe
            out = "OPEN\n" if self.leaks else ""
        elif a[:2] == ["run", "-d"]:
            port = a[a.index("-p") + 1].split(":")[1]
            image_at = next(i for i, x in enumerate(a) if x.startswith("ghcr.io/"))
            server_args = a[image_at + 1:]
            server_args[server_args.index("--host") + 1] = "127.0.0.1"
            server_args[server_args.index("--port") + 1] = port
            mount = a[a.index("-v") + 1].rsplit(":", 2)[0]
            server_args = [x.replace("/models/", mount + "/") for x in server_args]
            self.containers[a[a.index("--name") + 1]] = subprocess.Popen([sys.executable, str(FAKE), *server_args])
        elif a[0] == "inspect":
            p = self.containers.get(a[-1])
            out = "true" if p and p.poll() is None else "false"
        elif a[:2] == ["rm", "-f"]:
            p = self.containers.pop(a[2], None)
            if p:
                p.kill()
                p.wait(10)
        r = subprocess.CompletedProcess(a, rc, out, "")
        if check and rc:
            raise sandbox.SandboxError(f"docker {a[0]} failed")
        return r

    def run_args(self):
        return next(c for c in self.calls if c[:2] == ["run", "-d"])


@pytest.fixture
def docker(monkeypatch, tmp_path):
    d = FakeDocker()
    monkeypatch.setattr(sandbox, "_docker", d)
    monkeypatch.setattr(sandbox, "_SANDBOX", None)
    monkeypatch.setenv("FAKE_LLAMA_LOG", str(tmp_path / "req.jsonl"))
    yield d
    if sandbox._SANDBOX:
        sandbox._SANDBOX.stop()
    for p in d.containers.values():
        p.kill()


def test_container_is_locked_down(docker):
    install("gemma3:4b", caps=("completion", "vision"), mmproj=True, model_file="gemma.gguf")
    e = sandbox.SandboxEngine(VM_CAPS)
    url = e.ensure("gemma3:4b")
    a = docker.run_args()
    assert url.startswith("http://127.0.0.1:")
    assert a[a.index("-p") + 1].startswith("127.0.0.1:")                     # published to this PC only
    assert a[a.index("--network") + 1] == sandbox.NETWORK and "host" not in a
    assert a[a.index("-v") + 1].endswith(":/models:ro")                       # model read-only, nothing else
    assert sum(x == "-v" for x in a) == 1
    for flag in ("--read-only", "--rm", "--init"):
        assert flag in a
    assert a[a.index("--cap-drop") + 1] == "ALL" and a[a.index("--security-opt") + 1] == "no-new-privileges"
    assert a[a.index("--log-driver") + 1] == "none"                           # Docker keeps no logs of it
    assert a[a.index("--cache-ram") + 1] == "0"                               # nor llama-server the conversations before this one
    assert a[a.index("--user") + 1] != "0" and "--memory" in a and "--pids-limit" in a
    assert any(x.startswith("ghcr.io/ggml-org/llama.cpp:server-v1.1.0@sha256:") for x in a)   # pinned by digest
    assert "--mmproj" in a and "--gpus" not in a                              # CPU image without Docker GPU
    created = next(c for c in docker.calls if c[:2] == ["network", "create"])
    assert "com.docker.network.bridge.enable_ip_masquerade=false" in created
    assert "com.docker.network.bridge.enable_icc=false" in created
    name = a[a.index("--name") + 1]
    e.stop()
    assert ["rm", "-f", name] in docker.calls and name not in docker.containers


def test_refuses_without_a_vm_sandbox(docker):
    install("gemma3:4b")
    for caps in ({"isolation": "container"}, {}):
        with pytest.raises(engine.EngineError, match="no VM-level sandbox"):
            sandbox.SandboxEngine(caps).ensure("gemma3:4b")
    assert not any(c[:2] == ["run", "-d"] for c in docker.calls)


def test_refuses_when_the_sandbox_network_reaches_the_internet(docker):
    install("gemma3:4b")
    docker.leaks = True
    with pytest.raises(engine.EngineError, match="could reach the internet"):
        sandbox.SandboxEngine(VM_CAPS).ensure("gemma3:4b")
    assert not any(c[:2] == ["run", "-d"] for c in docker.calls)              # fail closed: nothing started


def test_refuses_an_existing_network_that_allows_outbound_traffic(docker):
    install("gemma3:4b")
    docker.network_opts = {"com.docker.network.bridge.enable_ip_masquerade": "true"}
    with pytest.raises(sandbox.SandboxError, match="allows outbound traffic"):
        sandbox.SandboxEngine(VM_CAPS).ensure("gemma3:4b")


def test_needs_the_image_and_uses_vm_runtime_and_gpu(docker):
    install("qwen2.5:7b", caps=("completion", "tools"))
    docker.image = False
    with pytest.raises(engine.EngineError, match="shanidar sandbox pull"):
        sandbox.SandboxEngine(VM_CAPS).ensure("qwen2.5:7b")
    docker.image = True
    e = sandbox.SandboxEngine({"isolation": "vm", "vm_runtime": "runsc", "docker_gpu": True})
    e.ensure("qwen2.5:7b")
    a = docker.run_args()
    assert a[a.index("--runtime") + 1] == "runsc" and "--gpus" in a and "-ngl" in a
    assert any("server-cuda12-v1.1.0@sha256:" in x for x in a)
    probe_run = next(c for c in docker.calls if c[0] == "run" and "--entrypoint" in c)
    assert "--runtime" in probe_run                                           # the network check runs the same way
    e.stop()


def test_owner_limits_bound_the_container(docker):
    from shanidar.worker.limits import Limits
    install("qwen2.5:7b")
    e = sandbox.SandboxEngine(VM_CAPS, Limits(max_cpus=2, max_ram_gb=64))
    e.ensure("qwen2.5:7b")
    a = docker.run_args()
    assert a[a.index("--cpus") + 1] == "2" and int(a[a.index("--memory") + 1][:-1]) <= 64 * 1024
    e.stop()


# ---- the worker: someone else's AI job on a volunteer PC goes to the sandbox, never elsewhere ---------------------

class VolCtx(Ctx):
    needs_vm_here, caps, limits = True, VM_CAPS, None


def test_volunteer_answers_others_jobs_only_in_the_sandbox(docker, monkeypatch):
    install("gemma3:4b")
    monkeypatch.setattr(runners, "run_chat_ollama", lambda *a: pytest.fail("never Ollama for someone else's job"))
    plain = engine.Engine(idle_s=0)
    monkeypatch.setattr(engine, "_ENGINE", plain)
    stopped = []
    monkeypatch.setattr(plain, "stop", lambda: stopped.append(1))
    res = runners.run_chat({"model": "gemma3:4b", "messages": [{"role": "user", "content": "hi"}]}, VolCtx())
    assert res["engine"] == "sandbox" and res["message"]["content"].startswith("Hello from")
    assert stopped                                                            # one model in memory at a time
    install("all-minilm", caps=("embedding",))
    out = runners.run_embed({"model": "all-minilm", "input": ["a", "b"]}, VolCtx())
    assert out["engine"] == "sandbox" and len(out["embeddings"]) == 2
    assert "--embeddings" in [c for c in docker.calls if c[:2] == ["run", "-d"]][-1]


def test_ollama_only_models_are_never_answered_for_others(docker, monkeypatch):
    monkeypatch.setattr(runners, "run_chat_ollama", lambda *a: pytest.fail("never Ollama for someone else's job"))
    with pytest.raises(RuntimeError, match="not downloaded"):
        runners.run_chat({"model": "hermes3:8b", "messages": []}, VolCtx())


def test_owners_own_jobs_keep_the_normal_engines(monkeypatch):
    called = []
    monkeypatch.setattr(runners, "run_chat_ollama", lambda spec, ctx: called.append(1) or {"ok": 1})

    class OwnCtx(Ctx):
        needs_vm_here = False
    assert runners.run_chat({"model": "hermes3:8b", "messages": []}, OwnCtx()) == {"ok": 1} and called


def test_worker_advertises_the_sandbox_only_with_a_vm_and_the_image(docker, monkeypatch):
    install("gemma3:4b")
    caps = {"isolation": "vm", "docker_gpu": False}
    probe.sandbox_caps(caps)
    assert caps["sandbox_engine"] == {"backend": "cpu", "models": ["gemma3:4b"]}
    caps = {"isolation": "container"}
    probe.sandbox_caps(caps)
    assert "sandbox_engine" not in caps
    docker.image = False
    caps = {"isolation": "vm"}
    probe.sandbox_caps(caps)
    assert "sandbox_engine" not in caps


# ---- placement ------------------------------------------------------------------------------------------------------

SB = {"job_types": ["chat"], "models": ["gemma3:4b", "hermes3:8b"], "isolation": "vm",
      "sandbox_engine": {"backend": "cpu", "models": ["gemma3:4b"]}}


def test_can_answer_rule():
    assert scheduler.can_answer("chat", "gemma3:4b", SB, trusted=False, own_pc=False)
    assert not scheduler.can_answer("chat", "hermes3:8b", SB, trusted=False, own_pc=False)      # Ollama-only
    assert not scheduler.can_answer("chat", "gemma3:4b", {**SB, "isolation": "container"}, False, False)
    assert not scheduler.can_answer("chat", "gemma3:4b", {**SB, "sandbox_engine": None}, False, False)
    assert scheduler.can_answer("chat", "hermes3:8b", SB, trusted=True, own_pc=False)           # trusted: as before
    assert scheduler.can_answer("chat", "hermes3:8b", SB, trusted=False, own_pc=True)           # own PC: as before


def test_gateway_and_scheduler_agree_about_volunteers(tmp_path):
    app = create_app(tmp_path, sweep=False)
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        bob = {"Authorization": f"Bearer {c.post('/users', json={'name': 'bob'}, headers=admin).json()['api_key']}"}
        code = c.post("/admin/join-codes", json={"uses": 2}, headers=admin).json()["code"]
        plain = c.post("/workers/join", json={"code": code, "name": "plain", "caps": {**SB, "sandbox_engine": None}}).json()
        r = c.post("/v1/chat/completions", headers=bob, json={"model": "community/gemma3:4b",
                                                               "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 404                     # only an unsandboxed volunteer has it: refused, not queued
        sbx = c.post("/workers/join", json={"code": code, "name": "sandboxed", "caps": SB}).json()
        job = c.post("/chat", headers=bob, json={"messages": [{"role": "user", "content": "hi"}], "model": "gemma3:4b"}).json()
        assert c.post("/worker/lease", params={"wait": 0}, headers={"Authorization": f"Bearer {plain['token']}"}).status_code == 204
        got = c.post("/worker/lease", params={"wait": 0}, headers={"Authorization": f"Bearer {sbx['token']}"}).json()
        assert got["id"] == job["id"]
        r = c.post("/v1/chat/completions", headers=bob, json={"model": "community/hermes3:8b",
                                                               "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 404                     # in Ollama only: no sandbox can answer it


# ---- "can this PC take AI jobs from others?" ------------------------------------------------------------------------

@pytest.mark.parametrize("docker,models,trusted,image,missing,ready", [
    (None, ["gemma3:4b"], False, True, "docker", False),
    ({"isolation": "container"}, ["gemma3:4b"], False, True, "vm", False),
    ({"isolation": "vm", "docker_gpu": True}, ["gemma3:4b"], False, False, "image", False),
    ({"isolation": "vm"}, [], False, True, "model", False),
    ({"isolation": "vm"}, ["gemma3:4b"], False, True, None, True),
    (None, ["gemma3:4b"], True, False, None, True),                 # trusted PCs use their normal engine
])
def test_readiness_names_what_is_missing(docker, models, trusted, image, missing, ready):
    r = sandbox.readiness(docker, models, trusted, image_check=lambda _: image)
    assert r["missing"] == missing and bool(r["ready"]) == ready and r["reason"]
    if missing == "image":
        assert r["image_mb"] == sandbox.IMAGE_MB["cuda"] and "2.5 GB" in r["reason"] and "sandbox pull" in r["reason"]


def test_worker_status_says_whether_it_takes_ai_jobs(tmp_path, monkeypatch):
    from shanidar.cli import worker_cmd
    (tmp_path / "worker.json").write_text(json.dumps({"url": "http://c", "worker_id": 1, "token": "t", "user": "ali"}))
    monkeypatch.setattr(sandbox, "image_present", lambda _: False)
    out = worker_cmd.status(tmp_path, docker={"isolation": "vm", "docker_gpu": False})
    assert "AI jobs from others: no - the AI sandbox isn't downloaded yet: shanidar sandbox pull (about 0.3 GB)" in out
    out = worker_cmd.status(tmp_path, docker={"isolation": "container"})
    assert "AI jobs from others: no - this PC has no VM-level sandbox" in out
    monkeypatch.setattr(sandbox, "image_present", lambda _: True)
    install("gemma3:4b")
    assert "AI jobs from others: yes - ready" in worker_cmd.status(tmp_path, docker={"isolation": "vm"})


def test_sandbox_status_json_for_the_installers(monkeypatch, capsys, tmp_path):
    from shanidar.cli import main as cli
    from shanidar.worker import agent
    monkeypatch.setattr(agent, "HOME", tmp_path)                       # a volunteer, not this (trusted) laptop
    monkeypatch.setattr(probe, "docker_info", lambda: {"isolation": "vm", "isolation_detail": "WSL2", "docker_gpu": True})
    monkeypatch.setattr(sandbox, "image_present", lambda _: False)
    cli.main(["sandbox", "status", "--json"])
    state = json.loads(capsys.readouterr().out)
    assert state["missing"] == "image" and state["image_mb"] == 2515 and state["backend"] == "cuda"
    monkeypatch.setattr(probe, "docker_info", lambda: {"isolation": "container", "isolation_detail": "host"})
    with pytest.raises(SystemExit, match="not downloading"):
        cli.main(["sandbox", "pull"])                                  # never downloads where it can't be used
