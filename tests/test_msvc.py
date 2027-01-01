"""A fresh Windows without Microsoft's C++ runtime: said in words before anything big is downloaded, and never as a number."""
import re
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_runner import FAKE, install
from test_start import go, pc  # noqa: F401

from shanidar.cli import worker_cmd
from shanidar.runner import cli as runner_cli
from shanidar.runner import engine, msvc, store
from shanidar.worker import probe

ROOT = Path(__file__).resolve().parents[1]


def dll(p: Path, machine=msvc.X64) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    head = bytearray(512)
    head[:2] = b"MZ"
    struct.pack_into("<I", head, 0x3C, 0x80)
    head[0x80:0x84] = b"PE\0\0"
    struct.pack_into("<H", head, 0x84, machine)
    p.write_bytes(head)


@pytest.fixture
def windows(tmp_path, monkeypatch):
    """A Windows with these files in its own folder. `windows` is that folder."""
    monkeypatch.setattr(msvc, "_windows", lambda: True)
    monkeypatch.setenv("SystemRoot", str(tmp_path / "Windows"))
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    monkeypatch.delenv("SHANIDAR_LLAMA_SERVER", raising=False)
    s = tmp_path / "Windows" / "System32"
    for n in msvc.FILES:
        dll(s / n)
    return s


def test_all_there(windows):
    assert msvc.missing() == [] and msvc.problem() is None


@pytest.mark.parametrize("name", msvc.FILES)
@pytest.mark.parametrize("how", ["gone", "32 bit", "empty", "no program", "only in PATH", "ARM"])
def test_one_is_missing(windows, tmp_path, name, how):
    p = windows / name
    p.unlink()
    if how in ("32 bit", "ARM"):
        dll(p, {"32 bit": 0x14C, "ARM": 0xAA64}[how])
    elif how in ("empty", "no program"):
        p.write_bytes(b"" if how == "empty" else b"MZ" + b"\xff" * 200)
    elif how == "only in PATH":
        dll(tmp_path / "bin" / name)
    if how == "only in PATH":
        assert msvc.missing() == []
        return
    assert msvc.missing() == [name]
    said = msvc.problem()
    assert "Microsoft Visual C++ Redistributable" in said and msvc.INSTALLER in said and "administrator rights" in said and "0x" not in said


def test_other_systems_and_an_engine_of_your_own(windows, monkeypatch):
    (windows / msvc.FILES[0]).unlink()
    monkeypatch.setenv("SHANIDAR_LLAMA_SERVER", "x")
    assert msvc.problem() is None
    monkeypatch.delenv("SHANIDAR_LLAMA_SERVER")
    monkeypatch.setattr(msvc, "_windows", lambda: False)
    assert msvc.missing() == [] and msvc.problem() is None and msvc.explain(0xC0000135) is None


@pytest.mark.parametrize("code,ours", [(0xC0000135, True), (0xC0000135 - 2**32, True), (0xC000007B, True), (0xC0000139, True), (0, False), (1, False), (0xC0000005, False), (-9, False), (None, False)])
def test_numbers_in_words(windows, code, ours):
    said = msvc.explain(code)
    assert (said is not None) is ours and (not ours or msvc.INSTALLER in said)


# ---- where it is said -----------------------------------------------------------------------------------------------------------------
@pytest.fixture
def fresh(windows, monkeypatch):
    (windows / "VCRUNTIME140_1.dll").unlink()
    monkeypatch.setattr(store, "fetch", lambda *a, **k: pytest.fail("something was downloaded"))
    return windows


def test_before_a_download(fresh, monkeypatch):
    with pytest.raises(store.StoreError, match="Redistributable"):
        runner_cli.pull("gemma3:4b")
    monkeypatch.setattr(store, "host_key", lambda: "windows")
    for backend in ("cpu", "vulkan", "cuda"):
        with pytest.raises(store.StoreError, match="Redistributable"):
            store.server_binary(backend)


def test_someone_types_shanidar_for_the_first_time(pc, monkeypatch, fresh):  # noqa: F811
    out, ended = go(monkeypatch, "1\n1\n")
    assert "Redistributable" in out and msvc.INSTALLER in out and "I need an AI model first" not in out and ended == 1 and "Traceback" not in out


def test_before_the_engine_starts(fresh, monkeypatch):
    install("gemma3:4b")
    e = engine.Engine(backend="vulkan", idle_s=0)
    monkeypatch.setattr(e, "_launch", lambda *a, **k: pytest.fail("it was started"))
    with pytest.raises(engine.EngineError, match="Redistributable"):
        e.ensure("gemma3:4b")
    assert engine.gpu_failures() == {}                                                          # the graphics card isn't to blame


@pytest.mark.parametrize("gone", [True, False])
def test_the_program_ends_before_it_begins(windows, monkeypatch, gone):
    """It looked as if everything was there, and then Windows didn't start it."""
    install("gemma3:4b")
    monkeypatch.setenv("SHANIDAR_LLAMA_SERVER", str(FAKE))
    started = []

    def spawn(self, args, *a):
        started.append(args)
        if gone:
            monkeypatch.delenv("SHANIDAR_LLAMA_SERVER", raising=False)
            (windows / msvc.FILES[0]).unlink(missing_ok=True)
        return SimpleNamespace(poll=lambda: 0xC0000135, terminate=lambda: None, wait=lambda t=None: 0), "http://127.0.0.1:9"
    monkeypatch.setattr(engine.Engine, "_spawn", spawn)
    monkeypatch.setattr(engine.Engine, "gpu_devices", lambda *a, **k: ["GPU0"])
    monkeypatch.setattr(engine, "low_ram_mb", lambda: 0)
    with pytest.raises(engine.EngineError, match="Redistributable") as err:
        engine.Engine(backend="vulkan", idle_s=0).ensure("gemma3:4b")
    assert "3221225781" not in str(err.value) and "0xC" not in str(err.value)
    assert len(started) == (1 if gone else 2) and (engine.gpu_failures() == {}) is gone           # the CPU build would need the same files; anything else gets its second try


def test_this_pc_offers_no_models(fresh):
    install("gemma3:4b")
    caps = {"models": []}
    probe.runner_caps(caps)
    assert caps == {"models": []}
    line = worker_cmd.ai_jobs_line({}, docker=None)
    assert line.startswith("AI jobs from others: no - Models can't run on this PC yet") and msvc.INSTALLER in line


def test_installers_and_guides_say_the_same():
    for f in ("scripts/install.ps1", "scripts/install-worker.ps1"):
        text = (ROOT / f).read_text(encoding="utf-8")
        assert all(n in text for n in msvc.FILES) and msvc.INSTALLER in text and "administrator rights" in text
        assert not re.search(r"(?i)(irm|iwr|Invoke-WebRequest|Start-Process|curl)[^\n]*vc_redist", text)              # never downloaded or started by us
    for f in ("docs/cli.md", "docs/join-as-volunteer.md"):
        assert msvc.INSTALLER in (ROOT / f).read_text(encoding="utf-8")
