"""The `shanidar plugins` CLI, driven against an in-process coordinator."""
import json
import runpy
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from shanidar.cli.main import main
from shanidar.coordinator.app import create_app

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "plugins"
CAPS = {"job_types": ["batch", "chat"], "images": ["shanidar/py-numpy:1"], "models": ["gemma3:4b"],
        "cpu_cores": 8, "ram_gb": 16, "gpu_name": None, "vram_gb": 0}


@pytest.fixture
def env(tmp_path):
    with TestClient(create_app(tmp_path, sweep=False)) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        alice = {"Authorization": f"Bearer {c.post('/users', json={'name': 'alice'}, headers=admin).json()['api_key']}"}
        yield c, admin, alice


def cli(c, auth, capsys, *argv) -> str:
    c.headers.update(auth)
    main(list(argv), client=c)
    out = capsys.readouterr()
    return out.out + out.err


def test_create_list_show_from_example_files(env, capsys):
    c, _, alice = env
    out = cli(c, alice, capsys, "plugins", "create", "--name", "Word stats", "--kind", "script",
              "--file", str(EXAMPLES / "word_stats.py"), "--description", "count words")
    assert "word-stats" in out and "private" in out
    cli(c, alice, capsys, "plugins", "create", "--name", "Summarizer", "--kind", "prompt",
        "--file", str(EXAMPLES / "summarizer.prompt.md"), "--model", "gemma3:4b")
    out = cli(c, alice, capsys, "plugins", "list", "--mine")
    assert "word-stats" in out and "summarizer" in out
    assert "summarizer" not in cli(c, alice, capsys, "plugins", "list", "--kind", "script")
    out = cli(c, alice, capsys, "plugins", "show", "word-stats")
    assert "output({" in out and "sha256" in out


def test_publish_goes_to_review_then_admin_approves(env, capsys):
    c, admin, alice = env
    out = cli(c, alice, capsys, "plugins", "create", "--name", "CSV stats", "--kind", "script", "--public",
              "--file", str(EXAMPLES / "csv_stats.py"))
    assert "review=pending" in out and "waiting for an admin" in out
    assert "csv-stats v1" in cli(c, admin, capsys, "plugins", "review-queue")
    assert "review=approved" in cli(c, admin, capsys, "plugins", "review", "csv-stats", "1", "approve", "--note", "ok")
    assert "nothing waiting" in cli(c, admin, capsys, "plugins", "review-queue")
    # a new version goes back to review
    assert "review=pending" in cli(c, alice, capsys, "plugins", "update", "csv-stats", "--file",
                                   str(EXAMPLES / "csv_stats.py"), "--changelog", "same code")
    assert "[private" in cli(c, alice, capsys, "plugins", "unpublish", "csv-stats")


def test_install_fork_archive(env, capsys):
    c, admin, alice = env
    cli(c, admin, capsys, "plugins", "create", "--name", "Word stats", "--kind", "script", "--public",
        "--file", str(EXAMPLES / "word_stats.py"))                       # admin: published directly
    assert "installed" in cli(c, alice, capsys, "plugins", "install", "word-stats")
    assert "word-stats" in cli(c, alice, capsys, "plugins", "list", "--installed")
    out = cli(c, alice, capsys, "plugins", "fork", "word-stats", "--new-slug", "my-words")
    assert "my-words" in out and "mine" in out
    assert "archived" in cli(c, alice, capsys, "plugins", "archive", "my-words")


def test_run_builds_the_right_job_for_each_input_form(env, capsys, tmp_path):
    c, admin, alice = env
    cli(c, alice, capsys, "plugins", "create", "--name", "CSV stats", "--kind", "script",
        "--file", str(EXAMPLES / "csv_stats.py"))
    f = tmp_path / "t.csv"
    f.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    out = cli(c, alice, capsys, "plugins", "run", "csv-stats", "--input-file", str(f))
    job_id = int(out.split("job ")[1].split()[0])
    job = c.get(f"/jobs/{job_id}", headers=alice).json()
    assert job["classification"] == "private" and job["name"] == "plugin:csv-stats@v1"
    assert json.loads(job["spec"]["command"][-1]) == "a,b\n1,2\n3,4\n"
    out = cli(c, alice, capsys, "plugins", "run", "csv-stats", "--input-json", '{"csv": "x\\n1"}', "--community")
    job = c.get(f"/jobs/{int(out.split('job ')[1].split()[0])}", headers=alice).json()
    assert job["classification"] == "public" and json.loads(job["spec"]["command"][-1]) == {"csv": "x\n1"}


def test_fallback_rules_cli(env, capsys):
    c, _, alice = env
    out = cli(c, alice, capsys, "fallback", "set", "local/gemma3:4b", "community/gemma3:4b", "openai/gpt-4o",
              "--allow-less-private", "--wait", "10")
    assert '"allow_less_private": true' in out
    out = cli(c, alice, capsys, "fallback", "list")
    assert "local/gemma3:4b -> community/gemma3:4b -> openai/gpt-4o" in out and "wait 10.0s" in out
    with pytest.raises(SystemExit):   # less private without the flag is refused
        cli(c, alice, capsys, "fallback", "set", "local/gemma3:4b", "openai/gpt-4o")
    assert '"ok": true' in cli(c, alice, capsys, "fallback", "clear", "local/gemma3:4b")
    assert "no fallback rules" in cli(c, alice, capsys, "fallback", "list")


def test_run_wait_prints_the_result(env, capsys):
    c, admin, alice = env
    cli(c, alice, capsys, "plugins", "create", "--name", "Word stats", "--kind", "script",
        "--file", str(EXAMPLES / "word_stats.py"))
    w = c.post("/workers/register", json={"name": "pc", "caps": CAPS}, headers=admin).json()
    wh = {"Authorization": f"Bearer {w['token']}"}

    def worker():  # a fake trusted worker finishes the job shortly after it is queued
        for _ in range(50):
            r = c.post("/worker/lease", params={"wait": 0}, headers=wh)
            if r.status_code == 200:
                c.post(f"/worker/jobs/{r.json()['id']}/complete", headers=wh,
                       json={"result": {"words": 3, "normalized_seconds": 1}})
                return
            time.sleep(0.1)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    out = cli(c, alice, capsys, "plugins", "run", "word-stats", "--input", "one two three", "--wait")
    t.join(5)
    assert '"words": 3' in out and "normalized_seconds" not in out


@pytest.mark.parametrize("value, source, target, expected", [
    (5, "km", "mi", 3.107), (1, "lb", "g", 453.592), (250, "mL", "L", 0.25),
    (32, "°F", "K", 273.15), (273.15, "K", "°C", 0), (-40, "C", "F", -40),
])
def test_unit_converter(value, source, target, expected):
    results = []
    data = {"value": value, "from": source, "to": target}
    runpy.run_path(str(EXAMPLES / "unit_converter.py"), init_globals={"INPUT": data, "output": results.append})
    assert results == [{"value": expected, "unit": target}]


@pytest.mark.parametrize("target, error", [("parsec", "Unknown unit"), ("kg", "Incompatible units")])
def test_unit_converter_rejects_invalid_units(target, error):
    with pytest.raises(ValueError, match=error):
        runpy.run_path(str(EXAMPLES / "unit_converter.py"),
                       init_globals={"INPUT": {"value": 1, "from": "m", "to": target}})
