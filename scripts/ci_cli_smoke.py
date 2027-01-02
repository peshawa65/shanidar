"""Try the installed command line as a person would, on any system:  python scripts/ci_cli_smoke.py <the shanidar program>

--help, download a tiny model, chat, serve and ask over HTTP, a model from outside our list in the OS sandbox, remove. Uses only
the standard library and a temporary folder. Exit code 0 = everything worked."""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PROGRAM = [str(Path(sys.argv[1]).resolve())]
HOME = Path(tempfile.mkdtemp(prefix="shanidar-cli-", dir=Path.home()))     # in the home folder: that is what the sandbox hides
ENV = {**os.environ, "SHANIDAR_RUNNER_HOME": str(HOME), "SHANIDAR_WORKER_HOME": str(HOME / "worker"), "PYTHONIOENCODING": "utf-8"}
ENV.setdefault("SHANIDAR_LLAMA_BACKEND", "metal" if sys.platform == "darwin" else "cpu")     # small, and the same everywhere
TINY, OUTSIDE = "smollm2:135m", "hf.co/bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M"


def run(*args: str, typed: str = "", ok: bool = True) -> str:
    t = time.monotonic()
    r = subprocess.run([*PROGRAM, *args], input=typed.encode(), capture_output=True, env=ENV, timeout=600)
    out = (r.stdout + r.stderr).decode("utf-8", "replace").replace("\r", "\n")
    last = [ln for ln in out.splitlines() if ln.strip() and "%" not in ln]
    print(f"$ shanidar {' '.join(args)}   [{time.monotonic() - t:.1f}s, exit {r.returncode}]\n    " + "\n    ".join(last[-6:]), flush=True)
    if ok and r.returncode:
        raise SystemExit(f"shanidar {args[0]} failed")
    return out


def answer_only(*args: str, typed: str = "") -> str:
    """What another program gets: stdout, and nothing of ours in it."""
    r = subprocess.run([*PROGRAM, *args], input=typed.encode(), capture_output=True, env=ENV, timeout=600)
    out, err = (x.decode("utf-8", "replace").strip() for x in (r.stdout, r.stderr))
    print(f"$ shanidar {' '.join(args)}   [exit {r.returncode}]\n    stdout: {out[-300:]}\n    stderr: {err[-300:]}", flush=True)
    assert r.returncode == 0 and "loading" in err and "loading" not in out, "shanidar run didn't keep its notes out of the answer"
    return out


def main() -> None:
    assert "pull" in run("--help")
    for _ in range(2):
        run("--help")                          # start-up time once the system has seen the program
    assert "is ready" in run("pull", TINY)
    assert "smollm2:135m" in run("list")
    assert len(answer_only("run", TINY, "Name one colour. 🙂")) > 1, "no answer"
    assert len(answer_only("run", TINY, typed="Name one colour. 🙂\n")) > 1, "no answer to a question from a pipe"

    server = subprocess.Popen([*PROGRAM, "serve", "--port", "11987"], env=ENV, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        ask = urllib.request.Request("http://127.0.0.1:11987/v1/chat/completions", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"model": TINY, "max_tokens": 8, "messages": [{"role": "user", "content": "Hi"}]}).encode())
        for attempt in range(60):
            try:
                answer = json.load(urllib.request.urlopen(ask, timeout=120))
                break
            except OSError:
                assert server.poll() is None and attempt < 59, "serve did not start"
                time.sleep(1)
        print("serve answered:", answer["choices"][0]["message"]["content"][:60].replace("\n", " "), flush=True)
    finally:
        server.terminate()
        server.wait(20)

    out = run("sandbox", "check", ok=False)
    if "OK, closed" in out:
        assert "matches the publisher's checksum" in run("pull", OUTSIDE, "--yes")
        assert len(answer_only("run", OUTSIDE, "Name one colour.")) > 1, "no answer from the sandbox"
        run("rm", OUTSIDE)
    else:
        print("The OS sandbox can't be used on this machine, so models from outside our list weren't tried.")
        if os.environ.get("SHANIDAR_EXPECT_SANDBOX"):
            raise SystemExit("but it was expected to work here")
    assert "removed" in run("rm", TINY) and "No models yet" in run("list")
    print("ALL OK")


if __name__ == "__main__":
    try:
        main()
    finally:
        import shutil
        for _ in range(20):                    # Windows keeps a stopped program's files locked for a moment
            shutil.rmtree(HOME, ignore_errors=True)
            if not HOME.exists():
                break
            time.sleep(0.5)
