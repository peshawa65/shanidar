"""End-to-end check of the packaged desktop app, on any system: python desktop/smoke.py <the app's program> [--chat] [--outside] [--in-home]

It opens the real app with its own empty folder, in "Use AI on this PC" mode, and checks that the window loads, the gateway
answers on 127.0.0.1 only, a second launch ends itself, and that nothing is left after the app is killed.
--chat also downloads smollm2:135m (145 MB) and asks it something, so the model engine is running when the app is killed.
--outside also adds a model from Hugging Face, which runs only inside the system's sandbox. If the app says the sandbox can't be
used here, that is a failure too: the app is right to refuse, but the sandbox has a gap.
--in-home keeps the app's data in the home folder, where people have it, instead of the temporary folder. Test both: the sandbox
must hide the owner's files wherever they are.
Needs psutil and httpx."""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import psutil

OUTSIDE = "hf.co/bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M"


def until(what: str, check, seconds: float = 60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            if got := check():
                return got
        except (OSError, ValueError, httpx.HTTPError, psutil.Error):
            pass
        time.sleep(0.25)
    raise AssertionError(f"{what} (waited {seconds:.0f} s)")


failed = []


def step(what: str, f):
    """Go on after a failure, so one run on a far-away computer tells everything it can."""
    try:
        said = f()
        print(f"ok: {what}" + (f": {said}" if said else ""), flush=True)
        return True
    except (Exception, SystemExit) as e:
        failed.append(what)
        print(f"FAILED: {what}: {type(e).__name__}: {str(e)[:600]}", flush=True)
        return False


def show_logs(home: Path) -> None:
    for name in ("app.log", "helper.log"):
        if (home / name).exists():
            print(f"--- {name}\n" + (home / name).read_text(encoding="utf-8", errors="replace")[-3000:])


def main(app: Path, chat: bool, outside: bool, home: Path) -> None:
    (home / "settings.json").write_text('{"mode": "local"}', encoding="utf-8")
    env = {**os.environ, "SHANIDAR_DESKTOP_HOME": str(home)}
    began = time.monotonic()
    p = psutil.Popen([str(app)], env=env)
    try:
        look(app, chat, outside, home, env, began, p)
    finally:
        for x in [p, *(p.children(recursive=True) if p.is_running() else [])]:
            try:
                x.kill()
            except psutil.Error:
                pass


def look(app: Path, chat: bool, outside: bool, home: Path, env: dict, began: float, p: psutil.Popen) -> None:
    until("the settings window loaded", lambda: "settings page ready" in (home / "app.log").read_text(encoding="utf-8"))
    port = until("the gateway started", lambda: json.loads((home / "settings.json").read_text(encoding="utf-8")).get("port"))
    url = f"http://127.0.0.1:{port}"
    until("the gateway answers", lambda: httpx.get(url + "/health").json()["ok"])
    print(f"ok: window and gateway up after {time.monotonic() - began:.1f} s", flush=True)
    key = (home / "gateway" / "admin.key").read_text(encoding="utf-8").strip()
    # direct children only: the sandbox's self-test runs the same program further down
    helpers = lambda: [c for c in p.children() if "shanidar-helper" in c.name()]  # noqa: E731

    def private():
        heard = {c.laddr.ip for c in helpers()[0].net_connections("tcp") if c.status == psutil.CONN_LISTEN}
        assert heard == {"127.0.0.1"}, f"the helper listens on {heard}"
        assert not any(key in " ".join(x.cmdline()) for x in [p, *p.children(recursive=True)]), "the key is on a command line"
    step("listens on 127.0.0.1 only, and the key is on no command line", private)

    def twice():
        second = subprocess.Popen([str(app)], env=env)
        until("a second launch ends itself", lambda: second.poll() is not None, 20)
        assert p.is_running(), "the first one is gone"
        assert len(helpers()) == 1, f"helpers: {helpers()}"
    step("a second launch ends itself and starts nothing", twice)

    api = httpx.Client(base_url=url, headers={"Authorization": f"Bearer {key}"}, timeout=180)
    pc = until("this PC joined its own gateway", lambda: next((w for w in api.get("/models/mine").json() if w["can_add"]), None))["worker_id"]

    def ask(model: str) -> str:
        until(f"{model} is offered", lambda: any(m["id"] == f"local/{model}" for m in api.get("/v1/models").json()["data"]), 30)
        t = time.monotonic()
        r = api.post("/v1/chat/completions", json={"model": f"local/{model}", "max_tokens": 24,
                                                   "messages": [{"role": "user", "content": "Name one colour."}]})
        assert r.status_code == 200, r.text[:500]
        text = r.json()["choices"][0]["message"]["content"].strip()
        assert text, "an empty answer"
        return f"{time.monotonic() - t:.1f} s: {text[:60]!r}"

    def pull(body: dict) -> None:
        r = api.post("/models/pull", json={"worker_ids": [pc], **body})
        assert r.status_code == 200, r.text[:500]
        job = r.json()["pulls"][0]["job_id"]
        done = until("the download finished", lambda: (j := api.get(f"/jobs/{job}").json())["state"] in ("succeeded", "failed") and j, 300)
        assert done["state"] == "succeeded", done["error"]

    def from_outside():
        job = api.post("/models/lookup", json={"model": OUTSIDE, "worker_id": pc}).json()["job_id"]
        found = until("the lookup finished", lambda: (x := api.get(f"/models/lookup/{job}").json())["state"] in ("succeeded", "failed") and x, 120)
        assert found["state"] == "succeeded", found["error"]
        found = found["result"]
        if found["problem"]:
            raise AssertionError(f"not run, because the sandbox can't be used here. The app refuses and says: {found['problem']}")
        pull({"model": found["name"], "lookup_id": found["lookup_id"]})
        return ask(found["name"])

    def from_the_list():
        pull({"model": "smollm2:135m"})
        return ask("smollm2:135m")
    if outside:
        step("a Hugging Face model, in the sandbox", from_outside)
    chatted = chat and step("a model from Shanidar's list", from_the_list)

    def killed():
        everything = [p, *p.children(recursive=True)]
        names = sorted({x.name() for x in everything})
        assert not chatted or any("llama-server" in n for n in names), f"no model engine among {names}"
        t = time.monotonic()
        p.kill()
        left = lambda: [x for x in everything if x.is_running() and x.status() != psutil.STATUS_ZOMBIE]  # noqa: E731
        try:
            until("everything stopped", lambda: not left(), 20)
        except AssertionError:
            raise AssertionError(f"still running: {left()}") from None
        return f"all {len(everything)} processes gone after {time.monotonic() - t:.1f} s ({', '.join(names)})"
    step("killed, and nothing is left", killed)
    if failed:
        raise SystemExit("FAILED: " + "; ".join(failed))


if __name__ == "__main__":
    flags = set(sys.argv[2:])
    where = Path.home() if "--in-home" in flags else None
    with tempfile.TemporaryDirectory(prefix="shanidar-smoke-", ignore_cleanup_errors=True, dir=where) as d:
        try:
            main(Path(sys.argv[1]).resolve(), "--chat" in flags, "--outside" in flags, Path(d))
        except BaseException:
            show_logs(Path(d))
            raise
