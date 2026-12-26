"""Measure `shanidar code` on the fixed tasks in tasks.py, with a model on this PC (through Ollama).

    uv run python scripts/code_eval/run.py --model qwen2.5-coder:7b --runs 3 --out results.jsonl
    uv run python scripts/code_eval/run.py --show results.jsonl [other.jsonl]        # tables, side by side

The assistant works in a throwaway folder and gets a "yes" for every change there. Programs, the assistant's as well as the check, run only
inside Shanidar's OS sandbox (no internet, none of your files, no writing), because a model wrote them. Only `python file.py` is allowed; every
other command gets a "no". Without a working sandbox nothing is run at all.

Models answer differently every time. So that two versions of the assistant can be compared, run 1 always uses the same random seed and the same
folder, run 2 the next, and so on: as long as both versions send the model the same text, they get the same answer. Still, a few of 30 more
or less can be chance: look at which tasks changed and why ("log" in the results) before believing a number.
"""
import argparse
import collections
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import httpx                                                   # noqa: E402
from tasks import TASKS                                        # noqa: E402

from shanidar.cli import code                                  # noqa: E402
from shanidar.runner import ossandbox, store                   # noqa: E402

OLLAMA, LIMIT_S = "http://localhost:11434", 150
PYTHON = re.compile(r"(?:python3?|py) (?:\./)?([\w/\\-]+\.py)")


def in_sandbox(folder: Path, script: str, wait: float = 20) -> tuple[int, str]:
    """Run one Python file of the project in the OS sandbox. The folder is only readable in there."""
    out: list[bytes] = []
    runner = ("import runpy, sys, traceback; sys.stderr = sys.stdout; sys.path.insert(0, sys.argv[1]); sys.dont_write_bytecode = True; import os; os.chdir(sys.argv[1]); "
              "sys.argv = sys.argv[2:]\ntry:\n    runpy.run_path(sys.argv[0], run_name='__main__'); code = 0\nexcept SystemExit as e:\n    code = e.code or 0\n"
              "except BaseException:\n    traceback.print_exc(); code = 1\nprint('\\n@@EXIT', code if isinstance(code, int) else 1, flush=True)")
    p = ossandbox.launch([str(ossandbox.python_exe()), "-E", "-s", "-S", "-c", runner, str(folder), script], [*ossandbox.own_folders(), folder], folder)
    t = threading.Thread(target=lambda: out.append(b"".join(iter(lambda: p.stdout.read(4096), b""))), daemon=True)
    t.start()
    t.join(wait)
    (getattr(p, "close", None) or p.kill)()
    t.join(5)
    text = b"".join(out).decode("utf-8", "replace").replace("\r\n", "\n")
    body, found, exit_code = text.rpartition("\n@@EXIT ")
    return (int(exit_code.strip() or 1), body) if found else (124, text + "\n(stopped: it ran too long)")


class Judge(code.UI):
    """Answers the assistant's questions like a user who trusts it in this throwaway folder, and counts what it asked."""

    def __init__(self):
        super().__init__(out=io.StringIO(), inp=io.StringIO())
        self.changes = self.commands = self.refused = 0

    def ask(self, question: str) -> bool:
        ok = True
        if "run it" in question:
            command = self.out.getvalue().rpartition(") ---\n  ")[2].splitlines()[0].strip()
            ok = bool(PYTHON.fullmatch(command))
            self.commands += 1
            self.refused += not ok
        elif "apply this change" in question:
            self.changes += 1
        self.write(f"{question} [{'y' if ok else 'n'}]\n")
        return ok



class Direct(httpx.BaseTransport):
    """The assistant talks to a gateway; here straight to Ollama, which knows no "local/"."""

    def __init__(self, seed: int):
        self.real, self.seed = httpx.HTTPTransport(), seed

    def handle_request(self, request):
        body = json.loads(request.content)
        body["model"] = body["model"].removeprefix("local/")
        body["seed"] = self.seed
        return self.real.handle_request(httpx.Request("POST", f"{OLLAMA}/v1/chat/completions", json=body, extensions=request.extensions))


def one(task, model: str, folder: Path, seed: int) -> dict:
    for name, text in task.files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8", newline="")
    before, ui, t0 = {n: (folder / n).read_bytes() for n in task.files}, Judge(), time.time()

    def run(command, **kw):
        m = PYTHON.fullmatch(command.strip())
        exit_code, out = in_sandbox(folder, m[1]) if m else (1, "not allowed here")
        return subprocess.CompletedProcess(command, exit_code, out.encode(), b"")
    code.subprocess = type("OnlyInTheSandbox", (), {"run": staticmethod(run), "TimeoutExpired": subprocess.TimeoutExpired, "DEVNULL": subprocess.DEVNULL})
    # what the model worked on before changes its answers a little, even with the same seed: so every task starts with a freshly loaded one
    httpx.post(f"{OLLAMA}/api/generate", json={"model": model, "keep_alive": 0}, timeout=LIMIT_S)
    httpx.post(f"{OLLAMA}/api/generate", json={"model": model}, timeout=LIMIT_S)
    t0 = time.time()
    code.secrets = type("Fixed", (), {"token_hex": staticmethod(lambda n: "ab" * n)})          # the random mark around AGENTS.md
    http = httpx.Client(transport=Direct(seed), base_url="http://gateway", timeout=httpx.Timeout(LIMIT_S, connect=5))
    code.run(http, f"local/{model}", task.ask, root=folder, ui=ui)
    log = ui.out.getvalue()
    now = {str(p.relative_to(folder)).replace("\\", "/"): p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    why = ""
    if task.unchanged and now != before:
        why = "it changed files"
    if task.answer and not all(w in log for w in task.answer):
        why = why or "the answer isn't right"
    if task.check:
        (folder / "check.py").write_text(task.check, encoding="utf-8")
        exit_code, out = in_sandbox(folder, "check.py")
        if exit_code:
            why = (out.strip().splitlines() or ["check failed"])[-1][:200]
    return {"ok": not why, "why": why, "seconds": round(time.time() - t0, 1), "tools": len(re.findall(r"^  · \w+\(", log, re.M)), "changes": ui.changes,
            "commands": ui.commands, "refused": ui.refused, "changed": now != before, "log": log[-6000:]}


def show(files: list[Path]) -> None:
    tables, models = {}, []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            key = f"{f.stem}: {r['model']}"
            models += [key] if key not in models else []
            tables.setdefault(r["task"], collections.defaultdict(list))[key].append(r)
    width = max(len(m) for m in models) + 2
    print("task".ljust(10) + "".join(m.ljust(width) for m in models))
    for task, by in tables.items():
        print(task.ljust(10) + "".join(f"{sum(r['ok'] for r in by[m])}/{len(by[m])}".ljust(width) for m in models))
    for name, of in (("right", lambda rs: f"{sum(r['ok'] for r in rs)}/{len(rs)}"), ("seconds", lambda rs: f"{sum(r['seconds'] for r in rs) / max(1, len(rs)):.0f} each"),
                     ("untouched", lambda rs: sum(not r["changed"] for r in rs if r["task"] != "question"))):
        print(name.ljust(10) + "".join(str(of([r for by in tables.values() for r in by[m]])).ljust(width) for m in models))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen2.5-coder:7b")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--only", help="comma-separated task names")
    p.add_argument("--out", type=Path)
    p.add_argument("--show", type=Path, nargs="+")
    p.add_argument("--one", help=argparse.SUPPRESS)
    p.add_argument("--seed", type=int, default=1, help="the seed of the first run (default 1)")
    a = p.parse_args()
    if a.show:
        return show(a.show)
    home = Path(tempfile.gettempdir()) / "shanidar-code-eval"
    home.mkdir(exist_ok=True)
    store.HOME = home                                              # never the owner's ~/.shanidar
    if a.one:
        folder = home / f"project-{a.one}"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        try:
            print("@@RESULT" + json.dumps(one(next(t for t in TASKS if t.name == a.one), a.model, folder, a.seed)))
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        return
    state = ossandbox.status()
    if not state.get("ok"):
        sys.exit(f"not run: programs written by a model only run in the sandbox, and it can't be used here ({state.get('reason')})")
    names = [n for n in (a.only or "").split(",") if n] or [t.name for t in TASKS]
    for n in range(a.runs):
        for name in names:
            t0, r = time.time(), None
            try:                                                   # each in a process of its own, so one that hangs costs only itself
                out = subprocess.run([sys.executable, "-X", "utf8", __file__, "--one", name, "--model", a.model, "--seed", str(a.seed + n)], capture_output=True, text=True, encoding="utf-8",
                                     timeout=LIMIT_S)
                line = next((x for x in out.stdout.splitlines() if x.startswith("@@RESULT")), None)
                r = json.loads(line[8:]) if line else {"why": "crashed: " + (out.stderr.strip().splitlines() or ["?"])[-1][:200]}
            except subprocess.TimeoutExpired:
                r = {"why": f"no end after {LIMIT_S} s"}
            r = {"task": name, "model": a.model, "seed": a.seed + n, "ok": False, "seconds": round(time.time() - t0, 1), "changed": False, "log": "", **r}
            print(f"{n + 1} {name:<10} {'right' if r['ok'] else 'WRONG'} {r['seconds']:>6} s  {r.get('tools', 0)} tools  {r['why']}", flush=True)
            if a.out:
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
