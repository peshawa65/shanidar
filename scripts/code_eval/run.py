"""Measure `shanidar code` on the fixed tasks in tasks.py, with a model on this PC (through Ollama).

    uv run python scripts/code_eval/run.py --model qwen2.5-coder:7b --runs 3 --out results.jsonl
    uv run python scripts/code_eval/run.py --set check --runs 3 --out check.jsonl     # tasks nobody looks into: for the final number
    uv run python scripts/code_eval/run.py --show results.jsonl [other.jsonl]        # tables, side by side

The assistant works in a throwaway folder and gets a "yes" for every change there. Programs, the assistant's as well as the check, run only
inside Shanidar's OS sandbox (no internet, none of your files, no writing), because a model wrote them. Only `python file.py` is allowed; every
other command gets a "no". Without a working sandbox nothing is run at all.

Models answer differently every time. So that two versions of the assistant can be compared, run 1 always uses the same random seed and the same
folder, run 2 the next, and so on: as long as both versions send the model the same text, they nearly always get the same answer (not always:
probably because a graphics card doesn't add up in the same order every time). So a few of 30 more or less can be chance: look at which tasks changed and why ("log" in the results) before believing a number.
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
import psutil                                                  # noqa: E402
from tasks import LONG, TASKS                                  # noqa: E402
from tasks_check import CHECK                                  # noqa: E402

from shanidar.cli import code                                  # noqa: E402
from shanidar.coordinator import gateway                       # noqa: E402
from shanidar.runner import ossandbox, store, together         # noqa: E402
from shanidar.worker import runners                            # noqa: E402

SETS = {"tasks": TASKS, "long": LONG, "check": CHECK}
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

    def ask_run(self, question: str) -> str:
        return "once" if self.ask(question) else "no"

    def ask(self, question: str) -> bool:
        ok = True
        if "run it" in question:
            command = self.out.getvalue().rpartition("s) ---\n  ")[2].splitlines()[0].strip()
            ok = bool(PYTHON.fullmatch(command))
            self.commands += 1
            self.refused += not ok
        elif "apply this change" in question:
            self.changes += 1
        self.write(f"{question} [{'y' if ok else 'n'}]\n")
        return ok



class Direct(httpx.BaseTransport):
    """The assistant talks to a gateway, which hands the chat to a worker. This does what those two do, with their own code, without starting them."""

    def __init__(self, seed: int, ctx: int | None):
        self.seed, self.ctx, self.most = seed, ctx, 0            # most: the longest prompt, in tokens

    def handle_request(self, request):
        body = json.loads(request.content)
        options = {o: body[k] for k, o in gateway.OLLAMA_OPTIONS.items() if body.get(k) is not None}
        spec = {"model": body["model"].removeprefix("local/"), "messages": gateway.to_ollama_messages(body["messages"]), "tools": body["tools"],
                "options": {**options, "seed": self.seed, **({"num_ctx": self.ctx} if self.ctx else {})}}
        text: list[str] = []
        ctx = type("Ctx", (), {"log": lambda *a: None, "should_stop": lambda *a: False, "stream": lambda self, s: text.append(s)})()
        try:
            result = runners.run_chat_ollama(spec, ctx)
        except Exception as e:
            return httpx.Response(502, json={"error": {"message": str(e)}})
        self.most = max(self.most, result.get("prompt_eval_count") or 0)
        calls = gateway.to_openai_tool_calls(len(body["messages"]), result["message"].get("tool_calls")) or []
        deltas = [{"content": result["message"]["content"]}] + [{"tool_calls": [{"index": i, **c}]} for i, c in enumerate(calls)]
        return httpx.Response(200, text="".join(f"data: {json.dumps({'choices': [{'index': 0, 'delta': d}]})}\n\n" for d in deltas) + "data: [DONE]\n\n")


def one(task, model: str, folder: Path, seed: int, ctx: int | None = None) -> dict:
    for name, text in task.files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8", newline="")
    before, ui, t0 = {n: (folder / n).read_bytes() for n in task.files}, Judge(), time.time()

    def run(command, **kw):
        if isinstance(command, list):                              # started without a shell (cli/allowed.py)
            command = " ".join([Path(command[0]).stem, *command[1:]])
        m = PYTHON.fullmatch(command.strip())
        exit_code, out = in_sandbox(folder, m[1]) if m else (1, "not allowed here")
        return subprocess.CompletedProcess(command, exit_code, out.encode(), b"")
    code.subprocess = type("OnlyInTheSandbox", (), {"run": staticmethod(run), "TimeoutExpired": subprocess.TimeoutExpired, "DEVNULL": subprocess.DEVNULL})
    # what the model worked on before changes its answers a little, even with the same seed: so every task starts with a freshly loaded one
    httpx.post(f"{OLLAMA}/api/generate", json={"model": model, "keep_alive": 0}, timeout=LIMIT_S)
    httpx.post(f"{OLLAMA}/api/generate", json={"model": model, **({"options": {"num_ctx": ctx}} if ctx else {})}, timeout=LIMIT_S)
    t0 = time.time()
    code.secrets = type("Fixed", (), {"token_hex": staticmethod(lambda n: "ab" * n)})          # the random mark around AGENTS.md
    direct = Direct(seed, ctx)
    http = httpx.Client(transport=direct, base_url="http://gateway", timeout=httpx.Timeout(LIMIT_S, connect=5))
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
            "commands": ui.commands, "refused": ui.refused, "changed": now != before, "prompt_tokens": direct.most, "log": log[-6000:]}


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
    p.add_argument("--set", choices=SETS, default="tasks", help="tasks: for working on the assistant; long: bigger than the context; check: only to check a finished version")
    p.add_argument("--on-battery", action="store_true", help="measure anyway")
    p.add_argument("--ctx", type=int, help="the model's context in tokens (default: what Ollama chooses)")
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
            print("@@RESULT" + json.dumps(one(next(t for s in SETS.values() for t in s if t.name == a.one), a.model, folder, a.seed, a.ctx)))
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        return
    battery = psutil.sensors_battery()
    if battery and not battery.power_plugged and not a.on_battery:
        sys.exit("not run: this PC is on battery. The graphics card is then many times slower and tasks hit the time limit, so the numbers mean nothing")
    state = ossandbox.status()
    if not state.get("ok"):
        sys.exit(f"not run: programs written by a model only run in the sandbox, and it can't be used here ({state.get('reason')})")
    names = [n for n in (a.only or "").split(",") if n] or [t.name for t in SETS[a.set]]
    hidden = {t.name for t in CHECK}
    for n in range(a.runs):
        for name in names:
            t0, r = time.time(), None
            try:                                                   # each in a process of its own, so one that hangs costs only itself
                p = subprocess.Popen([sys.executable, "-X", "utf8", __file__, "--one", name, "--model", a.model, "--seed", str(a.seed + n),
                                      *(["--ctx", str(a.ctx)] if a.ctx else [])], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
                together.end_with_this_process(p)                  # stopped from outside: then the next measurement isn't disturbed by a leftover
                try:
                    stdout, stderr = p.communicate(timeout=LIMIT_S)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.communicate()
                    raise
                line = next((x for x in stdout.splitlines() if x.startswith("@@RESULT")), None)
                r = json.loads(line[8:]) if line else {"why": "crashed: " + (stderr.strip().splitlines() or ["?"])[-1][:200]}
            except subprocess.TimeoutExpired:
                r = {"why": f"no end after {LIMIT_S} s"}
            r = {"task": name, "model": a.model, "seed": a.seed + n, "ok": False, "seconds": round(time.time() - t0, 1), "changed": False, "log": "", **r}
            if name in hidden:                                     # see tasks_check.py
                r.update(log="", why="")
            print(f"{n + 1} {name:<10} {'right' if r['ok'] else 'WRONG'} {r['seconds']:>6} s  {r.get('tools', 0)} tools  {r['why']}", flush=True)
            if a.out:
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
