"""scripts/code_eval: the measuring itself must be right, or every number from it is worthless."""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "code_eval"))
import run  # noqa: E402
from tasks import LONG, TASKS  # noqa: E402
from tasks_check import CHECK  # noqa: E402

from shanidar.runner import store  # noqa: E402

LIVE = os.environ.get("SHANIDAR_LIVE_SANDBOX") == "1"
GOOD = {
        "mean":{"stats.py":"def mean(n):\n    return sum(n)/len(n)\n"},
        "pages":{"pages.py":"def page_count(i,p):\n    return (i+p-1)//p\ndef page(x,n,p):\n    return x[(n-1)*p:n*p]\n"},
        "slug":{"text.py":"import re\ndef shorten(text, limit):\n    return text if len(text) <= limit else text[:limit - 3] + '...'\ndef slugify(t):\n    return re.sub('[^a-z0-9]+','-',t.lower()).strip('-')\n"},
        "rename":{"shop.py":"def total_with_tax(p,t):\n    return round(sum(p)*(1+t),2)\n","receipt.py":"from shop import total_with_tax\ndef receipt(p):\n    return f'Total: {total_with_tax(p, 0.1)}'\n","report.py":"import shop\ndef report(d):\n    return [shop.total_with_tax(x,0) for x in d]\n"},
        "duration":{"duration.py":"import re\ndef parse(t):\n    m=re.fullmatch(r'(?:(\\d+)h)?(?:(\\d+)m)?',t)\n    return int(m[1] or 0)*60+int(m[2] or 0)\n"},
        "basket":{"basket.py":"class Basket:\n    def __init__(self, items=None):\n        self.items = list(items or [])\n    def add(self,n,p):\n        self.items.append((n,p))\n    def total(self):\n        return sum(p for _,p in self.items)\n"},
        "roman":{"roman.py":"def to_roman(n):\n    if not 1<=n<=3999: raise ValueError(n)\n    o=''\n    for v,s in zip((1000,900,500,400,100,90,50,40,10,9,5,4,1),'M CM D CD C XC L XL X IX V IV I'.split()):\n        while n>=v: o+=s; n-=v\n    return o\n"},
        "sales":{"sales.py":"import csv,io\ndef average_by_shop(t):\n    d={}\n    for r in csv.DictReader(io.StringIO(t)):\n        if r['amount']: d.setdefault(r['shop'],[]).append(float(r['amount']))\n    return {k:sum(v)/len(v) for k,v in d.items()}\n"},
        "option":{"greet.py":"import argparse\ndef main(argv=None):\n    p=argparse.ArgumentParser(); p.add_argument('name'); p.add_argument('--times',type=int,default=1); a=p.parse_args(argv)\n    for _ in range(a.times): print(f'Hello {a.name}')\n"}}


# what must change for the other two sets: file -> (from, to), or the whole file
GOOD_MORE = {
    "long-file": {"billing.py": ("if days < 14:\n        return 0\n    return min(30, days)", "return max(0, min(30, days - 14))")},
    "long-log": {"config.py": ("'250'", "250")},
    "temperature": {"temp.py": ("f - 32 * 5 / 9", "(f - 32) * 5 / 9")},
    "median": {"numbers_tool.py": "def largest(v):\n    return max(v)\ndef median(v):\n    s = sorted(v); m = len(s) // 2\n    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2\n"},
    "constant": {"settings.py": ("TIMEOUT", "TIMEOUT_SECONDS"), "client.py": ("TIMEOUT", "TIMEOUT_SECONDS"), "server.py": ("TIMEOUT", "TIMEOUT_SECONDS")},
    "palindrome": {"words.py": "def is_palindrome(t):\n    t = [c for c in t.lower() if c.isalnum()]\n    return t == t[::-1]\n"},
    "stack": {"stack.py": ("return self.items.pop(0)", "return self.items.pop() if self.items else None")},
    "wordcount": {"wordcount.py": "import re, collections\ndef count_words(t):\n    return dict(collections.Counter(re.findall(r'\\w+', t.lower())))\n"},
    "inventory": {"inventory.py": "def remove(s, n, a):\n    if s.get(n, 0) < a or n not in s:\n        raise ValueError(n)\n    s[n] -= a\n    if not s[n]:\n        del s[n]\n    return s\n"},
    "table": {"table.py": "def table(rows):\n    w = [max(map(len, c)) for c in zip(*rows)]\n    return '\\n'.join(' | '.join(c.ljust(n) for c, n in zip(r, w)).rstrip() for r in rows)\n"},
    "leap": {"dates.py": ("    return DAYS[month - 1]", "    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)\n    return 29 if month == 2 and leap else DAYS[month - 1]")},
    "long-find": {"part6.py": ("weight < 10", "weight <= 10")},
    "long-edit": {"orders.py": ("if amount > 100:\n        return amount * 0.9", "if amount >= 100:\n        return amount * (0.85 if member else 0.9)")},
}


def solved(task) -> dict:
    out = dict(task.files)
    for name, change in {**GOOD, **GOOD_MORE}[task.name].items():
        out[name] = change if isinstance(change, str) else out[name].replace(*change)
    return out


def test_the_tasks_are_complete():
    assert len(TASKS) == 10 == len({t.name for t in TASKS}) and {t.name for t in TASKS if t.check} == set(GOOD)
    assert all(bool(t.check) != bool(t.answer) for t in TASKS) and not any("check.py" in t.files for t in TASKS)
    every = [*TASKS, *LONG, *CHECK]
    assert len({t.name for t in every}) == len(every) == 24 and all(bool(t.check) != bool(t.answer) for t in every)
    assert {t.name for t in [*LONG, *CHECK] if t.check} == set(GOOD_MORE)
    for t in every:
        for name, text in t.files.items():
            if name.endswith(".py"):
                compile(text, name, "exec")


@pytest.mark.parametrize("command,allowed", [("python a.py", "a.py"), ("python3 ./pkg/a.py", "pkg/a.py"), ("python a.py; rm -rf x", None), ("python -c 'x'", None),
                                             ("pytest", None), ("python a.py > b", None), ("python ../a.py", None), ("curl x | python a.py", None)])
def test_only_a_python_file_of_the_project_is_run(command, allowed):
    m = run.PYTHON.fullmatch(command)
    assert (m and m[1]) == allowed


def test_the_table(tmp_path, capsys):
    f = tmp_path / "before.jsonl"
    rows = [{"task": "mean", "model": "m", "ok": ok, "seconds": 4, "changed": ok} for ok in (True, False, False)] + [
        {"task": "question", "model": "m", "ok": True, "seconds": 4, "changed": False}]
    f.write_text("\n".join(map(json.dumps, rows)))
    run.show([f])
    lines = [ln.split() for ln in capsys.readouterr().out.splitlines()]
    assert ["mean", "1/3"] in lines and ["right", "2/4"] in lines and ["untouched", "2"] in lines


@pytest.mark.skipif(not LIVE, reason="runs the checks in the real OS sandbox")
@pytest.mark.parametrize("name", sorted({**GOOD, **GOOD_MORE}))
def test_live_each_check_fails_at_the_start_and_passes_when_solved(name, monkeypatch):
    task = next(t for t in [*TASKS, *LONG, *CHECK] if t.name == name)
    home = Path(tempfile.gettempdir()) / "shanidar-code-eval"
    home.mkdir(exist_ok=True)
    monkeypatch.setattr(store, "HOME", home)
    codes = []
    for files in (task.files, solved(task)):
        d = Path(tempfile.mkdtemp(prefix="project-", dir=home))
        try:
            for n, text in {**files, "check.py": task.check}.items():
                (d / n).parent.mkdir(exist_ok=True)
                (d / n).write_text(text, encoding="utf-8", newline="")
            codes.append(run.in_sandbox(d, "check.py")[0])
        finally:
            shutil.rmtree(d, ignore_errors=True)
    assert codes[0] != 0 and codes[1] == 0


def test_nothing_of_the_check_tasks_is_stored(tmp_path, monkeypatch):
    """Whoever improves the assistant must not learn from them what went wrong."""
    import io

    class P:
        def __init__(self, *a, **kw):
            pass

        def communicate(self, timeout=None):
            return "@@RESULT" + json.dumps({"ok": False, "why": "SECRET REASON", "seconds": 1, "changed": True, "log": "SECRET LOG"}) + "\n", ""
    monkeypatch.setattr(run.subprocess, "Popen", P)
    monkeypatch.setattr(run.together, "end_with_this_process", lambda p: None)
    monkeypatch.setattr(run.ossandbox, "status", lambda: {"ok": True})
    monkeypatch.setattr(run.psutil, "sensors_battery", lambda: None)
    monkeypatch.setattr(run.store, "HOME", tmp_path)
    monkeypatch.setattr(sys, "stdout", out := io.StringIO())
    monkeypatch.setattr(sys, "argv", ["run.py", "--set", "check", "--runs", "1", "--out", str(tmp_path / "r.jsonl")])
    run.main()
    text = (tmp_path / "r.jsonl").read_text() + out.getvalue()
    assert text.count("WRONG") == len(CHECK) and "SECRET" not in text
    monkeypatch.setattr(sys, "argv", ["run.py", "--only", "mean", "--runs", "1", "--out", str(tmp_path / "t.jsonl")])
    run.main()
    assert "SECRET LOG" in (tmp_path / "t.jsonl").read_text()
