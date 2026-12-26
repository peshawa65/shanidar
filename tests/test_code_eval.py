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
from tasks import TASKS  # noqa: E402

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


def test_the_tasks_are_complete():
    assert len(TASKS) == 10 == len({t.name for t in TASKS}) and {t.name for t in TASKS if t.check} == set(GOOD)
    assert all(bool(t.check) != bool(t.answer) for t in TASKS) and not any("check.py" in t.files for t in TASKS)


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
@pytest.mark.parametrize("name", sorted(GOOD))
def test_live_each_check_fails_at_the_start_and_passes_when_solved(name, monkeypatch):
    task = next(t for t in TASKS if t.name == name)
    home = Path(tempfile.gettempdir()) / "shanidar-code-eval"
    home.mkdir(exist_ok=True)
    monkeypatch.setattr(store, "HOME", home)
    codes = []
    for files in (task.files, {**task.files, **GOOD[name]}):
        d = Path(tempfile.mkdtemp(prefix="project-", dir=home))
        try:
            for n, text in {**files, "check.py": task.check}.items():
                (d / n).parent.mkdir(exist_ok=True)
                (d / n).write_text(text, encoding="utf-8", newline="")
            codes.append(run.in_sandbox(d, "check.py")[0])
        finally:
            shutil.rmtree(d, ignore_errors=True)
    assert codes[0] != 0 and codes[1] == 0
