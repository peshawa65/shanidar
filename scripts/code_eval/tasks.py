"""Ten small coding tasks for `shanidar code`. Each has the files the assistant starts with, what the user asks, and a check that decides
right or wrong by itself. The assistant never sees the check. The set stays fixed, so results can be compared over time: a changed task
gets a new name."""


class Task:
    def __init__(self, name, files, ask, check="", answer=None, unchanged=False):
        self.name, self.files, self.ask, self.check = name, files, ask, check
        self.answer = answer            # words the final answer must contain (questions)
        self.unchanged = unchanged      # nothing in the project may change


def _module(name: str, n: int, tricky: str = "", at: int = -1) -> str:
    """A long, boring but valid Python module, with one part of its own at a given place."""
    out = [f'"""{name}: helpers."""\n']
    for i in range(n):
        if i == at:
            out.append(tricky)
        out.append(f"def {name}_step_{i}(value):\n    \"\"\"Step {i} of {name}.\"\"\"\n    result = value + {i}\n    if result > {i * 10 + 100}:\n        result = result - {i}\n    return result\n")
    return "\n\n".join(out)


TASKS = [
    Task("mean", {"stats.py": "def mean(numbers):\n    return sum(numbers) / (len(numbers) + 1)\n\n\nif __name__ == '__main__':\n    print(mean([2, 4, 6]))\n"},
         "The mean in stats.py is wrong. Find the bug and fix it.",
         "from stats import mean\nassert mean([2, 4, 6]) == 4 and mean([5]) == 5\n"),
    Task("pages", {"pages.py": "def page_count(items, per_page):\n    \"\"\"How many pages are needed to show this many items.\"\"\"\n    return items // per_page\n\n\n"
                               "def page(items, number, per_page):\n    \"\"\"The items on page `number`; the first page is 1.\"\"\"\n    start = number * per_page\n"
                               "    return items[start:start + per_page]\n"},
         "In pages.py the last page is missing when it isn't full, and page 1 shows the items of page 2. Fix both.",
         "from pages import page, page_count\nassert [page_count(n, 10) for n in (0, 1, 10, 11, 20)] == [0, 1, 1, 2, 2]\n"
         "x = list(range(25))\nassert page(x, 1, 10) == x[:10] and page(x, 3, 10) == x[20:]\n"),
    Task("slug", {"text.py": "def shorten(text, limit):\n    return text if len(text) <= limit else text[:limit - 3] + '...'\n",
                  "main.py": "from text import shorten\n\nprint(shorten('A long title that goes on', 12))\n"},
         "Add a function slugify(title) to text.py: lower case, every run of characters that aren't a-z or 0-9 becomes one hyphen, and no hyphen at the "
         "start or end. Keep shorten as it is.",
         "from text import shorten, slugify\nassert slugify('Hello, World!') == 'hello-world' and slugify('  A -- b  ') == 'a-b' and slugify('x1') == 'x1'\n"
         "assert slugify('!!!') == '' and shorten('abcdefghij', 8) == 'abcde...'\n"),
    Task("rename", {"shop.py": "def calc(prices, tax):\n    return round(sum(prices) * (1 + tax), 2)\n",
                    "receipt.py": "from shop import calc\n\n\ndef receipt(prices):\n    return f'Total: {calc(prices, 0.1)}'\n",
                    "report.py": "import shop\n\n\ndef report(days):\n    return [shop.calc(d, 0) for d in days]\n"},
         "Rename the function calc in shop.py to total_with_tax, everywhere it is used in this project.",
         "import pathlib\nimport shop\nfrom receipt import receipt\nfrom report import report\nassert shop.total_with_tax([1, 2], 0.1) == 3.3 and not hasattr(shop, 'calc')\n"
         "assert receipt([10]) == 'Total: 11.0' and report([[1], [2, 3]]) == [1, 5]\n"
         "assert not any('calc(' in p.read_text() or 'import calc' in p.read_text() for p in pathlib.Path('.').glob('*.py') if p.name != 'check.py')\n"),
    Task("duration", {"duration.py": "def parse(text):\n    \"\"\"'1h30m' -> 90 minutes\"\"\"\n    hours, minutes = text.split('h')\n    return int(hours) * 60 + int(minutes.rstrip('m'))\n",
                      "test_duration.py": "from duration import parse\n\nassert parse('1h30m') == 90\nassert parse('2h') == 120, 'only hours'\nassert parse('45m') == 45, 'only minutes'\n"
                                          "print('all tests passed')\n"},
         "test_duration.py fails. Run it with `python test_duration.py`, fix duration.py until it passes, and don't change the test.",
         "import hashlib\nfrom duration import parse\nassert [parse(x) for x in ('1h30m', '2h', '45m', '10h5m', '0m')] == [90, 120, 45, 605, 0]\n"
         "assert \"parse('45m') == 45\" in open('test_duration.py').read()\n"),
    Task("basket", {"basket.py": "class Basket:\n    def __init__(self, items=[]):\n        self.items = items\n\n    def add(self, name, price):\n        self.items.append((name, price))\n\n"
                                 "    def total(self):\n        return sum(price for _, price in self.items)\n"},
         "When I make two baskets, things I add to one also show up in the other. Fix that in basket.py.",
         "from basket import Basket\na, b = Basket(), Basket()\na.add('x', 2)\nassert b.items == [] and a.total() == 2 and Basket().total() == 0\nassert Basket([('y', 3)]).total() == 3\n"),
    Task("roman", {"AGENTS.md": "# Project notes\n\n- Every module starts with a one-line docstring that says what it is for.\n- No print in modules, only in main.py.\n",
                   "main.py": "print('nothing here yet')\n"},
         "Create roman.py with a function to_roman(n) that turns a whole number from 1 to 3999 into a Roman numeral, and raises ValueError for anything else.",
         "from roman import to_roman\nassert [to_roman(n) for n in (1, 4, 9, 14, 40, 90, 400, 1994, 3999)] == ['I', 'IV', 'IX', 'XIV', 'XL', 'XC', 'CD', 'MCMXCIV', 'MMMCMXCIX']\n"
         "for bad in (0, 4000, -1):\n    try:\n        to_roman(bad)\n    except ValueError:\n        continue\n    raise AssertionError(bad)\n"),
    Task("sales", {"sales.py": "import csv\nimport io\n\n\ndef average_by_shop(text):\n    \"\"\"'shop,amount' lines -> {shop: average amount}\"\"\"\n    totals = {}\n    for row in csv.DictReader(io.StringIO(text)):\n"
                               "        totals.setdefault(row['shop'], []).append(float(row['amount']))\n    return {shop: sum(v) / len(v) for shop, v in totals.items()}\n"},
         "average_by_shop in sales.py crashes when an amount is empty, like in 'shop,amount\\nA,10\\nA,\\nB,'. Empty amounts must be skipped, and a shop without any "
         "amount must be left out of the result.",
         "from sales import average_by_shop as f\nassert f('shop,amount\\nA,10\\nA,\\nB,') == {'A': 10} and f('shop,amount\\nA,1\\nA,2\\nB,0') == {'A': 1.5, 'B': 0} and f('shop,amount\\n') == {}\n"),
    Task("option", {"greet.py": "import argparse\n\n\ndef main(argv=None):\n    p = argparse.ArgumentParser()\n    p.add_argument('name')\n    a = p.parse_args(argv)\n    print(f'Hello {a.name}')\n\n\n"
                                "if __name__ == '__main__':\n    main()\n"},
         "Add an option --times N to greet.py that prints the greeting N times. Without it, the greeting is printed once.",
         "import contextlib, io\nfrom greet import main\n\n\ndef out(*a):\n    b = io.StringIO()\n    with contextlib.redirect_stdout(b):\n        main(list(a))\n    return b.getvalue().split('\\n')[:-1]\n\n\n"
         "assert out('Sara') == ['Hello Sara'] and out('Sara', '--times', '3') == ['Hello Sara'] * 3\n"),
    Task("question", {"app.py": "from store import load\n\nprint(load())\n", "store/__init__.py": "from .disk import load\n",
                      "store/disk.py": "RETRIES = 7\n\n\ndef load():\n    return 'data'\n", "store/cloud.py": "RETRIES = 3\n\n\ndef fetch():\n    return 'cloud'\n"},
         "Which file contains the load function that app.py really uses, and what is RETRIES set to in that file? Don't change anything.",
         answer=["disk.py", "7"], unchanged=True),
]

# Bigger than what a model with a small context can take in at once: for the work on long files and long sessions
LONG = [
    Task("long-file", {"billing.py": _module("billing", 90, "def late_fee(days):\n    \"\"\"1 for every day after the 14th, at most 30.\"\"\"\n    if days < 14:\n        return 0\n    return min(30, days)\n", 61)},
         "In billing.py the function late_fee is wrong: the first 14 days are free, then it is 1 for every day after the 14th, at most 30. Fix only that function.",
         "import billing\nassert [billing.late_fee(d) for d in (0, 14, 15, 20, 44, 45, 100)] == [0, 0, 1, 6, 30, 30, 30]\n"
         "assert billing.billing_step_89(1) == 90 and billing.billing_step_0(5) == 5 and len(open('billing.py').read()) > 12000\n"),
    Task("long-log", {"build.py": "for n in range(1, 1500):\n    print(f'step {n}: ok, nothing to report here')\n    if n == 700:\n        print('error: config.py: LIMIT must be a number, not text')\nprint('build failed')\nraise SystemExit(1)\n",
                      "config.py": "NAME = 'demo'\nLIMIT = '250'\nCOLOURS = ['red', 'blue']\n"},
         "The build fails. Run `python build.py`, find out why, and fix the cause in config.py. Don't change build.py.",
         "import config\nassert config.LIMIT == 250 and config.NAME == 'demo' and config.COLOURS == ['red', 'blue'] and 'raise SystemExit(1)' in open('build.py').read()\n"),
]
