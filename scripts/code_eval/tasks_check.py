"""Twelve tasks that are only used to CHECK a finished version of the assistant, never to improve it. The tasks in tasks.py were looked at again and
again while the assistant was being improved, so it may do better on those than on others. Numbers we quote in public come from here.

So that it stays like that: run.py stores no log of these tasks and doesn't say what went wrong. Don't look into it by hand either. If you ever do,
move that task to tasks.py and write a new one.
"""
from tasks import Task, _module

CHECK = [
    Task("temperature", {"temp.py": "def to_celsius(f):\n    return f - 32 * 5 / 9\n\n\ndef to_fahrenheit(c):\n    return c * 9 / 5 + 32\n"},
         "to_celsius in temp.py gives wrong results: 212 should be 100. Correct it.",
         "from temp import to_celsius as c, to_fahrenheit as f\nassert c(212) == 100 and c(32) == 0 and f(100) == 212\n"),
    Task("median", {"numbers_tool.py": "def largest(values):\n    return max(values)\n"},
         "Add a function median(values) to numbers_tool.py. With an even number of values it is the average of the two in the middle. The list that is passed in must not be "
         "changed.",
         "from numbers_tool import largest, median\nx = [5, 1, 3]\nassert median(x) == 3 and x == [5, 1, 3] and median([4, 1, 3, 2]) == 2.5 and median([7]) == 7 and largest([1, 9]) == 9\n"),
    Task("constant", {"settings.py": "TIMEOUT = 30\n", "client.py": "from settings import TIMEOUT\n\n\ndef connect():\n    return f'waiting {TIMEOUT} s'\n",
                      "server.py": "import settings\n\n\ndef limit():\n    return settings.TIMEOUT * 2\n"},
         "The name TIMEOUT in settings.py is unclear. Call it TIMEOUT_SECONDS, and update every file that uses it.",
         "import client, server, settings\nassert settings.TIMEOUT_SECONDS == 30 and not hasattr(settings, 'TIMEOUT') and client.connect() == 'waiting 30 s' and server.limit() == 60\n"),
    Task("palindrome", {"words.py": "def is_palindrome(text):\n    return text == text[::-1]\n",
                        "test_words.py": "from words import is_palindrome\n\nassert is_palindrome('level')\nassert is_palindrome('Never odd or even'), 'spaces and capitals'\n"
                                         "assert not is_palindrome('hello')\nassert is_palindrome('Madam, I\\'m Adam'), 'punctuation'\nprint('all tests passed')\n"},
         "Run `python test_words.py`. It fails. Change words.py so that all tests in it pass.",
         "from words import is_palindrome as p\nassert p('level') and p('Never odd or even') and p(\"Madam, I'm Adam\") and not p('hello') and p('12 21') and not p('ab')\n"
         "assert 'punctuation' in open('test_words.py').read()\n"),
    Task("stack", {"stack.py": "class Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, x):\n        self.items.append(x)\n\n    def pop(self):\n        return self.items.pop(0)\n"},
         "My Stack in stack.py gives back the oldest item, but it should give back the newest one. Also, pop on an empty stack should return None instead of crashing.",
         "from stack import Stack\ns = Stack()\nassert s.pop() is None\ns.push(1)\ns.push(2)\nassert [s.pop(), s.pop(), s.pop()] == [2, 1, None]\n"),
    Task("wordcount", {"notes.txt": "The cat saw the dog. The dog ran!\n"},
         "Write a new file wordcount.py with a function count_words(text) that returns a dictionary from each word to how often it occurs. Capital letters don't matter, and "
         "punctuation like . , ! ? isn't part of a word.",
         "from wordcount import count_words as c\nassert c('The cat saw the dog. The dog ran!') == {'the': 3, 'cat': 1, 'saw': 1, 'dog': 2, 'ran': 1} and c('') == {} and c('a, A?') == {'a': 2}\n"),
    Task("inventory", {"inventory.py": "def remove(stock, name, amount):\n    \"\"\"Take some of an article out of the stock (a dict of name -> amount).\"\"\"\n    stock[name] = stock[name] - amount\n    return stock\n"},
         "remove in inventory.py should raise a ValueError if the article doesn't exist or if there isn't enough of it, and then leave the stock as it was. An article that reaches 0 "
         "must disappear from the stock.",
         "from inventory import remove\ns = {'a': 3, 'b': 1}\nassert remove(s, 'a', 1) == {'a': 2, 'b': 1} and remove(s, 'b', 1) == {'a': 2}\nfor bad in (('a', 5), ('x', 1)):\n    try:\n"
         "        remove(s, *bad)\n    except ValueError:\n        assert s == {'a': 2}\n        continue\n    raise AssertionError(bad)\n"),
    Task("table", {"table.py": "def row(cells):\n    return ' | '.join(cells)\n\n\ndef table(rows):\n    return '\\n'.join(row(r) for r in rows)\n"},
         "table in table.py should line up its columns: every cell is filled with spaces on the right to the width of the widest cell in its column. No spaces at the end of a line.",
         "from table import table\nassert table([['a', 'bb'], ['ccc', 'd']]) == 'a   | bb\\nccc | d' and table([['x']]) == 'x'\n"),
    Task("leap", {"dates.py": "DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]\n\n\ndef days_in_month(year, month):\n    return DAYS[month - 1]\n"},
         "days_in_month in dates.py ignores leap years. Fix it with the full rule: every 4 years, but not every 100, but yes every 400.",
         "from dates import days_in_month as d\nassert [d(y, 2) for y in (2023, 2024, 1900, 2000)] == [28, 29, 28, 29] and d(2024, 1) == 31 and d(2024, 12) == 31\n"),
    Task("where", {"main.py": "import tax\n\nprint(tax.total(100))\n", "tax.py": "from rates import RATE\n\n\ndef total(x):\n    return x + x * RATE / 100\n", "rates.py": "RATE = 16\n",
                   "old_rates.py": "RATE = 19\n"},
         "What does `python main.py` print, and which file would I have to edit to change the tax rate? Only tell me, please leave the files alone.", answer=["116", "rates.py"], unchanged=True),
    Task("long-find", {f"part{i}.py": _module(f"part{i}", 14, "def shipping(weight):\n    \"\"\"5 up to 10 kg, 9 above.\"\"\"\n    return 5 if weight < 10 else 9\n", 9 if i == 6 else -1) for i in range(1, 10)},
         "Somewhere in this project is a function shipping. For exactly 10 kg it must cost 5, not 9. Find it and fix it.",
         "import part6, part1\nassert [part6.shipping(w) for w in (1, 10, 11)] == [5, 5, 9] and part6.part6_step_13(1) == 14 and part1.part1_step_0(1) == 1\n"),
    Task("long-edit", {"orders.py": _module("orders", 80, "def discount(amount, member):\n    \"\"\"10 percent off from 100 on, 15 percent for members.\"\"\"\n    if amount > 100:\n        return amount * 0.9\n    return amount\n", 47)},
         "In orders.py, the function discount doesn't do what its description says: exactly 100 gets no discount, and members are ignored. Make it follow its description. (Members get "
         "15 percent instead of 10, also only from 100 on.)",
         "import orders\nr = lambda *a: round(orders.discount(*a), 2)\nassert [r(99, True), r(100, False), r(100, True), r(200, False), r(50, False)] == [99, 90, 85, 180, 50]\n"
         "assert orders.orders_step_79(1) == 80 and len(open('orders.py').read()) > 10000\n"),
]
