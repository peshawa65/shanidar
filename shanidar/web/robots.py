"""robots.txt as in RFC 9309: which rule counts for us, and may we open this address? (Python's own parser knows no "*" inside a path, and takes the first
rule that fits instead of the longest.)"""
from urllib.parse import quote, unquote

NAME = "shanidar"
MAX_BYTES = 512_000                      # the RFC asks for at least 500 KiB
MAX_RULES = 5000


def parse(text: str, name: str = NAME) -> list[tuple[bool, str]]:
    """[(allow, path)] of the groups for us, or else of those for everyone."""
    ours, everyone, found = [], [], False
    agents, in_rules = [], True
    for line in text.lstrip("\ufeff").splitlines():
        key, colon, value = line.split("#", 1)[0].partition(":")
        key, value = key.strip().lower(), value.strip()
        if not colon:
            continue
        if key == "user-agent":
            if in_rules:                     # a new group begins
                agents, in_rules = [], False
            agents.append(value.split("/")[0].strip().lower())
            found = found or agents[-1] == name
        elif key in ("allow", "disallow"):
            in_rules = True
            if value:                        # an empty one says nothing
                if name in agents:
                    ours.append((key == "allow", value))
                if "*" in agents:
                    everyone.append((key == "allow", value))
    return (ours if found else everyone)[:MAX_RULES]


def _plain(path: str) -> str:
    """One way of writing each path: %7E and ~ are the same."""
    return quote(unquote(path, errors="surrogateescape"), safe="/?&=*$:@!',;()+~%", errors="surrogateescape")


def fits(rule: str, path: str) -> bool:
    end = rule.endswith("$")
    first, *rest = (rule[:-1] if end else rule).split("*")
    if not path.startswith(first):
        return False
    at = len(first)
    for i, part in enumerate(rest):          # each part as early as possible, so this takes one pass
        if end and i == len(rest) - 1:
            return len(path) - len(part) >= at and path.endswith(part)
        if (k := path.find(part, at)) < 0:
            return False
        at = k + len(part)
    return at == len(path) if end else True


def allowed(rules: list[tuple[bool, str]], path: str) -> bool:
    """The longest rule that fits counts; of two equally long ones the one that allows."""
    path = _plain(path or "/")
    best = max(((len(r), allow) for allow, r in ((a, _plain(r)) for a, r in rules) if fits(r, path)), default=(0, True))
    return best[1]
