"""Names of accounts, in the letters of every language, without two that look the same.

  fold(name)   the same name however it is typed: capitals, full-width letters, composed or not. Signing in uses it.
  look(name)   what a person sees. Two accounts may not look alike: "аdmin" with a Cyrillic а is refused if there is an "admin".
"""
import unicodedata

EXTRA = "_.-"
SHORTEST, LONGEST = 2, 32                # two: many names in Chinese have two letters
# scripts that are written together in one language
_TOGETHER = [{"HAN", "HIRAGANA", "KATAKANA"}, {"HAN", "HANGUL"}, {"HAN", "BOPOMOFO"}]
# letters of other scripts that look like a Latin one, in lower case (and, where only the capital does, that)
_LIKE = dict(zip("асԁеһіјӏорԛѕѵԝхүуВЕКМНТ", "acdehijlopqsvwxyybekmht", strict=True)) | dict(zip("αεηικνορτυχΑΒΕΖΗΙΚΜΝΟΡΤΥΧ", "aenikvoptuxabezhikmnoptyx", strict=True)) | \
    dict(zip("օոսցզհյԼ", "onugqhjl", strict=True)) | dict(zip("ıłøđħŧ", "ilodht", strict=True)) | \
    dict(zip("мткнвпг", "mtkhbnr", strict=True))
# letters of the Arabic script that differ only in how a keyboard writes them
_LIKE |= {"ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ە": "ه", "أ": "ا", "إ": "ا", "ٱ": "ا", "ھ": "ه"}


def _norm(name: str) -> str:
    return unicodedata.normalize("NFKC", name).strip()


def fold(name: str) -> str:
    return unicodedata.normalize("NFKC", _norm(name).casefold())


def look(name: str) -> str:
    out = "".join(_LIKE.get(c, c) for c in _norm(name))                      # before folding: В looks like B, в doesn't
    text = "".join(_LIKE.get(c, c) for c in fold(out))
    out, last = "", ""
    for c in unicodedata.normalize("NFD", text):                             # accents are easily overlooked; in Hindi or Thai such signs are vowels
        if unicodedata.category(c) != "Mn":
            out, last = out + c, _script(c)
        elif last not in ("LATIN", "GREEK", "CYRILLIC", "ARABIC", "HEBREW"):
            out += c
    out = "".join(str(unicodedata.digit(c)) if c.isdigit() and unicodedata.digit(c, None) is not None else c for c in out)
    return out.replace("0", "o").replace("1", "l").replace("i", "l").replace("rn", "m").replace("vv", "w").translate(dict.fromkeys(map(ord, EXTRA)))


def _script(c: str) -> str:
    first = unicodedata.name(c, "?").split(" ")[0].split("-")[0]
    return {"CJK": "HAN", "IDEOGRAPHIC": "HAN"}.get(first, first)


def problem(name: str) -> str | None:
    """Why this can't be a new account's name, or None."""
    n = _norm(name)
    if not SHORTEST <= len(n) <= LONGEST:
        return f"a name has {SHORTEST} to {LONGEST} letters"
    for c in n:
        kind = unicodedata.category(c)
        if not (kind[0] == "L" or kind in ("Mn", "Mc", "Nd") or c in EXTRA):
            return "a name can have letters, digits and _ . - but no spaces or other signs"
    if unicodedata.category(n[0])[0] == "M" or not any(unicodedata.category(c)[0] in "LN" for c in n):
        return "a name begins with a letter or a digit"
    if any(sum(1 for _ in run) > 3 for run in _marks(n)):
        return "this name has too many signs on one letter"
    scripts = {_script(c) for c in n if unicodedata.category(c)[0] == "L"} - {"MODIFIER", "FEMININE", "MASCULINE", "PROLONGED"}
    if len(scripts) > 1 and not any(scripts <= t for t in _TOGETHER):
        return "please use the letters of one script: mixed ones can look like another person's name"
    return None


def _marks(n: str):
    run = []
    for c in n:
        if unicodedata.category(c)[0] == "M":
            run.append(c)
        elif run:
            yield run
            run = []
    if run:
        yield run
