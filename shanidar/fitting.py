"""Making a long conversation fit into what a model can take in at once (its context). One set of rules for the agents (coordinator/agents.py)
and the coding assistant (cli/code.py). Only what is SENT is shortened, by rules and not by a model, so nothing is invented and what is
saved stays whole. From the oldest on: results become one line each, then whole steps do. A tool call and its results always go together.
"""
import json
import re
from collections.abc import Callable
from dataclasses import dataclass

FULL = 0.8                       # start shortening at this part of the context, because the count of tokens is an estimate
KEEP_TURNS = 3                   # the last model steps with their results stay whole, if they fit
TOKENS_PER_CHAR = 0.3            # per character as weight() counts, until a conversation's own calls tell
ANSWER_TOKENS = 2048             # kept free for the answer
GIST_CHARS = 260
READ_ABOUT = 1500                # a next result is likely to be at least this long
UNKNOWN_HERE, UNKNOWN_PROVIDER = 4096, 32_000     # until someone reported it: Ollama's usual size, and what about every provider offers
LOWEST, HIGHEST = 2048, 4_000_000                 # a report outside this is a mistake (or a joke by a volunteer's PC)
NO_ROOM = "not done yet: there was no room for this result. Call this tool again in your next step, with fewer calls at once."

HEAVY = re.compile(r"[0-9]|[^\x00-\x7f]")


def weight(text: str) -> int:
    """Length as a model feels it: a digit, and a letter outside English, takes about as many tokens as two or three English letters."""
    return len(text) + 3 * len(HEAVY.findall(text)) // 2


def size(msgs: list[dict], schemas: list[dict]) -> int:
    return weight(json.dumps([msgs, schemas], ensure_ascii=False))


def measured(tokens: int | None, sent: int | None) -> float | None:
    """Tokens per character (as weight() counts) of a call that says how many tokens it read, if that makes sense."""
    return min(1.5, max(0.15, tokens / sent)) if tokens and sent and sent > 500 else None


def room(ctx: int, per_char: float) -> int:
    """How much a model call may weigh, the answer's own room left out."""
    return int((ctx - min(ANSWER_TOKENS, ctx // 4)) * FULL / per_char)


def room_for_results(fixed: int, whole: int) -> int:
    """How much the results of ONE model step may be together, so that the model really gets to see them. (Seen 2026-12-24: llama3.1:8b
    asked for eight files at once; cut to fit, they were useless, and it answered nonsense.) `fixed`: what is there besides them."""
    return max(1500, int((whole - fixed) * 0.8))


def gist(text: str, goal: str) -> str:
    """The parts of a result that have most to do with the goal, word for word: those with the goal's words that are rare in this
    result. Without such words, its beginning. (Seen 2026-12-24: with only the beginning left, llama3.1:8b made up the rest.)"""
    text = re.sub(r"\A\[[^\n]*\]\n", "", text)                      # our own line about offsets
    parts = [" ".join(p.split()) for p in re.split(r"(?<=[.!?\u061f])\s+|\n|(?<=\}),\s*", text)]
    parts = [p for p in parts if p]
    words = [set(re.findall(r"[^\W_]{3,}", p.lower())) for p in parts]
    seen: dict[str, int] = {}
    for w in (w for ws in words for w in ws):
        seen[w] = seen.get(w, 0) + 1
    wanted = {w for w in re.findall(r"[^\W_]{3,}", goal.lower()) if seen.get(w, 0) <= max(1, len(parts) // 4)}
    score = [sum(1 / seen[w] for w in ws & wanted) for ws in words]
    chosen, left = [], GIST_CHARS
    for n in sorted(range(len(parts)), key=lambda n: (-score[n], n)):
        if (score[n] <= 0 and chosen) or left < 40:
            break
        chosen.append((n, parts[n][:left]))
        left -= len(parts[n]) + 5
    return " ... ".join(p for _, p in sorted(chosen))


@dataclass
class Part:
    """One message of a step. kind: model | tool | user (the person's own words) | nudge (ours)."""
    kind: str
    id: object
    msg: dict
    line: Callable[[], str] = lambda: ""       # a tool result in one line

    @property
    def text(self) -> str:
        return self.msg.get("content") or ""


def fit(system: dict, first: dict, turns: list[list[Part]], schemas: list[dict], room: int) -> tuple[list[dict], dict | None]:
    """The messages for the next model call, made to weigh at most `room`. Second: what was shortened, or None if nothing was.
    `first` is the person's first message and always goes in full; so does everything they said later, also when the steps around it are
    dropped. A turn is a model step with everything up to the next one. The last KEEP_TURNS are touched only if they alone are too much, and
    the very last one keeps at least the start of each result."""
    msgs = [system, first, *(p.msg for turn in turns for p in turn)]
    if size(msgs, schemas) <= room:
        return msgs, None
    results: dict[object, str] = {}                              # part id -> what is sent instead
    dropped = 0

    def build() -> list[dict]:
        head = first
        if dropped:
            lines, asked = [], [p for turn in turns[:dropped] for p in turn if p.kind == "user"]
            for n, turn in enumerate(turns[:dropped], 1):
                said = " ".join(turn[0].text.split())[:150]
                lines += [f"{n}. {said}".rstrip()] + [f"   {p.line()}" for p in turn if p.kind == "tool"]
            total = "\n".join(lines)
            if len(total) > room // 3:                           # many steps: the newest of these lines matter most
                total = "(the first ones are left out)\n" + total[-(room // 3):].split("\n", 1)[-1]
            text = (f"{first.get('content') or ''}\n\n[Your first {dropped} steps, shortened because there was no room for all of it. Never guess what is "
                    f"missing: call the tool again if you need more.\n{total}\n]")
            for p in asked:
                text += f"\n\n[Later the user {'asked this, which is what you are working on now' if p is asked[-1] else 'said'}:]\n{p.text}"
            head = {**first, "content": text}
        return [system, head, *({**p.msg, "content": results[p.id]} if p.id in results else p.msg for turn in turns[dropped:] for p in turn)]

    def fits() -> bool:
        return size(build(), schemas) <= room
    for keep in (KEEP_TURNS, 1):
        older = turns[:-keep]
        for p in (p for turn in older for p in turn if p.kind == "tool" and len(p.text) > 300):
            if p.id not in results:
                results[p.id] = f"[shortened: {p.line()}. Never guess the rest: call the tool again if you need it]"
                if fits():
                    break
        while not fits() and dropped < len(older):
            dropped += 1
        if fits():
            break
    if not fits() and turns:                                     # the last step alone is too much
        last = [p for p in turns[-1] if p.kind == "tool" and len(p.text) > 300]
        over = size(build(), schemas) - room
        each = max(150, (sum(len(p.text) for p in last) - over) // max(1, len(last)) - 80)
        for p in last:
            if len(p.text) > each:
                results[p.id] = f"[shortened: the first {each} of {len(p.text):,} characters]\n{p.text[:each]}"
    gone = {p.id for turn in turns[:dropped] for p in turn if p.kind == "tool"}
    return build(), {"results": len(set(results) - gone), "steps": dropped, "step_ids": sorted(set(results) | gone, key=str)}


# ---------- errors ----------
_TOO_LONG = re.compile(r"context[ _-]?(length|size|window)|too many tokens|(prompt|input|request|message)[^.]{0,40} too long|maximum.{0,20}tokens|n_ctx", re.I)
_SIZE = re.compile(r"(?:maximum context length is|context (?:size|length|window)(?: of)?[^0-9]{0,20}|n_ctx\W{0,4})\s*(\d[\d,]{3,8})", re.I)


def too_long(error: str) -> tuple[bool, int | None]:
    """Does this error say that the text didn't fit? And how much would have, if it says so."""
    if not _TOO_LONG.search(error or ""):
        return False, None
    m = _SIZE.search(error)
    n = int(m[1].replace(",", "")) if m else None
    return True, n if n and LOWEST <= n <= HIGHEST else None
