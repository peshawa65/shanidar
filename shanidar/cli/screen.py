"""The assistant with the look: what happens (code.UI) is shown by look.Look. Nothing is decided there: every None and every unclear answer is a no.

Text of others, from a model, a file or a command, goes only into the parts of Look that are for it, and is cleaned before as well (plain.py)."""
import _thread
import re
from pathlib import Path

from shanidar import fitting, plain
from shanidar.cli import code, look

READING = {"read_file": ("Read", "path"), "list_files": ("Listed", "path"), "search": ("Searched", "pattern"), "read_output": ("Read", "id")}
# what the model is told in its own terms, for a person
IN_WORDS = (("old_string was not found", "the place it wanted to change isn't there like that"), ("old_string appears", "that place is there more than once"),
            ("are identical", "it wouldn't have changed anything"), ("only a part of it", "it had read only a part of the file"), ("hadn't read it", "it hadn't read the file"),
            ("plan mode", "in plan mode it only reads"), (fitting.NO_ROOM, "no room left in this step; it asks again"))
YES_NO_ELSE = "No, and tell it what to do instead"


def _count(name: str, result: str) -> str:
    if name == "read_file":
        n = len(re.findall(r"(?m)^\s*\d+  ", result))
        return f"{n} line{'' if n == 1 else 's'}" + (", not all" if "[This is not the end" in result else "")
    n = 0 if result.startswith("(no matches") else len(result.splitlines())
    return f"{n} {'match' if name == 'search' and n == 1 else 'matches' if name == 'search' else 'entries' if name == 'list_files' else 'lines'}"


def _rows(before: bytes | None, after: bytes) -> list[tuple[int | None, str, str]]:
    """The changed places with their line numbers and three lines around them."""
    import difflib

    from shanidar.cli.changes import _lines, as_text
    a, b, rows = _lines(as_text(before)), _lines(as_text(after)), []
    for n, group in enumerate(difflib.SequenceMatcher(None, a, b, autojunk=False).get_grouped_opcodes(3)):
        if n:
            rows.append(("...", " ", ""))
        for op, i1, i2, j1, j2 in group:
            if op == "equal":
                rows += [(j1 + k + 1, " ", x.rstrip("\n")) for k, x in enumerate(b[j1:j2])]
                continue
            rows += [(i1 + k + 1, "-", x.rstrip("\n")) for k, x in enumerate(a[i1:i2])]
            rows += [(j1 + k + 1, "+", x.rstrip("\n")) for k, x in enumerate(b[j1:j2])]
    return rows


class Live(code.UI):
    def __init__(self, out=None, inp=None):
        self.look = look.Look(out, inp)
        self.inp, self.out, self._esc, self._shown = self.look.inp, self.look.out, False, False

    # ---- telling
    def write(self, text: str) -> None:
        """Short messages of ours. A list keeps its columns, everything else is wrapped."""
        text = plain.visible(text).strip("\n")
        if re.fullmatch(r"\([^()\n].*\)", text, re.S) and text.count("(") == text.count(")"):         # "(like this)" is for the plain screen
            text = text[1:-1]
        if not text.strip():
            return
        if re.search(r"(?m)^  \S|\S {2,}\S", text):
            self.look._begin("note")
            self.look.lines([[("", "  " + p)] for ln in look.theirs(text).split("\n") for p in plain._pieces(ln.expandtabs(4), self.look.columns - 4)])
        else:
            self.look.note(text)

    def start(self, model: str, folder: Path, tip: str) -> None:
        local = code.is_local(model)
        self.look.welcome(model.removeprefix("local/"), "on this PC, free" if local else "not on this PC", folder, "type / to see what you can do")

    def using(self, model: str) -> None:
        pass                                                 # the welcome says it

    def said(self, piece: str) -> None:
        self.look.said(plain.visible(piece) if piece != "\r" else "")

    def said_end(self) -> None:
        self.look.said_end()

    def theirs(self, text: str) -> None:
        self.look.output(text, most=100_000)

    def show_diff(self, text: str) -> None:
        self.look.output(text, most=400)

    def output(self, text: str, code_) -> None:
        self.look.output(text if text.strip() else "(it printed nothing)", f"exit code {code_}")

    # ---- what the model does: one line when it is done
    def tool(self, name: str, args: dict) -> None:
        pass

    def tool_done(self, name: str, args: dict, result: str) -> None:
        verb, key = READING.get(name, ({"write_file": "Changed", "edit_file": "Changed", "run_command": "Ran"}.get(name, "Asked for"), "command" if name == "run_command" else "path"))
        target = str(args.get(key) or ("the folder" if name == "list_files" else "" if name in READING or key == "path" and name in ("write_file", "edit_file") else name))
        if result.startswith(("refused:", "error:", "skipped:")):
            why = result.partition(". This is the file now")[0].partition(":")[2].strip()
            if why.startswith(("the user rejected", "the user declined")):
                self.look.action("Not done", target, "you said no")
            else:
                self.look.action(verb, target, next((t for w, t in IN_WORDS if w in why), why), failed=True)
        elif name in READING:
            self.look.action(verb, target, _count(name, result))
        elif name != "run_command":                                                          # its output and exit code were shown
            self.look.action(verb, target, "/undo takes it back")

    # ---- asking
    def ask(self, question: str, default: bool = False) -> bool:
        return self.look.question("{}", choices=[("y", "Yes"), ("n", "No")], default="y" if default else "n", names=[" ".join(question.split())]) == "y"

    def _instead(self) -> str:
        self.look.note("What should it do instead? Enter: nothing.")
        return (self.look.ask_line() or "").strip()

    def ask_change(self, rel: str, before: bytes | None, after: bytes, notes: list[str]) -> bool | str:
        """Enter means yes: /undo takes it back."""
        rows = _rows(before, after)
        body = self.look.diff(rows) if rows else ["Only line ends or bytes that can't be seen are different."]
        key = self.look.question("Change {}?" if before is not None else "Make the file {}?", body=[*body, *notes], names=[rel], default="y",
                                 choices=[("y", "Yes"), ("n", "No"), ("t", YES_NO_ELSE)], foot="/undo takes it back.")
        return True if key == "y" else self._instead() if key == "t" else False

    def ask_command(self, command: str, folder: Path, seconds: int, again: str, always: str) -> str:
        key = self.look.question("Run this command?", default="n", body=[
            *self.look.command(command), f"In {folder}, for at most {seconds} seconds. It runs as you, and /undo can't take back what it does.",
            *([f"Asking again: {again}."] if again else []), *([f"If you choose always: {always}"] if always else [])],
            choices=[("y", "Yes, once"), *([("a", "Always, exactly this command, in this session")] if always else []), ("n", "No"), ("t", YES_NO_ELSE)])
        return {"y": "once", "a": "always"}.get(key) or (self._instead() or "no" if key == "t" else "no")

    def repeated_command(self, command: str) -> None:
        self.look.action("Runs", command, "you allowed exactly this; /allowed takes it back")

    def ask_plan(self, plan: str) -> str:
        self.look.output(plan, "The model's plan. Nothing has been changed yet.", most=100_000)
        key = self.look.question("Start with this plan?", ["It still asks before every change and every command."], default="n",
                                 choices=[("y", "Yes, start"), ("n", "No"), ("t", "Change the plan")])
        return "yes" if key == "y" else self._instead() or "no" if key == "t" else "no"

    def choose(self, question: str, options: list[tuple[str, str]], default: str) -> str:
        title, _, body = question.strip("\n").partition("\n")
        keys = [k for k, _ in options]
        key = self.look.question("{}", names=[title], body=[ln.strip() for ln in body.split("\n") if ln.strip()], default=str(keys.index(default) + 1),
                                 choices=[(str(i), " ".join(t.split(" ")) if len(t) < 60 else t) for i, (_, t) in enumerate(options, 1)])
        return keys[int(key) - 1] if key else default

    def ask_line(self, commands, status) -> str | None:
        return self.look.ask_line(commands, look.Status(status[0].removeprefix("local/"), *status[1:]))

    def readline(self, prompt: str) -> str | None:
        self.look.note(plain.visible(prompt).strip())
        return self.look.ask_line()

    def typed(self) -> bool:
        return self.look.typed()

    def drop_waiting(self) -> None:
        self.look.drop_waiting()

    # ---- working
    def working(self, label: str, can_stop: bool = False):
        def stop():                                          # from the look's own thread: the program's main thread gets it like a Ctrl+C
            self._esc = True
            _thread.interrupt_main()
        self._esc = False
        return self.look.working(label, stop if can_stop else None)

    def progress(self, text: str) -> None:
        work = self.look._work
        if work and text:
            work.label = look.short(text, max(10, self.look.columns - 30))

    def stopped(self) -> bool:
        esc, self._esc = self._esc, False
        return esc


def make(out=None, inp=None) -> code.UI:
    """The look at a terminal, plain text everywhere else."""
    import sys
    out, inp = out or sys.stdout, inp or sys.stdin
    return Live(out, inp) if out.isatty() and inp.isatty() else code.UI(out, inp)
