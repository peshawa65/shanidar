"""The input box, with the list of "/" commands below it. Only this file needs prompt_toolkit, and it is loaded after the start screen is there."""
import time

from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import to_formatted_text
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import create_input
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.layout import (
    BufferControl,
    ConditionalContainer,
    Dimension,
    FormattedTextControl,
    HSplit,
    Layout,
    VSplit,
    Window,
)
from prompt_toolkit.layout.processors import AfterInput, BeforeInput, PasswordProcessor
from prompt_toolkit.output import ColorDepth, create_output
from prompt_toolkit.styles import Style

from shanidar.cli.look import BAR, KEYSTONE, short, width

HINT = "Say what you want to do, or type / for commands"
SHOWN = 8                                                                    # commands in the list at once
AGAIN_S = 2.0
PASTE_S = 0.008
DEPTH = {0: ColorDepth.DEPTH_1_BIT, 4: ColorDepth.DEPTH_4_BIT, 8: ColorDepth.DEPTH_8_BIT, 24: ColorDepth.DEPTH_24_BIT}


def application(look, layout, keys, **kw) -> Application:
    return Application(layout=layout, key_bindings=keys, erase_when_done=True, style=Style.from_dict(look.paint.for_toolkit()), color_depth=DEPTH[look.paint.depth],
                       input=create_input(look.inp), output=create_output(look.out), **kw)


def _redraw_cleanly(app) -> None:
    """When the window gets narrower, the terminal breaks each line of the box in two. The library counts the old lines and would leave some behind."""
    usual, seen = app._on_resize, [app.output.get_size().columns]

    def resized() -> None:
        now, before = max(1, app.output.get_size().columns), seen[0]
        seen[0] = now
        at = app.renderer._cursor_pos
        if extra := at.y * ((before - 2) // now) + at.x // now:
            app.output.cursor_up(extra)
        usual()
    app._on_resize = resized


def piece(style: str, text: str) -> tuple[str, str]:
    return (f"class:{style}" if style else "", text)


def ask_line(look, commands: list, status) -> tuple[str, bool] | None:
    """(the text, typed by hand) or None."""
    if look._history is None:
        look._history = InMemoryHistory()
    buf = Buffer(history=look._history, multiline=True)
    at, left, pasted, closed, last = [0], [0.0], [False], [""], [0.0]

    def found() -> list:
        t = buf.text
        if not t.startswith("/") or " " in t or "\n" in t or closed[0] == t:
            return []
        return [c for c in commands if c[0].split(" ")[0].startswith(t)]

    def changed(_):
        at[0], left[0], last[0] = 0, 0.0, time.monotonic()
        if not buf.text:
            pasted[0] = False
    buf.on_text_changed += changed
    listed = Condition(lambda: bool(found()))
    keys = KeyBindings()

    @keys.add("enter")
    def _(e):
        # Old consoles send a pasted block as ordinary keys. No hand presses Enter this soon after a letter, or has more letters ready behind it.
        if buf.text and (e.app.key_processor.input_queue or time.monotonic() - last[0] < PASTE_S):
            pasted[0] = True
            buf.insert_text("\n")
            return
        if f := found():
            whole = f[min(at[0], len(f) - 1)][0]
            word, _, more = whole.partition(" ")
            if more and buf.text != word:                                    # it needs a word from the person
                buf.text = word + " "
                buf.cursor_position = len(buf.text)
                return
            buf.text = word
        elif buf.text.endswith("\\") and buf.cursor_position == len(buf.text):
            buf.text = buf.text[:-1] + "\n"
            buf.cursor_position = len(buf.text)
            return
        if buf.text.strip():
            buf.append_to_history()
            e.app.exit(result=(buf.text, not pasted[0]))

    @keys.add("escape", "enter")
    @keys.add("c-j")
    def _(e):
        buf.insert_text("\n")

    @keys.add("up", filter=listed)
    def _(e):
        at[0] = (at[0] - 1) % len(found())

    @keys.add("down", filter=listed)
    def _(e):
        at[0] = (at[0] + 1) % len(found())

    @keys.add("tab", filter=listed)
    def _(e):
        word, _, more = found()[at[0]][0].partition(" ")
        buf.text = word + (" " if more else "")
        buf.cursor_position = len(buf.text)

    @keys.add("up", filter=~listed)
    def _(e):
        buf.auto_up()

    @keys.add("down", filter=~listed)
    def _(e):
        buf.auto_down()

    @keys.add("escape", eager=False)
    def _(e):
        closed[0] = buf.text                                                 # only the list goes; what was typed stays

    @keys.add(Keys.BracketedPaste)
    def _(e):
        pasted[0] = True
        buf.insert_text(e.data.replace("\r\n", "\n").replace("\r", "\n"))

    @keys.add("c-c")
    @keys.add("<sigint>")
    def _(e):
        if buf.text:
            buf.reset()
        elif time.monotonic() - left[0] < AGAIN_S:
            e.app.exit(result=None)
        else:
            left[0] = time.monotonic()

    @keys.add("c-d")
    def _(e):
        if not buf.text:
            e.app.exit(result=None)
        else:
            buf.delete()

    def cols() -> int:
        return max(20, app.output.get_size().columns - 1)

    def edge(a, b):
        return Window(FormattedTextControl(lambda: [piece("key", a + "─" * (cols() - 2) + b)]), height=1, dont_extend_height=True)

    def side(*order):                                                        # as high as the text between them
        return [Window(width=1, char="│" if x else " ", style="class:key") for x in order]

    def menu():
        f, out = found(), []
        first = max(0, min(at[0] - SHOWN + 1, len(f) - SHOWN))
        wide = max((width(c) for c, _ in f), default=0) + 3
        for i, (c, what) in enumerate(f[first:first + SHOWN], first):
            on = i == at[0]
            out += [piece("key", "  > " if on else "    "), piece("b" if on else "", c + " " * (wide - width(c))), piece("" if on else "dim", short(what, cols() - wide - 5)), piece("", "\n")]
        if len(f) > SHOWN:
            out += [piece("dim", f"    {len(f)} commands; go on typing to see fewer"), piece("", "\n")]
        return to_formatted_text(out[:-1])

    def below():
        if time.monotonic() - left[0] < AGAIN_S:
            return [piece("b", "  Press Ctrl+C again to leave")]
        if not status:
            return []
        a = f"  {status.model}" + (f" · {status.mode}" if status.mode else "")
        b = "" if status.full is None else f"conversation {status.full}% full"
        gap = cols() - width(a) - width(b) - 2
        return [piece("dim", a + " " * gap + b if gap > 1 else short(a, cols()) + (f"\n  {b}" if b else ""))]

    def hint():
        return [piece("dim", short(HINT, cols() - 8))] if not buf.text else []
    text = Window(BufferControl(buf, input_processors=[AfterInput(hint)]), wrap_lines=True, dont_extend_height=True,
                  height=lambda: Dimension(min=1, max=max(1, app.output.get_size().rows // 2)))
    box = VSplit([*side(1, 0), Window(FormattedTextControl([piece("key", KEYSTONE + " ")]), width=2, dont_extend_width=True), text, *side(0, 1)])
    all_ = HSplit([edge("┌", "┐"), box, edge("└", "┘"),
                   ConditionalContainer(Window(FormattedTextControl(menu), dont_extend_height=True), listed),
                   Window(FormattedTextControl(below), dont_extend_height=True, wrap_lines=False)], width=lambda: Dimension.exact(cols()))
    layout = Layout(VSplit([all_, Window()]), focused_element=text)
    app = application(look, layout, keys, refresh_interval=None)
    app.ttimeoutlen = app.timeoutlen = 0.05                                  # Esc answers at once
    _redraw_cleanly(app)
    return app.run()


def ask_choice(look, choices, foot: list[str], default: str | None, again: str = "") -> str | None:
    """The choices under a question. again: the title once more, if the question is longer than the window."""
    ids = [k for k, _ in choices]
    at, ready, burst = [ids.index(default) if default in ids else -1], [None], [0.0]      # ready: None until the first drawing, then False, then True
    keys = KeyBindings()

    def meant(e) -> bool:
        """Only a key pressed by hand while the question was on the screen counts, not one of a pasted block or one from before."""
        now = time.monotonic()
        if e.app.key_processor.input_queue:
            burst[0] = now
        return ready[0] is True and now - burst[0] > 0.05

    def answer(e, key):
        if meant(e):
            e.app.exit(result=key)

    for k in ids:
        keys.add(k)(lambda e, k=k: answer(e, k))
        if k.upper() != k:
            keys.add(k.upper())(lambda e, k=k: answer(e, k))
    keys.add("enter")(lambda e: answer(e, ids[at[0]] if at[0] >= 0 else None))
    keys.add("escape")(lambda e: answer(e, None))
    keys.add("c-c")(lambda e: e.app.exit(result=None))
    keys.add("<sigint>")(lambda e: e.app.exit(result=None))

    @keys.add("up")
    def _(e):
        at[0] = (at[0] - 1) % len(ids) if at[0] >= 0 else len(ids) - 1

    @keys.add("down")
    def _(e):
        at[0] = (at[0] + 1) % len(ids)

    @keys.add(Keys.Any)
    @keys.add(Keys.BracketedPaste)
    def _(e):
        meant(e)

    def draw():
        room, out = max(20, app.output.get_size().columns - 1) - 8, []
        bar = piece("key", BAR + " ")
        if again:
            out += [bar, piece("b", short(again, room)), piece("", "\n"), bar, piece("", "\n")]
        for i, (k, text) in enumerate(choices):
            on = i == at[0]
            out += [bar, piece("key", "> " if on else "  "), piece("b", f"{k}  "), piece("b" if on else "", short(text, room)), piece("", "\n")]
        for ln in ["", *foot] if foot else []:
            out += [bar, piece("dim", ln), piece("", "\n")]
        return out[:-1]
    app = application(look, Layout(Window(FormattedTextControl(draw, focusable=True, show_cursor=False), wrap_lines=False, dont_extend_height=True)), keys)
    app.ttimeoutlen = app.timeoutlen = 0.05

    def first(_):
        if ready[0] is None:
            ready[0] = False
            app.loop.call_later(0.15, listen)

    def listen():
        """From here on a key is an answer. Not decided by the clock when a key is handled: if the program or the whole PC hangs, a key from before
        the question is handled late. The loop handles what it was told of before it gets here. On Windows another thread tells it, maybe only after
        this; so as long as something still lies unread, we wait."""
        if look._more_waits():
            app.loop.call_later(0.05, listen)
        else:
            ready[0] = True
    app.after_render += first
    return app.run()


def ask_secret(look, label: str) -> str | None:
    buf, keys = Buffer(multiline=False), KeyBindings()
    keys.add("enter")(lambda e: e.app.exit(result=buf.text or None))
    keys.add("escape")(lambda e: e.app.exit(result=None))
    keys.add("c-c")(lambda e: e.app.exit(result=None))
    keys.add("<sigint>")(lambda e: e.app.exit(result=None))
    before = [piece("key", BAR + " "), piece("b", label + ": ")]
    line = Window(BufferControl(buf, input_processors=[PasswordProcessor("•" if look.live else "*"), BeforeInput(before)]), height=1)
    app = application(look, Layout(line), keys)
    app.ttimeoutlen = app.timeoutlen = 0.05
    got = app.run()
    look.lines([[("key", BAR + " "), ("b", label + ": "), ("dim", "(not shown)" if got else "no answer")]])
    return got
