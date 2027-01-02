"""`/model` inside a session: the models that are here, those that could be downloaded, and any other from Hugging Face. What is downloaded and how it is checked is the
runner's work (runner/store.py, runner/sources.py); this is only the conversation about it."""
import threading

from shanidar import plain
from shanidar.cli import start

MOST = 9                                  # so many answers can be chosen with one key
STOPPED = "Stopped. What is here already is kept for next time."
_last: list[threading.Event] = []                                  # set when the download that was started last has really ended


class Stop(Exception):
    pass


def can(caps) -> str:
    """What a model can do, in the words of the list."""
    return ("files and chat" if "tools" in caps else "only chat") + (", pictures on the web page" if "vision" in caps else "")


def about(name: str, caps) -> str:
    return f"{name} can " + ("work with files and chat." if "tools" in caps else "chat, but it can't work with files.") + (" It also understands pictures, on the web page." if "vision" in caps else "")


def downloadable() -> list[str]:
    """Of our own list: what fits this PC and isn't here, the most suitable first."""
    from shanidar.runner import catalog, sources, store
    mem, here = sources.memory(), {m["name"] for m in store.list_models()}
    names = [n for n in start.WHY if n in catalog.MODELS and n not in here]
    level = {n: sources.fits(start._size(n), mem) for n in names}
    return [n for want in ("gpu", "memory") for n in names if level[n] == want]


# ---------- the list ----------
def _rows(here: list[dict], current: str) -> list[tuple[str, str]]:
    rows = [(f"use {m['name']}", f"{m['name']:<20} on this PC   {can(m['caps'])}" + (" (this one now)" if m["name"] == current else "")) for m in here]
    for n in downloadable():
        from shanidar.runner import catalog
        rows.append((f"get {n}", f"{n:<20} {start._gb(start._size(n)):>7} to download   {can(catalog.MODELS[n]['caps'])}; {start.WHY[n]}"))
    return rows


def choose(ui, current: str, more: list[tuple[str, str]] = ()) -> str | None:
    """-> "use NAME", "get NAME", "other", a key of `more`, or None: keep the present one. `more`: models of a group."""
    from shanidar.runner import store
    here = sorted((m for m in store.list_models() if "completion" in m["caps"]), key=lambda m: (m["name"] != current, "tools" not in m["caps"], m["name"]))
    rows, first = [*_rows(here, current), *more], 0
    while True:
        room = MOST - 2
        page = rows[first:] if len(rows) - first <= room else rows[first:first + room - 1]
        rest = len(rows) - first - len(page)
        options = [*page, *([("more", f"More ({rest})")] if rest else []), ("other", "Another one from Hugging Face"), ("keep", f"Keep {current}")]
        said = ui.choose("\nWhich model? A download is checked, and it stays on this PC." if not first else "\nMore models", options, default="keep")
        if said != "more":
            return None if said == "keep" else said
        first += len(page)


# ---------- the download ----------
def _in_thread(ui, label: str, work) -> object:
    """`work(progress)` in another thread, so that Esc and Ctrl+C count at once, also while the internet says nothing. What is downloaded already stays."""
    got, stop, over, now = [], threading.Event(), threading.Event(), [label]

    def progress(done, total):
        if stop.is_set():
            raise Stop
        now[0] = f"{label}  {done / 1e9:.2f} of {total / 1e9:.2f} GB, {100 * done // total if total else 100}%"

    def run():
        try:
            got.append((work(progress), None))
        except BaseException as e:
            got.append((None, e))
        finally:
            over.set()
    t = threading.Thread(target=run, daemon=True, name="download")
    with ui.working(label, can_stop=True):
        try:
            _last[:] = [over]
            t.start()
            while not over.wait(0.2):                       # not t.join(): if Ctrl+C hits Python 3.12 in there, it takes the thread for ended, and it isn't
                ui.progress(now[0])
        except KeyboardInterrupt:
            stop.set()
            ui.stopped()
            over.wait(2)
            raise Stop from None
    if now[0] != label:
        ui.progress(now[0])
    ui.progress("")
    result, error = got[0]
    if error is not None:
        raise error
    return result


def get(ui, name: str, found: dict | None = None) -> bool:
    """Download one of our list, or what sources.look_up found. Everything that ordinarily goes wrong is said in a sentence."""
    import httpx

    from shanidar.runner import catalog, msvc, sources, store
    if _last and not _last[0].is_set():
        ui.write("The download that was stopped is still ending. Try again in a moment.\n")
        return False
    if why := msvc.problem():
        ui.write(f"{why}\n")
        return False
    try:
        _in_thread(ui, f"Engine {catalog.LLAMA_TAG}", lambda p: store.server_binary(progress=p))
        _in_thread(ui, name, lambda p: store.pull(name, p, found))
        return True
    except Stop:
        ui.write(f"{STOPPED}\n")
    except httpx.TransportError:
        ui.write("The internet can't be reached, so the download stopped. What is here already is kept for next time.\n")
    except (store.StoreError, sources.SourceError) as e:
        ui.write(f"Not downloaded: {plain.exact(str(e))}\n")
    except OSError as e:
        ui.write(f"Not downloaded: {e.strerror or e}\n")
    return False


def other(ui, text: str | None = None) -> str | None:
    """A model from outside our list, through the same checks and questions as `shanidar pull`. -> its name, if it is here now."""
    from shanidar.runner import cli as runner_cli
    from shanidar.runner import sources, store
    if text is None:
        text = (ui.readline("Name or link, for example hf.co/ORG/MODEL-GGUF (Enter: none): ") or "").strip()
        if not text:
            return None
        if "/" not in text:
            ui.write("That has no publisher in front. On Hugging Face a model's name has two parts: ORG/MODEL.\n")
            return None
        text = text if "://" in text or text.lower().startswith(("hf.co/", "huggingface.co/")) else f"hf.co/{text}"
    try:
        found = _in_thread(ui, "Looking it up", lambda p: sources.look_up(text))            # no files of this PC here: that is `shanidar pull FILE`
    except Stop:
        ui.write("Stopped.\n")
        return None
    except (sources.SourceError, store.StoreError) as e:
        ui.write(f"{plain.exact(str(e))}\n")
        return None
    if found["source"] == "catalogue" and store.installed(found["name"]):
        return found["name"]
    ui.write(runner_cli.describe(found) + "\n")
    if found["problem"]:
        ui.write(f"It can't be used here: {plain.exact(found['problem'])}\n")
        return None
    ui.drop_waiting()
    if not ui.ask(f"Download it? {start._gb(found['size'])}, {start._gb(start._free_disk())} free."):
        ui.write("Nothing was downloaded.\n")
        return None
    return found["name"] if get(ui, found["name"], found) else None


def named(ui, name: str) -> str | None:
    """`/model NAME` for a model on this PC or one that could be: -> the name, if it is here now."""
    from shanidar.runner import catalog, store
    name = store.canonical(name.strip().removeprefix("local/"))
    if store.installed(name):
        return name
    known = catalog.canonical(name.lower())
    if known in catalog.MODELS and "completion" in catalog.MODELS[known]["caps"]:
        ui.drop_waiting()
        if not ui.ask(f"{known} isn't on this PC yet. Download it now? {start._gb(start._size(known))}, {start._gb(start._free_disk())} free.", default=True):
            ui.write("Nothing was downloaded.\n")
            return None
        return known if get(ui, known) else None
    if name.lower().startswith(("hf.co/", "huggingface.co/", "https://", "http://")):
        return other(ui, name)
    ui.write(f"I don't know a model called '{plain.exact(name)[:80]}'. /model shows the list.\n")
    return None
