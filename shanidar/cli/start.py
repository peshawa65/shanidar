"""How `shanidar` starts for a person: which folder, which model, and only questions that someone can answer.

Without a terminal (a pipe, a script) nothing is ever asked: there is one sentence that says what to do, and the program ends with an error."""
import json
import os
import re
import sys
from pathlib import Path

from shanidar import plain
from shanidar.cli import code_sessions

GB = 1_000_000_000                                              # as shops and download pages count: the same number everywhere
PREFERRED = ("qwen2.5-coder:7b", "qwen2.5:7b", "llama3.1:8b", "qwen3:4b")                # for work with files: these can use tools
WHY = {"qwen2.5-coder:7b": "good at code", "qwen3:4b": "smaller and faster", "qwen2.5:7b": "good all-round", "llama3.1:8b": "good all-round",
       "gemma3:4b": "good for chat, understands pictures"}
SIGN_IN = "Not signed in to a group. Sign in with: shanidar login"


# ---------- what is remembered ----------
def _file() -> Path:
    return code_sessions.home() / "settings.json"


def settings() -> dict:
    try:
        d = json.loads(_file().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def remember(**changes) -> None:
    from shanidar.worker.agent import write_private
    try:
        _file().parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = _file().with_suffix(".tmp")
        write_private(tmp, json.dumps({**settings(), **changes}, ensure_ascii=False))
        os.replace(tmp, _file())
    except OSError:
        pass                                                    # then it is asked again next time


# ---------- the folder ----------
def _windows_folders() -> list[Path]:
    names = ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "ProgramData")
    return [Path(v) for n in names if (v := os.environ.get(n))]


def _system_folders() -> list[Path]:
    return [Path(p) for p in ("/usr", "/etc", "/bin", "/sbin", "/lib", "/lib64", "/boot", "/dev", "/proc", "/sys", "/var", "/opt", "/root", "/System", "/Library",
                              "/Applications", "/private/etc", "/private/var/db")]


def not_a_project(root: Path) -> str | None:
    """Why the assistant doesn't touch files in this folder, or None. A project always is a folder further down."""
    home = Path.home()
    if root == root.parent:
        return "this is the top of a drive"
    if root == home:
        return "this is your home folder"
    if root in home.parents:
        return "this folder holds everyone's home folders"
    if os.name == "nt":
        if any(root == f or f in root.parents for f in _windows_folders()):
            return "this is a Windows folder"
    elif root != home and home not in root.parents and any(root == f or f in root.parents for f in _system_folders()):
        return "this is a system folder"
    return None


def as_administrator() -> bool:
    if os.name == "nt":
        import ctypes
        try:
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        except OSError:
            return False
    return os.geteuid() == 0


def trusted(root: Path) -> bool:
    return os.path.normcase(str(root)) in (settings().get("trusted") or [])


def trust(root: Path, files: bool) -> None:
    """The person's answer for this folder: may I work with the files here, or only chat?"""
    me, known = os.path.normcase(str(root)), settings()
    lists = {k: {x for x in (known.get(k) if isinstance(known.get(k), list) else []) if isinstance(x, str)} - {me} for k in ("trusted", "only_chat")}
    lists["trusted" if files else "only_chat"].add(me)
    remember(**{k: sorted(v) for k, v in lists.items()})


def may_use_files(ui, root: Path) -> bool:
    """For a person at a terminal. False: chat only."""
    if why := not_a_project(root):
        if root == Path.home():
            return in_the_home_folder(ui, root)
        ui.write(f"{why[:1].upper()}{why[1:]}, so I only chat here and don't touch files.\nTo work on a project, go to its folder first:\n\n  cd {Path.home() / 'my-project'}\n  shanidar\n")
        return False
    if trusted(root):
        return True
    if os.path.normcase(str(root)) in (settings().get("only_chat") or []):
        ui.write("In this folder I only chat, as you chose. To let me work with the files here, type /trust\n")
        return False
    said = ui.choose(f"\nIs this your project? May I work in this folder?\n  {plain.exact(str(root))}\nI can read the files here. I ask before every change and every command.\n"
                     "If someone you don't know gave you this folder, choose 2.", [("yes", "Yes, work here"), ("no", "No, only chat")], default="no")
    trust(root, said == "yes")
    if said == "yes":
        return True
    ui.write("All right, I only chat and don't touch files here. If you change your mind, type /trust\n")
    return False


def typed(name: str) -> str:
    """As it must be typed after cd: with a space only in quotation marks (PowerShell, macOS, Linux)."""
    return f'"{plain.exact(name)}"' if " " in name else plain.exact(name)


def in_the_home_folder(ui, home: Path) -> bool:
    """Most people open a terminal and are here. True: there is a project folder now, and we are in it."""
    said = ui.choose("\nThis is your home folder, so I only chat here and don't touch files. What would you like?",
                     [("no", "Only chat"), ("new", "Make a folder for a project, and work there")], default="no")
    if said != "new":
        ui.write("If you have a project already, go to its folder first:\n\n  cd my-project\n  shanidar\n")
        return False
    for _ in range(5):
        name = (ui.readline("Name of the new folder (Enter: none): ") or "").strip()
        if not name:
            break
        if re.search(r'[\\/:*?"<>|\x00-\x1f]', name) or name.startswith((".", "~", "-")) or name.endswith(".") or len(name) > 80 \
                or re.fullmatch(r"(?i)(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?", name):
            ui.write("That can't be the name of a folder. Letters, numbers, spaces and - are fine.\n")
            continue
        p = home / name
        try:
            p.mkdir()
        except FileExistsError:
            ui.write(f"{plain.exact(name)} is there already. To work in it:\n\n  cd {typed(name)}\n  shanidar\n")
            continue
        except OSError as e:
            ui.write(f"The folder couldn't be made: {e.strerror or e}\n")
            continue
        os.chdir(p)
        trust(p.resolve(), True)                                # just made, and empty: nothing in it can be someone else's
        ui.write(f"Made {plain.exact(str(p))}. I work there now. Next time:\n\n  cd {typed(name)}\n  shanidar\n")
        return True
    ui.write("All right, I only chat here.\n")
    return False


# ---------- the model ----------
def _gb(size: int) -> str:
    return f"{size / GB:.1f} GB" if size >= GB else f"{size / 1e6:.0f} MB"


def _size(name: str) -> int:
    from shanidar.runner import catalog
    return sum(f["size"] for f in catalog.MODELS[name]["files"])


def _free_disk() -> int:
    import shutil

    from shanidar.runner import store
    at = store.HOME
    while not at.exists():
        at = at.parent
    return shutil.disk_usage(at).free


def here(tools: bool) -> list[str]:
    """The models on this PC that can chat (and use tools), the most suitable first."""
    from shanidar.runner import store
    names = [m["name"] for m in store.list_models() if "completion" in m["caps"] and (not tools or "tools" in m["caps"])]
    order = [settings().get("model"), *PREFERRED]
    return sorted(names, key=lambda n: (order.index(n) if n in order else len(order), n))


def offers(tools: bool) -> list[str]:
    """What we would download here: from our own list, only what fits this PC."""
    from shanidar.runner import catalog, sources
    mem = sources.memory()
    names = [n for n in (*PREFERRED, "gemma3:4b") if n in catalog.MODELS and (not tools or "tools" in catalog.MODELS[n]["caps"])]
    fits = {n: sources.fits(_size(n), mem) for n in names}
    best = [n for n in ("qwen2.5-coder:7b", "qwen3:4b", "gemma3:4b", "qwen2.5:7b", "llama3.1:8b") if n in names]
    return [n for level in ("gpu", "memory") for n in best if fits[n] == level][:3]


def download(ui, name: str) -> bool:
    """True if it is here now. Everything that ordinarily goes wrong is said in a sentence."""
    import httpx

    from shanidar.runner import cli as runner_cli, store
    try:
        ui.write(runner_cli.pull(name, yes=True).partition(" Try: ")[0] + "\n")
        return True
    except httpx.TransportError:
        ui.write("\nThe internet can't be reached, so the download stopped. What is here already is kept for next time.\n")
    except KeyboardInterrupt:
        ui.write("\nStopped. What is here already is kept for next time.\n")
    except store.StoreError as e:
        ui.write(f"\nNot downloaded: {e}\n")
    except OSError as e:
        ui.write(f"\nNot downloaded: {e.strerror or e}\n")
    return False


def choose_download(ui, tools: bool, chat: str | None = None) -> str | None:
    """`chat`: a model that is here already, but can only chat."""
    from shanidar.runner import msvc
    if why := msvc.problem():
        ui.write(f"\n{why}\n")
        return None
    names = offers(tools)
    if chat:
        if names:
            said = ui.choose(f"\n{chat} on this PC can chat, but it can't work with files. For that I need one of these. It's downloaded once.",
                             [*((n, f"{n:<18} {_gb(_size(n)):>7}   {WHY.get(n, '')}") for n in names), ("chat", f"Only chat, with {chat}")], default="chat")
            if said != "chat":
                return said if download(ui, said) else None
        remember(only_chat_with=chat)                           # not asked at every start
        return chat
    if not names:
        ui.write("No model from our list fits this PC's memory. Smaller ones: shanidar pull hf.co/ORG/MODEL-GGUF\n")
        return None
    said = ui.choose("\nI need an AI model first. It's downloaded once, then it runs on this PC, free and without the internet.",
                     [*((n, f"{n:<18} {_gb(_size(n)):>7}   {WHY.get(n, '')}") for n in names), ("no", "Not now")], default="no")
    if said == "no":
        ui.write("Nothing was downloaded. Type shanidar again when you want one.\n")
        return None
    return said if download(ui, said) else None


def unknown(name: str) -> str:
    from shanidar.runner import catalog, store
    have = [m["name"] for m in store.list_models()]
    return (f"I don't know a model called '{plain.exact(name)[:80]}'.\n  On this PC:   {', '.join(have) or 'none yet'}\n"
            f"  To download:  {', '.join(n for n, m in sorted(catalog.MODELS.items()) if n not in have and "completion" in m["caps"])}\n"
            "  Any other from Hugging Face:  shanidar pull hf.co/ORG/MODEL-GGUF\n")


def wanted(ui, name: str, person: bool) -> str | None:
    """A model the person named: here, downloaded now, or a sentence that says why not."""
    from shanidar.runner import catalog, store
    name = store.canonical(name.strip())
    if store.installed(name):
        return name
    known = catalog.canonical(name.lower())
    if known not in catalog.MODELS:
        ui.write(unknown(name))
        return None
    if not person:
        ui.write(f"{known} isn't on this PC. Download it with: shanidar pull {known}\n")
        return None
    ui.drop_waiting()
    if ui.ask(f"{known} isn't on this PC yet. Download it now? {_gb(_size(known))}, {_gb(_free_disk())} free.", default=True):
        return known if download(ui, known) else None
    ui.write("Nothing was downloaded.\n")
    return None


def choose_here(ui, person: bool) -> str | None:
    """For `shanidar run` without a name: the only one, one from a list, or a download."""
    names = here(tools=False)
    if len(names) < 2 or not person:
        return pick(ui, person, tools=False)
    return ui.choose("Which model?", [(n, n) for n in names], default=names[0])


def pick(ui, person: bool, tools: bool) -> str | None:
    """No model was named."""
    names = here(tools)
    if names:
        return names[0]
    chat = next(iter(here(False)), None) if tools else None
    if chat and person:
        return chat if settings().get("only_chat_with") == chat else choose_download(ui, tools, chat)
    if person:
        return choose_download(ui, tools)
    if chat:
        ui.write(f"{chat} on this PC can chat, but it can't work with files. Only chat with it: shanidar run {chat}\n")
    ui.write(f"There is no suitable model on this PC yet. Download one with: shanidar pull {PREFERRED[0]}\n")
    return None


def crowded(name: str) -> str | None:
    """Is something else on the graphics card? A second model there makes both very slow, or doesn't start at all."""
    import psutil

    from shanidar.runner import engine, store
    ours, others = os.path.normcase(str(store.HOME / "llama")), False
    mine = {p.pid for p in psutil.Process().children(recursive=True)}
    for p in psutil.process_iter(["exe"]):
        others = others or (p.pid not in mine and os.path.normcase(p.info["exe"] or "").startswith(ours + os.sep))
    free, need = engine.free_vram_mb(), sum(f["size"] for f in (store.installed(name) or {}).get("files", [])) / 2**20 * 1.1 + 400
    full = free is not None and free < need and engine.gpu_failures().get(name) is None
    if not full and not others:
        return None
    return ("Another Shanidar program on this PC has a model loaded" if others else "Something else is using the graphics card's memory") + (
        f" ({free / 1024:.1f} GB free, {name} needs about {need / 1024:.1f})" if full else "") + (
        ". This will be slow or may not start. An unused model is unloaded after 5 minutes.\n" if others else
        ". This will be slow or may not start. Closing games or other AI programs helps.\n")


# ---------- starting the assistant ----------
def reachable(url: str) -> bool:
    import httpx
    try:
        httpx.get(url, timeout=2)
        return True
    except httpx.HTTPError:
        return False


def assistant(a, key: str | None, client=None, ui=None) -> None:
    """`shanidar` and `shanidar code`. With a key someone gave, or the host's own, and a server that answers it works through that server; otherwise
    with the models on this PC. Someone who only signed in still gets this PC's models: files leave it only for a model of the group that was
    asked for by name. `client`: given by tests."""
    import httpx

    from shanidar.cli import account, code, screen
    ui, root = ui or screen.make(), Path.cwd().resolve()
    person = ui.inp.isatty() and ui.out.isatty() and not a.prompt
    options = dict(yes_reads=a.yes_reads, notes=not a.no_agents_md, save=not a.no_save, resume=a.resume, plan=a.plan, skills=not a.no_skills)
    named = a.model or os.environ.get("SHANIDAR_CODE_MODEL") or ""
    signed_in = client is None and key is not None and account.is_login(a.url, key)
    if signed_in and a.resume and not a.model:                  # a session with a model of the group goes on there, any other on this PC
        old = code.choose(root, ui, a.resume)
        a.resume = options["resume"] = old["id"] if old else None
        named = str((old or {}).get("model") or "") if old else named
    elsewhere = "/" in named and not named.startswith(("local/", "hf.co/", "file/"))
    if client is None and key and (elsewhere or (not signed_in and reachable(a.url))):
        client = httpx.Client(base_url=a.url, headers={"Authorization": f"Bearer {key}"}, timeout=httpx.Timeout(600, connect=10))
    if client is None and elsewhere:
        sys.exit(f"{plain.exact(named)} runs in a group or at a provider. {SIGN_IN}")
    files = True
    if person:
        if as_administrator():
            ui.write("You opened this window as administrator. A command you allow here could change anything on this PC.\n"
                     "Better: close this window, open a normal one and type shanidar again.\n")
        files = may_use_files(ui, root)
    elif client is None and (why := not_a_project(root)):
        files = False                                       # nobody there to ask: the safe side
        print(f"Chat only: files aren't touched here ({why}).", file=sys.stderr)
    model = a.model or (os.environ.get("SHANIDAR_CODE_MODEL") if not a.resume else None)
    if client is None:
        from shanidar.cli import here as this_pc
        name = None
        if model or not a.resume:
            name = wanted(ui, model.removeprefix("local/"), person) if model else pick(ui, person, tools=files)
            if not name:
                sys.exit(1)
            model = f"local/{name}"
            remember(model=name)
            if person and (busy := crowded(name)):
                ui.write(busy)
            if person:
                ui.using(name)
        client = this_pc.client(ui.write, soon=name if person else None)
        options["here"] = True
    code.run(client, model, a.prompt, ui=ui if person else None, files=files, **options)
