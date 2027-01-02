"""`shanidar` command-line client.

The key comes from --key, then $SHANIDAR_API_KEY, then `shanidar login`, then data/admin.key (on the server's own PC). account.py says which goes where.
Examples:
  shanidar chat "Explain what a GPU does in one sentence"            (default community model)
  shanidar chat --model local/gemma3:4b "hi"                         (your own PC, free)
  shanidar connect openai  then  shanidar chat --model openai/gpt-4o-mini "hi"
  shanidar models | shanidar connections | shanidar usage
  shanidar plugins list | shanidar plugins run word-stats --input-json '{"text": "a b c"}' --wait
  shanidar submit-echo --sleep 30 hello
  shanidar submit-train --epochs 10 --epoch-seconds 2
  shanidar jobs | shanidar job 3 | shanidar workers | shanidar balance
  shanidar add-user alice
  shanidar worker pause | shanidar worker resume
  shanidar code   (coding assistant in this folder)   shanidar code -p "fix the failing test"
"""
import argparse
import difflib
import errno
import json
import re
import sys

import httpx

from shanidar import config, plain
from shanidar.cli import account, helptext


WAITS_FOR_A_CARD = {
    "no_gpu_pc": "It needs a graphics card, and waits for a computer whose owner allows programs to use it.",
    "allow_gpu_on_your_pc": "It needs a graphics card. Your own PC has one: allow it there with: shanidar worker allow-gpu-programs"}


def _key(a) -> str:
    from shanidar.cli import start
    return account.key_for(a.url, a.key) or sys.exit(start.SIGN_IN)


def _print(x) -> None:
    print(json.dumps(x, indent=2, default=str, ensure_ascii=False))  # show Kurdish/Arabic text as letters


def _add_plugin_commands(sub) -> None:
    pl = sub.add_parser("plugins", help="community plugins: reusable prompts and sandboxed scripts")
    ps = pl.add_subparsers(dest="pcmd", required=True)
    ls = ps.add_parser("list", help="the directory (public approved plugins + your own)")
    ls.add_argument("--mine", action="store_true"); ls.add_argument("--installed", action="store_true")
    ls.add_argument("-q", "--query", default="", help="search name/description/slug")
    ls.add_argument("--kind", choices=["prompt", "script"])
    sh = ps.add_parser("show"); sh.add_argument("slug")
    cr = ps.add_parser("create", help="create a plugin from a file (prompt text or Python script)")
    cr.add_argument("--name", required=True); cr.add_argument("--kind", choices=["prompt", "script"], required=True)
    cr.add_argument("--file", required=True); cr.add_argument("--public", action="store_true")
    cr.add_argument("--slug"); cr.add_argument("--description", default=""); cr.add_argument("--license", default="MIT")
    cr.add_argument("--model", help="prompt plugins: suggested model")
    cr.add_argument("--cpus", type=float, default=1); cr.add_argument("--memory-mb", type=int, default=512)
    up = ps.add_parser("update", help="publish a new version from a file")
    up.add_argument("slug"); up.add_argument("--file", required=True); up.add_argument("--changelog")
    for name in ("publish", "unpublish", "install", "uninstall", "archive"):
        ps.add_parser(name).add_argument("slug")
    fk = ps.add_parser("fork", help="copy a plugin into your own private plugin")
    fk.add_argument("slug"); fk.add_argument("--new-slug"); fk.add_argument("--name")
    rn = ps.add_parser("run", help="run a plugin as a job")
    rn.add_argument("slug")
    g = rn.add_mutually_exclusive_group()
    g.add_argument("--input", help="input as text"); g.add_argument("--input-json", help="input as JSON")
    g.add_argument("--input-file", help="read the input text from a file")
    rn.add_argument("--community", action="store_true",
                    help="allow volunteer PCs to run it (they can see the input); default: trusted PCs only")
    rn.add_argument("--model", help="prompt plugins: override the suggested model")
    rn.add_argument("--wait", action="store_true", help="follow the job and print its result")
    ps.add_parser("review-queue", help="admins: versions waiting for review")
    rv = ps.add_parser("review", help="admins: approve or reject a version")
    rv.add_argument("slug"); rv.add_argument("version", type=int); rv.add_argument("decision", choices=["approve", "reject"])
    rv.add_argument("--note")


def _plugin_line(p: dict) -> str:
    flags = [p["visibility"]] + (["mine"] if p.get("mine") else []) + (["installed"] if p.get("installed") else []) \
        + (["archived"] if p.get("archived") else [])
    rev = f" review={p['review']}" if p.get("review") and p["review"] != "none" else ""
    return (f"{p['slug']:<24} {p['kind']:<7} v{p.get('latest_version') or p.get('approved_version')}{rev}  "
            f"[{', '.join(flags)}]  by {p['owner']} · {p['runs']} runs · {p['installs']} installs  {p['name']}")


def _follow(http, call, job: dict) -> None:
    """Wait for a job: stream chat text as it is written, or poll a batch job, then print the result."""
    if job["type"] == "chat":
        event = None
        with http.stream("GET", f"/jobs/{job['id']}/stream", timeout=None) as r:
            for line in r.iter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    data = json.loads(line[6:])
                    if event == "delta":
                        print(data["text"], end="", flush=True)
                    elif event == "done":
                        job = data
                        break
        print()
    else:
        import time
        while job["state"] in ("queued", "leased"):
            time.sleep(1)
            job = call("GET", f"/jobs/{job['id']}")
        if job["state"] == "succeeded":
            res = {k: v for k, v in (job.get("result") or {}).items()
                   if k not in ("normalized_seconds", "wall_seconds", "cpu_score")}
            _print(res)
    if job["state"] != "succeeded":
        sys.exit(f"job {job['id']} {job['state']}: {job.get('error')}")
    print(f"[job {job['id']}, worker {job['worker_id']}]", file=sys.stderr)


def _plugins(a, http, call) -> None:
    from pathlib import Path
    if a.pcmd == "list":
        params = {"q": a.query, "mine": a.mine, "installed": a.installed, **({"kind": a.kind} if a.kind else {})}
        rows = call("GET", "/plugins", params=params)
        for p in rows:
            print(_plugin_line(p))
        if not rows:
            print("no plugins found")
    elif a.pcmd == "show":
        p = call("GET", f"/plugins/{a.slug}")
        v = p["version"]
        print(_plugin_line(p))
        if p["description"]:
            print(f"  {p['description']}")
        print(f"  version {v['version']} · review {v['review']} · sha256 {v['sha256'][:16]}… · settings {v['settings']}"
              + (f" · forked from {p['forked_from']}" if p.get("forked_from") else ""))
        print("  ---- " + ("prompt" if p["kind"] == "prompt" else "script") + " ----")
        print("\n".join("  " + line for line in v["body"].splitlines()))
    elif a.pcmd == "create":
        settings = {"model": a.model} if a.kind == "prompt" else {"cpus": a.cpus, "memory_mb": a.memory_mb}
        p = call("POST", "/plugins", json={
            "name": a.name, "kind": a.kind, "body": Path(a.file).read_text(encoding="utf-8"),
            "visibility": "public" if a.public else "private", "description": a.description, "license": a.license,
            "settings": settings, **({"slug": a.slug} if a.slug else {})})
        print(_plugin_line(p))
        if p.get("review") == "pending":
            print("  public plugins are reviewed before others can see them: waiting for an admin")
    elif a.pcmd == "update":
        p = call("POST", f"/plugins/{a.slug}/versions",
                 json={"body": Path(a.file).read_text(encoding="utf-8"), "changelog": a.changelog})
        print(_plugin_line(p))
    elif a.pcmd in ("publish", "unpublish"):
        p = call("PATCH", f"/plugins/{a.slug}", json={"visibility": "public" if a.pcmd == "publish" else "private"})
        print(_plugin_line(p))
    elif a.pcmd in ("install", "uninstall"):
        p = call("POST" if a.pcmd == "install" else "DELETE", f"/plugins/{a.slug}/install")
        print(_plugin_line(p))
    elif a.pcmd == "archive":
        _print(call("DELETE", f"/plugins/{a.slug}"))
    elif a.pcmd == "fork":
        body = {k: v for k, v in (("slug", a.new_slug), ("name", a.name)) if v}
        print(_plugin_line(call("POST", f"/plugins/{a.slug}/fork", json=body)))
    elif a.pcmd == "run":
        if a.input_json is not None:
            try:
                inp = json.loads(a.input_json)
            except json.JSONDecodeError as e:
                sys.exit(f"--input-json is not valid JSON ({e}). Tip: put the JSON in a file and use --input-file, "
                         "or use --input for plain text.")
        else:
            inp = Path(a.input_file).read_text(encoding="utf-8") if a.input_file else a.input
        job = call("POST", f"/plugins/{a.slug}/run", json={
            "input": inp, "compute": "community" if a.community else "private", "model": a.model})
        print(f"job {job['id']} queued ({job['name']}, {'community' if a.community else 'trusted PCs only'})",
              file=sys.stderr)
        if a.wait:
            _follow(http, call, job)
    elif a.pcmd == "review-queue":
        rows = call("GET", "/plugins/review/queue")
        for v in rows:
            print(f"{v['slug']} v{v['version']} ({v['kind']}) by {v['owner']} · sha256 {v['sha256'][:16]}… · "
                  f"{v['changelog'] or ''}")
        if not rows:
            print("nothing waiting for review")
    elif a.pcmd == "review":
        p = call("POST", f"/plugins/{a.slug}/versions/{a.version}/review", json={"decision": a.decision, "note": a.note})
        print(_plugin_line(p))


class _Parser(argparse.ArgumentParser):
    """The whole program: a short help, and a wrong command gets a sentence instead of the list of all of them."""

    def format_help(self) -> str:
        return helptext.EVERYDAY

    def error(self, message: str):
        wrong = re.search(r"argument cmd: invalid choice: '([^']*)'", message)
        if wrong:
            # never one that deletes or stops something: people copy what is suggested
            near = difflib.get_close_matches(wrong[1], self.commands().keys() - {"rm", "disconnect", "restore", "cancel", "erase-deleted"}, 1)
            message = f"There is no command '{plain.exact(wrong[1])[:40]}'." + (f" Did you mean: shanidar {near[0]}?" if near else "")
        self.exit(2, f"{message}\nshanidar --help shows the commands.\n")

    def commands(self) -> dict[str, str | None]:
        sub = next(a for a in self._actions if isinstance(a, argparse._SubParsersAction))
        said = {c.dest: c.help for c in sub._choices_actions}
        return {name: said.get(name) for name in sub.choices}


def main(argv: list[str] | None = None, client: httpx.Client | None = None) -> None:
    """Ordinary mishaps end with a sentence, not with a page of program lines."""
    given = list(sys.argv[1:] if argv is None else argv)
    url = account.where(given[given.index("--url") + 1] if "--url" in given[:-1] else None, "--key" in given)
    try:
        _main(argv, client)
    except KeyboardInterrupt:
        sys.stderr.write("\nStopped.\n")
        sys.exit(130)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        sys.exit(f"Can't reach {plain.exact(url)}. Is Shanidar running there?")
    except httpx.TimeoutException:
        sys.exit(f"{plain.exact(url)} took too long to answer. Try again.")
    except (httpx.TransportError, httpx.InvalidURL, httpx.UnsupportedProtocol) as e:
        sys.exit(f"The connection to {plain.exact(url)} failed: {e}")
    except BrokenPipeError:                                  # `shanidar jobs | head`
        sys.stderr.close()
        sys.exit(1)
    except OSError as e:
        if e.errno != errno.ENOSPC:
            raise
        sys.exit("There is no space left on the disk.")


def _main(argv: list[str] | None = None, client: httpx.Client | None = None) -> None:
    """`client` lets tests drive the CLI against an in-process coordinator."""
    for stream in (sys.stdout, sys.stderr):          # an answer with an emoji must not crash a program on an older encoding
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    p = _Parser(prog="shanidar")
    p.add_argument("--url")
    p.add_argument("--key")
    sub = p.add_subparsers(dest="cmd", parser_class=argparse.ArgumentParser)      # without a command: the assistant, like `shanidar code`
    hp = sub.add_parser("help", help="the everyday commands; help all: every command")
    hp.add_argument("what", nargs="?", choices=["all"])
    c = sub.add_parser("chat", help="chat with any model: local/<m> (your PC), community/<m>, <provider>/<m>")
    c.add_argument("prompt"); c.add_argument("--model")
    c.add_argument("--fallback", help="comma-separated models to try if --model can't serve (opt-in)")
    c.add_argument("--allow-less-private", action="store_true",
                   help="let the fallback leave your PC / go to a provider (otherwise refused)")
    fb = sub.add_parser("fallback", help="saved fallback rules: if MODEL can't serve, try these instead")
    fbs = fb.add_subparsers(dest="fcmd", required=True)
    fbs.add_parser("list")
    fset = fbs.add_parser("set"); fset.add_argument("model"); fset.add_argument("fallback", nargs="+")
    fset.add_argument("--allow-less-private", action="store_true"); fset.add_argument("--wait", type=float)
    fclr = fbs.add_parser("clear"); fclr.add_argument("model")
    pu = sub.add_parser("pull", help="download a model onto this PC: a name from Shanidar's list, hf.co/ORG/REPO[:VERSION], an "
                                     "https link to a .gguf file, or a .gguf file on this PC")
    pu.add_argument("model")
    pu.add_argument("--sha256", help="check the file against this SHA-256")
    pu.add_argument("--yes", action="store_true", help="don't ask before downloading")
    pu.add_argument("--move", action="store_true", help="for a file on this PC: delete the original afterwards")
    pu.add_argument("--on-my-pcs", action="store_true", help="ask your worker PCs to download it instead (via the coordinator)")
    pu.add_argument("--worker", type=int, action="append", help="with --on-my-pcs: only this worker id (repeatable)")
    pu.add_argument("--wait", action="store_true", help="with --on-my-pcs: show progress until done")
    rn = sub.add_parser("run", help="chat with a downloaded model in the terminal, on this PC only")
    rn.add_argument("model", nargs="?", help="without a name: the one you have, or a list to choose from")
    rn.add_argument("question", nargs="*", help="answer this once, and end. Without it: a conversation, or the question from a pipe")
    rn.add_argument("--retry-gpu", action="store_true", help="try the GPU again after an earlier GPU failure")
    rn.add_argument("--web", action="store_true", help="answer with Wikipedia and research papers, and name the sources")
    sub.add_parser("list", help="models downloaded on this PC (Shanidar runner)")
    shr = sub.add_parser("share", help="let a model from outside Shanidar's list answer other people's questions on this PC")
    shr.add_argument("model"); shr.add_argument("--off", action="store_true", help="keep it for yourself")
    rmp = sub.add_parser("rm", help="delete a downloaded model from this PC"); rmp.add_argument("model")
    sb = sub.add_parser("sandbox", help="the sandboxed engine volunteers use for other people's AI jobs")
    sb.add_argument("action", choices=["status", "pull", "check"],
                    help="status | pull (download the pinned image) | check (network isolation test)")
    sb.add_argument("--retry-gpu", action="store_true",
                    help="check: let models that failed on the GPU inside the OS sandbox try it again")
    sb.add_argument("--json", action="store_true", help="status: machine-readable (used by the installers)")
    sv = sub.add_parser("serve", help="OpenAI-compatible API for this PC's models at http://127.0.0.1:11435/v1")
    sv.add_argument("--port", type=int, default=11435)
    sub.add_parser("pulls", help="your recent model downloads")
    sub.add_parser("models", help="every model you can use right now")
    cn = sub.add_parser("connect", help="add your own API key for a provider (openai, anthropic, google, ...)")
    cn.add_argument("provider"); cn.add_argument("--base-url", help="only for provider 'custom'")
    sub.add_parser("connections")
    dc = sub.add_parser("disconnect"); dc.add_argument("provider")
    sub.add_parser("usage", help="your recent gateway requests")
    sw = sub.add_parser("sweep", help="split a training experiment into pieces run across all PCs")
    sw.add_argument("name"); sw.add_argument("--lr", default="0.01,0.02,0.05", help="comma-separated values")
    sw.add_argument("--hidden", default="32,64"); sw.add_argument("--epochs", type=int, default=6)
    sw.add_argument("--epoch-seconds", type=float, default=0); sw.add_argument("--cpus", type=float, default=2)
    sub.add_parser("groups")
    gp = sub.add_parser("group"); gp.add_argument("id", type=int)
    cc = sub.add_parser("cancel", help="cancel a job, or a whole split job with all its pieces")
    cc.add_argument("id", type=int)
    e = sub.add_parser("submit-echo"); e.add_argument("message"); e.add_argument("--sleep", type=float, default=0)
    sub.add_parser("jobs")
    j = sub.add_parser("job"); j.add_argument("id", type=int)
    sub.add_parser("workers")
    sub.add_parser("balance")
    u = sub.add_parser("add-user"); u.add_argument("name")
    li = sub.add_parser("login", help="sign in to your group on this PC, with your name and password")
    li.add_argument("address", nargs="?", help="the group's address, as in your browser"); li.add_argument("--name", help="your name in the group")
    sub.add_parser("logout", help="sign out of your group on this PC")
    rp = sub.add_parser("reset-password", help="on the server's own PC: a new password for an account, also yours if you forgot it")
    rp.add_argument("name"); rp.add_argument("--data", help="the server's data folder, if not the default")
    sub.add_parser("set-password", help="set a password for your account so you can log in on the web page")
    tr = sub.add_parser("submit-train", help="sandboxed demo training job with per-epoch checkpoints")
    tr.add_argument("--epochs", type=int, default=10); tr.add_argument("--epoch-seconds", type=float, default=0)
    tr.add_argument("--lr", type=float, default=0.02); tr.add_argument("--cpus", type=float, default=2)
    tr.add_argument("--private", action="store_true")
    w = sub.add_parser("worker", help="this PC as part of a group: join, start, status, pause, resume, leave")
    w.add_argument("action", choices=["join", "start", "status", "pause", "resume", "leave", "allow-gpu-programs", "stop-gpu-programs"], metavar="ACTION",
                   help="join: with --code, and --url before 'worker' | start: work until Ctrl+C | status | pause | resume | leave: deregister, delete "
                        "local data | allow-gpu-programs, stop-gpu-programs: may programs from the group use this PC's graphics card?")
    w.add_argument("--code", help="join: the join code from the person who runs the group")
    w.add_argument("--account", help="join: the name you signed up with on the group's web page (asks for the password)")
    w.add_argument("--name", help="join: what this PC is called in the group")
    w.add_argument("--home", help="worker home dir, if not the default")
    w.add_argument("--yes", action="store_true", help="leave, allow-gpu-programs: without asking")
    w.add_argument("--force", action="store_true", help="leave: delete local data even if the coordinator is unreachable")
    co = sub.add_parser("code", help="terminal coding assistant in the current folder (tools run on this PC)")
    co.add_argument("--model", help="default local/qwen2.5-coder:7b (or $SHANIDAR_CODE_MODEL): stays on your PC")
    co.add_argument("-p", "--prompt", help="one task, then exit (otherwise an interactive session)")
    co.add_argument("--continue", dest="resume", nargs="?", const="last", metavar="NUMBER", help="go on with the last session of this project, or with this "
                    "one from the list (? lets you choose)")
    co.add_argument("--plan", action="store_true", help="only read and make a plan first; nothing changes until you approve it")
    co.add_argument("--no-save", action="store_true", help="don't save this session (sessions are kept on this PC only)")
    co.add_argument("--sessions", action="store_true", help="list this project's saved sessions, and exit")
    co.add_argument("--forget", metavar="NUMBER", help="delete a saved session of this project (or: all), and exit")
    co.add_argument("--no-agents-md", action="store_true", help="don't give the project's AGENTS.md to the model")
    co.add_argument("--no-skills", action="store_true", help="leave out skills, yours and the project's")
    co.add_argument("--yes-reads", action="store_true",
                    help="with a non-local model, share file reads without asking each time")
    kn = sub.add_parser("knowledge", help="ask questions about your own documents (with sources)")
    kns = kn.add_subparsers(dest="kcmd", required=True)
    kc = kns.add_parser("create", help="make a Files workspace searchable")
    kc.add_argument("name"); kc.add_argument("--workspace", required=True, help="workspace name or id")
    kns.add_parser("list")
    ki = kns.add_parser("index", help="read new and changed files (unchanged ones are skipped)")
    ki.add_argument("collection", help="collection name or id"); ki.add_argument("--no-wait", action="store_true")
    ka = kns.add_parser("ask", help="ask a question; the answer cites your files")
    ka.add_argument("collection"); ka.add_argument("question"); ka.add_argument("--model")
    ad = sub.add_parser("admin", help="admins: pilot invites, volunteer join codes, aggregate numbers")
    ads = ad.add_subparsers(dest="admcmd", required=True)
    inv = ads.add_parser("invite", help="N one-time sign-up codes that tag new accounts with a pilot name")
    inv.add_argument("--count", type=int, required=True); inv.add_argument("--pilot", required=True)
    inv.add_argument("--for", dest="mark", choices=["student", "researcher"], help="mark the new accounts, so they may use other "
                                                                                   "volunteers' computers (your word, not proof)")
    inv.add_argument("--note"); inv.add_argument("--days", type=float, default=30, help="valid for (default 30)")
    ads.add_parser("users", help="every account, and whether it is marked as student or researcher")
    mk = ads.add_parser("mark", help="say that an account belongs to a student or researcher (or take it back)")
    mk.add_argument("name"); mk.add_argument("mark", choices=["student", "researcher", "none"])
    ads.add_parser("marks", help="who set which mark or approved which PC, and when")
    ads.add_parser("pcs", help="every PC in the group, whose it is, and whether you agreed that it works for others")
    ap = ads.add_parser("approve", help="let a PC that was added without a join code work for other members")
    ap.add_argument("id", type=int); ap.add_argument("--revoke", action="store_true", help="take it back: only its owner can use it")
    jc = ads.add_parser("join-code", help="a code for volunteer PCs to join (optionally counted in a pilot)")
    jc.add_argument("--uses", type=int, default=1); jc.add_argument("--pilot"); jc.add_argument("--note")
    jc.add_argument("--hours", type=float, default=72)
    st = ads.add_parser("stats", help="aggregate numbers (counts only: no content, no names)")
    st.add_argument("--since", help="date like 2026-12-01 (default: the last 30 days)")
    st.add_argument("--pilot"); st.add_argument("--include-admin", action="store_true")
    st.add_argument("--json", action="store_true")
    ag = sub.add_parser("agents", help="your agent runs: sync = keep a copy of runs and chats on this PC")
    ags = ag.add_subparsers(dest="acmd", required=True)
    sy = ags.add_parser("sync", help="download your agent runs (all steps) and chats into a local folder (incremental)")
    sy.add_argument("--to", help="folder (default: .shanidar/history in your home folder)")
    bk = sub.add_parser("backup", help="on the coordinator's PC: save all its data to one file (contains secrets)")
    bk.add_argument("--to", help="folder for the backup (default: .shanidar/backups in your home folder)")
    bk.add_argument("--keep", type=int, metavar="N", help="then delete all but the newest N backups made by this command")
    bk.add_argument("--data", help="the coordinator's data folder, if not the default")
    rs = sub.add_parser("restore", help="on the coordinator's PC: bring back a backup (stop the coordinator first)")
    rs.add_argument("archive"); rs.add_argument("--data", help="the coordinator's data folder, if not the default")
    rs.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    er = sub.add_parser("erase-deleted", help="on the coordinator's PC, once after an update from before 2027: remove text that was deleted earlier from the "
                                              "database file (stop the coordinator first; it makes a backup)")
    er.add_argument("--to", help="folder for the backup, if not the default"); er.add_argument("--data", help="the coordinator's data folder, if not the default")
    er.add_argument("--yes", action="store_true", help="don't ask for confirmation")
    _add_plugin_commands(sub)
    a = p.parse_args(argv)
    if a.cmd == "help":
        print(helptext.everything({n: h for n, h in p.commands().items() if n != "help"}) if a.what else helptext.EVERYDAY, end="")
        return
    if a.cmd is None:
        a = p.parse_args([*(sys.argv[1:] if argv is None else argv), "code"])
    plain.protect_terminal()                         # names, answers and logs come from other people
    if a.cmd in ("login", "logout", "reset-password"):
        from pathlib import Path
        from shanidar.cli import screen
        ui = screen.make()
        done = (account.login(ui, a.address or a.url, a.name) if a.cmd == "login" else account.logout(ui) if a.cmd == "logout" else
                account.reset_password(ui, Path(a.data) if a.data else config.DATA_DIR, a.name))
        if not done:
            sys.exit(1)
        return
    a.url = account.where(a.url, bool(a.key))

    if a.cmd == "sandbox":
        import json as _json
        from shanidar.runner import engine as rengine, ossandbox, sandbox, store as rstore
        if a.retry_gpu and a.action != "check":
            sys.exit("--retry-gpu goes with check: shanidar sandbox check --retry-gpu")
        from shanidar.worker import probe
        from shanidar.cli.worker_cmd import _settings
        from shanidar.worker.agent import HOME
        d = probe.docker_info()
        # `check` re-runs the OS-sandbox self-test now; otherwise the last result (re-run when a week old)
        os_sb = ossandbox.selftest() if a.action == "check" else ossandbox.status()
        state = sandbox.readiness(d, [m["name"] for m in rstore.list_models() if rstore.is_shared(m)], bool(_settings(HOME).get("trusted")),
                                  os_sandbox=os_sb)
        try:
            if a.action == "pull":
                if not d or d.get("isolation") != "vm":
                    sys.exit(f"not downloading: {state['reason']}")
                backend = sandbox.backend_for(d)
                print(f"downloading the AI sandbox ({backend}, about {sandbox.IMAGE_MB[backend] / 1024:.1f} GB) …")
                sandbox.pull_image(backend)
                state = sandbox.readiness(d, state["models"], state["trusted"], os_sandbox=os_sb)
            elif a.action == "check":
                checks = os_sb.get("checks") or {}
                print("OS sandbox (AI jobs):", "OK, closed: no internet, no way back to this PC, no reading your files"
                      if os_sb.get("ok") else f"not usable: {os_sb.get('reason')}")
                if checks:
                    print("  checks:", ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in checks.items()))
                from shanidar.runner.ossandbox.engine import metal_missing
                if os_sb.get("ok") and metal_missing():
                    print(f"  {metal_missing()}")
                failed = rengine.gpu_failures(rengine.SANDBOX_FAILURES)
                if failed and a.retry_gpu:
                    rengine.forget_gpu_failure(record=rengine.SANDBOX_FAILURES)
                    print(f"  will try the GPU again in the OS sandbox: {', '.join(sorted(failed))}")
                elif failed:
                    print(f"  on the CPU after failing to start on the GPU in the OS sandbox: {', '.join(sorted(failed))}"
                          " (to try again: shanidar sandbox check --retry-gpu)")
                if not d:
                    if not os_sb.get("ok"):
                        sys.exit(state["reason"])
                else:
                    image = sandbox.IMAGES[sandbox.backend_for(d)]
                    if not sandbox.image_present(image):      # `docker run` would download it, and nobody asked for that
                        print("Docker sandbox: not downloaded, so not checked (shanidar sandbox pull downloads it)")
                    else:
                        sandbox.ensure_network()
                        ok = sandbox.egress_blocked(image, ["--runtime", d["vm_runtime"]] if d.get("vm_runtime") else [])
                        print("Docker sandbox network isolation:",
                              "OK, it can't reach the internet" if ok else "FAILED: it can reach the internet")
        except sandbox.SandboxError as e:
            sys.exit(f"sandbox {a.action} failed: {e}")
        if a.json:
            print(_json.dumps({**state, "os_sandbox": {"ok": bool(os_sb.get("ok")), "reason": os_sb.get("reason")}}))
        else:
            print(f"AI jobs from others: {'yes' if state['ready'] else 'not yet'}: {state['reason']}")
            if state.get("isolation"):
                print(f"isolation: {state['isolation']} ({state['isolation_detail']})")
        return
    local_pull = a.cmd == "pull" and not (a.on_my_pcs or a.worker)
    if local_pull or a.cmd in ("run", "list", "rm", "serve", "share"):  # this PC's own models: no coordinator needed
        from shanidar.runner import cli as runner_cli
        from shanidar.runner.store import StoreError
        from shanidar.runner.engine import EngineError
        try:
            if a.cmd == "pull":
                print(runner_cli.pull(a.model, a.sha256, a.yes, a.move))
            elif a.cmd == "run":
                from shanidar.cli import screen, start
                if a.question or not sys.stdin.isatty():
                    runner_cli.once(a.model, " ".join(a.question) or None, retry_gpu=a.retry_gpu, web=a.web)
                    return
                if a.web:
                    sys.exit('With --web, write the question too: shanidar run MODEL "a question" --web')
                ui, person = screen.make(), sys.stdin.isatty() and sys.stdout.isatty()
                name = start.wanted(ui, a.model.removeprefix("local/"), person) if a.model else start.choose_here(ui, person)
                if not name:
                    sys.exit(1)
                if person and (busy := start.crowded(name)):
                    ui.write(busy)
                start.remember(model=name)
                runner_cli.run(name, retry_gpu=a.retry_gpu)
            elif a.cmd == "list":
                print(runner_cli.list_models())
            elif a.cmd == "share":
                print(runner_cli.share(a.model, not a.off))
            elif a.cmd == "rm":
                print(runner_cli.rm(a.model))
            else:
                runner_cli.serve(a.port)
        except (StoreError, EngineError, OSError) as e:
            sys.exit(f"{a.cmd} failed: {e}")
        except KeyboardInterrupt:
            print()
        return

    if a.cmd in ("backup", "restore", "erase-deleted"):  # work on the data folder directly, not through the API
        from pathlib import Path
        from shanidar import backup
        data = Path(a.data) if a.data else config.DATA_DIR
        try:
            print(backup.backup_command(data, Path(a.to) if a.to else None, a.keep) if a.cmd == "backup"
                  else backup.erase_command(data, Path(a.to) if a.to else None, yes=a.yes) if a.cmd == "erase-deleted"
                  else backup.restore_command(Path(a.archive), data, yes=a.yes))
        except (backup.BackupError, OSError) as e:
            sys.exit(f"{a.cmd} failed: {e}")
        return

    if a.cmd == "worker":  # the owner controls their own machine; only `leave` contacts the coordinator
        from pathlib import Path
        from shanidar.cli import worker_cmd
        from shanidar.worker.agent import HOME
        home = Path(a.home) if a.home else HOME
        if a.action in ("join", "start"):
            from shanidar.worker import agent
            agent.main(worker_cmd.agent_args(a.action, home, a.url, a.code, a.account, a.name))
        elif a.action in ("allow-gpu-programs", "stop-gpu-programs"):
            print(worker_cmd.gpu_programs(home, a.action.startswith("allow"), yes=a.yes))
        elif a.action == "leave":
            print(worker_cmd.leave(home, yes=a.yes, force=a.force, http=client))
        else:
            print({"status": worker_cmd.status, "pause": worker_cmd.pause, "resume": worker_cmd.resume}[a.action](home))
        return

    if a.cmd == "code":
        from shanidar.cli import code, start
        if a.sessions or a.forget:
            code.list_or_forget(a.forget)
            return
        start.assistant(a, account.key_for(a.url, a.key), client)
        return

    http = client or httpx.Client(base_url=a.url, headers={"Authorization": f"Bearer {_key(a)}"}, timeout=30)

    def call(method, path, **kw):
        r = http.request(method, path, **kw)
        if r.is_redirect:                            # never followed: the key belongs to this address only
            sys.exit(account.sent_on(a.url))
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except Exception:
                detail = r.text
            sys.exit(f"{r.status_code}: {detail}")
        return r.json()

    if a.cmd == "knowledge":
        def collection_id(ref):
            if str(ref).isdigit():
                return int(ref)
            match = [c for c in call("GET", "/knowledge") if c["name"].lower() == str(ref).lower()]
            if not match:
                sys.exit(f"no collection called {ref!r} (shanidar knowledge list)")
            return match[0]["id"]

        def show(c):
            p = c.get("progress") or {}
            extra = f" ({p.get('files_done')}/{p.get('files_total')} files)" if c["state"] == "indexing" else ""
            print(f"{c['id']:>3}  {c['name']:<24} {c['state']}{extra}: {c['files_indexed']} of {c['files']} files, "
                  f"{c['chunks']} passages" + (f"  error: {c['error']}" if c.get("error") else ""))
            for f in c.get("file_list") or []:
                if f["status"] != "indexed" or f.get("reread"):
                    print(f"       {f['name']}: {f['status']} - {f['note']}")

        if a.kcmd == "create":
            ref = a.workspace
            ws = [w for w in call("GET", "/files/workspaces") if str(w["id"]) == ref or w["name"].lower() == ref.lower()]
            if not ws:
                sys.exit(f"no workspace {ref!r}")
            show(call("POST", "/knowledge", json={"name": a.name, "workspace_id": ws[0]["id"]}))
            print(f"Next: shanidar knowledge index {a.name!r}")
        elif a.kcmd == "list":
            for c in call("GET", "/knowledge"):
                show(c)
        elif a.kcmd == "index":
            show(call("POST", f"/knowledge/{collection_id(a.collection)}/index",
                      params={} if a.no_wait else {"wait": "true"}, timeout=3600))
        else:
            r = call("POST", f"/knowledge/{collection_id(a.collection)}/ask",
                     json={"question": a.question, **({"model": a.model} if a.model else {})}, timeout=600)
            print(r["answer"])
            shown = [c for c in r["citations"] if c["cited"]] or r["citations"]
            if shown:
                print("\nSources:")
                for c in shown:
                    print(f"  [{c['n']}] {c['file']}" + (f", {c['loc']}" if c["loc"] else "")
                          + f"  (match {c['score']:.2f})")
        return

    if a.cmd == "admin":
        if a.admcmd == "invite":
            r = call("POST", "/admin/invites", json={"count": a.count, "pilot": a.pilot, "note": a.note, "mark": a.mark,
                                                    "expires_in_days": a.days})
            print(f"{len(r['codes'])} invite code(s) for pilot '{r['pilot']}' (each works once; shown only now):")
            print("\n".join(f"{c}   {a.url.rstrip('/')}/?invite={c}" for c in r["codes"]))
            print("\nSend each person their own link: it opens sign-up with the code filled in.")
            print(f"These accounts will be marked as {a.mark}: they may use other volunteers' computers." if a.mark else
                  "These accounts get no mark, so they can use their own PC, their own keys and your trusted computers, but not other "
                  "volunteers' computers. To allow that: --for student or --for researcher, or later: shanidar admin mark NAME student")
            if "127.0.0.1" in a.url or "localhost" in a.url:
                print("These links only open on this PC. Put the address members use in place of "
                      f"{a.url.rstrip('/')} (see docs/pilot.md).")
        elif a.admcmd == "users":
            r = call("GET", "/admin/users")
            print("Other volunteers' computers work for: " + ("everyone (SHANIDAR_VOLUNTEERS_FOR=everyone)" if r["rule"] is None else
                                                              " and ".join(f"{x}s" for x in r["rule"])))
            for u in r["users"]:
                print(f"{u['id']:>4}  {u['name']:<24} {u['mark'] or 'no mark':<12} {u['pcs']} PC(s)" + (f"  pilot: {u['pilot']}" if u["pilot"] else "")
                      + ("  (admin)" if u["is_admin"] else ""))
        elif a.admcmd == "mark":
            who = [u for u in call("GET", "/admin/users")["users"] if u["name"].lower() == a.name.lower()]
            if not who:
                sys.exit(f"there is no account named {a.name!r} (shanidar admin users lists them)")
            u = call("POST", f"/admin/users/{who[0]['id']}/mark", json={"mark": None if a.mark == "none" else a.mark})
            print(f"{u['name']}: {u['mark'] or 'no mark'}. " + ("They may now use other volunteers' computers." if u["mark"] else
                  "They can use their own PC, their own keys and your trusted computers."))
        elif a.admcmd == "pcs":
            for w in call("GET", "/admin/pcs"):
                print(f"{w['id']:>4}  {w['name']:<24} {w['owner']:<20} {w['state']:<10} "
                      + (w["how"] or (f"you said no (to change it: shanidar admin approve {w['id']})" if w.get("said_no") else "") or f"WAITING for you: shanidar admin approve {w['id']}") + ("  (only its owner's jobs)" if w["only_my_jobs"] else ""))
        elif a.admcmd == "approve":
            w = call("POST", f"/admin/pcs/{a.id}/approve", json={"approved": not a.revoke})
            print(f"{w['name']}: " + ("may now work for other members. Its owner could read what it is asked." if w["approved"]
                                      else "works only for its owner now."))
        elif a.admcmd == "marks":
            from datetime import datetime
            for e in call("GET", "/admin/marks/history"):
                print(f"{datetime.fromtimestamp(e['at']):%Y-%m-%d %H:%M}  {'invites: ' if e['kind'] == 'invites_created' else ''}{e['detail']}")
        elif a.admcmd == "join-code":
            r = call("POST", "/admin/join-codes", json={"uses": a.uses, "pilot": a.pilot, "note": a.note,
                                                       "expires_in_hours": a.hours})
            print(f"join code (shown only now): {r['code']}  - {r['uses']} PC(s)"
                  + (f", pilot '{r['pilot']}'" if r.get("pilot") else "")
                  + f"\nInstall guide for volunteers: {a.url}/install/guide.md")
        else:
            params = {k: v for k, v in {"since": a.since, "pilot": a.pilot,
                                        "include_admin": "true" if a.include_admin else None}.items() if v}
            s = call("GET", "/admin/stats", params=params)
            if a.json:
                _print(s)
            else:
                w, p, ai, v, r = s["window"], s["people"], s["ai"], s["volunteers"], s["reliability"]
                pct = ai["where_percent"]
                fmt = lambda x: "-" if x is None else f"{x}%"  # noqa: E731
                print(f"{'Pilot ' + repr(s['pilot']) if s['pilot'] else 'Everyone'}, {w['since'][:10]} to {w['until'][:10]} "
                      f"({w['days']} days){'' if s['include_admin'] else ', admin accounts left out'}\n"
                      f"  People      {p['accounts']} accounts ({p['new_accounts']} new), {p['active_users']} active\n"
                      f"  AI          {ai['ai_requests']} requests ({ai['chats_answered']} chats answered), "
                      f"{ai['embedding_requests']} embedding requests, {ai['agent_runs']} agent runs "
                      f"({ai['agent_runs_succeeded']} succeeded)\n"
                      f"  Where       own PC {ai['where']['local']} ({fmt(pct['local'])}), community "
                      f"{ai['where']['community']} ({fmt(pct['community'])}), providers {ai['where']['provider']} "
                      f"({fmt(pct['provider'])})\n"
                      f"  Volunteers  {v['pcs']} PCs ({v['pcs_joined']} joined in this window), {v['pcs_online_now']} "
                      f"online now, {v['pcs_with_ai_sandbox']} with the AI sandbox, {v['online_hours']} online-hours\n"
                      f"  Recovery    {r['jobs_moved_after_pc_failure']} of {r['jobs']} jobs moved after a PC failed "
                      f"({r['of_which_succeeded']} then succeeded); {r['jobs_handed_back_by_owner']} handed back by "
                      f"owners ({r['of_which_succeeded_elsewhere']} finished elsewhere)\n"
                      "Counts only: no message text, no names. Definitions: shanidar admin stats --json")
        return

    if a.cmd == "agents" and a.acmd == "sync":
        from pathlib import Path
        from shanidar.cli import history_cmd
        try:
            print(history_cmd.sync_command(http, Path(a.to) if a.to else None, source=a.url))
        except (RuntimeError, httpx.HTTPError, OSError) as e:
            sys.exit(f"sync failed: {e}")
        return

    if a.cmd == "plugins":
        _plugins(a, http, call)
    elif a.cmd == "chat":
        # Every model goes through the OpenAI-compatible gateway: local/…, community/…, or <provider>/…
        body = {"model": a.model or config.DEFAULT_CHAT_MODEL, "stream": True,
                "messages": [{"role": "user", "content": a.prompt}]}
        if a.fallback:
            body.update(fallback=[m.strip() for m in a.fallback.split(",") if m.strip()],
                        fallback_allow_less_private=a.allow_less_private)
        info, usage = None, None
        with http.stream("POST", "/v1/chat/completions", json=body, timeout=None) as r:
            if r.is_redirect:
                sys.exit(account.sent_on(a.url))
            if r.status_code >= 400:
                r.read()
                sys.exit(f"{r.status_code}: {r.json().get('error', {}).get('message', r.text)}")
            route = r.headers.get("X-Shanidar-Route", "")
            if r.headers.get("X-Shanidar-Fallback"):
                print(f"[fallback — skipped {r.headers['X-Shanidar-Fallback']}]", file=sys.stderr)
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("error"):
                    sys.exit(f"\nerror: {chunk['error'].get('message')}")
                piece = (chunk.get("choices") or [{}])[0].get("delta", {}).get("content")
                if piece:
                    print(piece, end="", flush=True)
                info, usage = chunk.get("shanidar", info), chunk.get("usage", usage)
        print()
        where = f"{info['route']}, worker {info['worker_id']}" if info else route
        tokens = f", {usage['completion_tokens']} tokens" if usage else ""
        asked = f"asked {body['model']}, answered by fallback" if r.headers.get("X-Shanidar-Fallback") else body["model"]
        print(f"[{asked} via {where}{tokens}]", file=sys.stderr)
    elif a.cmd == "pull":
        res = call("POST", "/models/pull", json={"model": a.model, "worker_ids": a.worker})
        for p in res["pulls"]:
            print(f"{p['worker']} (worker {p['worker_id']}): {p['status']}" + (f", job {p['job_id']}" if p["job_id"] else ""))
        if a.wait:
            import time
            pending = {p["job_id"]: p["worker"] for p in res["pulls"] if p["job_id"]}
            while pending:
                time.sleep(1)
                for job_id, worker in list(pending.items()):
                    j = call("GET", f"/jobs/{job_id}")
                    pr = j.get("progress") or {}
                    pct = f"{pr['percent']:5.1f}%" if pr.get("percent") is not None else "   …  "
                    size = f" of {pr['total'] / 2**30:.2f} GB" if pr.get("total") else ""
                    plain.progress(f"{worker}: {pct}{size}  {pr.get('status', j['state'])[:40]:<40}")
                    if j["state"] in ("succeeded", "failed", "cancelled"):
                        plain.progress(f"{worker}: {j['state']}" + (f" — {j['error']}" if j.get("error") else "") + " " * 40)
                        print()
                        del pending[job_id]
    elif a.cmd == "pulls":
        for p in call("GET", "/models/pulls"):
            pr = p.get("progress") or {}
            pct = f" {pr['percent']}%" if pr.get("percent") is not None and p["state"] == "leased" else ""
            print(f"job {p['job_id']:>4} {p['state']:<10} {p['model']:<28} on {p['worker']}{pct}"
                  + (f"  ({p['error']})" if p.get("error") else ""))
    elif a.cmd == "fallback":
        if a.fcmd == "list":
            rules = call("GET", "/routing/fallbacks")
            for f in rules:
                line = f"{f['model']} -> {' -> '.join(f['fallback'])}"
                if f["allow_less_private"]:
                    line += "  (may leave your PC / use providers)"
                if f["wait_s"]:
                    line += f"  wait {f['wait_s']}s"
                print(line)
            if not rules:
                print("no fallback rules (requests only use the model you ask for)")
        elif a.fcmd == "set":
            _print(call("PUT", "/routing/fallbacks", json={"model": a.model, "fallback": a.fallback,
                                                           "allow_less_private": a.allow_less_private,
                                                           "wait_s": a.wait}))
        else:
            _print(call("DELETE", f"/routing/fallbacks/{a.model}"))
    elif a.cmd == "sweep":
        def nums(s):
            return [float(x) if "." in x else int(x) for x in s.split(",") if x]
        g = call("POST", "/groups", json={
            "name": a.name, "reduce": "best_max:final_test_acc",
            "base": {"image": "shanidar/py-numpy:1", "cpus": a.cpus, "memory_mb": 512,
                     "command": ["python", "/app/train.py", "--epochs", str(a.epochs),
                                 "--epoch-seconds", str(a.epoch_seconds)]},
            "grid": {"--lr": nums(a.lr), "--hidden": nums(a.hidden)}})
        print(f"group {g['id']} '{a.name}': {g['spec']['pieces']} pieces queued — watch with: shanidar group {g['id']}")
    elif a.cmd == "groups":
        for g in call("GET", "/groups"):
            p = g["progress"]
            print(f"{g['id']:>4} {g['state']:<10} {p['succeeded']}/{p['total']} done, {p['leased']} running, "
                  f"{p['queued']} queued, {p['backups']} backups  {g['name']}")
    elif a.cmd == "group":
        g = call("GET", f"/groups/{a.id}")
        p = g["progress"]
        print(f"group {g['id']} '{g['name']}' {g['state']}: {p['succeeded']}/{p['total']} done, "
              f"{p['leased']} running, {p['queued']} queued, {p['backups']} backups")
        for c in g["children"]:
            res = c["result"] or {}
            acc = f" acc={res['final_test_acc']}" if "final_test_acc" in res else ""
            print(f"  job {c['id']:>4} {c['state']:<10} worker={c['worker_id']} {c['params']}{acc}"
                  + (f"  (backup of {c['speculative_of']})" if c["speculative_of"] else ""))
        if g["result"] and g["result"].get("best"):
            b = g["result"]["best"]
            print(f"best: {b['field']}={b['value']} with {b['params']} (job {b['job_id']}); "
                  f"workers used: {g['result']['workers']}")
    elif a.cmd == "cancel":
        _print(call("POST", f"/jobs/{a.id}/cancel"))
    elif a.cmd == "models":
        for m in call("GET", "/v1/models")["data"]:
            print(m["id"])
    elif a.cmd == "connect":
        import getpass
        key = getpass.getpass(f"{a.provider} API key (input hidden): ").strip()
        _print(call("PUT", f"/connections/{a.provider}", json={"api_key": key, "base_url": a.base_url}))
    elif a.cmd == "connections":
        for c in call("GET", "/connections"):
            print(f"{c['provider']:<12} {c['status']:<11} key {c['key']}  {c['base_url'] or ''}")
    elif a.cmd == "disconnect":
        _print(call("DELETE", f"/connections/{a.provider}"))
    elif a.cmd == "usage":
        for u in call("GET", "/usage"):
            print(f"{u['route']:<10} {u['provider'] or '':<11} {u['model']:<30} "
                  f"in={u['prompt_tokens']} out={u['completion_tokens']} status={u['status']}")
    elif a.cmd == "submit-echo":
        _print(call("POST", "/jobs", json={"type": "echo", "spec": {"message": a.message, "sleep": a.sleep}}))
    elif a.cmd == "submit-train":
        cmd = ["python", "/app/train.py", "--epochs", str(a.epochs), "--epoch-seconds", str(a.epoch_seconds),
               "--lr", str(a.lr)]
        _print(call("POST", "/jobs", json={
            "type": "batch", "classification": "private" if a.private else "public",
            "spec": {"image": "shanidar/py-numpy:1", "command": cmd, "cpus": a.cpus, "memory_mb": 512}}))
    elif a.cmd == "jobs":
        for j in call("GET", "/jobs"):
            print(f"{j['id']:>4}  {j['type']:<5} {j['state']:<10} attempts={j['attempts']} worker={j['worker_id']}")
            if why := WAITS_FOR_A_CARD.get(j.get("waiting_reason")):
                print(f"      {why}")
    elif a.cmd == "job":
        _print(call("GET", f"/jobs/{a.id}"))
    elif a.cmd == "workers":
        for w in call("GET", "/workers"):
            c = w["caps"]
            print(f"{w['id']:>3} {w['name']:<14} {w['state']:<8} trusted={bool(w['trusted'])} busy={w['busy']} "
                  f"rel={w['reliability']:.2f} gpu={c.get('gpu_name')} vram={c.get('vram_gb')} types={c.get('job_types')}")
    elif a.cmd == "balance":
        _print(call("GET", "/ledger"))
    elif a.cmd == "add-user":
        _print(call("POST", "/users", json={"name": a.name}))
    elif a.cmd == "set-password":
        import getpass
        pw = getpass.getpass("New password (8+ characters): ")
        if pw != getpass.getpass("Repeat: "):
            sys.exit("passwords differ")
        _print(call("POST", "/me/password", json={"password": pw}))


if __name__ == "__main__":
    main()
