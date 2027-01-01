"""`shanidar worker status|pause|resume|leave`: the PC owner's controls. Everything here is local to the
owner's PC; only `leave` talks to the coordinator (to deregister)."""
import json
import os
import shutil
from pathlib import Path

import httpx

from shanidar.worker import idle, window
from shanidar.worker.agent import HOME, SAID_NO, WAITING, paused_flag
from shanidar.worker.limits import FILE_NAME, load, within_hours


NOT_JOINED = "This PC hasn't joined a group yet: shanidar --url https://... worker join --code ABCD-EFGH-JKMN"


def _settings(home: Path) -> dict:
    p = home / "worker.json"
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except (OSError, ValueError):
        return {}


def agent_args(action: str, home: Path, url: str, code: str | None, account: str | None, name: str | None) -> list[str]:
    """`shanidar worker join|start` in terms of the worker program. The installers' start-worker does the same."""
    joined = _settings(home).get("token")
    if action == "start":
        if not joined:
            raise SystemExit(NOT_JOINED)
        return ["--url", _settings(home)["url"], "--home", str(home), "--auto-pause"]
    if joined:
        raise SystemExit(f"This PC has already joined ({_settings(home).get('url')}). Start it with: {window.start_command()}. To join "
                         f"another group: {window.command('worker leave')}")
    if not code:
        raise SystemExit("A join code is needed: --code ABCD-EFGH-JKMN (ask the person who runs the group)")
    import psutil

    from shanidar.worker.limits import write_default
    write_default(home, psutil.cpu_count(logical=False) or 1, psutil.virtual_memory().total / 2**30)
    return ["--url", url, "--home", str(home), "--join", code, "--register-only", *(["--account", account] if account else []),
            *(["--name", name] if name else [])]


def ai_jobs_line(cfg: dict, docker="probe") -> str:
    """Whether this PC can take AI jobs from other people, and why not if it can't."""
    try:
        from shanidar.runner import msvc, ossandbox, sandbox, store
        from shanidar.worker import probe
        if why := msvc.problem():
            return f"AI jobs from others: no - {why}"
        d = probe.docker_info() if docker == "probe" else docker
        os_sb = ossandbox.status(run_if_stale=False)
        if not os_sb.get("ok") and ossandbox.SYSTEM == "linux":
            os_sb = {**os_sb, "reason": ossandbox.linux_problem() or os_sb.get("reason")}
        state = sandbox.readiness(d, [m["name"] for m in store.list_models() if store.is_shared(m)], bool(cfg.get("trusted")),
                                  os_sandbox=os_sb)
    except Exception as e:  # never let this line break `worker status`
        return f"AI jobs from others: unknown ({e})"
    line = f"AI jobs from others: {'yes' if state['ready'] else 'no'} - {state['reason']}"
    if not os_sb.get("ok") and not cfg.get("trusted") and os.environ.get("SHANIDAR_AI_SANDBOX") != "off":
        line += f"\n  OS sandbox (AI jobs, full GPU): not in use - {os_sb.get('reason') or 'self-test not passed'}"
    from shanidar.runner.ossandbox.engine import metal_missing
    if os_sb.get("ok") and metal_missing():
        line += f"\n  {metal_missing()}"
    return line


def gpu_code_line(cfg: dict, lim, docker="probe") -> str | None:
    """Whether programs from the group may use this PC's graphics card. Only said where they could (user decision 2027-01-01: the owner chooses)."""
    if cfg.get("trusted") or lim.use_gpu is False or cfg.get("use_gpu") is False:
        return None
    try:
        from shanidar.worker import probe
        d = probe.docker_info() if docker == "probe" else docker
    except Exception:
        return None
    if not (d or {}).get("docker_gpu"):
        return None
    if lim.gpu_for_programs:
        return ("Graphics card: programs from the group may use it, because you allowed it. They reach your graphics driver. "
                f"To stop that: {window.command('worker stop-gpu-programs')}")
    return f"Graphics card: for AI questions, not for programs from the group (your own ones neither). To allow them: {window.command('worker allow-gpu-programs')}"


GPU_QUESTION = """May programs that come through the group use this PC's graphics card?
  What it's good for: students and researchers can train their models on it.
  The risk: their program runs in a closed container, but it reaches your graphics driver. A fault in the driver could let it out of the container,
  to your files and programs. Nobody has proven that wall.
AI questions use the card either way. Programs need this yes, also your own if you send them through the group. You can change it at any time."""


def gpu_programs(home: Path, allow: bool, yes: bool = False, ask=input) -> str:
    """`shanidar worker allow-gpu-programs` and `stop-gpu-programs`."""
    from shanidar.worker.limits import change
    if allow and not yes:
        try:
            said = ask(f"{GPU_QUESTION}\nAllow it? [y/N] ")
        except EOFError:
            said = ""
        if said.strip().lower() not in ("y", "yes"):
            return "Nothing was changed."
    try:
        change(home, gpu_for_programs=allow)
    except (OSError, ValueError) as e:
        return f"Nothing was changed: {home / FILE_NAME} can't be read or written ({e}). While that is so, programs from the group can't use the graphics card."
    if not allow:
        return "Programs from the group can't use this PC's graphics card any more. One that runs now saves its work and ends within seconds."
    lim = load(home)[0]
    return "Allowed: programs from the group may use this PC's graphics card." + ("" if lim.use_gpu else " But \"use_gpu\" is false in your limits file, so nobody's work uses it.") \
        + f" To stop that: {window.command('worker stop-gpu-programs')}"


def sharing_now(home: Path, blocked: bool, own_only: bool) -> str:
    """One sentence on this very moment. `blocked`: this PC takes nothing now; `own_only`: only its owner's jobs (the State line says why)."""
    now = window.now(home)
    if now is None:
        return f"Sharing now: no, Shanidar isn't running for this PC. Start it: {window.start_command()}"
    if blocked:
        return "Sharing now: no"
    if not now.get("connected", True):
        return "Sharing now: no, the group can't be reached. It keeps trying"
    doing = "" if now.get("job") is None else f". It is working on job {now['job']}, {'for you' if now.get('for_owner') else 'for someone in the group'}"
    if own_only:
        return "Sharing now: no, it works only for you" + doing
    if now.get("owner"):
        return f"Sharing now: no, because you need this PC ({window.why(now['owner'])}). Your own jobs run" + doing
    if now.get("low_memory"):
        return f"Sharing now: no AI jobs, {now['low_memory']}" + doing
    return "Sharing now: yes" + (doing or ", waiting for work")


def status(home: Path = HOME, docker="probe") -> str:
    cfg = _settings(home)
    lim, problems = load(home)
    lines = []
    if not cfg.get("token"):
        return NOT_JOINED
    lines.append(f"Computer {cfg.get('worker_id')} in the group {cfg.get('url')}" + (f", account {cfg['user']}" if cfg.get("user") else "")
                 + ("  (a trusted PC of the group)" if cfg.get("trusted") else "  (a volunteer's PC)"))
    reasons = []
    if lim.only_my_jobs:
        reasons.append("only for you: other people's jobs never run here (only_my_jobs in limits.json)")
    try:
        told = json.loads((home / "approval.json").read_text(encoding="utf-8"))
        not_agreed = not told["approved"] and not cfg.get("trusted")
        why_not = SAID_NO if told.get("said_no") else WAITING
    except (OSError, ValueError, KeyError, TypeError):
        not_agreed = False
    if not_agreed and not lim.only_my_jobs:
        reasons.append(why_not)
    if paused_flag(home).exists():
        reasons.append(f"paused by you ({window.command('worker resume')} to continue)")
    if not within_hours(lim.hours):
        reasons.append(f"outside your hours {lim.hours}")
    own_only = (lim.only_my_jobs or not_agreed) and len(reasons) == 1
    lines.append(sharing_now(home, bool(reasons) and not own_only, own_only))
    lines.append("State: " + (("yours alone; your own jobs run. " if own_only else "not taking new work: ") + "; ".join(reasons) if reasons
                              else "works for the group while its start-worker window is open"
                              + ("" if lim.share_while_in_use else "; while you use this PC, only your own jobs run")))
    if not lim.only_my_jobs and not not_agreed:
        lines.append(ai_jobs_line(cfg, docker))
    gpu = None if lim.only_my_jobs else gpu_code_line(cfg, lim, docker)
    if gpu:
        lines.append(gpu)
    try:
        low = idle.low_memory(**({"min_ram_mb": lim.min_free_ram_mb} if lim.min_free_ram_mb is not None else {}))
        lines.append(f"Memory: {idle.free_ram_mb()} MB free" + (f" - {low}; other people's AI jobs are not started"
                                                                if low else ""))
    except Exception:
        pass
    shown = {k: v for k, v in lim.__dict__.items() if v is not None}
    lines.append(f"Your limits ({home / FILE_NAME}): " + (json.dumps(shown) if (home / FILE_NAME).exists()
                                                           else "none, so a job may use the whole PC"))
    lines += [f"  ! {p}" for p in problems]
    if (home / "account.key").exists():
        lines.append(f"Your API key: {home / 'account.key'}")
    return "\n".join(lines)


def pause(home: Path = HOME) -> str:
    paused_flag(home).parent.mkdir(parents=True, exist_ok=True)
    paused_flag(home).touch()
    return ("paused: no new work is taken. A running batch job saves a checkpoint and goes back to the queue; "
            "a chat answer in progress finishes.")


def resume(home: Path = HOME) -> str:
    paused_flag(home).unlink(missing_ok=True)
    return "resumed: taking work again" + ("" if window.is_running(home) else f", once it runs. Start it: {window.start_command()}") + ("" if within_hours(load(home)[0].hours) else
                                           " (but it is outside your hours right now)")


def leave(home: Path = HOME, yes: bool = False, force: bool = False, http: httpx.Client | None = None,
          ask=input) -> str:
    """Deregister this PC and delete its local state (settings, job folders, saved key). The account (and
    any credit) stays on the coordinator; the PC can join again later with a new code."""
    cfg = _settings(home)
    if not home.exists():
        return "nothing to do: this PC isn't in a group"
    if not yes:
        answer = ask(f"Remove this PC from {cfg.get('url', 'the coordinator')} and delete {home}? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            return "cancelled"
    paused_flag(home).touch()  # a running worker stops taking work right away
    if cfg.get("token"):
        client = http or httpx.Client(base_url=cfg["url"], timeout=15)
        try:
            r = client.post("/worker/leave", headers={"Authorization": f"Bearer {cfg['token']}"})
            if r.status_code not in (200, 401):   # 401: already removed on the coordinator
                r.raise_for_status()
        except httpx.HTTPError as e:
            if not force:
                return (f"could not reach the coordinator ({e}); nothing was deleted. Try again later, or use "
                        "--force to delete the local files anyway (the coordinator will then see this PC go offline)")
    shutil.rmtree(home, ignore_errors=True)
    left = [str(p) for p in home.rglob("*")] if home.exists() else []
    msg = f"left: this PC is deregistered and {home} was deleted."
    if left:
        msg += f" Some files are in use and were kept ({len(left)}); stop the worker and delete {home} by hand."
    msg += " If the worker program is still running, it stops by itself within a minute."
    try:                    # `leave` only removes the worker's own folder; say what else is taking up space
        from shanidar.runner import store
        big = sum(f.stat().st_size for d in ("models", "llama") for f in (store.HOME / d).rglob("*") if f.is_file())
        if big > 50 * 2**20:
            msg += (f"\nStill on this PC: your AI models ({big / 2**30:.1f} GB in {store.HOME}). Keep them to go on using "
                    "`shanidar run`, or delete that folder.")
    except OSError:
        pass
    return msg
