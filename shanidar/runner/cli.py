"""Local model commands (no coordinator, no API key): pull, run, list, rm, serve.

  shanidar pull gemma3:4b        download a pinned model into ~/.shanidar/models (checked against its sha256)
  shanidar run gemma3:4b         chat with it in the terminal, on this PC only
  shanidar list | shanidar rm gemma3:4b
  shanidar serve [--port 11435]  an OpenAI-compatible API on this PC (http://127.0.0.1:11435/v1)
"""
import json
import re
import sys
import time

import httpx

from shanidar import plain
from shanidar.runner import catalog, engine, msvc, sources, store


def _bar(prefix: str):
    last = [0.0]

    def show(done, total):
        if time.monotonic() - last[0] > 0.5 or done >= total:
            last[0] = time.monotonic()
            pct = 100 * done / total if total else 100
            plain.progress(f"{prefix} {done / 1e9:5.2f} / {total / 1e9:.2f} GB  {pct:5.1f}%")
    return show


def _gb(size: int | None) -> str:
    return "?" if size is None else f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"        # counted as shops and download pages do


VERIFIED = {"pinned": "checked against Shanidar's own list", "publisher": "matches the publisher's checksum",
            "yours": "matches the checksum you gave", "no": "no checksum to compare with"}
WILL_VERIFY = {"publisher": "against the publisher's checksum", "yours": "against the SHA-256 you gave",
               "no": "only its size: nobody published a checksum"}
FITS = {"gpu": "yes, on the graphics card", "memory": "yes, in normal memory (slower)", "no": "no"}


def _ask(question: str, inp=None, out=None) -> bool:
    inp, out = inp or sys.stdin, out or sys.stdout
    if not inp.isatty():
        return False
    out.write(f"{question} [y/N] ")
    out.flush()
    return inp.readline().strip().lower() in ("y", "yes")


def describe(found: dict) -> str:
    lines = [found["name"],
             f"  From:      {'https://huggingface.co/' + found['repo'] if found.get('repo') else found['files'][0].get('url') or found['files'][0].get('from')}",
             f"  Version:   {found['why']}",
             f"  Size:      {_gb(found['size'])}   Fits this PC: {FITS[found['fits']]}",
             f"  Licence:   {found.get('license') or 'not stated'}",
             f"  Can:       {', '.join(found['caps'])}",
             f"  Checked:   {WILL_VERIFY.get(found['will_verify'], '')}",
             "  Runs:      inside the sandbox on this PC. Only for you, unless you share it (shanidar share)"]
    every = found.get("choices", [])
    usual = [c for c in every if c["quant"] in ("Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16", found["quant"])] or every[:8]
    if len(every) > 1:
        lines.append("  Versions:  " + ", ".join(f"{c['quant']} {_gb(c['size'])}" + ("" if c["fits"] != "no" else " (too big)") for c in usual)
                     + (f", and {len(every) - len(usual)} more" if len(every) > len(usual) else "")
                     + f"   (choose one: shanidar pull {found['name'].rsplit(':', 1)[0]}:VERSION)")
    return "\n".join(lines + [f"  Note:      {w}" for w in found["warnings"]])


def pull(model: str, sha256: str | None = None, yes: bool = False, move: bool = False, ask=_ask) -> str:
    """From our catalogue: straight away. From anywhere else: show what it is first, and ask."""
    if why := msvc.problem():
        raise store.StoreError(why)
    found = None
    if catalog.canonical(model.strip().lower()) not in catalog.MODELS:
        try:
            try:
                found = sources.look_up(model, sha256, allow_file=True)
            except sources.PrivateAddress as e:
                if not ask(f"{e}.\nIs this your own network, and do you trust that address?"):
                    raise
                found = sources.look_up(model, sha256, allow_file=True, allow_private=True)
        except sources.SourceError as e:
            raise store.StoreError(str(e)) from e
        print(describe(found))
        if found["problem"]:
            raise store.StoreError(found["problem"])
        if not yes and not ask(f"Download {_gb(found['size'])}?" if found["source"] != "file" else f"Copy {_gb(found['size'])}?"):
            return "Nothing was downloaded." + ("" if sys.stdin.isatty() else " Add --yes to go ahead without being asked.")
    exe = store.server_binary(progress=_bar(f"llama.cpp {catalog.LLAMA_TAG}"))
    print()
    if found and found["source"] == "file":
        m = store.add_file(found["files"][0]["from"], sha256=sha256, progress=_bar(found["name"]), move=move)
    else:
        m = store.pull(model, _bar(found["name"] if found else catalog.canonical(model.strip().lower())), found)
    print()
    return (f"{m['name']} is ready ({_gb(m['size'])}, licence: {m['license'] or 'not stated'}, {VERIFIED[store.view(m)['verified']]}). "
            f"Engine: {exe.parent.name}. Try: shanidar run {m['name']}")


def list_models() -> str:
    rows = [store.view(m) for m in store.list_models()]
    if not rows:
        return ("No models yet. Download one: shanidar pull gemma3:4b   (Shanidar's list: " + ", ".join(sorted(catalog.MODELS))
                + ")\nOr any GGUF model from Hugging Face: shanidar pull hf.co/<publisher>/<model>-GGUF")
    wide = max(20, *(len(m["name"]) for m in rows))
    return "\n".join(f"{m['name']:<{wide}} {_gb(m['size']):>9}  {', '.join(m['caps']):<22} {m['license'] or 'licence not stated'}"
                     + ("" if m["source"] == "catalogue" else f"  [{VERIFIED[m['verified']]}; sandboxed; "
                        f"{'shared with others' if m['shared'] else 'only for you'}]") for m in rows)


def share(model: str, on: bool) -> str:
    m = store.set_shared(model, on)
    if store.is_pinned(m) and on:
        return f"{m['name']} may answer other people's questions."
    return (f"{m['name']} may now answer other people's questions on this PC, inside the sandbox. Take it back: "
            f"shanidar share {m['name']} --off" if on else f"{m['name']} is now only for you.")


def rm(model: str) -> str:
    return f"removed {model}" if store.remove(model) else f"{model} is not downloaded"


def run(model: str, inp=None, out=None, retry_gpu: bool = False) -> None:
    """Interactive chat on this PC. /clear forgets the conversation, /exit quits."""
    inp, out = inp or sys.stdin, out or sys.stdout
    name = store.canonical(model)
    if not store.installed(name):
        out.write(f"{name} is not downloaded yet: shanidar pull {name}\n")
        return
    from shanidar.runner.ossandbox.engine import engine_for
    e = engine_for(name)
    if retry_gpu:
        engine.forget_gpu_failure(name, e.FAILURES)
    out.write(f"loading {name}…\n")
    out.flush()
    e.ensure(name)
    st = e.status()
    if st.get("note"):
        out.write(f"note: {st['note']}\n")
    where = {"cpu": "the CPU", None: "this PC"}.get(st.get("backend"), f"the GPU ({st.get('backend')})")
    out.write(f"{name} on {where}, context {e.ctx} tokens. /clear forgets, /exit quits.\n")
    messages = []
    while True:
        out.write("\n› ")
        out.flush()
        line = inp.readline()
        if not line or line.strip() in ("/exit", "/quit"):
            break
        line = line.strip()
        if not line:
            continue
        if line == "/clear":
            messages = []
            out.write("cleared\n")
            continue
        messages.append({"role": "user", "content": line})
        reply = []
        with e.use(name) as url, httpx.stream("POST", f"{url}/v1/chat/completions", timeout=httpx.Timeout(300, connect=5), headers=engine.auth(url),
                                              json={"model": name, "messages": messages, "stream": True}) as r:
            for raw in r.iter_lines():
                if not raw.startswith("data:") or raw.strip() == "data: [DONE]":
                    continue
                for ch in json.loads(raw[5:]).get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content") or ""
                    reply.append(piece)
                    out.write(piece)
                    out.flush()
        out.write("\n")
        messages.append({"role": "assistant", "content": "".join(reply)})
    e.stop()


def once(model: str | None, question: str | None, retry_gpu: bool = False, web: bool = False) -> None:
    """One question, one answer, and the end: `shanidar run MODEL "a question"`, or with the question from a pipe. Only the answer goes to stdout, so that other programs
    can use it; everything else goes to stderr. Ends with 1 and a sentence if there is no answer."""
    import contextlib

    from shanidar.cli import code, start, web_cmd
    from shanidar.cli.here import waited_for
    from shanidar.runner.ossandbox.engine import engine_for
    notes, person = code.UI(out=sys.stderr), sys.stdin.isatty() and sys.stderr.isatty()
    with contextlib.redirect_stdout(sys.stderr):                     # the bar of a download
        name = start.wanted(notes, model.removeprefix("local/"), person) if model else start.choose_here(notes, False)
    if not name:
        sys.exit(1)
    if "completion" not in store.installed(name)["caps"]:
        sys.exit(f"{name} can't answer questions: it only prepares texts for a search.")
    if question is None:
        question = re.sub(r"\n/(exit|quit)\s*$", "", sys.stdin.read())     # from when each line of a pipe was a message of a conversation
    if not question.strip():
        sys.exit("There was no question.")
    if web and not web_cmd.typed_short(question.strip()):           # a document, maybe: nobody could look at the words first here
        sys.exit(f"With --web, the question must be one line of at most {web_cmd.SHORT} characters. Nothing was searched.")
    e, said, why, text = engine_for(name), False, None, []
    if retry_gpu:
        engine.forget_gpu_failure(name, e.FAILURES)
    try:
        notes.write(f"loading {name}…\n")
        messages, found = [{"role": "user", "content": question}], None
        if web:
            messages, found = _from_the_web(notes, e, name, question)
            sys.stdout.write(web_cmd.alone(found))
        with e.use(name) as url, httpx.stream("POST", f"{url}/v1/chat/completions", timeout=httpx.Timeout(600, connect=5), headers=engine.auth(url),
                                              json={"model": name, "messages": messages, "stream": True}) as r:
            if note := e.status().get("note"):
                notes.write(f"note: {note}\n")
            if r.status_code >= 400:
                r.read()
                sys.exit(f"{name} didn't answer: {_reason(r)}")
            for raw in waited_for(r.iter_lines()):                   # so that Ctrl+C works while it thinks, also on Windows
                if not raw.startswith("data:") or raw.strip() == "data: [DONE]":
                    continue
                chunk = json.loads(raw[5:])
                if chunk.get("error"):
                    sys.exit(f"{name} stopped: {chunk['error'].get('message') if isinstance(chunk['error'], dict) else chunk['error']}")
                for ch in chunk.get("choices") or []:
                    why = ch.get("finish_reason") or why
                    if piece := (ch.get("delta") or {}).get("content"):
                        said = said or bool(piece.strip())
                        text.append(piece)
                        sys.stdout.write(piece)
                        sys.stdout.flush()
        if said:
            sys.stdout.write("\n")
            if found and found.read:
                sys.stdout.write("\n" + web_cmd.list_of("".join(text), found))
            if why == "length":
                notes.write("note: the answer was cut off because it got too long\n")
    except httpx.HTTPError:
        sys.exit(f"{name} stopped in the middle. Try again.")
    except KeyboardInterrupt:
        sys.exit(130)
    finally:
        e.stop()
    if not said:
        sys.exit(f"{name} gave no answer.")


def _from_the_web(notes, e, name: str, question: str):
    """(what the model is asked, what was found). Ends the program if nothing could be searched: then there is no answer that looks like one from the web."""
    from shanidar.cli import code, here, web_cmd
    from shanidar.web import ask
    with e.use(name):                                                # only now is known how much it takes in
        meter = code.Meter("local/")
        meter.ctx = e.ctx or meter.ctx
        try:
            with here.client() as http:
                found = web_cmd.find(notes, [question], lambda m: web_cmd.small(http, f"local/{name}", m, meter, True), meter, False)
        except web_cmd.Without as x:
            sys.exit(str(x).strip())
        except RuntimeError as x:
            sys.exit(f"{name} didn't answer: {x}")
    return ask.answer_prompt([question], found), found


def _reason(r: httpx.Response) -> str:
    try:
        err = r.json().get("error")
        return str(err.get("message") if isinstance(err, dict) else err)[:300]
    except ValueError:
        return f"error {r.status_code}"


def serve(port: int = 11435) -> None:
    import uvicorn
    from shanidar.runner.serve import app
    print(f"Shanidar runner: OpenAI-compatible API at http://127.0.0.1:{port}/v1 (this PC only). Ctrl+C stops.")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", use_colors=False, timeout_graceful_shutdown=3)
