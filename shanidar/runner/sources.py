"""Models from outside our catalogue: Hugging Face, a direct link, or a file on this PC.

Two steps, so the owner sees what they get before it is downloaded:
  look_up(name)  -> what it is, how big, its licence, whether it fits this PC, and what we can't check
  store.pull(name, lookup_id=...) -> downloads exactly that

What "checked" means here. A matching SHA-256 proves the file is the one its publisher uploaded. It does NOT prove the
publisher is honest, and a hostile GGUF file can attack the program that opens it. So whatever the checksum says, a
model from outside the catalogue only runs inside the OS sandbox (store.is_pinned, engine.Engine._start).
"""
import json
import re
import secrets
import shutil
import socket  # noqa: F401  (the tests reach it here; publicnet.py uses it)
import ssl
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import certifi
import httpcore
import httpx

from shanidar import publicnet
from shanidar.publicnet import is_public  # noqa: F401
from shanidar.runner import catalog, gguf

HF_HOSTS = ("hf.co", "huggingface.co", "www.huggingface.co")
HF_API = "https://huggingface.co/api/models/"
REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}")
REVISION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")
QUANT = re.compile(r"(?:^|[-_.])((?:UD-)?(?:I?Q[1-8](?:_[A-Z0-9]+)*|TQ[1-2]_0|MXFP4(?:_MOE)?|BF16|F16|F32))(?=$|[-_.])", re.I)
SHARD = re.compile(r"-(\d{5})-of-(\d{5})$")
PEEK = 2 << 20                    # enough of the header for the facts we show
LOOKUP_TTL_S = 3600
SPARE_DISK = 2 << 30              # never fill the owner's disk to the brim
GB = 2 ** 30
EMBEDDING_ARCH = {"bert", "nomic-bert", "nomic-bert-moe", "jina-bert-v2", "jina-bert-v3", "modern-bert", "neo-bert",
                  "eurobert", "gemma-embedding", "t5encoder"}
# Best first. The first one that fits this PC wins.
PREFERRED = ("Q4_K_M", "Q4_K_S", "Q4_0", "IQ4_XS", "IQ4_NL", "Q3_K_L", "Q3_K_M", "IQ3_M", "Q3_K_S", "IQ3_XS", "Q2_K")
SMALL = 2 << 30                   # a Q8 version this small costs little and answers better

REFUSED = {
    (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"):
        "is in Python's pickle format, which can run hidden programs the moment it is opened. Shanidar never opens it",
    (".safetensors",):
        "is a safetensors file. That format is safe, but Shanidar's engine (llama.cpp) can't run it",
    (".onnx", ".mlmodel", ".h5", ".tflite", ".zip", ".tar", ".gz", ".7z", ".rar", ".exe"):
        "is not a GGUF model file",
}
GET_GGUF = "Look for a GGUF version of the same model: on Hugging Face, search for its name plus 'GGUF'."


class SourceError(Exception):
    """Told to the person as it is."""


@dataclass(frozen=True)
class Ref:
    kind: str                     # catalogue | huggingface | url | file | ollama
    name: str                     # what the model is called here (for huggingface: without the version until looked up)
    repo: str | None = None
    revision: str = "main"
    pick: str | None = None       # a version ("Q5_K_M") or a file name
    where: str | None = None      # the link or path


# ---------- understanding what the person typed ----------
def _refuse_format(path: str) -> None:
    low = path.lower()
    for endings, why in REFUSED.items():
        if low.endswith(endings):
            raise SourceError(f"{path.rsplit('/', 1)[-1]} {why}. {GET_GGUF}")


def parse(text: str, allow_file: bool = False) -> Ref:
    """No network and no disk access (except: does this local file exist, when allow_file)."""
    t = text.strip().strip('"')
    if not t or len(t) > 1000 or any(ord(c) < 32 for c in t):
        raise SourceError("that is not a model name, a link or a file")
    name = catalog.canonical(t.lower())
    if name in catalog.MODELS:
        return Ref("catalogue", name)
    if allow_file and (Path(t).expanduser().is_file() or re.match(r"([A-Za-z]:[\\/]|[~.]?[\\/])", t)):
        return _file_ref(Path(t).expanduser())
    low = t.lower()
    bare = re.sub(r"^https?://", "", t, flags=re.I)
    if bare.split("/")[0].lower() in HF_HOSTS:
        return _hf_ref(bare.split("/", 1)[1] if "/" in bare else "")
    if low.startswith("http://"):
        raise SourceError("the link must start with https:// (http:// can be changed by anyone along the way)")
    if low.startswith("https://"):
        return _url_ref(t)
    if "://" in t:
        raise SourceError("only https:// links work")
    if low.startswith("ollama:"):
        t = t[7:]
    _refuse_format(t)
    if re.match(r"([A-Za-z]:[\\/]|[~.]?[\\/])", t) or low.endswith(".gguf"):
        raise SourceError("a file on this PC can only be added on that PC itself: shanidar pull <file>.gguf"
                          if not allow_file else f"there is no file {t}")
    return Ref("ollama", t.lower())


def _hf_ref(path: str) -> Ref:
    path = unquote(path.split("?")[0].split("#")[0]).strip("/")
    path, _, pick = path.partition(":")
    parts = path.split("/")
    repo, rest, revision = "/".join(parts[:2]), parts[2:], "main"
    if not REPO.fullmatch(repo) or ".." in path:
        raise SourceError("write a Hugging Face model like this: hf.co/bartowski/SmolLM2-135M-Instruct-GGUF")
    if rest and rest[0] in ("blob", "resolve", "tree", "raw") and len(rest) > 1:
        revision, rest = rest[1], rest[2:]
    if rest:
        pick = "/".join(rest)
    if not REVISION.fullmatch(revision):
        raise SourceError(f"{revision!r} is not a version of that repository")
    if pick:
        _refuse_format(pick)
        if len(pick) > 200:
            raise SourceError("that file name is too long")
    return Ref("huggingface", f"hf.co/{repo}", repo=repo, revision=revision, pick=pick or None)


def _short(stem: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._")[:80]
    if not s:
        raise SourceError("give the file a name with letters or numbers in it")
    return s


def _url_ref(link: str) -> Ref:
    try:
        u = urlsplit(link)
        host = u.hostname
        u.port                    # raises on nonsense
    except ValueError:
        raise SourceError("that link is not valid") from None
    if not host:
        raise SourceError("that link is not valid")
    if u.username or u.password:
        raise SourceError("the link contains a user name or password. Remove it: Shanidar doesn't store sign-in details")
    file = unquote(u.path).rsplit("/", 1)[-1]
    _refuse_format(file)
    if not file.lower().endswith(".gguf"):
        raise SourceError("the link must lead straight to a file ending in .gguf")
    return Ref("url", f"url/{_short(file[:-5])}", where=link)


def _file_ref(p: Path) -> Ref:
    _refuse_format(p.name)
    if not p.is_file():
        raise SourceError(f"there is no file {p}")
    if p.suffix.lower() != ".gguf":
        raise SourceError(f"{p.name} is not a .gguf file. {GET_GGUF}")
    return Ref("file", f"file/{_short(p.stem)}", where=str(p.resolve()))


# ---------- the network ----------
class PrivateAddress(SourceError):
    """The link leads into a private network. Only the PC's owner, typing the link on that PC, may allow it."""


class _PublicOnly(publicnet.PublicOnly):
    refused, private = SourceError, PrivateAddress


def _https_only(request: httpx.Request) -> None:           # runs before every request, redirects included
    if request.url.scheme != "https":
        raise SourceError("the link leads to an address without https, so it isn't followed")


def web_client(allow_private: bool = False) -> httpx.Client:
    """For links people paste. No proxy settings are used: a proxy would do the connecting, unchecked."""
    http = httpx.Client(follow_redirects=True, max_redirects=5, timeout=httpx.Timeout(60, connect=15), trust_env=False,
                        headers={"User-Agent": "shanidar-runner"}, event_hooks={"request": [_https_only]})
    if not allow_private:
        http._transport._pool = httpcore.ConnectionPool(ssl_context=ssl.create_default_context(cafile=certifi.where()),
                                                        network_backend=_PublicOnly())
    return http


def hf_client() -> httpx.Client:
    """For huggingface.co itself: a fixed address, so the PC's normal proxy settings apply."""
    return httpx.Client(follow_redirects=True, max_redirects=5, timeout=httpx.Timeout(60, connect=15),
                        headers={"User-Agent": "shanidar-runner"}, event_hooks={"request": [_https_only]})


def _begin(http: httpx.Client, url: str) -> tuple[bytes, int | None]:
    """The first PEEK bytes and the full size (None if the server doesn't say)."""
    with http.stream("GET", url, headers={"Range": f"bytes=0-{PEEK - 1}"}) as r:
        if r.status_code not in (200, 206):
            raise SourceError(_status(r.status_code))
        m = re.search(r"/(\d+)$", r.headers.get("content-range", ""))
        length = r.headers.get("content-length", "")
        total = int(m[1]) if m else int(length) if r.status_code == 200 and length.isdigit() else None
        data = b""
        for chunk in r.iter_bytes():
            data += chunk
            if len(data) >= PEEK:
                break
        return data[:PEEK], total


def _status(code: int) -> str:
    return {401: "the server says you must sign in for this file, and Shanidar doesn't sign in for you",
            403: "the server refuses to give out this file", 404: "there is no file at that link",
            429: "the server says: too many requests. Try again in a few minutes"}.get(
                code, f"the server answered with error {code}. Try again later")


# ---------- what fits this PC ----------
def memory() -> dict:
    """{"gpu": MB or None, "ram": MB}: what a model could use here."""
    import psutil

    from shanidar.runner import gpu
    return {"gpu": gpu.usable_mb(gpu.detect()), "ram": int(psutil.virtual_memory().total / 2**20)}


def fits(size: int, mem: dict) -> str:
    need = size / 2**20 * 1.1 + 400                # the model itself plus some room for the conversation
    if mem.get("gpu") and need <= mem["gpu"] * 0.95:
        return "gpu"
    return "memory" if need <= mem["ram"] * 0.6 else "no"


def _quant(stem: str) -> str | None:
    found = QUANT.findall(SHARD.sub("", stem))
    return found[-1].upper() if found else None


def _versions(siblings: list[dict]) -> tuple[list[dict], list[dict]]:
    """(model versions, vision parts) in a repository. A version split over several files counts as one."""
    groups, vision = {}, []
    for s in siblings:
        path, lfs = s.get("rfilename") or "", s.get("lfs") or {}
        if not path.lower().endswith(".gguf") or ".." in path or not re.fullmatch(r"[0-9a-f]{64}", lfs.get("sha256") or ""):
            continue
        f = {"path": path, "size": int(lfs["size"]), "sha256": lfs["sha256"]}
        stem = path.rsplit("/", 1)[-1][:-5]
        if "mmproj" in stem.lower():
            vision.append({**f, "role": "mmproj"})
        elif "imatrix" not in stem.lower():
            base = SHARD.sub("", path[:-5])
            groups.setdefault(base, []).append(f)
    out = []
    for base, files in groups.items():
        files.sort(key=lambda f: f["path"])
        m = SHARD.search(files[0]["path"][:-5])
        if m and len(files) != int(m[2]):
            continue                                                  # some parts are missing
        out.append({"quant": _quant(base.rsplit("/", 1)[-1]) or base.rsplit("/", 1)[-1], "files": files,
                    "size": sum(f["size"] for f in files)})
    return out, sorted(vision, key=lambda f: ("f16" not in f["path"].lower(), f["size"]))


def _pick(versions: list[dict], want: str | None, mem: dict) -> tuple[dict, str]:
    if want:
        w = want.lower()
        for v in versions:
            if w in (v["quant"].lower(), v["files"][0]["path"].lower(), v["files"][0]["path"].rsplit("/", 1)[-1].lower()):
                return v, f"the version you asked for ({v['quant']})"
        raise SourceError(f"there is no version {want!r}. There are: {', '.join(sorted({v['quant'] for v in versions}))}")
    where = {"gpu": "it fits this PC's graphics card", "memory": "it fits this PC's memory, but not a graphics card, so it "
             "will be slower"}
    small = [v for v in versions if v["quant"] == "Q8_0" and v["size"] <= SMALL and fits(v["size"], mem) != "no"]
    if small:
        return small[0], f"Q8_0: the model is small, so the better version costs little, and {where[fits(small[0]['size'], mem)]}"
    ranked = sorted((v for v in versions if v["quant"] in PREFERRED), key=lambda v: PREFERRED.index(v["quant"]))
    ranked += sorted((v for v in versions if v["quant"] not in PREFERRED), key=lambda v: v["size"])
    for level in ("gpu", "memory"):
        for v in ranked:
            if fits(v["size"], mem) == level:
                usual = "the usual balance of quality and size" if v["quant"] == "Q4_K_M" else "the best version that fits here"
                return v, f"{v['quant']}: {usual}, and {where[level]}"
    v = min(versions, key=lambda v: v["size"])
    return v, f"{v['quant']}: the smallest version there is"


def _abilities(meta: dict, tag: str | None, has_vision: bool) -> list[str]:
    arch = meta.get("general.architecture") or ""
    if arch in EMBEDDING_ARCH or tag in ("feature-extraction", "sentence-similarity") or f"{arch}.pooling_type" in meta:
        return ["embedding"]
    tpl = meta.get("tokenizer.chat_template")
    tpl = tpl if isinstance(tpl, str) else ""
    return (["completion"] + (["vision"] if has_vision else []) + (["tools"] if re.search(r"\btools\b", tpl) else [])
            + (["thinking"] if "<think>" in tpl or "enable_thinking" in tpl else []))


# ---------- looking up ----------
def look_up(text: str, sha256: str | None = None, allow_file: bool = False, mem: dict | None = None,
            http: httpx.Client | None = None, hf: httpx.Client | None = None, allow_private: bool = False) -> dict:
    """Everything the owner should know before downloading. Kept on this PC for an hour under `lookup_id`."""
    from shanidar.runner import store
    ref = parse(text, allow_file)
    if sha256 is not None:
        sha256 = sha256.strip().lower().removeprefix("sha256:")
        if not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise SourceError("a SHA-256 is 64 characters, 0-9 and a-f")
    mem = mem or memory()
    if ref.kind == "ollama":
        raise SourceError(f"'{ref.name}' is a name from Ollama's library. Shanidar doesn't download from there itself (Ollama's "
                          "terms don't allow other programs to without permission). If Ollama is installed on this PC, use "
                          f"`ollama pull {ref.name}` and Shanidar will use it. Or find the same model on Hugging Face: "
                          "shanidar pull hf.co/<publisher>/<model>-GGUF")
    if ref.kind == "catalogue":
        spec = catalog.MODELS[ref.name]
        size = sum(f["size"] for f in spec["files"])
        out = {"name": ref.name, "source": "catalogue", "will_verify": "pinned", "repo": spec["repo"], "revision": spec["revision"],
               "license": spec["license"], "caps": spec["caps"], "files": spec["files"], "size": size, "choices": [],
               "quant": _quant(spec["files"][0]["path"][:-5]), "why": "from Shanidar's own tested list", "warnings": []}
    elif ref.kind == "huggingface":
        out = _look_up_hf(ref, mem, hf or hf_client())
        if sha256 and sha256 not in [f["sha256"] for f in out["files"]]:
            raise SourceError("the SHA-256 you gave is not the one Hugging Face lists for this file")
    elif ref.kind == "url":
        out = _look_up_url(ref, sha256, http or web_client(allow_private), allow_private)
    else:
        out = _look_up_file(ref, sha256)
    out["will_sandbox"] = out["source"] != "catalogue"
    if out["will_sandbox"] and not out.get("problem"):
        out["problem"] = store.sandbox_problem()
    out["fits"] = fits(out["size"], mem)
    store.HOME.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(store.HOME).free
    out["disk_ok"] = free >= out["size"] + SPARE_DISK
    problem = out.pop("problem", None)
    if not problem and out["fits"] == "no":
        problem = (f"it needs about {out['size'] * 1.1 / GB:.1f} GB of memory, more than this PC can give "
                   f"({mem['ram'] / 1024:.0f} GB in total" + (f", {mem['gpu'] / 1024:.0f} GB on the graphics card" if mem.get("gpu") else "")
                   + "). Choose a smaller version or model")
    if not problem and not out["disk_ok"]:
        problem = (f"it needs {(out['size'] + SPARE_DISK) / GB:.1f} GB of free disk space (2 GB of that is kept free for you), "
                   f"and there is {free / GB:.1f} GB")
    out["problem"] = problem
    out["lookup_id"] = secrets.token_hex(8)
    if not problem:
        d = store.HOME / "lookups"
        d.mkdir(parents=True, exist_ok=True, mode=0o700)
        prune()
        (d / f"{out['lookup_id']}.json").write_text(json.dumps(out), encoding="utf-8")
    return out


def prune() -> None:
    """Delete lookups older than an hour. The worker also calls this every minute."""
    from shanidar.runner import store
    for old in (store.HOME / "lookups").glob("*.json"):
        if time.time() - old.stat().st_mtime > LOOKUP_TTL_S:
            old.unlink(missing_ok=True)


def forget(lookup_id: str | None) -> None:
    from shanidar.runner import store
    if re.fullmatch(r"[0-9a-f]{16}", lookup_id or ""):
        (store.HOME / "lookups" / f"{lookup_id}.json").unlink(missing_ok=True)


def for_the_group(found: dict) -> dict:
    """A lookup as it leaves this PC: without what follows the '?' in a link, which can be a secret key. The PC keeps the full
    link itself until the download is done, for an hour at most."""
    clean = lambda u: u.split("?")[0].split("#")[0]  # noqa: E731
    return {**found, "files": [{k: clean(v) if k == "url" else v for k, v in f.items() if k != "from"} for f in found["files"]]}


def looked_up(lookup_id: str) -> dict:
    from shanidar.runner import store
    p = store.HOME / "lookups" / f"{lookup_id}.json"
    if not re.fullmatch(r"[0-9a-f]{16}", lookup_id or "") or not p.exists() or time.time() - p.stat().st_mtime > LOOKUP_TTL_S:
        raise SourceError("that lookup is no longer known on this PC. Look the model up again")
    return json.loads(p.read_text(encoding="utf-8"))


PUBLISHER_NOTE = ("The file will be checked against Hugging Face's own checksum. That proves it is what the publisher "
                  "uploaded, not that the publisher can be trusted.")


def _look_up_hf(ref: Ref, mem: dict, http: httpx.Client) -> dict:
    try:
        r = http.get(f"{HF_API}{ref.repo}/revision/{ref.revision}", params={"blobs": "true"})
    except httpx.HTTPError as e:
        raise SourceError(f"Hugging Face can't be reached ({type(e).__name__}). Check your internet connection") from e
    if r.status_code in (401, 404):
        raise SourceError(f"there is no public model {ref.repo} on Hugging Face (or it has no version {ref.revision!r}). Check the "
                          "spelling. Private models don't work: Shanidar doesn't sign in to Hugging Face")
    if r.status_code != 200:
        raise SourceError("Hugging Face: " + _status(r.status_code))
    d = r.json()
    repo, commit = d.get("id") or ref.repo, d.get("sha") or ""
    if not REPO.fullmatch(repo) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise SourceError("Hugging Face's answer wasn't understood. Try again later")
    versions, vision = _versions(d.get("siblings") or [])
    if not versions:
        raise SourceError(f"{repo} has no GGUF files, and Shanidar's engine only runs GGUF. {GET_GGUF}")
    v, why = _pick(versions, ref.pick, mem)
    info, card = d.get("gguf") or {}, d.get("cardData") or {}
    meta = {"general.architecture": info.get("architecture"), "tokenizer.chat_template": info.get("chat_template")}
    first = v["files"][0]
    files = [{**f, "role": "model" if f is first else "part"} for f in v["files"]]
    url = lambda f: f"https://huggingface.co/{repo}/resolve/{commit}/{quote(f['path'])}"  # noqa: E731
    problem = None
    if d.get("gated"):
        problem = (f"the publisher asks everyone to accept their terms on Hugging Face first, and Shanidar doesn't sign in for you. "
                   f"Open https://huggingface.co/{repo} , sign in, accept, and download {first['path']} with your browser. "
                   f"Then: shanidar pull <that file> --sha256 {first['sha256']}")
    else:
        try:
            head = gguf.read(_begin(http, url(first))[0], partial=True)
        except gguf.GgufError as e:
            raise SourceError(str(e)) from e
        except httpx.HTTPError as e:
            raise SourceError(f"Hugging Face can't be reached ({type(e).__name__}). Try again") from e
        meta = {**{k: x for k, x in meta.items() if x}, **{k: x for k, x in head.items() if x is not None}}
    arch = meta.get("general.architecture")
    if arch == "clip":
        raise SourceError("that file is only the part that sees images. Choose the model itself")
    if vision and arch not in EMBEDDING_ARCH:
        files.append(vision[0])
    lic = card.get("license_name") or card.get("license")
    lic = ", ".join(lic) if isinstance(lic, list) else lic
    return {"name": f"hf.co/{repo}:{v['quant']}", "source": "huggingface", "will_verify": "publisher", "repo": repo,
            "revision": commit, "license": gguf.plain(str(lic), 120) if lic else None, "quant": v["quant"], "why": why, "problem": problem,
            "caps": _abilities(meta, d.get("pipeline_tag"), any(f["role"] == "mmproj" for f in files)),
            "architecture": gguf.plain(str(arch), 60) if arch else None, "context_length": info.get("context_length") or gguf.count(meta, f"{arch}.context_length") or None,
            "files": [{**f, "url": url(f)} for f in files], "size": sum(f["size"] for f in files),
            "choices": [{"quant": x["quant"], "size": x["size"], "fits": fits(x["size"], mem)}
                        for x in sorted(versions, key=lambda x: x["size"])],
            "warnings": [PUBLISHER_NOTE] + ([] if lic else ["The publisher states no licence, so you may have no right to use it."])}


def _facts(meta: dict) -> dict:
    arch = meta.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise SourceError("that file doesn't say what kind of model it is, so it can't be used")
    if arch == "clip":
        raise SourceError("that file is only the part of a model that sees images, not the model itself")
    lic = meta.get("general.license")
    return {"architecture": gguf.plain(arch, 60), "context_length": gguf.count(meta, f"{arch}.context_length") or None, "choices": [],
            "license": gguf.plain(lic, 120) if isinstance(lic, str) and lic else None, "caps": _abilities(meta, None, False),
            "repo": None, "revision": None}


def _unknown_source(sha256: str | None, what: str) -> list[str]:
    if sha256:
        return [f"The {what} will be checked against the SHA-256 you gave. That is only as good as the place you got it from."]
    return [f"Nobody vouches for this {what}: there is no checksum to compare it with. Shanidar will record its own, which "
            "only shows whether the file changes later."]


def _look_up_url(ref: Ref, sha256: str | None, http: httpx.Client, allow_private: bool = False) -> dict:
    try:
        data, size = _begin(http, ref.where)
        meta = gguf.read(data, partial=True)
    except gguf.GgufError as e:
        raise SourceError(f"{e}. {GET_GGUF}") from e
    except httpx.HTTPError as e:
        raise SourceError(f"the link can't be reached ({type(e).__name__})") from e
    if not size:
        raise SourceError("the server doesn't say how big the file is, so Shanidar can't check that it fits or arrives whole")
    stem = ref.name.removeprefix("url/")
    return {**_facts(meta), "name": ref.name, "source": "url", "will_verify": "yours" if sha256 else "no", "size": size,
            "quant": _quant(stem), "why": "the file at your link", "warnings": _unknown_source(sha256, "file"),
            "files": [{"path": f"{stem}.gguf", "size": size, "sha256": sha256, "role": "model", "url": ref.where}],
            "allow_private": allow_private}


def _look_up_file(ref: Ref, sha256: str | None) -> dict:
    p = Path(ref.where)
    try:
        meta = gguf.read(p)
    except gguf.GgufError as e:
        raise SourceError(f"{e}. {GET_GGUF}") from e
    stem = ref.name.removeprefix("file/")
    return {**_facts(meta), "name": ref.name, "source": "file", "will_verify": "yours" if sha256 else "no", "size": p.stat().st_size,
            "quant": _quant(stem), "why": "the file you chose", "warnings": _unknown_source(sha256, "file"),
            "files": [{"path": f"{stem}.gguf", "size": p.stat().st_size, "sha256": sha256, "role": "model", "from": str(p)}]}
