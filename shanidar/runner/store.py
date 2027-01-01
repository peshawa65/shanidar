"""Downloads (resumable, checked against the pinned sha256), the llama-server builds and the local model store.

  ~/.shanidar/llama/<tag>-<backend>/   unpacked llama-server build
  ~/.shanidar/models/<name>/           model files + model.json (what was downloaded, from where, its sha256)
"""
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import time
import zipfile
from pathlib import Path

import httpx

from shanidar.runner import catalog, msvc

HOME = Path(os.environ.get("SHANIDAR_RUNNER_HOME", Path.home() / ".shanidar"))
CHUNK = 1 << 20


class StoreError(Exception):
    pass


def models_dir() -> Path:
    return HOME / "models"


def safe_name(model: str) -> str:
    """'qwen2.5-coder:7b' -> 'qwen2.5-coder_7b' (':' isn't allowed in Windows file names)."""
    out = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in model)
    if not out.strip("._") or out in (".", ".."):
        raise StoreError(f"bad model name {model!r}")
    return out


# ---------- downloading ----------
def fetch(url: str, dest: Path, size: int, sha256: str | None, progress=None, client: httpx.Client | None = None) -> Path:
    """Download to `dest`, resuming a partial `.part` file, and accept it only if size and sha256 match. Without a
    sha256 (nobody published one) only the size can be checked, and an old partial file is never continued."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == size and _sha(dest) == sha256:
        return dest
    part = dest.with_name(dest.name + ".part")
    if sha256 is None:
        part.unlink(missing_ok=True)
    http = client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60, connect=15),
                                  headers={"User-Agent": "shanidar-runner"})
    for attempt in range(5):
        have, too_big = part.stat().st_size if part.exists() else 0, False
        if have > size:
            part.unlink()
            have = 0
        if have == size:
            break
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with http.stream("GET", url, headers=headers) as r:
                if r.status_code == 416:      # nothing left to send
                    break
                if r.status_code == 429 or r.status_code >= 500:   # the server is busy or broken right now: try again
                    raise httpx.HTTPStatusError(f"HTTP {r.status_code} for {_shown(url)}", request=r.request, response=r)
                if r.status_code not in (200, 206):
                    raise StoreError(f"download failed: HTTP {r.status_code} for {_shown(url)}")
                if r.status_code == 200 and have:  # the server ignored the range: start again
                    have = 0
                with open(part, "ab" if have else "wb") as f:
                    for chunk in r.iter_bytes(CHUNK):
                        have += len(chunk)
                        if have > size:       # the size the owner agreed to is a promise
                            too_big = True
                            break
                        f.write(chunk)
                        if progress:
                            progress(have, size)
            if too_big:
                part.unlink(missing_ok=True)
                raise StoreError(f"{dest.name}: the server sent more than the {size / 2**20:.0f} MB it announced, so the download "
                                 "was stopped and deleted")
            if have >= size:
                break
        except (httpx.HTTPError, OSError) as e:
            if attempt == 4:
                raise StoreError(f"download failed after 5 tries: {e}") from e
            time.sleep(2 * (attempt + 1))
    got = _sha(part)
    if part.stat().st_size != size or (sha256 is not None and got != sha256):
        part.unlink(missing_ok=True)
        raise StoreError(f"{dest.name}: the download does not match its pinned checksum (got {got[:12]}...), "
                         "so it was deleted. Try again; if it keeps failing the file upstream has changed.")
    os.replace(part, dest)
    return dest


def _shown(url: str) -> str:
    """A link as it may appear in messages: what follows the '?' can be a secret key (signed links)."""
    return url.split("?")[0].split("#")[0]


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _inside(root: Path, name: str) -> Path:
    t = (root / name).resolve()
    if t != root.resolve() and root.resolve() not in t.parents:
        raise StoreError(f"refused: the archive tries to write outside its folder ({name!r})")
    return t


def extract(archive: Path, into: Path) -> None:
    """Unpack zip/tar.gz, refusing paths outside `into`, and links of any kind."""
    into.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for i in z.infolist():
                t = _inside(into, i.filename)
                if (i.external_attr >> 16) & 0o170000 == 0o120000:
                    raise StoreError(f"refused: the archive contains a link ({i.filename!r})")
                if i.is_dir():
                    t.mkdir(parents=True, exist_ok=True)
                    continue
                t.parent.mkdir(parents=True, exist_ok=True)
                with z.open(i) as src, open(t, "wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
        return
    with tarfile.open(archive) as tf:
        for m in tf.getmembers():
            _inside(into, m.name)
            if m.issym() or m.islnk():
                # upstream Linux/macOS builds link libfoo.so -> libfoo.so.1: allow only links that stay inside
                _inside(into, str(Path(m.name).parent / m.linkname))
            elif not (m.isfile() or m.isdir()):
                raise StoreError(f"refused: unexpected entry in the archive ({m.name!r})")
        tf.extractall(into, filter="data")  # Python's own safety filter as well


# ---------- llama-server ----------
def host_key() -> str:
    s = platform.system().lower()
    if s == "darwin":
        return "darwin-arm64" if platform.machine().lower() in ("arm64", "aarch64") else "darwin-x64"
    return s


def nvidia_driver() -> str | None:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def has_cuda() -> bool:
    """Is a CUDA build already on this PC, of this or an earlier version? Then it stays with CUDA, also after an update."""
    return any((HOME / "llama").glob("*-cuda/.complete"))


def cuda_works(host: str | None = None, driver: str | None = "probe") -> bool:
    """Is NVIDIA's driver new enough for our CUDA builds? (CUDA 12.4 needs 551+ on Windows, 12.8 needs 570+ on Linux.) Not asked
    if SHANIDAR_LLAMA_BACKEND decides."""
    host = host or host_key()
    if host not in ("windows", "linux") or os.environ.get("SHANIDAR_LLAMA_BACKEND"):
        return False
    drv = nvidia_driver() if driver == "probe" else driver
    try:
        return bool(drv) and int(drv.split(".")[0]) >= (551 if host == "windows" else 570)
    except ValueError:
        return False


def pick_backend(host: str | None = None, driver: str | None = "probe", vendor: str | None = "probe") -> str:
    """The llama.cpp build for this PC's GPU:
      NVIDIA, AMD or Intel -> Vulkan: one small build (39 MB) works on all three. On NVIDIA it answers about 10% slower than
        CUDA (measured 2026-12-22, docs/runner.md), which is a download of about 760 MB
      NVIDIA where a CUDA build is already on this PC -> CUDA, if the driver is new enough for it
      Apple Silicon -> Metal (unified memory)
      no usable GPU -> CPU
    SHANIDAR_LLAMA_BACKEND forces one (e.g. "cpu", "vulkan"), if this OS has a pinned build for it."""
    host = host or host_key()
    forced = os.environ.get("SHANIDAR_LLAMA_BACKEND")
    if forced:
        if (host, forced) not in catalog.LLAMA_BUILDS:
            raise StoreError(f"SHANIDAR_LLAMA_BACKEND={forced} has no build for {host}")
        return forced
    if host == "darwin-arm64":
        return "metal"
    if host in ("windows", "linux"):
        drv = nvidia_driver() if driver == "probe" else driver
        if has_cuda() and cuda_works(host, drv):
            return "cuda"
        if vendor == "probe":
            from shanidar.runner import gpu
            vendor = gpu.detect()["vendor"]
        if drv or vendor in ("nvidia", "amd", "intel"):
            return "vulkan"
    return "cpu"


def server_installed(backend: str) -> bool:
    """Is this pinned build already unpacked here? (server_binary would download it.)"""
    return (HOME / "llama" / f"{catalog.LLAMA_TAG}-{backend}" / ".complete").exists()


def server_binary(backend: str | None = None, progress=None) -> Path:
    """The pinned llama-server for this PC, downloaded and unpacked on first use."""
    host = host_key()
    backend = backend or pick_backend(host)
    builds = catalog.LLAMA_BUILDS.get((host, backend))
    if not builds and backend == "cpu" and (host, "metal") in catalog.LLAMA_BUILDS:
        # Apple Silicon has one build, Metal, and it runs on the CPU too (-ngl 0). Without this the CPU
        # fallback after a Metal failure would crash instead of running slower.
        backend, builds = "metal", catalog.LLAMA_BUILDS[(host, "metal")]
    if not builds:
        raise StoreError(f"no llama.cpp build for {host}/{backend}")
    root = HOME / "llama" / f"{catalog.LLAMA_TAG}-{backend}"
    exe = "llama-server.exe" if host == "windows" else "llama-server"
    found = next(iter(root.rglob(exe)), None) if root.exists() else None
    if found and (root / ".complete").exists():
        return found
    if host == "windows" and (why := msvc.problem()):        # said before hundreds of megabytes are downloaded
        raise StoreError(why)
    dl = HOME / "llama" / "downloads"
    for name, size, sha in builds:
        a = fetch(catalog.LLAMA_URL + name, dl / name, size, sha, progress)
        extract(a, root)
    found = next(iter(root.rglob(exe)), None)
    if not found:
        raise StoreError(f"{exe} not found in the downloaded build")
    if host != "windows":
        found.chmod(0o755)
    if host == "windows" and backend == "cuda":  # the CUDA runtime DLLs must sit next to the server
        for dll in root.rglob("*.dll"):
            if dll.parent != found.parent and not (found.parent / dll.name).exists():
                shutil.copy2(dll, found.parent / dll.name)
    (root / ".complete").write_text(catalog.LLAMA_TAG)
    for name, *_ in builds:  # keep the unpacked build, not the archives
        (dl / name).unlink(missing_ok=True)
    return found


# ---------- models ----------
def is_pinned(meta: dict | None) -> bool:
    """Is this exactly a model from our own catalogue? Everything else runs only inside the OS sandbox."""
    spec = catalog.MODELS.get((meta or {}).get("name"))
    return bool(spec) and {f["sha256"] for f in meta["files"]} == {f["sha256"] for f in spec["files"]}


def canonical(model: str) -> str:
    """The name a model has here: upper and lower case don't matter, nor the version if only one is on this PC
    ('hf.co/org/repo' -> 'hf.co/org/repo:Q4_K_M')."""
    name = catalog.canonical(model)
    if name in catalog.MODELS or "/" not in name or not models_dir().exists():
        return name
    low = re.sub(r"^(https://)?(www\.)?huggingface\.co/", "hf.co/", name.lower())
    here = [m for d in models_dir().iterdir() if (m := _read_meta(d))]
    same = [m["name"] for m in here if m["name"].lower() == low]
    if not same and ":" not in low:
        same = [m["name"] for m in here if m["name"].lower().startswith(low + ":")]
    return same[0] if len(same) == 1 else name


def _read_meta(d: Path) -> dict | None:
    try:
        m = json.loads((d / "model.json").read_text(encoding="utf-8"))
        return m if isinstance(m.get("name"), str) and isinstance(m.get("files"), list) else None
    except (OSError, ValueError, AttributeError):
        return None


def model_path(model: str) -> Path:
    name = canonical(model)
    if "/" in name:              # names from outside: shortened, and kept apart by a hash of the full name
        return models_dir() / f"{safe_name(name)[:60]}-{hashlib.sha256(name.lower().encode()).hexdigest()[:8]}"
    return models_dir() / safe_name(name)


def installed(model: str) -> dict | None:
    if not model:
        return None
    meta = model_path(model) / "model.json"
    if not meta.exists():
        return None
    try:
        m = json.loads(meta.read_text(encoding="utf-8"))
    except ValueError:
        return None
    if not all((model_path(model) / f["path"]).exists() for f in m["files"]):
        return None
    return m


def list_models() -> list[dict]:
    out = []
    if models_dir().exists():
        for d in sorted(models_dir().iterdir()):
            meta = d / "model.json"
            if meta.exists():
                try:
                    m = json.loads(meta.read_text(encoding="utf-8"))
                except ValueError:
                    continue
                if installed(m["name"]):
                    out.append(m)
    return out


def pull(model: str, progress=None, lookup: dict | None = None) -> dict:
    """Download a model. One from our catalogue needs nothing else. Any other needs `lookup` (from sources.look_up), so
    what arrives is exactly what its owner was shown."""
    if lookup is None:
        name = catalog.canonical(model)
        spec = catalog.MODELS.get(name)
        if spec is None:
            raise StoreError(f"'{model}' is not in Shanidar's model catalogue ({', '.join(sorted(catalog.MODELS))}). Look it up first")
        files = [{**f, "url": catalog.url(spec, f)} for f in spec["files"]]
        lookup = {"name": name, "source": "catalogue", "will_verify": "pinned", "files": files,
                  **{k: spec[k] for k in ("repo", "revision", "caps", "license")}}
    elif lookup["source"] == "catalogue":
        return pull(lookup["name"], progress)
    return _add(lookup, progress)


def add_file(path, name: str | None = None, sha256: str | None = None, progress=None, move: bool = False) -> dict:
    """Add a .gguf file from this PC (the desktop app and `shanidar pull FILE`). There is deliberately no web address that
    takes a path. Raises sources.SourceError with the text to show if the file can't be used."""
    from shanidar.runner import sources
    found = sources.look_up(str(path), sha256, allow_file=True)
    if found["source"] != "file":
        raise sources.SourceError(f"there is no file {path}")
    if found["problem"]:
        raise sources.SourceError(found["problem"])
    if name:
        found["name"] = f"file/{sources._short(name)}"
    return _add(found, progress, move)


def _copy(src: Path, dest: Path, size: int, progress) -> None:
    done = 0
    with open(src, "rb") as a, open(dest, "wb") as b:
        while chunk := a.read(CHUNK):
            b.write(chunk)
            done += len(chunk)
            if progress:
                progress(min(done, size), size)


def _add(found: dict, progress=None, move: bool = False) -> dict:
    """Bring in the files of a lookup, check them, and only then write model.json, which is what makes a model exist."""
    from shanidar.runner import gguf, sources
    d = model_path(found["name"])
    old = _read_meta(d) if d.exists() else None
    if old and old["name"].lower() == found["name"].lower() and [f["sha256"] for f in old["files"]] == [f["sha256"] for f in found["files"]] \
            and installed(found["name"]):
        return old
    total, before = sum(f["size"] for f in found["files"]), 0
    if shutil.disk_usage(HOME).free < total + sources.SPARE_DISK - (sum(p.stat().st_size for p in d.glob("*.part")) if d.exists() else 0):
        raise StoreError(f"not enough disk space: this needs {(total + sources.SPARE_DISK) / 2**30:.1f} GB free, 2 GB of it as a reserve")
    fresh = not d.exists()
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.json").unlink(missing_ok=True)
    web, files = None, []
    try:
        for f in found["files"]:
            dest = d / safe_name(f["path"].rsplit("/", 1)[-1])
            show = (lambda got, size, base=before: progress(base + got, total)) if progress else None
            if f.get("from"):
                _copy(Path(f["from"]), dest, f["size"], show)
            else:
                if web is None and found["source"] != "catalogue":
                    web = sources.web_client(found.get("allow_private", False)) if found["source"] == "url" else sources.hf_client()
                fetch(f["url"], dest, f["size"], f["sha256"], show, web)
            got = _sha(dest)                         # of the copy that will really run, not of the original
            if f["sha256"] and got != f["sha256"]:
                raise StoreError(f"{dest.name} does not match the SHA-256 it should have, so it was deleted")
            if f["role"] != "part":
                gguf.read(dest, want=("general.architecture",))
            files.append({"path": dest.name, "size": dest.stat().st_size, "sha256": got, "role": f["role"]})
            before += f["size"]
    except gguf.GgufError as e:
        shutil.rmtree(d, ignore_errors=True)
        raise StoreError(f"{e}. It was deleted") from e
    except (StoreError, sources.SourceError, OSError):
        if fresh and not any(d.glob("*.part")):      # keep a half-finished download so it can continue
            shutil.rmtree(d, ignore_errors=True)
        raise
    link = found["files"][0].get("url") if found["source"] == "url" else None
    meta = {"name": found["name"], "source": found["source"], "verified": found["will_verify"], "repo": found.get("repo"),
            "revision": found.get("revision"), "caps": found["caps"], "license": found.get("license"), "quant": found.get("quant"),
            "architecture": found.get("architecture"), "files": files, "size": total, "shared": found["source"] == "catalogue",
            **({"link": link.split("?")[0]} if link else {}), "pulled_at": time.time()}
    (d / "model.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    sources.forget(found.get("lookup_id"))             # it may hold a link with a secret key in it: not needed any more
    if move:
        for f in found["files"]:
            if f.get("from"):
                Path(f["from"]).unlink(missing_ok=True)
    return meta


def is_shared(meta: dict) -> bool:
    """May this model answer OTHER people's questions? Our own catalogue: yes. Any other: only if this PC's owner said so."""
    return bool(meta.get("shared", is_pinned(meta)))


def set_shared(model: str, on: bool) -> dict:
    meta = installed(model)
    if not meta:
        raise StoreError(f"{model} is not on this PC")
    meta["shared"] = bool(on)
    (model_path(model) / "model.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def view(meta: dict) -> dict:
    """What the API and the CLI show about a model that is here. Facts only: `verified` was written after the check
    passed, and `sandboxed` is the same rule the engine enforces."""
    pinned = is_pinned(meta)
    return {"name": meta["name"], "size": meta.get("size"), "source": meta.get("source") or "catalogue",
            "verified": "pinned" if pinned else meta.get("verified") or "no", "license": meta.get("license"),
            "quant": meta.get("quant"), "caps": meta["caps"], "sandboxed": not pinned, "shared": is_shared(meta)}


def sandbox_problem() -> str | None:
    """Why models from outside the catalogue can't run on this PC, or None if they can."""
    from shanidar.runner import ossandbox
    st = ossandbox.status()
    if st.get("ok"):
        return None
    return (f"models from outside Shanidar's own list only run inside your system's sandbox, and that can't be used on this PC: "
            f"{st.get('reason') or 'its test failed'}. What still works here: the models on Shanidar's list "
            f"({', '.join(sorted(catalog.MODELS))})")


def remove(model: str) -> bool:
    d = model_path(model)
    if not d.exists():
        return False
    shutil.rmtree(d)
    return True
