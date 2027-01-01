"""Back up and restore a coordinator's data folder (`shanidar backup` / `shanidar restore`).

What is in an archive: the database (accounts, jobs, agent history, credit ledger), user files, finished job
results, logs and checkpoints, secret.key (decrypts members' provider keys) and admin.key. Worker homes, process
logs and PID files are not included.

A backup can run while the coordinator works:
  * for a few milliseconds it holds the database's write lock (the server only replaces user files while
    holding it) and, at that one moment, copies the database with SQLite's online backup API and hard-links
    the user files into a private staging folder. A link keeps that exact version even if the server replaces
    or deletes the file a moment later, and reading it never blocks the server (on Windows, reading the
    original would make the server's own os.replace fail);
  * every user file is checked against the sha256 its database row had at that moment;
  * job results are included only for finished jobs, and only for jobs in the snapshot.

Archives contain secrets and are NOT encrypted. The checksums catch damage, not a deliberate forgery: only
restore archives you made yourself.
"""
import hashlib
import json
import os
import re
import secrets
import shutil
import sqlite3
import subprocess
import tempfile
import time
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path

import httpx

from shanidar import config

FORMAT = 1
CREATED_BY = "shanidar backup"
MANIFEST = "manifest.json"
DB = "shanidar.db"
KEYS = ("secret.key", "admin.key")
MANAGED = (DB, DB + "-wal", DB + "-shm", *KEYS, "files", "jobs")  # what a restore moves aside and replaces
DEFAULT_DIR = Path.home() / ".shanidar" / "backups"
TERMINAL = ("succeeded", "failed", "cancelled")
CHUNK = 1 << 20
MAX_MANIFEST = 256 * CHUNK
# The only names an archive may contain. Anything else (.., absolute paths, drive letters) is refused.
ALLOWED = re.compile(r"shanidar\.db|secret\.key|admin\.key|files/[0-9]+/[0-9]+"
                     r"|jobs/[0-9]+/(?:result\.json|log\.txt|checkpoint\.bin)")
ARCHIVE_NAME = re.compile(r"shanidar-backup-[0-9]{8}-[0-9]{6}(?:-[0-9]+)?\.zip")


class BackupError(Exception):
    """Something the person running the command needs to know; nothing was changed unless it says so."""


# ---------- helpers ----------
def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def _link(src: Path, dst: Path) -> bool:
    """Pin the current version of `src` at `dst`. False if `src` is gone."""
    if src.is_symlink():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
    except FileNotFoundError:
        return False
    except OSError:  # a disk without hard links (exFAT): copy instead
        try:
            shutil.copyfile(src, dst)
        except FileNotFoundError:
            return False
    return True


def _private_new_file(path: Path) -> bool:
    """Create an empty file only this user can read, BEFORE any secret goes into it. False if the OS or the
    disk could not restrict it."""
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    if os.name != "nt":
        return (path.stat().st_mode & 0o077) == 0
    # Exactly ONE entry: full control for this user, and protected (P) so nothing is inherited. Set directly, so
    # what Windows adds on its own (OWNER RIGHTS, Administrators on servers, ...) can't stay behind.
    want = owner_only_sddl()
    return bool(want) and set_dacl(path, want) and dacl_sddl(path) == canonical_sddl(want)


def owner_only_sddl() -> str | None:
    """One entry: full control for this user, protected so nothing is inherited (Windows)."""
    sid = current_user_sid()
    return f"D:P(A;;FA;;;{sid})" if sid else None


def canonical_sddl(sddl: str) -> str | None:
    """The SDDL exactly as Windows writes it back. Windows swaps some SIDs for short names (the built-in
    Administrator, S-1-5-21-...-500, becomes "LA"), so compare canonical forms, never our own spelling."""
    import ctypes
    adv = ctypes.WinDLL("advapi32")
    k32 = ctypes.WinDLL("kernel32")
    k32.LocalFree.argtypes = [ctypes.c_void_p]
    sd, text = ctypes.c_void_p(), ctypes.c_wchar_p()
    if not adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(ctypes.c_wchar_p(sddl), 1, ctypes.byref(sd), None):
        return None
    try:
        if not adv.ConvertSecurityDescriptorToStringSecurityDescriptorW(sd, 1, 0x00000004, ctypes.byref(text), None):
            return None
        return text.value
    finally:
        k32.LocalFree(sd)


def current_user_sid() -> str | None:
    """The SID of the user this process runs as (Windows)."""
    import ctypes
    from ctypes import wintypes
    k32, adv = ctypes.WinDLL("kernel32"), ctypes.WinDLL("advapi32")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    adv.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    adv.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                        ctypes.POINTER(wintypes.DWORD)]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    token = wintypes.HANDLE()
    if not adv.OpenProcessToken(k32.GetCurrentProcess(), 0x0008, ctypes.byref(token)):   # TOKEN_QUERY
        return None
    try:
        size = wintypes.DWORD()
        adv.GetTokenInformation(token, 1, None, 0, ctypes.byref(size))                    # TokenUser
        buf = ctypes.create_string_buffer(size.value)
        if not adv.GetTokenInformation(token, 1, buf, size, ctypes.byref(size)):
            return None
        psid = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]
        text = ctypes.c_wchar_p()
        if not adv.ConvertSidToStringSidW(ctypes.c_void_p(psid), ctypes.byref(text)):
            return None
        return text.value
    finally:
        k32.CloseHandle(token)


def set_dacl(path: Path, sddl: str) -> bool:
    import ctypes
    from ctypes import wintypes
    adv = ctypes.WinDLL("advapi32")
    sd = ctypes.c_void_p()
    if not adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(ctypes.c_wchar_p(sddl), 1, ctypes.byref(sd), None):
        return False
    try:
        DACL, PROTECTED_DACL = 0x00000004, 0x80000000
        return bool(adv.SetFileSecurityW(ctypes.c_wchar_p(str(path)), wintypes.DWORD(DACL | PROTECTED_DACL), sd))
    finally:
        k32 = ctypes.WinDLL("kernel32")
        k32.LocalFree.argtypes = [ctypes.c_void_p]
        k32.LocalFree(sd)


def dacl_sddl(path: Path) -> str | None:
    """The file's access list as SDDL (Windows), e.g. "D:P(A;;FA;;;S-1-5-21-...)". Used to check, not to trust."""
    import ctypes
    from ctypes import wintypes
    adv = ctypes.WinDLL("advapi32")
    DACL = 0x00000004
    size = wintypes.DWORD()
    adv.GetFileSecurityW(ctypes.c_wchar_p(str(path)), DACL, None, 0, ctypes.byref(size))
    buf = ctypes.create_string_buffer(size.value)
    if not adv.GetFileSecurityW(ctypes.c_wchar_p(str(path)), DACL, buf, size, ctypes.byref(size)):
        return None
    text = ctypes.c_wchar_p()
    if not adv.ConvertSecurityDescriptorToStringSecurityDescriptorW(buf, 1, DACL, ctypes.byref(text), None):
        return None
    return text.value


def _instance(data: Path) -> str:
    """Tells this coordinator's archives from another's (a hash of its random key reveals nothing)."""
    key = data / KEYS[0]
    return hashlib.sha256(b"shanidar-instance:" + key.read_bytes()).hexdigest()[:16] if key.exists() else "no-key"


def _forget_unkept(out: sqlite3.Connection) -> set[int]:
    """In the copy: chats the server promised not to keep (coordinator/brief.py), if one is being answered at this moment. Returns their jobs, whose files stay
    out as well. After a restore these jobs are over."""
    try:
        ids = {r[0] for r in out.execute("SELECT t.job_id FROM chat_turns t JOIN chats c ON c.id = t.chat_id WHERE c.kind != 'saved'")}
    except sqlite3.OperationalError:                       # a database from before these chats
        return set()
    for i in list(ids):
        ids |= {r[0] for r in out.execute("SELECT id FROM jobs WHERE verifies_job_id = ? OR speculative_of = ?", (i, i))}
    for i in ids:
        out.execute("UPDATE jobs SET spec = '{\"cleared\": true}', error = NULL, finished_at = COALESCE(finished_at, created_at), "
                    f"state = CASE WHEN state IN ({','.join('?' * len(TERMINAL))}) THEN state ELSE 'cancelled' END WHERE id = ?", (*TERMINAL, i))
        out.execute("UPDATE events SET detail = NULL WHERE job_id = ? AND kind != 'submitted'", (i,))
        out.execute("UPDATE leases SET status = 'cancelled' WHERE job_id = ? AND status = 'active'", (i,))
        out.execute("DELETE FROM chat_turns WHERE job_id = ?", (i,))
    out.execute("DELETE FROM chats WHERE kind != 'saved'")
    out.commit()
    return ids


def _snapshot_with_files(data: Path, stage: Path) -> tuple[list[str], set[int]]:
    """Database snapshot and user-file links taken at ONE moment. The server replaces a user file while it
    holds the database's write lock (files.store), so holding that lock ourselves for these few milliseconds
    means no file can change between the two. Writers just wait; nobody's request fails.
    Returns warnings, and the jobs whose files don't belong in a backup."""
    uri = (data / DB).resolve().as_uri()
    # Two connections: SQLite can't back up through the connection that holds a write transaction, so `lock`
    # only holds the lock and `src` reads (in WAL mode it sees the last committed state: the one on disk).
    lock = sqlite3.connect(f"{uri}?mode=rw", uri=True, timeout=30, isolation_level=None)
    src = sqlite3.connect(f"{uri}?mode=ro", uri=True, timeout=30)
    out = sqlite3.connect(stage / DB)
    try:
        lock.execute("BEGIN IMMEDIATE")
        try:
            _link_all_user_files(data, stage)   # hard links: instant, whatever the file sizes
            src.backup(out)                     # online backup API, all pages in one step
        finally:
            lock.execute("ROLLBACK")            # we wrote nothing; this just lets the writers go
        out.execute("PRAGMA journal_mode=DELETE")  # a single self-contained file
        out.execute("PRAGMA secure_delete=ON")
        warnings, unkept = [], _forget_unkept(out)
        try:
            out.execute("VACUUM")                  # the copy has the free space too, and in it what was deleted before secure_delete was on
        except sqlite3.OperationalError as e:      # no room for it: a backup with old traces is better than none
            warnings.append(f"text deleted earlier may still be in this backup's database ({e})")
        if out.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise BackupError("the database failed its integrity check, so no backup was made")
        return warnings, unkept
    finally:
        out.close()
        src.close()
        lock.close()


def _drop_old_stages(data: Path) -> None:
    """A backup that was cut off (power, a closed window) leaves its working copy of everything behind. After a day nobody works on it any more."""
    for p in data.glob(".backup-*"):
        try:
            if re.fullmatch(r"\.backup-[0-9a-f]{12}", p.name) and p.is_dir() and not p.is_symlink() and time.time() - p.stat().st_mtime > 86400:
                shutil.rmtree(p)
        except OSError:
            pass


def _rows(db: Path, sql: str) -> list[tuple]:
    conn = sqlite3.connect(db)
    try:
        return conn.execute(sql).fetchall()
    except sqlite3.OperationalError as e:
        if "no such table" in str(e):  # some tables only appear once their feature is used
            return []
        raise
    finally:
        conn.close()


def _link_all_user_files(data: Path, stage: Path) -> None:
    root = data / "files"
    for p in (root.glob("*/*") if root.exists() else ()):
        name = p.relative_to(data).as_posix()
        if ALLOWED.fullmatch(name) and p.is_file():  # skips half-finished .upload-* files
            _link(p, stage / name)


def _stage(data: Path, stage: Path) -> tuple[list[str], list[str]]:
    """Collect one consistent set of files in `stage`. Returns (names, warnings)."""
    old_text, unkept = _snapshot_with_files(data, stage)
    names, missing = [DB], []
    for fid, uid, sha in _rows(stage / DB, "SELECT id, user_id, sha256 FROM files"):
        name = f"files/{int(uid)}/{int(fid)}"
        if (stage / name).is_file() and _hash(stage / name) == sha:
            names.append(name)
        else:  # lost or damaged on disk before the backup started: say so, don't save a wrong file
            missing.append(name)
    warnings = old_text + [f"{n}: missing or changed on disk, not in the backup" for n in missing]
    for key in KEYS:
        if (data / key).is_file() and _link(data / key, stage / key):
            names.append(key)
    if KEYS[0] not in names and _rows(stage / DB, "SELECT 1 FROM provider_keys LIMIT 1"):
        warnings.append("secret.key is missing: saved provider keys cannot be decrypted after a restore")
    # Only jobs in the snapshot: ids are reused after going back in time, and a new job must never find another
    # job's leftovers. Only finished jobs' results: an unfinished one may be half written.
    for jid, state in _rows(stage / DB, "SELECT id, state FROM jobs"):
        if jid in unkept:
            continue
        for part in ("result.json", "log.txt", "checkpoint.bin"):
            name = f"jobs/{int(jid)}/{part}"
            if part == "result.json" and state not in TERMINAL:
                continue
            if (data / name).is_file() and _link(data / name, stage / name):
                names.append(name)
    return names, warnings


# ---------- backup ----------
def create(data: Path = config.DATA_DIR, to: Path | None = None, keep: int | None = None) -> dict:
    data, to = Path(data).resolve(), Path(to or DEFAULT_DIR).expanduser().resolve()
    if keep is not None and keep < 1:
        raise BackupError("--keep must be at least 1")
    if not (data / DB).is_file():
        raise BackupError(f"no coordinator data in {data} (expected {DB}); use --data DIR if it is elsewhere")
    if to == data or data in to.parents:
        raise BackupError("choose a folder outside the data folder: a backup inside it is lost together with it")
    if to.exists() and not to.is_dir():
        raise BackupError(f"{to} is not a folder")
    to.mkdir(parents=True, exist_ok=True, mode=0o700)

    base, n = f"shanidar-backup-{_stamp()}", 1
    final = to / f"{base}.zip"
    while final.exists():
        n += 1
        final = to / f"{base}-{n}.zip"
    partial = to / f".{final.name}.{secrets.token_hex(4)}.partial"
    _drop_old_stages(data)
    stage = data / f".backup-{secrets.token_hex(6)}"
    try:
        stage.mkdir(mode=0o700)
        names, warnings = _stage(data, stage)
        private = _private_new_file(partial)
        entries = {}
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as z:
            for name in names:
                h, size = hashlib.sha256(), 0
                with open(stage / name, "rb") as src, z.open(name, "w", force_zip64=True) as dst:
                    while chunk := src.read(CHUNK):
                        h.update(chunk)
                        size += len(chunk)
                        dst.write(chunk)
                entries[name] = {"sha256": h.hexdigest(), "size": size}
            z.writestr(MANIFEST, json.dumps({
                "format": FORMAT, "created_by": CREATED_BY, "instance": _instance(data),
                "created_at": datetime.now(timezone.utc).isoformat(timespec="microseconds"),
                "warnings": warnings, "files": entries}, indent=1))
        verify(partial)  # read it all back before calling it a backup
        os.replace(partial, final)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        partial.unlink(missing_ok=True)
    removed = rotate(to, _instance(data), keep, final) if keep else []
    return {"path": final, "files": len(entries), "bytes": final.stat().st_size, "warnings": warnings,
            "private": private, "removed": removed}


def rotate(folder: Path, instance: str, keep: int, newest: Path) -> list[Path]:
    """Delete all but the newest `keep` archives of THIS coordinator. A file only counts if both its name and its
    manifest say this command made it; anything else in the folder is left alone."""
    mine = []
    for p in folder.iterdir():
        if not ARCHIVE_NAME.fullmatch(p.name) or p.is_symlink() or not p.is_file():
            continue
        try:
            with zipfile.ZipFile(p) as z:
                m = _manifest(z)
        except (BackupError, OSError, zipfile.BadZipFile):
            continue
        if m["created_by"] == CREATED_BY and m.get("instance") == instance:
            mine.append((p == newest, str(m.get("created_at", "")), p.name, p))
    removed = []
    for *_, p in sorted(mine, reverse=True)[keep:]:
        try:
            p.unlink()
            removed.append(p)
        except OSError:
            pass  # in use or read-only: try again next time
    return removed


# ---------- reading an archive ----------
def _manifest(z: zipfile.ZipFile) -> dict:
    """The manifest, after checking that the archive contains exactly what it lists and only allowed names."""
    names = [i.filename for i in z.infolist()]
    bad = [n for n in names if n != MANIFEST and not ALLOWED.fullmatch(n)]
    if bad:
        raise BackupError(f"refused: the archive contains a path that doesn't belong in a backup: {bad[0]!r}")
    if len(set(names)) != len(names):
        raise BackupError("refused: the archive contains the same name twice")
    if MANIFEST not in names or z.getinfo(MANIFEST).file_size > MAX_MANIFEST:
        raise BackupError("not a Shanidar backup (no usable manifest)")
    try:
        m = json.loads(z.read(MANIFEST))
        files = {n: (str(e["sha256"]), int(e["size"])) for n, e in m["files"].items()}
        fmt, _ = m["format"], m["created_by"]
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise BackupError("the backup's manifest is damaged") from e
    if fmt != FORMAT:
        raise BackupError(f"this backup uses format {fmt}; this version of Shanidar reads format {FORMAT}")
    if set(files) != set(names) - {MANIFEST}:
        raise BackupError("the backup is incomplete: its contents don't match its manifest")
    if DB not in files:
        raise BackupError("the backup has no database in it")
    return m


def _read(archive: Path, into: Path | None) -> dict:
    """Check every checksum, writing the files under `into` if given (what is checked is what is written)."""
    try:
        with zipfile.ZipFile(archive) as z:
            m = _manifest(z)
            if into is not None:
                need = sum(e["size"] for e in m["files"].values())
                if shutil.disk_usage(into).free < need + 50 * CHUNK:
                    raise BackupError(f"not enough disk space to restore ({need / CHUNK:.0f} MB needed)")
            for name, e in m["files"].items():
                h, size, out = hashlib.sha256(), 0, None
                if into is not None:
                    (into / name).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                    out = os.fdopen(os.open(into / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                                            | getattr(os, "O_BINARY", 0), 0o600), "wb")
                try:
                    with z.open(name) as src:
                        while chunk := src.read(CHUNK):
                            size += len(chunk)
                            if size > e["size"]:
                                break  # bigger than declared: stop before it fills the disk
                            h.update(chunk)
                            if out:
                                out.write(chunk)
                finally:
                    if out:
                        out.close()
                if size != e["size"] or h.hexdigest() != e["sha256"]:
                    raise BackupError(f"the backup is damaged: {name} does not match its checksum")
            return m
    except FileNotFoundError as e:
        raise BackupError(f"no such file: {archive}") from e
    except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError) as e:
        raise BackupError(f"the backup is damaged or is not a backup: {e}") from e


def verify(archive: Path) -> dict:
    return _read(Path(archive), None)


# ---------- restore ----------
def coordinator_running(data: Path) -> bool:
    """Is any process using this data folder's database? Leaving WAL mode needs the database to itself, so
    SQLite refuses while a coordinator has it open, even an idle one. (Success just tidies the old database
    into a single file; the coordinator switches WAL back on when it starts.)"""
    if not (data / DB).exists():
        return False
    conn = None
    try:
        conn = sqlite3.connect(f"{(data / DB).resolve().as_uri()}?mode=rw", uri=True, timeout=1, isolation_level=None)
        return conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0].lower() != "delete"
    except sqlite3.OperationalError:
        return True   # locked (or unreadable): don't touch it
    except sqlite3.DatabaseError:
        # The old database is corrupt, which may be why we are restoring: ask the server itself instead.
        try:
            return httpx.get(f"{config.SHANIDAR_URL}/health", timeout=3).status_code == 200
        except httpx.HTTPError:
            return False
    finally:
        if conn is not None:
            conn.close()


def restore(archive: Path, data: Path = config.DATA_DIR) -> dict:
    """Checks come first; current data is moved aside, never overwritten; a failed swap is undone."""
    archive, data = Path(archive).expanduser().resolve(), Path(data).resolve()
    running = BackupError(f"the coordinator is running on {data}. Stop it first (scripts/stop.ps1), then restore")
    if coordinator_running(data):
        raise running
    new_folder = not data.exists()
    data.mkdir(parents=True, exist_ok=True, mode=0o700)
    stage = data / f".restore-{secrets.token_hex(6)}"
    stage.mkdir(mode=0o700)
    aside, moved, placed = None, [], []
    try:
        m = _read(archive, stage)
        try:
            ok = _rows(stage / DB, "PRAGMA integrity_check")[0][0] == "ok" and _rows(stage / DB, "SELECT 1 FROM users")
        except sqlite3.DatabaseError:
            ok = False
        if not ok:
            raise BackupError("the database inside the backup is not usable")
        if coordinator_running(data):  # started while we were checking
            raise running
        # Everything we manage moves, also what the backup lacks: an old -wal or another key next to the
        # restored database would corrupt it or fail to decrypt it.
        current = [n for n in MANAGED if os.path.lexists(data / n)]
        if current:
            base, n = f"before-restore-{_stamp()}", 1
            aside = data / base
            while aside.exists():
                n += 1
                aside = data / f"{base}-{n}"
            aside.mkdir(mode=0o700)
        try:
            for name in current:
                os.rename(data / name, aside / name)
                moved.append(name)
            for p in list(stage.iterdir()):
                os.rename(p, data / p.name)
                placed.append(p.name)
        except OSError as e:
            for name in placed:
                os.rename(data / name, stage / name)
            for name in moved:
                os.rename(aside / name, data / name)
            if aside:
                aside.rmdir()
            raise BackupError(f"could not swap the files ({e}); your current data is back in place. "
                              "Is something still using it?") from e
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        if new_folder and not placed:
            shutil.rmtree(data, ignore_errors=True)
    return {"data": data, "aside": aside, "files": len(m["files"]), "created_at": m.get("created_at"),
            "warnings": m.get("warnings") or []}


# ---------- what was deleted before secure_delete was on ----------
def erase_leftovers(data: Path = config.DATA_DIR, to: Path | None = None) -> dict:
    """Once, by the host, with the server stopped: rewrite the database without its free space, where text that was deleted earlier can still be read.
    First a backup. VACUUM is one transaction: cut off halfway, SQLite goes back to the old state when the database is next opened."""
    data = Path(data).resolve()
    db = data / DB
    if not db.is_file():
        raise BackupError(f"no coordinator data in {data} (expected {DB}); use --data DIR if it is elsewhere")
    running = BackupError(f"the coordinator is running on {data}. Stop it first (scripts/stop.ps1), then try again")
    if coordinator_running(data):                        # if not, this has also emptied and removed the -wal file
        raise running
    size, temp = db.stat().st_size, Path(tempfile.gettempdir())
    need = {data: 3 * size, temp: 2 * size}              # a working copy for the backup and the journal; SQLite's new copy
    if os.stat(data).st_dev == os.stat(temp).st_dev:
        need = {data: 5 * size}
    for where, much in need.items():
        if (free := shutil.disk_usage(where).free) < much + 200 * CHUNK:
            raise BackupError(f"not enough free space on the disk of {where}: {much / CHUNK + 200:.0f} MB needed, {free / CHUNK:.0f} MB free. Nothing was changed")
    made = create(data, to)
    conn = sqlite3.connect(f"{db.as_uri()}?mode=rw", uri=True, timeout=1, isolation_level=None)
    try:
        conn.execute("PRAGMA secure_delete=ON")
        if conn.execute("PRAGMA locking_mode=EXCLUSIVE").fetchone()[0] != "exclusive" or conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
            raise running
        conn.execute("BEGIN EXCLUSIVE")
        conn.execute("COMMIT")                           # from here on this connection keeps the file to itself: a server that starts now waits
        before = _counts(conn)
        conn.execute("VACUUM")
        if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok" or _counts(conn) != before:
            raise BackupError(f"the database isn't as it was. Don't start the server; bring back the backup: shanidar restore {made['path']}")
    except sqlite3.OperationalError as e:
        raise (running if "locked" in str(e) else BackupError(f"it didn't work ({e}). Nothing was changed")) from None
    finally:
        conn.close()
    return {"before": size, "after": db.stat().st_size, "backup": made}


def _counts(conn) -> dict:
    names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    return {n: conn.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0] for n in names}


def erase_command(data: Path, to: Path | None, yes: bool = False, ask=input) -> str:
    if not yes and ask("This makes a backup, then rewrites the database, so that text deleted earlier is gone from the file. The server must be stopped. Go on? [y/N] "
                       ).strip().lower() not in ("y", "yes"):
        return "Nothing was changed."
    r = erase_leftovers(data, to)
    return (f"Backup written: {r['backup']['path']} (it contains secrets, keep it private)\n"
            f"The database was rewritten: {r['before'] / CHUNK:.1f} MB before, {r['after'] / CHUNK:.1f} MB now. Text deleted earlier is gone from the file.\n"
            "Older backups can still contain it, and traces can remain on the disk itself, above all on an SSD. You can start the server again.")


# ---------- what the CLI prints ----------
def _in_git(path: Path) -> bool:
    return any((p / ".git").exists() for p in (path, *path.parents))


def backup_command(data: Path, to: Path | None, keep: int | None) -> str:
    r = create(data, to, keep)
    lines = [f"Backup written: {r['path']}", f"  {r['files']} files, {r['bytes'] / CHUNK:.1f} MB, checksums verified",
             "", "!! THIS FILE CONTAINS SECRETS and is not encrypted: every account, all files and chats, the admin key,",
             "!! and the key that unlocks members' saved provider keys. Anyone who can read it can use them.",
             "!! Keep it private. Don't email it or put it in a shared folder."]
    if not r["private"]:
        lines.append("!! This disk could not restrict the file to your account: other users of this PC may be able to read it.")
    if _in_git(r["path"].parent):
        lines.append("!! This folder is inside a git repository. Move the file out so it can't be committed.")
    lines += [f"warning: {w}" for w in r["warnings"]]
    if r["removed"]:
        lines.append(f"Removed {len(r['removed'])} older backup(s): " + ", ".join(p.name for p in r["removed"]))
    lines += ["", "Copy it to another disk too: a backup on the same disk is lost with that disk."]
    return "\n".join(lines)


def restore_command(archive: Path, data: Path, yes: bool = False, ask=input) -> str:
    if not yes and any(os.path.lexists(Path(data) / n) for n in MANAGED):
        try:
            answer = ask(f"Replace the current data in {data} with {Path(archive).name}? "
                         "The current data is moved aside, not deleted. [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            return "cancelled; nothing was changed"
    r = restore(archive, data)
    lines = [f"Restored {r['files']} files from the backup of {r['created_at']} into {r['data']}"]
    if r["aside"]:
        lines.append(f"Your previous data was kept in {r['aside']} (it contains secrets too; delete it once you are happy).")
    lines += [f"warning (from the backup): {w}" for w in r["warnings"]]
    lines.append("Start the coordinator again. PCs that joined after this backup must join again, and anything changed or "
                 "revoked since then (passwords, keys, join codes) is back to how it was.")
    return "\n".join(lines)
