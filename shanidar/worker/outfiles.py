"""Files that come out of a stranger's job.

A job's container writes into two folders of this PC. It decides what stands there: also a link to one of the owner's files, a pipe that never ends, or
a file of a terabyte. So nothing in there is opened in the ordinary way. Everything goes through `read`:

  - no link is followed, neither the file itself nor its folder;
  - what counts is the opened file, not what stood there a moment before: the job may still be running and swap it;
  - only an ordinary file with one name, and never more than `limit` bytes.
"""
import json
import os
import shutil
import stat
import time
from pathlib import Path

MAX_CHECKPOINT = 200_000_000
MAX_RESULT = 10_000_000
MAX_DEPTH = 40                           # lists in lists in lists ...
MAX_LOG_LINE, MAX_LOG = 10_000, 5_000_000


class Unsafe(Exception):
    """The job left something there that we don't open. The text is for whoever sent the job: it names no path of this PC."""


class _Changed(Exception):
    """The file was replaced at this very moment. Programs that save by renaming do that all the time, so it is only tried again."""


def _open_posix(folder: Path, name: str) -> int | None:
    base = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        at = os.open(folder, base | os.O_DIRECTORY)
    except OSError:
        raise Unsafe("its folder isn't an ordinary folder any more")
    try:
        try:
            fd = os.open(name, base | os.O_NONBLOCK, dir_fd=at)                 # NONBLOCK: a pipe without a writer would hold us for ever
        except FileNotFoundError:
            return None
        except OSError:                                                         # ELOOP: it is a link
            raise Unsafe(f"{name} isn't an ordinary file")
        try:
            # The name still leads to the file we opened, and it is that file's only name. The second is an extra: a job can't give one of the owner's
            # files a second name in here, because a container only sees its own folders and such a name can't lead out of them. Against another
            # program on this PC that adds and removes such names all the time, the count alone is no protection: it can change while we ask.
            there, opened = os.stat(name, dir_fd=at, follow_symlinks=False), os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode):
                raise Unsafe(f"{name} isn't an ordinary file")
            if (there.st_dev, there.st_ino) != (opened.st_dev, opened.st_ino) or there.st_nlink == 0:      # 0: replaced while we asked
                raise _Changed
            if there.st_nlink != 1:
                raise Unsafe(f"{name} isn't an ordinary file")
        except FileNotFoundError:
            os.close(fd)
            raise _Changed
        except BaseException:
            os.close(fd)
            raise
        return fd
    finally:
        os.close(at)


def _open_windows(folder: Path, name: str) -> int | None:
    import ctypes
    import msvcrt
    from ctypes import wintypes as w
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = w.HANDLE
    k.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, ctypes.c_void_p, w.DWORD, w.DWORD, w.HANDLE]
    k.CloseHandle.argtypes = [w.HANDLE]
    k.GetFileType.argtypes = [w.HANDLE]
    k.GetFinalPathNameByHandleW.argtypes = [w.HANDLE, w.LPWSTR, w.DWORD, w.DWORD]

    class Info(ctypes.Structure):
        _fields_ = [("attributes", w.DWORD), ("t1", w.FILETIME), ("t2", w.FILETIME), ("t3", w.FILETIME), ("volume", w.DWORD), ("size_hi", w.DWORD),
                    ("size_lo", w.DWORD), ("links", w.DWORD), ("id_hi", w.DWORD), ("id_lo", w.DWORD)]
    k.GetFileInformationByHandle.argtypes = [w.HANDLE, ctypes.POINTER(Info)]

    def opened(path: Path):                                                     # the thing itself, never what a link leads to
        h = k.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x00200000 | 0x02000000, None)      # OPEN_REPARSE_POINT, BACKUP_SEMANTICS (for folders)
        if h == w.HANDLE(-1).value:
            if ctypes.get_last_error() in (2, 3):
                return None
            raise Unsafe(f"{name} can't be opened")
        info = Info()
        ok = k.GetFileInformationByHandle(h, ctypes.byref(info)) and k.GetFileType(h) == 1
        if not ok or info.attributes & 0x400:                                   # REPARSE_POINT: a link, a junction, or a special file of Linux
            k.CloseHandle(h)
            raise Unsafe(f"{name} isn't an ordinary file")
        return h, info

    def real(h) -> str:
        buf = ctypes.create_unicode_buffer(32768)
        k.GetFinalPathNameByHandleW(h, buf, len(buf), 0)
        return os.path.normcase(buf.value)
    top = opened(folder)
    if top is None:
        return None
    try:
        got = opened(folder / name)
        if got is None:
            return None
        h, info = got
        inside = os.path.dirname(real(h)) == real(top[0])                         # Windows says where the opened file is now
        if info.links == 0 or (info.links == 1 and not inside):                  # just replaced, or the name left is not the one in here
            k.CloseHandle(h)
            raise _Changed
        if info.attributes & 0x10 or info.links != 1:                           # a folder; a second name
            k.CloseHandle(h)
            raise Unsafe(f"{name} isn't an ordinary file")
        return msvcrt.open_osfhandle(h, os.O_RDONLY | os.O_BINARY)
    finally:
        k.CloseHandle(top[0])


def read(folder: Path, name: str, limit: int, newer_than: float = -1) -> tuple[bytes, float] | None:
    """(content, time of the last change). None: it isn't there, or hasn't changed since `newer_than`."""
    for _ in range(20):
        try:
            fd = (_open_windows if os.name == "nt" else _open_posix)(folder, name)
            break
        except _Changed:
            time.sleep(0.005)
    else:
        raise Unsafe(f"{name} is replaced again and again, so it can't be read")
    if fd is None:
        return None
    with os.fdopen(fd, "rb", buffering=0) as f:
        st = os.fstat(f.fileno())
        if st.st_mtime <= newer_than:
            return None
        if st.st_size > limit:
            raise Unsafe(f"{name} is bigger than {limit // 1_000_000} MB")
        out = bytearray()
        while chunk := f.read(min(1 << 20, limit + 1 - len(out))):              # it may be growing while we read
            out += chunk
            if len(out) > limit:
                raise Unsafe(f"{name} is bigger than {limit // 1_000_000} MB")
    return bytes(out), st.st_mtime


def fresh_folder(folder: Path) -> None:
    """An empty folder of our own, whatever an earlier run of the same job left there."""
    if folder.is_symlink() or os.path.isjunction(folder):
        raise Unsafe("its folder isn't an ordinary folder")
    if os.path.lexists(folder):
        shutil.rmtree(folder)                                                   # removes links in it, never what they lead to
    folder.mkdir(parents=True)                                                  # fails if something is there again


def write_new(folder: Path, name: str, data: bytes) -> None:
    if os.path.lexists(folder / name):                                          # Windows creates a file through a link that leads nowhere, also with O_EXCL
        raise FileExistsError(name)
    fd = os.open(folder / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0), 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(data)


def too_deep(text: str, limit: int = MAX_DEPTH) -> bool:
    """Before parsing: a parser goes down one level for every bracket."""
    depth, in_string, escaped = 0, False, False
    for c in text:
        if in_string:
            escaped, in_string = (c == "\\" and not escaped), not (c == '"' and not escaped)
        elif c == '"':
            in_string = True
        elif c in "[{":
            depth += 1
            if depth > limit:
                return True
        elif c in "]}":
            depth -= 1
    return False


def result(folder: Path) -> dict | None:
    """/out/result.json, or None if the job wrote none."""
    got = read(folder, "result.json", MAX_RESULT)
    if got is None:
        return None
    try:
        text = got[0].decode("utf-8")
        if too_deep(text):
            raise Unsafe("result.json is nested too deeply")
        value = json.loads(text)
    except (ValueError, RecursionError):
        raise Unsafe("result.json isn't valid JSON (UTF-8)")
    if not isinstance(value, dict):
        raise Unsafe("result.json must be an object: {...}")
    return value


def log_lines(stream, tell) -> None:
    """The job's output as lines, a very long one in pieces, and not without end."""
    total = 0
    while line := stream.readline(MAX_LOG_LINE):
        total += len(line)
        if total <= MAX_LOG:
            tell(line.rstrip("\r\n"))
        elif total - len(line) <= MAX_LOG:
            tell(f"(the job prints more than {MAX_LOG // 1_000_000} MB: the rest isn't kept)")      # still read, or the job would stop at a full pipe
