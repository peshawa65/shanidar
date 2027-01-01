"""llama.cpp's Windows builds need three files of Microsoft's C++ runtime. Most PCs have them, because many programs bring them along; a fresh Windows may not.
Without them llama-server ends at once with a number. So we look first, and say it in words. We never download or start Microsoft's installer ourselves."""
import os
import struct
from pathlib import Path

FILES = ("MSVCP140.dll", "VCRUNTIME140.dll", "VCRUNTIME140_1.dll")           # as named in the DLLs of build b12809 (read from the files)
INSTALLER = "https://aka.ms/vs/17/release/vc_redist.x64.exe"
X64 = 0x8664
# what Windows answers when a program can't even begin: a file is missing, is for another kind of processor, or is too old
NO_START = {0xC0000135, 0xC000007B, 0xC0000139}
HOW = f"Get it from Microsoft: {INSTALLER} (open the file you downloaded; it asks for administrator rights). Then try again."


def _windows() -> bool:
    return os.name == "nt"


def _folders() -> list[Path]:
    """Where Windows looks for them: its own folder, then PATH."""
    return [Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32", *(Path(p) for p in os.environ.get("PATH", "").split(os.pathsep) if p)]


def _x64(p: Path) -> bool:
    try:
        with open(p, "rb") as f:
            head = f.read(4096)
        return head[:2] == b"MZ" and struct.unpack_from("<H", head, struct.unpack_from("<I", head, 0x3C)[0] + 4)[0] == X64
    except (OSError, struct.error):
        return False


def missing() -> list[str]:
    """Names of the files that aren't on this PC in the right form. Always empty on other systems."""
    if not _windows():
        return []
    folders = _folders()
    return [n for n in FILES if not any(_x64(d / n) for d in folders)]


def problem() -> str | None:
    """A sentence if models can't run here for this reason."""
    if os.environ.get("SHANIDAR_LLAMA_SERVER"):              # your own build: it may need something else, or nothing
        return None
    return ("Models can't run on this PC yet: a free part of Windows is missing, the Microsoft Visual C++ Redistributable. " + HOW) if missing() else None


def explain(exit_code: int | None) -> str | None:
    """Why a program ended before it began, if it was this kind of reason."""
    if not _windows() or exit_code is None or exit_code & 0xFFFFFFFF not in NO_START:
        return None
    return problem() or ("a file it needs is missing on this PC, too old, or of the wrong kind. Usually the Microsoft Visual C++ Redistributable helps. " + HOW)
