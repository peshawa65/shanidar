"""Owner-first detection. Runs entirely on the contributor's PC; only the resulting yes/no "paused"
flag is ever sent to the coordinator — never what the owner is doing.

Signals (opt-in with --auto-pause):
  * keyboard/mouse used within the last N seconds
      Windows: GetLastInputInfo · macOS: IOKit HIDIdleTime · Linux desktop: xprintidle if installed
      (headless Linux servers have no owner at the keyboard, so the check is skipped there)
  * the GPU is busy while this worker is NOT running a job (e.g. the owner started a game)
"""
import ctypes
import os
import re
import shutil
import subprocess
import sys


def seconds_since_input() -> float | None:
    if sys.platform == "darwin":
        return _mac_idle()
    if sys.platform.startswith("linux"):
        return _linux_idle()
    if sys.platform != "win32":
        return None

    class LASTINPUTINFO(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

    info = LASTINPUTINFO()
    info.cbSize = ctypes.sizeof(info)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
        return None
    return (ctypes.windll.kernel32.GetTickCount() - info.dwTime) / 1000.0


def parse_ioreg_idle(text: str) -> float | None:
    """`ioreg -c IOHIDSystem` prints "HIDIdleTime" = <nanoseconds>."""
    m = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', text)
    return int(m.group(1)) / 1e9 if m else None


def _mac_idle() -> float | None:
    try:
        out = subprocess.run(["ioreg", "-c", "IOHIDSystem"], capture_output=True, text=True, timeout=5).stdout
        return parse_ioreg_idle(out)
    except Exception:
        return None


def _linux_idle() -> float | None:
    if not shutil.which("xprintidle"):
        return None
    try:
        return int(subprocess.run(["xprintidle"], capture_output=True, text=True, timeout=5).stdout.strip()) / 1000
    except Exception:
        return None


def gpu_utilization() -> int | None:
    try:
        import pynvml
        pynvml.nvmlInit()
        u = pynvml.nvmlDeviceGetUtilizationRates(pynvml.nvmlDeviceGetHandleByIndex(0)).gpu
        pynvml.nvmlShutdown()
        return int(u)
    except Exception:
        return None


MIN_FREE_RAM_MB = int(os.environ.get("SHANIDAR_MIN_FREE_RAM_MB", "1500"))
# Off by default: Ollama keeps the model it just ran in VRAM, so "little free VRAM" is normal and fine
# for the next job on the same model. Set it on PCs where other programs compete for the GPU's memory.
MIN_FREE_VRAM_MB = int(os.environ.get("SHANIDAR_MIN_FREE_VRAM_MB", "0"))


def free_ram_mb() -> int:
    """Memory the OS can give to new work right now (includes reclaimable cache)."""
    import psutil
    return int(psutil.virtual_memory().available / 2**20)


def total_ram_mb() -> int:
    import psutil
    return int(psutil.virtual_memory().total / 2**20)


def free_vram_mb() -> int | None:
    try:
        import pynvml
        pynvml.nvmlInit()
        free = pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(0)).free
        pynvml.nvmlShutdown()
        return int(free / 2**20)
    except Exception:
        return None


def low_memory(min_ram_mb: int | None = None, min_vram_mb: int | None = None) -> str | None:
    """Reason this PC is too short of memory to start a model job, or None. Owner first: a model job on a
    PC that is nearly out of RAM makes the owner's own programs swap (and runs at a few tokens/s anyway)."""
    min_ram = MIN_FREE_RAM_MB if min_ram_mb is None else min_ram_mb
    min_vram = MIN_FREE_VRAM_MB if min_vram_mb is None else min_vram_mb
    ram = free_ram_mb()
    if ram < min_ram:
        return f"low memory: {ram} MB RAM free (needs {min_ram} MB)"
    if min_vram:
        vram = free_vram_mb()
        if vram is not None and vram < min_vram:
            return f"low GPU memory: {vram} MB VRAM free (needs {min_vram} MB)"
    return None


def owner_busy(running_job: bool, input_grace_s: float = 120, gpu_busy_pct: int = 40) -> str | None:
    """Reason the owner needs the PC right now, or None."""
    idle = seconds_since_input()
    if idle is not None and idle < input_grace_s:
        return f"owner active ({idle:.0f}s since last input)"
    if not running_job:
        u = gpu_utilization()
        if u is not None and u >= gpu_busy_pct:
            return f"GPU in use by another program ({u}%)"
    return None
