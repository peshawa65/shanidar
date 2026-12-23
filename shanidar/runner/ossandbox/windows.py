"""Windows: run a process in an AppContainer with NO capabilities, inside a job object. No admin rights needed.

  * No capabilities -> Windows network isolation: no internet, no LAN, and no loopback across the container's
    boundary (so it can't reach Ollama, the coordinator or anything else on this PC). The worker talks to it only
    through its stdin/stdout pipes (see broker.py).
  * Files: an AppContainer can read almost nothing in the user's profile. It gets read-and-execute on exactly the
    folders it needs (the llama.cpp build, the model, Python's standard library and the broker), granted to the
    container's own SID with icacls. Everything else in the user's folders stays closed to it.
  * Job object: everything in it dies when the worker lets go (kill-on-close) and it can't start more than a few
    processes.
  * GPU: Direct3D/Vulkan/CUDA work inside AppContainers; verified with CUDA on an RTX 3070.
"""
import ctypes
import json
import os
import subprocess
from ctypes import wintypes
from pathlib import Path

PROFILE = "shanidar.ai.sandbox"
PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES = 0x00020009
EXTENDED_STARTUPINFO_PRESENT, CREATE_SUSPENDED, CREATE_NO_WINDOW = 0x00080000, 0x00000004, 0x08000000
CREATE_UNICODE_ENVIRONMENT = 0x00000400
STARTF_USESTDHANDLES = 0x00000100
JOB_OBJECT_LIMIT_ACTIVE_PROCESS, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00000008, 0x00002000
JobObjectExtendedLimitInformation = 9
STILL_ACTIVE = 259


class SandboxUnavailable(Exception):
    pass


if os.name == "nt":
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    userenv = ctypes.WinDLL("userenv")
    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateProcessW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, wintypes.BOOL,
                                   wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR, ctypes.c_void_p, ctypes.c_void_p]


class SECURITY_CAPABILITIES(ctypes.Structure):
    _fields_ = [("AppContainerSid", ctypes.c_void_p), ("Capabilities", ctypes.c_void_p),
                ("CapabilityCount", wintypes.DWORD), ("Reserved", wintypes.DWORD)]


class STARTUPINFO(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR), ("lpDesktop", wintypes.LPWSTR),
                ("lpTitle", wintypes.LPWSTR), ("dwX", wintypes.DWORD), ("dwY", wintypes.DWORD),
                ("dwXSize", wintypes.DWORD), ("dwYSize", wintypes.DWORD), ("dwXCountChars", wintypes.DWORD),
                ("dwYCountChars", wintypes.DWORD), ("dwFillAttribute", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
                ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD), ("lpReserved2", ctypes.c_void_p),
                ("hStdInput", wintypes.HANDLE), ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE)]


class STARTUPINFOEX(ctypes.Structure):
    _fields_ = [("StartupInfo", STARTUPINFO), ("lpAttributeList", ctypes.c_void_p)]


class PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE),
                ("dwProcessId", wintypes.DWORD), ("dwThreadId", wintypes.DWORD)]


class SECURITY_ATTRIBUTES(ctypes.Structure):
    _fields_ = [("nLength", wintypes.DWORD), ("lpSecurityDescriptor", ctypes.c_void_p), ("bInheritHandle", wintypes.BOOL)]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                                                  "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]


class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION), ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


def container_sid() -> tuple[ctypes.c_void_p, str]:
    """The sandbox's own identity (created on first use, the same afterwards)."""
    sid = ctypes.c_void_p()
    hr = userenv.CreateAppContainerProfile(PROFILE, PROFILE, "Shanidar AI sandbox", None, 0, ctypes.byref(sid))
    if hr != 0 and userenv.DeriveAppContainerSidFromAppContainerName(PROFILE, ctypes.byref(sid)) != 0:
        raise SandboxUnavailable(f"AppContainers aren't available here (error {hr & 0xFFFFFFFF:#x})")
    text = ctypes.c_wchar_p()
    if not advapi.ConvertSidToStringSidW(sid, ctypes.byref(text)):
        raise SandboxUnavailable("couldn't read the AppContainer's identity")
    return sid, text.value


def _grants() -> Path:
    from shanidar.runner import store
    return store.HOME / "sandbox-grants.json"


def forget_grants() -> None:
    _grants().unlink(missing_ok=True)


def grant_read(sid_text: str, path: Path) -> None:
    """Read-and-execute for the sandbox on one folder (and what's in it). Only the container's SID gains it.
    The real folder is used: a grant on a junction (uv's Python folders are junctions) doesn't reach its target.
    Going through every file takes seconds (Python has thousands), so it is done once per folder: files that appear in it later
    inherit it. Done again if the folder was replaced, and before every self-test (forget_grants)."""
    path = Path(path).resolve()
    try:
        done = json.loads(_grants().read_text(encoding="utf-8"))
        done = done if isinstance(done, dict) else {}
    except (OSError, ValueError):
        done = {}
    if done.get(str(path)) == sid_text:
        now = subprocess.run(["icacls", str(path)], capture_output=True, text=True, timeout=30)
        if now.returncode == 0 and f"{sid_text}:(OI)(CI)(RX)" in now.stdout:
            return
    r = subprocess.run(["icacls", str(path), "/grant", f"*{sid_text}:(OI)(CI)RX", "/T", "/Q"], capture_output=True,
                       text=True, timeout=300)
    if r.returncode != 0:
        raise SandboxUnavailable(f"couldn't let the sandbox read {path}: {(r.stderr or r.stdout).strip()[:200]}")
    try:
        _grants().write_text(json.dumps({**{p: s for p, s in done.items() if Path(p).exists()}, str(path): sid_text}), encoding="utf-8")
    except OSError:
        pass                                             # then it is simply done again next time


def _pipe():
    sa = SECURITY_ATTRIBUTES(ctypes.sizeof(SECURITY_ATTRIBUTES), None, True)
    r, w = wintypes.HANDLE(), wintypes.HANDLE()
    if not k32.CreatePipe(ctypes.byref(r), ctypes.byref(w), ctypes.byref(sa), 0):
        raise ctypes.WinError(ctypes.get_last_error())
    return r, w


def _no_inherit(h) -> None:
    k32.SetHandleInformation(h, 1, 0)   # HANDLE_FLAG_INHERIT off: this end stays with the worker


def end_with_this_process(proc: subprocess.Popen) -> None:
    """Tie a normal child process to this one: when this process ends in ANY way (its window closed, killed), Windows
    ends the child too. Otherwise a closed worker window would leave a model running and holding graphics memory."""
    job = k32.CreateJobObjectW(None, None)
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if (k32.SetInformationJobObject(job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info))
            and k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle)))):
        proc.job = job          # never closed by us: Windows closes it when this process is gone
    else:
        k32.CloseHandle(job)


class Sandboxed:
    """Enough of subprocess.Popen for the engine: stdin/stdout pipes, poll(), wait(), terminate(), kill()."""

    def __init__(self, argv: list[str], cwd: str, env: dict[str, str], max_processes: int = 4):
        import msvcrt
        sid, _ = container_sid()
        in_r, in_w = _pipe()
        out_r, out_w = _pipe()
        _no_inherit(in_w)
        _no_inherit(out_r)
        caps = SECURITY_CAPABILITIES(sid, None, 0, 0)                          # no capabilities at all
        handles = (wintypes.HANDLE * 2)(in_r, out_w)
        size = ctypes.c_size_t()
        k32.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(size))
        attrs = ctypes.create_string_buffer(size.value)
        if not k32.InitializeProcThreadAttributeList(attrs, 2, 0, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        for attr, val, n in ((PROC_THREAD_ATTRIBUTE_SECURITY_CAPABILITIES, ctypes.byref(caps), ctypes.sizeof(caps)),
                             (PROC_THREAD_ATTRIBUTE_HANDLE_LIST, handles, ctypes.sizeof(handles))):
            if not k32.UpdateProcThreadAttribute(attrs, 0, ctypes.c_size_t(attr), val, n, None, None):
                raise ctypes.WinError(ctypes.get_last_error())
        si = STARTUPINFOEX()
        si.StartupInfo.cb = ctypes.sizeof(si)
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES
        si.StartupInfo.hStdInput, si.StartupInfo.hStdOutput = in_r, out_w
        si.StartupInfo.hStdError = out_w     # the broker never writes to stderr except on a crash
        si.lpAttributeList = ctypes.cast(attrs, ctypes.c_void_p)
        pi = PROCESS_INFORMATION()
        block = ctypes.create_unicode_buffer("".join(f"{k}={v}\0" for k, v in sorted(env.items(), key=lambda kv: kv[0].upper())) + "\0")
        if not k32.CreateProcessW(None, subprocess.list2cmdline(argv), None, None, True,
                                  EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED | CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT, block, cwd,
                                  ctypes.byref(si), ctypes.byref(pi)):
            err = ctypes.WinError(ctypes.get_last_error())
            for h in (in_r, in_w, out_r, out_w):
                k32.CloseHandle(h)
            raise SandboxUnavailable(f"couldn't start the sandboxed process: {err}")
        k32.DeleteProcThreadAttributeList(attrs)
        k32.CloseHandle(in_r)
        k32.CloseHandle(out_w)
        # the job: everything inside dies with it, and it can't start more than a few processes
        self.job = k32.CreateJobObjectW(None, None)
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        info.BasicLimitInformation.ActiveProcessLimit = max_processes
        ok = k32.SetInformationJobObject(self.job, JobObjectExtendedLimitInformation, ctypes.byref(info),
                                         ctypes.sizeof(info)) and k32.AssignProcessToJobObject(self.job, pi.hProcess)
        if not ok:
            k32.TerminateProcess(pi.hProcess, 1)
            raise SandboxUnavailable(f"couldn't put the sandbox in a job object: {ctypes.WinError(ctypes.get_last_error())}")
        k32.ResumeThread(pi.hThread)        # only now does it run: inside the container AND the job
        k32.CloseHandle(pi.hThread)
        self.hproc, self.pid = pi.hProcess, pi.dwProcessId
        self.stdin = os.fdopen(msvcrt.open_osfhandle(in_w.value, 0), "wb", buffering=0)
        self.stdout = os.fdopen(msvcrt.open_osfhandle(out_r.value, os.O_RDONLY), "rb", buffering=0)
        self.returncode = None

    def poll(self):
        code = wintypes.DWORD()
        k32.GetExitCodeProcess(self.hproc, ctypes.byref(code))
        if code.value != STILL_ACTIVE:
            self.returncode = code.value
        return self.returncode

    def wait(self, timeout: float | None = None):
        k32.WaitForSingleObject(self.hproc, int((timeout if timeout is not None else 3600) * 1000))
        return self.poll()

    def terminate(self):
        k32.TerminateJobObject(self.job, 1)   # the broker AND llama-server

    kill = terminate

    def close(self):
        self.terminate()
        for f in (self.stdin, self.stdout):
            try:
                f.close()
            except OSError:
                pass
        k32.CloseHandle(self.job)
        k32.CloseHandle(self.hproc)
