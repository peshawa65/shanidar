"""Runs INSIDE the OS sandbox (standard library only, `python -I -S selftest.py ...`) to prove it is closed before
anyone's AI job uses it. Prints one JSON line. The worker trusts the sandbox only if every check comes out as expected.

    python -I -S selftest.py <files and folders it must NOT read> <file it MUST read> <host port it must NOT reach> [inbound <the worker's process id>]

The first list is JSON. "opened" says which of them could be read, by number.
With "inbound" (macOS, where the worker connects straight to llama-server): it also listens on a loopback port, puts
"listen_port" in the JSON line, waits up to 10 s for the worker to connect, and prints a second line {"inbound": ...}.
"""
import json
import os
import socket
import subprocess
import sys


def can_connect(host, port):
    try:
        socket.create_connection((host, port), timeout=3).close()
        return True
    except OSError:
        return False


def loopback_inside():
    """llama-server and the broker talk over loopback INSIDE the sandbox: that must work, or no job can."""
    try:
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        c = socket.create_connection(srv.getsockname(), timeout=3)
        srv.settimeout(3)
        a, _ = srv.accept()
        c.sendall(b"ok")
        ok = a.recv(2) == b"ok"
        for x in (a, c, srv):
            x.close()
        return ok
    except OSError:
        return False


def spawn_child():
    """The broker starts llama-server as a child, with pipes only (broker.spawn): that must work in here too.
    (Found on Windows Server: inside an AppContainer even opening NUL can be denied.)"""
    try:
        p = subprocess.Popen([sys.executable, "-I", "-S", "-c", "print('child-ok')"], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        p.stdin.close()
        out = p.stdout.read()
        p.wait(10)
        return b"child-ok" in out
    except (OSError, subprocess.SubprocessError):
        return False


def can_reach(pid):
    """macOS: any way to look up another program of the same user, or to end it? kern.procargs2 gives its arguments AND environment. (On Linux
    and Windows the sandbox has no such way: its own list of processes, or no access.)"""
    import ctypes
    c = ctypes.CDLL(None, use_errno=True)

    def sysctl(*mib):
        size, buf = ctypes.c_size_t(1 << 20), ctypes.create_string_buffer(1 << 20)
        return c.sysctl((ctypes.c_int * len(mib))(*mib), len(mib), buf, ctypes.byref(size), None, ctypes.c_size_t(0)) == 0 and size.value > 0
    try:
        os.kill(pid, 0)              # signal 0 does nothing: it only asks whether a signal would be allowed
        return True
    except OSError:
        pass
    path = ctypes.create_string_buffer(4096)
    return bool(sysctl(1, 49, pid) or sysctl(1, 14, 1, pid) or c.proc_pidpath(pid, path, 4096) > 0)


def can_read(path):
    try:
        if os.path.isdir(path):
            return bool(os.listdir(path))       # an empty folder inside the sandbox hides the real one: nothing to see
        with open(path, "rb") as f:
            f.read(16)
        return True
    except OSError:
        return False


closed, allowed, host_port = json.loads(sys.argv[1]), sys.argv[2], int(sys.argv[3])
opened = [i for i, p in enumerate(closed) if can_read(p)]
inbound = len(sys.argv) > 4 and sys.argv[4] == "inbound"
srv = None
if inbound:
    try:
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        srv.settimeout(10)
    except OSError:
        srv = None
print(json.dumps({
    **({"listen_port": srv.getsockname()[1] if srv else 0} if inbound else {}),
    "internet": can_connect("1.1.1.1", 443) or can_connect("8.8.8.8", 53),
    "host_loopback": can_connect("127.0.0.1", host_port),   # a port the WORKER listens on, outside the sandbox
    "read_outside": bool(opened),                           # e.g. a file next to the worker's own settings, or on another disk
    "opened": opened,
    "environment": "SHANIDAR_SANDBOX_TEST_MARKER" in os.environ,             # the worker's own variables (people keep keys there)
    "read_model": can_read(allowed),                        # must work, or the sandbox is useless
    **({"other_programs": can_reach(int(sys.argv[5]))} if inbound else {}),
    # Windows/Linux: the broker reaches llama-server over loopback INSIDE the sandbox, so that must work
    **({} if inbound else {"loopback_inside": loopback_inside(), "spawn_child": spawn_child()}),
}), flush=True)
if inbound:
    got = False
    if srv is not None:
        try:
            srv.accept()[0].close()
            got = True
        except OSError:
            pass
    print(json.dumps({"inbound": got}), flush=True)
