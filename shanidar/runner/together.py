"""A model engine must not outlive the program that started it, however that program ends: also when it is force-killed and can
clean up nothing itself. Otherwise a model stays in memory with nobody using it.

  Windows      a job object: Windows itself ends the engine with this program (ossandbox/windows.py)
  Linux, macOS a tiny shell that waits on a pipe from this program. When this program is gone, for whatever reason, the pipe closes
               and the shell ends the engine. (Linux's "tell me when my parent dies" isn't used: it means the parent THREAD, and
               an engine may be started from a thread that ends long before the model is done.)
"""
import os
import subprocess
import threading

WATCH = 'read -r _; kill -KILL "$1"'


def end_with_this_process(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        from shanidar.runner.ossandbox import windows
        windows.end_with_this_process(proc)
        return
    try:      # a session of its own: Ctrl+C in the terminal, or closing it, must not end the watcher first
        watcher = subprocess.Popen(["/bin/sh", "-c", WATCH, "sh", str(proc.pid)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError as e:
        print(f"[runner] can't watch over the model engine ({e}): if this program is force-killed, end llama-server yourself")
        return

    def until_it_ends():
        proc.wait()
        watcher.kill()           # before its number can belong to another program
        watcher.wait()
        watcher.stdin.close()
    threading.Thread(target=until_it_ends, daemon=True).start()
