"""Work in other threads that nobody has to wait for. Looking up a name can hang for a minute and can't be ended, so whoever asked goes on without it."""
import threading
import time

from shanidar.web.fetch import Line, Unread

MOST = 24                                    # threads at once, also those that hang, for everybody in this program
LOOK_S = 0.05
_free = threading.BoundedSemaphore(MOST)


class Job:
    def __init__(self, do, *args):
        if not _free.acquire(blocking=False):
            raise Unread("busy")
        self._ended, self._out, self._error = threading.Event(), None, None

        def run():
            try:
                self._out = do(*args)
            except BaseException as e:
                self._error = e
            finally:
                _free.release()
                self._ended.set()
        try:
            threading.Thread(target=run, daemon=True, name="web").start()
        except BaseException:
            _free.release()
            raise

    def ended(self) -> bool:
        return self._ended.is_set()

    def get(self, line: Line):
        """What came out, at the latest when the line ends or is cut. Short waits, so that Ctrl+C is heard on Windows too."""
        while not self._ended.wait(LOOK_S):
            line.left()
        if self._error is not None:
            raise self._error
        return self._out


def first(jobs: dict, line: Line):
    """(key, job) in the order in which they end. Those that don't are left behind."""
    left = dict(jobs)
    while left:
        ready = [k for k, j in left.items() if j.ended()]
        for k in ready:
            yield k, left.pop(k)
        if not ready:
            if line.over or time.monotonic() >= line.end:
                return
            time.sleep(LOOK_S)
