"""Protects the PC's owner while a model runs: nearly no free memory for some seconds means the model is closed and its job handed back.

Afterwards the PC rests: it takes no model work from others until clearly more memory is free, for a while. Otherwise it would load the same model
again at once and run out again. Only numbers go in, so all of it is tested without filling a PC's memory."""
import os

STOP_MB = int(os.environ.get("SHANIDAR_STOP_FREE_RAM_MB", "700"))     # less than this ...
STOP_CHECKS = 3                                                       # ... so many times in a row (one every 2 seconds)
REST_S = 60                                                           # so long there must be enough again
MORE_MB = 500                                                         # and that much more than before
GIVE_UP_S = 1800                                                      # then the usual limit is enough again: the need for more was only a guess


class Guard:
    def __init__(self, total_mb: int, stop_mb: int = STOP_MB):
        # a PC with little memory in all lives closer to the edge every day
        self.stop_mb, self.total_mb = min(stop_mb, total_mb // 10), total_mb
        self.low = 0
        self.enough_mb: int | None = None                             # not None: resting until this much is free
        self.stopped_at = self.good_since = 0.0

    def must_stop(self, free_mb: int) -> bool:
        """One check while a model works."""
        self.low = self.low + 1 if free_mb < self.stop_mb else 0
        return self.low >= STOP_CHECKS

    def stopped(self, t: float, usual_mb: int, free_before_mb: int | None) -> None:
        """A model was closed. It didn't fit into what was free before it started, so that much isn't enough."""
        self.low, self.stopped_at, self.good_since = 0, t, 0.0
        self.enough_mb = max(usual_mb, min(free_before_mb or 0, self.total_mb * 7 // 10)) + MORE_MB

    def resting(self, t: float, free_mb: int, usual_mb: int) -> str | None:
        if self.enough_mb is None:
            return None
        need = self.enough_mb if t - self.stopped_at < GIVE_UP_S else usual_mb + MORE_MB
        if free_mb < need:
            self.good_since = 0.0
        elif not self.good_since:
            self.good_since = t
        if self.good_since and t - self.good_since >= REST_S:
            self.enough_mb = None
            return None
        return f"low memory: a model was closed because memory ran out. {free_mb} MB free now, sharing again after a minute with {need} MB"
