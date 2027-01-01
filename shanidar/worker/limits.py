"""The PC owner's limits, from <worker home>/limits.json. Re-read every few seconds, so edits apply without
a restart. Everything is optional; no file means "no extra limits". A mistake in the file never means "share": see load().

{
  "max_cpus": 2,             // CPU cores a job may use (batch jobs needing more are not offered here)
  "max_ram_gb": 4,           // memory a job may use
  "use_gpu": true,           // false: this PC never runs work on its graphics card
  "gpu_for_programs": false, // true: programs that come through the group (training jobs in Docker) may use the graphics card. Off until the owner says yes
  "hours": "22:00-07:00",    // only take new work in this local-time window (may wrap past midnight); null = any time
  "min_free_ram_mb": 1500,   // don't start other people's AI jobs when less RAM than this is free
  "share_while_in_use": false,       // true: keep helping others even while you use the keyboard or mouse
  "only_my_jobs": false,             // true: this PC works for you alone, nobody else in the group
  "manage_models_from_group": false  // true: the group's web page may look up, download, share and remove models on this PC
}
"""
import difflib
import json
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

FILE_NAME = "limits.json"
LAST_GOOD = "limits.last-good.json"
_HOURS = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})\s*$")


@dataclass
class Limits:
    max_cpus: float | None = None
    max_ram_gb: float | None = None
    use_gpu: bool = True
    hours: str | None = None
    min_free_ram_mb: int | None = None
    share_while_in_use: bool = False
    only_my_jobs: bool = False
    manage_models_from_group: bool = False
    gpu_for_programs: bool = False

    def problems(self) -> list[str]:
        out = []
        if self.max_cpus is not None and not (isinstance(self.max_cpus, (int, float)) and self.max_cpus > 0):
            out.append("max_cpus must be a positive number")
        if self.max_ram_gb is not None and not (isinstance(self.max_ram_gb, (int, float)) and self.max_ram_gb > 0):
            out.append("max_ram_gb must be a positive number")
        if not isinstance(self.use_gpu, bool):
            out.append("use_gpu must be true or false")
        for name in ("share_while_in_use", "only_my_jobs", "manage_models_from_group", "gpu_for_programs"):
            if not isinstance(getattr(self, name), bool):
                out.append(f"{name} must be true or false")
        if self.hours is not None and parse_hours(self.hours) is None:
            out.append('hours must look like "22:00-07:00" (or null for any time)')
        if self.min_free_ram_mb is not None and not (isinstance(self.min_free_ram_mb, int) and self.min_free_ram_mb >= 0):
            out.append("min_free_ram_mb must be a whole number >= 0")
        return out


def parse_hours(text: str) -> tuple[int, int] | None:
    """'22:00-07:00' -> (start, end) in minutes after midnight; None if malformed."""
    m = _HOURS.match(text or "")
    if not m:
        return None
    h1, m1, h2, m2 = map(int, m.groups())
    if h1 > 24 or h2 > 24 or m1 > 59 or m2 > 59:
        return None
    return h1 * 60 + m1, h2 * 60 + m2


def within_hours(hours: str | None, at: datetime | None = None) -> bool:
    if not hours:
        return True
    span = parse_hours(hours)
    if span is None:
        return True  # a typo must not silently stop the PC from ever working; problems() reports it
    start, end = span
    at = at or datetime.now()
    m = at.hour * 60 + at.minute
    if start == end:
        return True
    return start <= m < end if start < end else (m >= start or m < end)  # window wrapping past midnight


def _parse(p: Path) -> tuple[dict, dict[str, str], list[str]]:
    """(good settings, {setting: what is wrong with it}, other remarks). Raises ValueError or OSError if it can't be read."""
    data = json.loads(p.read_text(encoding="utf-8-sig"))         # some editors put a mark at the start of the file
    if not isinstance(data, dict):
        raise ValueError("it must contain a JSON object: { ... }")
    known, good, bad, remarks = Limits.__dataclass_fields__, {}, {}, []
    for k, v in data.items():
        meant = k if k in known else next(iter(difflib.get_close_matches(k.lower(), known, 1, 0.8)), None)
        if meant is None:
            remarks.append(f"unknown setting '{k}' (ignored)")
        elif meant != k:
            bad[meant] = f"unknown setting '{k}': did you mean '{meant}'?"        # "only_my_job": true must not mean "share"
        elif problem := Limits(**{k: v}).problems():
            bad[k] = problem[0]
        else:
            good[k] = v
    return good, bad, remarks


def load(home: Path) -> tuple[Limits, list[str]]:
    """(limits, problems). No file: no extra limits. A mistake in the file never means "share": what can't be understood keeps
    its last good value (the worker saves those in LAST_GOOD), and if there is none, this PC works for its owner alone. `gpu_for_programs` is always
    off then: only a yes that can be read now counts."""
    p = Path(home) / FILE_NAME
    if not p.exists():
        return Limits(), []
    try:
        before = _parse(Path(home) / LAST_GOOD)[0]
    except (OSError, ValueError):
        before = None
    alone = "until it is fixed, this PC works only for you"
    try:
        good, bad, remarks = _parse(p)
    except (OSError, ValueError) as e:
        if before is not None:
            return Limits(**{**before, "gpu_for_programs": False}), [f"{p} can't be read ({e}): the last good settings stay in use"]
        return Limits(only_my_jobs=True), [f"{p} can't be read ({e}): {alone}"]
    if not bad:
        return Limits(**good), remarks
    if before is not None:
        kept = {k: before[k] for k in bad if k in before and k != "gpu_for_programs"}
        return Limits(**{**kept, **good}), remarks + [f"{why} (the last good value stays in use)" for why in bad.values()]
    return Limits(**{**good, "only_my_jobs": True}), remarks + [f"{why} ({alone})" for why in bad.values()]


def remember(home: Path, lim: Limits) -> None:
    """Keep settings that were read without any mistake, for when a later edit goes wrong. Also after a restart."""
    text = json.dumps(asdict(lim), indent=2) + "\n"
    p = Path(home) / LAST_GOOD
    try:
        if not p.exists() or p.read_text(encoding="utf-8") != text:
            tmp = p.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(p)
    except OSError as e:
        print(f"[limits] could not save the last good settings: {e}")


def change(home: Path, **settings) -> None:
    """Change settings in the file and keep everything else in it. Raises ValueError if the file can't be understood: it is the owner's to repair."""
    p = Path(home) / FILE_NAME
    data = json.loads(p.read_text(encoding="utf-8-sig")) if p.exists() else {}
    if not isinstance(data, dict):
        raise ValueError("it must contain a JSON object: { ... }")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({**data, **settings}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def write_default(home: Path, cpu_cores: int, ram_gb: float) -> Path:
    """First install: a sensible starting point the owner can edit (half the cores, a quarter of the RAM)."""
    p = Path(home) / FILE_NAME
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        lim = Limits(max_cpus=max(1, cpu_cores // 2), max_ram_gb=max(1.0, round(ram_gb / 4, 1)), use_gpu=True,
                     hours=None, min_free_ram_mb=1500)
        p.write_text(json.dumps(asdict(lim), indent=2) + "\n", encoding="utf-8")
    return p


def apply_to_caps(caps: dict, lim: Limits) -> dict:
    """What this PC offers, after the owner's limits (the scheduler only places jobs that fit)."""
    caps = dict(caps)
    if lim.max_cpus is not None:
        caps["cpu_cores"] = min(caps.get("cpu_cores", 1), lim.max_cpus)
    if lim.max_ram_gb is not None:
        caps["ram_gb"] = min(caps.get("ram_gb", 0), lim.max_ram_gb)
    if not lim.use_gpu:
        caps.update(gpu_name=None, vram_gb=0, accelerator="none", docker_gpu=False)
    caps["gpu_for_programs"] = bool(lim.gpu_for_programs and lim.use_gpu)
    caps["owner_limits"] = {k: v for k, v in asdict(lim).items()
                            if v is not None and not (k in ("share_while_in_use", "only_my_jobs", "manage_models_from_group", "gpu_for_programs") and v is False)}
    caps["only_my_jobs"] = lim.only_my_jobs
    return caps


class LiveLimits:
    """Cached view of limits.json, re-read at most every `every` seconds."""

    def __init__(self, home: Path, every: float = 5.0):
        self.home, self.every, self._at, self._seen = Path(home), every, 0.0, None
        self.limits, self.problems = Limits(), []

    def get(self) -> Limits:
        if time.monotonic() - self._at >= self.every:
            self._at = time.monotonic()
            # The text itself is compared, not the time it was saved: two edits within one clock tick have the same time, and the
            # second one ("only my jobs", for example) would never be noticed.
            try:
                seen = (self.home / FILE_NAME).read_bytes()
            except FileNotFoundError:
                seen = None
            except OSError as e:
                seen = str(e)                       # load() says what that means
            if seen != self._seen:
                self._seen = seen
                self.limits, self.problems = load(self.home)
                if seen is not None and not self.problems:
                    remember(self.home, self.limits)
                for msg in self.problems:
                    print(f"[limits] {msg}")
        return self.limits
