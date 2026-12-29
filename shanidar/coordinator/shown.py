"""What someone may read about the PC their job ran on.

A volunteer's PC reports in plain words why it hands a job back or what went wrong: "low memory: 1200 MB RAM free", or an error with a path that
has the owner's name in it. That is about the owner, not about the job. The owner and the host may read it. Whoever asked gets a fixed code,
or a fixed sentence; what is about the job itself (its program failed, the model can't do that) they get in full."""
import re

PC_PROBLEM = "the computer that worked on this had a problem and couldn't finish it"
# errors a worker means for the person who asked, or that say nothing about the PC
_ABOUT_THE_JOB = re.compile(r"JobError: |RuntimeError: container exited with code -?\d+$|worker lease expired$|the computers that tried this ran out of memory|removed$")
_PATH = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\\w|~[\\/]|(?<![\w:/])/(?:home|Users|root|var|tmp|mnt|media|run|opt|private|Volumes)/")
OUT_OF_MEMORY, OWNER, LEFT = CODES = ("out_of_memory", "owner_needs_pc", "pc_left")
# events whose text is written by the coordinator and says nothing about a PC
_PLAIN = {"submitted", "leased", "checkpoint", "cancelled", "group_created"}
_WITH_ERROR = {"worker_error", "requeued", "failed"}


def error(text: str | None) -> str | None:
    if not text or (_ABOUT_THE_JOB.match(text.removeprefix("not retryable: ")) and not _PATH.search(text)):
        return text
    return PC_PROBLEM


def reason(text: str | None, code: str | None = None) -> str:
    """Why a PC handed a job back, as a code. Workers before 30 December 2026 only send words."""
    if code in CODES:
        return code
    return OUT_OF_MEMORY if "memory" in (text or "").lower() else OWNER


def event(e: dict, all_of_it: bool) -> dict:
    """`all_of_it`: the reader is the host or owns the PC this event is about."""
    out = {k: e[k] for k in ("kind", "worker_id", "detail", "at")}
    if e["kind"] == "released":
        out["reason"] = reason(e["detail"], e["code"])
    if not all_of_it and e["kind"] not in _PLAIN:
        out["detail"] = error(e["detail"]) if e["kind"] in _WITH_ERROR else None
    return out
