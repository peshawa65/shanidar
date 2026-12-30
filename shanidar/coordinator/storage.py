"""Trusted storage for job results and logs. Local disk now; object storage (MinIO/S3) later."""
import json
from pathlib import Path


MAX_LOG = 10_000_000                    # bytes for one job; whoever runs or sends a job decides what it prints


class Storage:
    def __init__(self, root: Path):
        self.root = root

    def job_dir(self, job_id: int) -> Path:
        d = self.root / "jobs" / str(job_id)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_result(self, job_id: int, result: dict) -> None:
        (self.job_dir(job_id) / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    def load_result(self, job_id: int) -> dict | None:
        p = self.root / "jobs" / str(job_id) / "result.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def clear_job(self, job_id: int) -> None:
        d = self.root / "jobs" / str(int(job_id))
        for p in d.iterdir() if d.is_dir() else ():
            p.unlink(missing_ok=True)

    def save_checkpoint(self, job_id: int, data: bytes) -> None:
        d = self.job_dir(job_id)
        tmp = d / "checkpoint.tmp"
        tmp.write_bytes(data)
        tmp.replace(d / "checkpoint.bin")  # atomic swap: readers never see a partial checkpoint

    def has_checkpoint(self, job_id: int) -> bool:
        return (self.root / "jobs" / str(job_id) / "checkpoint.bin").exists()

    def load_checkpoint(self, job_id: int) -> bytes | None:
        p = self.root / "jobs" / str(job_id) / "checkpoint.bin"
        return p.read_bytes() if p.exists() else None

    def append_log(self, job_id: int, text: str) -> None:
        p = self.job_dir(job_id) / "log.txt"
        size = p.stat().st_size if p.exists() else 0
        if size >= MAX_LOG:
            return
        if size + len(text) > MAX_LOG:
            text = text[:MAX_LOG - size] + "\n(this log is full: the rest isn't kept)"
        with open(p, "a", encoding="utf-8") as f:
            f.write(text if text.endswith("\n") else text + "\n")

    def read_log(self, job_id: int) -> str:
        p = self.root / "jobs" / str(job_id) / "log.txt"
        return p.read_text(encoding="utf-8") if p.exists() else ""
