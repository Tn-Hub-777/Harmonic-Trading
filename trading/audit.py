"""Tamper-evident, append-only audit log.

Every record carries a mandatory human-readable ``reason`` and is chained to the
previous record by SHA-256 (``prev_hash`` -> ``hash``). Editing, deleting or
re-ordering any line breaks the chain, which ``verify_audit_log`` detects
(``python main.py audit-verify``). Records are fsync'ed so a crash cannot lose an
acknowledged decision.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

GENESIS = "0" * 64


def _canonical(body: dict) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)


def _hash(body: dict) -> str:
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


def _last_line(path: Path) -> str | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    with path.open("rb") as fh:
        size = fh.seek(0, os.SEEK_END)
        block = min(size, 65536)
        fh.seek(size - block)
        lines = [ln for ln in fh.read().splitlines() if ln.strip()]
    return lines[-1].decode("utf-8") if lines else None


class AuditLog:
    def __init__(self, path: Path, actor: str, redact: Callable[[str], str] | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.actor = actor
        self.redact = redact or (lambda s: s)
        self._seq, self._prev = 0, GENESIS
        last = _last_line(self.path)
        if last:
            try:
                rec = json.loads(last)
                self._seq, self._prev = int(rec["seq"]), str(rec["hash"])
            except (ValueError, KeyError) as exc:
                raise RuntimeError(
                    f"Audit log {self.path} has a corrupt last line - run `python main.py audit-verify` "
                    f"and archive the file before continuing") from exc

    def record(self, event: str, reason: str, **data) -> dict:
        if not event or not reason or not str(reason).strip():
            raise ValueError("Audit records require a non-empty event and reason")
        body = {
            "seq": self._seq + 1,
            "ts": datetime.now(timezone.utc).isoformat(),
            "actor": self.actor,
            "event": event,
            "reason": self.redact(str(reason)),
            "data": json.loads(self.redact(json.dumps(data, default=str))),
            "prev_hash": self._prev,
        }
        body = json.loads(_canonical(body))  # normalise types exactly as they will be re-read
        body["hash"] = _hash(body)
        line = json.dumps(body, separators=(",", ":"), sort_keys=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self._seq, self._prev = body["seq"], body["hash"]
        return body

    def tail(self, n: int = 10) -> list[dict]:
        if not self.path.exists():
            return []
        lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [json.loads(ln) for ln in lines[-n:]]


def verify_audit_log(path: Path) -> tuple[bool, int, str]:
    """Return (ok, records_checked, message)."""
    path = Path(path)
    if not path.exists():
        return True, 0, "no audit log yet"
    prev, expected_seq, n = GENESIS, 1, 0
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            stored = rec.pop("hash")
        except (ValueError, KeyError):
            return False, n, f"line {lineno}: unreadable record"
        if rec.get("seq") != expected_seq:
            return False, n, f"line {lineno}: sequence {rec.get('seq')} != expected {expected_seq} (deleted/reordered)"
        if rec.get("prev_hash") != prev:
            return False, n, f"line {lineno}: prev_hash mismatch (record removed or inserted before it)"
        if _hash(rec) != stored:
            return False, n, f"line {lineno}: content hash mismatch (record was edited)"
        if not str(rec.get("reason", "")).strip():
            return False, n, f"line {lineno}: record without reason"
        prev, expected_seq, n = stored, expected_seq + 1, n + 1
    return True, n, f"{n} records verified, chain intact"


def make_redactor(secrets: list[str]) -> Callable[[str], str]:
    values = sorted({s for s in secrets if s and len(s) >= 4}, key=len, reverse=True)

    def redact(text: str) -> str:
        for value in values:
            text = text.replace(value, "***REDACTED***")
        return text

    return redact
