"""Crash-safe JSON state with rolling backups and point-in-time snapshots.

* ``save`` writes to a temp file, fsyncs, then atomically replaces the target,
  keeping the previous ``backups`` versions as ``name.json.bak1..N``.
* ``load`` falls back to the newest readable backup if the main file is corrupt
  and reports which version it used, so callers can audit the recovery.
* ``snapshot_dir`` / ``restore_snapshot`` give a manual rollback point for the
  whole state directory (taken automatically at every bot start).
"""
from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path


def save_json(path: Path, obj, backups: int = 3) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    if path.exists() and backups > 0:
        for i in range(backups, 1, -1):
            older, newer = path.with_name(f"{path.name}.bak{i}"), path.with_name(f"{path.name}.bak{i - 1}")
            if newer.exists():
                os.replace(newer, older)
        shutil.copy2(path, path.with_name(f"{path.name}.bak1"))
    os.replace(tmp, path)


def load_json(path: Path, backups: int = 3):
    """Return (obj, source) where source is 'main', 'bak1'.. or 'missing'/'corrupt'."""
    path = Path(path)
    candidates = [(path, "main")] + [(path.with_name(f"{path.name}.bak{i}"), f"bak{i}") for i in range(1, backups + 1)]
    any_exists = False
    for candidate, label in candidates:
        if not candidate.exists():
            continue
        any_exists = True
        try:
            return json.loads(candidate.read_text(encoding="utf-8")), label
        except (ValueError, OSError):
            continue
    return None, ("corrupt" if any_exists else "missing")


def snapshot_dir(state_dir: Path, label: str = "") -> Path | None:
    state_dir = Path(state_dir)
    files = [p for p in state_dir.glob("*.json")] if state_dir.exists() else []
    if not files:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = state_dir / "snapshots" / (stamp + (f"_{label}" if label else ""))
    target.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, target / f.name)
    return target


def list_snapshots(state_dir: Path) -> list[Path]:
    root = Path(state_dir) / "snapshots"
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []


def restore_snapshot(state_dir: Path, name: str) -> list[str]:
    state_dir = Path(state_dir)
    source = state_dir / "snapshots" / name
    if not source.is_dir() or source.resolve().parent != (state_dir / "snapshots").resolve():
        raise FileNotFoundError(f"No snapshot named {name!r}")
    snapshot_dir(state_dir, label="pre_restore")  # the restore itself can be rolled back
    restored = []
    for f in source.glob("*.json"):
        save_json(state_dir / f.name, json.loads(f.read_text(encoding="utf-8")))
        restored.append(f.name)
    return restored
