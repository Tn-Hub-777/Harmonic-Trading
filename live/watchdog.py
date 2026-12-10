"""Independent watchdog (ml4t monitoring-alerting: the monitor must not run inside
the trading process). Alerts if the bot's heartbeat file stops updating."""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from .alerts import Alerter

log = logging.getLogger(__name__)


def heartbeat_age_seconds(path: Path) -> float | None:
    if not path.exists():
        return None
    try:
        ts = datetime.fromisoformat(json.loads(path.read_text(encoding="utf-8"))["ts"])
    except (ValueError, KeyError, json.JSONDecodeError):
        return None
    return (datetime.now(timezone.utc) - ts).total_seconds()


def run_watchdog(heartbeat_path: Path, alerter: Alerter, max_age_seconds: float = 300.0,
                 poll_seconds: float = 60.0, breaches_before_alert: int = 3) -> None:
    breaches = 0
    while True:
        age = heartbeat_age_seconds(heartbeat_path)
        if age is None or age > max_age_seconds:
            breaches += 1
            if breaches >= breaches_before_alert:
                alerter.send("CRITICAL", f"bot heartbeat stale ({'missing' if age is None else f'{age:.0f}s'}) - "
                                         "is the bot / MT5 / PC still running?", key="heartbeat")
        else:
            breaches = 0
        time.sleep(poll_seconds)
