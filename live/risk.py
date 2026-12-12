"""Hard-coded kill switch (ml4t kill-switch).

* Checked BEFORE every new entry. Closing / risk-reducing actions are never blocked.
* Daily loss breach  -> no new entries for the rest of the server day + flatten.
* Max drawdown breach -> LATCHED halt + flatten. Survives restarts (state file).
  Only ``python main.py reset-kill`` with the KILL_RESET_CODE clears it.
* FAIL CLOSED: if the state file and all its backups are unreadable, the switch
  starts latched - an unknown risk state never permits trading.
"""
from __future__ import annotations

import hmac
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from trading.statestore import load_json, save_json


@dataclass(slots=True)
class RiskState:
    day: str = ""
    day_start_equity: float = 0.0
    peak_equity: float = 0.0
    halted_today: bool = False
    latched: bool = False
    reason: str = ""
    rebase_pending: bool = False


class KillSwitch:
    def __init__(self, path: Path, daily_loss_limit: float, max_drawdown_limit: float) -> None:
        if not (0 < daily_loss_limit < 1 and 0 < max_drawdown_limit < 1):
            raise ValueError("Kill-switch limits must be fractions between 0 and 1")
        self.path = Path(path)
        self.daily_loss_limit = daily_loss_limit
        self.max_drawdown_limit = max_drawdown_limit
        self.load_source = "missing"
        self.state = self._load()

    def _load(self) -> RiskState:
        raw, source = load_json(self.path)
        self.load_source = source
        if raw is None:
            if source == "corrupt":
                return RiskState(latched=True, reason="risk state file unreadable - failing closed")
            return RiskState()
        known = {f.name for f in fields(RiskState)}
        return RiskState(**{k: v for k, v in raw.items() if k in known})

    def _save(self) -> None:
        save_json(self.path, asdict(self.state))

    def update(self, equity: float, day: str | None) -> str | None:
        """Feed current equity. Returns "halt_day" / "latch" when a NEW breach happens."""
        s = self.state
        if s.rebase_pending:
            s.peak_equity, s.day_start_equity, s.rebase_pending = equity, equity, False
        if day and s.day != day:
            s.day, s.day_start_equity, s.halted_today = day, equity, False
            if not s.latched:
                s.reason = ""
        s.peak_equity = max(s.peak_equity, equity)
        event = None
        if not s.latched and s.peak_equity > 0 and equity <= s.peak_equity * (1 - self.max_drawdown_limit):
            s.latched = True
            s.reason = f"drawdown {1 - equity / s.peak_equity:.2%} from peak {s.peak_equity:.2f}"
            event = "latch"
        elif (not s.latched and not s.halted_today and s.day_start_equity > 0
              and equity <= s.day_start_equity * (1 - self.daily_loss_limit)):
            s.halted_today = True
            s.reason = f"daily loss {1 - equity / s.day_start_equity:.2%} on {s.day}"
            event = "halt_day"
        self._save()
        return event

    def allow_entry(self) -> tuple[bool, str]:
        if self.state.latched:
            return False, f"kill switch latched: {self.state.reason}"
        if self.state.halted_today:
            return False, f"daily loss halt: {self.state.reason}"
        return True, ""

    def reset(self, code: str, expected_code: str, current_equity: float | None = None) -> bool:
        if not expected_code or not hmac.compare_digest(str(code).encode(), str(expected_code).encode()):
            return False
        self.state.latched = False
        self.state.halted_today = False
        self.state.reason = ""
        if current_equity is not None:
            self.state.peak_equity = current_equity
            self.state.day_start_equity = current_equity
        else:
            # Without this the switch would re-latch on the very next update, because
            # equity is still below the old peak.
            self.state.rebase_pending = True
        self._save()
        return True
