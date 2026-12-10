"""Hard-coded kill switch (ml4t kill-switch).

* Checked BEFORE every new entry. Closing / risk-reducing actions are never blocked.
* Daily loss breach  -> no new entries for the rest of the server day + flatten.
* Max drawdown breach -> LATCHED halt + flatten. Survives restarts (state file).
  Only ``python main.py reset-kill --code <KILL_RESET_CODE>`` clears it.
* Thresholds come from .env and are meant to be set before deployment, not
  loosened during a drawdown.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(slots=True)
class RiskState:
    day: str = ""
    day_start_equity: float = 0.0
    peak_equity: float = 0.0
    halted_today: bool = False
    latched: bool = False
    reason: str = ""


class KillSwitch:
    def __init__(self, path: Path, daily_loss_limit: float, max_drawdown_limit: float) -> None:
        if not (0 < daily_loss_limit < 1 and 0 < max_drawdown_limit < 1):
            raise ValueError("Kill-switch limits must be fractions between 0 and 1")
        self.path = Path(path)
        self.daily_loss_limit = daily_loss_limit
        self.max_drawdown_limit = max_drawdown_limit
        self.state = self._load()

    def _load(self) -> RiskState:
        if self.path.exists():
            return RiskState(**json.loads(self.path.read_text(encoding="utf-8")))
        return RiskState()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self.state), indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def update(self, equity: float, day: str) -> str | None:
        """Feed current equity. Returns "halt_day" / "latch" when a NEW breach happens."""
        s = self.state
        if s.day != day:
            s.day, s.day_start_equity, s.halted_today = day, equity, False
        s.peak_equity = max(s.peak_equity, equity)
        event = None
        if not s.latched and s.peak_equity > 0 and equity <= s.peak_equity * (1 - self.max_drawdown_limit):
            s.latched = True
            s.reason = f"drawdown {1 - equity / s.peak_equity:.2%} from peak {s.peak_equity:.2f}"
            event = "latch"
        elif (not s.halted_today and s.day_start_equity > 0
              and equity <= s.day_start_equity * (1 - self.daily_loss_limit)):
            s.halted_today = True
            s.reason = f"daily loss {1 - equity / s.day_start_equity:.2%} on {day}"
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
        if not expected_code or code != expected_code:
            return False
        self.state.latched = False
        self.state.halted_today = False
        self.state.reason = ""
        if current_equity is not None:
            self.state.peak_equity = current_equity
            self.state.day_start_equity = current_equity
        self._save()
        return True
