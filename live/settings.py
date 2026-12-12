from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _float(name: str, default: float) -> float:
    raw = _env(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise SettingsError(f"{name}={raw!r} is not a number") from exc


# Hard limits that .env cannot exceed (ml4t kill-switch: limits must not be loosenable on a whim).
HARD_MAX_RISK_PER_TRADE = 0.02
HARD_MAX_DAILY_LOSS = 0.10
HARD_MAX_DRAWDOWN = 0.50
VALID_TIMEFRAMES = ("5m", "15m", "1h")


class SettingsError(ValueError):
    pass


@dataclass(slots=True)
class LiveSettings:
    login: int | None = None
    password: str = field(default="", repr=False)
    server: str = ""
    terminal_path: str = ""
    symbol: str = ""
    timeframe: str = "15m"
    risk_per_trade: float = 0.005
    max_spread_points: float = 60.0
    daily_loss_limit: float = 0.02
    max_drawdown_limit: float = 0.10
    kill_reset_code: str = field(default="", repr=False)
    allow_live: bool = False
    telegram_token: str = field(default="", repr=False)
    telegram_chat_id: str = ""
    discord_webhook: str = field(default="", repr=False)
    magic: int = 770021
    deviation_points: int = 30
    poll_seconds: float = 10.0
    stale_feed_seconds: float = 180.0
    lookback_bars: int = 3000
    root: Path = field(default_factory=lambda: Path.cwd())

    state_subdir: str = "state"

    @property
    def state_dir(self) -> Path:
        return self.root / self.state_subdir

    def secrets(self) -> list[str]:
        return [self.password, self.kill_reset_code, self.telegram_token, self.discord_webhook]

    def public_dict(self) -> dict:
        """Settings safe to write to logs/audit (no secrets)."""
        return {"login": self.login, "server": self.server, "symbol": self.symbol, "timeframe": self.timeframe,
                "risk_per_trade": self.risk_per_trade, "max_spread_points": self.max_spread_points,
                "daily_loss_limit": self.daily_loss_limit, "max_drawdown_limit": self.max_drawdown_limit,
                "allow_live": self.allow_live, "magic": self.magic, "deviation_points": self.deviation_points,
                "poll_seconds": self.poll_seconds, "stale_feed_seconds": self.stale_feed_seconds,
                "alerts": bool(self.telegram_token or self.discord_webhook)}

    def validate(self) -> None:
        problems = []
        if self.timeframe not in VALID_TIMEFRAMES:
            problems.append(f"BOT_TIMEFRAME must be one of {VALID_TIMEFRAMES}")
        if not 0 < self.risk_per_trade <= HARD_MAX_RISK_PER_TRADE:
            problems.append(f"BOT_RISK_PER_TRADE must be in (0, {HARD_MAX_RISK_PER_TRADE}]")
        if not 0 < self.daily_loss_limit <= HARD_MAX_DAILY_LOSS:
            problems.append(f"KILL_DAILY_LOSS must be in (0, {HARD_MAX_DAILY_LOSS}]")
        if not 0 < self.max_drawdown_limit <= HARD_MAX_DRAWDOWN:
            problems.append(f"KILL_MAX_DRAWDOWN must be in (0, {HARD_MAX_DRAWDOWN}]")
        if self.max_spread_points <= 0:
            problems.append("BOT_MAX_SPREAD_POINTS must be positive")
        if self.login is not None and not self.password:
            problems.append("MT5_LOGIN is set but MT5_PASSWORD is empty")
        if len(self.kill_reset_code) < 12 or self.kill_reset_code == "choose-a-long-random-string":
            problems.append("KILL_RESET_CODE must be set to a private value of at least 12 characters")
        if problems:
            raise SettingsError("Invalid .env settings: " + "; ".join(problems))

    @property
    def log_dir(self) -> Path:
        return self.root / "logs"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"


def load_settings(root: Path) -> LiveSettings:
    if load_dotenv is not None:
        load_dotenv(root / ".env")
    login = _env("MT5_LOGIN")
    if login and not login.isdigit():
        raise SettingsError("MT5_LOGIN must be the numeric account number")
    return LiveSettings(
        login=int(login) if login else None,
        password=_env("MT5_PASSWORD"),
        server=_env("MT5_SERVER"),
        terminal_path=_env("MT5_PATH"),
        symbol=_env("MT5_SYMBOL"),
        timeframe=_env("BOT_TIMEFRAME", "15m") or "15m",
        risk_per_trade=_float("BOT_RISK_PER_TRADE", 0.005),
        max_spread_points=_float("BOT_MAX_SPREAD_POINTS", 60.0),
        daily_loss_limit=_float("KILL_DAILY_LOSS", 0.02),
        max_drawdown_limit=_float("KILL_MAX_DRAWDOWN", 0.10),
        kill_reset_code=_env("KILL_RESET_CODE"),
        allow_live=_env("ALLOW_LIVE").lower() in {"1", "true", "yes"},
        telegram_token=_env("TELEGRAM_BOT_TOKEN"),
        telegram_chat_id=_env("TELEGRAM_CHAT_ID"),
        discord_webhook=_env("DISCORD_WEBHOOK_URL"),
        root=root,
    )
