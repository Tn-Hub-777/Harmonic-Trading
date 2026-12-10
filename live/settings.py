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
    return float(raw) if raw else default


@dataclass(slots=True)
class LiveSettings:
    login: int | None = None
    password: str = ""
    server: str = ""
    terminal_path: str = ""
    symbol: str = ""
    timeframe: str = "15m"
    risk_per_trade: float = 0.005
    max_spread_points: float = 60.0
    daily_loss_limit: float = 0.02
    max_drawdown_limit: float = 0.10
    kill_reset_code: str = ""
    allow_live: bool = False
    telegram_token: str = ""
    telegram_chat_id: str = ""
    discord_webhook: str = ""
    magic: int = 770021
    deviation_points: int = 30
    poll_seconds: float = 10.0
    stale_feed_seconds: float = 180.0
    lookback_bars: int = 3000
    root: Path = field(default_factory=lambda: Path.cwd())

    @property
    def state_dir(self) -> Path:
        return self.root / "state"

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
