"""Optional Telegram / Discord alerts with per-key debounce (ml4t monitoring-alerting)."""
from __future__ import annotations

import json
import logging
import time
import urllib.parse
import urllib.request

log = logging.getLogger(__name__)


class Alerter:
    def __init__(self, telegram_token: str = "", telegram_chat_id: str = "", discord_webhook: str = "",
                 debounce_seconds: float = 900.0) -> None:
        self.telegram_token = telegram_token
        self.telegram_chat_id = telegram_chat_id
        self.discord_webhook = discord_webhook
        self.debounce_seconds = debounce_seconds
        self._last: dict[str, float] = {}

    @property
    def enabled(self) -> bool:
        return bool((self.telegram_token and self.telegram_chat_id) or self.discord_webhook)

    def send(self, level: str, message: str, key: str | None = None) -> bool:
        key = key or message
        now = time.monotonic()
        if key in self._last and now - self._last[key] < self.debounce_seconds:
            return False
        self._last[key] = now
        text = f"[{level}] XAUUSD bot: {message}"
        log.log(logging.ERROR if level in {"CRITICAL", "HALT"} else logging.WARNING, text)
        if not self.enabled:
            return False
        if self.discord_webhook and not self.discord_webhook.startswith("https://"):
            log.warning("DISCORD_WEBHOOK_URL must be https - alert not sent")
            return False
        try:
            if self.telegram_token and self.telegram_chat_id:
                data = urllib.parse.urlencode({"chat_id": self.telegram_chat_id, "text": text}).encode()
                urllib.request.urlopen(f"https://api.telegram.org/bot{self.telegram_token}/sendMessage",
                                       data=data, timeout=10)
            if self.discord_webhook:
                req = urllib.request.Request(self.discord_webhook, data=json.dumps({"content": text}).encode(),
                                             headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=10)
            return True
        except Exception as exc:  # alerting must never crash the bot
            log.warning("Alert delivery failed: %s", self._redact(str(exc)))
            return False

    def _redact(self, text: str) -> str:
        for secret in (self.telegram_token, self.discord_webhook):
            if secret:
                text = text.replace(secret, "***REDACTED***")
        return text
