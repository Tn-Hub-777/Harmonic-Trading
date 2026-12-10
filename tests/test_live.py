import json
from types import SimpleNamespace

import pandas as pd
import pytest

from live.mt5_client import MT5Client, MT5Error
from live.risk import KillSwitch
from live.runner import LiveBot, LiveGuardError, check_account_guard
from live.settings import LiveSettings
from trading.strategy import StrategyConfig

from .conftest import path_to_bars
from .fake_mt5 import FakeMT5


def _settings(tmp_path, **kw):
    base = dict(timeframe="15m", risk_per_trade=0.01, kill_reset_code="secret", poll_seconds=0, root=tmp_path,
                lookback_bars=500)
    base.update(kw)
    return LiveSettings(**base)


def _pattern_bars():
    # Gartley completes, confirmation bar is the LAST bar -> fresh signal.
    bars = path_to_bars([150, 100, 200, 138.2, 176.4, 121.4, 125.0], bars_per_leg=12)
    from trading.strategy import HarmonicStrategy
    sigs = HarmonicStrategy(StrategyConfig(), "15m").generate_signals(bars)
    assert sigs
    return bars.iloc[: sigs[0].bar_index + 1].reset_index(drop=True), sigs[0]


def _client(fake):
    return MT5Client(None, "", "", mt5_module=fake)


# ----------------------------------------------------------------- kill switch
def test_kill_switch_daily_halt_and_latch_persist(tmp_path):
    path = tmp_path / "risk.json"
    ks = KillSwitch(path, 0.02, 0.10)
    assert ks.update(10000, "2024-01-02") is None
    assert ks.update(9790, "2024-01-02") == "halt_day"
    assert not ks.allow_entry()[0]
    assert ks.update(9790, "2024-01-03") is None          # new day clears the daily halt
    assert ks.allow_entry()[0]
    assert ks.update(8900, "2024-01-03") == "latch"      # 11% below the 10000 peak
    reloaded = KillSwitch(path, 0.02, 0.10)              # survives restart
    assert reloaded.state.latched and not reloaded.allow_entry()[0]
    reloaded.update(12000, "2024-01-09")                 # equity recovery does NOT unlatch
    assert not reloaded.allow_entry()[0]
    assert not reloaded.reset("wrong", "secret")
    assert reloaded.reset("secret", "secret", 12000)
    assert reloaded.allow_entry()[0]


def test_kill_switch_reset_requires_configured_code(tmp_path):
    ks = KillSwitch(tmp_path / "r.json", 0.02, 0.1)
    ks.update(100, "d"); ks.update(80, "d")
    assert not ks.reset("", "")


# ---------------------------------------------------------------- demo guard
def test_guard_blocks_real_account_by_default(tmp_path):
    with pytest.raises(LiveGuardError):
        check_account_guard(False, _settings(tmp_path), tmp_path / "gates.json")


def test_guard_requires_passed_gates(tmp_path):
    gates = tmp_path / "gates.json"
    gates.write_text(json.dumps({"passed": False, "timeframe": "15m"}))
    with pytest.raises(LiveGuardError):
        check_account_guard(False, _settings(tmp_path, allow_live=True), gates)
    gates.write_text(json.dumps({"passed": True, "timeframe": "15m"}))
    check_account_guard(False, _settings(tmp_path, allow_live=True), gates)
    check_account_guard(True, _settings(tmp_path), gates)  # demo always allowed


# ------------------------------------------------------------------- client
def test_client_retries_and_detects_symbol():
    fake = FakeMT5(symbols=("XAUUSD.m",))
    fake.fail_init = 2
    c = _client(fake)
    c.connect(retries=3, backoff=0)
    assert c.resolve_symbol("") == "XAUUSD.m"
    with pytest.raises(MT5Error):
        bad = _client(FakeMT5()); bad.mt5.fail_init = 5; bad.connect(retries=2, backoff=0)


def test_closed_bars_shape():
    bars, _ = _pattern_bars()
    fake = FakeMT5(bars=bars)
    c = _client(fake); c.connect(); c.resolve_symbol("")
    out = c.closed_bars("15m", 100)
    assert {"close_time", "time_utc", "spread"} <= set(out.columns)
    assert out["time"].iloc[-1] == bars["time"].iloc[-1]


# --------------------------------------------------------------------- bot
def test_bot_sends_order_with_sl_tp_on_fresh_signal(tmp_path):
    bars, sig = _pattern_bars()
    fake = FakeMT5(bars=bars, equity=10000.0)
    fake.bid, fake.ask = sig.reference_price, sig.reference_price + 0.20
    bot = LiveBot(_settings(tmp_path), _client(fake))
    bot.start()
    assert bot.step() == "order_sent"
    order = fake.orders[-1]
    assert order["sl"] == round(sig.stop_loss, 2) and order["tp"] == round(sig.target, 2)
    assert order["type"] == fake.ORDER_TYPE_BUY and order["volume"] >= 0.01
    # Same closed bar again -> no duplicate order
    assert bot.step() == "idle"
    assert len(fake.orders) == 1
    journal = (tmp_path / "logs" / "journal.jsonl").read_text().splitlines()
    assert any('"event": "order"' in line for line in journal)


def test_bot_dry_run_sends_nothing(tmp_path):
    bars, sig = _pattern_bars()
    fake = FakeMT5(bars=bars)
    fake.bid, fake.ask = sig.reference_price, sig.reference_price + 0.2
    bot = LiveBot(_settings(tmp_path), _client(fake), dry_run=True)
    bot.start()
    assert bot.step() == "dry_run_order"
    assert fake.orders == []


def test_bot_respects_kill_switch_and_spread(tmp_path):
    bars, sig = _pattern_bars()
    fake = FakeMT5(bars=bars)
    fake.bid, fake.ask = sig.reference_price, sig.reference_price + 5.0  # 500 point spread
    bot = LiveBot(_settings(tmp_path, max_spread_points=60), _client(fake))
    bot.start()
    assert bot.step().startswith("skip:spread")

    bot2 = LiveBot(_settings(tmp_path / "b", kill_reset_code="x"), _client(FakeMT5(bars=bars)))
    bot2.kill.state.latched, bot2.kill.state.reason = True, "test"
    bot2.start()
    assert "latched" in bot2.step()


def test_bot_refuses_real_account(tmp_path):
    bars, _ = _pattern_bars()
    bot = LiveBot(_settings(tmp_path), _client(FakeMT5(bars=bars, trade_mode=2)))
    with pytest.raises(LiveGuardError):
        bot.start()


def test_bot_flattens_on_drawdown_latch(tmp_path):
    bars, _ = _pattern_bars()
    fake = FakeMT5(bars=bars, equity=10000.0)
    fake.open_positions = [SimpleNamespace(ticket=7, type=0, volume=0.1, magic=770021, time=fake.tick_time)]
    bot = LiveBot(_settings(tmp_path), _client(fake))
    bot.start()
    bot.step()
    fake.equity = 8500.0
    bot.bot_state["last_bar_time"] = None
    bot.step()
    assert bot.kill.state.latched
    assert any(o.get("position") == 7 for o in fake.orders)


def test_guard_rejects_parameter_mismatch(tmp_path):
    gates = tmp_path / "gates.json"
    passed_cfg = StrategyConfig(swing_window=5)
    gates.write_text(json.dumps({"passed": True, "timeframe": "15m", "strategy": passed_cfg.to_dict()}, default=list))
    s = _settings(tmp_path, allow_live=True)
    check_account_guard(False, s, gates, passed_cfg)
    with pytest.raises(LiveGuardError):
        check_account_guard(False, s, gates, StrategyConfig(swing_window=3))
