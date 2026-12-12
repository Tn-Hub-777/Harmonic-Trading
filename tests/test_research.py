import json

import numpy as np
import pandas as pd
import pytest

from trading.audit import verify_audit_log
from trading.research import HoldoutReuseError, run_backtest


@pytest.fixture
def data_dir(tmp_path):
    rng = np.random.default_rng(3)
    n = 12000
    close = 1800 + np.cumsum(rng.normal(0, 1.5, n))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(0, 1, n)
    low = np.minimum(open_, close) - rng.uniform(0, 1, n)
    times = pd.date_range("2023-01-02", periods=n, freq="15min")
    df = pd.DataFrame({"<DATE>": times.strftime("%Y.%m.%d"), "<TIME>": times.strftime("%H:%M:%S"),
                       "<OPEN>": open_.round(2), "<HIGH>": high.round(2), "<LOW>": low.round(2),
                       "<CLOSE>": close.round(2), "<TICKVOL>": 100, "<VOL>": 0, "<SPREAD>": 20})
    d = tmp_path / "data"
    d.mkdir()
    df.to_csv(d / "xauusd_m15.csv", sep="\t", index=False)
    return d


def test_holdout_single_use_and_audit(tmp_path, data_dir):
    out = tmp_path / "artifacts"
    r = run_backtest(data_dir, out, "15m", dataset="holdout", reason="first holdout")
    gates = json.loads((out / "go_live_gates.json").read_text())
    assert gates["holdout_use_number"] == 1 and len(gates["data"]["sha256"]) == 64
    with pytest.raises(HoldoutReuseError):
        run_backtest(data_dir, out, "15m", dataset="holdout")
    run_backtest(data_dir, out, "15m", dataset="holdout", allow_holdout_reuse=True)
    gates2 = json.loads((out / "go_live_gates.json").read_text())
    assert gates2["holdout_use_number"] == 2
    assert list(out.glob("go_live_gates.*Z.json")), "previous verdict archived"
    ok, n, _ = verify_audit_log(out / "research_audit.jsonl")
    assert ok and n == 3  # backtest, refused, backtest
    assert r["summary"]["trades"] >= 0


def test_truncated_holdout_never_passes(tmp_path, data_dir):
    out = tmp_path / "artifacts"
    run_backtest(data_dir, out, "15m", dataset="holdout", max_rows=5000)
    assert json.loads((out / "go_live_gates.json").read_text())["passed"] is False


def test_live_guard_refuses_reused_holdout(tmp_path):
    from live.runner import LiveGuardError, check_account_guard
    from live.settings import LiveSettings
    gates = tmp_path / "g.json"
    gates.write_text(json.dumps({"passed": True, "timeframe": "15m", "holdout_use_number": 2}))
    with pytest.raises(LiveGuardError):
        check_account_guard(False, LiveSettings(allow_live=True, root=tmp_path), gates)
