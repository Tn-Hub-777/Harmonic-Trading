import pandas as pd

from trading.report import TrialRegistry, deflated_sharpe, evaluate_gates, summarize


def test_dsr_penalises_many_trials():
    one = deflated_sharpe(0.08, 1000, 0.0, 3.0, 1, 0.0)
    many = deflated_sharpe(0.08, 1000, 0.0, 3.0, 100, 0.002)
    assert 0 <= many < one <= 1


def test_summary_and_gates_empty():
    s = summarize(pd.DataFrame(), 1000, "2024-01-01", "2024-12-31")
    g = evaluate_gates(s, 0.0, 0.0)
    assert s["trades"] == 0 and not g["passed"]


def test_trial_registry(tmp_path):
    reg = TrialRegistry(tmp_path / "t.jsonl")
    reg.record("a", {}, 0.01, "dev")
    reg.record("b", {}, 0.03, "dev")
    reg.record("a", {}, 0.02, "dev")
    n, var = reg.stats("dev")
    assert n == 2 and var > 0
    assert reg.holdout_uses() == 0
