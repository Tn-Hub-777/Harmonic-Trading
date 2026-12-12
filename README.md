# Harmonic-Trading (XAUUSD)

Harmonic-pattern (Gartley, Bat, Butterfly, Crab) strategy for gold. It includes:
- an **honest backtester**: no look-ahead, real fills, spread, slippage, swap and lot sizing
- **overfitting controls**: trial registry, Deflated Sharpe, sensitivity sweep and an untouched holdout
- a **MetaTrader 5 bot** that runs unattended behind a hard kill switch

The backtester and the live bot run **the same strategy class** (`trading/strategy.py`).

> **Risk disclaimer.** This is software, not financial advice. Past results don't predict future results. Leveraged gold CFDs can lose money quickly, sometimes more than you expect. The bot refuses real-money accounts until the holdout go-live gates pass **and** you set `ALLOW_LIVE=true`. Run it on a demo account for at least 4 weeks first.

## Current honest result

On 15m, development data (2004–2021):

| Metric | Value |
|---|---|
| Trades | 72 |
| Profit factor | about 1.1 |
| Sharpe | about 0.1 |
| Go-live gates | **fail** |

The strategy, as configured, has **no demonstrated edge**. The old README's numbers came from a backtest that looked at future bars and ignored costs. Use `sweep` and the holdout workflow below before thinking about real money.

## Layout

| Path | What it is |
|---|---|
| `harmonic/` | Causal swing detection, Fibonacci rules, PRZ, stops/targets |
| `trading/` | Data loading/validation, strategy, backtester, sizing, report/gates |
| `live/` | MT5 client, live runner, kill switch, alerts, watchdog, journal |
| `adaptive_trading/` | Legacy neural-net + bandit research pipeline (opt-in, `main.py research`) |
| `tests/` | pytest suite, including look-ahead regression tests and a fake MT5 |
| `scripts/` | PowerShell supervisor and Task Scheduler installer |
| `.claude/skills/ml4t-*` | ml4t methodology skills used to audit and build this |

## Setup (Windows)

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env      # then edit .env
.venv\Scripts\python -m pytest
```

**Data:** export bars from MT5 into `data/` (they are gitignored because they're large):
1. In MT5, open the History Center (F2) or right-click a chart and choose *Export Bars*.
2. Save XAUUSD M5, M15 and H1 as `xauusd_m5.csv`, `xauusd_m15.csv` and `xauusd_h1.csv`.

Timestamps are broker server time. By default they are converted to UTC assuming "New York close" server time (UTC+2, or UTC+3 during US DST), like most brokers.

## Research workflow (ml4t)

```powershell
.venv\Scripts\python main.py backtest --timeframe 15m                 # dev data (first 80%)
.venv\Scripts\python main.py sweep --timeframe 15m                    # parameter grid, dev only
.venv\Scripts\python main.py backtest --timeframe 15m --holdout <params>   # ONCE, when you're done tuning
```

**Execution model:**
- A signal is known at the **close** of the bar that confirms the D pivot; the fill happens at the **next bar's open**.
- Longs pay the bar's spread. If stop and target are hit in the same bar, the stop counts.
- Gaps fill at the open.
- Trades smaller than 0.01 lot are skipped, never rounded up.

**Costs:**
- Spread is the per-bar MT5 value, with a floor of 5 points.
- Slippage is 5 points per fill.
- Swap is −40/+10 USD per lot per night, with a triple charge on Wednesday.
- Commission is set with `--commission`.
- Every report also reruns the backtest at 0×, 2× and 3× costs.

**Overfitting controls:**
- Every configuration you run is appended to `artifacts/trials.jsonl`.
- The Deflated Sharpe penalises the number of trials you have tried.
- Sweep robustness is the share of parameter combinations with Sharpe > 0. Aim for more than 60% (a plateau), not a single best peak.

**Go-live gates** (`trading/report.py`), all of which must pass on the holdout:
- at least 100 trades
- net Sharpe ≥ 0.5
- MaxDD ≤ 20%
- DSR ≥ 0.95
- cost safety margin ≥ 2×
- profit factor ≥ 1 at 2× costs

A holdout run writes `artifacts/go_live_gates.json`.

Other commands:
- `python main.py scan --timeframe 1h` exports detected patterns to CSV.
- `python main.py research ...` runs the legacy NN/bandit pipeline. Its results are in R units with no costs, so treat it as research only.

## Running the bot

1. Install MT5, log in to a **demo** account, and enable *Tools → Options → Expert Advisors → Allow algorithmic trading*.
2. Fill in `.env`: `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER`, `BOT_TIMEFRAME`, the risk settings, `KILL_RESET_CODE`, and optionally Telegram/Discord alerts.
3. Dry run, which logs what it would trade and sends nothing:
   ```powershell
   .venv\Scripts\python main.py live --dry-run
   ```
4. Demo trading:
   ```powershell
   .venv\Scripts\python main.py live
   ```
5. Run in the background at logon, with automatic restarts:
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\install_tasks.ps1
   ```
   ```powershell
   Start-ScheduledTask -TaskName HarmonicBot
   ```
   ```powershell
   Start-ScheduledTask -TaskName HarmonicBotWatchdog
   ```
6. Check on it:
   ```powershell
   .venv\Scripts\python main.py status
   ```
   Logs are in `logs/bot.log`, and every order, fill, skip and halt is recorded in `logs/journal.jsonl`.

**What the bot does each poll (every 10 s):**
1. Reconnects if needed.
2. Updates the kill switch.
3. Checks the feed: if ticks haven't advanced for 3 minutes, it opens nothing new.
4. Applies the time stop to open positions.
5. On each newly **closed** bar, runs the strategy. If a fresh pattern was confirmed and every check passes, it sends a market order with SL and TP.

The pre-trade checks are: kill switch, no open position, spread ≤ `BOT_MAX_SPREAD_POINTS`, R:R at market ≥ minimum, and lot size ≥ the broker minimum.

**Kill switch** (`live/risk.py`):
- A daily loss of `KILL_DAILY_LOSS` or more flattens positions and stops new entries for the rest of the server day.
- A drawdown from peak of `KILL_MAX_DRAWDOWN` or more flattens positions and **latches**. The latch survives restarts.

Clear a latch only after you've reviewed what happened:
```powershell
.venv\Scripts\python main.py reset-kill --code <KILL_RESET_CODE>
```
Run a fire drill on demo before relying on it: temporarily set `KILL_DAILY_LOSS=0.001`.

**Real-money latch:** a non-demo account is refused unless `ALLOW_LIVE=true` **and** `artifacts/go_live_gates.json` shows `passed: true` for the same timeframe.

**Uptime:**
- Your PC must stay awake (`powercfg /change standby-timeout-ac 0`), and MT5 must stay open and logged in.
- For a reliable 24/5 setup, use a Windows VPS near your broker's server.
- Install MT5 and this repo on the VPS, then run `install_tasks.ps1` there.

## Audit trail and rollback

Every decision is written with a reason to a hash-chained audit log. This covers each signal taken or skipped (with every pre-trade check), each order, verification, rollback, kill-switch event, broker-side close and operator action.

| Log | What it records |
|---|---|
| `logs/audit.jsonl` | Live bot and operator actions |
| `logs/audit_dry_run.jsonl` | Dry runs |
| `logs/audit_watchdog.jsonl` | Watchdog |
| `artifacts/research_audit.jsonl` | Backtests and sweeps |

```powershell
.venv\Scripts\python main.py audit-verify
```
```powershell
.venv\Scripts\python main.py flatten --reason "manual emergency stop" --yes
```
```powershell
.venv\Scripts\python main.py state-snapshots
```
```powershell
.venv\Scripts\python main.py state-restore <snapshot> --reason "roll back after bad restart"
```
```powershell
.venv\Scripts\python main.py reset-kill --reason "reviewed drawdown, resuming on demo"
```

`audit-verify` detects any edited, deleted or reordered record. `flatten` closes every bot position. `state-snapshots` lists the snapshots taken at each bot start. `reset-kill` prompts for `KILL_RESET_CODE`.

Rollback layers:
- After every order, the bot checks that the position exists with SL/TP. If the SL is missing it is re-applied, or the position is closed.
- Positions without a stop loss are protected every poll.
- State files are written atomically with 3 backups. A corrupt risk state **fails closed**.
- Only one bot instance can run at a time.
- Bad `.env` values are refused, with hard caps: at most 2% risk per trade, 10% daily loss and 50% drawdown.

See [AUDIT.md](AUDIT.md) for the full list of findings and fixes.

## Security

An MT5 demo password was committed in earlier history (commit `11958b3` and before). **Change that account's password.**
- Credentials now live only in `.env`, which is gitignored.
- They are redacted from all logs, audit records and alerts.
- Dependencies are checked with `pip-audit -r requirements.txt`.
