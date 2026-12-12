# Security and reliability audit — 2026-12-12

This is the second pass over the whole system after the first rebuild. The dependency scan (`pip-audit -r requirements.txt`) found no known vulnerabilities. A code scan found no `eval`, `exec`, pickle loading or `shell=True`. Network access is limited to HTTPS alerts that you configure yourself.

## Findings and fixes

| # | Area | Finding | Severity | Fix |
|---|------|---------|----------|-----|
| 1 | Kill switch | `reset-kill` without `--equity` left the old peak in place, so the switch **re-latched on the very next poll** | High | The reset re-bases the peak on the next equity reading (`rebase_pending`) |
| 2 | Kill switch | A corrupt `risk_state.json` crashed the bot. A naive fix would have reset it to "all clear" | High | Falls back to backups, then **fails closed** (latched) and audits the recovery |
| 3 | Kill switch | A missing tick reset the trading day to `"unknown"`, which wiped the daily-loss baseline | Medium | The day only rolls on a real server date |
| 4 | Kill switch | The reset code was compared with `==` and could only be passed on the command line, so it ended up in shell history | Low | `hmac.compare_digest`; you're prompted for the code when `--code` is omitted |
| 5 | Execution | Two bot processes (Task Scheduler plus a manual run) would **double every order** | High | Single-instance OS file lock (`state/bot.lock`) |
| 6 | Execution | Nothing confirmed a "done" order actually produced a position with SL/TP | High | Post-trade verification. A missing SL is re-applied; if that fails, the position is **rolled back** (closed) and an alert is sent |
| 7 | Execution | A position of ours without a stop loss, e.g. one adopted after a crash, stayed unprotected | High | SL protection runs every poll: restore the intended SL, or close the position |
| 8 | Execution | There was no broker-side pre-check, so margin, stops-level or volume errors only surfaced as rejected orders | Medium | `order_check` before `order_send`; the broker's minimum stop distance is enforced |
| 9 | Execution | Trades closed by the broker (SL/TP hit or manual close) were never recorded | Medium | Positions are reconciled every poll, and closing deals (price, profit, reason) go to the audit log |
| 10 | Execution | A stale last closed bar was not detected when ticks kept flowing | Medium | Bar age is checked against the tick clock |
| 11 | Execution | The terminal's "Algo Trading" switch being off produced repeated rejections | Low | Checked before each entry and audited as the skip reason |
| 12 | Execution | Dry runs shared live risk state with real runs | Medium | Dry runs use `state/dry_run/` and `logs/audit_dry_run.jsonl` |
| 13 | State | `bot_state.json` and the heartbeat were written non-atomically; a crash mid-write corrupted them and caused a restart loop | Medium | Atomic write (temp file, fsync, replace) with 3 rolling backups |
| 14 | Supervisor | Safety refusals (real account without gates, bad `.env`) were retried every 30 s forever | Low | They exit with code 2, and `run_bot.ps1` stops instead of restarting |
| 15 | Secrets | `LiveSettings` repr included the password and tokens. Log lines and alert errors could contain the Telegram token or webhook URL | High | Secret fields use `repr=False`; a redaction filter covers all logs, audit records and alert errors |
| 16 | Secrets | `.env.*` variants and `.claude/settings.local.json` were not gitignored | Low | Added to `.gitignore` |
| 17 | Config | `.env` values were unchecked. A typo such as `BOT_RISK_PER_TRADE=0.5` would risk 50% per trade | High | Validation with hard caps that `.env` cannot exceed: risk ≤ 2%/trade, daily loss ≤ 10%, drawdown ≤ 50%. A private reset code of 12+ characters is required |
| 18 | Research | The holdout could be re-run until it passed (p-hacking), and the gates file was silently overwritten | High | A second holdout run is refused unless `--allow-holdout-reuse`. The gates file records the use number, and the live guard rejects a reused holdout. Previous verdicts are archived |
| 19 | Research | A holdout run on truncated data (`--max-rows`) could produce passing gates | Medium | Truncated holdouts can never pass |
| 20 | Research | The trial key ignored `--max-rows`, and one torn line in `trials.jsonl` hid every trial | Low | `max_rows` added to the key; unreadable lines are skipped |
| 21 | Research | `profit_factor = inf` produced non-standard JSON (`Infinity`) | Low | Reported as a finite sentinel value (999) instead |
| 22 | Provenance | Nothing recorded which code, data or settings produced a result or a trade | Medium | Audit records carry the git commit, dirty flag, source SHA-256, data file SHA-256, settings (without secrets) and strategy parameters |

## Audit trail

Everything is written to append-only, **SHA-256 hash-chained** JSONL files. Every record has a mandatory `reason`. Editing, deleting or re-ordering any line breaks the chain, and `python main.py audit-verify` will report it.

| File | Written by | Contents |
|------|-----------|----------|
| `logs/audit.jsonl` | live bot, operator commands | start (code/settings/account), start refusals, every signal decision with all pre-trade checks, order submit/result/verify, rollbacks, SL restorations, time stops, kill-switch events, broker-side closes, position adoption, state recovery, kill resets, flatten, state restores |
| `logs/audit_dry_run.jsonl` | dry runs | same as above, nothing sent |
| `logs/audit_watchdog.jsonl` | watchdog | start, heartbeat stale, recovery |
| `artifacts/research_audit.jsonl` | backtest / sweep / research | parameters, data hash, results, gate verdict, holdout use number, refusals |

## Rollback layers

1. **Kill switch.** Flattens and blocks entries; latches on drawdown; fails closed if its state is unreadable.
2. **Post-trade verification.** Wrong or missing SL leads to a fix or a close. An oversized volume leads to a close.
3. **SL protection on every poll** for any position the bot owns.
4. **`python main.py flatten --reason "..." --yes`.** Emergency close of every bot position, audited.
5. **State backups.** Every state file keeps 3 previous versions; a corrupt load falls back to them automatically.
6. **State snapshots.** One is taken at every bot start. `state-snapshots` lists them and `state-restore <name> --reason "..."` restores one (refused while the bot is running; the current state is snapshotted first).
7. **Go-live verdicts.** Previous `go_live_gates.json` files are archived with a timestamp.
8. **Code.** Every start records the git commit. To roll back, stop the bot, `git checkout <commit>`, and start it again.

## Still out of scope

- **Credential storage.** Credentials are kept in plaintext in `.env`, protected only by Windows file permissions. Use a dedicated demo account, and don't reuse passwords.
- **The leaked password.** The old demo password in public git history still needs to be rotated by you.
- **No real-terminal test.** The live path is tested against a simulated MT5, not a real terminal, because MT5 is not installed on the development machine.
