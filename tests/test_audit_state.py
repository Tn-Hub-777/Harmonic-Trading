import json
import logging

import pytest

from trading.audit import AuditLog, make_redactor, verify_audit_log
from trading.instance_lock import InstanceLock, InstanceLockError
from trading.statestore import list_snapshots, load_json, restore_snapshot, save_json, snapshot_dir


def test_audit_chain_detects_edit_delete_and_reorder(tmp_path):
    path = tmp_path / "a.jsonl"
    log = AuditLog(path, "test")
    for i in range(5):
        log.record("evt", f"reason {i}", i=i)
    assert verify_audit_log(path) == (True, 5, "5 records verified, chain intact")
    # Continue after reopening
    AuditLog(path, "test").record("evt", "after reopen")
    assert verify_audit_log(path)[0]

    lines = path.read_text().splitlines()
    edited = lines.copy()
    rec = json.loads(edited[2]); rec["data"]["i"] = 99; edited[2] = json.dumps(rec)
    path.write_text("\n".join(edited) + "\n")
    assert not verify_audit_log(path)[0]

    path.write_text("\n".join(lines[:2] + lines[3:]) + "\n")
    assert "sequence" in verify_audit_log(path)[2]

    path.write_text("\n".join([lines[1], lines[0]] + lines[2:]) + "\n")
    assert not verify_audit_log(path)[0]


def test_audit_requires_reason_and_redacts(tmp_path):
    log = AuditLog(tmp_path / "a.jsonl", "test", redact=make_redactor(["hunter2-password"]))
    with pytest.raises(ValueError):
        log.record("evt", "  ")
    rec = log.record("evt", "login with hunter2-password", note="pw=hunter2-password")
    text = (tmp_path / "a.jsonl").read_text()
    assert "hunter2" not in text and rec["data"]["note"] == "pw=***REDACTED***"


def test_logging_redaction(tmp_path):
    from live.journal import RedactingFilter
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "token %s", ("abcd-secret-token",), None)
    RedactingFilter(make_redactor(["abcd-secret-token"])).filter(record)
    assert "abcd" not in record.getMessage()


def test_alert_errors_do_not_leak_token():
    from live.alerts import Alerter
    a = Alerter(telegram_token="123:SECRETTOKEN", telegram_chat_id="1")
    assert "SECRETTOKEN" not in a._redact("failed https://api.telegram.org/bot123:SECRETTOKEN/sendMessage")


def test_statestore_backup_fallback(tmp_path):
    path = tmp_path / "s.json"
    save_json(path, {"v": 1})
    save_json(path, {"v": 2})
    path.write_text("{corrupt")
    obj, source = load_json(path)
    assert obj == {"v": 1} and source == "bak1"
    for f in tmp_path.glob("s.json*"):
        f.write_text("{corrupt")
    assert load_json(path) == (None, "corrupt")
    assert load_json(tmp_path / "missing.json") == (None, "missing")


def test_snapshot_and_restore(tmp_path):
    save_json(tmp_path / "bot_state.json", {"v": 1})
    snap = snapshot_dir(tmp_path, "test")
    save_json(tmp_path / "bot_state.json", {"v": 2})
    restore_snapshot(tmp_path, snap.name)
    assert json.loads((tmp_path / "bot_state.json").read_text()) == {"v": 1}
    assert any("pre_restore" in s.name for s in list_snapshots(tmp_path))
    with pytest.raises(FileNotFoundError):
        restore_snapshot(tmp_path, "../../etc")


def test_instance_lock(tmp_path):
    with InstanceLock(tmp_path / "bot.lock"):
        with pytest.raises(InstanceLockError):
            InstanceLock(tmp_path / "bot.lock").acquire()
    InstanceLock(tmp_path / "bot.lock").acquire().release()


def test_watchdog_audits_stale_and_recovery(tmp_path):
    from live.alerts import Alerter
    from live.watchdog import run_watchdog
    from trading.statestore import save_json
    from datetime import datetime, timezone
    hb = tmp_path / "hb.json"
    audit = AuditLog(tmp_path / "w.jsonl", "watchdog")
    run_watchdog(hb, Alerter(), poll_seconds=0, breaches_before_alert=2, audit=audit, max_polls=3)
    save_json(hb, {"ts": datetime.now(timezone.utc).isoformat()})
    run_watchdog(hb, Alerter(), poll_seconds=0, breaches_before_alert=2, audit=audit, max_polls=1)
    events = [r["event"] for r in audit.tail(10)]
    assert "heartbeat_stale" in events
    assert verify_audit_log(tmp_path / "w.jsonl")[0]
