import sqlite3
from datetime import date
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from prometheus.execution.paper_trader import PaperTrader
from prometheus.main import Prometheus
from prometheus.risk.manager import RiskManager


def _create_ledger_db(db_path, today_str: str) -> None:
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE paper_trades (
            trade_id TEXT,
            entry_time TEXT,
            net_pnl REAL,
            gross_pnl REAL,
            tier TEXT
        )
        """
    )
    # Historical live-eligible trades (+301.86 total)
    c.execute("INSERT INTO paper_trades VALUES ('L1', '2026-11-17 11:16:00', 146.50, 231.88, 'B')")
    c.execute("INSERT INTO paper_trades VALUES ('L2', '2026-11-19 13:33:00', 155.36, 240.51, 'S')")
    # Today's trades: 1 Tier B (+403.42) + 3 Tier C (+241.61 quarantined)
    c.execute("INSERT INTO paper_trades VALUES ('T1', ?, 22.91, 122.52, 'C')", (f"{today_str} 09:58:25",))
    c.execute("INSERT INTO paper_trades VALUES ('T2', ?, 1056.80, 1213.40, 'C')", (f"{today_str} 10:13:15",))
    c.execute("INSERT INTO paper_trades VALUES ('T3', ?, 403.42, 503.17, 'B')", (f"{today_str} 10:43:59",))
    c.execute("INSERT INTO paper_trades VALUES ('T4', ?, -838.10, -757.76, 'C')", (f"{today_str} 11:29:22",))
    conn.commit()
    conn.close()


def _make_app(stale_capital: float = 100301.86) -> Prometheus:
    app = Prometheus.__new__(Prometheus)
    app.mode = "paper"
    app._baseline_capital = 100000.0
    app.initial_capital = stale_capital
    app.capital = stale_capital
    app.risk = RiskManager({"max_daily_loss": 3000.0, "drawdown_halt_pct": 100.0}, stale_capital)
    app.broker = PaperTrader(initial_capital=stale_capital)
    app._paper_capture = SimpleNamespace(
        enabled=True,
        open_positions_view=lambda: [],
        stats=lambda: SimpleNamespace(total_pnl=0.0),
    )

    dummy_ma = MagicMock()
    dummy_ma.get_summary_table.return_value = [
        {
            "label": "paper_100k",
            "initial": 100000.0,
            "equity": 100000.0,
            "trades": 0,
            "open_positions": 0,
            "win_rate": 0.0,
            "pnl": 0.0,
            "return_pct": 0.0,
        }
    ]
    dummy_stack = MagicMock()
    dummy_stack.risk._halted = False
    dummy_stack.get_summary.return_value = dummy_ma.get_summary_table.return_value[0]
    dummy_ma.stacks = {"paper_100k": dummy_stack}
    app.multi_account = dummy_ma

    app.dashboard = MagicMock()
    app.store = MagicMock()
    app._get_intraday_guardrail_audit_line = lambda: "Active"

    sent_summaries = []
    sent_messages = []
    tg = MagicMock()
    tg.alert_daily_summary.side_effect = lambda s: sent_summaries.append(s)
    tg.send_message.side_effect = lambda m: sent_messages.append(m)
    tg._summaries = sent_summaries
    tg._messages = sent_messages
    app.telegram = tg
    return app


def test_send_daily_summary_syncs_live_capital_costs_and_suppresses_phantom_multi_account(tmp_path):
    today_str = date.today().strftime("%Y-%m-%d")
    db_path = tmp_path / "live_ledger.sqlite"
    _create_ledger_db(db_path, today_str)

    app = _make_app(stale_capital=100301.86)
    recorded_rows = []
    real_connect = sqlite3.connect

    def _mock_connect(path, *args, **kwargs):
        return real_connect(db_path)

    with patch("sqlite3.connect", side_effect=_mock_connect), \
         patch("prometheus.papertrade.metrics.record_daily_performance", side_effect=lambda **kw: recorded_rows.append(kw)):
        app._send_daily_summary()

    assert len(app.telegram._summaries) == 1
    s = app.telegram._summaries[0]
    assert s["daily_pnl"] == pytest.approx(403.42)
    assert s["gross_pnl"] == pytest.approx(503.17)
    assert s["total_costs"] == pytest.approx(99.75)
    assert s["total_trades"] == 1
    assert s["winning_trades"] == 1
    assert s["equity"] == pytest.approx(100705.28)
    assert s["tier_c_trades"] == 3
    assert s["tier_c_pnl"] == pytest.approx(241.61)

    # Capital synced everywhere on live app instance
    assert app.capital == pytest.approx(100705.28)
    assert app.risk.current_capital == pytest.approx(100705.28)
    assert app.broker.available_cash == pytest.approx(100705.28)

    # Multi-account phantom EOD message must NOT be sent when LivePaperCapture is sole engine
    assert app.telegram._messages == []
    app.multi_account.record_all_equity.assert_not_called()

    # Daily CSV/MD ledger call must receive updated capital 100705.28 (not stale 100301.86)
    assert len(recorded_rows) == 1
    assert recorded_rows[0]["capital"] == pytest.approx(100705.28)
    assert recorded_rows[0]["live_capital"] == pytest.approx(100705.28)


def test_restore_equity_state_prevents_stale_snapshot_rollback(tmp_path):
    today_str = date.today().strftime("%Y-%m-%d")
    db_path = tmp_path / "live_ledger.sqlite"
    _create_ledger_db(db_path, today_str)

    app = _make_app(stale_capital=100705.28)
    app.multi_account = None
    # Simulate stale equity_primary snapshot left over from previous day/evening
    app.store.load_equity_snapshot.return_value = {
        "equity": 100301.86,
        "peak": 18107.40,
        "total_costs": 366.22,
        "daily_pnl": 0.0,
        "pnl_date": today_str,
    }
    real_connect = sqlite3.connect

    with patch("sqlite3.connect", side_effect=lambda *a, **k: real_connect(db_path)):
        app._restore_equity_state()

    assert app.capital == pytest.approx(100705.28)
    assert app.risk.current_capital == pytest.approx(100705.28)
    assert app.risk.peak_capital == pytest.approx(100705.28)
    assert app.broker.available_cash == pytest.approx(100705.28)


def test_on_paper_capture_trade_closed_ignores_tier_c_and_syncs_tier_b(tmp_path):
    today_str = date.today().strftime("%Y-%m-%d")
    db_path = tmp_path / "live_ledger.sqlite"
    _create_ledger_db(db_path, today_str)

    app = _make_app(stale_capital=100301.86)
    app._persist_equity_state = MagicMock()
    real_connect = sqlite3.connect

    # Tier C close must NOT mutate live capital or persist snapshot
    app._on_paper_capture_trade_closed(SimpleNamespace(tier="C", net_pnl=1056.80))
    assert app.capital == pytest.approx(100301.86)
    app._persist_equity_state.assert_not_called()

    # Tier B close MUST sync live capital immediately and persist
    with patch("sqlite3.connect", side_effect=lambda *a, **k: real_connect(db_path)):
        app._on_paper_capture_trade_closed(SimpleNamespace(tier="B", net_pnl=403.42))

    assert app.capital == pytest.approx(100705.28)
    assert app.risk.current_capital == pytest.approx(100705.28)
    app._persist_equity_state.assert_called_once()


def test_tg_commands_sync_live_capital_and_suppress_phantom_paper_100k(tmp_path):
    today_str = date.today().strftime("%Y-%m-%d")
    db_path = tmp_path / "live_ledger.sqlite"
    _create_ledger_db(db_path, today_str)

    app = _make_app(stale_capital=100301.86)
    real_connect = sqlite3.connect

    with patch("sqlite3.connect", side_effect=lambda *a, **k: real_connect(db_path)):
        pnl_out = app._tg_cmd_pnl()
        status_out = app._tg_cmd_status()
        check_out = app._tg_cmd_checkpapertrade()

    assert "Rs +403.42" in pnl_out
    assert "Portfolio:  <code>Rs 100,705</code>" in pnl_out
    assert "paper_100k" not in pnl_out

    assert "MULTI-ACCOUNT" not in status_out
    assert "paper_100k" not in status_out
    assert "Capital:    <code>Rs 100,705</code>" in status_out

    assert "Accounts:   <code>1</code>" in check_out
    assert "paper_100k" not in check_out
    assert "Capital:    <code>Rs 100,705</code>" in check_out
