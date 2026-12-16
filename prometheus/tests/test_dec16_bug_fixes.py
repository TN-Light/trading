"""
Regression suite for Dec 16, 2026 forensic audit bug fixes:
1. BN/FN capital de-allocation enforcement at all production classify_signal_tier call sites
   and inside main._dispatch_multi_account / rank-1 routing (no Tier S/B equity leakage).
2. LivePaperCapture.poll_open_positions evaluates SL/Target exits immediately (eliminating
   the 180s exit/target blind spot) and fires _on_trade_closed + TradeRecorder.
3. PaperCapture + main._subscribe_position_ws_token strip ':expiry' cache keys so SENSEX
   subscribes on 'BFO' (not 'NFO') and subscribes WS tokens for paper positions.
4. TradeRecorder RLock prevents SQLite 'cannot commit - no transaction is active' across
   concurrent background threads.
5. Trailing stop calibration: NIFTY Tier S/B min_be_gain=8.0 and noise-cushion guard on
   SENSEX/BN profit locks preserve winning trend runners (Dec 16 4EA7B7 & FE98DF replays).
"""

import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from prometheus.data.price_micro_cache import MicroCacheEntry, get_shared_micro_cache
from prometheus.execution.position_monitor import PositionMonitor, TrailingState
from prometheus.paper_executor.live_bridge import CaptureConfig, LivePaperCapture
from prometheus.papertrade.fill_simulator import FillSimulator
from prometheus.papertrade.position_tracker import CostModel, PositionTracker
from prometheus.papertrade.recorder import TradeRecorder
from prometheus.papertrade.types import Direction, ExitReason, Position
from prometheus.signals.tier_classifier import classify_signal_tier
from prometheus.utils.indian_market import IST


class DictFeed:
    def __init__(self, prices=None):
        self.prices = prices if prices is not None else {}

    def get_ltp(self, instrument: str) -> float:
        return float(self.prices.get(instrument, 0.0))


def test_bn_directional_buying_enforced_to_tier_c_when_allocation_enabled():
    """BN directional option buying must classify as Tier C de-allocated with allocation flag."""
    bn_sig = {
        "symbol": "NIFTY BANK",
        "action": "BUY_PE",
        "strategy": "Golden_Setup",
        "strategy_type": "option_buying",
        "signal_score": 10.0,
        "bar_timestamp": "2026-12-16 10:15:00",
        "reasons": ["15M_ORB_Low_Breakout", "Session_VWAP_Bearish", "1H_Trend_Bearish", "Volume_Surge"],
        "net_gex": -3.6e9,
    }
    res = classify_signal_tier(bn_sig, enforce_instrument_allocation=True)
    assert res["tier"] == "C"
    assert res["is_live_eligible"] is False
    assert res["tier_name"] == "DEALLOCATED_ASSET_PAPER_ONLY"

    main_src = Path("prometheus/main.py").read_text(encoding="utf-8")
    # Every production classify_signal_tier invocation in main.py must enforce allocation
    assert "classify_signal_tier(cand, enforce_instrument_allocation=True)" in main_src
    assert "classify_signal_tier(pa_sig, enforce_instrument_allocation=True)" in main_src
    assert "classify_signal_tier(refined, enforce_instrument_allocation=True)" in main_src


def test_poll_open_positions_exits_target_and_sl_immediately(tmp_path):
    """F8DE07 regression: poll_open_positions must close at Target and Trailing SL without waiting 180s."""
    prices = {"SENSEX26D1783700PE": 307.05}
    feed = DictFeed(prices)
    closed_events = []

    cfg = CaptureConfig(
        enabled=True,
        csv_path=str(tmp_path / "ledger.csv"),
        sqlite_path=str(tmp_path / "ledger.sqlite"),
        enable_trailing=True,
    )
    cap = LivePaperCapture(config=cfg, ltp_source=feed, telegram=None)
    cap.add_close_listener(lambda t: closed_events.append(t))

    pos = Position(
        trade_id="PAPER-F8DE07-TEST",
        symbol="SENSEX",
        instrument="SENSEX26D1783700PE",
        underlying="SENSEX",
        direction=Direction.SHORT,
        quantity=20,
        entry_price=305.76,
        entry_time=datetime.now(IST) - timedelta(minutes=16),
        stop_loss=263.26,
        target=377.76,
        max_bars=16,
        strategy="Golden_Setup",
        tier="B",
        target_gain_pts=72.0,
    )
    cap._tracker.open_position(pos)

    # Spike to 397.00 (> target 377.76) on a fast 15s poll must trigger immediate TARGET close
    prices["SENSEX26D1783700PE"] = 397.00
    cap.poll_open_positions()

    assert len(cap._tracker.open_positions) == 0
    assert len(closed_events) == 1
    assert closed_events[0].exit_reason == ExitReason.TARGET
    assert closed_events[0].exit_price == pytest.approx(397.00)
    assert closed_events[0].net_pnl > 0

    with sqlite3.connect(cfg.sqlite_path) as con:
        rows = con.execute("SELECT trade_id, exit_reason FROM paper_trades").fetchall()
    assert rows == [("PAPER-F8DE07-TEST", "target")]

    # SL breach on fast poll must also exit immediately at LTP
    prices["NIFTY22DEC2625700PE"] = 160.0
    pos2 = Position(
        trade_id="PAPER-SL-TEST",
        symbol="NIFTY 50",
        instrument="NIFTY22DEC2625700PE",
        underlying="NIFTY",
        direction=Direction.SHORT,
        quantity=65,
        entry_price=155.33,
        entry_time=datetime.now(IST) - timedelta(minutes=5),
        stop_loss=157.33,
        target=179.33,
        breakeven_set=True,
        max_bars=16,
        strategy="Golden_Setup",
        tier="B",
    )
    cap._tracker.open_position(pos2)
    prices["NIFTY22DEC2625700PE"] = 156.90
    cap.poll_open_positions()

    assert len(cap._tracker.open_positions) == 0
    assert len(closed_events) == 2
    assert closed_events[1].exit_reason == ExitReason.TRAILING_STOP
    assert closed_events[1].exit_price == pytest.approx(156.90)


def test_ws_option_subscribe_resolves_bfo_for_dated_sensex_cache_key(tmp_path):
    """Cache key 'SENSEX:2026-12-17' must resolve exchange='BFO', not 'NFO', when subscribing WS."""
    mock_de = MagicMock()
    mock_ao = MagicMock()
    mock_ao.OPTIONS_EXCHANGE_SEGMENTS = {"SENSEX": "BFO", "NIFTY": "NFO"}
    mock_ao._exchange_for.side_effect = lambda u: mock_ao.OPTIONS_EXCHANGE_SEGMENTS.get(u, "NFO")
    mock_ao._token_cache = {
        "SENSEX:2026-12-17": [{"tradingsymbol": "SENSEX26D1783700PE", "symboltoken": "822656"}],
        "NIFTY:2026-12-22": [{"tradingsymbol": "NIFTY22DEC2625700PE", "symboltoken": "58665"}],
    }
    mock_de.angelone_options = mock_ao

    cfg = CaptureConfig(
        enabled=True,
        csv_path=str(tmp_path / "ws.csv"),
        sqlite_path=str(tmp_path / "ws.sqlite"),
    )
    cap = LivePaperCapture(config=cfg, ltp_source=DictFeed(), data_engine=mock_de)
    cap._subscribe_ws_token_for_instrument("SENSEX26D1783700PE")

    mock_de.subscribe_option_tokens.assert_called_once_with([{
        "exchange": "BFO",
        "tradingsymbol": "SENSEX26D1783700PE",
        "symboltoken": "822656",
    }])


def test_trade_recorder_concurrent_writes_are_thread_safe(tmp_path):
    """Concurrent record_open_position + record_post_exit_observation + record_trade must not raise."""
    rec = TradeRecorder(
        sqlite_path=str(tmp_path / "race.sqlite"),
        csv_path=str(tmp_path / "race.csv"),
    )
    errors = []

    def writer_open():
        try:
            for i in range(40):
                rec.record_open_position({
                    "trade_id": f"OPEN-{i}",
                    "symbol": "SENSEX",
                    "instrument": "SENSEX26D1783700PE",
                    "underlying": "SENSEX",
                    "direction": "SHORT",
                    "quantity": 20,
                    "entry_price": 300.0 + i,
                    "entry_time": datetime.now(IST).isoformat(),
                    "stop_loss": 270.0,
                    "target": 370.0,
                })
                rec.delete_open_position(f"OPEN-{i}")
        except Exception as e:
            errors.append(e)

    def writer_post_exit():
        try:
            for i in range(40):
                rec.record_post_exit_observation({
                    "trade_id": f"PE-{i}",
                    "symbol": "NIFTY 50",
                    "instrument": "NIFTY22DEC2625700PE",
                    "underlying": "NIFTY",
                    "direction": "SHORT",
                    "tier": "B",
                    "entry_price": 155.0,
                    "exit_price": 157.0,
                    "exit_reason": "trailing_stop",
                    "exit_time": datetime.now(IST).isoformat(),
                    "target": 179.0,
                    "stop_loss": 157.3,
                })
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=writer_open), threading.Thread(target=writer_post_exit)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    rec.close()


def test_trailing_noise_floor_protects_dec16_nifty_and_sensex_runners():
    """Verify NIFTY Tier B does not prematurely set BE inside +6.37 noise and SENSEX preserves 22pt lock cushion."""
    tracker = PositionTracker(fill_sim=FillSimulator(feed=DictFeed()), cost_model=CostModel())

    # 1. NIFTY Tier B (Dec 16 4EA7B7 exact params): gain=+6.37 must set Half-Risk, NOT BE
    pos_nifty = Position(
        trade_id="PAPER-4EA7B7",
        symbol="NIFTY 50",
        instrument="NIFTY22DEC2625700PE",
        underlying="NIFTY",
        direction=Direction.SHORT,
        quantity=65,
        entry_price=155.33,
        entry_time=datetime.now(IST),
        stop_loss=142.23,
        target=179.33,
        max_bars=16,
        target_gain_pts=24.0,
        tier="B",
    )
    tracker.open_position(pos_nifty)
    tracker._maybe_advance_trailing_stop(pos_nifty, 161.70)  # +6.37 pts
    assert pos_nifty.breakeven_set is False
    assert pos_nifty.half_risk_set is True
    assert pos_nifty.stop_loss == pytest.approx(155.33 - 0.5 * 13.10, abs=0.02)

    # Once >= 8.0 pt noise floor (e.g. +8.5 pts = 163.83), BE engages cleanly
    tracker._maybe_advance_trailing_stop(pos_nifty, 163.83)
    assert pos_nifty.breakeven_set is True
    assert pos_nifty.stop_loss == pytest.approx(155.33 + 2.0, abs=0.02)

    # 2. SENSEX Tier B (Dec 16 FE98DF exact params): at +42.90 pts (1.01R, LTP=344.75),
    # LOCK_50PCT_R (SL=323.10) leaves only 21.65 pts < 22.0 noise floor -> must wait outside noise
    pos_sx = Position(
        trade_id="PAPER-FE98DF",
        symbol="SENSEX",
        instrument="SENSEX26D1783800PE",
        underlying="SENSEX",
        direction=Direction.SHORT,
        quantity=20,
        entry_price=301.85,
        entry_time=datetime.now(IST),
        stop_loss=259.35,
        target=380.05,
        max_bars=16,
        target_gain_pts=78.2,
        tier="B",
    )
    tracker.open_position(pos_sx)
    tracker._maybe_advance_trailing_stop(pos_sx, 344.75)
    assert pos_sx.breakeven_set is True
    assert pos_sx.trailing_floor == 0.0  # stays at BE (307.35), NOT locked inside 22pt noise at 323.10

    # Mirror parity on live PositionMonitor
    mon = PositionMonitor(broker=MagicMock())
    state_n = TrailingState(
        position_id="LIVE-N1",
        tradingsymbol="NIFTY22DEC2625700PE",
        symbol="NIFTY 50",
        entry_premium=155.33,
        initial_sl=142.23,
        current_sl=142.23,
        target=179.33,
        direction="bearish",
        tier="B",
        quantity=65,
    )
    mon._process_tick(state_n, 161.70)
    assert state_n.breakeven_set is False
    assert state_n.half_risk_set is True
