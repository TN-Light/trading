"""Tests for empirically validated Dec 01, 2026 edge, lockout, correlation, and telemetry fixes."""

from datetime import datetime, date, timedelta
from unittest.mock import MagicMock, patch
import pandas as pd
import pytest

from prometheus.strategies.credit_spread import CreditSpreadStrategy
from prometheus.risk.manager import RiskManager
from prometheus.paper_executor.live_bridge import LivePaperCapture, CaptureConfig
from prometheus.papertrade.types import Direction, ExitReason, PaperTrade
from prometheus.utils.indian_market import IST


def _make_df_1h_bullish(start_dt: datetime, stale_pullback: bool = True) -> pd.DataFrame:
    """Create 1H candles where EMA20 > EMA50 & close > EMA20; if stale_pullback=True, Dec 01 bars step down from morning peak."""
    rows = []
    for i in range(56):
        c = 25400.0 + i * 10.0  # builds up to 25950 -> EMA20 ~ 25855, EMA50 ~ 25710
        rows.append({
            "timestamp": start_dt + timedelta(hours=i),
            "open": c - 5.0,
            "high": c + 12.0,
            "low": c - 12.0,
            "close": c,
            "volume": 0.0,
        })
    last_ts = rows[-1]["timestamp"]
    tail_closes = [26150.0, 25980.0, 25935.0, 25916.0] if stale_pullback else [26000.0, 26050.0, 26100.0, 26150.0]
    for j, c in enumerate(tail_closes, start=1):
        rows.append({
            "timestamp": last_ts + timedelta(hours=j),
            "open": c + 5.0,
            "high": c + 12.0,
            "low": c - 12.0,
            "close": c,
            "volume": 0.0,
        })
    return pd.DataFrame(rows)


def _make_dec01_pin_15m(today_dt: date, day_range_wide: bool = False) -> pd.DataFrame:
    """Build 15m data spanning prior day + today's 0-DTE narrow range pin (<1.2% unless wide=True)."""
    rows = []
    yday = today_dt - timedelta(days=1)
    for idx, hm in enumerate(["13:00", "13:30", "14:00", "14:30", "15:00", "15:15"]):
        ts = datetime.combine(yday, datetime.strptime(hm, "%H:%M").time())
        c = 25950.0 + idx * 5.0
        if hm == "15:15":
            c = 26150.0  # Late closing auction spike
        rows.append({"timestamp": ts, "open": c - 5.0, "high": c + 10.0, "low": c - 10.0, "close": c, "volume": 0.0})

    # Today bars 09:15 to 12:30 (14 bars)
    base_hi = 26350.0 if day_range_wide else 26077.0
    times = ["09:15", "09:30", "09:45", "10:00", "10:15", "10:30", "10:45", "11:00", "11:15", "11:30", "11:45", "12:00", "12:15", "12:30"]
    for i, hm in enumerate(times):
        ts = datetime.combine(today_dt, datetime.strptime(hm, "%H:%M").time())
        if i == 0:
            o, h, l, c = 26033.0, 26045.0, 25990.0, 26020.0
        elif i == 1:
            o, h, l, c = 26020.0, base_hi, 25970.0, 26000.0
        elif i < 6:
            c = 25995.0 - i * 10.0
            o, h, l = c + 5.0, c + 10.0, c - 10.0
        else:
            # Tight afternoon chop below session VWAP with EMA9 <= EMA21
            c = 25940.0 + (4.0 if i % 2 == 0 else -4.0)
            o, h, l = c + 2.0, c + 15.0, c - 15.0
        rows.append({"timestamp": ts, "open": o, "high": h, "low": l, "close": c, "volume": 0.0})
    return pd.DataFrame(rows)


class _SimpleChain:
    def get_real_premium(self, symbol, strike, option_type, expiry=None, spot_price=None):
        if strike == 26100.0 and option_type == "CE":
            return {"ltp": 18.0, "tradingsymbol": f"NIFTY{int(strike)}CE"}
        if strike == 26250.0 and option_type == "CE":
            return {"ltp": 3.5, "tradingsymbol": f"NIFTY{int(strike)}CE"}
        if option_type == "CE":
            return {"ltp": 2.0, "tradingsymbol": f"NIFTY{int(strike)}CE"}
        return {"ltp": 15.0, "tradingsymbol": f"NIFTY{int(strike)}PE"}

    def get_option_chain(self, symbol, spot_price=None, expiry_date=None):
        return pd.DataFrame([
            {"strike": 26100.0, "option_type": "CE", "oi": 27000000, "ltp": 18.0},
            {"strike": 26250.0, "option_type": "CE", "oi": 15000000, "ltp": 3.5},
        ])


def test_credit_spread_0dte_narrow_pin_overrides_stale_1h_bull():
    """Verify 0-DTE narrow pin <= 1.2% overrides lagged 1H BULL and anchors short strike cleanly above high + interval."""
    today_dt = date(2026, 12, 1)
    df_15m = _make_dec01_pin_15m(today_dt, day_range_wide=False)
    df_1h = _make_df_1h_bullish(datetime(2026, 11, 24, 9, 15))
    strat = CreditSpreadStrategy(require_macro_trend=True, max_days_to_expiry=3)

    with patch("prometheus.strategies.credit_spread.get_expiry_date", return_value=today_dt):
        sig = strat.evaluate_spread(df_15m, symbol="NIFTY 50", capital=100000.0, option_chain=_SimpleChain(), df_1h=df_1h)

    assert sig is not None, "Expected 0-DTE tight-pin BEAR_CALL_SPREAD to trigger despite stale 1H BULL"
    assert sig["spread_type"] == "BEAR_CALL_SPREAD"
    assert sig["short_strike"] == 26100.0
    assert sig["long_strike"] == 26250.0


def test_credit_spread_0dte_wide_range_still_blocks_stale_1h_conflict():
    """Verify wide 0-DTE range (>1.2%) does NOT override lagged 1H trend conflict."""
    today_dt = date(2026, 12, 1)
    df_15m = _make_dec01_pin_15m(today_dt, day_range_wide=True)
    df_1h = _make_df_1h_bullish(datetime(2026, 11, 24, 9, 15))
    strat = CreditSpreadStrategy(require_macro_trend=True, max_days_to_expiry=3)

    with patch("prometheus.strategies.credit_spread.get_expiry_date", return_value=today_dt):
        sig = strat.evaluate_spread(df_15m, symbol="NIFTY 50", capital=100000.0, option_chain=_SimpleChain(), df_1h=df_1h)

    assert sig is None


def test_risk_manager_correlation_includes_sensex_symmetrically():
    """Verify RiskManager treats SENSEX as correlated with NIFTY 50 and NIFTY BANK."""
    rm = RiskManager({"max_lots_per_trade": 1}, initial_capital=100000.0)
    rm._open_positions = [{"symbol": "NIFTY 50", "direction": "bullish", "cost": 15000.0}]
    corr_pct = rm._check_correlation({"symbol": "SENSEX", "direction": "bullish", "cost": 15000.0})
    # 15000 + 0.7 * 15000 = 25500 -> 25.5% (without SENSEX fix it was only 15.0%)
    assert corr_pct == pytest.approx(25.5, 0.01)


def test_live_bridge_blocks_correlated_duplicate_before_breakeven_allows_after(tmp_path):
    """Verify concurrent same-direction Option Buying across NIFTY/SENSEX is blocked pre-BE and allowed once BE is locked."""
    feed = MagicMock()
    feed.get_ltp.return_value = 120.0
    feed.get_quote.return_value = (120.0, 119.5, 120.5)

    cfg = CaptureConfig(
        enabled=True,
        csv_path=str(tmp_path / "ledger.csv"),
        sqlite_path=str(tmp_path / "ledger.sqlite"),
        block_correlated_duplicate_entries=True,
    )
    cap = LivePaperCapture(config=cfg, ltp_source=feed)

    nifty_ce = {
        "symbol": "NIFTY 50",
        "action": "BUY_CE",
        "option_type": "CE",
        "strike": 26000,
        "expiry": "2026-12-08",
        "entry_price": 120.0,
        "stop_loss": 108.0,
        "target": 150.0,
        "signal_score": 8.5,
        "tradingsymbol": "NIFTY26D0826000CE",
        "instrument": "NIFTY26D0826000CE",
    }
    sensex_ce = {
        "symbol": "SENSEX",
        "action": "BUY_CE",
        "option_type": "CE",
        "strike": 84800,
        "expiry": "2026-12-10",
        "entry_price": 120.0,
        "stop_loss": 100.0,
        "target": 160.0,
        "signal_score": 8.5,
        "tradingsymbol": "SENSEX26D1084800CE",
        "instrument": "SENSEX26D1084800CE",
    }

    t1 = cap.on_signal(nifty_ce)
    assert t1 is not None
    # Correlated duplicate SENSEX BUY_CE must be blocked while NIFTY is pre-breakeven
    assert cap.on_signal(sensex_ce) is None

    # Once NIFTY locks breakeven, secondary correlated entry is allowed
    for p in cap._engine.tracker.open_positions.values():
        p.breakeven_set = True
    t2 = cap.on_signal(sensex_ce)
    assert t2 is not None


def test_score_gate_and_quality_segregated_lockout(tmp_path):
    """Verify speculative Score < 6.5 Option Buying is skipped and never locks out Score >= 8.0 setups."""
    feed = MagicMock()
    feed.get_ltp.return_value = 110.0
    feed.get_quote.return_value = (110.0, 109.5, 110.5)

    cfg = CaptureConfig(
        enabled=True,
        csv_path=str(tmp_path / "score.csv"),
        sqlite_path=str(tmp_path / "score.sqlite"),
        min_option_buying_score=6.5,
    )
    cap = LivePaperCapture(config=cfg, ltp_source=feed)

    # 1. Speculative Score 5.0 Option Buying skipped cleanly
    spec_sig = {
        "symbol": "NIFTY 50",
        "action": "BUY_CE",
        "option_type": "CE",
        "strike": 26000,
        "expiry": "2026-12-08",
        "entry_price": 110.0,
        "stop_loss": 98.0,
        "target": 135.0,
        "signal_score": 5.0,
        "tier": "C",
        "tradingsymbol": "NIFTY26D0826000CE",
        "instrument": "NIFTY26D0826000CE",
    }
    assert cap.on_signal(spec_sig) is None

    # 2. Even if a low-score Tier C stop recorded manually, high-conviction Score 9.5 Tier C is NOT blocked
    low_trade = PaperTrade(
        trade_id="T_LOW",
        symbol="NIFTY 50",
        instrument="NIFTY26D0825900CE",
        underlying="NIFTY 50",
        direction=Direction.LONG,
        quantity=65,
        entry_price=120.0,
        exit_price=108.0,
        entry_time=datetime.now(IST),
        exit_time=datetime.now(IST),
        exit_reason=ExitReason.STOP_LOSS,
        gross_pnl=-780.0,
        costs=85.0,
        net_pnl=-865.0,
        return_pct=-10.0,
        holding_duration_seconds=120,
        tier="C",
        signal_score=5.0,
    )
    cap._on_trade_closed(low_trade)

    high_sig = {**spec_sig, "strike": 26050, "tradingsymbol": "NIFTY26D0826050CE", "instrument": "NIFTY26D0826050CE", "signal_score": 9.5}
    assert cap.is_direction_stopped_out("NIFTY 50", refined_signal=high_sig, tier="C") is False
    # Whereas another low-score 5.5 signal remains blocked
    mid_sig = {**spec_sig, "signal_score": 6.8}
    assert cap.is_direction_stopped_out("NIFTY 50", refined_signal=mid_sig, tier="C") is True


def test_post_exit_poll_updates_and_eod_finalizes(tmp_path):
    """Verify poll_open_positions refreshes post_exit watches and finalize_post_exit_session completes them."""
    prices = {"NIFTY26D0826000CE": 138.0}
    feed = MagicMock()
    feed.get_ltp.side_effect = lambda inst: prices.get(inst, 0.0)

    cfg = CaptureConfig(
        enabled=True,
        csv_path=str(tmp_path / "pe.csv"),
        sqlite_path=str(tmp_path / "pe.sqlite"),
    )
    cap = LivePaperCapture(config=cfg, ltp_source=feed)

    trade = PaperTrade(
        trade_id="T_PE_TEST",
        symbol="NIFTY 50",
        instrument="NIFTY26D0826000CE",
        underlying="NIFTY 50",
        direction=Direction.LONG,
        quantity=65,
        entry_price=125.0,
        exit_price=113.0,
        entry_time=datetime.now(IST),
        exit_time=datetime.now(IST),
        exit_reason=ExitReason.STOP_LOSS,
        gross_pnl=-780.0,
        costs=85.0,
        net_pnl=-865.0,
        return_pct=-10.0,
        holding_duration_seconds=140,
        target=139.0,
        stop_loss=113.8,
        tier="C",
        signal_score=8.0,
    )
    cap._on_trade_closed(trade)
    assert "T_PE_TEST" in cap.post_exit_tracker._watches

    cap.poll_open_positions()
    assert cap.post_exit_tracker._watches["T_PE_TEST"].post_exit_mfe == 138.0

    prices["NIFTY26D0826000CE"] = 142.0
    cap.finalize_post_exit_session()
    assert len(cap.post_exit_tracker._watches) == 0

    import sqlite3
    with sqlite3.connect(cfg.sqlite_path) as con:
        row = con.execute("SELECT status, post_exit_mfe FROM post_exit_attribution WHERE trade_id='T_PE_TEST'").fetchone()
    assert row is not None
    assert row[0] == "COMPLETED"
    assert row[1] == 142.0
