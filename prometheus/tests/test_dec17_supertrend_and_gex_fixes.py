"""Adversarial regression tests for Dec 17 SuperTrend ratchet and GEX DTE/unit fixes."""

from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pandas as pd

from prometheus.main import Prometheus
from prometheus.signals.gamma_engine import GammaEngine, normalize_net_gex_cr
from prometheus.signals.technical import calculate_atr, calculate_supertrend
from prometheus.strategies.credit_spread import CreditSpreadStrategy


def _make_ratchet_breakout_df(direction: str = "bull") -> pd.DataFrame:
    """Build OHLCV series where ratcheted SuperTrend differs from raw band on breakout bar."""
    base = 25600.0
    rows = []
    t0 = datetime(2026, 12, 17, 9, 15)
    for i in range(25):
        ts = t0 + timedelta(minutes=15 * i)
        if direction == "bull":
            if i < 23:
                c = base - 140.0 + (2.0 if i % 2 == 0 else -2.0)
                h = c + 15.0
                l = c - 15.0
            elif i == 23:
                # Spike high widens raw_upper above ratcheted ST (~25550) while close stays below it
                c = base - 140.0
                h = c + 160.0
                l = c - 15.0
            else:
                # Break above ratcheted ST (~25550) while staying below bar-23 raw upper_band
                c = base - 10.0
                h = c + 10.0
                l = c - 20.0
        else:
            if i < 23:
                c = base + 140.0 + (2.0 if i % 2 == 0 else -2.0)
                h = c + 15.0
                l = c - 15.0
            elif i == 23:
                c = base + 140.0
                h = c + 15.0
                l = c - 160.0
            else:
                c = base + 10.0
                h = c + 20.0
                l = c - 10.0
        rows.append({"timestamp": ts, "open": c - 1.0, "high": h, "low": l, "close": c, "volume": 0.0})
    return pd.DataFrame(rows)


def _sideways_15m_df(spot: float = 25000.0) -> pd.DataFrame:
    t0 = datetime(2026, 12, 17, 9, 15)
    rows = []
    for i in range(22):
        ts = t0 + timedelta(minutes=15 * i)
        c = spot + (5.0 if i % 2 == 0 else -5.0)
        rows.append({"timestamp": ts, "open": c, "high": c + 15.0, "low": c - 15.0, "close": c, "volume": 1000.0})
    return pd.DataFrame(rows)


def _neutral_1h_df(spot: float = 25000.0) -> pd.DataFrame:
    t0 = datetime(2026, 12, 16, 9, 15)
    rows = []
    for i in range(10):
        rows.append({"timestamp": t0 + timedelta(hours=i), "open": spot, "high": spot + 20.0, "low": spot - 20.0, "close": spot, "volume": 1000.0})
    return pd.DataFrame(rows)


class _DummyCreditChain:
    def get_real_premium(self, symbol, strike, opt_str, expiry="", spot_price=0.0):
        if opt_str == "PE":
            dist = spot_price - strike
        else:
            dist = strike - spot_price
        ltp = max(1.0, round(60.0 - 0.08 * max(dist, 0.0), 2))
        return {"ltp": ltp, "tradingsymbol": f"NIFTY{int(strike)}{opt_str}", "oi": 100000}

    def get_option_chain(self, symbol, spot_price=0.0, expiry_date=""):
        return pd.DataFrame()


def test_supertrend_flips_bullish_above_ratcheted_line_even_below_raw_upper():
    df = _make_ratchet_breakout_df("bull")
    st = calculate_supertrend(df, period=10, multiplier=3.0)
    atr = calculate_atr(df, period=10)
    raw_upper_prev = (df["high"].iloc[23] + df["low"].iloc[23]) / 2.0 + 3.0 * atr.iloc[23]

    # Verify the breakout setup genuinely separates ratcheted ST from raw upper band
    assert st["supertrend"].iloc[23] < df["close"].iloc[24] < raw_upper_prev
    assert int(st["supertrend_direction"].iloc[23]) == -1
    assert int(st["supertrend_direction"].iloc[24]) == 1
    assert st["supertrend"].iloc[24] < df["close"].iloc[24]


def test_supertrend_flips_bearish_below_ratcheted_line_even_above_raw_lower():
    df = _make_ratchet_breakout_df("bear")
    # Seed initial bullish phase before bar 15 so bars 16..23 sit in confirmed dir=+1
    df.loc[0:10, ["open", "high", "low", "close"]] -= 180.0
    st = calculate_supertrend(df, period=10, multiplier=3.0)
    atr = calculate_atr(df, period=10)
    raw_lower_prev = (df["high"].iloc[23] + df["low"].iloc[23]) / 2.0 - 3.0 * atr.iloc[23]

    assert int(st["supertrend_direction"].iloc[23]) == 1
    assert raw_lower_prev < df["close"].iloc[24] < st["supertrend"].iloc[23]
    assert int(st["supertrend_direction"].iloc[24]) == -1
    assert st["supertrend"].iloc[24] > df["close"].iloc[24]


def test_credit_spread_normalizes_raw_rupee_gex_to_crores():
    assert normalize_net_gex_cr(-2_000_000.0) == -0.2
    assert normalize_net_gex_cr(10_000_000.0) == 1.0
    assert normalize_net_gex_cr(500_000.0, net_gex_cr=0.05) == 0.05

    strat = CreditSpreadStrategy(
        require_macro_trend=True,
        require_long_gamma=False,
        short_gamma_ban_threshold=-0.5,
        min_credit_pct=0.10,
        max_days_to_expiry=3,
    )
    df_15m = _sideways_15m_df(25000.0)
    df_1h = _neutral_1h_df(25000.0)
    chain = _DummyCreditChain()
    today_d = df_15m.iloc[-1]["timestamp"].date()

    with patch("prometheus.strategies.credit_spread.get_expiry_date", return_value=today_d):
        # -2,000,000 INR = -0.20 Cr >= -0.50 Cr -> must NOT trigger false Short Gamma ban
        sig_mild = strat.evaluate_spread(
            df_15m, symbol="NIFTY 50", option_chain=chain, df_1h=df_1h, net_gex=-2_000_000.0
        )
        assert sig_mild is not None

        # -80,000,000 INR = -8.00 Cr < -0.50 Cr -> MUST ban
        sig_deep = strat.evaluate_spread(
            df_15m, symbol="NIFTY 50", option_chain=chain, df_1h=df_1h, net_gex=-80_000_000.0
        )
        assert sig_deep is None

        # +10,000,000 INR = +1.00 Cr < +1.50 Cr -> MUST be rejected when require_long_gamma=True
        strat.require_long_gamma = True
        sig_sub = strat.evaluate_spread(
            df_15m, symbol="NIFTY 50", option_chain=chain, df_1h=df_1h, net_gex=10_000_000.0
        )
        assert sig_sub is None


def test_main_passes_actual_dte_to_gamma_engine_and_net_gex_cr_to_credit_spread():
    p = Prometheus()
    p.data = MagicMock()
    df_15m = _sideways_15m_df(83500.0)
    df_1h = _neutral_1h_df(83500.0)
    chain_df = pd.DataFrame(
        [
            {"strike": 83500.0, "option_type": "CE", "ltp": 55.0, "oi": 8_000_000, "volume": 1_000_000, "iv": 14.0},
            {"strike": 83500.0, "option_type": "PE", "ltp": 50.0, "oi": 9_000_000, "volume": 1_000_000, "iv": 14.0},
        ]
    )
    p.data.fetch_intraday.return_value = df_15m
    p.data.fetch_historical.return_value = df_1h
    p.data.fetch_options_chain.return_value = chain_df
    p.data.get_vix.return_value = 14.2
    p.data.angelone_options = _DummyCreditChain()

    p.oi_analyzer = MagicMock()
    p.oi_analyzer.analyze.return_value = {"metrics": {"atm_option_volume": 50000, "commitment_ratio": 1.1}}
    p.gamma_engine = GammaEngine()
    p._pa_momentum_scanner = MagicMock()
    p._pa_momentum_scanner.evaluate_bar.return_value = None
    p._credit_spread_strategy = MagicMock()
    p._credit_spread_strategy.evaluate_spread.return_value = None

    with patch("prometheus.main.days_to_expiry", return_value=0), \
         patch.object(p.gamma_engine, "calculate_gex", wraps=p.gamma_engine.calculate_gex) as spy_gex:
        p._get_intraday_signal_for_execution("SENSEX", "15minute", False, allow_option_buying=False)

    spy_gex.assert_called_once()
    assert spy_gex.call_args.kwargs.get("dte") == 0.0
    p._credit_spread_strategy.evaluate_spread.assert_called_once()
    assert p._credit_spread_strategy.evaluate_spread.call_args.kwargs.get("net_gex_cr") is not None
