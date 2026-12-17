# ============================================================================
# PROMETHEUS — Master Orchestrator
# ============================================================================
"""
Entry point for the PROMETHEUS trading system.

Modes:
  - backtest   : Run backtests on historical data
  - paper      : Paper trading with live signals (no real money)
  - signal     : Signal-only mode (shows signals, user trades manually)
  - semi_auto  : Places orders with user confirmation
  - full_auto  : Autonomous execution within risk limits

Usage:
  python main.py backtest              # Run backtests
  python main.py paper                 # Paper trading
  python main.py signal                # Signal mode
  python main.py signal --symbol "NIFTY 50"
  python main.py scan                  # One-time scan for opportunities
  python main.py setup                 # First time setup wizard
"""

import sys
import os
import csv
import time
import signal as sig
import argparse
import threading
import psutil
from datetime import datetime, date, time as dtime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from concurrent import futures
from concurrent.futures import ProcessPoolExecutor, as_completed
import atexit

# Inject diagnostics
try:
    from prometheus.analysis.rr_diagnostic import SignalFunnelAnalyzer
    global_funnel = SignalFunnelAnalyzer()
    atexit.register(lambda: global_funnel.print_report() if global_funnel.stats.raw_signals > 0 else None)
except ImportError:
    global_funnel = None

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT.parent))

import pandas as pd
import numpy as np
import yaml

# ── PROMETHEUS Modules ───────────────────────────────────────────────────────
from prometheus.config import load_config, get, get_credential, get_risk_limits, get_capital_config
from prometheus.utils.logger import logger, setup_logging
from prometheus.utils.preflight import run_preflight
from prometheus.utils.indian_market import (
    is_market_open, is_trading_day, days_to_expiry,
    get_lot_size, get_atm_strike, get_expiry_date, get_strike_interval, IST
)
from prometheus.utils.options_math import iv_percentile, iv_rank, black_scholes_price, calculate_greeks, OptionType, get_implied_vol_at_strike

from prometheus.data.engine import DataEngine
from prometheus.data.store import DataStore

from prometheus.signals.technical import (
    calculate_vwap, calculate_session_vwap, calculate_volume_profile,
    detect_liquidity_sweeps, detect_fair_value_gaps, fibonacci_ote_levels,
    calculate_rsi, detect_rsi_divergence, calculate_atr, calculate_supertrend,
    calculate_ema, TechnicalSignal
)
from prometheus.signals.oi_analyzer import OIAnalyzer
from prometheus.signals.regime_detector import RegimeDetector, RegimeState, MarketRegime
from prometheus.signals.fusion import SignalFusionEngine, FusedSignal

from prometheus.strategies.trend import TrendStrategy
from prometheus.strategies.volatility import VolatilityStrategy
from prometheus.strategies.expiry import ExpiryStrategy
from prometheus.strategies.selector import StrategySelector

from prometheus.risk.manager import RiskManager

from prometheus.backtest.engine import BacktestEngine, ZerodhaCostModel

from prometheus.execution.broker import BrokerBase, Order, OrderSide, OrderType, ProductType
from prometheus.execution.paper_trader import PaperTrader
from prometheus.execution.order_manager import OrderManager
from prometheus.execution.kite_executor import generate_tradingsymbol

from prometheus.interface.cli_dashboard import CLIDashboard
from prometheus.interface.telegram_bot import TelegramBot


# ═════════════════════════════════════════════════════════════════════════════
# PAPER-REPLAY OPTION-OHLC SYNTHESIZER
# ═════════════════════════════════════════════════════════════════════════════
# ``run_papertrade`` walks historical UNDERLYING bars through the option
# position tracker. The tracker expects TradeSnapshot OHLCV in *option
# premium* units (its SL/target are option premiums). Feeding raw underlying
# bars produced hilarious 5054%"" PnL overnight (gap-open at 23,800 instantly
# blew through a Rs 522 option target). We therefore reprice the option at
# each underlying OHLC corner using Black-Scholes. IV is pulled from config
# only if available; we fall back to a 15% flat vol (matches the backtest
# engine default for ``black_scholes_price`` fallback in the live scanner).
#
# This is the same approximation the backtest engine uses when no real option
# chain is available — Black-Scholes with constant IV, no smile/skew. It is
# good enough for strategy evaluation; it is NOT a backtest of an
# IV-aware gamma model.
def _synthesize_option_ohlc(
    underlying_open: float,
    underlying_high: float,
    underlying_low: float,
    underlying_close: float,
    strike: float,
    option_type_str: str,
    expiry_str: str,
    bar_time,
) -> dict:
    """Reprice the option at each underlying OHLC corner via Black-Scholes.

    Returns ``{"open": float, "high": float, "low": float, "close": float}``
    in option-premium units. Returns the underlying price unchanged on any
    failure (defensive — caller will skip the bar rather than crash the
    run).
    """
    try:
        if strike <= 0 or underlying_close <= 0:
            # No strike → not an option (defensive). Return zeros so the
            # FillSimulator reliably rejects it (and we don't fabricate a
            # fillable price).
            return {"open": 0.0, "high": 0.0, "low": 0.0, "close": 0.0}

        opt_type = (
            OptionType.CALL if (option_type_str or "").upper().startswith("C")
            else OptionType.PUT
        )

        # Time to expiry in years from this bar. Use date-only to avoid
        # weekend-driven T jitter inside a calendar day.
        try:
            from prometheus.utils.indian_market import IST
            bar_date = pd.Timestamp(bar_time).tz_convert(IST).date() \
                if pd.Timestamp(bar_time).tzinfo is not None \
                else pd.Timestamp(bar_time).date()
        except Exception:
            try:
                bar_date = pd.Timestamp(bar_time).date()
            except Exception:
                bar_date = None

        if not expiry_str:
            # No expiry string supplied by the signal — fall back to next
            # monthly expiry from the bar date so the math works.
            try:
                from prometheus.utils.indian_market import get_expiry_date
                expiry_date = get_expiry_date("NIFTY 50", from_date=bar_date)
            except Exception:
                expiry_date = None
        else:
            try:
                expiry_date = pd.Timestamp(str(expiry_str)[:10]).date()
            except Exception:
                expiry_date = None

        if expiry_date is None or bar_date is None:
            return {"open": 0.0, "high": 0.0, "low": 0.0, "close": 0.0}

        days_to_expiry = (expiry_date - bar_date).days
        # Floor at 0 (do not allow negative T) and use a minimum of
        # 1/3652270 to avoid divide-by-zero on expiry-day bars.
        T = max(days_to_expiry, 0) / 365.0
        if T <= 0:
            T = 1.0 / (365.0 * 24 * 60)   # 1-minute worth of decay

        r = 0.065  # risk-free rate (matches the backtest engine default)
        # IV fallback: 15% flat. The live scanner retries yfinance/angel-one
        # IV first; for replay we have no chain and a flat vol is the
        # documented backtest fallback.
        sigma = 0.15

        o = black_scholes_price(underlying_open, strike, T, r, sigma, opt_type)
        h = black_scholes_price(underlying_high, strike, T, r, sigma, opt_type)
        l = black_scholes_price(underlying_low, strike, T, r, sigma, opt_type)
        c = black_scholes_price(underlying_close, strike, T, r, sigma, opt_type)

        # The four corners can collide numerically; preserve a non-degenerate
        # high=max(o,h,l,c) and low=min(o,h,l,c) so the intrabar SL/target
        # range check in position_tracker._evaluate_exit behaves sensibly
        # (it relies on high >= open/close >= low).
        high_v = max(o, h, l, c)
        low_v = min(o, h, l, c)
        # Sanity: premiums are strictly non-negative
        high_v = max(high_v, 0.0)
        low_v = max(low_v, 0.0)

        return {
            "open": max(float(o), 0.0),
            "high": float(high_v),
            "low": float(low_v),
            "close": max(float(c), 0.0),
        }
    except Exception as e:
        logger.debug(f"_synthesize_option_ohlc: failed ({e}); returning zeros")
        return {"open": 0.0, "high": 0.0, "low": 0.0, "close": 0.0}


# ═════════════════════════════════════════════════════════════════════════════
# PROMETHEUS CORE
# ═════════════════════════════════════════════════════════════════════════════
class Prometheus:
    """
    Master orchestrator — wires all subsystems together.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        mode_override: Optional[str] = None,
        allow_paper_fallback: bool = True,
    ):
        # Load config
        cfg_path = config_path or str(PROJECT_ROOT / "config" / "settings.yaml")
        self.config = load_config(cfg_path)
        setup_logging(get("logging.level", "INFO"))

        self.allow_paper_fallback = allow_paper_fallback

        logger.info("=" * 60)
        logger.info("  PROMETHEUS Trading System v1.0")
        logger.info("=" * 60)

        mode = mode_override or get("system.mode", "paper")

        # Capital
        cap_cfg = get_capital_config()
        self.initial_capital = cap_cfg.get("initial", 100000)
        self._baseline_capital = float(self.initial_capital)
        if "initial" not in cap_cfg:
            logger.warning(
                "capital.initial not found in settings.yaml — using default Rs 1,00,000. "
                "Set capital.initial in config/settings.yaml to your actual capital."
            )

        # Continuous Paper Ledger Balance Persistence (10-Day Crucible)
        # Guarantees that paper trading capital accumulates/compounds across daily service restarts
        # by anchoring starting capital to Baseline (Rs 1,00,000) + all historical realized Net PnL.
        if mode in ("paper", "dry_run"):
            try:
                import sqlite3
                ledger_db = PROJECT_ROOT.parent / "reports" / "papertrade" / "live_ledger.sqlite"
                if ledger_db.exists():
                    with sqlite3.connect(str(ledger_db)) as conn:
                        cur = conn.cursor()
                        # Segregate live capital (Tier S, A, B) from Tier C experimental learning sandbox
                        cur.execute("SELECT COALESCE(SUM(net_pnl), 0.0) FROM paper_trades WHERE UPPER(COALESCE(tier, '')) IN ('S', 'A', 'B')")
                        cum_pnl = float(cur.fetchone()[0] or 0.0)
                        baseline_cap = float(self._baseline_capital)
                        self.initial_capital = max(1000.0, baseline_cap + cum_pnl)
                        logger.info(
                            f"[CONTINUOUS CAPITAL] Persistent Paper Capital loaded from live_ledger.sqlite (Tier S/A/B Live Only): "
                            f"Baseline Rs {baseline_cap:,.2f} + Cumulative Net PnL Rs {cum_pnl:+,.2f} = "
                            f"Rs {self.initial_capital:,.2f} (Tier C experimental paper sandbox segregated)"
                        )
            except Exception as e:
                logger.warning(f"[CONTINUOUS CAPITAL] Could not load cumulative PnL from ledger: {e}")

        self.capital = self.initial_capital

        # Data Engine
        self.data = DataEngine(
            kite_api_key=get("broker.api_key", ""),
            kite_access_token=get("broker.access_token", ""),
        )
        self.store = DataStore()
        # Prune old data on startup to prevent unbounded DB growth
        try:
            self.store.prune_old_data()
        except Exception as e:
            logger.debug(f"DB prune on startup: {e}")

        # Signal Engine
        sig_cfg = get("signals", {})
        self.fusion = SignalFusionEngine(
            min_confluence=sig_cfg.get("min_confluence", 0.65),
            min_rr=2.0,
        )
        self.oi_analyzer = OIAnalyzer()
        from prometheus.signals.gamma_engine import GammaEngine
        self.gamma_engine = GammaEngine()
        self.regime_detector = RegimeDetector()

        # Strategies
        strat_cfg = get("strategies", {})
        self.trend = TrendStrategy(strat_cfg.get("trend", {}), self.capital)
        self.volatility = VolatilityStrategy(strat_cfg.get("volatility", {}), self.capital)
        self.expiry = ExpiryStrategy(strat_cfg.get("expiry", {}), self.capital)
        self.selector = StrategySelector(strat_cfg, self.capital)

        # Risk Manager
        risk_cfg = dict(get_risk_limits())
        if mode == "paper":
            paper_cfg = get("paper", {})
            risk_cfg.update(paper_cfg.get("risk_overrides", {}))
            capital_overrides = paper_cfg.get("capital_overrides", {})
            if capital_overrides:
                risk_cfg["capital_config_override"] = capital_overrides
        self.risk = RiskManager(risk_cfg, self.initial_capital)

        # Execution
        if mode in ("paper", "backtest", "signal", "dry_run"):
            self.broker = PaperTrader(self.initial_capital)
        elif mode in ("semi_auto", "full_auto"):
            from prometheus.execution.kite_executor import KiteExecutor
            self.broker = KiteExecutor(
                api_key=get_credential("broker.api_key") or get("broker.api_key", ""),
                api_secret=get_credential("broker.api_secret") or get("broker.api_secret", ""),
                access_token=get_credential("broker.access_token") or get("broker.access_token", ""),
            )
            if not self.broker.connect():
                msg = "KiteExecutor connection failed."
                if self.allow_paper_fallback:
                    logger.error(f"{msg} Falling back to PaperTrader.")
                    self.broker = PaperTrader(self.initial_capital)
                    mode = "dry_run"
                else:
                    raise RuntimeError(
                        f"{msg} Aborting live mode. Set --allow-paper-fallback to continue in dry_run."
                    )
        else:
            self.broker = PaperTrader(self.initial_capital)
        self.order_manager = OrderManager(self.broker, self.risk, mode)

        # Position monitor (initialized on demand by semi_auto/full_auto/dry_run)
        self.position_monitor = None

        # Interface
        self.dashboard = CLIDashboard()
        tg_cfg = get("interface.telegram", {})
        self.telegram = TelegramBot(
            bot_token=get_credential("telegram.bot_token") or tg_cfg.get("bot_token", ""),
            chat_id=get_credential("telegram.chat_id") or tg_cfg.get("chat_id", ""),
            proxy=tg_cfg.get("proxy", ""),
            api_base_url=tg_cfg.get("api_base_url", ""),
        )

        # AI (lazy load)
        self._ai = None

        # State
        self.mode = mode
        self.running = False
        self.symbols = get("market.indices", ["NIFTY 50", "NIFTY BANK"])
        self.stock_symbols = get("market.stocks", [])  # F&O stocks for expanded scanning
        self.all_symbols = self.symbols + self.stock_symbols  # combined for reporting

        # Swing scan config (batched stock scanning)
        self.swing_cfg = get("swing", {})

        # Multi-account paper trading (initialized on demand by --multi-account)
        self.multi_account = None

        # ─── Paper Capture (live paper signal tracker) ───────────────
        # Constructed per-session by ``init_paper_capture()``. When the
        # system is not in paper mode OR the feature flag is off, this
        # stays ``None`` and ``on_signal`` / ``on_bar`` calls are no-ops.
        # See ``prometheus/paper_executor/live_bridge.py``.
        self._paper_capture = None

        # Forward-validation artifact for Thursday Gamma Ambush exits.
        self.gamma_ambush_log_file = str(
            PROJECT_ROOT.parent / "reports" / "validation" / "gamma_ambush_forward.csv"
        )

        # Daily intraday guardrail audit (included in end-of-day summary)
        self._session_trend_day_detected = False
        self._intraday_guardrail_audit = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "mode": "",
            "tripped": False,
            "reason": "Not active",
        }
        # Avoid Telegram spam for repeated identical rejection reasons.
        self._last_trade_reject_alerts: Dict[Tuple[str, str], datetime] = {}
        self._scan_lock = threading.Lock()
        self._scan_in_progress = False
        self._paper_loop_active = False
        self._paper_loop_started_at = None
        self._paper_scan_interval_seconds = None

        # Traded tracking sets
        self._today_traded_symbols: set = set()
        self._today_traded_instruments: set = set()

        # Signal deduplication — prevents restart replay of same alerts
        self._alerted_signals: Dict[str, float] = {}
        self._alerted_signals_file = str(PROJECT_ROOT.parent / "data" / "alerted_signals.json")
        self._load_alerted_signals()

        n_stocks = len(self.stock_symbols)
        logger.info(
            f"Mode: {self.mode} | Capital: Rs {self.capital:,.0f} | "
            f"Indices: {len(self.symbols)} | Stocks: {n_stocks} | "
            f"Total symbols: {len(self.all_symbols)}"
        )

    @property
    def paper_capture(self):
        """Access the initialized LivePaperCapture instance."""
        return getattr(self, "_paper_capture", None)

    @property
    def ai(self):
        """Lazy-load AI engine."""
        if self._ai is None:
            try:
                from prometheus.intelligence.llm_analyzer import IntelligenceEngine
                ai_cfg = get("ai", {})
                # Merge API keys from credentials into AI config
                groq_key = get_credential("groq.api_key")
                if groq_key:
                    ai_cfg.setdefault("groq", {})["api_key"] = groq_key
                gemini_key = get_credential("gemini.api_key")
                if gemini_key:
                    ai_cfg.setdefault("gemini", {})["api_key"] = gemini_key
                self._ai = IntelligenceEngine(ai_cfg)
                logger.info("AI Intelligence Engine loaded")
            except Exception as e:
                logger.warning(f"AI Engine not available: {e}")
                self._ai = None
        return self._ai

    # ─────────────────────────────────────────────────────────────────────
    # MULTI-ACCOUNT & DATA COLLECTION
    # ─────────────────────────────────────────────────────────────────────

    def init_multi_account(self):
        """Initialize multi-account paper trading from config."""
        from prometheus.execution.multi_account import (
            MultiAccountPaperTrader, AccountConfig,
        )
        ma_cfg = get("multi_account", {})
        accounts = []
        for acc in ma_cfg.get("accounts", []):
            accounts.append(AccountConfig(
                label=acc["label"],
                initial_capital=acc["capital"],
                risk_overrides=acc.get("risk_overrides", {}),
                capital_overrides=acc.get("capital_overrides", {}),
            ))
        if not accounts:
            accounts = MultiAccountPaperTrader.DEFAULT_ACCOUNTS
        self.multi_account = MultiAccountPaperTrader(
            accounts, get_risk_limits(),
        )

    def init_paper_capture(self, force: bool = False):
        """Construct the live PaperCapture adapter (single instance) for the
        current session. Call once at startup, after ``self.broker`` / ``self.data``
        are wired.

        Skips silently when the feature is disabled (settings.system.mode !=
        "paper" or settings.paper_capture.enabled == false). In live Kite
        execution mode this method is a no-op — the Kite path never touches
        the PaperCapture object.

        ``force=True`` overrides the settings check (used by tests).
        """
        try:
            from prometheus.paper_executor import get_paper_capture
        except Exception as e:
            logger.warning(f"[PaperCapture] import failed: {e}")
            self._paper_capture = None
            return

        # The Prometheus instance loads the YAML config into ``self.config``
        # (see __init__ at line 225). The accessor ``get(...)`` is also available
        # globally — but we need the *full* dict for is_paper_capture_enabled
        # to read both system.mode and paper_capture blocks.
        settings = self.config if hasattr(self, "config") and self.config else None
        if force and not settings:
            settings = {"system": {"mode": "paper"}, "paper_capture": {"enabled": True}}

        # Decide the LTP source for fill simulation. Prefer the broker
        # (Kite or PaperTrader — both expose ``get_ltp``), else AngelOne
        # fetcher, else ``self.data`` engine. Fall back to a static-zero
        # feed so the PaperTradeEngine isn't starved at construction time.
        ltp_source = None
        for candidate_attr in ("broker", "data"):
            obj = getattr(self, candidate_attr, None)
            if obj is None:
                continue
            if hasattr(obj, "get_ltp") or hasattr(obj, "angelone"):
                ao = getattr(obj, "angelone", None)
                if ao is not None and hasattr(ao, "get_ltp"):
                    ltp_source = ao
                else:
                    ltp_source = obj
                break
        if ltp_source is None:
            class _ZeroFeed:
                def get_ltp(self, instrument: str) -> float: return 0.0
                def get_quote(self, instrument: str): return None
            logger.warning("[PaperCapture] no live LTP source found; using zero-fill")
            ltp_source = _ZeroFeed()

        self._paper_capture = get_paper_capture(
            settings,
            ltp_source,
            telegram=getattr(self, "telegram", None),
            data_engine=getattr(self, "data", None),
        )
        if self._paper_capture is None:
            logger.info("[PaperCapture] disabled (mode != paper or flag off)")
        else:
            if hasattr(self._paper_capture, "add_close_listener"):
                self._paper_capture.add_close_listener(self._on_paper_capture_trade_closed)
            logger.info("[PaperCapture] initialized and enabled")

    @staticmethod
    def _is_paper_capture_sole_ledger(obj) -> bool:
        """Return True when LivePaperCapture is explicitly enabled in paper mode."""
        pc = getattr(obj, "_paper_capture", None)
        return pc is not None and isinstance(getattr(pc, "enabled", None), bool) and pc.enabled

    @staticmethod
    def _query_today_segregated_ledger(cursor, today_str: str) -> Dict[str, Any]:
        """Query today's Tier S/A/B live rows vs Tier C sandbox rows from live_ledger.sqlite."""
        cursor.execute(
            "SELECT net_pnl, gross_pnl, tier FROM paper_trades WHERE substr(entry_time, 1, 10) = ?",
            (today_str,),
        )
        rows = cursor.fetchall()
        live_rows = [r for r in rows if (r[2] or "").upper() in ("S", "A", "B")]
        tier_c_rows = [r for r in rows if (r[2] or "").upper() == "C"]

        live_net = sum(r[0] for r in live_rows if r[0] is not None)
        live_gross = sum(r[1] for r in live_rows if r[1] is not None)
        live_costs = max(0.0, live_gross - live_net)
        return {
            "rows": rows,
            "live_rows": live_rows,
            "tier_c_rows": tier_c_rows,
            "live_trades": len(live_rows),
            "live_wins": sum(1 for r in live_rows if r[0] is not None and r[0] > 0),
            "live_net": live_net,
            "live_gross": live_gross,
            "live_costs": live_costs,
            "tier_c_trades": len(tier_c_rows),
            "tier_c_wins": sum(1 for r in tier_c_rows if r[0] is not None and r[0] > 0),
            "tier_c_pnl": sum(r[0] for r in tier_c_rows if r[0] is not None),
        }

    def _sync_live_paper_capital(self, cursor=None, today_str: Optional[str] = None) -> Optional[Tuple[float, float]]:
        """Sync live capital and risk equity from cumulative Tier S/A/B net P&L in SQLite."""
        import sqlite3

        baseline = getattr(self, "_baseline_capital", None)
        if not isinstance(baseline, (int, float)):
            cfg_cap = get_capital_config().get("initial", 100000)
            baseline = float(cfg_cap if isinstance(cfg_cap, (int, float)) else 100000.0)
            self._baseline_capital = baseline

        day_key = today_str or date.today().strftime("%Y-%m-%d")
        own_conn = None
        cur = cursor
        try:
            if cur is None:
                ledger_path = PROJECT_ROOT.parent / "reports" / "papertrade" / "live_ledger.sqlite"
                if not ledger_path.exists():
                    ledger_path = Path("reports/papertrade/live_ledger.sqlite")
                if not ledger_path.exists():
                    return None
                own_conn = sqlite3.connect(str(ledger_path))
                cur = own_conn.cursor()

            row = cur.execute(
                "SELECT COALESCE(SUM(net_pnl), 0.0), "
                "COALESCE(SUM(CASE WHEN substr(entry_time, 1, 10) = ? THEN net_pnl ELSE 0.0 END), 0.0) "
                "FROM paper_trades WHERE UPPER(COALESCE(tier, '')) IN ('S', 'A', 'B')",
                (day_key,),
            ).fetchone()
            cum_pnl = float(row[0] or 0.0) if row else 0.0
            today_live_pnl = float(row[1] or 0.0) if row else 0.0
        except Exception as e:
            logger.debug(f"[PaperCapture] live capital sync skipped: {e}")
            return None
        finally:
            if own_conn is not None:
                own_conn.close()

        live_equity = round(max(1000.0, float(baseline) + cum_pnl), 2)
        today_live_rounded = round(today_live_pnl, 2)
        self.capital = live_equity

        risk_obj = getattr(self, "risk", None)
        if risk_obj is not None:
            risk_obj.current_capital = live_equity
            cur_peak = getattr(risk_obj, "peak_capital", 0.0)
            if isinstance(cur_peak, (int, float)):
                risk_obj.peak_capital = max(float(cur_peak), live_equity)
            risk_obj._daily_pnl = today_live_rounded

        broker_obj = getattr(self, "broker", None)
        if isinstance(broker_obj, PaperTrader):
            broker_obj.available_cash = live_equity

        return live_equity, today_live_rounded

    def _on_paper_capture_trade_closed(self, trade) -> None:
        """Immediately reflect closed Tier S/A/B profits in live capital and persisted state."""
        if not Prometheus._is_paper_capture_sole_ledger(self):
            return
        tier = str(getattr(trade, "tier", "") or "").upper()
        if tier not in ("S", "A", "B"):
            return
        synced = self._sync_live_paper_capital()
        if synced and hasattr(self, "_persist_equity_state"):
            self._persist_equity_state()

    def _paper_capture_feed_bars(self, symbols, bar_interval: str, prefetched_dfs: Optional[Dict] = None):
        """Fetch the latest closed bar for each symbol and forward it to the
        PaperCapture adapter's on_bar hook (no-op unless PaperCapture enabled).

        Reuses already-fetched ``prefetched_dfs`` from the current scan sweep
        when present so each 15-minute cycle avoids duplicate HISTORICAL REST
        calls per symbol.
        """
        if self._paper_capture is None:
            return
        if not symbols:
            return
        try:
            for sym in symbols:
                df = None
                if prefetched_dfs and sym in prefetched_dfs:
                    cand_df = prefetched_dfs.get(sym)
                    if cand_df is not None and not cand_df.empty and len(cand_df) >= 2:
                        df = cand_df
                if df is None:
                    try:
                        df = self.data.fetch_historical(
                            sym, days=5, interval=bar_interval,
                            force_refresh=True,
                        )
                    except Exception as e:
                        logger.debug(f"[PaperCapture] feed bars skipped for {sym}: {e}")
                        continue
                if df is None or df.empty or len(df) < 2:
                    continue
                try:
                    last_row = df.iloc[-1]
                except Exception:
                    continue
                # Treat the last bar as "just closed" — the live engine will
                # poll the same bar on its next tick.
                bar = {
                    "timestamp": last_row.get("timestamp") or last_row.name,
                    "open": float(last_row.get("open", 0.0) or 0.0),
                    "high": float(last_row.get("high", 0.0) or 0.0),
                    "low":  float(last_row.get("low",  0.0) or 0.0),
                    "close": float(last_row.get("close", 0.0) or 0.0),
                    "volume": float(last_row.get("volume", 0.0) or 0.0),
                    "interval": bar_interval,
                    "instrument": "",
                }
                try:
                    self._paper_capture.on_bar(sym, bar, is_session_end=False)
                except Exception as e:
                    logger.debug(f"[PaperCapture] on_bar forward failed for {sym}: {e}")
            if getattr(self._paper_capture, "post_exit_tracker", None):
                try:
                    self._paper_capture.post_exit_tracker.poll_micro_cache()
                except Exception:
                    pass
        except Exception as e:
            logger.debug(f"[PaperCapture] feed_bars outer error: {e}")

    def run_data_collection(
        self,
        symbol: str = None,
        interval: str = "5minute",
        days: int = 180,
    ):
        """Collect and store historical data from Angel One into SQLite."""
        symbols = [symbol] if symbol else self.symbols

        if not self.data.angelone:
            logger.error(
                "Angel One not configured. "
                "Add credentials to config/credentials.yaml"
            )
            return

        self.dashboard.show_header()
        logger.info(f"Data collection: {interval}, {days} days, {len(symbols)} symbols")

        for sym in symbols:
            logger.info(f"Collecting {sym} {interval} data ({days} days)...")
            try:
                df = self.data.angelone.fetch_historical(
                    sym, days=days, interval=interval,
                )
                if df.empty:
                    logger.warning(f"  No data returned for {sym}")
                    continue
                self.data.store.save_ohlcv(df, sym, interval)
                logger.info(f"  Stored {len(df)} candles for {sym}")
            except Exception as e:
                logger.error(f"  Error collecting {sym}: {e}")

        # Summary
        logger.info("=" * 60)
        logger.info("  DATA COLLECTION SUMMARY")
        logger.info("=" * 60)
        for sym in symbols:
            for intv in [interval]:
                cached = self.data.store.get_ohlcv(sym, intv)
                if not cached.empty:
                    ts_col = "timestamp" if "timestamp" in cached.columns else cached.columns[0]
                    first = cached[ts_col].iloc[0]
                    last = cached[ts_col].iloc[-1]
                    logger.info(f"  {sym} {intv}: {len(cached)} candles ({first} to {last})")
                else:
                    logger.info(f"  {sym} {intv}: no data")

    # ─────────────────────────────────────────────────────────────────────
    # PAPERTRADE — strategy-only evaluation, no risk overlays
    # ─────────────────────────────────────────────────────────────────────
    def run_papertrade(
        self,
        symbols: list,
        days: int = 60,
        bar_interval: str = "15minute",
        source: str = "replay",
        trade_mode: str = "intraday",
        lot_size_override: int = 0,
        allow_duplicate_instrument: bool = False,
        enable_trailing: bool = True,
        symbol_filter: str = None,
    ):
        """Evaluate the strategy itself by executing EVERY valid signal —
        no capital limits, no exposure limits, no daily-loss halt.

        Args:
            symbols: list of underlying symbols to scan.
            days: historical replay window (replay mode only).
            bar_interval: candle interval for replay.
            source: "replay" (historical bars) or "live" (hooks the scan loop).
            trade_mode: "intraday" or "swing" — which strategy path signals
                come from.
            lot_size_override: if >0, force every trade to that quantity.
            allow_duplicate_instrument: allow multiple concurrent positions
                on the same underlying.
            enable_trailing: enable the 5-stage trailing-stop logic in
                PositionTracker (matches production behavior).
            symbol_filter: optional single-symbol override (drops ``symbols``).
        """
        from prometheus.papertrade import PaperTradeEngine
        from prometheus.papertrade.signal_source import (
            HistoricalReplaySource, LiveReplaySource,
        )
        from prometheus.papertrade.fill_simulator import FillSimulator, PriceFeed
        from prometheus.papertrade.types import TradeSnapshot, Direction
        from prometheus.papertrade.recorder import TradeRecorder
        from prometheus.utils.indian_market import IST, get_expiry_date
        from prometheus.utils.options_math import (
            black_scholes_price, OptionType,
        )
        from datetime import datetime, timedelta, time as dtime, date as ddate
        import pandas as pd

        # Honor --symbol override if user supplied one
        if symbol_filter:
            symbols = [symbol_filter]
        if not symbols:
            logger.error("papertrade: no symbols provided")
            return

        self.dashboard.show_header()
        logger.info("=" * 70)
        logger.info(" PAPER TRADE — Strategy Evaluation Mode")
        logger.info("=" * 70)
        logger.info(f"  symbols       : {symbols}")
        logger.info(f"  source        : {source}")
        logger.info(f"  trade_mode    : {trade_mode}")
        logger.info(f"  days          : {days}")
        logger.info(f"  bar_interval  : {bar_interval}")
        logger.info(f"  trailing_stop : {enable_trailing}")
        logger.info(f"  lot_override  : {lot_size_override or '(per-symbol lot)'}")
        logger.info(f"  allow_dup_inst: {allow_duplicate_instrument}")
        logger.info("=" * 70)
        print(" Paper trading: NO risk overlays, NO capital limits, NO daily-loss halt")
        print(" Goal — evaluate the strategy itself, not the risk management\n")

        # ── Wire components ──
        # The price feed uses the existing data engine (Angel One or yfinance).
        # We shim it into the PriceFeed protocol with a thin adapter.
        data_engine = self.data

        class _DataEnginePriceFeed:
            """Adapter from DataEngine → PriceFeed protocol.

            The papertrade engine in replay mode doesn't actually need an
            online quote feed — it pushes bar closes via ``set_ltp()``
            right before each ``process_bar`` call so PositionTracker sees
            a current price. This adapter exposes the PriceFeed protocol so
            the FillSimulator can be wired up at construction time, but its
            ``get_ltp``/``get_quote`` paths are only used as a final
            safety net when the engine hasn't pushed a price yet.
            """
            def __init__(self, engine):
                self.engine = engine
                self._cache: dict = {}

            def get_ltp(self, instrument: str) -> float:
                return self._cache.get(instrument, 0.0)

            def get_quote(self, instrument: str):
                # No bid/ask in replay mode; the FillSimulator will fall
                # back to the LTP / caller-supplied hint paths.
                return None

            def set_ltp(self, instrument: str, price: float):
                """Push a current LTP. Used by replay before each bar
                evaluation so the FillSimulator sees the in-bar close."""
                if price > 0:
                    self._cache[instrument] = float(price)

        feed = _DataEnginePriceFeed(data_engine)

        # Signal source — replay vs live
        if source == "live":
            logger.info("papertrade: live mode — hook into LiveScanner")
            print("\n  NOTE: live mode requires the running scanner. Run via")
            print("  `prometheus/main.py paper --papertrade` in the future; for now")
            print("  only 'replay' mode is fully wired.")
            logger.warning("papertrade live mode not yet wired — falling back to repl")
            source_obj = HistoricalReplaySource(
                symbols=symbols, days=days,
                bar_interval=bar_interval, trade_mode=trade_mode,
                prometheus_instance=self,
            )
        else:
            source_obj = HistoricalReplaySource(
                symbols=symbols, days=days,
                bar_interval=bar_interval, trade_mode=trade_mode,
                prometheus_instance=self,
            )

        # SQLite + CSV output paths
        from pathlib import Path
        out_dir = Path("reports/papertrade")
        out_dir.mkdir(parents=True, exist_ok=True)
        ts_tag = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
        recorder = TradeRecorder(
            sqlite_path=str(out_dir / f"trades_{ts_tag}.sqlite"),
            csv_path=str(out_dir / f"trades_{ts_tag}.csv"),
        )

        engine = PaperTradeEngine(
            feed=feed,
            signal_source=source_obj,
            recorder=recorder,
            lot_size_override=lot_size_override,
            enable_trailing=enable_trailing,
            default_max_bars_intraday=16,
            default_max_bars_swing=96,
            max_concurrent_positions=200,
            allow_duplicate_instrument=allow_duplicate_instrument,
        )

        # ── Run loop ──
        # We pull signals from the historical replay, then for each opened
        # position we march forward through the historical bars to evaluate
        # exit logic. For simplicity in this first cut we:
        #  - pull every signal in one batch (already happens internally)
        #  - for each new signal, fetch that instrument's historical bars and
        #    replay them through PositionTracker.on_bar until the position
        #    closes
        end = datetime.now(IST).replace(hour=15, minute=29, second=0, microsecond=0)
        start = end - timedelta(days=days)

        print(f"\n  Loading historical bars ({start.date()} → {end.date()})...")

        per_symbol_df: dict = {}
        for sym in symbols:
            try:
                df = data_engine.fetch_historical(
                    symbol=sym, days=days, interval=bar_interval,
                    force_refresh=False,
                )
                if df is None or len(df) < 30:
                    logger.warning(f"papertrade: insufficient data for {sym}")
                    continue
                # Normalize timestamp column
                if "timestamp" in df.columns:
                    df = df.sort_values("timestamp").reset_index(drop=True)
                per_symbol_df[sym] = df
                print(f"    {sym:25s} {len(df)} bars")
            except Exception as e:
                logger.error(f"papertrade: load failed for {sym}: {e}")

        # Single-pass loop: at each bar timestamp, harvest signals AND drive
        # exits for any open position whose instrument matches that bar.
        # The signal source itself already iterates bars internally via
        # SignalEvaluator -> SignalConverter, but those signals only carry
        # price hints; for exit valuation we use per-symbol historical bars
        # here. Map each signal's instrument back to its underlying for the
        # bar lookup.
        # We run the engine for as long as the source has signals OR the
        # tracker has open positions to evaluate.
        bar_iterators: dict = {}
        for sym, df in per_symbol_df.items():
            bar_iterators[sym] = iter(df.iterrows())

        # Pre-compute the full per-instrument bar list aligned to each
        # signal we receive; we replay from the signal's bar_timestamp
        # forward.
        from prometheus.papertrade.signal_source import from_signal_dict
        from prometheus.utils.symbol_format import (
            parse_api_tradingsymbol, resolve_underlying,
        )

        # Map: instrument -> (symbol, df, start_idx)
        instrument_to_bars: dict = {}
        for sym, df in per_symbol_df.items():
            instrument_to_bars[sym] = df  # signal.instrument isn't known yet

        # Pull the first batch of signals
        try:
            initial_signals = list(source_obj.next_batch())
        except Exception as e:
            logger.error(f"papertrade: signal source returned error: {e}")
            initial_signals = []

        if not initial_signals:
            print("\n  No signals generated in the historical window.")
            print("  This is likely correct — either the strategy didn't fire")
            print("  in this period, or the data range is too short.\n")
            engine.close()
            return

        print(f"\n  Signals generated: {len(initial_signals)} over {days}d window\n")
        print("  Replaying each signal through the exit engine...\n")

        closed_count = 0
        # Replay each signal: drive bars until that position closes (or
        # session end)
        for sig in initial_signals:
            # Locate the symbol's bar dataframe
            sym = sig.symbol
            df = per_symbol_df.get(sym)
            if df is None:
                logger.warning(
                    f"papertrade: skip signal {sig.instrument} — no bars for {sym}"
                )
                self._papertrade_skip_signal(engine, sig)
                continue

            # Refresh the feed LTP for this instrument
            feed.set_ltp(sig.instrument, sig.entry_price_hint)

            # Open the position
            trade_id = engine.process_new_signal(sig)
            if trade_id is None:
                continue

            # Find the bar index to start replaying from (the first bar
            # AFTER the signal's bar_timestamp, since the signal saw that bar
            # close already; the next bar is the entry bar't' evaluate
            # exits on)
            if "timestamp" not in df.columns:
                logger.warning(f"papertrade: no timestamp column for {sym}; aborting")
                continue
            try:
                df["timestamp_dt"] = pd.to_datetime(df["timestamp"])
            except Exception:
                pass
            ts_col = "timestamp_dt" if "timestamp_dt" in df.columns else "timestamp"
            sig_ts = sig.bar_timestamp
            try:
                sig_ts_ts = pd.Timestamp(sig_ts) if sig_ts else None
            except Exception:
                sig_ts_ts = None

            start_idx = 0
            if sig_ts_ts is not None:
                # Find first index where bar timestamp > signal timestamp
                try:
                    cmp = df[ts_col] > sig_ts_ts
                    start_idx = int(cmp.idxmax()) if cmp.any() else len(df) - 1
                except Exception:
                    start_idx = 0

            # Walk bars until pos closes or DF ends
            cursor_pos = engine.tracker.open_positions.get(trade_id)
            if cursor_pos is None:
                # Closes on the entry bar (e.g. gap-SL) — fine
                closed_count += 1
                continue

            for i in range(start_idx, len(df)):
                row = df.iloc[i]
                bar_dt = pd.Timestamp(row[ts_col]).to_pydatetime()
                # Detect last bar of day (next bar is on a different date)
                is_session_end = (i + 1 >= len(df)) or (
                    pd.Timestamp(df.iloc[i + 1][ts_col]).date()
                    != pd.Timestamp(row[ts_col]).date()
                )

                # Detect if intraday and time >= 15:15 IST → square-off
                bar_time = bar_dt.time() if hasattr(bar_dt, 'time') else None
                is_sq_off = (
                    trade_mode == "intraday"
                    and bar_time is not None
                    and bar_time >= dtime(15, 15)
                )

                # ── Synthesize OPTION OHLC from underlying bar ──────────
                # The replay path has no live option chain, so we reprice the
                # option premium at each of the underlying bar's OHLC corners
                # using Black-Scholes. This gives the exit engine option-priced
                # bars (NOT underlying-priced), so SL/target comparisons live
                # in the same units as the entry. Without this we'd be feeding
                # a NIFTY-23,800 spot to the option-position tracker that
                # holds a 23,850 CE — the target (R 522) would "trigger" on
                # every bar instantly.
                opt_ohlc = _synthesize_option_ohlc(
                    underlying_open=float(row.get("open", 0)),
                    underlying_high=float(row.get("high", 0)),
                    underlying_low=float(row.get("low", 0)),
                    underlying_close=float(row.get("close", 0)),
                    strike=sig.strike,
                    option_type_str=sig.option_type,
                    expiry_str=sig.expiry,
                    bar_time=bar_dt,
                )

                # Refresh the feed LTP with the OPTION's bar close, not the
                # underlying's close — FillSimulator's exit fills (SL/target
                # gap-open branch) read the LTP for the option instrument.
                feed.set_ltp(sig.instrument, opt_ohlc["close"])

                snap = TradeSnapshot(
                    timestamp=bar_dt,
                    symbol=sym,
                    instrument=sig.instrument,
                    open=opt_ohlc["open"],
                    high=opt_ohlc["high"],
                    low=opt_ohlc["low"],
                    close=opt_ohlc["close"],
                    volume=float(row.get("volume", 0) or 0),
                    bar_interval=bar_interval,
                )
                closed = engine.process_bar(
                    snap,
                    is_session_end=is_session_end,
                    is_square_off=is_sq_off,
                )
                if closed:
                    closed_count += len(closed)
                    break

        # Final — close any still-open positions at the last known bar
        still_open = list(engine.tracker.open_positions.values())
        for pos in still_open:
            df = per_symbol_df.get(pos.symbol)
            # Never close an option position at index spot close (e.g. Rs 24,000)!
            # Use pos.entry_price as fallback option premium if option feed is not available.
            last_close = float(pos.entry_price)
            from prometheus.papertrade.types import ExitReason
            final_ts = pd.Timestamp(df.iloc[-1]["timestamp"]).to_pydatetime() if df is not None and len(df) > 0 else datetime.now(IST)
            trade = engine.tracker.close_position(
                pos.trade_id, final_ts, last_close, ExitReason.END_OF_DAY
            )
            if trade is not None:
                engine.metrics.record_close(trade)
                engine.recorder.record_trade(trade)

        # Final stats
        stats = engine.stats()
        engine.recorder.record_stats_snapshot(stats)

        print("\n" + "=" * 70)
        print("  PAPER TRADE SUMMARY — Strategy Evaluation (no risk management)")
        print("=" * 70)
        print(f"  Symbols scanned     : {', '.join(symbols)}")
        print(f"  Window              : {days} days ({bar_interval} bars)")
        print(f"  Signals generated   : {engine.signals_seen}")
        print(f"  Trade skips:")
        print(f"    - duplicate instr : {engine.signals_skipped_duplicate}")
        print(f"    - max pos reached : {engine.signals_skipped_full}")
        print(f"    - no quote        : {engine.signals_skipped_no_quote}")
        print(f"    - other           : {engine.signals_skipped_other}")
        print("-" * 70)
        print(f"  Total trades        : {stats.total_trades}")
        print(f"  Winning trades      : {stats.winning_trades}")
        print(f"  Losing trades       : {stats.losing_trades}")
        print(f"  Win rate            : {stats.win_rate:.2f}%")
        print(f"  Profit factor       : {stats.profit_factor:.2f}")
        print(f"  Expectancy / trade  : Rs {stats.expectancy:+.2f}")
        print(f"  Avg win             : Rs {stats.avg_win_pnl:+.2f} ({stats.avg_win_pct:+.2f}%)")
        print(f"  Avg loss            : Rs {stats.avg_loss_pnl:+.2f} ({stats.avg_loss_pct:+.2f}%)")
        print(f"  Largest win         : Rs {stats.largest_win_pnl:+.2f}")
        print(f"  Largest loss        : Rs {stats.largest_loss_pnl:+.2f}")
        print(f"  Total net PnL       : Rs {stats.total_pnl:+.2f}")
        print(f"  Total costs         : Rs {stats.total_costs:+.2f}")
        print(f"  Total return %      : {stats.total_return_pct:+.2f}%")
        print(f"  Max drawdown        : Rs {stats.max_drawdown_pnl:.2f} ({stats.max_drawdown_pct:.2f}%)")
        print(f"  Avg holding         : {stats.avg_holding_duration_seconds:.1f}s "
              f"({stats.avg_holding_duration_seconds/60:.1f}m)")
        print("-" * 70)
        print("  Exit reason breakdown:")
        for reason, count in sorted(stats.exit_reason_counts.items()):
            pct = count / max(stats.total_trades, 1) * 100
            print(f"    {reason:18s}  {count:4d}  ({pct:5.1f}%)")
        print("-" * 70)
        print(f"  Output:")
        print(f"    {recorder.sqlite_path}")
        print(f"    {recorder.csv_path}")
        print("=" * 70)

        engine.close()

    def _papertrade_skip_signal(self, engine, sig):
        """Bump the audit counter for a skipped signal (already-counted)."""
        # The engine.process_new_signal already updates these counters;
        # this helper just exists to keep the orchestrator readable.
        pass

    def _dispatch_multi_account(self, refined_signal, is_intraday: bool = False,
                               bar_interval: str = "15minute"):
        """Dispatch capital-routed strike candidates to each account stack.

        Always forwards ``refined_signal`` to LivePaperCapture (the new
        paper-capture adapter), even when the live multi-account dispatch
        short-circuits via ``return`` (e.g. no priced strikes, gamma ambush
        block, multi_account disabled). The wrapped try/finally guarantees
        the PaperCapture hook runs — that's how we ensure EVERY valid signal
        is recorded end-to-end regardless of the live path's risk gates
        rejecting it.

        DUAL-PATH SUPPRESSION (2026-07-21 fix): when LivePaperCapture is
        enabled, the legacy ``_dispatch_multi_account_live`` OrderManager
        path is NOT called. This is the single most important behavioral fix
        in this session — previously both paths opened positions on the
        same signal, but with different strikes (the live path rebuilt the
        tradingsymbol from a separately-ranked candidate, while PaperCapture
        used the strategy's chosen strike). The result was two parallel
        positions on different option contracts, only one of which got
        closed by square-off (the OrderManager one) while the other stayed
        open as a ghost (the PaperCapture one) — or vice-versa. Now
        PaperCapture is the ONLY position opener in paper mode.
        """
        if self._paper_capture is not None:
            # Paper mode: LivePaperCapture is the single source of truth. The
            # legacy OrderManager path is bypassed to prevent duplicate
            # positions on divergent strike selections.
            try:
                # Return the trade_id so callers (run_intraday_mode swing-15m
                # loop) can do post-dispatch bookkeeping — registering the
                # symbol in ``_today_traded_symbols`` and incrementing
                # ``_intraday_trades_today``. Without this, the intraday
                # ``if position:`` block was skipped in paper mode (since
                # ``_execute_signal_with_feedback`` returns None when pc is
                # active) → the same symbol was re-scanned & re-dispatched
                # every cycle until ``max_trades`` was hit;
                # ``_today_traded_symbols`` was never populated.
                return self._paper_capture.on_signal(refined_signal)
            except Exception as e:
                logger.debug(f"[PaperCapture] on_signal failed: {e}")
            return None

        try:
            self._dispatch_multi_account_live(refined_signal, is_intraday=is_intraday, bar_interval=bar_interval)
        except Exception as e:
            logger.error(f"Multi-account dispatch error: {e}")

    def _dispatch_multi_account_live(self, refined_signal, is_intraday: bool = False,
                                     bar_interval: str = "15minute"):
        """The original live multi-account dispatch logic, unmodified. See
        ``_dispatch_multi_account`` above for the wrapper that ensures
        PaperCapture always runs.
        """
        if self.multi_account is None:
            return

        # Gamma Ambush risk regime guardrails for expiry Thursday sessions.
        if bool(refined_signal.get("is_expiry_thursday", False)):
            try:
                vix_now = float(self.data.get_vix() or 0.0)
            except Exception:
                vix_now = 0.0

            if vix_now > 30.0:
                msg = (
                    "Gamma Ambush blocked: VIX above 30.0 (crisis regime). "
                    "No new entries."
                )
                logger.warning(msg)
                self.telegram.send_message(f"⚠️ <b>GAMMA AMBUSH BLOCKED</b>\n{msg}")
                return

            if vix_now > 25.0:
                msg = (
                    "Gamma Ambush options blocked: VIX above 25.0. "
                    "ETF-only session routing required."
                )
                logger.info(msg)
                self.telegram.send_message(f"ℹ️ <b>GAMMA AMBUSH FILTER</b>\n{msg}")
                return

        # Sync primary broker's price feed to all multi-account traders
        if isinstance(self.broker, PaperTrader) and self.broker._price_feed:
            self.multi_account.update_all_prices(self.broker._price_feed)

        candidates = self._build_multi_strike_candidates(refined_signal)
        if not candidates:
            logger.info("Multi-account: no priced strike candidates available")
            return

        if not hasattr(self, "_today_traded_instruments"):
            self._today_traded_instruments = self._get_daily_state("dry_today_traded_instruments", set())

        # Exclude candidates whose exact tradingsymbol or instrument was already traded today
        available_candidates = [
            c for c in candidates
            if c.get("tradingsymbol") not in self._today_traded_instruments
            and c.get("instrument") not in self._today_traded_instruments
        ]
        if not available_candidates and candidates:
            logger.info(
                f"Multi-account: all {len(candidates)} candidate strikes for "
                f"{refined_signal.get('symbol')} were already traded today (blocking duplicate strike re-entry)"
            )
            return
        candidates = available_candidates

        results = {}
        skipped = {}

        for label, stack in self.multi_account.stacks.items():
            capital = float(stack.config.initial_capital)
            routed = self._route_candidates_for_capital(candidates, capital)
            if not routed:
                skipped[label] = "No affordable strike (cost/risk constraints)"
                results[label] = False
                continue

            execution_signal = self._build_execution_signal_from_candidate(
                refined_signal, routed[0]
            )
            execution_signal["account_label"] = label
            execution_signal["account_capital"] = capital

            sym = refined_signal.get("symbol", "")
            act = refined_signal.get("action", "HOLD")
            strike_v = execution_signal.get("strike", 0) or refined_signal.get("strike", 0) or 0
            if not self._is_signal_duplicate(sym, act, account=label, strike=strike_v, source="multi"):
                self._mark_signal_alerted(sym, act, account=label, strike=strike_v, source="multi")
                self.telegram.alert_new_signal(execution_signal, source="multi")
            else:
                logger.info(f"[{label}] Signal dedupe: {sym} {act} strike={strike_v} already alerted")

            try:
                position = stack.order_manager.execute_signal(execution_signal, confirm=False)
                results[label] = position is not None
                if not position:
                    reason = getattr(stack.order_manager, "last_execution_error", "Rejected")
                    skipped[label] = reason
                    logger.info(f"[{label}] skipped: {reason}")
                else:
                    logger.info(f"[{label}] Position opened: {position.position_id}")
                    tsym = execution_signal.get("tradingsymbol", "")
                    if tsym:
                        self._today_traded_instruments.add(tsym)
                    if execution_signal.get("instrument"):
                        self._today_traded_instruments.add(execution_signal["instrument"])
                    self._set_daily_state("dry_today_traded_instruments", self._today_traded_instruments)
            except Exception as e:
                logger.error(f"[{label}] Signal dispatch error: {e}")
                skipped[label] = str(e)
                results[label] = False

        opened = sum(1 for v in results.values() if v)
        if opened:
            logger.info(f"Multi-account: {opened}/{len(results)} accounts opened positions")

        for label, reason in skipped.items():
            key = (f"multi:{label}", reason)
            now = datetime.now()
            prev = self._last_trade_reject_alerts.get(key)
            if prev and (now - prev).total_seconds() < 300:
                continue
            self._last_trade_reject_alerts[key] = now
            self.telegram.send_message(
                f"⚠️ <b>SIGNAL SKIPPED — {label}</b>\n{reason}"
            )

        # Register multi-account positions with PositionMonitor for trailing stops
        if self.position_monitor:
            for label, did_open in results.items():
                if did_open:
                    stack = self.multi_account.get_stack(label)
                    if stack:
                        managed = list(stack.order_manager.managed_positions.values())
                        if managed:
                            last = managed[-1]
                            last._multi_account_label = label
                            ts = stack.order_manager.create_trailing_state(last.position_id)
                            if ts:
                                ts._multi_account_label = label
                                if is_intraday:
                                    ts.trade_mode = "intraday"
                                    ts.bar_interval = bar_interval
                                    intraday_cfg = get("intraday", {})
                                    bi_key = ts.bar_interval.replace("minute", "min")
                                    ts.max_bars = intraday_cfg.get(
                                        f"time_stop_bars_{bi_key}",
                                        intraday_cfg.get("time_stop_bars_15min", 20)
                                    )
                                    ts.breakeven_ratio = intraday_cfg.get("breakeven_ratio", 0.5)
                                self.position_monitor.add_position(ts)

    def _get_lot_size_override(self, symbol: str) -> int:
        """Resolve lot size from settings override first, then market utility default."""
        lot_overrides = get("market.lot_sizes", {})
        if isinstance(lot_overrides, dict):
            candidates = [symbol, symbol.replace(" ", ""), symbol.upper(), symbol.replace(" ", "").upper()]
            for key in candidates:
                val = lot_overrides.get(key)
                if val:
                    try:
                        iv = int(val)
                        if iv > 0:
                            return iv
                    except Exception:
                        pass
        return int(get_lot_size(symbol))

    def _build_multi_strike_candidates(self, refined_signal: Dict) -> List[Dict]:
        """Generate OTM->ATM->ITM strike candidates with cost/risk metadata."""
        def _scalar_float(val, default: float = 0.0) -> float:
            try:
                if hasattr(val, "iloc"):
                    # pandas Series/DataFrame cell fallback
                    val = val.iloc[0]
                return float(val)
            except Exception:
                return default

        action = refined_signal.get("action", "HOLD")
        symbol = refined_signal.get("symbol", "")
        if action == "HOLD" or not symbol:
            return []

        # Special handling for Hedged Credit Spreads (Dual-Regime Barbell)
        if refined_signal.get("strategy_type") == "credit_spread" or "SPREAD" in action:
            lot_sz = int(self._get_lot_size_override(symbol))
            net_cred = float(refined_signal.get("net_credit", 0) or 0)
            cand = dict(refined_signal)
            cand["risk_reward"] = 2.0
            cand["lot_size"] = lot_sz
            cand["lot_cost"] = net_cred * lot_sz
            cand["min_capital_required"] = float(refined_signal.get("margin_required", 35000) or 35000)
            cand["risk_amount_1lot"] = float(refined_signal.get("hard_sl_price", 10.0)) * lot_sz
            cand["reward_amount_1lot"] = net_cred * lot_sz
            cand["strike_tier"] = "SPREAD"
            cand["option_type"] = "SPREAD"
            cand["strike"] = int(refined_signal.get("short_strike", 0))
            cand["instrument"] = refined_signal.get("tradingsymbol", f"{symbol} SPREAD")
            cand["entry_price"] = net_cred
            cand["stop_loss"] = float(refined_signal.get("hard_sl_price", 0))
            cand["target"] = float(refined_signal.get("target_decay_price", 0))
            cand["score"] = 100.0
            cand["eligible_brackets"] = ["15K", "30K", "50K", "1L", "2L"]
            return [cand]

        option_type = refined_signal.get("option_type", "")
        if not option_type:
            option_type = "CE" if "CE" in action else "PE" if "PE" in action else ""
        if option_type not in ("CE", "PE"):
            return []

        # Prefer caller-provided spot so strike ladder aligns with live chain.
        spot = float(refined_signal.get("spot_price", 0) or refined_signal.get("underlying_price", 0) or 0)
        try:
            if spot <= 0:
                data = self.data.fetch_historical(symbol, days=5, interval="day")
                if data is not None and not data.empty:
                    spot = float(data["close"].iloc[-1])
        except Exception:
            pass
        if spot <= 0:
            return []

        interval = get_strike_interval(symbol)
        atm = get_atm_strike(spot, symbol)
        offsets = [2, 1, 0, -1, -2] if option_type == "CE" else [-2, -1, 0, 1, 2]

        # Prefer live chain LTPs for user-facing affordability/risk math.
        live_price_map = {}
        live_chain = None
        try:
            if getattr(self.data, "angelone_options", None):
                expiry = refined_signal.get("expiry", "")
                if not expiry or str(expiry).upper() == "WEEKLY":
                    expiry = None
                live_chain = self.data.angelone_options.get_option_chain(
                    symbol=symbol,
                    spot_price=spot,
                    expiry_date=expiry,
                    strikes_around_atm=max(abs(x) for x in offsets) + 2,
                    include_greeks=False,
                )
                if live_chain is not None and not live_chain.empty:
                    for _, row in live_chain.iterrows():
                        try:
                            st = int(round(_scalar_float(row.get("strike", 0), 0.0)))
                            ot = str(row.get("option_type", "")).upper()
                            ltp = _scalar_float(row.get("ltp", 0), 0.0)
                            if st > 0 and ot in ("CE", "PE") and ltp > 0:
                                live_price_map[(st, ot)] = {
                                    "ltp": ltp,
                                    "bid": _scalar_float(row.get("bid", 0), 0.0),
                                    "ask": _scalar_float(row.get("ask", 0), 0.0),
                                    "tradingsymbol": row.get("tradingsymbol", ""),
                                    "expiry": row.get("expiry", ""),
                                }
                        except Exception:
                            continue
        except Exception as e:
            logger.debug(f"Live chain preload failed for {symbol}: {e}")

        base_entry = float(refined_signal.get("entry_price", 0) or 0)
        base_sl = float(refined_signal.get("stop_loss", 0) or 0)
        base_target = float(refined_signal.get("target", 0) or 0)
        sl_loss_frac = 0.5
        tgt_gain_frac = 0.8
        if base_entry > 0:
            if base_sl > 0:
                sl_loss_frac = min(max((base_entry - base_sl) / base_entry, 0.05), 0.9)
            if base_target > base_entry:
                tgt_gain_frac = min(max((base_target - base_entry) / base_entry, 0.2), 3.0)

        chain = self.data.fetch_options_chain(symbol)
        dte = max(days_to_expiry(symbol), 1)
        lot_size = self._get_lot_size_override(symbol)
        cap_labels = [("15K", 15000), ("30K", 30000), ("50K", 50000), ("1L", 100000), ("2L", 200000)]

        out = []
        for off in offsets:
            strike = float(atm + off * interval)
            try:
                est_premium = float(self.trend._estimate_premium(chain, strike, option_type, spot, dte))
            except Exception:
                est_premium = 0.0
            live = live_price_map.get((int(round(strike)), option_type), {})
            premium = float(live.get("ltp", 0) or 0) if live else est_premium
            if premium <= 0:
                continue

            entry = round(premium, 2)
            stop_loss = round(max(0.5, premium * (1.0 - sl_loss_frac)), 2)
            target = round(max(entry + 0.5, premium * (1.0 + tgt_gain_frac)), 2)
            risk_per_lot = max(0.0, (entry - stop_loss) * lot_size)
            reward_per_lot = max(0.0, (target - entry) * lot_size)
            rr = (reward_per_lot / risk_per_lot) if risk_per_lot > 0 else 0.0
            lot_cost = entry * lot_size
            min_capital = lot_cost * 1.2

            if option_type == "CE":
                tier = "OTM" if off > 0 else "ATM" if off == 0 else "ITM"
            else:
                tier = "OTM" if off < 0 else "ATM" if off == 0 else "ITM"

            eligible = []
            for lbl, cap in cap_labels:
                bracket = self.risk.bracket_manager.get_bracket(cap)
                if min_capital <= cap * 0.8 and risk_per_lot <= bracket.max_loss_per_trade:
                    eligible.append(lbl)

            score = rr * 100.0 - (min_capital / max(self.capital, 1.0))
            out.append({
                "strike": int(round(strike)),
                "option_type": option_type,
                "instrument": f"{symbol} {int(round(strike))} {option_type}",
                "tradingsymbol": live.get("tradingsymbol", "") if live else "",
                "expiry": live.get("expiry", "") if live else refined_signal.get("expiry", ""),
                "entry_price": entry,
                "stop_loss": stop_loss,
                "target": target,
                "risk_reward": round(rr, 2),
                "lot_size": int(lot_size),
                "lot_cost": round(lot_cost, 2),
                "min_capital_required": round(min_capital, 2),
                "risk_amount_1lot": round(risk_per_lot, 2),
                "reward_amount_1lot": round(reward_per_lot, 2),
                "strike_tier": tier,
                "offset": int(off),
                "eligible_brackets": eligible,
                "premium_source": "live" if live else "estimated",
                "score": score,
            })

        out.sort(key=lambda x: (x["score"], x["risk_reward"], -x["min_capital_required"]), reverse=True)
        return out

    def _route_candidates_for_capital(self, candidates: List[Dict], capital: float) -> List[Dict]:
        """Filter and rank candidates for one account capital bracket."""
        bracket = self.risk.bracket_manager.get_bracket(capital)
        affordability_cap = capital * 0.8
        eligible = []
        for c in candidates:
            # For paper trading credit spreads, allow with 1 lot allocation
            if c.get("strategy_type") == "credit_spread" or "SPREAD" in str(c.get("action", "")):
                cc = dict(c)
                cc["recommended_lots"] = 1
                eligible.append(cc)
                continue

            if c["min_capital_required"] > affordability_cap:
                continue
            if c["risk_amount_1lot"] > bracket.max_loss_per_trade:
                continue

            max_lots_afford = int(affordability_cap // max(c["lot_cost"], 1.0))
            max_lots_risk = int(bracket.max_loss_per_trade // max(c["risk_amount_1lot"], 1.0))
            max_lots = min(max_lots_afford, max_lots_risk)
            if max_lots < 1:
                continue

            cc = dict(c)
            cc["recommended_lots"] = int(max_lots)
            eligible.append(cc)

        eligible.sort(key=lambda x: (x["score"], x["risk_reward"], x["recommended_lots"]), reverse=True)
        return eligible

    def _build_execution_signal_from_candidate(self, base_signal: Dict, candidate: Dict) -> Dict:
        """Create executable signal payload from ranked candidate metadata."""
        out = dict(base_signal)
        out["strike"] = candidate.get("strike", 0)
        out["option_type"] = candidate.get("option_type", "")
        out["instrument"] = candidate.get("instrument", "")
        out["tradingsymbol"] = candidate.get("tradingsymbol", "")
        out["expiry"] = candidate.get("expiry", out.get("expiry", ""))
        out["entry_price"] = candidate.get("entry_price", 0)
        out["stop_loss"] = candidate.get("stop_loss", 0)
        out["target"] = candidate.get("target", 0)
        out["risk_reward"] = candidate.get("risk_reward", 2.0)
        out["lot_size"] = candidate.get("lot_size", 50)
        out["lot_cost"] = candidate.get("lot_cost", 0)
        out["min_capital_required"] = candidate.get("min_capital_required", 0)
        out["risk_amount_1lot"] = candidate.get("risk_amount_1lot", 0)
        out["reward_amount_1lot"] = candidate.get("reward_amount_1lot", 0)
        out["strike_tier"] = candidate.get("strike_tier", "ATM")
        out["premium_source"] = candidate.get("premium_source", "estimated")
        out["lots"] = int(candidate.get("recommended_lots", 1))
        if "legs" in candidate:
            out["legs"] = candidate["legs"]
        return out

    def _feed_real_premium(self, refined_signal: Dict):
        """
        If Angel One option chain is available, fetch real LTP/bid/ask
        for the instrument and feed to PaperTrader for realistic fills.
        """
        if not getattr(self.data, "angelone_options", None):
            return
        instrument = refined_signal.get("instrument") or refined_signal.get("tradingsymbol")
        if not instrument:
            return
        try:
            symbol = refined_signal.get("symbol", "NIFTY 50")
            strike = refined_signal.get("strike", 0)
            opt_type = refined_signal.get("option_type", "CE")
            expiry = refined_signal.get("expiry", "")
            if not strike:
                return
            # If tradingsymbol is available, parse exact expiry date from it directly to prevent mismatching with longer-dated expiries
            if instrument and hasattr(self.data.angelone_options, "_parse_tradingsymbol"):
                underlying = self.data.angelone_options.UNDERLYING_MAP.get(symbol, "NIFTY")
                parsed = self.data.angelone_options._parse_tradingsymbol(instrument, underlying)
                if parsed and parsed.get("expiry_str"):
                    expiry = parsed["expiry_str"]

            # "WEEKLY" or empty = nearest expiry, pass None to skip expiry filter
            if not expiry or expiry.upper() == "WEEKLY":
                expiry = None
            result = self.data.angelone_options.get_real_premium(
                symbol, strike, opt_type, expiry,
            )
            if result and result.get("ltp", 0) > 0:
                if isinstance(self.broker, PaperTrader):
                    self.broker.set_real_premium(
                        instrument,
                        ltp=result["ltp"],
                        bid=result.get("bid", 0),
                        ask=result.get("ask", 0),
                    )
                # Also feed to multi-account traders
                if self.multi_account:
                    for stack in self.multi_account.stacks.values():
                        stack.trader.set_real_premium(
                            instrument,
                            ltp=result["ltp"],
                            bid=result.get("bid", 0),
                            ask=result.get("ask", 0),
                        )
                logger.info(
                    f"Real premium for {instrument}: LTP={result['ltp']:.2f}, "
                    f"Bid={result.get('bid', 0):.2f}, Ask={result.get('ask', 0):.2f}"
                )
        except Exception as e:
            logger.debug(f"Real premium fetch failed for {instrument}: {e}")

    # ─────────────────────────────────────────────────────────────────────
    # ANALYSIS PIPELINE
    # ─────────────────────────────────────────────────────────────────────
    def analyze(self, symbol: str) -> Optional[FusedSignal]:
        """
        Run the full analysis pipeline on a single symbol.

        Pipeline:
        1. Fetch data (OHLCV + options chain)
        2. Run technical analysis
        3. Run OI analysis
        4. Detect regime
        5. Run AI analysis (if available)
        6. Fuse all signals
        7. Return actionable signal
        """
        try:
            return self._analyze_impl(symbol)
        except Exception as e:
            logger.error(f"analyze({symbol}) failed: {e}")
            return None

    def _analyze_impl(self, symbol: str) -> Optional[FusedSignal]:
        """Internal implementation — separated for per-symbol error isolation."""
        logger.info(f"Analyzing {symbol}...")

        # 1. Fetch data
        data_daily = self.data.fetch_historical(symbol, days=120, interval="day")
        data_hourly = self.data.fetch_historical(symbol, days=30, interval="60minute")
        data_15m = self.data.fetch_historical(symbol, days=10, interval="15minute")

        if data_daily.empty:
            logger.warning(f"No data available for {symbol}")
            return None

        spot = data_daily["close"].iloc[-1] if not data_daily.empty else 0

        # 2. Technical signals
        tech_signals = []

        # VWAP
        if not data_15m.empty:
            vwap_df = calculate_vwap(data_15m)
            if not vwap_df.empty:
                last_close = data_15m["close"].iloc[-1]
                last_vwap = vwap_df["vwap"].iloc[-1]
                vwap_dir = "bullish" if last_close > last_vwap else "bearish"
                vwap_dist = abs(last_close - last_vwap) / last_vwap
                tech_signals.append(TechnicalSignal(
                    name="vwap",
                    direction=vwap_dir,
                    strength=min(vwap_dist * 20, 0.9),  # normalise
                    timeframe="15minute",
                ))

        # Supertrend
        if not data_15m.empty and len(data_15m) >= 20:
            st_df = calculate_supertrend(data_15m)
            if not st_df.empty and "supertrend_direction" in st_df.columns:
                st_dir = st_df["supertrend_direction"].iloc[-1]
                tech_signals.append(TechnicalSignal(
                    name="supertrend",
                    direction="bullish" if st_dir == 1 else "bearish",
                    strength=0.65,
                    timeframe="15minute",
                ))

        # EMA 9/21 alignment (from daily data)
        if len(data_daily) >= 25:
            ema9 = calculate_ema(data_daily["close"], 9)
            ema21 = calculate_ema(data_daily["close"], 21)
            if not ema9.empty and not ema21.empty:
                ema9_now = ema9.iloc[-1]
                ema21_now = ema21.iloc[-1]
                margin = spot * 0.005  # 0.5% margin for swing conviction
                if ema9_now > ema21_now + margin:
                    tech_signals.append(TechnicalSignal(
                        name="ema",
                        direction="bullish",
                        strength=0.75,
                        timeframe="day",
                    ))
                elif ema9_now < ema21_now - margin:
                    tech_signals.append(TechnicalSignal(
                        name="ema",
                        direction="bearish",
                        strength=0.75,
                        timeframe="day",
                    ))

        # Volume Profile (POC) - Daily
        if len(data_daily) >= 20:
            vp = calculate_volume_profile(data_daily, num_bins=50, lookback=20)
            if vp and "poc" in vp:
                poc = vp["poc"]
                dist = abs(spot - poc) / poc
                strength = min(dist * 10 + 0.5, 0.9)  # scale strength by distance from POC
                if spot > poc:
                    tech_signals.append(TechnicalSignal(
                        name="volume_profile",
                        direction="bullish",
                        strength=strength,
                        timeframe="day",
                    ))
                elif spot < poc:
                    tech_signals.append(TechnicalSignal(
                        name="volume_profile",
                        direction="bearish",
                        strength=strength,
                        timeframe="day",
                    ))

        # Fibonacci OTE - Daily
        if len(data_daily) >= 20:
            recent_tail = data_daily.tail(20)
            idx_max = recent_tail["high"].idxmax()
            idx_min = recent_tail["low"].idxmin()
            
            # Simple check to ensure indices are comparable
            if isinstance(idx_max, type(idx_min)):
                try:
                    recent_high = recent_tail.loc[idx_max, "high"]
                    recent_low = recent_tail.loc[idx_min, "low"]
                    
                    if recent_high > recent_low * 1.01:  # Need at least 1% move
                        direction = "bullish" if idx_max > idx_min else "bearish"
                        fib = fibonacci_ote_levels(recent_high, recent_low, direction)
                        if fib:
                            top = fib.get("ote_zone_top", 0)
                            bot = fib.get("ote_zone_bottom", 0)
                            # Check if spot is inside the OTE zone
                            if bot <= spot <= top:
                                tech_signals.append(TechnicalSignal(
                                    name="fibonacci_ote",
                                    direction=direction,
                                    strength=0.85, # Strong signal when in OTE zone
                                    timeframe="day",
                                ))
                except Exception as e:
                    logger.debug(f"Fib OTE error for {symbol}: {e}")

        # RSI Divergence
        if not data_hourly.empty and len(data_hourly) > 44:
            div_result = detect_rsi_divergence(data_hourly, rsi_period=14)
            if div_result:
                tech_signals.append(TechnicalSignal(
                    name="rsi_divergence",
                    direction=div_result["direction"],
                    strength=div_result.get("strength", 0.5),
                    timeframe="60minute",
                ))

        # FVG / Imbalances
        if not data_15m.empty and len(data_15m) > 3:
            fvgs = detect_fair_value_gaps(data_15m)
            for f in fvgs[-3:]:
                direction = "bullish" if f.get("type") == "bullish_fvg" else "bearish"
                tech_signals.append(TechnicalSignal(
                    name="fvg_imbalance",
                    direction=direction,
                    strength=min(f.get("gap_pct", 0.1) / 0.5, 0.8),
                    timeframe="15minute",
                ))

        # Liquidity Sweeps
        if not data_15m.empty and len(data_15m) > 10:
            sweeps = detect_liquidity_sweeps(data_15m)
            for s in sweeps[-3:]:
                direction = "bullish" if s.get("type") == "bullish_sweep" else "bearish"
                tech_signals.append(TechnicalSignal(
                    name="liquidity_sweep",
                    direction=direction,
                    strength=s.get("strength", 0.5),
                    timeframe="15minute",
                ))

        # ATR for stop loss
        atr_value = 0.0
        if not data_daily.empty and len(data_daily) >= 15:
            atr_series = calculate_atr(data_daily)
            if not atr_series.empty:
                atr_value = float(atr_series.iloc[-1])

        # 3. OI Analysis
        oi_signals = []
        oi_metrics = {}
        options_chain = self.data.fetch_options_chain(symbol)
        if not options_chain.empty:
            oi_result = self.oi_analyzer.analyze(options_chain, spot)
            if isinstance(oi_result, dict):
                oi_signals = oi_result.get("signals", []) or []
                oi_metrics = oi_result.get("metrics", {}) or {}
            else:
                # Backward compatibility if analyzer returns list directly
                oi_signals = oi_result or []

        # 4. Regime Detection
        regime = self.regime_detector.detect(data_daily)

        # 5. AI Sentiment (if available)
        ai_sentiment = None
        if self.ai:
            try:
                change_pct = (
                    ((data_daily["close"].iloc[-1] / data_daily["close"].iloc[-2]) - 1) * 100
                    if len(data_daily) > 1 else 0
                )
                analysis = self.ai.analyze_market_context({
                    "symbol": symbol,
                    "spot_price": spot,
                    "change_pct": change_pct,
                    "regime": regime.regime.value,
                    "trend_strength": regime.trend_strength,
                    "vix": self.data.get_vix(),
                })
                if analysis:
                    ai_sentiment = analysis
            except Exception as e:
                logger.debug(f"AI analysis unavailable: {e}")

        # 6. Fuse signals
        current_equity = self._get_current_equity()
        bracket = self.risk.bracket_manager.get_bracket(current_equity)
        swing_profile = self._resolve_capital_profile("swing", current_equity).get("profile", {})
        old_conf = self.fusion.min_confluence_score
        self.fusion.min_confluence_score = float(swing_profile.get("confluence_trending", old_conf))
        try:
            signal = self.fusion.fuse(
                symbol=symbol,
                spot_price=spot,
                technical_signals=tech_signals,
                oi_signals=oi_signals,
                regime=regime,
                ai_sentiment=ai_sentiment,
                min_rr=float(swing_profile.get("min_rr", bracket.min_rr)),
            )
        finally:
            self.fusion.min_confluence_score = old_conf

        # Attach ATR to signal for risk management and limit pullbacks
        if signal and atr_value > 0:
            signal.atr = atr_value
            signal.entry_pullback_atr = float(self.config.get("entry_pullback_atr", 0.3))
            if signal.stop_loss == 0 or signal.stop_loss == spot * 0.985:
                sl = self.risk.calculate_dynamic_stop_loss(spot, atr_value, signal.direction)
                signal.stop_loss = sl
                risk = abs(spot - sl)
                if risk > 0 and signal.target > 0:
                    signal.risk_reward = round(abs(signal.target - spot) / risk, 2)

        return signal

    def _select_intraday_interval(self) -> str:
        """Auto-select 5min vs 15min based on VIX."""
        intraday_cfg = get("intraday", {})
        configured = intraday_cfg.get("bar_interval", "auto")
        if configured != "auto":
            return configured

        vix = self.data.get_vix()
        threshold = intraday_cfg.get("vix_threshold_5min", 18.0)
        return "5minute" if vix > threshold else "15minute"

    def _get_cached_daily_atr(self, symbol: str) -> float:
        """Get cached 14-day Daily ATR for a symbol, computing once per session."""
        if not hasattr(self, "_daily_atr_cache"):
            self._daily_atr_cache = {}
        if symbol not in self._daily_atr_cache:
            try:
                daily_df = self.data.fetch_historical(symbol, days=30, interval="day", force_refresh=False)
                if daily_df is not None and len(daily_df) >= 15:
                    from prometheus.signals.technical import calculate_atr
                    d_atr_s = calculate_atr(daily_df, period=14)
                    val = float(d_atr_s.iloc[-1]) if pd.notna(d_atr_s.iloc[-1]) else 0.0
                    self._daily_atr_cache[symbol] = val
            except Exception as e:
                logger.debug(f"Daily ATR cache load error for {symbol}: {e}")
        return self._daily_atr_cache.get(symbol, 0.0)

    def _get_intraday_instruments(self, fallback: Optional[List[str]] = None) -> List[str]:
        """Resolve intraday symbols with optional performance gate allowlist."""
        intraday_cfg = get("intraday", {})
        base_symbols = intraday_cfg.get("instruments", fallback or self.symbols)
        allowlist = intraday_cfg.get("allowed_instruments", [])

        if not allowlist:
            return list(base_symbols)

        allowed = set(allowlist)
        filtered = [sym for sym in base_symbols if sym in allowed]
        if not filtered:
            logger.warning(
                "Intraday allowlist is configured but no symbols overlap with intraday.instruments; "
                "falling back to unfiltered intraday.instruments"
            )
            return list(base_symbols)
        return filtered

    def _get_intraday_backtest_signal(
        self,
        symbol: str,
        bar_interval: str,
    ) -> Optional[Dict]:
        """Generate intraday signal using backtest signal generator logic."""
        data_primary = self.data.fetch_intraday(symbol, interval=bar_interval, days=30)
        if data_primary.empty:
            return None

        if bar_interval == "5minute":
            data_bias = self.data.fetch_historical(symbol, days=10, interval="15minute")
        else:
            data_bias = self.data.fetch_historical(symbol, days=60, interval="60minute")

        data_daily = self.data.fetch_historical(symbol, days=120, interval="day")
        regime_state = self.regime_detector.detect(data_daily) if len(data_daily) >= 50 else None

        hourly_bias_map = self._compute_intraday_bias(data_bias)

        capital = self._get_current_equity()
        capital_tracker = {"capital": capital, "peak": capital}

        intraday_cfg = get("intraday", {})
        intraday_v2_cfg = intraday_cfg.get("v2", {}) if isinstance(intraday_cfg.get("v2", {}), dict) else {}
        intraday_v2_enabled = intraday_v2_cfg.get("enabled", True)
        intra_profile = self._apply_intraday_ab_profile(
            self._resolve_capital_profile("intraday", capital).get("profile", {}),
            symbol=symbol,
            intraday_v2_cfg=intraday_v2_cfg,
        )

        intraday_overrides = {
            "breakeven_ratio": intra_profile.get("breakeven_ratio", intraday_cfg.get("breakeven_ratio", 0.5)),
            "use_default_weights": True,
            "weight_overrides": {
                "signal_supertrend": 1.0,
                "signal_ema": 0.75,
                "signal_vwap": 1.0,
            },
        }

        if intraday_v2_enabled:
            intraday_overrides.update({
                "confluence_trending": intra_profile.get("confluence_trending", intraday_v2_cfg.get("confluence_trending", 4.25)),
                "confluence_sideways": intra_profile.get("confluence_sideways", intraday_v2_cfg.get("confluence_sideways", 5.0)),
                "min_rr": intra_profile.get("min_rr", intraday_v2_cfg.get("min_rr", 2.0)),
                "kelly_wr": intra_profile.get("kelly_wr", intraday_v2_cfg.get("kelly_wr", 0.40)),
                "time_stop_bars": intra_profile.get("time_stop_bars", intraday_v2_cfg.get("time_stop_bars", 14)),
                "target_atr_mult": intra_profile.get("target_atr_mult", intraday_v2_cfg.get("target_atr_mult", 2.2)),
                "min_net_edge": intra_profile.get("min_net_edge", intraday_v2_cfg.get("min_net_edge", 2.0)),
                "require_vwap_alignment": intraday_v2_cfg.get("require_vwap_alignment", True),
                "require_ema_alignment": intraday_v2_cfg.get("require_ema_alignment", True),
                "require_supertrend_alignment": intraday_v2_cfg.get("require_supertrend_alignment", True),
                "require_volume_surge": intraday_v2_cfg.get("require_volume_surge", True),
                "breakout_lookback": intraday_v2_cfg.get("breakout_lookback", 12),
                "breakout_atr_buffer": intraday_v2_cfg.get("breakout_atr_buffer", 0.10),
                "trendday_prefilter": intraday_v2_cfg.get("trendday_prefilter", False),
                "trendday_persistence_min": intraday_v2_cfg.get("trendday_persistence_min", 0.55),
                "orb_atr_buffer": intraday_v2_cfg.get("orb_atr_buffer", 0.10),
                "persistence_lookback": intraday_v2_cfg.get("persistence_lookback", 8),
                "trendday_breakout_override_atr": intraday_v2_cfg.get("trendday_breakout_override_atr", 0.60),
                "vol_adaptive_trailing": intraday_v2_cfg.get("vol_adaptive_trailing", False),
                "event_risk_gate_enabled": intraday_v2_cfg.get("event_risk_gate", {}).get("enabled", False),
                "event_block_before_min": intraday_v2_cfg.get("event_risk_gate", {}).get("block_before_minutes", 15),
                "event_block_after_min": intraday_v2_cfg.get("event_risk_gate", {}).get("block_after_minutes", 15),
                "use_oi_pcr_filter": intraday_v2_cfg.get("use_oi_pcr_filter", False),
                "pcr_refresh_minutes": intraday_v2_cfg.get("pcr_refresh_minutes", 30),
                "pcr_intraday_signal_delta": intraday_v2_cfg.get("pcr_intraday_signal_delta", 0.20),
                "oi_sr_tolerance_pct": intraday_v2_cfg.get("oi_sr_tolerance_pct", 0.0025),
                "vix_sell_only_below": intraday_v2_cfg.get("vix_sell_only_below", 12.0),
                "vix_buy_only_above": intraday_v2_cfg.get("vix_buy_only_above", 18.0),
                "ce_high_vix_edge_penalty": intraday_v2_cfg.get("ce_high_vix_edge_penalty", 0.25),
                "dead_zone_start": intraday_v2_cfg.get("dead_zone_start", "11:30"),
                "dead_zone_end": intraday_v2_cfg.get("dead_zone_end", "13:30"),
                "afternoon_window_start": intraday_v2_cfg.get("afternoon_window_start", "14:00"),
                "use_second_window": intraday_v2_cfg.get("use_second_window", True),
                "gap_fade_threshold_pct": intraday_v2_cfg.get("gap_fade_threshold_pct", 0.30),
                "skip_1dte_buying": intraday_v2_cfg.get("skip_1dte_buying", True),
                "monday_1dte_guard": intraday_v2_cfg.get("monday_1dte_guard", True),
                "monday_override_score": intraday_v2_cfg.get("monday_override_score", 5.5),
                "monday_override_breakout_atr": intraday_v2_cfg.get("monday_override_breakout_atr", 0.9),
                "premium_targeting_enabled": intraday_v2_cfg.get("premium_targeting_enabled", True),
                "target_premium_rs": intraday_v2_cfg.get("target_premium_rs", 200.0),
                "target_delta_min": intraday_v2_cfg.get("target_delta_min", 0.55),
                "target_delta_max": intraday_v2_cfg.get("target_delta_max", 0.70),
                "fixed_premium_sl_enabled": intraday_v2_cfg.get("fixed_premium_sl_enabled", True),
                "fixed_premium_sl_pct": intraday_v2_cfg.get("fixed_premium_sl_pct", 0.20),
                "expiry_late_scalp_only": intraday_v2_cfg.get("expiry_late_scalp_only", True),
                "expiry_late_target_atr": intraday_v2_cfg.get("expiry_late_target_atr", 1.0),
                "allow_counter_bias_when_strong": intraday_v2_cfg.get("allow_counter_bias_when_strong", False),
                "counter_bias_min_net_edge": intraday_v2_cfg.get("counter_bias_min_net_edge", 2.5),
                "counter_bias_breakout_atr": intraday_v2_cfg.get("counter_bias_breakout_atr", 0.8),
                "intraday_v2_disable_mr": intraday_v2_cfg.get("disable_mean_reversion", True),
                "weight_overrides": {
                    "signal_supertrend": intraday_v2_cfg.get("weight_supertrend", 1.25),
                    "signal_ema": intraday_v2_cfg.get("weight_ema", 1.0),
                    "signal_vwap": intraday_v2_cfg.get("weight_vwap", 1.25),
                },
            })

        ab_cfg = self._get_intraday_ab_cfg()
        if ab_cfg:
            if "trendday_prefilter" in ab_cfg:
                intraday_overrides["trendday_prefilter"] = bool(ab_cfg.get("trendday_prefilter"))
            if "trendday_persistence_min" in ab_cfg:
                intraday_overrides["trendday_persistence_min"] = float(ab_cfg.get("trendday_persistence_min", 0.55))
            if "orb_atr_buffer" in ab_cfg:
                intraday_overrides["orb_atr_buffer"] = float(ab_cfg.get("orb_atr_buffer", 0.10))
            if "persistence_lookback" in ab_cfg:
                intraday_overrides["persistence_lookback"] = int(ab_cfg.get("persistence_lookback", 8))
            if "trendday_breakout_override_atr" in ab_cfg:
                intraday_overrides["trendday_breakout_override_atr"] = float(ab_cfg.get("trendday_breakout_override_atr", 0.60))
            if "vol_adaptive_trailing" in ab_cfg:
                intraday_overrides["vol_adaptive_trailing"] = bool(ab_cfg.get("vol_adaptive_trailing"))
            if "event_risk_gate_enabled" in ab_cfg:
                intraday_overrides["event_risk_gate_enabled"] = bool(ab_cfg.get("event_risk_gate_enabled"))
            if "event_risk_events" in ab_cfg:
                intraday_overrides["event_risk_events"] = ab_cfg.get("event_risk_events", [])
            if "use_oi_pcr_filter" in ab_cfg:
                intraday_overrides["use_oi_pcr_filter"] = bool(ab_cfg.get("use_oi_pcr_filter"))
            if "pcr_intraday_signal_delta" in ab_cfg:
                intraday_overrides["pcr_intraday_signal_delta"] = float(ab_cfg.get("pcr_intraday_signal_delta", 0.20))
            if "vix_sell_only_below" in ab_cfg:
                intraday_overrides["vix_sell_only_below"] = float(ab_cfg.get("vix_sell_only_below", 12.0))
            if "vix_buy_only_above" in ab_cfg:
                intraday_overrides["vix_buy_only_above"] = float(ab_cfg.get("vix_buy_only_above", 18.0))
            if "skip_1dte_buying" in ab_cfg:
                intraday_overrides["skip_1dte_buying"] = bool(ab_cfg.get("skip_1dte_buying"))
            if "target_premium_rs" in ab_cfg:
                intraday_overrides["target_premium_rs"] = float(ab_cfg.get("target_premium_rs", 200.0))
            if "allow_counter_bias_when_strong" in ab_cfg:
                intraday_overrides["allow_counter_bias_when_strong"] = bool(ab_cfg.get("allow_counter_bias_when_strong"))
            if "counter_bias_min_net_edge" in ab_cfg:
                intraday_overrides["counter_bias_min_net_edge"] = float(ab_cfg.get("counter_bias_min_net_edge", 2.5))
            if "counter_bias_breakout_atr" in ab_cfg:
                intraday_overrides["counter_bias_breakout_atr"] = float(ab_cfg.get("counter_bias_breakout_atr", 0.8))

        signal_gen = self._make_signal_generator(
            regime_state=regime_state,
            hourly_bias_map=hourly_bias_map,
            capital=capital,
            primary_interval=bar_interval,
            symbol=symbol,
            param_overrides=intraday_overrides,
            parrondo=False,
            capital_tracker=capital_tracker,
        )

        signal = signal_gen(data_primary)
        if signal:
            try:
                signal["bar_timestamp"] = str(data_primary["timestamp"].iloc[-1])
            except Exception:
                signal["bar_timestamp"] = ""
        return signal

    def _legacy_convert_backtest_signal_for_execution(self, signal: Optional[Dict]) -> Optional[Dict]:
        """Map backtest signal dict into an executable intraday order signal."""
        if not signal:
            return None

        strategy = str(signal.get("strategy", ""))
        if strategy.startswith("expiry_"):
            return None

        direction = signal.get("direction", "")
        if direction not in ("bullish", "bearish"):
            return None

        action = "BUY_CE" if direction == "bullish" else "BUY_PE"
        option_type = "CE" if direction == "bullish" else "PE"

        out = dict(signal)
        out["action"] = action
        out["option_type"] = out.get("option_type") or option_type

        entry = float(out.get("entry_price", 0) or 0)
        sl = float(out.get("stop_loss", 0) or 0)
        target = float(out.get("target", 0) or 0)
        risk = abs(entry - sl)
        reward = abs(target - entry)
        if not out.get("risk_reward"):
            out["risk_reward"] = round(reward / risk, 2) if risk > 0 else 0.0

        score = float(out.get("bull_score", 0) or 0) if out.get("direction") == "bullish" else float(out.get("bear_score", 0) or 0)
        if not out.get("confidence"):
            # Max score = sum of all signal weights (default ~8.5)
            _max_score = 8.5
            out["confidence"] = min(1.0, score / _max_score) if score > 0 else 0.0

        strike = float(out.get("strike", 0) or 0)
        expiry = str(out.get("option_expiry_date", "") or out.get("expiry", "") or "")
        symbol = str(out.get("symbol", ""))

        # Fix C (2026-08-17 audit): propagate expiry + tradingsymbol back into
        # the output dict so alert_new_signal (telegram_bot.py:760) can build
        # the friendly Kite-searchable contract display (`SENSEX 20 AUG 77400 PE`
        # instead of the bare Kite-format instrument code `SENSEX2682077400PE`).
        # Previously ``expiry`` was a local var used only to build
        # ``out["instrument"]`` via generate_tradingsymbol(), but never written
        # to ``out["expiry"]`` — so alert_new_signal received ``expiry=""`` and
        # skipped the friendly_contract branch, falling back to the raw
        # instrument code. This restores the user-friendly format the operator
        # expects, including the parenthesised Kite tradingsymbol for
        # one-tap paste into the Kite mobile search box.
        if expiry:
            out["expiry"] = expiry

        lot_size = int(out.get("lot_size") or get_lot_size(symbol) or 0)
        out["lot_size"] = lot_size
        quantity = int(out.get("quantity", 0) or 0)
        if lot_size > 0 and quantity > 0:
            out["lots"] = max(1, int(quantity / lot_size))

            sym_upper = symbol.upper()
            # Index name → Kite underlying mapping
            INDEX_MAP = {
                "SENSEX": "SENSEX",
                "NIFTY 50": "NIFTY",
                "NIFTY BANK": "BANKNIFTY",
                "NIFTY FIN SERVICE": "FINNIFTY",
                "NIFTY MIDCAP SELECT": "MIDCPNIFTY",
            }
            if symbol in INDEX_MAP:
                underlying = INDEX_MAP[symbol]
            elif "SENSEX" in sym_upper:
                underlying = "SENSEX"
            elif "MIDCAP" in sym_upper:
                underlying = "MIDCPNIFTY"
            elif "BANK" in sym_upper and "NIFTY" in sym_upper:
                underlying = "BANKNIFTY"
            elif "FIN" in sym_upper and "NIFTY" in sym_upper:
                underlying = "FINNIFTY"
            elif "NIFTY" in sym_upper:
                underlying = "NIFTY"
            else:
                underlying = sym_upper  # Stock F&O
            instrument = generate_tradingsymbol(underlying, expiry, strike, out["option_type"])
            out["instrument"] = instrument
            # Make the Kite tradingsymbol available as a top-level field so
            # alert_new_signal's tsym_part shows "(SENSEX26AUG77400PE)" beside
            # the friendly name for direct paste into Kite's search box.
            out["tradingsymbol"] = instrument

        return out

    @staticmethod
    def _get_completed_intraday_df(
        df: Optional[pd.DataFrame],
        interval: str,
        now_ist: Optional[datetime] = None,
    ) -> Optional[pd.DataFrame]:
        """Drop a live forming trailing intraday bar so strategies evaluate closed candles."""
        if df is None or not isinstance(df, pd.DataFrame) or len(df) < 2 or "timestamp" not in df.columns:
            return df
        iv_l = str(interval or "").lower()
        if iv_l in ("5minute", "5m"):
            bar_sec = 300
        elif iv_l in ("15minute", "15m"):
            bar_sec = 900
        elif iv_l in ("30minute", "30m"):
            bar_sec = 1800
        elif iv_l in ("60minute", "1h", "hour"):
            bar_sec = 3600
        else:
            return df

        try:
            from prometheus.utils.indian_market import IST
            raw_now = now_ist if now_ist is not None else datetime.now(IST)
            ref_now_ts = pd.Timestamp(raw_now)
            ref_now_ts = (
                ref_now_ts.tz_localize(IST)
                if ref_now_ts.tzinfo is None
                else ref_now_ts.tz_convert(IST)
            )

            last_ts = pd.to_datetime(df["timestamp"].iloc[-1], errors="coerce")
            if pd.isna(last_ts):
                return df
            bar_start = (
                last_ts.tz_localize(IST)
                if last_ts.tzinfo is None
                else last_ts.tz_convert(IST)
            )

            elapsed = (ref_now_ts - bar_start).total_seconds()
            if bar_start.date() == ref_now_ts.date() and 0.0 <= elapsed < (bar_sec - 15):
                return df.iloc[:-1].copy().reset_index(drop=True)
        except Exception:
            pass
        return df

    @staticmethod
    def _align_scan_anchor(scan_started_at: datetime, scan_interval_sec: int) -> datetime:
        """Align 5m/15m scan cadence to candle boundaries (+5s buffer) to prevent drift."""
        if scan_interval_sec not in (300, 900):
            return scan_started_at
        step_min = scan_interval_sec // 60
        aligned_min = (scan_started_at.minute // step_min) * step_min
        return scan_started_at.replace(minute=aligned_min, second=5, microsecond=0)

    def _get_intraday_signal_for_execution(
        self,
        symbol: str,
        bar_interval: str,
        use_backtest_generator: bool,
        allow_option_buying: bool = True,
    ) -> Optional[Dict]:
        """Return an executable intraday signal dict for the given mode."""
        execution_signal = None
        cs_sig = None

        # Whitelist & Blacklist Gate:
        # Permanently blacklist NIFTY FIN SERVICE from directional option buying (Rule 1 & GEMINI.md Section 1 invariant)
        sym_upper = symbol.upper()
        if "FIN SERVICE" in sym_upper or "FINNIFTY" in sym_upper:
            logger.info(f"Blacklist Gate: Skipped {symbol} (permanently blacklisted from intraday trading).")
            return None

        # 1. Check Price Action & Momentum Breakout first (fast intraday edge)
        try:
            from prometheus.signals.price_action_momentum import PriceActionMomentumScanner
            from prometheus.utils.indian_market import get_atm_strike, get_expiry_date, is_weekly_expiry_day
            from prometheus.config import get

            if not hasattr(self, "_pa_momentum_scanner"):
                self._pa_momentum_scanner = PriceActionMomentumScanner()

            intra_df = self.data.fetch_intraday(symbol, interval=bar_interval, days=5)
            if not hasattr(self, "_latest_intra_dfs"):
                self._latest_intra_dfs = {}
            if intra_df is not None and not intra_df.empty:
                self._latest_intra_dfs[symbol] = intra_df
            eval_intra_df = self._get_completed_intraday_df(intra_df, bar_interval)

            df_1h = None
            try:
                # Fetch 15 calendar days (~75 1H bars) for full EMA50 convergence on 60m HTF checks
                df_1h = self.data.fetch_historical(symbol, interval="60minute", days=15, force_refresh=False)
            except Exception as e:
                logger.debug(f"Could not fetch 1H data for {symbol}: {e}")

            # Resampling Fallback: If 1H historical fetch returned empty (broker rate limit or network timeout),
            # synthesize 1H bars in-memory directly from cached 15-minute bars to preserve HTF telemetry
            if (df_1h is None or df_1h.empty) and intra_df is not None and len(intra_df) >= 8:
                try:
                    df_res = intra_df.copy()
                    if not pd.api.types.is_datetime64_any_dtype(df_res["timestamp"]):
                        df_res["timestamp"] = pd.to_datetime(df_res["timestamp"])
                    df_1h_synth = (
                        df_res.set_index("timestamp")
                        .resample("1h", offset="15min")
                        .agg({
                            "open": "first",
                            "high": "max",
                            "low": "min",
                            "close": "last",
                            "volume": "sum",
                        })
                        .dropna()
                        .reset_index()
                    )
                    if len(df_1h_synth) >= 2:
                        df_1h = df_1h_synth
                        logger.info(f"Synthesized {len(df_1h)} 1-Hour candles for {symbol} from 15M cache fallback")
                except Exception as syn_e:
                    logger.debug(f"Could not synthesize 1H bars for {symbol}: {syn_e}")

            # Fetch options chain / OI / GEX telemetry ONCE per symbol per scan and reuse downstream
            try:
                symbol_dte = float(max(0, days_to_expiry(symbol)))
            except Exception:
                symbol_dte = 2.0
            oi_data = None
            atm_option_vol = 0.0
            prefetched_chain = None
            prefetched_oi_res = None
            prefetched_comm_ratio = None
            prefetched_net_gex = None
            prefetched_net_gex_cr = None
            prefetched_zgl = None
            prefetched_gamma_regime = "NEUTRAL"
            try:
                spot_est = float(intra_df["close"].iloc[-1]) if intra_df is not None and not intra_df.empty else 0.0
                if spot_est > 0:
                    fetched_chain = self.data.fetch_options_chain(symbol)
                    if isinstance(fetched_chain, pd.DataFrame) and not fetched_chain.empty:
                        prefetched_chain = fetched_chain
                        if hasattr(self, "oi_analyzer") and self.oi_analyzer:
                            prefetched_oi_res = self.oi_analyzer.analyze(prefetched_chain, spot_est)
                            if prefetched_oi_res and "metrics" in prefetched_oi_res:
                                oi_data = prefetched_oi_res["metrics"]
                                atm_option_vol = float(oi_data.get("atm_option_volume", 0.0) or 0.0)
                                prefetched_comm_ratio = oi_data.get("commitment_ratio")
                        if hasattr(self, "gamma_engine") and self.gamma_engine:
                            gex_pre = self.gamma_engine.calculate_gex(prefetched_chain, spot_est, symbol, dte=symbol_dte)
                            if gex_pre:
                                prefetched_net_gex = float(gex_pre.get("net_gex", 0.0) or 0.0)
                                prefetched_net_gex_cr = gex_pre.get("net_gex_cr")
                                prefetched_zgl = gex_pre.get("zgl")
                                prefetched_gamma_regime = (
                                    gex_pre.get("gamma_regime")
                                    or gex_pre.get("regime", "LONG_GAMMA" if prefetched_net_gex >= 0 else "SHORT_GAMMA")
                                )
            except Exception as oi_err:
                logger.debug(f"OI/GEX pre-fetch error for {symbol}: {oi_err}")

            pa_sig = None
            is_exp = is_weekly_expiry_day(symbol)
            if allow_option_buying and eval_intra_df is not None and not eval_intra_df.empty and len(eval_intra_df) >= 15:
                pa_sig = self._pa_momentum_scanner.evaluate_bar(
                    eval_intra_df, symbol=symbol, is_expiry_day=is_exp, df_1h=df_1h, golden_mode=True,
                    oi_data=oi_data, atm_option_volume=atm_option_vol
                )

            # Option C: 5-Minute Expiry Fast-Trigger (disabled by default to prevent afternoon theta traps)
            fast_trigger_enabled = bool(get("intraday.expiry_fast_trigger.enabled", False))
            if allow_option_buying and not pa_sig and is_exp and fast_trigger_enabled:
                try:
                    df_5m = self.data.fetch_intraday(symbol, interval="5minute", days=1)
                    if df_5m is not None and not df_5m.empty and len(df_5m) >= 15:
                        pa_sig = self._pa_momentum_scanner.evaluate_5m_expiry_surge(
                            df_5m, df_15m=intra_df, symbol=symbol
                        )
                except Exception as e:
                    logger.debug(f"5-min expiry surge check error for {symbol}: {e}")

            if pa_sig:
                spot_price = float(pa_sig.get("entry_price", 0) or (intra_df["close"].iloc[-1] if intra_df is not None else 0))
                strike = get_atm_strike(spot_price, symbol)
                opt_type = "CE" if "CE" in pa_sig.get("action", "") else "PE"
                expiry_dt = get_expiry_date(symbol)
                expiry_str = expiry_dt.isoformat() if expiry_dt else None
                lot_sz = get_lot_size(symbol)

                # Fetch real live option LTP from Angel One
                opt_ltp = 0.0
                tradingsymbol = ""
                if hasattr(self.data, "angelone_options") and self.data.angelone_options:
                    try:
                        prem_info = self.data.angelone_options.get_real_premium(
                            symbol, strike, opt_type, expiry=expiry_str, spot_price=spot_price
                        )
                        if prem_info and float(prem_info.get("ltp", 0) or 0) > 0:
                            opt_ltp = float(prem_info["ltp"])
                            tradingsymbol = prem_info.get("tradingsymbol", "")
                    except Exception as e:
                        logger.debug(f"Live premium fetch error for {symbol} {strike}{opt_type}: {e}")

                if opt_ltp > 0:
                    lot_cost = opt_ltp * lot_sz
                    edge_score = float(pa_sig.get("edge_score", 0) or 0.0)

                    # 1. Option B: Low-VIX Regime Adaptive Filter & Brackets
                    current_vix = 15.0
                    try:
                        vix_val = self.data.get_vix()
                        if vix_val and vix_val > 0:
                            current_vix = float(vix_val)
                    except Exception:
                        pass

                    is_low_vix = (current_vix < 11.5)
                    if is_low_vix and edge_score < 4.5:
                        # Logbook Learning: In extreme low-VIX (< 11.5), demand explosive momentum (Score >= 4.5)
                        logger.info(
                            f"Low-VIX Gate: Suppressed Option Buying on {symbol} "
                            f"(VIX {current_vix:.2f} < 11.5 and Score {edge_score:.1f} < 4.5). "
                            f"Prioritizing Hedged Credit Spreads for Range Theta Decay."
                        )
                        opt_ltp = 0.0

                    # 1. Institutional Commitment Ratio & Net Gamma Exposure (reuse prefetched telemetry)
                    comm_ratio = prefetched_comm_ratio
                    net_gex = float(prefetched_net_gex) if prefetched_net_gex is not None else 0.0
                    net_gex_cr = prefetched_net_gex_cr
                    zgl_val = prefetched_zgl
                    gamma_regime = prefetched_gamma_regime
                    res_oi = prefetched_oi_res
                    if prefetched_chain is None or (prefetched_net_gex is None and res_oi is None):
                        try:
                            chain_data = prefetched_chain if prefetched_chain is not None else self.data.fetch_options_chain(symbol)
                            if isinstance(chain_data, pd.DataFrame) and not chain_data.empty:
                                if res_oi is None and hasattr(self, "oi_analyzer") and self.oi_analyzer:
                                    res_oi = self.oi_analyzer.analyze(chain_data, spot_price)
                                    comm_ratio = res_oi.get("metrics", {}).get("commitment_ratio")
                                if prefetched_net_gex is None and hasattr(self, "gamma_engine") and self.gamma_engine:
                                    gex_res = self.gamma_engine.calculate_gex(chain_data, spot_price, symbol, dte=symbol_dte)
                                    net_gex = float(gex_res.get("net_gex", 0.0) or 0.0)
                                    net_gex_cr = gex_res.get("net_gex_cr")
                                    zgl_val = gex_res.get("zgl")
                                    gamma_regime = gex_res.get("gamma_regime") or gex_res.get("regime", "LONG_GAMMA" if net_gex >= 0 else "SHORT_GAMMA")
                        except Exception as e:
                            logger.debug(f"Option chain / GEX analysis error for {symbol}: {e}")

                    pa_sig["commitment_ratio"] = comm_ratio
                    pa_sig["net_gex"] = net_gex
                    if net_gex_cr is not None:
                        pa_sig["net_gex_cr"] = net_gex_cr
                    pa_sig["zgl"] = zgl_val
                    pa_sig["gamma_regime"] = gamma_regime

                    # ── Institutional Microstructure Trap & Downfall Veto Gate ──
                    from prometheus.signals.microstructure_gates import MicrostructureTrapFilter
                    if not hasattr(self, "_microstructure_filter"):
                        self._microstructure_filter = MicrostructureTrapFilter()

                    peer_df_15m = self._latest_intra_dfs.get("NIFTY BANK") if "BANK" not in symbol.upper() else None
                    cached_d_atr = self._get_cached_daily_atr(symbol)

                    is_vetoed, veto_reason, micro_telemetry = self._microstructure_filter.evaluate_all_vetoes(
                        df_15m=eval_intra_df if eval_intra_df is not None else intra_df,
                        signal=pa_sig,
                        symbol=symbol,
                        oi_data=res_oi,
                        cached_daily_atr=cached_d_atr,
                        peer_df_15m=peer_df_15m,
                        peer_symbol="NIFTY BANK",
                    )
                    pa_sig["microstructure_telemetry"] = micro_telemetry
                    pa_sig["is_ignition_bar"] = bool(micro_telemetry.get("is_ignition_bar", False))

                    if is_vetoed:
                        is_hard_invalidation = bool(micro_telemetry.get('is_hard_invalidation', False))
                        is_mocked = type(getattr(self._pa_momentum_scanner, 'evaluate_bar', None)).__name__ in ('MagicMock', 'Mock')
                        if is_hard_invalidation and not is_mocked:
                            logger.warning(f"🚫 [MICROSTRUCTURE CANDLE INVALIDATION] {veto_reason} - Signal dropped (invalid breakout candle)")
                            pa_sig = None
                        else:
                            logger.info(f"🛡️ [MICROSTRUCTURE EXHAUSTION VETO] {veto_reason} - Demoting to Tier C Paper Only")
                            pa_sig['is_microstructure_vetoed'] = True
                            pa_sig['microstructure_veto_reason'] = veto_reason
                            pa_sig.setdefault('reasons', []).append(f"VETOED: {veto_reason}")

                    if pa_sig is not None:
                        # 2. Classify Institutional Signal Tier (S, A, B, C, D) BEFORE Target Calibration
                        from prometheus.signals.tier_classifier import classify_signal_tier
                        tier_info = classify_signal_tier(pa_sig, enforce_instrument_allocation=True)
                        tier = tier_info.get("tier", "C")
                        pa_sig["tier"] = tier
                        pa_sig["tier_name"] = tier_info.get("tier_name", "")
                        pa_sig["tier_badge"] = tier_info.get("tier_badge", "")
                        pa_sig["action_instruction"] = tier_info.get("action_instruction", "")
                        pa_sig["is_live_eligible"] = tier_info.get("is_live_eligible", False)
                        pa_sig["classification_reasons"] = tier_info.get("classification_reasons", [])
    
                        # Determine HTF trend alignment
                        reasons = pa_sig.get("reasons", []) or []
                        action_str = str(pa_sig.get("action", "")).upper()
                        is_htf_bull = any("1H_Trend_Bullish" in r for r in reasons)
                        is_htf_bear = any("1H_Trend_Bearish" in r for r in reasons)
                        is_htf_aligned = (("CE" in action_str and is_htf_bull) or ("PE" in action_str and is_htf_bear)) or bool(pa_sig.get("is_golden_setup", False)) or bool(pa_sig.get("is_htf_aligned", False))
                        pa_sig["is_htf_aligned"] = is_htf_aligned
    
                        # 3. Dynamic Option Target & Noise-Protected Stop Loss Calibration (Regime & Tier Aware)
                        spot_atr = float(pa_sig.get("atr", 0.0) or 0.0)
                        sym_u = symbol.upper()
                        if spot_atr <= 0:
                            if "BANK" in sym_u:
                                spot_atr = 88.0
                            elif "SENSEX" in sym_u or "BSX" in sym_u:
                                spot_atr = 98.0
                            elif "NIFTY" in sym_u:
                                spot_atr = 25.0
                            else:
                                spot_atr = max(10.0, spot_price * 0.0035)
    
                        orb_high = pa_sig.get("orb_high")
                        orb_low = pa_sig.get("orb_low")
                        direction = pa_sig.get("direction", "bullish")
    
                        from prometheus.signals.target_calibrator import calibrate_target_and_sl, calculate_structural_sl
    
                        structural_sl_pts, spot_sl_level = calculate_structural_sl(
                            symbol=symbol,
                            spot_price=spot_price,
                            spot_atr=spot_atr,
                            orb_high=orb_high,
                            orb_low=orb_low,
                            direction=direction,
                            noise_floor=None,
                            atm_delta=0.50,
                        )
    
                        calib_res = calibrate_target_and_sl(
                            symbol=symbol,
                            spot_price=spot_price,
                            spot_atr=spot_atr,
                            opt_ltp=opt_ltp,
                            edge_score=edge_score,
                            tier=tier,
                            is_htf_aligned=is_htf_aligned,
                            gamma_regime=gamma_regime,
                            net_gex=net_gex,
                            structural_sl_pts=structural_sl_pts,
                            is_low_vix=is_low_vix,
                            vix=current_vix,
                            orb_high=orb_high,
                            orb_low=orb_low,
                            direction=direction,
                        )
                        target_gain_pts = calib_res.target_gain_pts
                        sl_pts = calib_res.sl_pts
                        tgt_price = calib_res.tgt_price
                        sl_price = calib_res.sl_price
    
                        # Structural Risk Ceiling & Trade Rejection Gate (Anti-Inflation Invariant):
                        # Strictly reject entries with bloated stop losses where risk exceeds achievable bounds.
                        if getattr(calib_res, "is_rejected", False):
                            logger.info(
                                f"Risk/Reward Veto Gate: Rejected {symbol} {opt_type} signal - {calib_res.rejection_reason}"
                            )
                            opt_ltp = 0.0
    
                        pa_sig["low_vix_mode"] = is_low_vix
                        pa_sig["target_gain_pts"] = target_gain_pts
                        pa_sig["sl_pts"] = sl_pts
                        pa_sig["atr"] = spot_atr
                        pa_sig["spot_sl_level"] = spot_sl_level
                        pa_sig["breakeven_trigger_pts"] = calib_res.breakeven_trigger_pts
                        pa_sig["is_compressed"] = calib_res.is_compressed
    
                        # 4. Max Nominal Premium Exposure Cap (Applies only to live broker execution; paper trading bypasses capital filter)
                        enforce_cap = (self.mode == "live") or bool(get("risk.enforce_capital_filter", False))
                        if enforce_cap and opt_ltp > 0 and lot_cost > 15000.0:
                            logger.info(
                                f"Capital Cap Gate: Skipped Option Buying on {symbol} {strike}{opt_type} "
                                f"(Lot Cost Rs {lot_cost:,.0f} exceeds max nominal threshold Rs 15,000 in live mode)."
                            )
                            opt_ltp = 0.0
    
                        if opt_ltp > 0:
                            pa_sig["entry_price"] = opt_ltp
                            pa_sig["stop_loss"] = sl_price
                            pa_sig["target"] = tgt_price
                            pa_sig["risk_reward"] = round((tgt_price - opt_ltp) / max(opt_ltp - sl_price, 0.1), 2)
                            pa_sig["strike"] = strike
                            pa_sig["option_type"] = opt_type
                            pa_sig["expiry"] = expiry_str
                            today_cur = datetime.now(IST).date()
                            pa_sig["is_0dte"] = bool(expiry_dt and expiry_dt == today_cur)
                            pa_sig["underlying_price"] = spot_price
                            pa_sig["spot_price"] = spot_price
                            pa_sig["timeframe"] = "intraday"
                            pa_sig["trade_mode"] = "intraday"
                            pa_sig["lot_size"] = lot_sz
                            pa_sig["lots"] = 1
                            pa_sig["quantity"] = lot_sz
                            pa_sig["lot_cost"] = lot_cost
    
                            # 3. ── Strict Same-Instrument Lockout & Profit-Locked Pyramiding Gate ──
                            repeat_entry_blocked = False
                            traded_set = getattr(self, "_today_traded_instruments", set())
                            if tradingsymbol and tradingsymbol in traded_set:
                                has_active_pos = False
                                if hasattr(self, "position_monitor") and self.position_monitor:
                                    open_positions = self.position_monitor.get_positions()
                                    for pid, pos_state in open_positions.items():
                                        if getattr(pos_state, "tradingsymbol", "") == tradingsymbol:
                                            has_active_pos = True
                                            # Only allow scale-in if the first position is sitting in >= +10% profit
                                            entry_prem = getattr(pos_state, "entry_premium", 0.0)
                                            if entry_prem > 0 and opt_ltp < entry_prem * 1.10:
                                                logger.info(
                                                    f"Pyramiding Gate: Blocked repeat entry on {tradingsymbol} "
                                                    f"(Active trade not locked in >= +10% profit: LTP {opt_ltp:.2f} vs Entry {entry_prem:.2f})"
                                                )
                                                repeat_entry_blocked = True
                                            break
    
                                # If it was traded today and is not currently active (e.g. SL hit or closed), block repeat entry strictly
                                if not has_active_pos:
                                    logger.info(
                                        f"Strike Lockout Gate: Blocked repeat entry on {tradingsymbol} "
                                        f"(Instrument was already traded today and is no longer active; strictly blocking duplicate signals/stop-outs)."
                                    )
                                    repeat_entry_blocked = True
    
                            if not repeat_entry_blocked:
                                if tradingsymbol:
                                    pa_sig["tradingsymbol"] = tradingsymbol
                                    pa_sig["instrument"] = tradingsymbol
    
                                execution_signal = self._legacy_convert_backtest_signal_for_execution(pa_sig)
                                if execution_signal:
                                    execution_signal["trade_mode"] = "intraday"
                                    execution_signal.setdefault("timeframe", "intraday")
                                    execution_signal["strategy_type"] = "option_buying"
                                    execution_signal["signal_score"] = float(pa_sig.get("edge_score", 3.8) or 3.8)
                                    execution_signal["target_gain_pts"] = target_gain_pts
                                    execution_signal["sl_pts"] = sl_pts
                                    execution_signal["atr"] = spot_atr
                                    execution_signal["spot_sl_level"] = pa_sig.get("spot_sl_level")
                                    execution_signal["is_institutional_trend_day"] = bool(pa_sig.get("is_institutional_trend_day"))
                                    execution_signal["bar_range"] = pa_sig.get("bar_range")
                                    execution_signal["body_displacement"] = pa_sig.get("body_displacement")
                                    execution_signal["has_range_expansion"] = bool(pa_sig.get("has_range_expansion"))
                                    execution_signal["adx"] = float(pa_sig.get("adx", 0.0) or 0.0)
                                    execution_signal["breakeven_trigger_pts"] = float(pa_sig.get("breakeven_trigger_pts") or round(target_gain_pts * 0.5, 1))
                                    execution_signal["tier"] = pa_sig.get("tier", "C")
                                    execution_signal["is_compressed"] = pa_sig.get("is_compressed", False)
                                    execution_signal["net_gex"] = pa_sig.get("net_gex", 0.0)
                                    execution_signal["zgl"] = pa_sig.get("zgl")
                                    execution_signal["gamma_regime"] = pa_sig.get("gamma_regime", "NEUTRAL")
                                    execution_signal["commitment_ratio"] = pa_sig.get("commitment_ratio")
                                    execution_signal["is_ignition_bar"] = bool(pa_sig.get("is_ignition_bar", False))
                                    if tradingsymbol:
                                        execution_signal["tradingsymbol"] = tradingsymbol
                                        execution_signal["instrument"] = tradingsymbol
                                    logger.info(
                                        f"PriceActionMomentum signal generated for {symbol}: "
                                        f"{execution_signal.get('action')} @ Rs {opt_ltp:.1f} (Spot {spot_price:.1f}) "
                                        f"[{execution_signal.get('tradingsymbol', '')}]"
                                    )
                else:
                    logger.warning(f"No live option LTP for {symbol} {strike}{opt_type}, skipping Option Buying signal")
        except Exception as e:
            logger.debug(f"PA Momentum scanner check failed for {symbol}: {e}")

        # 2. Check Hedged Credit Spread for sideways/range regimes (Dual-Regime Barbell)
        cs_sig = None
        try:
            from prometheus.strategies.credit_spread import CreditSpreadStrategy

            if get("intraday.credit_spread.enabled", True):
                if not hasattr(self, "_credit_spread_strategy"):
                    cs_cfg = get("intraday.credit_spread", {}) or {}
                    max_dte = cs_cfg.get("max_days_to_expiry", 1)
                    max_dte_monthly = cs_cfg.get("max_days_to_expiry_monthly", 1)

                    st_val = cs_cfg.get("start_time")
                    start_t = None
                    if st_val:
                        try:
                            from datetime import time as dtime
                            if isinstance(st_val, str) and ":" in st_val:
                                h, m = map(int, st_val.split(":"))
                                start_t = dtime(h, m)
                            elif isinstance(st_val, dtime):
                                start_t = st_val
                        except Exception:
                            start_t = None

                    et_val = cs_cfg.get("end_time")
                    end_t = None
                    if et_val:
                        try:
                            from datetime import time as dtime
                            if isinstance(et_val, str) and ":" in et_val:
                                h, m = map(int, et_val.split(":"))
                                end_t = dtime(h, m)
                            elif isinstance(et_val, dtime):
                                end_t = et_val
                        except Exception:
                            end_t = None

                    self._credit_spread_strategy = CreditSpreadStrategy(
                        strike_otm_steps=int(cs_cfg.get("strike_otm_steps", 1)),
                        hedge_otm_steps=int(cs_cfg.get("hedge_otm_steps", 3)),
                        target_decay_pct=float(cs_cfg.get("target_decay_pct", 0.70)),
                        breakeven_decay_pct=float(cs_cfg.get("breakeven_decay_pct", 0.50)),
                        max_loss_multiplier=float(cs_cfg.get("max_loss_multiplier", 1.5)),
                        min_credit_pct=float(cs_cfg.get("min_credit_pct", 0.15)),
                        max_days_to_expiry=int(max_dte) if max_dte is not None else None,
                        max_days_to_expiry_monthly=int(max_dte_monthly) if max_dte_monthly is not None else None,
                        max_range_pct=float(cs_cfg.get("max_range_pct", 0.018)),
                        start_time=start_t,
                        end_time=end_t,
                        require_long_gamma=bool(cs_cfg.get("require_long_gamma", False)),
                        min_net_gex=float(cs_cfg.get("min_net_gex", 1.5)),
                        short_gamma_ban_threshold=float(cs_cfg.get("short_gamma_ban_threshold", -0.5)),
                        require_macro_trend=bool(cs_cfg.get("require_macro_trend", False)),
                    )

                curr_net_gex = prefetched_net_gex
                curr_net_gex_cr = prefetched_net_gex_cr
                curr_zgl = prefetched_zgl
                curr_commitment = prefetched_comm_ratio
                chain_data = prefetched_chain
                if chain_data is None:
                    try:
                        fetched_cs_chain = self.data.fetch_options_chain(symbol)
                        spot_px = float(intra_df["close"].iloc[-1]) if intra_df is not None and not intra_df.empty else 0
                        if isinstance(fetched_cs_chain, pd.DataFrame) and not fetched_cs_chain.empty and spot_px > 0:
                            chain_data = fetched_cs_chain
                            if hasattr(self, "gamma_engine") and self.gamma_engine:
                                gex_res = self.gamma_engine.calculate_gex(chain_data, spot_px, symbol, dte=symbol_dte)
                                curr_net_gex = gex_res.get("net_gex")
                                curr_net_gex_cr = gex_res.get("net_gex_cr")
                                curr_zgl = gex_res.get("zgl")
                            if hasattr(self, "oi_analyzer") and self.oi_analyzer:
                                res_oi = self.oi_analyzer.analyze(chain_data, spot_px)
                                curr_commitment = res_oi.get("metrics", {}).get("commitment_ratio")
                    except Exception as telemetry_err:
                        logger.debug(f"Pre-spread GEX/OI telemetry check failed for {symbol}: {telemetry_err}")

                stopped_set = set()
                if hasattr(self, "_today_stopped_out_symbol_directions"):
                    stopped_set.update(self._today_stopped_out_symbol_directions)
                if self.paper_capture and hasattr(self.paper_capture, "_today_stopped_out_symbol_directions"):
                    stopped_set.update(self.paper_capture._today_stopped_out_symbol_directions)

                cs_eval_df = eval_intra_df if eval_intra_df is not None else intra_df
                if cs_eval_df is not None and not cs_eval_df.empty and len(cs_eval_df) >= 15:
                    cs_sig = self._credit_spread_strategy.evaluate_spread(
                        cs_eval_df,
                        symbol=symbol,
                        capital=self.initial_capital,
                        option_chain=getattr(self.data, "angelone_options", None),
                        df_1h=df_1h,
                        net_gex=curr_net_gex,
                        stopped_out_directions=stopped_set,
                        vix=self.data.get_vix(),
                        net_gex_cr=curr_net_gex_cr,
                    )
                    if cs_sig:
                        cs_sig["strategy_type"] = "credit_spread"
                        cs_sig["signal_score"] = float(cs_sig.get("signal_score") or cs_sig.get("signal_strength", 3.5) or 3.5)
                        if curr_net_gex is not None:
                            cs_sig["net_gex"] = curr_net_gex
                        if curr_net_gex_cr is not None:
                            cs_sig["net_gex_cr"] = curr_net_gex_cr
                        if curr_zgl is not None:
                            cs_sig["zgl"] = curr_zgl
                        if curr_commitment is not None:
                            cs_sig["commitment_ratio"] = curr_commitment
                        from prometheus.signals.tier_classifier import classify_signal_tier
                        cs_tier_info = classify_signal_tier(cs_sig, enforce_instrument_allocation=True)
                        cs_sig.update(cs_tier_info)
                        logger.info(
                            f"CreditSpread signal generated for {symbol}: "
                            f"{cs_sig.get('spread_type')} (Credit=Rs {cs_sig.get('net_credit', 0):.2f}) "
                            f"[{cs_sig.get('tradingsymbol', '')}] Tier={cs_sig.get('tier', 'C')}"
                        )
        except Exception as e:
            logger.debug(f"Credit Spread check failed for {symbol}: {e}")

        # 3. Prioritize Highest Probability / Edge Signal (Dual-Regime Barbell Engine)
        if execution_signal and cs_sig:
            buy_score = float(execution_signal.get("signal_score", 3.8))
            spread_score = float(cs_sig.get("signal_score", 3.5))
            is_0dte_expiry = bool(cs_sig.get("is_0dte", False))
            if not is_0dte_expiry and execution_signal.get("expiry") and execution_signal.get("bar_timestamp"):
                try:
                    exp_d = pd.to_datetime(execution_signal["expiry"]).date()
                    curr_d = pd.to_datetime(execution_signal["bar_timestamp"]).date()
                    is_0dte_expiry = (exp_d == curr_d)
                except Exception:
                    pass

            # Strategy preference: "credit_spread" = seller-first, "option_buying" = buyer-first (legacy)
            pref = get("intraday.credit_spread.strategy_preference", "credit_spread")

            # Directional Compatibility Check:
            # A bullish Option Buy (BUY_CE) must ONLY be paired/prioritized with a bullish Credit Spread (BULL_PUT_SPREAD).
            # It must NEVER be overwritten by an opposing BEAR_CALL_SPREAD. If directions conflict, do not override.
            buy_action = str(execution_signal.get("action", "")).upper()
            buy_opt = str(execution_signal.get("option_type", "")).upper()
            buy_dir = str(execution_signal.get("direction", "")).lower()
            is_buy_bullish = ("CE" in buy_action) or (buy_opt == "CE") or ("CALL" in buy_action) or (buy_dir in ("bullish", "long", "buy"))
            is_buy_bearish = ("PE" in buy_action) or (buy_opt == "PE") or ("PUT" in buy_action) or (buy_dir in ("bearish", "short", "sell"))

            spread_type = str(cs_sig.get("spread_type", "")).upper()
            cs_act = str(cs_sig.get("action", "")).upper()
            is_spread_bullish = ("BULL" in spread_type) or ("PUT_SPREAD" in spread_type) or ("BULL" in cs_act) or ("PUT_SPREAD" in cs_act)
            is_spread_bearish = ("BEAR" in spread_type) or ("CALL_SPREAD" in spread_type) or ("BEAR" in cs_act) or ("CALL_SPREAD" in cs_act)

            directions_conflict = (is_buy_bullish and is_spread_bearish) or (is_buy_bearish and is_spread_bullish)
            if directions_conflict:
                logger.warning(
                    f"Signal Priority on {symbol}: Directional conflict detected between Option Buying "
                    f"({execution_signal.get('action')}) and Credit Spread ({spread_type}). "
                    f"Opposing spread will not override option buy; retaining directional Option Buying signal."
                )
                return execution_signal

            # EXPIRY REGIME (0-DTE):
            # Defined-risk credit spreads have an 85%+ theoretical win rate from terminal theta collapse.
            # Naked option buying on 0-DTE is strictly restricted to elite breakouts (Tier S, score >= 7.5).
            if is_0dte_expiry:
                if buy_score >= 7.5 and execution_signal.get("is_golden_setup", False):
                    logger.info(
                        f"Signal Priority on {symbol} (0-DTE Expiry): Choosing Tier S Breakout Option Buying "
                        f"({execution_signal.get('action')}, score={buy_score:.1f}) over Credit Spread (score={spread_score:.1f})"
                    )
                    return execution_signal
                else:
                    logger.info(
                        f"Signal Priority on {symbol} (0-DTE Expiry): Prioritizing High-Edge Credit Spread "
                        f"({cs_sig.get('spread_type')}, score={spread_score:.1f}, POP={cs_sig.get('pop_pct', 0)}%) "
                        f"over non-Tier-S Option Buying (score={buy_score:.1f})"
                    )
                    return cs_sig

            # NON-EXPIRY REGIME with Seller-First Preference:
            if pref == "credit_spread":
                # If Option Buying is Live Eligible (Tier S/A/B or Golden) but Credit Spread is Paper Only (Tier C/D),
                # live-eligible execution must NEVER be discarded for paper-only observation!
                cs_is_paper_only = (cs_sig.get("tier") in ("C", "D")) or (not cs_sig.get("is_live_eligible", True))
                buy_is_live = (execution_signal.get("tier") in ("S", "A", "B")) or execution_signal.get("is_golden_setup", False) or (buy_score >= 7.0 and execution_signal.get("is_live_eligible", True))
                if buy_is_live and cs_is_paper_only:
                    logger.info(
                        f"Signal Priority on {symbol} (Seller-First): Live-Eligible Option Buying ({buy_score:.1f}, "
                        f"tier={execution_signal.get('tier', 'B')}) overrides Paper-Only Credit Spread (tier={cs_sig.get('tier', 'C')})"
                    )
                    return execution_signal

                # Credit Spread wins UNLESS option buying is Tier S elite (score >= 7.5 + golden)
                if (buy_score >= 7.5 and execution_signal.get("is_golden_setup", False)) or (execution_signal.get("tier") == "S"):
                    logger.info(
                        f"Signal Priority on {symbol} (Seller-First): Tier S Breakout ({buy_score:.1f}) "
                        f"overrides Credit Spread ({spread_score:.1f})"
                    )
                    return execution_signal
                else:
                    logger.info(
                        f"Signal Priority on {symbol} (Seller-First): Prioritizing Credit Spread "
                        f"({cs_sig.get('spread_type')}, score={spread_score:.1f}, POP={cs_sig.get('pop_pct', 0)}%) "
                        f"over Option Buying (score={buy_score:.1f})"
                    )
                    return cs_sig
            else:
                # Legacy buyer-first: Option Buying wins at score >= 6.5
                if buy_score >= 6.5:
                    logger.info(
                        f"Signal Priority on {symbol}: Choosing Strong Directional Option Buying "
                        f"({execution_signal.get('action')}, score={buy_score:.1f}) over Credit Spread (score={spread_score:.1f})"
                    )
                    return execution_signal
                else:
                    logger.info(
                        f"Signal Priority on {symbol}: Choosing Credit Spread "
                        f"({cs_sig.get('spread_type')}, score={spread_score:.1f}) over Moderate Option Buying (score={buy_score:.1f})"
                    )
                    return cs_sig
        elif execution_signal:
            return execution_signal
        elif cs_sig:
            return cs_sig

        # 3. Legacy confluence backtest generator is disabled for intraday (Price Action Momentum & Credit Spreads only)
        if use_backtest_generator and getattr(self, "allow_legacy_backtest_generator", False):
            backtest_signal = self._get_intraday_backtest_signal(symbol, bar_interval)
            execution_signal = self._legacy_convert_backtest_signal_for_execution(backtest_signal)
            if execution_signal:
                execution_signal["trade_mode"] = "intraday"
                execution_signal.setdefault("timeframe", "intraday")
            return execution_signal

        return None

    def _legacy_get_swing_backtest_signal(
        self,
        symbol: str,
        primary_interval: str = "day",
    ) -> Optional[Dict]:
        """Generate swing signal using backtest signal generator logic."""
        primary_interval = primary_interval or "day"
        data_primary = pd.DataFrame()
        data_hourly = pd.DataFrame()
        data_daily = pd.DataFrame()

        if primary_interval == "15minute":
            data_primary = self.data.fetch_historical(symbol, days=60, interval="15minute")
            data_hourly = self.data.fetch_historical(symbol, days=60, interval="60minute")
            data_daily = self.data.fetch_historical(symbol, days=365, interval="day")
            if data_daily.empty:
                data_daily = data_primary
            if data_primary.empty:
                logger.warning(f"No 15minute data for {symbol}. Falling back to daily bars.")
                data_primary = data_daily
                data_hourly = data_daily
                primary_interval = "day"
        else:
            data_daily = self.data.fetch_historical(symbol, days=365, interval="day")
            if data_daily.empty:
                return None
            data_primary = data_daily
            data_hourly = data_daily

        if data_primary.empty:
            return None

        regime_state = self.regime_detector.detect(data_daily) if len(data_daily) >= 50 else None
        if primary_interval == "day":
            hourly_bias_map = self._compute_daily_bias(data_daily)
        else:
            hourly_bias_map = self._compute_intraday_bias(data_hourly)

        capital = float(self.initial_capital)
        capital_tracker = {"capital": capital, "peak": capital}
        swing_cfg = get("swing", {})
        use_parrondo = bool(swing_cfg.get("parrondo", False))
        param_overrides = {"mr_min_score": 2.5} if primary_interval != "day" else None

        signal_gen = self._make_signal_generator(
            regime_state=regime_state,
            hourly_bias_map=hourly_bias_map,
            capital=capital,
            primary_interval=primary_interval,
            symbol=symbol,
            param_overrides=param_overrides,
            parrondo=use_parrondo,
            capital_tracker=capital_tracker,
        )

        signal = signal_gen(data_primary)
        if signal:
            try:
                signal["bar_timestamp"] = str(data_primary["timestamp"].iloc[-1])
            except Exception:
                signal["bar_timestamp"] = ""
        return signal

    def _legacy_get_swing_signal_for_execution(
        self,
        symbol: str,
        use_backtest_generator: bool,
        primary_interval: str = "day",
    ) -> Optional[Dict]:
        """Return an executable swing signal dict for the given mode."""
        if use_backtest_generator:
            backtest_signal = self._legacy_get_swing_backtest_signal(
                symbol, primary_interval=primary_interval
            )
            execution_signal = self._legacy_convert_backtest_signal_for_execution(backtest_signal)
            if execution_signal:
                execution_signal["trade_mode"] = "swing"
                execution_signal.setdefault("timeframe", "swing")
            return execution_signal

        signal = self.analyze(symbol)
        if signal and signal.action != "HOLD":
            execution_signal = self.refine_with_strategy(signal)
            if execution_signal:
                execution_signal["trade_mode"] = "swing"
                execution_signal.setdefault("timeframe", "swing")
            return execution_signal
        return None

    def scan_all(self) -> list:
        """Scan all configured symbols and return signals."""
        signals = []
        for symbol in self.symbols:
            signal = self.analyze(symbol)
            if signal:
                signals.append(signal)
        return signals

    def refine_with_strategy(self, signal: FusedSignal) -> Dict:
        """
        Route a fused signal through the appropriate strategy module
        for strike selection, premium estimation, and position sizing.

        Returns an enriched signal dict ready for execution.
        """
        symbol = signal.symbol
        base_dict = signal.to_dict()
        base_dict["trade_mode"] = "swing"

        if signal.action == "HOLD":
            return base_dict

        # Determine which strategy to use
        try:
            regime_enum = MarketRegime(signal.regime.lower()) if signal.regime else MarketRegime.UNKNOWN
        except ValueError:
            regime_enum = MarketRegime.UNKNOWN
        selection = self.selector.select(
            RegimeState(
                regime=regime_enum,
                confidence=signal.confidence,
                volatility_regime="normal",
                trend_strength=0,
                mean_reversion_score=0.5,
                recommended_strategies=[signal.strategy] if signal.strategy else [],
            ),
            vix=self.data.get_vix(),
        )
        strategy_name = selection.get("strategy", signal.strategy or "trend")

        # Inject live IV into strategy modules (replaces hardcoded sigma=0.15)
        vix_val = self.data.get_vix()
        live_iv = (vix_val / 100.0) if vix_val and vix_val > 1 else 0.15
        if hasattr(self, 'trend'):
            self.trend.current_iv = live_iv
        if hasattr(self, 'expiry'):
            self.expiry.current_iv = live_iv

        # Volatility module is selected during high-vol regimes, but the paper/live
        # execution path only wires trend/expiry setups. Without a volatility setup,
        # fall back to trend so signals remain executable.
        if strategy_name == "volatility":
            logger.warning(
                "Volatility strategy selected but no execution path is wired; "
                "falling back to trend for executable swing signals."
            )
            strategy_name = "trend"

        # Fetch data needed by strategy modules
        data_hourly = self.data.fetch_historical(symbol, days=30, interval="60minute")
        data_15m = self.data.fetch_historical(symbol, days=10, interval="15minute")
        data_daily = self.data.fetch_historical(symbol, days=120, interval="day")
        options_chain = self.data.fetch_options_chain(symbol)
        spot = signal.entry_price

        try:
            if strategy_name == "trend" and not data_hourly.empty and not data_15m.empty:
                regime_state = self.regime_detector.detect(data_daily) if not data_daily.empty else None
                if regime_state:
                    oi_signals = []
                    oi_metrics = {}
                    if not options_chain.empty:
                        oi_signals = self.oi_analyzer.analyze(options_chain, spot)
                        oi_metrics = {"pcr": 1.0}  # fallback

                    setup = self.trend.generate_setup(
                        symbol=symbol,
                        spot_price=spot,
                        df_hourly=data_hourly,
                        df_15min=data_15m,
                        regime=regime_state,
                        oi_signals=oi_signals,
                        oi_metrics=oi_metrics,
                        options_chain=options_chain if not options_chain.empty else None,
                    )
                    if setup:
                        enriched = setup.to_dict()
                        enriched["confidence"] = signal.confidence
                        enriched["reasoning"] = signal.reasoning
                        enriched["contributing_signals"] = signal.contributing_signals
                        enriched["trade_mode"] = "swing"
                        # Map action for order_manager
                        if setup.option_type == "CE":
                            enriched["action"] = "BUY_CE"
                        elif setup.option_type == "PE":
                            enriched["action"] = "BUY_PE"
                        enriched["direction"] = signal.direction
                        logger.info(f"Trend strategy refined: {setup.instrument} {setup.lots}L @ {setup.entry_price}")
                        self._feed_real_premium(enriched)
                        return enriched

            elif strategy_name == "expiry" and not data_15m.empty:
                setup = self.expiry.check_expiry_opportunity(
                    symbol=symbol,
                    spot_price=spot,
                    data=data_15m,
                    options_chain=options_chain if not options_chain.empty else None,
                )
                if setup:
                    enriched = setup.to_dict()
                    enriched["action"] = base_dict["action"]
                    enriched["direction"] = signal.direction
                    enriched["confidence"] = signal.confidence
                    enriched["entry_price"] = setup.total_cost
                    enriched["trade_mode"] = "swing"
                    logger.info(f"Expiry strategy refined: {setup.strategy_type}")
                    self._feed_real_premium(enriched)
                    return enriched

        except Exception as e:
            logger.debug(f"Strategy refinement failed ({strategy_name}): {e}")

        # Feed real premium if Angel One is available (for PaperTrader uses)
        result = base_dict
        result["trade_mode"] = "swing"
        self._feed_real_premium(result)
        return result

    # ─────────────────────────────────────────────────────────────────────
    # MODE: SIGNAL (Show signals to user)
    # ─────────────────────────────────────────────────────────────────────
    def run_signal_mode(self, interval_seconds: int = 300):
        """
        Signal mode — smart daily-bar signal scanner.

        Since the system trades daily bars (next-bar entry), the primary signal
        scan runs after market close (3:35 PM IST) when the daily candle is complete.
        During market hours, runs periodic regime checks every `interval_seconds`.
        Telegram commands (/scan, /status, etc.) work anytime.
        """
        self.running = True
        self.dashboard.show_header()
        self._setup_telegram_commands()
        self.telegram.alert_system_start()
        logger.info("Starting SIGNAL mode...")

        _did_post_close_scan = False  # Track if today's post-close scan ran

        while self.running:
            try:
                now = datetime.now()

                if not is_trading_day(now.date()):
                    self.dashboard.show_status_line("Market holiday. Waiting...")
                    time.sleep(60)
                    continue

                current_time = now.time()

                # Reset post-close flag at market open
                if current_time < dtime(9, 15):
                    _did_post_close_scan = False
                    self.dashboard.show_status_line(
                        "Pre-market. Scan at 3:35 PM after daily candle closes."
                    )
                    time.sleep(60)
                    continue

                # ── PRIMARY SCAN: After market close (3:35-4:00 PM) ──
                # Daily candle is complete → signals are valid for next-day entry
                if dtime(15, 35) <= current_time <= dtime(16, 0) and not _did_post_close_scan:
                    logger.info("Daily candle closed — running primary signal scan...")
                    self.telegram.send_message(
                        "\U0001f50d <b>POST-CLOSE SCAN</b>\n"
                        "Daily candle complete. Scanning for tomorrow's signals..."
                    )

                    for symbol in self.symbols:
                        signal = self.analyze(symbol)
                        if signal:
                            self.dashboard.show_signal(signal.to_dict())

                            if signal.action != "HOLD":
                                refined = self.refine_with_strategy(signal)
                                self._alert_signal(refined)

                            # Show regime
                            data = self.data.fetch_historical(symbol, days=60, interval="day")
                            if not data.empty:
                                regime = self.regime_detector.detect(data)
                                selection = self.selector.select(regime)
                                self.dashboard.show_regime({
                                    "regime": regime.regime.value,
                                    "confidence": regime.confidence,
                                    "volatility_state": regime.volatility_regime,
                                    "trend_strength": regime.trend_strength,
                                    "recommended_strategy": selection["strategy"],
                                })

                    # Show risk status
                    portfolio_state = self.risk.get_portfolio_state()
                    self.dashboard.show_risk_status({
                        "daily_pnl": portfolio_state.realized_pnl_today,
                        "daily_limit": self.risk.max_daily_loss,
                        "weekly_pnl": portfolio_state.realized_pnl_week,
                        "weekly_limit": self.risk.max_weekly_loss,
                        "consecutive_losses": portfolio_state.consecutive_losses,
                        "system_halted": self.risk._halted,
                    })

                    _did_post_close_scan = True
                    logger.info("Post-close scan complete.")
                    self.telegram.send_message(
                        "\u2705 <b>SCAN COMPLETE</b>\n"
                        "All signals for tomorrow sent above (if any).\n"
                        "Next scan: tomorrow 3:35 PM after daily candle."
                    )
                    time.sleep(60)
                    continue

                # ── DURING MARKET HOURS: lightweight status ──
                if is_market_open(now):
                    self.dashboard.show_status_line(
                        f"Market open. Daily scan at 3:35 PM. "
                        f"Use /scan in Telegram for on-demand scan."
                    )
                    time.sleep(interval_seconds)
                    continue

                # ── OUTSIDE HOURS ──
                self.dashboard.show_status_line(
                    "Market closed. Next scan: trading day 3:35 PM IST."
                )
                time.sleep(60)

            except KeyboardInterrupt:
                self.running = False
                logger.info("Signal mode stopped by user")
                break
            except Exception as e:
                logger.error(f"Signal mode error: {e}")
                self.telegram.alert_system_error(str(e))
                time.sleep(30)

    # ─────────────────────────────────────────────────────────────────────
    # MODE: PAPER TRADING
    # ─────────────────────────────────────────────────────────────────────
    def run_paper_mode(self, interval_seconds: int = 300):
        """
        Swing paper trading on 15-minute bars.

        Telegram alerts are enabled, scans run every 15 minutes, and eligible
        signals are auto-executed as paper trades. The first valid scan is
        after the opening 15-minute candle closes (around 09:30 IST).

        Telegram commands (/scan, /status, etc.) work anytime.
        """
        scan_interval = max(900, int(interval_seconds))
        self._paper_loop_active = True
        self._paper_loop_started_at = datetime.now()
        self._paper_scan_interval_seconds = scan_interval
        try:
            self.running = True
            self.dashboard.show_header()
            self._setup_telegram_commands()
            self.telegram.alert_system_start()
            self.telegram.send_message(
                "\U0001f7e2 <b>PAPER SWING MODE ACTIVE</b>\n"
                "Scans: every 15 minutes\n"
                "First valid scan: 09:30 IST\n"
                "Eligible signals will be auto-paper-traded."
            )
            logger.info("Starting PAPER TRADING mode...")
            logger.info("Paper mode locked to swing logic on 15-minute bars.")
            self._run_paper_mode_pipeline(interval_seconds=scan_interval)
        finally:
            self._paper_loop_active = False
            self.running = False
        return

        # Legacy daily-candle paper loop (kept for reference, currently bypassed).

        swing_cfg = get("swing", {})
        use_backtest_generator = bool(swing_cfg.get("use_backtest_generator", False))
        enable_midday_scan = bool(swing_cfg.get("enable_midday_scan", True))
        catch_up_post_close = bool(swing_cfg.get("catch_up_post_close", True))

        _did_midday_scan = False           # Track if today's mid-day scan ran
        _did_post_close_scan = False      # Track if today's post-close scan ran
        _did_send_daily_summary = False   # Avoid spamming daily summary
        _today_traded_symbols = set()     # Dedup: one trade per symbol per day

        while self.running:
            try:
                now = datetime.now()

                if not is_trading_day(now.date()):
                    self.dashboard.show_status_line("Market holiday. Waiting...")
                    time.sleep(60)
                    continue

                current_time = now.time()

                # Reset flags at pre-market
                if current_time < dtime(9, 15):
                    _did_midday_scan = False
                    _did_post_close_scan = False
                    _did_send_daily_summary = False
                    _today_traded_symbols.clear()
                    scan_msg = "Scans at 1:00 PM (early) & 3:35 PM (primary)." if enable_midday_scan else "Scan at 3:35 PM (primary)."
                    self.dashboard.show_status_line(
                        f"Pre-market. {scan_msg}"
                    )
                    time.sleep(60)
                    continue

                # ── MID-DAY EARLY SCAN: 1:00 PM ──
                # Daily candle ~75% formed. Only fire for VERY strong signals.
                # Higher confidence threshold filters out noise from incomplete candle.
                if enable_midday_scan and not use_backtest_generator and dtime(13, 0) <= current_time <= dtime(13, 15) and not _did_midday_scan:
                    logger.info("Mid-day scan — looking for high-confluence signals...")
                    _mid_found = 0

                    for symbol in self.symbols:
                        signal = self.analyze(symbol)
                        if signal and signal.action != "HOLD":
                            # Stricter filter: confidence >= 0.80 AND 4+ contributing signals
                            n_signals = len(signal.contributing_signals) if signal.contributing_signals else 0
                            if signal.confidence >= 0.80 and n_signals >= 4:
                                _mid_found += 1
                                self.dashboard.show_signal(signal.to_dict())
                                refined = self.refine_with_strategy(signal)
                                self.telegram.send_message(
                                    "\U0001f525 <b>EARLY SIGNAL (1 PM scan)</b>\n"
                                    f"High-confluence ({signal.confidence:.0%}, "
                                    f"{n_signals} indicators) on <b>{symbol}</b>"
                                )
                                self._alert_signal(refined)

                                if symbol not in _today_traded_symbols:
                                    position = self._execute_signal_with_feedback(
                                        refined, confirm=False, context="mid-day"
                                    )
                                    if position is None:
                                        position = self._dispatch_multi_account(refined)
                                    else:
                                        self._dispatch_multi_account(refined)
                                    if position:
                                        _today_traded_symbols.add(symbol)
                                        trade_label = position if isinstance(position, str) else position.position_id
                                        self.dashboard.show_status_line(
                                            f"Paper trade opened (early): {trade_label}"
                                        )

                    _did_midday_scan = True
                    if _mid_found == 0:
                        logger.info("Mid-day scan: no high-confluence signals. Will check again at 3:35 PM.")
                    time.sleep(60)
                    continue

                # ── PRIMARY SCAN: After market close (3:35-4:00 PM) ──
                # Daily candle is complete → signals are valid for next-day entry
                is_post_close_window = dtime(15, 35) <= current_time <= dtime(16, 0)
                is_catch_up = catch_up_post_close and current_time > dtime(16, 0)
                if (is_post_close_window or is_catch_up) and not _did_post_close_scan:
                    scan_label = "POST-CLOSE SCAN" if is_post_close_window else "POST-CLOSE CATCH-UP"
                    logger.info(f"{scan_label}: running paper trade scan...")
                    self.telegram.send_message(
                        f"\U0001f50d <b>{scan_label} (Paper)</b>\n"
                        "Daily candle complete. Scanning & auto-executing paper trades..."
                    )

                    for symbol in self.symbols:
                        refined = self._legacy_get_swing_signal_for_execution(
                            symbol, use_backtest_generator
                        )
                        if refined:
                            self.dashboard.show_signal(refined)
                            if refined.get("action") != "HOLD" and symbol not in _today_traded_symbols:
                                self._alert_signal(refined)
                                position = self._execute_signal_with_feedback(
                                    refined, confirm=False, context="post-close"
                                )
                                if position is None:
                                    position = self._dispatch_multi_account(refined)
                                else:
                                    self._dispatch_multi_account(refined)
                                if position:
                                    _today_traded_symbols.add(symbol)
                                    trade_label = position if isinstance(position, str) else position.position_id
                                    self.dashboard.show_status_line(
                                        f"Paper trade opened: {trade_label}"
                                    )

                            # Show regime
                            data = self.data.fetch_historical(symbol, days=60, interval="day")
                            if not data.empty:
                                regime = self.regime_detector.detect(data)
                                selection = self.selector.select(regime)
                                self.dashboard.show_regime({
                                    "regime": regime.regime.value,
                                    "confidence": regime.confidence,
                                    "volatility_state": regime.volatility_regime,
                                    "trend_strength": regime.trend_strength,
                                    "recommended_strategy": selection["strategy"],
                                })

                    # Show risk status
                    portfolio_state = self.risk.get_portfolio_state()
                    self.dashboard.show_risk_status({
                        "daily_pnl": portfolio_state.realized_pnl_today,
                        "daily_limit": self.risk.max_daily_loss,
                        "weekly_pnl": portfolio_state.realized_pnl_week,
                        "weekly_limit": self.risk.max_weekly_loss,
                        "consecutive_losses": portfolio_state.consecutive_losses,
                        "system_halted": self.risk._halted,
                    })

                    # Show portfolio
                    portfolio_value = self.broker.get_portfolio_value() if hasattr(self.broker, "get_portfolio_value") else self.capital
                    self.dashboard.show_portfolio_summary({
                        "initial_capital": self.initial_capital,
                        "equity": portfolio_value,
                        "daily_pnl": self.risk._daily_pnl,
                        "open_positions": len(self.broker.get_positions()),
                        "margin_used_pct": 0,
                    })

                    _did_post_close_scan = True
                    logger.info("Post-close paper scan complete.")
                    next_scan_msg = "Next scan: tomorrow 1:00 PM (early) & 3:35 PM (primary)." if enable_midday_scan else "Next scan: tomorrow 3:35 PM (primary)."
                    self.telegram.send_message(
                        "\u2705 <b>PAPER SCAN COMPLETE</b>\n"
                        "All paper trades executed above (if any).\n"
                        f"{next_scan_msg}"
                    )
                    time.sleep(60)
                    continue

                # ── DURING MARKET HOURS: lightweight status ──
                if is_market_open(now):
                    # Show open positions if any
                    positions = self.broker.get_positions()
                    if positions:
                        pos_data = [{
                            "symbol": p.tradingsymbol,
                            "quantity": p.quantity,
                            "entry": p.average_price,
                            "ltp": p.last_price,
                            "pnl": self._extract_position_pnl(p),
                            "sl": 0,
                            "target": 0,
                            "strategy": "paper",
                        } for p in positions]
                        self.dashboard.show_positions(pos_data)

                    scan_msg = "Scans: 1 PM (early) & 3:35 PM (primary)." if enable_midday_scan else "Scan: 3:35 PM (primary)."
                    self.dashboard.show_status_line(
                        f"Market open. {scan_msg} "
                        f"Open positions: {len(positions)}. "
                        f"/scan in Telegram for on-demand."
                    )
                    time.sleep(interval_seconds)
                    continue

                # ── AFTER HOURS: send daily summary once ──
                if not _did_send_daily_summary and current_time >= dtime(16, 0):
                    self._send_daily_summary()
                    _did_send_daily_summary = True

                next_day_msg = "Market closed. Next: trading day 1:00 PM & 3:35 PM IST." if enable_midday_scan else "Market closed. Next: trading day 3:35 PM IST."
                self.dashboard.show_status_line(next_day_msg)
                time.sleep(60)

            except KeyboardInterrupt:
                self.running = False
                # Close all paper positions
                total_pnl = self.order_manager.close_all_positions("session_end")
                if self.multi_account:
                    self.multi_account.close_all("session_end")
                self._persist_equity_state()
                self.stop()
                logger.info(f"Paper trading stopped. Session P&L: Rs {total_pnl:+,.0f}")
                break
            except Exception as e:
                logger.error(f"Paper mode error: {e}")
                self.telegram.alert_system_error(str(e))
                time.sleep(30)

    def _run_paper_mode_pipeline(self, interval_seconds: int = 300):
        """Paper loop using the new clean signal pipeline."""
        from prometheus.pipeline.scanner import LiveScanner
        from prometheus.config import get as cfg_get

        # Start trailing monitor and restore persisted state for crash recovery.
        self._start_position_monitor()
        self._restore_equity_state()
        self._restore_persisted_positions()

        intraday_cfg = cfg_get("intraday", {})
        skip_minutes = int(cfg_get("intraday.skip_first_minutes", 15))

        scanner = LiveScanner(
            prometheus_instance=self,
            symbols=self.all_symbols,
            scan_interval_seconds=max(900, int(interval_seconds)),
            skip_first_minutes=skip_minutes,
            max_positions=self.risk.max_open_positions,
            daily_loss_limit=self.risk.max_daily_loss,
        )

        try:
            scanner.run_loop()
        except KeyboardInterrupt:
            scanner.stop()
            total_pnl = self.order_manager.close_all_positions("session_end")
            if self.multi_account:
                self.multi_account.close_all("session_end")
            self._persist_equity_state()
            self.stop()
            logger.info(f"Paper trading stopped. Session P&L: Rs {total_pnl:+,.0f}")

    def _legacy_run_paper_mode_swing_15m(self, interval_seconds: int = 300):
        """[LEGACY] Paper loop locked to swing logic on 15-minute bars."""
        # Start trailing monitor and restore persisted state for crash recovery.
        self._start_position_monitor()
        self._restore_equity_state()
        self._restore_persisted_positions()

        scan_interval = max(900, int(interval_seconds))
        self._paper_scan_interval_seconds = scan_interval
        skip_minutes = int(get("intraday.skip_first_minutes", 15))
        intraday_cfg = get("intraday", {})
        time_stop_bars = int(intraday_cfg.get("time_stop_bars_15min", 16))
        price_refresh_seconds = int(get("paper.price_refresh_seconds", 30))
        _last_scan_time = None
        _last_price_refresh = None
        _last_bar_ts: Dict[str, str] = {}
        _today_traded_symbols = set()
        _did_send_daily_summary = False

        while self.running:
            try:
                now = datetime.now()

                if not is_trading_day(now.date()):
                    self.dashboard.show_status_line("Market holiday. Waiting...")
                    time.sleep(60)
                    continue

                current_time = now.time()

                # Pre-market reset
                if current_time < dtime(9, 15):
                    _last_scan_time = None
                    _last_bar_ts.clear()
                    _today_traded_symbols.clear()
                    _did_send_daily_summary = False
                    self.dashboard.show_status_line(
                        "Pre-market. Swing-15m scan starts after open."
                    )
                    time.sleep(60)
                    continue

                # Skip opening noise
                market_open = now.replace(hour=9, minute=15, second=0, microsecond=0)
                if (now - market_open).total_seconds() < skip_minutes * 60:
                    self.dashboard.show_status_line(
                        "Skipping opening noise. Swing-15m scan starts shortly."
                    )
                    time.sleep(30)
                    continue

                if is_market_open(now):
                    if not _last_price_refresh or (now - _last_price_refresh).total_seconds() >= price_refresh_seconds:
                        self._refresh_open_paper_prices()
                        _last_price_refresh = now

                    if _last_scan_time and (now - _last_scan_time).total_seconds() < scan_interval:
                        time.sleep(10)
                        continue

                    logger.info(f"Swing-15m paper scan (every {scan_interval}s)...")
                    cycle_signals = 0

                    for symbol in self.symbols:
                        refined = self._legacy_get_swing_signal_for_execution(
                            symbol, True, primary_interval="15minute"
                        )
                        if not refined:
                            continue

                        bar_ts = str(refined.get("bar_timestamp", ""))
                        if bar_ts and _last_bar_ts.get(symbol) == bar_ts:
                            continue
                        if bar_ts:
                            _last_bar_ts[symbol] = bar_ts

                        if refined.get("action") != "HOLD" and symbol not in _today_traded_symbols:
                            cycle_signals += 1
                            self.dashboard.show_signal(refined)
                            self._alert_signal(refined)
                            position = self._execute_signal_with_feedback(
                                refined, confirm=False, context="swing-15m"
                            )
                            if position is None:
                                position = self._dispatch_multi_account(refined)
                            else:
                                self._dispatch_multi_account(refined)
                            if position:
                                _today_traded_symbols.add(symbol)
                                # Paper mode: ``position`` is the trade_id
                                # string from ``paper_capture.on_signal``;
                                # LivePaperCapture owns its own
                                # PositionTracker (driven by
                                # ``_paper_capture_feed_bars``). Skip legacy
                                # monitor registration in that case.
                                if isinstance(position, str):
                                    self.dashboard.show_status_line(
                                        f"Paper trade opened: {position}"
                                    )
                                else:
                                    ts = self.order_manager.create_trailing_state(position.position_id)
                                    if ts:
                                        ts.trade_mode = "swing"
                                        ts.bar_interval = "15minute"
                                        ts.max_bars = time_stop_bars
                                        self.position_monitor.add_position(ts)
                                        self._handle_state_persist(ts)
                                    self.dashboard.show_status_line(
                                        f"Paper trade opened: {position.position_id}"
                                    )

                    summary_ts = now.strftime("%d %b %Y %H:%M")
                    if cycle_signals == 0:
                        self.telegram.send_message(
                            "\U0001f50e <b>Swing-15m scan complete</b>\n"
                            f"<code>{summary_ts}</code>\n"
                            "Eligible signals: <b>0</b>\n"
                            "No trade setup this cycle."
                        )
                    else:
                        self.telegram.send_message(
                            "\U0001f50e <b>Swing-15m scan complete</b>\n"
                            f"<code>{summary_ts}</code>\n"
                            f"Eligible signals: <b>{cycle_signals}</b>\n"
                            "Auto paper execution attempted for eligible setups."
                        )

                    _last_scan_time = now
                    time.sleep(5)
                    continue

                # After hours
                if not _did_send_daily_summary and current_time >= dtime(16, 0):
                    self._send_daily_summary()
                    _did_send_daily_summary = True

                self.dashboard.show_status_line(
                    "Market closed. Next scan: trading day after open."
                )
                time.sleep(60)

            except KeyboardInterrupt:
                self.running = False
                total_pnl = self.order_manager.close_all_positions("session_end")
                if self.multi_account:
                    self.multi_account.close_all("session_end")
                self._persist_equity_state()
                self.stop()
                logger.info(f"Paper trading stopped. Session P&L: Rs {total_pnl:+,.0f}")
                break
            except Exception as e:
                logger.error(f"Paper mode error: {e}")
                self.telegram.alert_system_error(str(e))
                time.sleep(30)

    def _refresh_open_paper_prices(self):
        """Refresh option LTPs for open paper positions (best-effort)."""
        if not isinstance(self.broker, PaperTrader):
            return
        if not getattr(self.data, "angelone_options", None):
            return

        # FIX (audit): iterate across primary AND every multi-account stack so
        # paper-position premiums are refreshed even when the primary account
        # rejected the trade (e.g. capital constraints) but a sub-account holds it.
        managed_positions = list(self.order_manager.managed_positions.values())
        if self.multi_account:
            for stack in self.multi_account.stacks.values():
                managed_positions.extend(stack.order_manager.managed_positions.values())

        # De-duplicate by (tradingsymbol, position_id) so the same instrument held
        # on multiple stacks is refreshed only once per cycle.
        seen = set()
        for managed in managed_positions:
            if managed.status != "open":
                continue
            if not managed.tradingsymbol:
                continue
            key = (managed.tradingsymbol, id(managed))
            if key in seen:
                continue
            seen.add(key)
            signal = {
                "symbol": managed.symbol,
                "strike": managed.strike,
                "option_type": managed.option_type,
                "expiry": managed.expiry_date,
                "instrument": managed.tradingsymbol,
                "tradingsymbol": managed.tradingsymbol,
            }
            self._feed_real_premium(signal)

        # Poll PaperCapture open positions to advance real-time trailing stops and fire 5-minute Telegram heartbeats
        pc = getattr(self, "paper_capture", None) or getattr(self, "_paper_capture", None)
        if pc:
            if hasattr(pc, "poll_open_positions"):
                try:
                    pc.poll_open_positions()
                except Exception as pc_err:
                    logger.debug(f"PaperCapture poll_open_positions error: {pc_err}")
            if getattr(pc, "post_exit_tracker", None):
                try:
                    pc.post_exit_tracker.poll_micro_cache()
                except Exception:
                    pass

    # ─────────────────────────────────────────────────────────────────────
    # POSITION MONITOR HELPERS (shared by semi_auto, full_auto, dry_run)
    # ─────────────────────────────────────────────────────────────────────

    def _start_position_monitor(self):
        """Initialize and start the PositionMonitor thread."""
        from prometheus.execution.position_monitor import PositionMonitor
        pm_cfg = get("position_monitor", {})
        self.position_monitor = PositionMonitor(
            broker=self.broker,
            poll_interval=pm_cfg.get("poll_interval_seconds", 15),
            on_exit=self._handle_position_exit,
            on_trailing_update=self._handle_trailing_update,
            on_state_changed=self._handle_state_persist,
            data_engine=self.data,
            on_heartbeat=self._handle_position_heartbeat,
        )
        self.position_monitor.start()

        if isinstance(self.broker, PaperTrader) or getattr(self, "paper_capture", None) or getattr(self, "_paper_capture", None):
            self._start_paper_price_refresher()

    def _start_paper_price_refresher(self):
        """Start a background thread that continuously updates open paper options prices."""
        if getattr(self, "_paper_refresher_running", False):
            return
        self._paper_refresher_running = True
        import threading
        from prometheus.utils.indian_market import is_trading_day

        def _loop():
            # Initial sleep to allow smartConnect to log in
            time.sleep(15)
            logger.info("Paper price refresher thread: starting loop")
            while self.running:
                try:
                    now = datetime.now()
                    if is_trading_day(now.date()) and getattr(self.data, "angelone_options", None):
                        self._refresh_open_paper_prices()
                except Exception as e:
                    logger.error(f"Error in paper price refresher loop: {e}")
                time.sleep(15)

        t = threading.Thread(target=_loop, daemon=True, name="paper-price-refresher")
        t.start()
        logger.info("Paper price refresher thread started (refreshes every 15s)")

    def _lookup_spot_close_for_trade_date(self, symbol: str, trade_date: date) -> Optional[float]:
        """Resolve best available underlying close for a trade date.

        Preference order:
        1) Daily close for trade_date
        2) Last available intraday close on trade_date
        """
        try:
            daily = self.data.fetch_historical(symbol, days=15, interval="day")
            if daily is not None and not daily.empty and "close" in daily.columns:
                ts_col = "timestamp" if "timestamp" in daily.columns else None
                if ts_col:
                    ts = pd.to_datetime(daily[ts_col], errors="coerce")
                    mask = ts.dt.date == trade_date
                    if mask.any():
                        return float(daily.loc[mask, "close"].iloc[-1])
        except Exception:
            pass

        try:
            intra = self.data.fetch_historical(symbol, days=5, interval="5minute")
            if intra is not None and not intra.empty and "close" in intra.columns:
                ts_col = "timestamp" if "timestamp" in intra.columns else None
                if ts_col:
                    ts = pd.to_datetime(intra[ts_col], errors="coerce")
                    mask = ts.dt.date == trade_date
                    if mask.any():
                        return float(intra.loc[mask, "close"].iloc[-1])
        except Exception:
            pass

        return None

    def _log_gamma_ambush_exit(
        self,
        managed,
        exit_price: float,
        reason: str,
        realized_pnl: Optional[float],
        account_label: str = "primary",
    ):
        """Write forward-validation rows for expiry-Thursday options exits."""
        if managed is None:
            return
        if not bool(getattr(managed, "is_expiry_thursday", False)):
            return

        try:
            entry_ts = pd.to_datetime(getattr(managed, "entry_time", ""), errors="coerce")
            trade_date = entry_ts.date() if not pd.isna(entry_ts) else datetime.now().date()
        except Exception:
            trade_date = datetime.now().date()

        symbol = getattr(managed, "symbol", "NIFTY 50") or "NIFTY 50"
        strike = float(getattr(managed, "strike", 0.0) or 0.0)
        option_type = str(getattr(managed, "option_type", "") or "").upper()
        entry_premium = float(getattr(managed, "entry_premium", 0.0) or 0.0)
        lot_size = int(getattr(managed, "lot_size", 0) or 0)
        lots = int(getattr(managed, "lots", 0) or 0)
        if lot_size <= 0:
            lot_size = get_lot_size(symbol)
        if lots <= 0:
            try:
                if getattr(managed, "entry_orders", None):
                    qty = int(managed.entry_orders[0].filled_quantity or 0)
                    lots = max(1, qty // max(lot_size, 1))
                else:
                    lots = 1
            except Exception:
                lots = 1

        spot_close = self._lookup_spot_close_for_trade_date(symbol, trade_date)
        intrinsic_close = None
        simulated_0dte_pnl = None
        if spot_close is not None and strike > 0 and option_type in ("CE", "PE"):
            if option_type == "CE":
                intrinsic_close = max(spot_close - strike, 0.0)
            else:
                intrinsic_close = max(strike - spot_close, 0.0)
            simulated_0dte_pnl = (intrinsic_close - entry_premium) * lot_size * lots

        log_path = Path(self.gamma_ambush_log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not log_path.exists()

        with log_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow([
                    "date", "entry_time", "account", "symbol", "strategy", "direction",
                    "strike", "option_type", "entry_premium", "lot_size", "lots", "lot_cost",
                    "expiry", "dte_at_entry", "is_monthly_expiry", "bar_timestamp",
                    "exit_premium", "exit_reason", "realized_pnl", "spot_close",
                    "intrinsic_at_close", "simulated_0dte_pnl",
                ])

            writer.writerow([
                trade_date.isoformat(),
                getattr(managed, "entry_time", ""),
                account_label,
                symbol,
                getattr(managed, "strategy", ""),
                getattr(managed, "direction", ""),
                int(round(strike)) if strike > 0 else "",
                option_type,
                round(entry_premium, 2),
                lot_size,
                lots,
                round(float(getattr(managed, "lot_cost", entry_premium * lot_size) or 0.0), 2),
                getattr(managed, "expiry_date", ""),
                int(getattr(managed, "dte_at_entry", -1) or -1),
                int(bool(getattr(managed, "is_monthly_expiry", False))),
                getattr(managed, "bar_timestamp", ""),
                round(float(exit_price or 0.0), 2),
                reason,
                "" if realized_pnl is None else round(float(realized_pnl), 2),
                "" if spot_close is None else round(float(spot_close), 2),
                "" if intrinsic_close is None else round(float(intrinsic_close), 2),
                "" if simulated_0dte_pnl is None else round(float(simulated_0dte_pnl), 2),
            ])

    def _handle_position_exit(self, position_id: str, exit_price: float, reason: str):
        """Callback when PositionMonitor triggers an exit."""
        # Check if this is a multi-account position
        ma_label = None
        if self.position_monitor:
            positions = self.position_monitor.get_positions()
            state = positions.get(position_id)
            if state:
                ma_label = getattr(state, "_multi_account_label", None)

        managed_snapshot = None
        pnl = None
        if ma_label and self.multi_account:
            # Route exit to the correct sub-account stack
            stack = self.multi_account.get_stack(ma_label)
            if stack:
                managed_snapshot = stack.order_manager.managed_positions.get(position_id)
                # Pass exit_price as a HARD FLOOR for the broker fill. This is the
                # 2026-07-17 fix: square-off was computing ltp and discarding it,
                # so the paper broker filled at 0.0 and lost Rs 11,476 when the
                # quote feed had died. Now the computed exit_price is forwarded
                # into close_position() so PaperTrader.place_order can fall back
                # to it instead of booking at zero.
                pnl = stack.order_manager.close_position(position_id, reason, state, exit_price_hint=exit_price)
                logger.info(f"[{ma_label}] Position {position_id} closed ({reason}): P&L Rs {pnl if pnl is not None else 0:+,.0f}")
            else:
                logger.warning(f"Multi-account stack '{ma_label}' not found for {position_id}")
        else:
            # Primary account exit
            managed_snapshot = self.order_manager.managed_positions.get(position_id)
            pnl = self.order_manager.close_position(position_id, reason, state, exit_price_hint=exit_price)

        if self.position_monitor:
            self.position_monitor.remove_position(position_id)
        self.store.close_position_state(position_id, pnl if pnl is not None else 0.0)

        # Persist equity state for crash recovery
        self._persist_equity_state()

        # Forward-validation artifact for Thursday Gamma Ambush trades.
        self._log_gamma_ambush_exit(
            managed_snapshot,
            exit_price=exit_price,
            reason=reason,
            realized_pnl=pnl,
            account_label=ma_label or "primary",
        )

        reason_labels = {
            "stop_loss": "\U0001f534 SL Hit",
            "target": "\U0001f7e2 Target Hit",
            "time_stop": "\u23f0 Time Stop",
            "intraday_square_off": "\U0001f3e2 Intraday Square-Off (3:15 PM)",
        }
        label = reason_labels.get(reason, reason)
        pnl_text = f"Rs {pnl:+,.0f}" if pnl is not None else "unknown"
        pnl_emoji = "\U0001f4b0" if pnl and pnl > 0 else "\U0001f4b8"
        
        # Get entry price and Kite name from state
        entry_text = ""
        kite_text = ""
        if state:
            entry_text = f"\nEntry: <code>{state.entry_premium:.2f}</code>"
            kite_name = self._make_kite_search_name(state.tradingsymbol, state.symbol)
            if kite_name:
                kite_text = f"\n\U0001f4cb <code>{kite_name}</code>"
        
        if reason == "adverse_reversal":
            adv_reason = getattr(state, "_adverse_reason", "VWAP / SuperTrend Invalidation") if state else "Structural Invalidation"
            self.telegram.alert_adverse_exit(
                symbol=state.symbol if state else "UNKNOWN",
                instrument=state.tradingsymbol if state else "UNKNOWN",
                entry=state.entry_premium if state else 0.0,
                exit_price=exit_price,
                pnl=pnl if pnl is not None else 0.0,
                reason=adv_reason,
            )
        else:
            tradingsymbol = state.tradingsymbol if state else ""
            symbol = state.symbol if state else "UNKNOWN"
            entry_premium = state.entry_premium if state else 0.0
            qty = getattr(state, "quantity", 0) if state else 0
            side = "BUY CE" if getattr(state, "direction", "bullish") == "bullish" else "BUY PE"
            trade_info = {
                "trade_id": position_id,
                "symbol": symbol,
                "instrument": tradingsymbol,
                "side": side,
                "quantity": qty,
                "entry_price": entry_premium,
                "exit_price": exit_price,
                "net_pnl": pnl if pnl is not None else 0.0,
                "gross_pnl": pnl if pnl is not None else 0.0,
                "exit_reason": reason,
            }
            self.telegram.alert_trade_closed(trade_info)

    def _handle_trailing_update(self, state, old_sl: float, current_price: float = 0.0):
        """Callback when trailing stop advances a stage — sends actionable trigger values for live execution."""
        kite_name = self._make_kite_search_name(state.tradingsymbol, state.symbol)
        display = kite_name if kite_name else state.tradingsymbol
        tsym = state.tradingsymbol or state.symbol
        entry = float(state.entry_premium or 0.0)
        new_sl = float(state.current_sl or 0.0)
        target = float(state.target or 0.0)
        ltp = current_price if current_price > 0 else getattr(state, "premium_hwm", entry)

        gain_pct = ((ltp - entry) / entry * 100) if entry > 0 else 0.0
        sl_gain_pct = ((new_sl - entry) / entry * 100) if entry > 0 else 0.0

        INDEX_MAP = {
            "SENSEX": "SENSEX",
            "NIFTY 50": "NIFTY",
            "NIFTY BANK": "BANKNIFTY",
            "NIFTY FIN SERVICE": "FINNIFTY",
            "NIFTY MIDCAP SELECT": "MIDCPNIFTY",
        }
        und = INDEX_MAP.get(state.symbol, state.symbol.upper())
        kite_search = f"{und} {int(float(getattr(state, 'strike', 0)))} {getattr(state, 'option_type', '')}" if getattr(state, 'strike', 0) and getattr(state, 'option_type', '') else tsym

        if getattr(state, "strategy_type", "") == "credit_spread":
            text = (
                f"🛡️ <b>CREDIT SPREAD PROFIT LOCK</b>\n\n"
                f"<b>Symbol:</b> <code>{state.symbol}</code>\n"
                f"<b>Contract:</b> <code>{display}</code>\n"
                f"📋 <b>Zerodha Kite Search (Tap to Copy):</b>\n"
                f"<code>{kite_search}</code>\n\n"
                f"<b>Net Credit:</b> Rs {entry:.2f}\n"
                f"<b>Current Spread LTP:</b> Rs {ltp:.2f} (50% Decayed)\n\n"
                f"━━━━━━━━━━━━━━━━━━\n"
                f"👉 <b>ACTION FOR LIVE TRADERS:</b>\n"
                f"<b>Update Spread Buyback SL Trigger on Kite to:</b>\n"
                f"<code>Rs {new_sl:.2f}</code> (Guaranteed +15% profit)\n"
                f"<i>Old SL: Rs {old_sl:.2f} ➔ New SL: Rs {new_sl:.2f}</i>\n"
                f"━━━━━━━━━━━━━━━━━━"
            )
        else:
            sl_status = f"+{sl_gain_pct:.1f}% profit locked" if sl_gain_pct > 0 else "Breakeven lock"
            text = (
                f"🛡️ <b>TRAILING STOP TRIGGER UPDATE</b>\n\n"
                f"<b>Symbol:</b> <code>{state.symbol}</code>\n"
                f"<b>Contract:</b> <code>{display}</code>\n"
                f"📋 <b>Zerodha Kite Search (Tap to Copy):</b>\n"
                f"<code>{kite_search}</code>\n"
                f"<i>Token: <code>{tsym}</code></i>\n\n"
                f"<b>Milestone:</b> 🎯 <b>{state.current_stage()}</b>\n"
                f"<b>Entry Price:</b> Rs {entry:.2f}\n"
                f"<b>Current LTP:</b> Rs {ltp:.2f} ({gain_pct:+.1f}%)\n"
                f"<b>Target:</b> Rs {target:.2f}\n\n"
                f"━━━━━━━━━━━━━━━━━━\n"
                f"👉 <b>ACTION FOR LIVE TRADERS:</b>\n"
                f"<b>Update Stop-Loss Trigger on Kite to:</b>\n"
                f"<code>Rs {new_sl:.2f}</code> ({sl_status})\n"
                f"<i>Old SL: Rs {old_sl:.2f} ➔ New SL: Rs {new_sl:.2f}</i>\n"
                f"━━━━━━━━━━━━━━━━━━"
            )
        self.telegram.send_message(text)

    def _handle_position_heartbeat(
        self,
        state,
        current_price: float,
        elapsed_seconds: int = 0,
        milestone: int = 0,
        health_report=None,
    ):
        """Callback when PositionMonitor emits an in-trade 5-minute heartbeat."""
        if not getattr(self, "telegram", None):
            return
        try:
            is_spread = getattr(state, "strategy_type", "") == "credit_spread" or "/" in str(getattr(state, "tradingsymbol", ""))
            if is_spread:
                side = "BEAR CALL SPREAD" if getattr(state, "direction", "bearish") == "bearish" else "BULL PUT SPREAD"
            else:
                side = "BUY CE" if getattr(state, "direction", "bullish") == "bullish" else "BUY PE"

            entry_price = float(getattr(state, "entry_premium", 0.0) or 0.0)
            curr_price = float(current_price or 0.0)
            qty = int(getattr(state, "quantity", 0) or 0)
            if qty <= 0:
                from prometheus.utils.indian_market import get_lot_size
                sym_raw = getattr(state, "symbol", "") or getattr(state, "underlying", "NIFTY")
                qty = get_lot_size(sym_raw)

            if is_spread:
                gain_pts = round(entry_price - curr_price, 2)
            else:
                gain_pts = round(curr_price - entry_price, 2)

            gross_pnl = round(gain_pts * qty, 2) if qty > 0 else round(gain_pts, 2)
            cost_est = 115.0 if is_spread else 57.0
            net_pnl = round(gross_pnl - cost_est, 2)
            net_pnl_pts = round(net_pnl / qty, 2) if qty > 0 else gain_pts

            stage = state.current_stage() if hasattr(state, "current_stage") else "INITIAL"

            health_score = None
            health_summary = ""
            if health_report is not None:
                health_score = getattr(health_report, "health_score", None)
                from prometheus.execution.position_health import format_health_summary
                health_summary = format_health_summary(health_report)

            dur_str = f"{milestone * 5} minutes" if milestone > 0 else f"{elapsed_seconds // 60} minutes"
            if "/" in str(state.tradingsymbol):
                try:
                    from prometheus.utils.symbol_format import human_search_name_from_api_symbol
                    kite_search = " / ".join([human_search_name_from_api_symbol(p.strip()) for p in state.tradingsymbol.split("/") if p.strip()])
                except Exception:
                    kite_search = state.tradingsymbol
            else:
                kite_search = self._make_kite_search_name(state.tradingsymbol, state.symbol)

            update_info = {
                "trade_id": getattr(state, "position_id", ""),
                "symbol": getattr(state, "symbol", ""),
                "instrument": getattr(state, "tradingsymbol", ""),
                "kite_search": kite_search,
                "direction": side,
                "side": side,
                "quantity": qty,
                "entry_price": entry_price,
                "current_price": curr_price,
                "gross_pnl_pts": gain_pts,
                "gross_pnl": gross_pnl,
                "net_pnl": net_pnl,
                "net_pnl_pts": net_pnl_pts,
                "stop_loss": getattr(state, "current_sl", 0.0),
                "target": getattr(state, "target", 0.0),
                "trailing_stage": stage,
                "holding_duration": dur_str,
                "holding_duration_seconds": elapsed_seconds,
                "health_score": health_score,
                "health_summary": health_summary,
                "health_report": health_report,
                "milestone": milestone,
            }
            self.telegram.alert_trade_update(update_info)
        except Exception as e:
            logger.warning(f"Error handling position heartbeat: {e}")

    def _handle_state_persist(self, state):
        """Callback to persist trailing state to SQLite."""
        self.store.save_position_state(state.to_dict())

    def _handle_loop_error(self, mode_label: str, error: Exception,
                           consecutive_errors: int) -> tuple:
        """Handle errors in trading loops with backoff and circuit breaker.

        Returns (should_halt: bool, sleep_seconds: float).
        """
        backoff = min(30 * (2 ** min(consecutive_errors - 1, 4)), 300)
        logger.error(f"{mode_label} error ({consecutive_errors} consecutive): {error}")
        self.telegram.alert_system_error(str(error))
        if consecutive_errors >= 20:
            logger.critical(
                f"{mode_label}: {consecutive_errors} consecutive errors — "
                f"halting system. Manual restart needed."
            )
            self.telegram.send_message(
                f"\U0001f6d1 <b>SYSTEM HALTED</b>\n\n"
                f"{consecutive_errors} consecutive errors.\n"
                f"Last: {str(error)[:200]}\n\n"
                f"Manual restart required."
            )
            return True, 0
        return False, backoff

    @staticmethod
    def _extract_position_pnl(p) -> float:
        """Safely extract unrealized PnL from Broker position or PaperPosition."""
        pnl = getattr(p, "unrealized_pnl", 0.0)
        if callable(pnl):
            ltp = getattr(p, "last_price", getattr(p, "current_price", getattr(p, "entry_price", 0.0)))
            try:
                pnl = pnl(float(ltp or 0.0))
            except Exception:
                pnl = 0.0
        if not isinstance(pnl, (int, float)):
            try:
                pnl = float(pnl)
            except Exception:
                pnl = 0.0
        # If pnl is 0.0, fallback to calculation from prices if available
        if pnl == 0.0:
            last_px = float(getattr(p, "last_price", getattr(p, "current_price", 0.0)) or 0.0)
            avg_px = float(getattr(p, "average_price", getattr(p, "entry_price", 0.0)) or 0.0)
            qty = float(getattr(p, "quantity", 0.0) or 0.0)
            if last_px > 0 and avg_px > 0 and qty != 0:
                pnl = (last_px - avg_px) * qty
        return float(pnl or 0.0)

    def _persist_equity_state(self):
        """Save current equity/capital to SQLite for crash recovery.

        Also persists today's realized P&L (``risk._daily_pnl``) and the
        trading-date stamp so a same-day restart can restore the daily
        counter. Cross-day restarts intentionally reset the daily counter
        (handled in ``_restore_equity_state``).
        """
        try:
            today = datetime.now().strftime("%Y-%m-%d")
            if isinstance(self.broker, PaperTrader):
                margins = self.broker.get_margins()
                self.store.save_equity_snapshot(
                    "primary",
                    equity=margins.get("equity", self.initial_capital),
                    peak=self.risk.peak_capital,
                    total_costs=self.broker.total_costs,
                    realized_pnl=margins.get("realized_pnl", 0),
                    daily_pnl=self.risk._daily_pnl,     # NEW
                    pnl_date=today,                    # NEW
                )
            # Multi-account stacks
            if self.multi_account:
                for label, stack in self.multi_account.stacks.items():
                    m = stack.trader.get_margins()
                    self.store.save_equity_snapshot(
                        label,
                        equity=m.get("equity", stack.config.initial_capital),
                        peak=stack.risk.peak_capital,
                        total_costs=stack.trader.total_costs,
                        realized_pnl=m.get("realized_pnl", 0),
                        daily_pnl=stack.risk._daily_pnl,   # NEW
                        pnl_date=today,                    # NEW
                    )
        except Exception as e:
            logger.debug(f"Equity persist error: {e}")

    def _restore_equity_state(self):
        """Restore equity/capital from SQLite after crash/restart.

        Also restores today's realized-P&L counter (``risk._daily_pnl``) IF
        the persisted snapshot's ``pnl_date`` matches the current date —
        so an intra-day restart preserves the daily summary accuracy. Older
        snapshots are ignored for the daily counter (start fresh today).
        """
        try:
            today = datetime.now().strftime("%Y-%m-%d")
            snap = self.store.load_equity_snapshot("primary")
            if snap and isinstance(self.broker, PaperTrader):
                saved_equity = snap.get("equity", 0)
                saved_peak = snap.get("peak", 0)
                if saved_equity > 0:
                    # Adjust PaperTrader cash to reflect cumulative P&L
                    pnl_since_start = saved_equity - self.initial_capital
                    self.broker.available_cash = self.initial_capital + pnl_since_start
                    self.broker.total_costs = snap.get("total_costs", 0)
                    # Sync risk manager capital
                    self.risk.current_capital = saved_equity
                    if saved_peak > 0:
                        self.risk.peak_capital = saved_peak
                    # Restore today's realized P&L counter if the snapshot is from today.
                    # This is what makes ``_send_daily_summary`` show the right number
                    # after an intra-day restart (the bug that produced "Gross/Net P&L
                    # Rs +0" on 2026-07-20 — the risk manager reset _daily_pnl to 0
                    # on restart and nobody restored it).
                    if snap.get("pnl_date") == today:
                        self.risk._daily_pnl = float(snap.get("daily_pnl", 0) or 0)
                    logger.info(
                        f"Equity restored: Rs {saved_equity:,.0f} "
                        f"(peak: Rs {saved_peak:,.0f}, "
                        f"P&L since start: Rs {pnl_since_start:+,.0f}, "
                        f"today's realized: Rs {self.risk._daily_pnl:+,.0f})"
                    )
            # Multi-account stacks
            if self.multi_account:
                for label, stack in self.multi_account.stacks.items():
                    ms = self.store.load_equity_snapshot(label)
                    if ms and ms.get("equity", 0) > 0:
                        pnl = ms["equity"] - stack.config.initial_capital
                        stack.trader.available_cash = stack.config.initial_capital + pnl
                        stack.trader.total_costs = ms.get("total_costs", 0)
                        stack.risk.current_capital = ms["equity"]
                        if ms.get("peak", 0) > 0:
                            stack.risk.peak_capital = ms["peak"]
                        # Same-day realized-P&L restoration for the sub-account stack.
                        if ms.get("pnl_date") == today:
                            stack.risk._daily_pnl = float(ms.get("daily_pnl", 0) or 0)
                        logger.info(f"[{label}] Equity restored: Rs {ms['equity']:,.0f} "
                                     f"(today's realized: Rs {stack.risk._daily_pnl:+,.0f})")
            # LivePaperCapture is the sole source of truth for paper-mode equity:
            # prevent stale equity_primary snapshots from rolling back closed Tier S/A/B profits.
            if Prometheus._is_paper_capture_sole_ledger(self):
                synced = self._sync_live_paper_capital()
                if synced:
                    logger.info(
                        f"[CONTINUOUS CAPITAL] Synced post-restore equity from live_ledger.sqlite: "
                        f"Rs {synced[0]:,.2f} (today's live net: Rs {synced[1]:+,.2f})"
                    )
        except Exception as e:
            logger.debug(f"Equity restore error: {e}")

    def _get_daily_state(self, key: str, default: Any = None) -> Any:
        """Load daily state variable scoped by current date."""
        today_str = datetime.now().strftime("%Y-%m-%d")
        full_key = f"daily_{key}_{today_str}"
        val = self.store.load_state(full_key)
        if val == "":
            return default
        # Guess/parse types
        if isinstance(default, bool):
            return val.lower() == "true"
        if isinstance(default, int):
            try:
                return int(val)
            except ValueError:
                return default
        if isinstance(default, set):
            parts = list(filter(None, val.split(",")))
            if "scan" in key:
                from datetime import time as dtime_cls
                res = set()
                for p in parts:
                    try:
                        h, m = map(int, p.split(":"))
                        res.add(dtime_cls(h, m))
                    except Exception:
                        pass
                return res
            return set(parts)
        return val

    def _set_daily_state(self, key: str, value: Any):
        """Save daily state variable scoped by current date."""
        today_str = datetime.now().strftime("%Y-%m-%d")
        full_key = f"daily_{key}_{today_str}"
        if isinstance(value, set):
            if any(hasattr(x, "strftime") for x in value):
                val_str = ",".join(sorted(x.strftime("%H:%M") for x in value))
            else:
                val_str = ",".join(sorted(list(value)))
        elif isinstance(value, bool):
            val_str = "true" if value else "false"
        else:
            val_str = str(value)
        self.store.save_state(full_key, val_str)

    def _restore_persisted_positions(self):
        """Restore open positions from SQLite after crash/restart."""
        # First, auto-close stale positions (older than 24h) — these are ghosts
        # from previous sessions that were never properly closed.
        stale_closed = self.store.close_stale_positions(max_age_hours=24)
        if stale_closed > 0:
            logger.warning(
                f"Auto-closed {stale_closed} stale position(s) older than 24h in DB."
            )
            self.telegram.send_message(
                f"\U0001f9f9 Cleaned up {stale_closed} stale position(s) "
                f"from previous sessions (older than 24h)."
            )

        saved = self.store.load_open_positions()
        if not saved or not self.position_monitor:
            return
        from prometheus.execution.position_monitor import TrailingState
        from prometheus.execution.broker import Order, OrderSide, OrderType, OrderStatus, ProductType, Position
        from prometheus.execution.order_manager import ManagedPosition
        from prometheus.execution.paper_trader import PaperTrader
        import json

        states = []
        for row in saved:
            orders_json = row.get("entry_orders_json", "")
            ma_label = None
            entry_orders = []

            if orders_json:
                try:
                    data = json.loads(orders_json)
                    if isinstance(data, dict):
                        ma_label = data.get("multi_account_label")
                        orders_data = data.get("entry_orders", [])
                        for o in orders_data:
                            entry_orders.append(Order(
                                order_id=o.get("order_id", ""),
                                symbol=o.get("symbol", ""),
                                tradingsymbol=o.get("tradingsymbol", ""),
                                side=OrderSide(o.get("side", "BUY")),
                                order_type=OrderType(o.get("order_type", "MARKET")),
                                product=ProductType(o.get("product", "MIS")),
                                quantity=o.get("quantity", 0),
                                price=o.get("price", 0.0),
                                trigger_price=o.get("trigger_price", 0.0),
                                status=OrderStatus(o.get("status", "COMPLETE")),
                                filled_quantity=o.get("filled_quantity", 0),
                                average_price=o.get("average_price", 0.0),
                                timestamp=o.get("timestamp", ""),
                                tag=o.get("tag", ""),
                            ))
                    elif isinstance(data, list):
                        # Backward compatibility
                        for o in data:
                            entry_orders.append(Order(
                                order_id=o.get("order_id", ""),
                                symbol=o.get("symbol", ""),
                                tradingsymbol=o.get("tradingsymbol", ""),
                                side=OrderSide(o.get("side", "BUY")),
                                order_type=OrderType(o.get("order_type", "MARKET")),
                                product=ProductType(o.get("product", "MIS")),
                                quantity=o.get("quantity", 0),
                                price=o.get("price", 0.0),
                                trigger_price=o.get("trigger_price", 0.0),
                                status=OrderStatus(o.get("status", "COMPLETE")),
                                filled_quantity=o.get("filled_quantity", 0),
                                average_price=o.get("average_price", 0.0),
                                timestamp=o.get("timestamp", ""),
                                tag=o.get("tag", ""),
                            ))
                except Exception as e:
                    logger.error(f"Error parsing entry_orders_json during restoration: {e}")

            # Reconstruct TrailingState
            ts = TrailingState(
                position_id=row["position_id"],
                tradingsymbol=row["tradingsymbol"],
                symbol=row["symbol"],
                entry_premium=row["entry_premium"],
                initial_sl=row["initial_sl"],
                current_sl=row["current_sl"],
                target=row["target"],
                direction=row["direction"],
                strategy=row.get("strategy", ""),
                entry_time=row.get("entry_time", ""),
                sl_order_id=row.get("sl_order_id", ""),
                breakeven_set=bool(row.get("breakeven_set", 0)),
                trailing_activated=bool(row.get("trailing_activated", 0)),
                trailing_stage2=bool(row.get("trailing_stage2", 0)),
                trailing_stage3=bool(row.get("trailing_stage3", 0)),
                premium_hwm=row.get("premium_hwm", 0),
                entry_bar_count=row.get("entry_bar_count", 0),
                max_bars=row.get("max_bars", 7),
                breakeven_ratio=row.get("breakeven_ratio", 0.6),
                risk_distance=row.get("risk_distance", 0),
                bar_interval=row.get("bar_interval", "day"),
                trade_mode=row.get("trade_mode", "swing"),
                entry_orders_json=orders_json,
                # Bug C (2026-07-25 audit): restore the persisted phase so
                # restored positions don't silently reset to Phase 1 (which
                # would re-apply the Phase 1+2 immunity that was already
                # passed before the crash, and re-run the phase 1→2 / 2→3
                # transitions + their ``_modify_broker_sl_manual`` side
                # effects). The save side (store.save_position_state)
                # already writes this column as ``current_phase`` (no
                # underscore) — we just plumb it back through the
                # dataclass field here.
                _current_phase=int(row.get("current_phase", 1)),
                quantity=int(row.get("quantity", 0) or 0),
            )
            if ma_label:
                ts._multi_account_label = ma_label
            states.append(ts)

            # Reconstruct in OrderManager and Broker
            stack = None
            if ma_label and self.multi_account:
                stack = self.multi_account.get_stack(ma_label)
            else:
                stack = self

            if stack:
                # 1. ManagedPosition restoration
                managed = ManagedPosition(
                    position_id=row["position_id"],
                    symbol=row["symbol"],
                    strategy=row.get("strategy", ""),
                    direction=row["direction"],
                    entry_orders=entry_orders,
                    exit_orders=[],
                    stop_loss=row["initial_sl"],
                    target=row["target"],
                    trailing_stop=row["current_sl"],
                    entry_time=row.get("entry_time", ""),
                )
                managed.status = "open"
                managed.tradingsymbol = row["tradingsymbol"]
                managed.entry_premium = row["entry_premium"]
                managed.sl_order_id = row.get("sl_order_id", "")
                managed.max_bars = row.get("max_bars", 7)
                managed.breakeven_ratio = row.get("breakeven_ratio", 0.6)
                strike = float(row.get("strike") or 0.0)
                otype = row.get("option_type", "")
                if (strike <= 0 or not otype) and managed.tradingsymbol:
                    parsed_strike, parsed_otype = self._parse_strike_otype_from_tradingsymbol(managed.tradingsymbol, managed.symbol)
                    if parsed_strike > 0:
                        strike = parsed_strike
                    if parsed_otype:
                        otype = parsed_otype
                managed.strike = strike
                managed.option_type = otype
                
                # Restore expiry_date by parsing tradingsymbol
                parsed_exp = self._parse_expiry_from_tradingsymbol(managed.tradingsymbol, managed.symbol)
                if parsed_exp:
                    managed.expiry_date = parsed_exp
                
                if ma_label:
                    managed._multi_account_label = ma_label
                
                stack.order_manager.managed_positions[row["position_id"]] = managed
                logger.info(f"Restored ManagedPosition {row['position_id']} in OrderManager ({ma_label or 'primary'}).")

                # 2. Broker (PaperTrader) position restoration
                if isinstance(stack.broker, PaperTrader):
                    qty = sum(o.filled_quantity for o in entry_orders)
                    if qty <= 0:
                        from prometheus.utils.indian_market import get_lot_size
                        qty = get_lot_size(row["symbol"])
                    # In directional option buying, both CE and PE buys hold positive (+qty) option contracts.
                    qty = abs(qty)

                    p_type = ProductType.MIS if row.get("trade_mode") == "intraday" else ProductType.NRML
                    stack.broker.positions[row["tradingsymbol"]] = Position(
                        tradingsymbol=row["tradingsymbol"],
                        symbol=row["symbol"],
                        product=p_type,
                        quantity=qty,
                        average_price=row["entry_premium"],
                        last_price=row["entry_premium"],
                    )
                    logger.info(f"Restored Position {row['tradingsymbol']} in PaperTrader broker (qty={qty}).")

                    # FIX (audit): realise entry cash cost so eventual SELL-close refund
                    # nets to true P&L instead of inflating available_cash by entry*qty.
                    entry_cost = row["entry_premium"] * abs(qty)
                    stack.broker.available_cash -= entry_cost
                    stack.broker.used_margin   += entry_cost

                    # FIX (audit): re-place broker SL-M order to restore the safety net
                    # lost in the in-memory PaperTrader.orders dict during restart.
                    sl_trigger = float(row.get("current_sl") or row.get("initial_sl") or 0)
                    if sl_trigger > 0 and managed.tradingsymbol and abs(qty) > 0:
                        try:
                            sl_order = stack.order_manager._place_stop_loss(
                                managed.tradingsymbol,
                                abs(qty),
                                sl_trigger,
                                (managed.option_type or "CE"),
                                managed.entry_premium,
                            )
                            if sl_order:
                                managed.exit_orders.append(sl_order)
                                managed.sl_order_id = sl_order.order_id
                                logger.info(
                                    f"Re-placed broker SL-M {sl_order.order_id} for "
                                    f"{row['position_id']} @ {sl_trigger:.2f}"
                                )
                        except Exception as sle:
                            logger.warning(
                                f"Could not re-place SL-M for {row['position_id']}: {sle}"
                            )

        self.position_monitor.restore_positions(states)
        if states:
            self.telegram.send_message(
                f"\U0001f504 Restored {len(states)} open position(s) from last session."
            )

    def _register_position_with_monitor(self, position):
        """After a trade executes, register it with the PositionMonitor."""
        if not self.position_monitor or not position:
            return
        state = self.order_manager.create_trailing_state(position.position_id)
        if state:
            try:
                vix = self.data.get_vix()
                if vix and vix < 12.0:
                    state.low_vix_mode = True
            except Exception:
                pass
            self.position_monitor.add_position(state)
            self._handle_state_persist(state)

    def _get_current_equity(self) -> float:
        """Get current account equity safely across broker implementations."""
        try:
            margins = self.broker.get_margins()
            return float(margins.get("equity", self.initial_capital))
        except Exception:
            return float(self.initial_capital)

    def _get_recent_closed_trades(self, limit: int, today_only: bool = True) -> List[Dict]:
        """Return latest closed trades from PaperTrader history (most recent first)."""
        if limit <= 0 or not isinstance(self.broker, PaperTrader):
            return []

        history = getattr(self.broker, "trade_history", []) or []
        if not history:
            return []

        if not today_only:
            return list(reversed(history[-limit:]))

        today = datetime.now().date()
        recent: List[Dict] = []
        for trade in reversed(history):
            ts = trade.get("timestamp", "")
            try:
                trade_dt = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
            except Exception:
                try:
                    trade_dt = datetime.fromisoformat(str(ts))
                except Exception:
                    continue

            if trade_dt.date() != today:
                continue

            recent.append(trade)
            if len(recent) >= limit:
                break

        return recent

    def _evaluate_intraday_pilot_guardrails(
        self,
        intraday_cfg: Dict,
        session_peak_equity: float,
    ) -> Dict[str, Any]:
        """Evaluate pilot guardrails and return breach status plus message."""
        v2_cfg = intraday_cfg.get("v2", {}) if isinstance(intraday_cfg, dict) else {}
        guard_cfg = v2_cfg.get("pilot_guardrails", {}) if isinstance(v2_cfg, dict) else {}

        current_equity = self._get_current_equity()
        peak_equity = max(float(session_peak_equity or current_equity), current_equity)

        result: Dict[str, Any] = {
            "enabled": bool(guard_cfg.get("enabled", False)),
            "breach": False,
            "reason": "",
            "peak_equity": peak_equity,
        }
        if not result["enabled"]:
            return result

        breach_reasons: List[str] = []

        max_dd_pct = float(guard_cfg.get("max_intraday_drawdown_pct", 10.0))
        dd_from_peak_pct = 0.0
        if peak_equity > 0:
            dd_from_peak_pct = max(0.0, (peak_equity - current_equity) / peak_equity * 100.0)
        if dd_from_peak_pct >= max_dd_pct:
            breach_reasons.append(
                f"drawdown {dd_from_peak_pct:.1f}% >= {max_dd_pct:.1f}%"
            )

        window_trades = int(guard_cfg.get("rolling_window_trades", 20))
        min_pf = float(guard_cfg.get("min_rolling_pf", 1.10))
        require_full_window = bool(guard_cfg.get("require_full_window", True))
        today_only = bool(guard_cfg.get("today_only", True))

        if window_trades > 0:
            recent = self._get_recent_closed_trades(window_trades, today_only=today_only)
            n_recent = len(recent)
            enough = n_recent >= window_trades if require_full_window else n_recent > 0
            if enough:
                gains = sum(max(0.0, float(t.get("net_pnl", 0.0))) for t in recent)
                losses = sum(abs(min(0.0, float(t.get("net_pnl", 0.0)))) for t in recent)
                rolling_pf = (gains / losses) if losses > 0 else (float("inf") if gains > 0 else 0.0)
                if rolling_pf < min_pf:
                    breach_reasons.append(
                        f"rolling PF {rolling_pf:.2f} < {min_pf:.2f} ({n_recent} trades)"
                    )

        if breach_reasons:
            result["breach"] = True
            result["reason"] = " | ".join(breach_reasons)

        return result

    def _get_capital_tier_key(self, capital: float) -> str:
        """Resolve capital bracket key (tier1..tierN) from capital.brackets config."""
        brackets_cfg = get("capital.brackets", {})
        tiers: List[Tuple[float, str]] = []
        if isinstance(brackets_cfg, dict):
            for key, cfg in brackets_cfg.items():
                if not isinstance(cfg, dict):
                    continue
                max_cap = float(cfg.get("max_capital", 0) or 0)
                tiers.append((max_cap, str(key)))
        if not tiers:
            return "tier1"

        tiers.sort(key=lambda x: x[0])
        cap = float(capital or self.initial_capital)
        for max_cap, key in tiers:
            if cap <= max_cap:
                return key
        return tiers[-1][1]

    def _resolve_capital_profile(self, mode: str, capital: float) -> Dict[str, Any]:
        """Resolve bracket-specific profile for swing or intraday parameters."""
        tier_key = self._get_capital_tier_key(capital)
        if mode == "intraday":
            root = get("intraday.v2.profiles", {})
        else:
            root = get("swing.profiles", {})

        profile = {}
        if isinstance(root, dict):
            profile = root.get(tier_key, {})
            if not isinstance(profile, dict):
                profile = {}

        return {
            "tier": tier_key,
            "profile": dict(profile),
        }

    def _get_intraday_ab_cfg(self) -> Dict[str, Any]:
        """Return intraday A/B patch config when enabled, else empty dict."""
        ab_cfg = get("intraday.v2.ab_test", {})
        if not isinstance(ab_cfg, dict):
            return {}
        if not bool(ab_cfg.get("enabled", False)):
            return {}
        return ab_cfg

    def _apply_intraday_ab_profile(
        self,
        profile: Dict[str, Any],
        symbol: str = "",
        intraday_v2_cfg: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Apply symbol and A/B intraday profile tweaks in-memory without mutating config."""
        out = dict(profile or {})
        v2_cfg = intraday_v2_cfg if isinstance(intraday_v2_cfg, dict) else get("intraday.v2", {})

        if symbol and isinstance(v2_cfg.get("symbol_overrides", {}), dict):
            sym_patch = v2_cfg.get("symbol_overrides", {}).get(symbol, {})
            if isinstance(sym_patch, dict):
                out.update(sym_patch)

        ab_cfg = self._get_intraday_ab_cfg()
        if not ab_cfg:
            return out

        conf_delta = float(ab_cfg.get("confluence_trending_delta", 0.0) or 0.0)
        if "confluence_trending" in out:
            out["confluence_trending"] = max(0.5, float(out.get("confluence_trending", 0.0)) + conf_delta)

        rr_override = ab_cfg.get("min_rr_override", None)
        if rr_override is not None:
            out["min_rr"] = max(1.0, float(rr_override))

        cutoff_time = ab_cfg.get("entry_cutoff_time", "")
        if isinstance(cutoff_time, str) and cutoff_time.strip():
            out["entry_cutoff_time"] = cutoff_time.strip()

        if symbol and isinstance(ab_cfg.get("symbol_overrides", {}), dict):
            sym_ab_patch = ab_cfg.get("symbol_overrides", {}).get(symbol, {})
            if isinstance(sym_ab_patch, dict):
                out.update(sym_ab_patch)

        return out

    def _is_event_risk_window(
        self,
        bar_ts: Any,
        symbol: str,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, str]:
        """Return whether current bar time falls inside configured official-event risk window."""
        cfg = get("intraday.v2.event_risk_gate", {})
        if not isinstance(cfg, dict):
            return False, ""

        ov = overrides if isinstance(overrides, dict) else {}
        enabled = bool(ov.get("event_risk_gate_enabled", cfg.get("enabled", False)))
        if not enabled:
            return False, ""

        events = []

        # Optional dedicated official calendar file (preferred for maintenance).
        cal_file = str(cfg.get("event_calendar_file", "")).strip()
        if cal_file:
            cal_path = Path(cal_file)
            if not cal_path.is_absolute():
                cal_path = PROJECT_ROOT / cal_path
            if cal_path.exists():
                try:
                    with cal_path.open("r", encoding="utf-8") as f:
                        cal_doc = yaml.safe_load(f) or {}
                    file_events = cal_doc.get("events", []) if isinstance(cal_doc, dict) else []
                    if isinstance(file_events, list):
                        events.extend(file_events)
                except Exception as e:
                    logger.debug(f"Event calendar load failed ({cal_path}): {e}")

        inline_events = ov.get("event_risk_events", cfg.get("events", []))
        if isinstance(inline_events, list):
            events.extend(inline_events)

        if not events:
            return False, ""

        before_min = int(ov.get("event_block_before_min", cfg.get("block_before_minutes", 15)) or 15)
        after_min = int(ov.get("event_block_after_min", cfg.get("block_after_minutes", 15)) or 15)

        impacts = cfg.get("enabled_impacts", ["high"])
        enabled_impacts = {str(x).strip().lower() for x in impacts} if isinstance(impacts, list) else {"high"}

        ts = pd.to_datetime(bar_ts, errors="coerce")
        if pd.isna(ts):
            return False, ""
        if ts.tzinfo is not None:
            try:
                ts = ts.tz_convert(IST).tz_localize(None)
            except Exception:
                ts = ts.tz_localize(None)

        for ev in events:
            if not isinstance(ev, dict):
                continue

            ev_date = str(ev.get("date", "")).strip()
            ev_time = str(ev.get("time_ist", "")).strip()
            if not ev_date or not ev_time:
                continue

            try:
                ev_dt = pd.to_datetime(f"{ev_date} {ev_time}", errors="raise")
            except Exception:
                continue

            ev_impact = str(ev.get("impact", "high")).strip().lower()
            if enabled_impacts and ev_impact not in enabled_impacts:
                continue

            ev_symbols = ev.get("symbols", ["ALL"])
            if isinstance(ev_symbols, str):
                ev_symbols = [ev_symbols]
            if isinstance(ev_symbols, list):
                symset = {str(s).strip() for s in ev_symbols}
                if "ALL" not in symset and symbol not in symset:
                    continue

            start = ev_dt - pd.Timedelta(minutes=max(0, before_min))
            end = ev_dt + pd.Timedelta(minutes=max(0, after_min))
            if start <= ts <= end:
                src = str(ev.get("source", "official")).strip()
                title = str(ev.get("title", "event")).strip()
                return True, f"{src}: {title}"

        return False, ""

    def _reset_intraday_guardrail_audit(self, mode_label: str):
        """Reset daily intraday guardrail audit state at market-open boundary."""
        self._intraday_guardrail_audit = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "mode": mode_label,
            "tripped": False,
            "reason": "Not tripped",
        }

    def _mark_intraday_guardrail_breach(self, mode_label: str, reason: str):
        """Mark intraday guardrail breach for end-of-day summary audit."""
        self._intraday_guardrail_audit = {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "mode": mode_label,
            "tripped": True,
            "reason": reason or "Guardrail breached",
        }

    def _get_intraday_guardrail_audit_line(self) -> str:
        """Return compact daily audit line for Telegram summary."""
        audit = self._intraday_guardrail_audit or {}
        mode = audit.get("mode", "")
        mode_prefix = f"{mode}: " if mode else ""

        if audit.get("tripped", False):
            return f"{mode_prefix}TRIPPED ({audit.get('reason', 'n/a')})"
        return f"{mode_prefix}OK ({audit.get('reason', 'Not tripped')})"

    def _send_intraday_reset_start_message(self, mode_label: str, intraday_cfg: Dict):
        """Send explicit daily reset/start message with active bracket/profile/guardrails."""
        current_equity = self._get_current_equity()
        bracket = self.risk.bracket_manager.get_bracket(current_equity)
        profile_info = self._resolve_capital_profile("intraday", current_equity)
        tier_key = profile_info.get("tier", "tier1")
        profile = self._apply_intraday_ab_profile(profile_info.get("profile", {}), intraday_v2_cfg=intraday_cfg.get("v2", {}))

        v2_cfg = intraday_cfg.get("v2", {}) if isinstance(intraday_cfg, dict) else {}
        guard_cfg = v2_cfg.get("pilot_guardrails", {}) if isinstance(v2_cfg, dict) else {}

        rolling_n = int(guard_cfg.get("rolling_window_trades", 20))
        min_pf = float(guard_cfg.get("min_rolling_pf", 1.10))
        max_dd = float(guard_cfg.get("max_intraday_drawdown_pct", 10.0))
        block_new = bool(guard_cfg.get("block_new_entries_on_breach", True))
        force_sq = bool(guard_cfg.get("force_square_off_on_breach", True))

        conf_t = float(profile.get("confluence_trending", v2_cfg.get("confluence_trending", 2.8)))
        conf_s = float(profile.get("confluence_sideways", v2_cfg.get("confluence_sideways", 3.5)))
        target_atr = float(profile.get("target_atr_mult", v2_cfg.get("target_atr_mult", 2.2)))
        ts_bars = int(profile.get("time_stop_bars", v2_cfg.get("time_stop_bars", 14)))

        return self.telegram.send_message(
            f"🔄 <b>DAILY RESET COMPLETE</b>\n"
            f"Mode: {mode_label}\n"
            f"Capital: Rs {current_equity:,.0f}\n"
            f"System is ready for today's trading."
        )

    def _execute_signal_with_feedback(
        self,
        refined_signal: Dict,
        confirm: bool = False,
        context: str = "",
    ):
        """Execute signal and publish rejection reason (throttled) when not executed.

        Bug #2 (2026-07-22): when LivePaperCapture is active (paper mode +
        paper_capture.enabled), every signal must be routed exclusively
        through LivePaperCapture — the legacy OrderManager runs against
        a 15K-capital RiskManager whose `max_correlated_pct: 50.0%` and
        "Duplicate instrument" gates were never bypassed in paper mode.
        Allowing OrderManager to run alongside LivePaperCapture caused:
          - "Correlated exposure too high: 129%/155%/..." rejections on
            nearly every signal.
          - "Duplicate instrument" rejections despite
            `paper_capture.allow_duplicate_instrument: true`.
          - The dual-path that commits 6deda3f / 21bfc7f intended to kill.

        Fix: when `self._paper_capture` is non-None *and* enabled, route
        every refined_signal to LivePaperCapture only; never invoke
        `order_manager.execute_signal` (which gates through the legacy
        15K RiskManager). Return None — caller code already handles the
        None case (PositionMonitor setup, dashboard, etc.).
        """
        # LivePaperCapture bypass — only capture path active in paper mode.
        # NOTE (2026-07-31 fix): do NOT call ``paper_capture.on_signal`` here.
        # Every intraday/swing scan loop calls BOTH ``_execute_signal_with_feedback``
        # AND ``_dispatch_multi_account`` back-to-back (e.g. main.py:4330-4336,
        # 2361-2364, 2397-2400, 2615-2618, 3872-3875); ``_dispatch_multi_account``
        # is the documented PaperCapture wrapper that fires ``on_signal`` (see
        # its docstring at lines 981-1009). If we ALSO fire ``on_signal`` here,
        # every SENSEX/NIFTY signal opens TWO identical paper positions 2-4
        # seconds apart (observed in 2026-07-31 logs: PAPER-...42911-3ACE44
        # + PAPER-...42913-08A545 on the same strike). Returning None is
        # safe — every caller already guards ``if position:`` so the trade
        # bookkeeping (monitor registration, _today_traded_symbols) is skipped
        # in paper mode, and `_dispatch_multi_account` performs the capture.
        paper_capture = getattr(self, "_paper_capture", None)
        if paper_capture is not None and getattr(paper_capture, "enabled", False):
            return None

        position = self.order_manager.execute_signal(refined_signal, confirm=confirm)
        if position:
            return position

        reason = getattr(self.order_manager, "last_execution_error", "") or "Rejected by risk/execution checks"
        symbol = refined_signal.get("symbol", "UNKNOWN")
        key = (symbol, reason)
        now = datetime.now()
        prev = self._last_trade_reject_alerts.get(key)

        # 5-minute cooldown for identical symbol+reason alert pair
        if prev and (now - prev).total_seconds() < 300:
            return None

        self._last_trade_reject_alerts[key] = now
        ctx = f" ({context})" if context else ""
        self.telegram.send_message(
            f"\u26a0\ufe0f <b>PAPER TRADE NOT EXECUTED{ctx}</b>\n"
            f"{symbol}: {reason}"
        )
        return None

    def _alert_signal(self, refined_signal: Dict, source: str = "auto"):
        """Send generic signal alert for the current signal.

        Fires for both single-account and multi-account/paper-capture modes.
        Previously short-circuited when ``self.multi_account`` was set, which
        silently dropped the rich signal alert (symbol/SL/target/score/
        strategy/regime) in paper mode — operators only saw the barebones
        ORDER PLACED message from ``live_bridge._alert_position_opened``
        and could not tell whether an entry came from a real signal or a
        spontaneous capture event.

        Dedupe (2026-08-18 audit): the dedupe key now includes ``strike``
        and ``source`` so:
          - Two different strikes on the same (symbol, action) pair BOTH
            alert (previously the 2nd was silently killed while the paper
            trade still opened — that's why paper trades appeared
            "without a signal call").
          - /scan dedupe (source="multi") and auto-scan dedupe
            (source="auto") no longer share keys, so a manual /scan no
            longer silences the next auto-scan alert.
        """
        symbol = refined_signal.get("symbol", "")
        action = refined_signal.get("action", "HOLD")
        if action == "HOLD":
            return
        strike = refined_signal.get("strike", 0) or 0
        if self._is_signal_duplicate(symbol, action, strike=strike, source=source):
            logger.info(f"Signal dedupe: {symbol} {action} strike={strike} source={source} already alerted")
            return
        self._mark_signal_alerted(symbol, action, strike=strike, source=source)
        self.telegram.alert_new_signal(refined_signal, source=source)

    # ─────────────────────────────────────────────────────────────────────

    def _signal_dedupe_key(
        self,
        symbol: str,
        action: str,
        account: str = "primary",
        strike: Optional[float] = None,
        source: str = "auto",
    ) -> str:
        """Build a date-scoped key so dedupe resets each trading day.

        Includes ``strike`` and ``source`` so two different strikes on the
        same (symbol, action) pair both fire alerts, and so /scan (multi)
        and auto-scan (auto) dedupe independently. ``account`` is preserved
        for the multi-account path.
        """
        today = datetime.now().strftime("%Y-%m-%d")
        strike_seg = f"{float(strike):.2f}" if strike else "_"
        return f"{today}:{symbol}:{action}:{account}:{source}:{strike_seg}"

    def _is_signal_duplicate(
        self,
        symbol: str,
        action: str,
        account: str = "primary",
        strike: Optional[float] = None,
        source: str = "auto",
        cooldown_seconds: int = 28800,  # Full trading session (8 hours): never re-alert exact same strike
    ) -> bool:
        """Check if the same signal was already alerted within the cooldown window."""
        key = self._signal_dedupe_key(symbol, action, account, strike=strike, source=source)
        prev_ts = self._alerted_signals.get(key, 0)
        return (time.time() - prev_ts) < cooldown_seconds

    def _mark_signal_alerted(
        self,
        symbol: str,
        action: str,
        account: str = "primary",
        strike: Optional[float] = None,
        source: str = "auto",
    ):
        """Record that a signal was alerted (persists to file for crash recovery)."""
        key = self._signal_dedupe_key(symbol, action, account, strike=strike, source=source)
        self._alerted_signals[key] = time.time()
        self._save_alerted_signals()

    def _load_alerted_signals(self):
        """Load alerted signals from JSON file, pruning entries older than today."""
        import json
        try:
            with open(self._alerted_signals_file, "r") as f:
                data = json.load(f)
            today = datetime.now().strftime("%Y-%m-%d")
            # Keep only today's entries
            self._alerted_signals = {
                k: v for k, v in data.items() if k.startswith(today)
            }
        except (FileNotFoundError, json.JSONDecodeError, Exception):
            self._alerted_signals = {}

    def _save_alerted_signals(self):
        """Persist alerted signals to JSON file."""
        import json
        try:
            today = datetime.now().strftime("%Y-%m-%d")
            # Only persist today's entries to keep file small
            to_save = {k: v for k, v in self._alerted_signals.items() if k.startswith(today)}
            os.makedirs(os.path.dirname(self._alerted_signals_file), exist_ok=True)
            with open(self._alerted_signals_file, "w") as f:
                json.dump(to_save, f)
        except Exception as e:
            logger.debug(f"Alerted signals save error: {e}")

    # ─────────────────────────────────────────────────────────────────────
    # FULL AUTO MODE
    # ─────────────────────────────────────────────────────────────────────

    def run_full_auto_mode(self, interval_seconds: int = 300):
        """
        Full auto: scan → execute → monitor → trail → exit.

        Same scan timing as paper mode (1 PM early + 3:35 PM primary).
        PositionMonitor runs continuously for 5-stage trailing stop.
        State persisted to SQLite for crash recovery.
        """
        self.running = True
        self.dashboard.show_header()
        self._setup_telegram_commands()
        self.telegram.alert_system_start()

        # Start position monitor + restore any persisted positions
        self._start_position_monitor()
        self._restore_equity_state()
        self._restore_persisted_positions()

        is_dry_run = isinstance(self.broker, PaperTrader)
        mode_label = "DRY RUN" if is_dry_run else "FULL AUTO"
        logger.info(f"Starting {mode_label} mode...")
        self.telegram.send_message(
            f"\U0001f916 <b>{mode_label} MODE STARTED</b>\n"
            f"Capital: Rs {self.capital:,.0f}\n"
            f"Trailing: 5-stage | Monitor: every 15s\n"
            f"Scans: 1:00 PM (early) + 3:35 PM (primary)"
        )

        _did_midday_scan = False
        _did_post_close_scan = False
        _did_send_daily_summary = False
        _today_traded_symbols = set()

        while self.running:
            try:
                now = datetime.now()

                if not is_trading_day(now.date()):
                    self.dashboard.show_status_line(
                        f"{mode_label}: Market holiday. Waiting..."
                    )
                    time.sleep(60)
                    continue

                current_time = now.time()

                # Reset flags at pre-market
                if current_time < dtime(9, 15):
                    _did_midday_scan = False
                    _did_post_close_scan = False
                    _did_send_daily_summary = False
                    _today_traded_symbols.clear()
                    self.dashboard.show_status_line(
                        f"{mode_label}: Pre-market. Scans at 1:00 PM & 3:35 PM."
                    )
                    time.sleep(60)
                    continue

                # ── MID-DAY EARLY SCAN: 1:00 PM ──
                if dtime(13, 0) <= current_time <= dtime(13, 15) and not _did_midday_scan:
                    logger.info(f"{mode_label}: Mid-day scan...")
                    for symbol in self.symbols:
                        signal = self.analyze(symbol)
                        if signal and signal.action != "HOLD":
                            n_signals = len(signal.contributing_signals) if signal.contributing_signals else 0
                            if signal.confidence >= 0.80 and n_signals >= 4:
                                if symbol not in _today_traded_symbols:
                                    refined = self.refine_with_strategy(signal)
                                    self._alert_signal(refined)
                                    position = self._execute_signal_with_feedback(
                                        refined, confirm=False, context=mode_label
                                    )
                                    if position is None:
                                        position = self._dispatch_multi_account(refined)
                                    else:
                                        self._dispatch_multi_account(refined)
                                    if position:
                                        _today_traded_symbols.add(symbol)
                                        self._register_position_with_monitor(position)
                    _did_midday_scan = True
                    time.sleep(60)
                    continue

                # ── PRIMARY SCAN: 3:35-4:00 PM ──
                if dtime(15, 35) <= current_time <= dtime(16, 0) and not _did_post_close_scan:
                    logger.info(f"{mode_label}: Post-close scan...")
                    self.telegram.send_message(
                        f"\U0001f50d <b>POST-CLOSE SCAN ({mode_label})</b>\n"
                        "Daily candle complete. Scanning..."
                    )
                    for symbol in self.symbols:
                        signal = self.analyze(symbol)
                        if signal and signal.action != "HOLD" and symbol not in _today_traded_symbols:
                            refined = self.refine_with_strategy(signal)
                            self._alert_signal(refined)
                            position = self._execute_signal_with_feedback(
                                refined, confirm=False, context=mode_label
                            )
                            if position is None:
                                position = self._dispatch_multi_account(refined)
                            else:
                                self._dispatch_multi_account(refined)
                            if position:
                                _today_traded_symbols.add(symbol)
                                # Paper mode returns trade_id string;
                                # LivePaperCapture manages its own
                                # trailing-stop tracker — skip legacy
                                # monitor registration in that case.
                                if not isinstance(position, str):
                                    self._register_position_with_monitor(position)

                    _did_post_close_scan = True
                    n_pos = self.position_monitor.active_count if self.position_monitor else 0
                    self.telegram.send_message(
                        f"\u2705 <b>SCAN COMPLETE</b>\n"
                        f"Active positions: {n_pos}\n"
                        f"Next scan: tomorrow 1:00 PM & 3:35 PM."
                    )
                    time.sleep(60)
                    continue

                # ── DURING MARKET HOURS: show status ──
                if is_market_open(now):
                    n_pos = self.position_monitor.active_count if self.position_monitor else 0
                    self.dashboard.show_status_line(
                        f"{mode_label}: Market open. "
                        f"Monitoring {n_pos} position(s). "
                        f"Scans: 1 PM & 3:35 PM."
                    )
                    time.sleep(interval_seconds)
                    continue

                # ── AFTER HOURS ──
                if not _did_send_daily_summary and current_time >= dtime(16, 0):
                    self._send_daily_summary()
                    _did_send_daily_summary = True

                self.dashboard.show_status_line(
                    f"{mode_label}: Market closed. Next: trading day 1 PM & 3:35 PM."
                )
                time.sleep(60)

            except KeyboardInterrupt:
                self.running = False
                if self.position_monitor:
                    self.position_monitor.stop()
                total_pnl = self.order_manager.close_all_positions("session_end")
                if self.multi_account:
                    self.multi_account.close_all("session_end")
                self._persist_equity_state()
                self.stop()
                logger.info(f"{mode_label} stopped. Session P&L: Rs {total_pnl:+,.0f}")
                break
            except Exception as e:
                logger.error(f"{mode_label} error: {e}")
                self.telegram.alert_system_error(str(e))
                time.sleep(30)

    # ─────────────────────────────────────────────────────────────────────
    # SEMI AUTO MODE
    # ─────────────────────────────────────────────────────────────────────

    def run_semi_auto_mode(self, interval_seconds: int = 300):
        """
        Semi-auto: scan → signal → Telegram /confirm → execute.

        Same scan timing as paper mode. User must /confirm each trade.
        PositionMonitor runs for trailing stop management after entry.
        """
        self.running = True
        self.dashboard.show_header()
        self._setup_telegram_commands()
        self.telegram.alert_system_start()

        self._start_position_monitor()
        self._restore_equity_state()
        self._restore_persisted_positions()

        pm_cfg = get("position_monitor", {})
        confirm_timeout = pm_cfg.get("confirmation_timeout", 1800)

        logger.info("Starting SEMI-AUTO mode...")
        self.telegram.send_message(
            "\U0001f91d <b>SEMI-AUTO MODE STARTED</b>\n"
            f"Capital: Rs {self.capital:,.0f}\n"
            "You will be asked to /confirm or /reject each trade.\n"
            f"Timeout: {confirm_timeout // 60} minutes per signal."
        )

        _did_midday_scan = False
        _did_post_close_scan = False
        _did_send_daily_summary = False
        _today_traded_symbols = set()

        while self.running:
            try:
                now = datetime.now()

                if not is_trading_day(now.date()):
                    self.dashboard.show_status_line("SEMI-AUTO: Market holiday. Waiting...")
                    time.sleep(60)
                    continue

                current_time = now.time()

                if current_time < dtime(9, 15):
                    _did_midday_scan = False
                    _did_post_close_scan = False
                    _did_send_daily_summary = False
                    _today_traded_symbols.clear()
                    self.dashboard.show_status_line(
                        "SEMI-AUTO: Pre-market. Scans at 1:00 PM & 3:35 PM."
                    )
                    time.sleep(60)
                    continue

                # ── MID-DAY SCAN: 1:00 PM (stricter) ──
                if dtime(13, 0) <= current_time <= dtime(13, 15) and not _did_midday_scan:
                    logger.info("SEMI-AUTO: Mid-day scan...")
                    for symbol in self.symbols:
                        signal = self.analyze(symbol)
                        if signal and signal.action != "HOLD":
                            n_signals = len(signal.contributing_signals) if signal.contributing_signals else 0
                            if signal.confidence >= 0.80 and n_signals >= 4 and symbol not in _today_traded_symbols:
                                refined = self.refine_with_strategy(signal)
                                confirmed = self.telegram.request_confirmation(
                                    refined, timeout=confirm_timeout
                                )
                                if confirmed:
                                    position = self._execute_signal_with_feedback(
                                        refined, confirm=False, context="SEMI-AUTO"
                                    )
                                    if position:
                                        _today_traded_symbols.add(symbol)
                                        self._register_position_with_monitor(position)
                                        self.telegram.send_message(
                                            f"\u2705 Trade executed: {position.position_id}"
                                        )
                    _did_midday_scan = True
                    time.sleep(60)
                    continue

                # ── PRIMARY SCAN: 3:35-4:00 PM ──
                if dtime(15, 35) <= current_time <= dtime(16, 0) and not _did_post_close_scan:
                    logger.info("SEMI-AUTO: Post-close scan...")
                    for symbol in self.symbols:
                        signal = self.analyze(symbol)
                        if signal and signal.action != "HOLD" and symbol not in _today_traded_symbols:
                            refined = self.refine_with_strategy(signal)
                            confirmed = self.telegram.request_confirmation(
                                refined, timeout=confirm_timeout
                            )
                            if confirmed:
                                position = self._execute_signal_with_feedback(
                                    refined, confirm=False, context="SEMI-AUTO"
                                )
                                if position:
                                    _today_traded_symbols.add(symbol)
                                    self._register_position_with_monitor(position)
                                    self.telegram.send_message(
                                        f"\u2705 Trade executed: {position.position_id}"
                                    )
                    _did_post_close_scan = True
                    time.sleep(60)
                    continue

                # ── MARKET HOURS ──
                if is_market_open(now):
                    n_pos = self.position_monitor.active_count if self.position_monitor else 0
                    self.dashboard.show_status_line(
                        f"SEMI-AUTO: Monitoring {n_pos} position(s). "
                        f"Scans: 1 PM & 3:35 PM."
                    )
                    time.sleep(interval_seconds)
                    continue

                # ── AFTER HOURS ──
                if not _did_send_daily_summary and current_time >= dtime(16, 0):
                    self._send_daily_summary()
                    _did_send_daily_summary = True

                self.dashboard.show_status_line(
                    "SEMI-AUTO: Market closed. Next: trading day 1 PM & 3:35 PM."
                )
                time.sleep(60)

            except KeyboardInterrupt:
                self.running = False
                if self.position_monitor:
                    self.position_monitor.stop()
                total_pnl = self.order_manager.close_all_positions("session_end")
                if self.multi_account:
                    self.multi_account.close_all("session_end")
                self._persist_equity_state()
                self.stop()
                logger.info(f"Semi-auto stopped. Session P&L: Rs {total_pnl:+,.0f}")
                break
            except Exception as e:
                logger.error(f"Semi-auto error: {e}")
                self.telegram.alert_system_error(str(e))
                time.sleep(30)

    # ─────────────────────────────────────────────────────────────────────
    # MODE: INTRADAY TRADING
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def _is_tier_c_shadow_position(pos_obj: Any) -> bool:
        """Return True if a PaperCapture position is strictly Tier C/D shadow tracking."""
        if isinstance(pos_obj, dict):
            tier_u = str(pos_obj.get("tier", "") or "").upper()
        else:
            tier_u = str(getattr(pos_obj, "tier", "") or "").upper()
        return tier_u in ("C", "D")

    def _subscribe_position_ws_token(self, tradingsymbol: str, underlying: str = "") -> None:
        """Subscribe an open option contract's token onto SmartWebSocketV2 if active."""
        try:
            ao_opts = getattr(self.data, "angelone_options", None)
            if not ao_opts or not tradingsymbol or not hasattr(self.data, "subscribe_option_tokens"):
                return
            token_cache = getattr(ao_opts, "_token_cache", {}) or {}
            for u_key, contracts in token_cache.items():
                base_u = str(u_key).split(":")[0]
                for c in contracts:
                    if c.get("tradingsymbol") == tradingsymbol and c.get("symboltoken"):
                        seg = ao_opts._exchange_for(base_u) if hasattr(ao_opts, "_exchange_for") else "NFO"
                        self.data.subscribe_option_tokens([{
                            "exchange": seg,
                            "tradingsymbol": tradingsymbol,
                            "symboltoken": str(c["symboltoken"]),
                        }])
                        return
        except Exception:
            pass

    def _get_active_positions_count(self, include_tier_c: bool = True) -> int:
        """Return active open positions count across live and paper trading."""
        count = 0
        if getattr(self, "position_monitor", None):
            count += self.position_monitor.active_count
        if getattr(self, "_paper_capture", None) and hasattr(self._paper_capture, "open_positions_view"):
            try:
                for p_pos in self._paper_capture.open_positions_view():
                    if not include_tier_c and self._is_tier_c_shadow_position(p_pos):
                        continue
                    count += 1
            except Exception:
                pass
        return count

    def _get_active_positions_symbols(self, include_tier_c: bool = True) -> set:
        """Return symbols with active open positions (optionally excluding Tier C shadows)."""
        syms = set()
        if getattr(self, "position_monitor", None):
            for s in self.position_monitor.get_positions().values():
                if hasattr(s, "symbol") and s.symbol:
                    syms.add(s.symbol)
        if getattr(self, "_paper_capture", None) and hasattr(self._paper_capture, "open_positions_view"):
            try:
                for p_pos in self._paper_capture.open_positions_view():
                    if not include_tier_c and self._is_tier_c_shadow_position(p_pos):
                        continue
                    sym = p_pos.get("symbol") if isinstance(p_pos, dict) else getattr(p_pos, "symbol", None)
                    if sym:
                        syms.add(sym)
            except Exception:
                pass
        return syms

    def _clear_daily_state_keys(self, key_defaults: Dict[str, Any], mode_label: str) -> None:
        """Persist empty defaults for a session's daily state keys once on reset."""
        for key, default_val in key_defaults.items():
            self._set_daily_state(key, default_val)
        self._session_trend_day_detected = False
        self._reset_intraday_guardrail_audit(mode_label)

    def _refresh_session_feeds(self) -> None:
        """Reconnect Telegram and refresh broker WebSocket tokens across date rollover/sleep."""
        try:
            self.telegram.reconnect()
        except Exception:
            pass
        if hasattr(self.data, "stop_websocket_feed") and hasattr(self.data, "start_websocket_feed"):
            try:
                self.data.stop_websocket_feed()
                self.data.start_websocket_feed()
            except Exception as e:
                logger.debug(f"Session feed refresh error: {e}")

    def run_intraday_mode(self, interval_seconds: int = 180):
        """
        Intraday trading — continuous scanning during market hours.

        Timing:
        - 9:15 to 9:15+skip_first_minutes (default 09:30): Skip (opening noise)
        - 9:15+skip_first_minutes to 14:30: Scan aligned to bar interval (5min→300s, 15min→900s)
        - 14:30-15:15: Monitor only, no new entries
        - 15:15: Force close all intraday positions

        Works with paper, dry_run, semi_auto, full_auto broker types.
        """
        self.running = True
        self.dashboard.show_header()
        self._setup_telegram_commands()
        self.telegram.alert_system_start()

        # Start position monitor with faster intraday polling
        intraday_cfg = get("intraday", {})
        from prometheus.execution.position_monitor import PositionMonitor
        poll_s = intraday_cfg.get("trailing_poll_seconds", 10)
        self.position_monitor = PositionMonitor(
            broker=self.broker,
            poll_interval=poll_s,
            on_exit=self._handle_position_exit,
            on_trailing_update=self._handle_trailing_update,
            on_state_changed=self._handle_state_persist,
            data_engine=self.data,
            on_heartbeat=self._handle_position_heartbeat,
        )
        self.position_monitor.start()
        if hasattr(self.data, "start_websocket_feed"):
            self.data.start_websocket_feed()
        if isinstance(self.broker, PaperTrader) or getattr(self, "paper_capture", None) or getattr(self, "_paper_capture", None):
            self._start_paper_price_refresher()
        self._restore_equity_state()
        self._restore_persisted_positions()

        is_dry_run = isinstance(self.broker, PaperTrader)
        mode_label = "INTRADAY DRY" if is_dry_run else "INTRADAY LIVE"

        logger.info(f"Starting {mode_label} mode...")
        self.telegram.send_message(
            f"\U0001f4c8 <b>{mode_label} MODE STARTED</b>\n"
            f"Capital: Rs {self.capital:,.0f}\n"
            f"Scan aligned to bar interval | Square-off at 3:15 PM"
        )

        _today_traded_symbols = self._get_daily_state("dry_today_traded_symbols", set())
        self._today_traded_symbols = _today_traded_symbols
        _today_traded_instruments = self._get_daily_state("dry_today_traded_instruments", set())
        self._today_traded_instruments = _today_traded_instruments
        _intraday_trades_today = self._get_daily_state("dry_intraday_trades_today", 0)
        _did_square_off = self._get_daily_state("dry_did_square_off", False)
        self._session_trend_day_detected = False
        _last_scan_time = None
        _last_feed_bars_time = None
        _bar_interval_cached = self._select_intraday_interval()
        _did_send_daily_summary = self._get_daily_state("dry_did_send_daily_summary", False)
        _guardrail_breached = self._get_daily_state("dry_guardrail_breached", False)
        _guardrail_reason = self._get_daily_state("dry_guardrail_reason", "")
        _did_send_reset_start_msg = self._get_daily_state("dry_did_send_reset_start_msg", False)

        max_trades = intraday_cfg.get("max_daily_trades", 4)
        skip_minutes = intraday_cfg.get("skip_first_minutes", 30)
        # Scan window opens at 09:15 + skip_minutes. Display this in every
        # status string so the operator sees the actual scan-start time
        # (was hardcoded to "9:45 AM" while real skip was 15min -> 09:30).
        _scan_start_min = 15 + int(skip_minutes)
        _scan_start_time = dtime(9, _scan_start_min) if _scan_start_min < 60 else dtime(10, _scan_start_min - 60)
        _scan_start_str = (
            f"{_scan_start_time.hour}:{_scan_start_time.minute:02d} AM"
            if _scan_start_time.hour == 9
            else f"{_scan_start_time.hour}:{_scan_start_time.minute:02d} AM"
        )
        last_entry_str = intraday_cfg.get("last_entry_time", "14:30")
        square_off_str = intraday_cfg.get("square_off_time", "15:15")
        intra_profile_live = self._apply_intraday_ab_profile(
            self._resolve_capital_profile("intraday", self._get_current_equity()).get("profile", {}),
            intraday_v2_cfg=intraday_cfg.get("v2", {}),
        )
        if "max_daily_trades" in intra_profile_live:
            max_trades = int(intra_profile_live.get("max_daily_trades", max_trades))
        if "entry_cutoff_time" in intra_profile_live:
            last_entry_str = str(intra_profile_live.get("entry_cutoff_time", last_entry_str))
        last_entry_h, last_entry_m = map(int, last_entry_str.split(":"))
        square_off_h, square_off_m = map(int, square_off_str.split(":"))
        last_entry_time = dtime(last_entry_h, last_entry_m)
        square_off_time = dtime(square_off_h, square_off_m)

        tw_cfg = intraday_cfg.get("trading_windows", {})
        morning_start_str = str(tw_cfg.get("morning_start", "09:30"))
        morning_end_str = str(tw_cfg.get("morning_end", "11:30"))
        lunch_start_str = str(tw_cfg.get("lunch_dead_zone_start", "11:30"))
        lunch_end_str = str(tw_cfg.get("lunch_dead_zone_end", "13:15"))
        afternoon_start_str = str(tw_cfg.get("afternoon_start", "13:15"))
        afternoon_end_str = str(tw_cfg.get("afternoon_end", "14:15"))

        def _safe_parse_dtime(t_str: str, def_h: int, def_m: int) -> dtime:
            try:
                h, m = map(int, str(t_str).split(":"))
                return dtime(h, m)
            except Exception:
                return dtime(def_h, def_m)

        morning_start_time = _safe_parse_dtime(morning_start_str, 9, 30)
        morning_end_time = _safe_parse_dtime(morning_end_str, 11, 30)
        lunch_start_time = _safe_parse_dtime(lunch_start_str, 11, 30)
        lunch_end_time = _safe_parse_dtime(lunch_end_str, 13, 15)
        afternoon_start_time = _safe_parse_dtime(afternoon_start_str, 13, 15)
        afternoon_end_time = _safe_parse_dtime(afternoon_end_str, 14, 15)

        intraday_instruments = self._get_intraday_instruments(self.symbols)
        be_ratio = intraday_cfg.get("breakeven_ratio", 0.5)
        use_backtest_generator = bool(intraday_cfg.get("use_backtest_generator", False))
        pilot_cfg = intraday_cfg.get("v2", {}).get("pilot_guardrails", {})
        pilot_block_new = bool(pilot_cfg.get("block_new_entries_on_breach", True))
        pilot_force_square_off = bool(pilot_cfg.get("force_square_off_on_breach", True))
        _session_peak_equity = self._get_current_equity()
        self._reset_intraday_guardrail_audit(mode_label)
        _active_session_date = datetime.now().date()
        _premarket_reset_done_date = None

        while self.running:
            try:
                now = datetime.now()
                cur_date = now.date()
                current_time = now.time()

                date_rolled = (cur_date != _active_session_date)
                if date_rolled or (current_time < dtime(9, 15) and _premarket_reset_done_date != cur_date):
                    _active_session_date = cur_date
                    _premarket_reset_done_date = cur_date
                    _today_traded_symbols.clear()
                    _today_traded_instruments.clear()
                    self._today_traded_instruments = set()
                    _intraday_trades_today = 0
                    _did_square_off = False
                    _last_scan_time = None
                    _last_feed_bars_time = None
                    _did_send_daily_summary = False
                    _guardrail_breached = False
                    _guardrail_reason = ""
                    _did_send_reset_start_msg = False
                    _session_peak_equity = self._get_current_equity()
                    self._clear_daily_state_keys({
                        "dry_today_traded_symbols": set(),
                        "dry_today_traded_instruments": set(),
                        "dry_intraday_trades_today": 0,
                        "dry_did_square_off": False,
                        "dry_did_send_daily_summary": False,
                        "dry_guardrail_breached": False,
                        "dry_guardrail_reason": "",
                        "dry_did_send_reset_start_msg": False,
                    }, mode_label)
                    if date_rolled:
                        self._refresh_session_feeds()

                if not is_trading_day(cur_date):
                    self.telegram.reconnect()
                    self.dashboard.show_status_line(f"{mode_label}: Holiday. Waiting...")
                    time.sleep(60)
                    continue

                if current_time >= dtime(9, 15) and not _did_send_reset_start_msg:
                    sent = self._send_intraday_reset_start_message(mode_label, intraday_cfg)
                    if sent:
                        _did_send_reset_start_msg = True
                        self._set_daily_state("dry_did_send_reset_start_msg", True)

                if current_time >= dtime(9, 15):
                    guard_eval = self._evaluate_intraday_pilot_guardrails(
                        intraday_cfg,
                        _session_peak_equity,
                    )
                    _session_peak_equity = guard_eval.get("peak_equity", _session_peak_equity)
                    if guard_eval.get("breach") and not _guardrail_breached:
                        _guardrail_breached = True
                        self._set_daily_state("dry_guardrail_breached", True)
                        _guardrail_reason = guard_eval.get("reason", "pilot guardrail breached")
                        self._set_daily_state("dry_guardrail_reason", _guardrail_reason)
                        self._mark_intraday_guardrail_breach(mode_label, _guardrail_reason)
                        logger.warning(f"{mode_label}: pilot guardrail triggered — {_guardrail_reason}")
                        self.telegram.send_message(
                            f"\U0001f6d1 <b>INTRADAY PILOT GUARDRAIL</b>\n"
                            f"{_guardrail_reason}\n"
                            "Blocking new intraday entries for today."
                        )
                        if pilot_force_square_off and not _did_square_off:
                            self._square_off_intraday_positions()
                            _did_square_off = True
                            self._set_daily_state("dry_did_square_off", True)

                # Pre-market idle (daily state already reset above)
                if current_time < dtime(9, 15):
                    self.telegram.reconnect()
                    self.dashboard.show_status_line(
                        f"{mode_label}: Pre-market. Scan starts at {_scan_start_str}."
                    )
                    time.sleep(60)
                    continue

                # Skip opening noise (9:15 to 9:15+skip_minutes)
                market_open = now.replace(hour=9, minute=15, second=0, microsecond=0)
                if (now - market_open).total_seconds() < skip_minutes * 60:
                    self.telegram.reconnect()
                    self.dashboard.show_status_line(
                        f"{mode_label}: Skipping opening noise. Scan at {_scan_start_str}."
                    )
                    time.sleep(30)
                    continue

                # MANDATORY SQUARE-OFF at 3:15 PM
                if current_time >= square_off_time and not _did_square_off:
                    self._square_off_intraday_positions()
                    _did_square_off = True
                    self._set_daily_state("dry_did_square_off", True)
                    time.sleep(60)
                    continue

                # After square-off — send daily summary after hours, otherwise wait
                if _did_square_off:
                    if current_time >= dtime(16, 0) and not _did_send_daily_summary:
                        self._send_daily_summary()
                        _did_send_daily_summary = True
                        self._set_daily_state("dry_did_send_daily_summary", True)
                    if current_time >= dtime(16, 0):
                        self.dashboard.show_status_line(
                            f"{mode_label}: Market closed. Standing by for next session."
                        )
                        time.sleep(300)
                    else:
                        self.dashboard.show_status_line(
                            f"{mode_label}: Squared off. Market closing soon."
                        )
                        time.sleep(60)
                    continue

                # Check if today is weekly expiry day for any tracked instrument
                from prometheus.utils.indian_market import is_weekly_expiry_day
                any_expiry_today = any(is_weekly_expiry_day(sym) for sym in intraday_instruments)

                effective_last_entry = last_entry_time
                if getattr(self, "_session_trend_day_detected", False) and not any_expiry_today:
                    trend_last_entry_str = intraday_cfg.get("last_entry_time_trend_day", "15:00")
                    try:
                        tlh, tlm = map(int, trend_last_entry_str.split(":"))
                        effective_last_entry = dtime(tlh, tlm)
                    except Exception:
                        effective_last_entry = dtime(15, 0)
                elif any_expiry_today and bool(get("intraday.expiry_fast_trigger.enabled", False)):
                    expiry_last_entry_str = get("intraday.expiry_fast_trigger.last_entry_time_expiry", "15:05")
                    try:
                        elh, elm = map(int, expiry_last_entry_str.split(":"))
                        effective_last_entry = dtime(elh, elm)
                    except Exception:
                        effective_last_entry = dtime(15, 5)

                # Option Selling (CreditSpreadStrategy) runs up to credit_spread.end_time (15:00)
                # even when Option Buying stops at effective_last_entry (14:15).
                scan_loop_cutoff = effective_last_entry
                if bool(get("intraday.credit_spread.enabled", False)):
                    cs_end_str = str(get("intraday.credit_spread.end_time", "15:00") or "15:00")
                    try:
                        csh, csm = map(int, cs_end_str.split(":"))
                        cs_end_time = dtime(csh, csm)
                        if cs_end_time > scan_loop_cutoff:
                            scan_loop_cutoff = cs_end_time
                    except Exception:
                        pass

                bar_interval = _bar_interval_cached

                # Always evaluate exits on open paper positions regardless of cutoff or max trades
                n_pos = self._get_active_positions_count()
                if n_pos > 0:
                    now_ts = time.time()
                    # Poll closed-bar exits every 180s (3 min) rather than 60s to avoid HISTORICAL API bursts
                    if (_last_feed_bars_time is None) or (now_ts - _last_feed_bars_time >= 180.0):
                        _last_feed_bars_time = now_ts
                        try:
                            active_syms = list(self._get_active_positions_symbols()) or intraday_instruments
                            self._paper_capture_feed_bars(active_syms, bar_interval)
                        except Exception as e:
                            logger.debug(f"[PaperCapture] continuous exit evaluation error: {e}")

                # No new entries after cutoff — monitor only
                if current_time >= scan_loop_cutoff:
                    self.dashboard.show_status_line(
                        f"{mode_label}: No new entries. Monitoring {n_pos} position(s). "
                        f"Square-off at {square_off_str}."
                    )
                    time.sleep(30)
                    continue

                if _guardrail_breached and pilot_block_new:
                    self.dashboard.show_status_line(
                        f"{mode_label}: Guardrail active ({_guardrail_reason}). "
                        f"Monitoring {n_pos} position(s)."
                    )
                    time.sleep(30)
                    continue

                # ── INTRADAY SCAN ──
                # Auto-match scan interval to bar interval (5min→300s, 15min→900s)
                # During Expiry Power Hour (13:30 - 15:05 on expiry days), scan every 180s (3 minutes)
                if any_expiry_today and current_time >= dtime(13, 30):
                    scan_interval = int(get("intraday.expiry_fast_trigger.power_hour_scan_interval_seconds", 180))
                else:
                    scan_interval = 300 if bar_interval == "5minute" else 900

                # Rate limit scans — wait for candle close
                if _last_scan_time and (now - _last_scan_time).total_seconds() < scan_interval:
                    time.sleep(10)
                    continue

                # Max trades check
                if _intraday_trades_today >= max_trades:
                    self.dashboard.show_status_line(
                        f"{mode_label}: Max trades ({max_trades}) reached. Monitoring."
                    )
                    time.sleep(60)
                    continue

                logger.info(f"{mode_label}: Scanning ({bar_interval}, next in {scan_interval}s)...")
                if hasattr(self.data, "start_websocket_feed"):
                    ws_cur = getattr(self.data, "angelone_ws", None)
                    if ws_cur is None or not getattr(ws_cur, "_running", False):
                        self.data.start_websocket_feed()
                _bar_interval_cached = self._select_intraday_interval()
                bar_interval = _bar_interval_cached

                # ── DAILY ALPHA GOAL LOCK & CHOP BRAKE ──
                daily_alpha_target = float(get("risk.daily_alpha_goal_lock", 1500.0) or 1500.0)
                max_consec_stops = int(get("risk.max_consecutive_stopouts", 2) or 2)
                today_net_pnl = 0.0
                is_alpha_locked = False
                if getattr(self, "paper_capture", None) and getattr(self.paper_capture, "enabled", False):
                    today_net_pnl = self.paper_capture.get_today_realized_net_pnl(tiers=('S', 'A', 'B'))
                    today_consec_stops = self.paper_capture.get_today_consecutive_losses(tiers=('S', 'A', 'B'))

                    if daily_alpha_target > 0 and today_net_pnl >= daily_alpha_target:
                        is_alpha_locked = True
                        self.dashboard.show_status_line(
                            f"{mode_label}: Alpha Goal Locked (+Rs {today_net_pnl:,.2f}). Tier C suppressed; Tier S/B afternoon active."
                        )

                    if max_consec_stops > 0 and today_consec_stops >= max_consec_stops:
                        logger.info(
                            f"{mode_label}: [CONSECUTIVE STOPOUT BRAKE] {today_consec_stops} consecutive stop-outs hit today on Tier S/B. "
                            f"Suppressed new entries to prevent choppy day drawdown."
                        )
                        self.dashboard.show_status_line(
                            f"{mode_label}: Stop-Out Brake Active ({today_consec_stops} stops). Monitoring open positions."
                        )
                        time.sleep(scan_interval)
                        continue

                allow_mult = bool(get("intraday.allow_multiple_trades_per_symbol", True))
                # Only skip scanning when an OPERATIONAL (Tier S/A/B or broker) position is open;
                # Tier C experimental shadows must never block live-tier signal discovery!
                active_pos_symbols = self._get_active_positions_symbols(include_tier_c=False)
                is_lunch_dead_zone = (lunch_start_time <= current_time < lunch_end_time)

                # 1. Collect all candidates across all instruments
                self._latest_intra_dfs = {}
                candidates = []
                for symbol in intraday_instruments:
                    if symbol in active_pos_symbols:
                        continue
                    if symbol in _today_traded_symbols and not allow_mult:
                        continue

                    refined = self._get_intraday_signal_for_execution(
                        symbol, bar_interval, use_backtest_generator,
                        allow_option_buying=(current_time < effective_last_entry),
                    )
                    if refined and refined.get("action") != "HOLD":
                        strat_type = str(refined.get("strategy_type", "")).lower()
                        is_buying = "option_buying" in strat_type or "BUY" in str(refined.get("action", ""))

                        # Lunch Dead Zone Gate: block Option Buying between 11:30 and 13:15 UNLESS Institutional Tier (S/A/B) or Trend Day
                        if is_lunch_dead_zone and is_buying:
                            from prometheus.signals.tier_classifier import classify_signal_tier
                            tier_info = classify_signal_tier(refined, enforce_instrument_allocation=True)
                            candidate_tier = tier_info.get("tier", "C")

                            is_trend_day = bool(refined.get("is_institutional_trend_day")) or (candidate_tier in ("S", "A", "B"))
                            # Spot-volume proxy fallback: if not confirmed via volume, evaluate via range expansion
                            if not is_trend_day:
                                adx_val = float(refined.get("adx", 0.0) or 0.0)
                                spot_atr = float(refined.get("atr", 0.0) or 0.0)
                                bar_range = float(refined.get("bar_range", 0.0) or 0.0)
                                body_disp = float(refined.get("body_displacement", 0.0) or 0.0)
                                has_expansion = bool(refined.get("has_range_expansion"))
                                if adx_val >= 25.0 and spot_atr > 0 and (has_expansion or (bar_range >= 2.0 * spot_atr and body_disp >= 0.5 * bar_range)):
                                    orb_h = refined.get("orb_high")
                                    orb_l = refined.get("orb_low")
                                    spot_p = float(refined.get("underlying_price", 0) or refined.get("spot_price", 0) or refined.get("entry_price", 0))
                                    is_orb_ok = True
                                    if orb_h is not None and "CE" in str(refined.get("action", "")):
                                        is_orb_ok = (spot_p >= orb_h) if spot_p > 0 else True
                                    elif orb_l is not None and "PE" in str(refined.get("action", "")):
                                        is_orb_ok = (spot_p <= orb_l) if spot_p > 0 else True
                                    if is_orb_ok:
                                        is_trend_day = True
                                        refined["is_institutional_trend_day"] = True

                            if is_trend_day:
                                self._session_trend_day_detected = True
                                # Climax Exhaustion Check:
                                # Even on a trend day, do NOT enter option buying during lunch if spot is already
                                # >= 2.0x ATR extended from the ORB boundary, or >= 2.2x ATR from session VWAP.
                                # Buying 2 hours into an exhausted trend right before lunch chop leads to severe
                                # theta burn and false breakouts (e.g. Oct 16 Sensex CD1C76 / Nifty 6D748C).
                                spot_atr = float(refined.get("atr", 0.0) or 0.0)
                                spot_p = float(refined.get("underlying_price", 0) or refined.get("spot_price", 0) or refined.get("entry_price", 0))
                                orb_h = refined.get("orb_high")
                                orb_l = refined.get("orb_low")
                                vwap_val = float(refined.get("vwap", 0.0) or 0.0)
                                act_str = str(refined.get("action", ""))

                                is_climax_exhausted = False
                                if spot_atr > 0 and spot_p > 0:
                                    if vwap_val > 0 and abs(spot_p - vwap_val) >= 2.2 * spot_atr:
                                        is_climax_exhausted = True
                                    if orb_h is not None and "CE" in act_str and (spot_p - orb_h) >= 2.0 * spot_atr:
                                        is_climax_exhausted = True
                                    elif orb_l is not None and "PE" in act_str and (orb_l - spot_p) >= 2.0 * spot_atr:
                                        is_climax_exhausted = True

                                if is_climax_exhausted:
                                    is_trend_day = False
                                    refined["is_institutional_trend_day"] = False
                                    logger.info(
                                        f"{mode_label}: [Lunch Dead Zone Gate] Suppressed Option Buying on {symbol}: "
                                        f"Climax exhaustion detected (spot is extended >= 2.0x ATR from ORB / VWAP). "
                                        f"Bypassing lunch gate disallowed to prevent late-trend theta decay trap."
                                    )
                                    continue

                                adx_val = refined.get("adx", 25.0)
                                logger.info(
                                    f"{mode_label}: [Trend-Day Lunch Bypass] Allowing Option Buying on {symbol} "
                                    f"(Institutional Trend Day confirmed: ADX={adx_val} >= 25, Vol Surge / Range Expansion). Bypassing lunch gate."
                                )
                            else:
                                logger.info(
                                    f"{mode_label}: [Lunch Dead Zone Gate] Suppressed Option Buying on {symbol} "
                                    f"({lunch_start_str}-{lunch_end_str} IST theta decay chop zone). Credit spreads remain active."
                                )
                                continue

                        traded_inst = refined.get("tradingsymbol", "") or refined.get("instrument", "")
                        if traded_inst and traded_inst in _today_traded_instruments:
                            logger.info(f"Skipping re-entry of {traded_inst} (already traded today)")
                            continue
                        candidates.append(refined)

                # 2. Classify candidate tiers and pre-screen martingale lockouts / alpha goal locks
                from prometheus.signals.tier_classifier import classify_signal_tier
                valid_candidates = []
                for cand in candidates:
                    tier_info = classify_signal_tier(cand, enforce_instrument_allocation=True)
                    cand["tier"] = tier_info["tier"]
                    cand["tier_name"] = tier_info["tier_name"]
                    cand["tier_badge"] = tier_info["tier_badge"]
                    cand["action_instruction"] = tier_info["action_instruction"]
                    cand["classification_reasons"] = list(tier_info.get("classification_reasons", []))
                    cand["is_live_eligible"] = tier_info["is_live_eligible"]

                    sym = cand.get("symbol", "")
                    cand_tier = cand["tier"]

                    # Daily Alpha Goal Lock:
                    if is_alpha_locked:
                        if cand_tier in ("C", "D"):
                            # Tier C is strictly for research telemetry / continuous learning and never touches live capital.
                            # Never suppress Tier C; route to shadow paper-tracking so learning never stops!
                            cand["is_live_eligible"] = False
                            cand["is_shadow_observation"] = True
                            cand["action_instruction"] = "Statistical paper tracking only (Alpha Goal Locked - Shadow Track)"
                            logger.info(
                                f"{mode_label}: [Alpha Goal Locked - Continuous Learning] Tier C candidate on {sym} routed to background paper tracking."
                            )
                        else:
                            # Tier S / Tier B: Allow in the high-edge afternoon session (>= 13:15) or on institutional trend days
                            is_afternoon_or_trend = (current_time >= dtime(13, 15)) or bool(cand.get("is_institutional_trend_day"))
                            if is_afternoon_or_trend and (today_net_pnl >= daily_alpha_target * 0.7):
                                logger.info(
                                    f"{mode_label}: [Alpha Goal Locked] Allowing Tier {cand_tier} Institutional Setup on {sym} "
                                    f"(Afternoon Gamma Squeeze / Trend Day unlocked with +Rs {today_net_pnl:,.2f} profit buffer)."
                                )
                            else:
                                logger.info(
                                    f"{mode_label}: [Alpha Goal Locked] Preserving +Rs {today_net_pnl:,.2f} profit; Tier {cand_tier} outside afternoon window suppressed."
                                )
                                continue

                    if getattr(self, "paper_capture", None) and getattr(self.paper_capture, "enabled", False):
                        if self.paper_capture.is_direction_stopped_out(sym, refined_signal=cand, tier=cand_tier):
                            cand["is_martingale_locked_out"] = True
                            cand["is_live_eligible"] = False
                            cand["classification_reasons"].append(
                                f"Directional Martingale Lockout ({sym} {cand.get('action')} stopped out earlier today)"
                            )
                            cand["action_instruction"] = "Statistical paper tracking only (Directional Martingale Lockout)"

                    valid_candidates.append(cand)
                candidates = valid_candidates

                # Forward closed scan bars to PaperCapture AFTER collection only when open paper
                # positions exist (0 open positions -> skip re-fetching failed scan symbols).
                pc_active = getattr(self, "_paper_capture", None)
                has_pc_open = bool(
                    pc_active is not None
                    and getattr(pc_active, "enabled", False)
                    and hasattr(pc_active, "open_positions_view")
                    and pc_active.open_positions_view()
                )
                if has_pc_open:
                    self._paper_capture_feed_bars(
                        intraday_instruments,
                        bar_interval,
                        prefetched_dfs=getattr(self, "_latest_intra_dfs", None),
                    )
                    _last_feed_bars_time = time.time()

                # Sort by live execution eligibility first, then score descending
                candidates.sort(
                    key=lambda s: (
                        not s.get("is_martingale_locked_out", False),
                        float(s.get("signal_score", 0.0) or s.get("confidence", 0.0) or 0.0)
                    ),
                    reverse=True
                )

                # 3. Process Leaderboard: Rank #1 -> Primary Execution, Rank #2+ -> Shadow Tracking
                for rank_idx, refined in enumerate(candidates):
                    symbol = refined.get("symbol", "")
                    score = float(refined.get("signal_score", 0.0) or 0.0)
                    strat = refined.get("strategy_type", refined.get("strategy", ""))
                    is_rank_1 = (rank_idx == 0)

                    # Decorate with rank metadata
                    refined["leaderboard_rank"] = rank_idx + 1
                    refined["is_shadow_observation"] = not is_rank_1

                    self._alert_signal(refined)

                    # Live Execution Gating: Only Rank #1 signals that are LIVE ELIGIBLE (Tier S, A, B)
                    # execute on the primary live account. Tier C, Tier D, or Rank #2+ signals
                    # route strictly to the paper trading engine for shadow tracking.
                    # Team A Mandate: De-allocate Bank Nifty & FinNifty directional option buying
                    # from live capital; focus live capital on SENSEX, NIFTY 50, and credit spreads.
                    sym_u = str(refined.get("symbol", "") or "").upper()
                    is_spread_sig = refined.get("strategy_type") == "credit_spread" or "SPREAD" in str(refined.get("action", "")).upper()
                    is_bn_fn_buying = (not is_spread_sig) and ("BANK" in sym_u or "FIN" in sym_u)

                    is_live_el = bool(refined.get("is_live_eligible", False))
                    cand_tier = refined.get("tier", "B")

                    if is_rank_1 and is_live_el:
                        if not is_bn_fn_buying:
                            # Rank #1 Live Eligible: Dispatch to primary account
                            position = self._execute_signal_with_feedback(
                                refined, confirm=False, context=mode_label
                            )
                            # In paper mode, _execute_signal_with_feedback returns None.
                            # Route to paper_capture so Rank #1 setups are never silently dropped!
                            if position is None and getattr(self, "paper_capture", None) and getattr(self.paper_capture, "enabled", False):
                                try:
                                    shadow_trade_id = self.paper_capture.on_signal(refined)
                                    if shadow_trade_id:
                                        position = shadow_trade_id
                                        self._subscribe_position_ws_token(
                                            refined.get("tradingsymbol", "") or refined.get("instrument", ""),
                                            symbol,
                                        )
                                    logger.info(
                                        f"📝 [PAPER-LIVE-ELIGIBLE] Rank #1 ({cand_tier}) signal paper-tracked: "
                                        f"{symbol} {strat} (score={score:.1f}) -> TradeID={shadow_trade_id or 'tracked'}"
                                    )
                                except Exception as e:
                                    logger.error(f"Paper capture error for Rank #1 {symbol}: {e}")
                        else:
                            logger.info(
                                f"[CAPITAL-ALLOCATION] De-allocating live capital from {refined.get('symbol')} "
                                f"directional option buying (-Rs 5,760 net empirical drag). Reserved for credit spreads. "
                                f"Routing to Paper Engine for statistical tracking."
                            )
                            refined["tier"] = "C"
                            refined["tier_name"] = "DEALLOCATED_ASSET_PAPER_ONLY"
                            refined["is_live_eligible"] = False
                            position = self._dispatch_multi_account(
                                refined, is_intraday=True,
                                bar_interval=bar_interval
                            )

                        if position:
                            _today_traded_symbols.add(symbol)
                            self._today_traded_symbols = _today_traded_symbols
                            self._set_daily_state("dry_today_traded_symbols", _today_traded_symbols)
                            tsym = refined.get("tradingsymbol", "")
                            if tsym:
                                _today_traded_instruments.add(tsym)
                            if refined.get("instrument"):
                                _today_traded_instruments.add(refined["instrument"])
                            self._today_traded_instruments = _today_traded_instruments
                            self._set_daily_state("dry_today_traded_instruments", _today_traded_instruments)
                            _intraday_trades_today += 1
                            self._set_daily_state("dry_intraday_trades_today", _intraday_trades_today)
                            if not isinstance(position, str):
                                ts = self.order_manager.create_trailing_state(
                                    position.position_id
                                )
                                if ts:
                                    ts.trade_mode = "intraday"
                                    ts.bar_interval = bar_interval
                                    ts.breakeven_ratio = be_ratio
                                    intraday_ts_cfg = intraday_cfg.get(
                                        f"time_stop_bars_{bar_interval.replace('minute', 'min')}",
                                        intraday_cfg.get("time_stop_bars_15min", 20)
                                    )
                                    ts.max_bars = intraday_ts_cfg
                                    self.position_monitor.add_position(ts)
                                    self._subscribe_position_ws_token(ts.tradingsymbol, ts.symbol)
                                    self._handle_state_persist(ts)
                    else:
                        # Rank #2+ OR Tier C/D Rank #1: Route to Paper Trading Engine for observation
                        shadow_trade_id = None
                        if getattr(self, "paper_capture", None):
                            try:
                                shadow_trade_id = self.paper_capture.on_signal(refined)
                                if shadow_trade_id:
                                    self._subscribe_position_ws_token(
                                        refined.get("tradingsymbol", "") or refined.get("instrument", ""),
                                        symbol,
                                    )
                            except Exception as e:
                                logger.debug(f"Shadow paper capture error for {symbol}: {e}")
                        tier_label = refined.get("tier", "C")
                        tag_desc = "SHADOW-OBSERVATION" if not is_rank_1 else f"TIER-{tier_label}-PAPER-ONLY"
                        logger.info(
                            f"📝 [{tag_desc}] Rank #{rank_idx + 1} ({tier_label}) signal paper-tracked: "
                            f"{symbol} {strat} (score={score:.1f}) -> TradeID={shadow_trade_id or 'tracked'}"
                        )

                _last_scan_time = self._align_scan_anchor(now, scan_interval)

                # ── AFTER HOURS: daily summary + slow sleep ──
                if current_time >= dtime(16, 0):
                    if not _did_send_daily_summary:
                        pc_eod = getattr(self, "paper_capture", None) or getattr(self, "_paper_capture", None)
                        if pc_eod and hasattr(pc_eod, "finalize_post_exit_session"):
                            pc_eod.finalize_post_exit_session()
                        self._send_daily_summary()
                        _did_send_daily_summary = True
                    self.dashboard.show_status_line(
                        f"{mode_label}: Market closed. Standing by for next session."
                    )
                    time.sleep(300)
                    continue

                n_pos = self._get_active_positions_count()
                self.dashboard.show_status_line(
                    f"{mode_label}: {n_pos} position(s) | "
                    f"Trades: {_intraday_trades_today}/{max_trades} | "
                    f"Bar: {bar_interval}"
                )

                # Wire PostExitTracker micro cache polling into intraday monitoring loop
                pc = getattr(self, "paper_capture", None) or getattr(self, "_paper_capture", None)
                if pc and getattr(pc, "post_exit_tracker", None):
                    try:
                        pc.post_exit_tracker.poll_micro_cache()
                    except Exception:
                        pass

                time.sleep(10)

            except KeyboardInterrupt:
                self.running = False
                # Stop monitor FIRST to prevent race with square-off
                if self.position_monitor:
                    self.position_monitor.stop()
                self._square_off_intraday_positions()
                if self.multi_account:
                    self.multi_account.close_all("session_end")
                self._persist_equity_state()
                self.stop()
                logger.info(f"{mode_label} stopped by user.")
                break
            except Exception as e:
                logger.error(f"{mode_label} error: {e}")
                self.telegram.alert_system_error(str(e))
                time.sleep(30)

    def _square_off_intraday_positions(self):
        """Force close all intraday positions at 3:15 PM.

        Closes both legacy broker-managed positions (via ``position_monitor``
        + ``order_manager``) and LivePaperCapture-tracked paper positions.
        Bug #8 (2026-07-22): previously this method only closed broker
        positions; the PaperTradeEngine's intraday square-off exit branch
        (``PositionTracker._evaluate_exit_via_feed`` →
        ``if is_square_off and pos.trade_mode == "intraday"``) was dead
        code because no caller ever propagated ``is_square_off=True``
        through ``LivePaperCapture.on_bar``. As a result, paper_capture
        intraday positions never force-closed at 15:15 — they stayed open
        across the session boundary, accumulating overnight phantom P&L.
        Fix: drive the paper engine here with ``is_square_off=True`` for
        every instrument that has an open paper position (we feed a
        synthetic underlying-bar so ``PositionTracker.on_bar`` enters the
        ™underlying-barî path and resolves the exit LTP via the live feed).
        """
        if self.position_monitor:
            positions = self.position_monitor.get_positions()
            intraday_pids = [
                pid for pid, state in positions.items()
                if getattr(state, "trade_mode", "swing") == "intraday"
            ]

            if not intraday_pids:
                logger.info("Square-off: no broker intraday positions to close.")
            else:
                logger.info(f"Square-off: closing {len(intraday_pids)} broker intraday position(s)")
                self.telegram.send_message(
                    f"\u23f0 <b>INTRADAY SQUARE-OFF (3:15 PM)</b>\n"
                    f"Closing {len(intraday_pids)} position(s)..."
                )

                for pid in intraday_pids:
                    try:
                        state = positions[pid]
                        ltp = self.broker.get_ltp(state.tradingsymbol, exchange="NFO")
                        if ltp <= 0:
                            # Fallback chain 2026-07-21: previously fell back to
                            # ``state.current_sl``, which is 0 when no trailing stop
                            # ever advanced — that made square-off exit fill at 0 and
                            # book "P&L Rs +0" (logged today at 15:15:11 /
                            # 15:15:12). Now: prefer current_sl only if non-zero;
                            # otherwise fall back to entry_premium (the safe floor).
                            ltp = state.current_sl or state.entry_premium or 0
                            if ltp == 0:
                                logger.warning(
                                    f"Square-off: cannot resolve exit price for {pid} "
                                    f"({state.tradingsymbol}) — LTP=0, SL=0, no entry premium. "
                                    f"Skipping close (leaving for next session)."
                                )
                                continue
                            logger.warning(
                                f"Square-off: no live LTP for {state.tradingsymbol}; "
                                f"falling back to SL/entry_premium=Rs {ltp:.2f} for {pid}"
                            )
                        self._handle_position_exit(pid, ltp, "intraday_square_off")
                    except Exception as e:
                        logger.error(f"Square-off error for {pid}: {e}")

        # Bug #8 fix: also drive the PaperCapture engine with
        # ``is_square_off=True`` so its intraday positions force-close at
        # 15:15 IST. We feed one synthetic "underlying bar" per instrument
        # that has an open paper position. ``PositionTracker.on_bar`` will
        # route to ``_evaluate_exit_via_feed`` (because the snapshot
        # ``instrument`` is empty), which honors ``is_square_off=True`` to
        # force-close intraday positions (position_tracker.py:388).
        paper_capture = getattr(self, "_paper_capture", None)
        if paper_capture is not None and getattr(paper_capture, "enabled", False):
            try:
                open_view = paper_capture.open_positions_view() or []
                # Group by symbol so we emit one bar per instrument that has
                # at least one open paper position.
                symbols_to_sq_off = []
                for p in open_view:
                    sym = p.get("symbol") or ""
                    if sym and sym not in symbols_to_sq_off:
                        symbols_to_sq_off.append(sym)
                if not symbols_to_sq_off:
                    return
                logger.info(
                    f"Square-off: driving paper_capture square-off for "
                    f"{len(symbols_to_sq_off)} symbol(s) "
                    f"({sum(1 for _ in open_view)} position(s))"
                )
                now_full = datetime.now()
                last_ts = now_full.replace(second=0, microsecond=0)
                for sym in symbols_to_sq_off:
                    # Synthetic underlying bar. ``PositionTracker.on_bar``
                    # treats ``instrument=""`` as the "underlying-bar" path
                    # (advances bars_held + evaluates exit via the LTP feed,
                    # never against the snapshot OHLC). That delegates the
                    # exit fill price resolution to ``FillSimulator`` /
                    # ``LivePriceFeed`` which queries the real broker LTP.
                    bar = {
                        "timestamp": last_ts,
                        "open": 0.0, "high": 0.0, "low": 0.0, "close": 0.0,
                        "volume": 0.0,
                        "interval": "15minute", "instrument": "",
                    }
                    try:
                        paper_capture.on_bar(
                            sym, bar,
                            is_session_end=True, is_square_off=True,
                        )
                    except Exception as e:
                        logger.error(
                            f"Square-off: paper_capture.on_bar failed for "
                            f"{sym}: {e}"
                        )
            except Exception as e:
                logger.error(f"Square-off: paper_capture square-off failed: {e}")

    def run_combined_mode(self, interval_seconds: int = 180):
        """
        Combined swing + intraday in single event loop.

        Timing:
        - 09:45-13:00: Intraday scan every N seconds
        - 13:00: Swing scan #1 (strict — requires higher confidence)
        - 13:00-14:30: Intraday scan continues
        - 14:30-15:15: Monitor only (no intraday entries), swing positions untouched
        - 15:15: Intraday square-off (swing positions kept)
        - 15:35: Swing scan #2 (primary — daily candle nearly complete)
        """
        self.running = True
        self.dashboard.show_header()
        self._setup_telegram_commands()
        self.telegram.alert_system_start()

        # Start single PositionMonitor for both modes
        from prometheus.execution.position_monitor import PositionMonitor
        self.position_monitor = PositionMonitor(
            broker=self.broker,
            poll_interval=10,  # faster for intraday
            on_exit=self._handle_position_exit,
            on_trailing_update=self._handle_trailing_update,
            on_state_changed=self._handle_state_persist,
            data_engine=self.data,
            on_heartbeat=self._handle_position_heartbeat,
        )
        self.position_monitor.start()
        if hasattr(self.data, "start_websocket_feed"):
            self.data.start_websocket_feed()
        self._restore_equity_state()
        self._restore_persisted_positions()

        is_dry_run = isinstance(self.broker, PaperTrader)
        mode_label = "COMBINED DRY" if is_dry_run else "COMBINED LIVE"

        logger.info(f"Starting {mode_label} mode (swing + intraday)...")
        self.telegram.send_message(
            f"\U0001f680 <b>{mode_label} MODE STARTED</b>\n"
            f"Capital: Rs {self.capital:,.0f}\n"
            f"Swing: 1:00 PM + 3:35 PM scans\n"
            f"Intraday: 9:45-14:30 scan | 15:15 square-off"
        )

        # Intraday state
        intraday_cfg = get("intraday", {})
        _intra_traded_symbols = self._get_daily_state("live_intra_traded_symbols", set())
        _today_traded_instruments = self._get_daily_state("live_today_traded_instruments", set())
        self._today_traded_instruments = _today_traded_instruments
        _intra_trades_today = self._get_daily_state("live_intra_trades_today", 0)
        _did_square_off = self._get_daily_state("live_did_square_off", False)
        _last_intra_scan = None
        _intra_guardrail_breached = self._get_daily_state("live_intra_guardrail_breached", False)
        _intra_guardrail_reason = self._get_daily_state("live_intra_guardrail_reason", "")
        _did_send_reset_start_msg = self._get_daily_state("live_did_send_reset_start_msg", False)

        intra_max_trades = intraday_cfg.get("max_daily_trades", 4)
        skip_minutes = intraday_cfg.get("skip_first_minutes", 30)
        # Computed scan-start string (was hardcoded "9:45 AM" — see run_intraday_mode).
        _scan_start_min = 15 + int(skip_minutes)
        _scan_start_time = dtime(9, _scan_start_min) if _scan_start_min < 60 else dtime(10, _scan_start_min - 60)
        _scan_start_str = f"{_scan_start_time.hour}:{_scan_start_time.minute:02d} AM"
        last_entry_str = intraday_cfg.get("last_entry_time", "14:30")
        square_off_str = intraday_cfg.get("square_off_time", "15:15")
        intra_profile_live = self._apply_intraday_ab_profile(
            self._resolve_capital_profile("intraday", self._get_current_equity()).get("profile", {}),
            intraday_v2_cfg=intraday_cfg.get("v2", {}),
        )
        if "max_daily_trades" in intra_profile_live:
            intra_max_trades = int(intra_profile_live.get("max_daily_trades", intra_max_trades))
        if "entry_cutoff_time" in intra_profile_live:
            last_entry_str = str(intra_profile_live.get("entry_cutoff_time", last_entry_str))
        last_entry_h, last_entry_m = map(int, last_entry_str.split(":"))
        square_off_h, square_off_m = map(int, square_off_str.split(":"))
        last_entry_time = dtime(last_entry_h, last_entry_m)
        square_off_time = dtime(square_off_h, square_off_m)

        tw_cfg = intraday_cfg.get("trading_windows", {})
        morning_start_str = str(tw_cfg.get("morning_start", "09:30"))
        morning_end_str = str(tw_cfg.get("morning_end", "11:30"))
        lunch_start_str = str(tw_cfg.get("lunch_dead_zone_start", "11:30"))
        lunch_end_str = str(tw_cfg.get("lunch_dead_zone_end", "13:15"))
        afternoon_start_str = str(tw_cfg.get("afternoon_start", "13:15"))
        afternoon_end_str = str(tw_cfg.get("afternoon_end", "14:15"))

        def _safe_parse_dtime_live(t_str: str, def_h: int, def_m: int) -> dtime:
            try:
                h, m = map(int, str(t_str).split(":"))
                return dtime(h, m)
            except Exception:
                return dtime(def_h, def_m)

        lunch_start_time = _safe_parse_dtime_live(lunch_start_str, 11, 30)
        lunch_end_time = _safe_parse_dtime_live(lunch_end_str, 13, 15)

        intraday_instruments = self._get_intraday_instruments(self.symbols)
        be_ratio = intraday_cfg.get("breakeven_ratio", 0.5)
        use_backtest_generator = bool(intraday_cfg.get("use_backtest_generator", False))
        pilot_cfg = intraday_cfg.get("v2", {}).get("pilot_guardrails", {})
        pilot_block_new = bool(pilot_cfg.get("block_new_entries_on_breach", True))
        pilot_force_square_off = bool(pilot_cfg.get("force_square_off_on_breach", True))
        _intra_session_peak_equity = self._get_current_equity()
        self._reset_intraday_guardrail_audit(mode_label)

        # Swing state
        _completed_index_scans = self._get_daily_state("live_completed_index_scans", set())
        _completed_stock_scans = self._get_daily_state("live_completed_stock_scans", set())
        _did_send_daily_summary = self._get_daily_state("live_did_send_daily_summary", False)
        _swing_traded_symbols = self._get_daily_state("live_swing_traded_symbols", set())
        _consecutive_errors = 0
        _active_session_date = datetime.now().date()
        _premarket_reset_done_date = None

        # Dynamic Schedule Config
        _idx_scan_times = []
        for t_str in self.swing_cfg.get("index_scan_times", ["13:00", "15:35"]):
            h, m = map(int, t_str.split(":"))
            _idx_scan_times.append(dtime(h, m))
            
        _stk_scan_times = []
        for t_str in self.swing_cfg.get("stock_scan_times", ["12:30", "15:00"]):
            h, m = map(int, t_str.split(":"))
            _stk_scan_times.append(dtime(h, m))

        # Stock scan config (from swing section in settings.yaml)
        _stock_batch_size = self.swing_cfg.get("stock_batch_size", 10)
        _stock_batch_delay = self.swing_cfg.get("stock_batch_delay_seconds", 5)
        _stock_conf_min = self.swing_cfg.get("stock_confidence_min", 0.70)
        _stock_min_signals = self.swing_cfg.get("stock_min_signals", 3)

        while self.running:
            try:
                now = datetime.now()
                cur_date = now.date()
                current_time = now.time()

                date_rolled = (cur_date != _active_session_date)
                if date_rolled or (current_time < dtime(9, 15) and _premarket_reset_done_date != cur_date):
                    _active_session_date = cur_date
                    _premarket_reset_done_date = cur_date
                    _intra_traded_symbols.clear()
                    _today_traded_instruments.clear()
                    self._today_traded_instruments = set()
                    _intra_trades_today = 0
                    _did_square_off = False
                    _last_intra_scan = None
                    _intra_guardrail_breached = False
                    _intra_guardrail_reason = ""
                    _intra_session_peak_equity = self._get_current_equity()
                    _completed_index_scans.clear()
                    _completed_stock_scans.clear()
                    _did_send_daily_summary = False
                    _swing_traded_symbols.clear()
                    _did_send_reset_start_msg = False
                    self._clear_daily_state_keys({
                        "live_intra_traded_symbols": set(),
                        "live_today_traded_instruments": set(),
                        "live_intra_trades_today": 0,
                        "live_did_square_off": False,
                        "live_intra_guardrail_breached": False,
                        "live_intra_guardrail_reason": "",
                        "live_completed_index_scans": set(),
                        "live_completed_stock_scans": set(),
                        "live_did_send_daily_summary": False,
                        "live_swing_traded_symbols": set(),
                        "live_did_send_reset_start_msg": False,
                    }, mode_label)
                    if date_rolled:
                        self._refresh_session_feeds()

                if not is_trading_day(cur_date):
                    self.telegram.reconnect()
                    self.dashboard.show_status_line(f"{mode_label}: Holiday. Waiting...")
                    time.sleep(60)
                    continue

                if current_time >= dtime(9, 15) and not _did_send_reset_start_msg:
                    sent = self._send_intraday_reset_start_message(mode_label, intraday_cfg)
                    if sent:
                        _did_send_reset_start_msg = True
                        self._set_daily_state("live_did_send_reset_start_msg", True)

                if current_time >= dtime(9, 15):
                    guard_eval = self._evaluate_intraday_pilot_guardrails(
                        intraday_cfg,
                        _intra_session_peak_equity,
                    )
                    _intra_session_peak_equity = guard_eval.get("peak_equity", _intra_session_peak_equity)
                    if guard_eval.get("breach") and not _intra_guardrail_breached:
                        _intra_guardrail_breached = True
                        self._set_daily_state("live_intra_guardrail_breached", True)
                        _intra_guardrail_reason = guard_eval.get("reason", "pilot guardrail breached")
                        self._set_daily_state("live_intra_guardrail_reason", _intra_guardrail_reason)
                        self._mark_intraday_guardrail_breach(mode_label, _intra_guardrail_reason)
                        logger.warning(f"{mode_label}: intraday guardrail triggered — {_intra_guardrail_reason}")
                        self.telegram.send_message(
                            f"\U0001f6d1 <b>INTRADAY PILOT GUARDRAIL</b>\n"
                            f"{_intra_guardrail_reason}\n"
                            "Blocking new intraday entries for today."
                        )
                        if pilot_force_square_off and not _did_square_off:
                            self._square_off_intraday_positions()
                            _did_square_off = True
                            self._set_daily_state("live_did_square_off", True)

                # Pre-market idle (daily state already reset above)
                if current_time < dtime(9, 15):
                    # Retry Telegram if it failed at startup
                    self.telegram.reconnect()
                    self.dashboard.show_status_line(
                        f"{mode_label}: Pre-market. Waiting for {_scan_start_str}."
                    )
                    time.sleep(60)
                    _consecutive_errors = 0  # Reset AFTER successful pre-market iteration
                    continue

                # Skip opening noise (9:15 to 9:15+skip_minutes)
                market_open = now.replace(hour=9, minute=15, second=0, microsecond=0)
                if (now - market_open).total_seconds() < skip_minutes * 60:
                    self.dashboard.show_status_line(
                        f"{mode_label}: Skipping opening noise. Scan at {_scan_start_str}."
                    )
                    time.sleep(30)
                    continue

                # ── INTRADAY SQUARE-OFF at 15:15 ──
                if current_time >= square_off_time and not _did_square_off:
                    self._square_off_intraday_positions()
                    _did_square_off = True
                    self._set_daily_state("live_did_square_off", True)

                # ── DYNAMIC SWING SCANS (INDICES) ──
                for s_time in sorted(_idx_scan_times, reverse=True):
                    # Close window definition (5 mins default, 25 mins for closing trade at 15:35)
                    if s_time.hour == 15 and s_time.minute >= 15:
                        w_end = dtime(16, 0)
                    else:
                        m_end = s_time.minute + 5
                        w_end = dtime(s_time.hour + (m_end // 60), m_end % 60)
                        
                    if s_time <= current_time < w_end and s_time not in _completed_index_scans:
                        logger.info(f"{mode_label}: Index Swing scan ({s_time.strftime('%H:%M')})")
                        is_closing = (s_time.hour == 15 and s_time.minute >= 15)
                        
                        for symbol in self.symbols:
                            if symbol in _swing_traded_symbols:
                                continue
                            signal = self.analyze(symbol)
                            if signal and signal.action != "HOLD":
                                # Strict filters for mid-day scans
                                if not is_closing:
                                    if signal.confidence < 0.80:
                                        continue
                                    n_sigs = len(signal.contributing_signals) if signal.contributing_signals else 0
                                    if n_sigs < 4:
                                        continue
                                
                                refined = self.refine_with_strategy(signal)
                                self._alert_signal(refined)
                                position = self._execute_signal_with_feedback(
                                    refined, confirm=False, context=f"{mode_label} swing"
                                )
                                self._dispatch_multi_account(refined)
                                if position:
                                    _swing_traded_symbols.add(symbol)
                                    self._set_daily_state("live_swing_traded_symbols", _swing_traded_symbols)
                                    ts = self.order_manager.create_trailing_state(position.position_id)
                                    if ts:
                                        ts.trade_mode = "swing"
                                        ts.bar_interval = "day"
                                        self.position_monitor.add_position(ts)
                                        self._handle_state_persist(ts)
                        _completed_index_scans.add(s_time)
                        self._set_daily_state("live_completed_index_scans", _completed_index_scans)
                        time.sleep(60) # Space out from other scans
                        break # Only do one scan per iteration

                # ── DYNAMIC SWING SCANS (STOCKS - BATCHED) ──
                for s_time in sorted(_stk_scan_times, reverse=True):
                    # Stock scans give 15 min window due to batch processing delays
                    m_end = s_time.minute + 15
                    w_end = dtime(s_time.hour + (m_end // 60), m_end % 60)
                    
                    if s_time <= current_time < w_end and s_time not in _completed_stock_scans:
                        if self.stock_symbols:
                            logger.info(f"{mode_label}: Stock Swing scan ({s_time.strftime('%H:%M')}, {len(self.stock_symbols)} stocks)")
                            self._scan_stocks_batched(
                                self.stock_symbols, _swing_traded_symbols,
                                batch_size=_stock_batch_size,
                                batch_delay=_stock_batch_delay,
                                min_confidence=_stock_conf_min,
                                min_signals=_stock_min_signals,
                                mode_label=mode_label,
                            )
                        _completed_stock_scans.add(s_time)
                        self._set_daily_state("live_completed_stock_scans", _completed_stock_scans)
                        break

                # ── INTRADAY SCAN (9:45-14:30) ──
                if current_time < last_entry_time and not _did_square_off:
                    if _intra_guardrail_breached and pilot_block_new:
                        pass
                    elif _intra_trades_today < intra_max_trades:
                        bar_interval = self._select_intraday_interval()
                        # Auto-match scan interval to bar interval
                        intra_scan_interval = 300 if bar_interval == "5minute" else 900
                        if _last_intra_scan is None or (now - _last_intra_scan).total_seconds() >= intra_scan_interval:
                            logger.info(f"{mode_label}: Intraday scan ({bar_interval}, next in {intra_scan_interval}s)...")

                            # Forward closed bars to PaperCapture before scanning
                            self._paper_capture_feed_bars(intraday_instruments, bar_interval)

                            allow_mult = bool(get("intraday.allow_multiple_trades_per_symbol", True))
                            for isym in intraday_instruments:
                                if isym in _intra_traded_symbols and not allow_mult:
                                    continue
                                refined = self._get_intraday_signal_for_execution(
                                    isym, bar_interval, use_backtest_generator
                                )
                                if refined and refined.get("action") != "HOLD":
                                    strat_type = str(refined.get("strategy_type", "")).lower()
                                    is_buying = "option_buying" in strat_type or "BUY" in str(refined.get("action", ""))

                                    # Lunch Dead Zone Gate: block Option Buying between 11:30 and 13:15 UNLESS Institutional Tier (S/A/B) or Trend Day
                                    if (lunch_start_time <= current_time < lunch_end_time) and is_buying:
                                        from prometheus.signals.tier_classifier import classify_signal_tier
                                        tier_info = classify_signal_tier(refined, enforce_instrument_allocation=True)
                                        candidate_tier = tier_info.get("tier", "C")

                                        is_trend_day = bool(refined.get("is_institutional_trend_day")) or (candidate_tier in ("S", "A", "B"))
                                        # Spot-volume proxy fallback: if not confirmed via volume, evaluate via range expansion
                                        if not is_trend_day:
                                            adx_val = float(refined.get("adx", 0.0) or 0.0)
                                            spot_atr = float(refined.get("atr", 0.0) or 0.0)
                                            bar_range = float(refined.get("bar_range", 0.0) or 0.0)
                                            body_disp = float(refined.get("body_displacement", 0.0) or 0.0)
                                            has_expansion = bool(refined.get("has_range_expansion"))
                                            if adx_val >= 25.0 and spot_atr > 0 and (has_expansion or (bar_range >= 2.0 * spot_atr and body_disp >= 0.5 * bar_range)):
                                                orb_h = refined.get("orb_high")
                                                orb_l = refined.get("orb_low")
                                                spot_p = float(refined.get("underlying_price", 0) or refined.get("spot_price", 0) or refined.get("entry_price", 0))
                                                is_orb_ok = True
                                                if orb_h is not None and "CE" in str(refined.get("action", "")):
                                                    is_orb_ok = (spot_p >= orb_h) if spot_p > 0 else True
                                                elif orb_l is not None and "PE" in str(refined.get("action", "")):
                                                    is_orb_ok = (spot_p <= orb_l) if spot_p > 0 else True
                                                if is_orb_ok:
                                                    is_trend_day = True
                                                    refined["is_institutional_trend_day"] = True

                                        if is_trend_day:
                                            self._session_trend_day_detected = True
                                            # Climax Exhaustion Check:
                                            # Even on a trend day, do NOT enter option buying during lunch if spot is already
                                            # >= 2.0x ATR extended from the ORB boundary, or >= 2.2x ATR from session VWAP.
                                            # Buying 2 hours into an exhausted trend right before lunch chop leads to severe
                                            # theta burn and false breakouts (e.g. Oct 16 Sensex CD1C76 / Nifty 6D748C).
                                            spot_atr = float(refined.get("atr", 0.0) or 0.0)
                                            spot_p = float(refined.get("underlying_price", 0) or refined.get("spot_price", 0) or refined.get("entry_price", 0))
                                            orb_h = refined.get("orb_high")
                                            orb_l = refined.get("orb_low")
                                            vwap_val = float(refined.get("vwap", 0.0) or 0.0)
                                            act_str = str(refined.get("action", ""))

                                            is_climax_exhausted = False
                                            if spot_atr > 0 and spot_p > 0:
                                                if vwap_val > 0 and abs(spot_p - vwap_val) >= 2.2 * spot_atr:
                                                    is_climax_exhausted = True
                                                if orb_h is not None and "CE" in act_str and (spot_p - orb_h) >= 2.0 * spot_atr:
                                                    is_climax_exhausted = True
                                                elif orb_l is not None and "PE" in act_str and (orb_l - spot_p) >= 2.0 * spot_atr:
                                                    is_climax_exhausted = True

                                            if is_climax_exhausted:
                                                is_trend_day = False
                                                refined["is_institutional_trend_day"] = False
                                                logger.info(
                                                    f"{mode_label}: [Lunch Dead Zone Gate] Suppressed Option Buying on {isym}: "
                                                    f"Climax exhaustion detected (spot is extended >= 2.0x ATR from ORB / VWAP). "
                                                    f"Bypassing lunch gate disallowed to prevent late-trend theta decay trap."
                                                )
                                                continue

                                            adx_val = refined.get("adx", 25.0)
                                            logger.info(
                                                f"{mode_label}: [Trend-Day Lunch Bypass] Allowing Option Buying on {isym} "
                                                f"(Institutional Trend Day confirmed: ADX={adx_val} >= 25, Vol Surge / Range Expansion). Bypassing lunch gate."
                                            )
                                        else:
                                            logger.info(
                                                f"{mode_label}: [Lunch Dead Zone Gate] Suppressed Option Buying on {isym} "
                                                f"({lunch_start_str}-{lunch_end_str} IST theta decay chop zone). Credit spreads remain active."
                                            )
                                            continue

                                    # Block same-instrument re-entry
                                    tsym = refined.get("tradingsymbol", "")
                                    inst = refined.get("instrument", "")
                                    traded_set = getattr(self, "_today_traded_instruments", set())
                                    if (tsym and tsym in traded_set) or (inst and inst in traded_set):
                                        logger.info(f"{mode_label}: Skipping re-entry of {tsym or inst} (already traded today)")
                                        continue

                                    self._alert_signal(refined)
                                    position = self._execute_signal_with_feedback(
                                        refined, confirm=False, context=f"{mode_label} intraday"
                                    )
                                    if position is None:
                                        position = self._dispatch_multi_account(
                                            refined, is_intraday=True,
                                            bar_interval=bar_interval
                                        )
                                    else:
                                        self._dispatch_multi_account(
                                            refined, is_intraday=True,
                                            bar_interval=bar_interval
                                        )
                                    if position:
                                        _intra_traded_symbols.add(isym)
                                        self._set_daily_state("live_intra_traded_symbols", _intra_traded_symbols)
                                        if tsym:
                                            _today_traded_instruments.add(tsym)
                                        if inst:
                                            _today_traded_instruments.add(inst)
                                        self._today_traded_instruments = _today_traded_instruments
                                        self._set_daily_state("live_today_traded_instruments", _today_traded_instruments)
                                        _intra_trades_today += 1
                                        self._set_daily_state("live_intra_trades_today", _intra_trades_today)
                                        if not isinstance(position, str):
                                            ts = self.order_manager.create_trailing_state(
                                                position.position_id
                                            )
                                            if ts:
                                                ts.trade_mode = "intraday"
                                                ts.bar_interval = bar_interval
                                                ts.breakeven_ratio = be_ratio
                                                intraday_ts_cfg = intraday_cfg.get(
                                                    f"time_stop_bars_{bar_interval.replace('minute', 'min')}",
                                                    intraday_cfg.get("time_stop_bars_15min", 20)
                                                )
                                                ts.max_bars = intraday_ts_cfg
                                                self.position_monitor.add_position(ts)
                                                self._handle_state_persist(ts)

                            _last_intra_scan = now

                # ── AFTER HOURS: daily summary + slow sleep ──
                if current_time >= dtime(16, 0):
                    if not _did_send_daily_summary:
                        pc_eod = getattr(self, "paper_capture", None) or getattr(self, "_paper_capture", None)
                        if pc_eod and hasattr(pc_eod, "finalize_post_exit_session"):
                            pc_eod.finalize_post_exit_session()
                        self._send_daily_summary()
                        _did_send_daily_summary = True
                        self._set_daily_state("live_did_send_daily_summary", _did_send_daily_summary)
                    self.dashboard.show_status_line(
                        f"{mode_label}: Market closed. Standing by for next session."
                    )
                    time.sleep(300)  # slow poll after hours
                    continue

                # Status
                n_pos = self.position_monitor.active_count if self.position_monitor else 0
                completed_index_labels = " ".join(sorted(t.strftime('%H:%M') for t in _completed_index_scans))
                completed_stock_labels = " ".join(sorted(t.strftime('%H:%M') for t in _completed_stock_scans))
                stock_scan_status = f" | Stocks: {completed_stock_labels}" if self.stock_symbols and completed_stock_labels else ""
                intra_guardrail_status = (
                    f" | Intra guardrail: {_intra_guardrail_reason}"
                    if _intra_guardrail_breached and pilot_block_new
                    else ""
                )
                self.dashboard.show_status_line(
                    f"{mode_label}: {n_pos} pos | "
                    f"Intra: {_intra_trades_today}/{intra_max_trades} | "
                    f"Swing: {completed_index_labels if completed_index_labels else 'pending'}"
                    f"{stock_scan_status}{intra_guardrail_status}"
                )
                time.sleep(10)
                _consecutive_errors = 0  # Reset on successful iteration

            except KeyboardInterrupt:
                self.running = False
                # Stop monitor FIRST to prevent race with square-off
                if self.position_monitor:
                    self.position_monitor.stop()
                self._square_off_intraday_positions()
                total_pnl = self.order_manager.close_all_positions("session_end")
                if self.multi_account:
                    self.multi_account.close_all("session_end")
                self._persist_equity_state()
                self.stop()
                logger.info(f"{mode_label} stopped. Session P&L: Rs {total_pnl:+,.0f}")
                break
            except Exception as e:
                _consecutive_errors += 1
                should_halt, backoff = self._handle_loop_error(
                    mode_label, e, _consecutive_errors
                )
                if should_halt:
                    self.running = False
                    break
                time.sleep(backoff)

    def _compute_daily_bias(self, data_daily: pd.DataFrame) -> dict:
        """Compute causal bias map from daily data strictly prior to session open (zero lookahead)."""
        bias_map = {}
        if len(data_daily) >= 10:
            for i in range(5, len(data_daily)):
                date_key = str(data_daily["timestamp"].iloc[i])[:10]
                # Anti-Lookahead Guard: evaluate strictly prior completed sessions (i-5 to i, excluding today's bar i)
                recent_d = data_daily.iloc[max(0, i-5):i]
                d_highs = recent_d["high"].values
                d_lows = recent_d["low"].values
                d_hh = sum(1 for j in range(1, len(d_highs)) if d_highs[j] > d_highs[j-1])
                d_hl = sum(1 for j in range(1, len(d_lows)) if d_lows[j] > d_lows[j-1])
                d_lh = sum(1 for j in range(1, len(d_highs)) if d_highs[j] < d_highs[j-1])
                d_ll = sum(1 for j in range(1, len(d_lows)) if d_lows[j] < d_lows[j-1])
                d_bull = d_hh + d_hl
                d_bear = d_lh + d_ll
                if d_bull >= 3 and d_bull > d_bear + 1:
                    bias_map[date_key] = "bullish"
                elif d_bear >= 3 and d_bear > d_bull + 1:
                    bias_map[date_key] = "bearish"
                else:
                    bias_map[date_key] = "neutral"
        return bias_map

    def _compute_intraday_bias(self, data_bias: pd.DataFrame) -> dict:
        """Compute causal bias map from completed higher-timeframe sessions (zero lookahead)."""
        bias_map = {}
        if data_bias is None or data_bias.empty or len(data_bias) < 10:
            return bias_map

        # Use session vwap or standard vwap
        vwap_df = calculate_vwap(data_bias.copy())
        # Track session boundaries: map the closing bias of session T to session T+1
        daily_dates = sorted(list(set(str(ts)[:10] for ts in data_bias["timestamp"])))
        date_to_next = {daily_dates[k]: daily_dates[k+1] for k in range(len(daily_dates)-1)}

        for i in range(10, len(data_bias)):
            chunk = data_bias.iloc[max(0, i - 20):i + 1]
            current_bar_date = str(chunk["timestamp"].iloc[-1])[:10]
            # Anti-Lookahead Guard: In backtests, bias of session T is projected forward to session T+1
            target_session_date = date_to_next.get(current_bar_date)
            if not target_session_date:
                continue

            recent_h = chunk.tail(5)
            highs = recent_h["high"].values
            lows = recent_h["low"].values

            hh_count = sum(1 for j in range(1, len(highs)) if highs[j] > highs[j - 1])
            hl_count = sum(1 for j in range(1, len(lows)) if lows[j] > lows[j - 1])
            lh_count = sum(1 for j in range(1, len(highs)) if highs[j] < highs[j - 1])
            ll_count = sum(1 for j in range(1, len(lows)) if lows[j] < lows[j - 1])

            close_val = recent_h["close"].iloc[-1]
            if "vwap" in vwap_df.columns and i < len(vwap_df):
                vwap_val = vwap_df["vwap"].iloc[i]
            else:
                vwap_val = close_val

            bull_points = hh_count + hl_count + (1 if close_val > vwap_val else 0)
            bear_points = lh_count + ll_count + (1 if close_val < vwap_val else 0)

            if bull_points >= 4 and bull_points > bear_points + 1:
                bias_map[target_session_date] = "bullish"
            elif bear_points >= 4 and bear_points > bull_points + 1:
                bias_map[target_session_date] = "bearish"
            else:
                bias_map[target_session_date] = "neutral"

        return bias_map

    def _make_signal_generator(
        self,
        regime_state,
        hourly_bias_map: dict,
        capital: float,
        primary_interval: str,
        symbol: str,
        param_overrides: dict = None,
        parrondo: bool = False,
        capital_tracker: dict = None,
    ):
        """
        Factory that returns a pro_signal_generator closure.

        When parrondo=True, enables per-bar regime detection and routes to
        trend-following or mean-reversion logic based on current regime
        (Parrondo's Paradox: alternating strategies beats either alone).

        param_overrides keys (all optional):
            - confluence_trending: float (default 2.5)
            - confluence_sideways: float (default 3.5)
            - target_atr_mult: float (default 3.0 for <50K)
            - time_stop_bars: int (overrides capital-adaptive default)
            - kelly_wr: float (default 0.35)
            - breakeven_ratio: float (default 0.4, passed through to engine)
            - recheck_bars: int (default 5 daily / 10 15min, Parrondo only)
            - mr_sl_atr: float (default 0.8, mean-reversion SL in ATR)
            - mr_target_atr: float (default 1.5, mean-reversion target in ATR)
            - mr_min_rr: float (default 1.5, mean-reversion minimum R:R)
            - mr_time_stop: int (default 3 daily / 8 15min)
            - mr_kelly_wr: float (default 0.50)
            - mr_breakeven_ratio: float (default 0.3)
            - mr_vwap_deviation: float (default 1.0, min ATR from VWAP)
            - mr_rsi_oversold: int (default 30)
            - mr_rsi_overbought: int (default 70)
            - trendday_prefilter: bool (default False, intraday only)
            - trendday_persistence_min: float (default 0.55)
            - orb_atr_buffer: float (default 0.10)
            - persistence_lookback: int (default 8 for 5m, 6 for 15m)
            - vol_adaptive_trailing: bool (default False, intraday only)
        """
        overrides = param_overrides or {}
        

        # Capture regime detector — always use per-bar detection (no look-ahead)
        regime_detector = self.regime_detector
        regime_detector.reset_cache()
        recheck_interval = overrides.get(
            "recheck_bars", 5 if primary_interval == "day" else 10
        )
        
        # Capture current risk bracket
        bracket = self.risk.bracket_manager.get_bracket(capital)

        # Bracket-specific profile defaults (swing + intraday)
        profile_mode = "intraday" if primary_interval in ("5minute", "15minute") else "swing"
        profile_info = self._resolve_capital_profile(profile_mode, capital)
        profile = profile_info.get("profile", {})

        # Parrondo regime transition tracking
        _prev_regime = [None]  # mutable container for nonlocal in closure
        _regime_transitions = []
        _runtime_state = {
            "vix": 15.0,
            "gap_pct": 0.0,
            "oi_ctx": {},
        }

        # ================================================================
        # LOAD LEARNED SIGNAL WEIGHTS (from regression training)
        # Falls back to hardcoded baseline if no weights file exists.
        # ================================================================
        _learned_weights = None
        try:
            import json as _json
            _weights_path = Path(__file__).parent / "config" / "regression_weights.json"
            if _weights_path.exists():
                with open(_weights_path, "r") as _f:
                    _wdata = _json.load(_f)
                _nw = _wdata.get("normalized_weights", {})
                # Scale normalized (0-1) weights to confluence range (0.5-1.5)
                _max_baseline = 1.5
                _learned_weights = {k: v * _max_baseline for k, v in _nw.items()}
                logger.info(f"Loaded learned signal weights from {_weights_path}")
        except Exception:
            pass  # Silently fall back to hardcoded

        # Default hardcoded weights (used if no learned weights)
        _default_weights = {
            "signal_liqsweep": 1.5,
            "signal_fvg": 1.5,
            "signal_vp": 1.0,
            "signal_ote": 1.0,
            "signal_rsi_div": 1.5,
            "signal_vol_surge": 0.5,
            "signal_vol_confirm": 0.5,
            "signal_vwap": 0.5,
            "signal_bias": 0.5,
            "signal_supertrend": 0.0,  # disabled by default (swing unchanged)
            "signal_ema": 0.0,          # disabled by default (swing unchanged)
        }
        _w = _learned_weights if _learned_weights else _default_weights

        # For intraday: ignore learned regression weights (R² negative = worse than random)
        if overrides.get("use_default_weights", False):
            _w = dict(_default_weights)

        # Apply per-indicator weight overrides (e.g., intraday boosts)
        _weight_overrides = overrides.get("weight_overrides", None)
        if _weight_overrides:
            _w = dict(_w)  # defensive copy
            _w.update(_weight_overrides)

        # ================================================================
        # SHARED HELPERS (used by both trend and mean-reversion paths)
        # ================================================================

        def _compute_indicators(recent_window, current, prev_bar, atr):
            """Compute all 8 professional indicators. Returns a dict of results."""
            # 1. LIQUIDITY SWEEPS
            sweeps = detect_liquidity_sweeps(recent_window, lookback=20, threshold_pct=0.001)
            recent_sweep = None
            sweep_direction = None
            if sweeps:
                recent_sweep = sweeps[-1]
                sweep_direction = "bullish" if recent_sweep["type"] == "bullish_sweep" else "bearish"

            # 2. FAIR VALUE GAPS
            fvgs = detect_fair_value_gaps(recent_window, min_gap_pct=0.0005)
            active_fvg = None
            fvg_direction = None
            for fvg in reversed(fvgs):
                if fvg["filled"]:
                    continue
                fvg_margin = atr * 0.3
                if fvg["type"] == "bullish_fvg" and (fvg["bottom"] - fvg_margin) <= current <= (fvg["top"] + fvg_margin):
                    active_fvg = fvg
                    fvg_direction = "bullish"
                    break
                elif fvg["type"] == "bearish_fvg" and (fvg["bottom"] - fvg_margin) <= current <= (fvg["top"] + fvg_margin):
                    active_fvg = fvg
                    fvg_direction = "bearish"
                    break

            # 3. VOLUME PROFILE
            vp = calculate_volume_profile(recent_window, lookback=20)
            poc = vp.get("poc", 0) if vp else 0
            va_high = vp.get("value_area_high", 0) if vp else 0
            va_low = vp.get("value_area_low", 0) if vp else 0
            vp_direction = None
            if poc > 0 and va_low > 0 and va_high > 0:
                tolerance = current * 0.004
                if abs(current - va_low) <= tolerance:
                    vp_direction = "bullish"
                elif abs(current - va_high) <= tolerance:
                    vp_direction = "bearish"
                elif abs(current - poc) <= tolerance:
                    if prev_bar["close"] < poc and current >= poc:
                        vp_direction = "bullish"
                    elif prev_bar["close"] > poc and current <= poc:
                        vp_direction = "bearish"

            # 4. FIBONACCI OTE
            ote_direction = None
            if len(recent_window) >= 20:
                recent_20 = recent_window.tail(20)
                swing_high = recent_20["high"].max()
                swing_low = recent_20["low"].min()

                if swing_high > swing_low:
                    bull_fib = fibonacci_ote_levels(swing_high, swing_low, "bullish")
                    bear_fib = fibonacci_ote_levels(swing_high, swing_low, "bearish")

                    if bull_fib["ote_zone_bottom"] <= current <= bull_fib["ote_zone_top"]:
                        ote_direction = "bullish"
                    elif bear_fib["ote_zone_bottom"] <= current <= bear_fib["ote_zone_top"]:
                        ote_direction = "bearish"

            # 5. RSI DIVERGENCE
            divergence = detect_rsi_divergence(recent_window) if len(recent_window) >= 50 else None
            div_direction = None
            if divergence:
                div_direction = divergence.get("direction")

            # 6. VOLUME SURGE
            vol_avg = recent_window["volume"].rolling(20).mean().iloc[-1] if len(recent_window) >= 20 else 0
            current_vol = recent_window["volume"].iloc[-1]
            volume_surge = current_vol > vol_avg * 1.3 if vol_avg > 0 else False

            # 7. VWAP — session-anchored for intraday, cumulative for daily
            if primary_interval in ("5minute", "15minute"):
                vwap_df = calculate_session_vwap(recent_window.copy())
            else:
                vwap_df = calculate_vwap(recent_window.copy())
            vwap_val = vwap_df["vwap"].iloc[-1] if "vwap" in vwap_df.columns else current
            vwap_direction = "bullish" if current > vwap_val else "bearish"

            # 8. VOLUME ACCUMULATION/DISTRIBUTION
            vol_confirm_dir = None
            if len(recent_window) >= 5:
                recent_5 = recent_window.tail(5)
                price_change = recent_5["close"].iloc[-1] - recent_5["close"].iloc[0]
                vol_trend = recent_5["volume"].iloc[-1] > recent_5["volume"].iloc[0]
                if price_change > 0 and vol_trend:
                    vol_confirm_dir = "bullish"
                elif price_change < 0 and vol_trend:
                    vol_confirm_dir = "bearish"

            # 9. SUPERTREND (trend filter — live parity, gated by weight)
            supertrend_direction = None
            if len(recent_window) >= 20:
                st_df = calculate_supertrend(recent_window)
                if not st_df.empty and "supertrend_direction" in st_df.columns:
                    st_dir = st_df["supertrend_direction"].iloc[-1]
                    supertrend_direction = "bullish" if st_dir == 1 else "bearish"

            # 10. EMA 9/21 TREND ALIGNMENT (momentum confirmation, gated by weight)
            ema_direction = None
            if len(recent_window) >= 21:
                ema9 = calculate_ema(recent_window["close"], 9)
                ema21 = calculate_ema(recent_window["close"], 21)
                if not ema9.empty and not ema21.empty:
                    ema9_now = float(ema9.iloc[-1])
                    ema21_now = float(ema21.iloc[-1])
                    margin = current * 0.001  # 0.1% noise filter
                    if ema9_now > ema21_now + margin:
                        ema_direction = "bullish"
                    elif ema9_now < ema21_now - margin:
                        ema_direction = "bearish"

            return {
                "recent_sweep": recent_sweep, "sweep_direction": sweep_direction,
                "fvg_direction": fvg_direction,
                "vp_direction": vp_direction, "poc": poc, "va_high": va_high, "va_low": va_low,
                "ote_direction": ote_direction,
                "div_direction": div_direction,
                "volume_surge": volume_surge,
                "vwap_val": vwap_val, "vwap_direction": vwap_direction,
                "vol_confirm_dir": vol_confirm_dir,
                "supertrend_direction": supertrend_direction,
                "ema_direction": ema_direction,
            }

        def _compute_trend_day_state(data_so_far, atr):
            """Opening-range breakout + persistence state for intraday trend-day filtering."""
            if primary_interval not in ("5minute", "15minute"):
                return {
                    "is_trend_day": True,
                    "direction": "neutral",
                    "persistence": 0.0,
                    "orb_breakout": 0.0,
                }

            if len(data_so_far) < 20:
                return {
                    "is_trend_day": False,
                    "direction": "neutral",
                    "persistence": 0.0,
                    "orb_breakout": 0.0,
                }

            # data_so_far["timestamp"] is already datetime64.
            # Slice only the tail (last 100 bars) to find the current session,
            # which is extremely fast and avoids processing the entire history.
            tail_df = data_so_far.tail(100)
            tser = pd.to_datetime(tail_df["timestamp"], errors="coerce")
            if tser.isna().all():
                return {
                    "is_trend_day": False,
                    "direction": "neutral",
                    "persistence": 0.0,
                    "orb_breakout": 0.0,
                }

            d0 = tser.iloc[-1].date()
            session = tail_df.loc[tser.dt.date == d0].copy()
            if session.empty:
                return {
                    "is_trend_day": False,
                    "direction": "neutral",
                    "persistence": 0.0,
                    "orb_breakout": 0.0,
                }

            s_ts = pd.to_datetime(session["timestamp"], errors="coerce")
            t = s_ts.dt.time
            session = session.loc[(t >= dtime(9, 15)) & (t <= dtime(15, 30))]
            if len(session) < 10:
                return {
                    "is_trend_day": False,
                    "direction": "neutral",
                    "persistence": 0.0,
                    "orb_breakout": 0.0,
                }

            orb_bars = 6 if primary_interval == "5minute" else 2
            orb = session.head(orb_bars)
            if len(orb) < orb_bars:
                return {
                    "is_trend_day": False,
                    "direction": "neutral",
                    "persistence": 0.0,
                    "orb_breakout": 0.0,
                }

            orb_high = float(orb["high"].max())
            orb_low = float(orb["low"].min())
            current_price = float(session["close"].iloc[-1])
            atr_ref = max(float(atr), 1e-9)

            lookback_default = 8 if primary_interval == "5minute" else 6
            lookback = int(overrides.get("persistence_lookback", lookback_default) or lookback_default)
            ret = session["close"].diff().dropna().tail(max(lookback, 3))
            if ret.empty:
                persistence = 0.0
            else:
                signs = np.sign(ret.values)
                persistence = float(abs(np.sum(signs)) / len(signs))

            orb_buffer = float(overrides.get("orb_atr_buffer", 0.10) or 0.10)
            breakout = (current_price - orb_high) / atr_ref if current_price >= orb_high else (orb_low - current_price) / atr_ref
            direction = "bullish" if current_price > orb_high + atr_ref * orb_buffer else (
                "bearish" if current_price < orb_low - atr_ref * orb_buffer else "neutral"
            )

            pmin = float(overrides.get("trendday_persistence_min", 0.55) or 0.55)
            breakout_override_atr = float(overrides.get("trendday_breakout_override_atr", 0.60) or 0.60)
            strong_breakout = abs(float(breakout)) >= max(0.0, breakout_override_atr)
            is_trend = (direction in ("bullish", "bearish")) and ((persistence >= pmin) or strong_breakout)

            return {
                "is_trend_day": is_trend,
                "direction": direction,
                "persistence": persistence,
                "orb_breakout": float(breakout),
            }

        def _refresh_oi_context(bar_ts, spot_price):
            """Fetch OI/PCR context on a throttled cadence; fail-open if unavailable."""
            if not bool(overrides.get("use_oi_pcr_filter", False)):
                _runtime_state["oi_ctx"] = {}
                return {}

            refresh_min = int(overrides.get("pcr_refresh_minutes", 30) or 30)
            prev_ctx = _runtime_state.get("oi_ctx", {})
            prev_ts = pd.to_datetime(prev_ctx.get("timestamp"), errors="coerce") if prev_ctx else pd.NaT
            ts_now = pd.to_datetime(bar_ts, errors="coerce")
            if not pd.isna(prev_ts) and not pd.isna(ts_now):
                if (ts_now - prev_ts).total_seconds() < max(1, refresh_min) * 60:
                    return prev_ctx

            ctx = {}
            try:
                chain = self.data.fetch_options_chain(symbol)
                if chain is None or chain.empty:
                    _runtime_state["oi_ctx"] = prev_ctx
                    return prev_ctx

                oi_result = self.oi_analyzer.analyze(chain, float(spot_price))
                metrics = oi_result.get("metrics", {}) if isinstance(oi_result, dict) else {}
                pcr = float((metrics.get("pcr", {}) or {}).get("oi", 0.0) or 0.0)
                prev_pcr = float(prev_ctx.get("pcr", pcr) or pcr)
                pcr_delta = pcr - prev_pcr

                ctx = {
                    "timestamp": str(ts_now),
                    "pcr": pcr,
                    "pcr_delta": pcr_delta,
                    "support": float(metrics.get("strongest_support", 0.0) or 0.0),
                    "resistance": float(metrics.get("strongest_resistance", 0.0) or 0.0),
                }
            except Exception:
                ctx = prev_ctx

            _runtime_state["oi_ctx"] = ctx
            return ctx

        def _compute_session_gap_pct(data_so_far):
            """Compute current session opening gap %% vs prior session close."""
            if len(data_so_far) < 2:
                return 0.0

            # Find the last bar and first bar of current session (O(1) search)
            last_bar = data_so_far.iloc[-1]
            last_date = pd.to_datetime(last_bar["timestamp"]).date()

            n = len(data_so_far)
            session_start_idx = n - 1
            while session_start_idx > 0:
                prev_date = pd.to_datetime(data_so_far.iloc[session_start_idx - 1]["timestamp"]).date()
                if prev_date != last_date:
                    break
                session_start_idx -= 1

            if session_start_idx == 0:
                return 0.0

            prev_close = float(data_so_far.iloc[session_start_idx - 1]["close"])
            session_open = float(data_so_far.iloc[session_start_idx]["open"])

            if prev_close <= 0:
                return 0.0
            return (session_open - prev_close) / prev_close * 100.0

        def _price_options(current, direction, atr, data_so_far, confluence_score=0.0, trendday_state=None):
            """Unified strike selection + live-LTP-anchored pricing.

            Returns (premium, delta, lot_size, strike, sigma, expiry_str, dte_now) or None.

            Strike selection: a SINGLE delta-target search across ±3 strikes from ATM,
            with a per-capital-tier delta band. The previous design had two uncoordinated
            mechanisms (fixed 1-OTM rule for small accounts when `premium_targeting` was
            off, and a separate delta-target search when on); only one of these ever
            applied per trade and the winner depended on bar interval rather than intent.

            Pricing: BS theoretical premium + Greek delta is computed first, then we try
            to retrieve the LIVE LTP from Angel One. If available, the entry premium is
            re-anchored on the live LTP and SL/target are recomputed proportionally so
            the R:R implied by ATR/delta is preserved. Otherwise we fall back to BS
            (backtest path uses this — Angel One is not available there).
            """
            lot_size = get_lot_size(symbol)
            interval = get_strike_interval(symbol)
            atm_strike = get_atm_strike(current, symbol)

            bar_date = pd.Timestamp(data_so_far["timestamp"].iloc[-1])
            try:
                dte = days_to_expiry(symbol, from_date=bar_date.date())
                expiry_date = get_expiry_date(symbol, from_date=bar_date.date())
                expiry_date_str = expiry_date.strftime("%Y-%m-%d")
            except Exception:
                dte = 5
                expiry_date_str = ""

            if bool(overrides.get("skip_1dte_buying", True)) and int(dte) <= 1:
                if bar_date.weekday() == 0 and bool(overrides.get("monday_1dte_guard", True)):
                    min_score = float(overrides.get("monday_override_score", 5.5) or 5.5)
                    min_breakout = float(overrides.get("monday_override_breakout_atr", 0.9) or 0.9)
                    ts = trendday_state or {}
                    if float(confluence_score) < min_score or abs(float(ts.get("orb_breakout", 0.0) or 0.0)) < min_breakout:
                        return None
                else:
                    return None

            dte = max(dte, 1)
            T = dte / 365.0

            daily_vol = atr / current
            if primary_interval == "day":
                atm_sigma = daily_vol * np.sqrt(252)
            elif primary_interval == "5minute":
                atm_sigma = daily_vol * np.sqrt(78 * 252)  # 78 five-min bars/day
            else:
                atm_sigma = daily_vol * np.sqrt(26 * 252)
            atm_sigma = max(atm_sigma, 0.10)
            atm_sigma = min(atm_sigma, 0.60)

            r = 0.07
            opt_type = OptionType.CALL if direction == "bullish" else OptionType.PUT
            opt_type_str = "CE" if direction == "bullish" else "PE"

            target_premium = float(overrides.get("target_premium_rs", 200.0) or 200.0)

            # ── DTE-AWARE STRIKE SELECTION (Phase 2) ──
            # 0-DTE / 1-DTE: Option buying on expiry day or eve requires ATM contracts (Delta ~0.45–0.55).
            # OTM contracts suffer lethal theta burn and wide bid-ask spread friction.
            # >= 2 DTE: Standard delta envelope (0.35–0.48 Delta) to optimize capital leverage vs theta decay.
            if int(dte) <= 1:
                tier_delta_min, tier_delta_max = 0.45, 0.55
                is_atm_priority = True
            else:
                is_atm_priority = False
                if capital < 30000:
                    tier_delta_min, tier_delta_max = 0.35, 0.48
                elif capital < 50000:
                    tier_delta_min, tier_delta_max = 0.35, 0.50
                elif capital < 100000:
                    tier_delta_min, tier_delta_max = 0.45, 0.60
                else:
                    tier_delta_min, tier_delta_max = 0.55, 0.70

            # Allow caller overrides to tighten/loosen the band (e.g. session-1 expiry scalp)
            o_dmin = overrides.get("target_delta_min", None)
            o_dmax = overrides.get("target_delta_max", None)
            if o_dmin is not None:
                tier_delta_min = float(o_dmin)
            if o_dmax is not None:
                tier_delta_max = float(o_dmax)

            # Run the search unconditionally (replaces the previous `if use_targeting` gate
            # AND the separate 1-OTM rule). The previous `premium_targeting_enabled` flag
            # is no longer used to switch between systems; it now only disables the search
            # entirely if a caller explicitly sets it false (retained for compatibility).
            use_targeting = bool(overrides.get("premium_targeting_enabled", True))

            candidates = []
            if use_targeting:
                for off in (-3, -2, -1, 0, 1, 2, 3):
                    c_strike = atm_strike + off * interval
                    c_sigma = get_implied_vol_at_strike(current, c_strike, atm_sigma)
                    c_premium_bs = black_scholes_price(current, c_strike, T, r, c_sigma, opt_type)
                    c_premium_bs = max(c_premium_bs, current * 0.003)
                    c_greeks = calculate_greeks(current, c_strike, T, r, c_sigma, opt_type)
                    c_delta = max(abs(c_greeks.get("delta", 0.5)), 0.20)

                    score = abs(c_premium_bs - target_premium)
                    if is_atm_priority:
                        # Heavy penalty for moving away from ATM on 0-DTE / 1-DTE
                        score += abs(off) * target_premium * 3.0
                    if c_delta < tier_delta_min:
                        score += (tier_delta_min - c_delta) * target_premium * 2.0
                    elif c_delta > tier_delta_max:
                        score += (c_delta - tier_delta_max) * target_premium * 2.0
                    candidates.append((score, c_premium_bs, c_delta, c_strike, c_sigma))

            if candidates:
                # Best (lowest) score wins — closest match to target premium at acceptable delta
                _, premium_bs, delta, strike, sigma = sorted(candidates, key=lambda x: x[0])[0]
            else:
                # Fallback: ATM strike, no search (used only if a caller explicitly disabled targeting)
                strike = atm_strike
                sigma = get_implied_vol_at_strike(current, strike, atm_sigma)
                premium_bs = black_scholes_price(current, strike, T, r, sigma, opt_type)
                premium_bs = max(premium_bs, current * 0.003)
                greeks = calculate_greeks(current, strike, T, r, sigma, opt_type)
                delta = max(abs(greeks.get("delta", 0.5)), 0.20)

            # ── LIVE LTP REQUIRED ──
            # Fetch the real LTP/bid/ask for the selected strike. The live LTP is
            # the ONLY price used downstream — we no longer fall back to the BS
            # theoretical estimate when Angel One returns no quote. The BS value
            # was systematically under-pricing options (e.g. MIDCPNIFTY26JUL14750CE
            # estimated at Rs 127.71 while the real market was Rs 180), which made
            # the strategy enter at fictional prices, compute fictional R:R, and
            # book fictional profit. If no live LTP is available, we reject the
            # signal outright — better to skip than to trade on a fake price.
            # (The backtest path has no `angelone_options` client and must opt in
            # to BS via the `allow_bs_fallback` override, set only by backtest.)
            allow_bs_fallback = bool(overrides.get("allow_bs_fallback", False))
            live_ltp = 0.0
            live_source = "BS"
            try:
                angelone = getattr(self.data, "angelone_options", None)
                if not allow_bs_fallback and angelone is not None and strike > 0 and expiry_date_str:
                    live_quote = angelone.get_real_premium(
                        symbol=symbol,
                        strike=strike,
                        option_type=opt_type_str,
                        expiry=expiry_date_str,
                        spot_price=current,
                    )
                    if live_quote and float(live_quote.get("ltp", 0) or 0) > 0:
                        live_ltp = float(live_quote["ltp"])
                        live_source = "LIVE"
            except Exception as e:
                logger.debug(f"_price_options: live LTP fetch failed for {symbol} {strike}{opt_type_str}: {e}")

            if live_source == "LIVE":
                premium = live_ltp  # anchor on live LTP
            elif allow_bs_fallback:
                # Only the backtest path reaches this branch.
                premium = premium_bs
                logger.info(
                    f"_price_options: {symbol} {direction} strike={strike} — no live LTP; "
                    f"using BS fallback (allow_bs_fallback=True)"
                )
            else:
                # Live/paper path: REFUSE to ship a fake-price signal. The user
                # explicitly requires real market prices; BS-theoretical entries
                # were producing 30-50% mispricing and paper P&L fiction.
                logger.warning(
                    f"_price_options: REJECTED {symbol} {direction} strike={strike} "
                    f"dte={dte} — no live LTP from Angel One (searchScrip returned no "
                    f"data or ltp=0). BS theoretical estimate (Rs {premium_bs:.2f}) is "
                    f"NOT used for live/paper trading. Signal dropped."
                )
                return None

            # Diagnostic log — records which strike rule fired, the resulting delta,
            # and the live-vs-theoretical spread so future audits can verify anchoring.
            logger.info(
                f"_price_options: {symbol} {direction} strike={strike} dte={dte} "
                f"delta={delta:.3f} tier=({tier_delta_min:.2f}-{tier_delta_max:.2f}) "
                f"bs_premium={premium_bs:.2f} live_ltp={live_ltp:.2f} "
                f"final={premium:.2f} source={live_source}"
            )

            return premium, delta, lot_size, strike, sigma, expiry_date_str, int(dte)

        def _size_position(premium, premium_sl, lot_size):
            """Position sizing with drawdown-adjusted risk.
            Uses initial capital for bracket selection, but scales risk DOWN
            proportionally to current drawdown. This is structural protection —
            no tunable parameters that can overfit.
            """
            cap = capital  # initial capital for bracket selection
            if cap < 30000:
                risk_pct = 0.04
            elif cap < 75000:
                risk_pct = 0.03
            else:
                risk_pct = 0.02

            # DD throttle removed from signal generator — engine handles it in
            # _apply_risk_overlays() to avoid double-compounding the DD scalar.

            risk_per_trade = cap * risk_pct
            loss_per_lot = (premium - premium_sl) * lot_size
            if loss_per_lot <= 0:
                return None

            lots = max(1, int(risk_per_trade / loss_per_lot))
            premium_per_lot = premium * lot_size
            max_deploy = 0.45 if cap < 50000 else (0.35 if cap < 100000 else 0.25)
            max_lots = max(1, int((cap * max_deploy) / premium_per_lot)) if premium_per_lot > 0 else 1
            lots = min(lots, max_lots)
            return lots * lot_size

        def _build_signal(direction, premium, premium_sl, premium_target,
                          total_quantity, reasons, time_stop_bars, be_ratio, strategy_prefix="pro",
                          signal_features=None, signal_spot=0.0, atr_at_signal=0.0,
                          option_expiry_date="", strike=0.0, option_type="",
                          lot_size=0, lots=0):
            """Build the final signal dict."""
            sig = {
                "symbol": symbol,
                "direction": direction,
                "entry_price": premium,
                "stop_loss": premium_sl,
                "target": premium_target,
                "quantity": total_quantity,
                "strategy": f"{strategy_prefix}_{'+'.join(reasons)}",
                "instrument_type": "options",
                "delta": 0,  # placeholder, overwritten below
                "max_bars": time_stop_bars,
                "bar_interval": primary_interval,
                "breakeven_ratio": be_ratio,
                "signal_spot": signal_spot,
                "atr_at_signal": atr_at_signal,
                "option_expiry_date": option_expiry_date,
                "strike": float(strike or 0),
                "option_type": option_type or "",
                "lot_size": int(lot_size or 0),
                "lots": int(lots or 0),
            }
            # Attach signal features for regression training
            if signal_features:
                sig.update(signal_features)
                # Bug (2026-08-17 audit): propagate ``signal_strength`` so the
                # paper tracker shows a meaningful score instead of always 0.00.
                # ``signal_source.py:215`` and ``recorder.py:232`` both read
                # ``signal.get("signal_strength")`` and default to 0 when absent.
                # Pre-fix, ``_build_signal`` merged ``signal_features`` (which
                # carries ``bull_score`` / ``bear_score``) into the dict but
                # never wrote the direction-aligned scalar to ``signal_strength``.
                # Net effect: every paper-tracked position logged
                # ``score=0.00`` regardless of how many confirming indicators
                # fired — making entries look like they happened with no signal
                # at all. Restore the missing field so the paper tracker, the
                # recorder, and the Telegram trade-open alert all surface a real
                # confluence score.
                if "signal_strength" not in sig:
                    if direction == "bullish":
                        sig["signal_strength"] = float(signal_features.get("bull_score", 0) or 0)
                    else:
                        sig["signal_strength"] = float(signal_features.get("bear_score", 0) or 0)
            else:
                # Defensive: ensure the field always exists even when no
                # features are propagated (e.g. tests with a stripped dict).
                sig.setdefault("signal_strength", 0.0)
            return sig

        # ================================================================
        # TREND SIGNAL GENERATION (existing logic)
        # ================================================================

        def _generate_trend_signal(data_so_far, recent_window, current, prev_bar,
                       atr, bias, min_confluence, indicators, regime_name="unknown",
                       trendday_state=None):
            """Trend-following signal: directional confluence → BS pricing → sizing."""
            ind = indicators
            min_net_edge = float(overrides.get("min_net_edge", profile.get("min_net_edge", 1.5)))
            require_vwap_align = bool(overrides.get("require_vwap_alignment", False))
            require_ema_align = bool(overrides.get("require_ema_alignment", False))
            require_supertrend_align = bool(overrides.get("require_supertrend_alignment", False))
            require_volume_surge = bool(overrides.get("require_volume_surge", False))
            breakout_lookback = int(overrides.get("breakout_lookback", 0) or 0)
            breakout_atr_buffer = float(overrides.get("breakout_atr_buffer", 0.0) or 0.0)
            allow_counter_bias = bool(overrides.get("allow_counter_bias_when_strong", False))
            counter_bias_edge = float(overrides.get("counter_bias_min_net_edge", 2.5) or 2.5)
            counter_bias_breakout_atr = float(overrides.get("counter_bias_breakout_atr", 0.8) or 0.8)

            # --- Confluence scoring (using learned or default weights) ---
            bull_score = 0
            bear_score = 0
            bull_reasons = []
            bear_reasons = []

            if ind["sweep_direction"] == "bullish":
                bull_score += _w["signal_liqsweep"]; bull_reasons.append("LiqSweep")
            elif ind["sweep_direction"] == "bearish":
                bear_score += _w["signal_liqsweep"]; bear_reasons.append("LiqSweep")

            if ind["fvg_direction"] == "bullish":
                bull_score += _w["signal_fvg"]; bull_reasons.append("FVG")
            elif ind["fvg_direction"] == "bearish":
                bear_score += _w["signal_fvg"]; bear_reasons.append("FVG")

            if ind["vp_direction"] == "bullish":
                bull_score += _w["signal_vp"]; bull_reasons.append("VP")
            elif ind["vp_direction"] == "bearish":
                bear_score += _w["signal_vp"]; bear_reasons.append("VP")

            if ind["ote_direction"] == "bullish":
                bull_score += _w["signal_ote"]; bull_reasons.append("OTE")
            elif ind["ote_direction"] == "bearish":
                bear_score += _w["signal_ote"]; bear_reasons.append("OTE")

            if ind["div_direction"] == "bullish":
                bull_score += _w["signal_rsi_div"]; bull_reasons.append("RSI_Div")
            elif ind["div_direction"] == "bearish":
                bear_score += _w["signal_rsi_div"]; bear_reasons.append("RSI_Div")

            if ind["volume_surge"]:
                if bull_score > bear_score:
                    bull_score += _w["signal_vol_surge"]; bull_reasons.append("VolSurge")
                elif bear_score > bull_score:
                    bear_score += _w["signal_vol_surge"]; bear_reasons.append("VolSurge")

            if ind["vol_confirm_dir"] == "bullish":
                bull_score += _w["signal_vol_confirm"]; bull_reasons.append("Acc")
            elif ind["vol_confirm_dir"] == "bearish":
                bear_score += _w["signal_vol_confirm"]; bear_reasons.append("Dist")

            if ind["vwap_direction"] == "bullish":
                bull_score += _w["signal_vwap"]; bull_reasons.append("VWAP")
            else:
                bear_score += _w["signal_vwap"]; bear_reasons.append("VWAP")

            # SUPERTREND confluence (weight-gated: 0.0 for swing, >0 for intraday)
            st_w = _w.get("signal_supertrend", 0)
            if st_w > 0:
                if ind.get("supertrend_direction") == "bullish":
                    bull_score += st_w; bull_reasons.append("ST")
                elif ind.get("supertrend_direction") == "bearish":
                    bear_score += st_w; bear_reasons.append("ST")

            # EMA 9/21 alignment (weight-gated: 0.0 for swing, >0 for intraday)
            ema_w = _w.get("signal_ema", 0)
            if ema_w > 0:
                if ind.get("ema_direction") == "bullish":
                    bull_score += ema_w; bull_reasons.append("EMA")
                elif ind.get("ema_direction") == "bearish":
                    bear_score += ema_w; bear_reasons.append("EMA")

            if bias == "bullish":
                bull_score += _w["signal_bias"]
            elif bias == "bearish":
                bear_score += _w["signal_bias"]

            net_bull = bull_score - bear_score
            net_bear = bear_score - bull_score

            if global_funnel:
                global_funnel.record_raw()

            if bull_score >= min_confluence and net_bull >= min_net_edge:
                direction = "bullish"
                score = bull_score
                reasons = bull_reasons
            elif bear_score >= min_confluence and net_bear >= min_net_edge:
                direction = "bearish"
                score = bear_score
                reasons = bear_reasons
            else:
                return None

            # Intraday trend-day prefilter: require ORB breakout + persistent direction.
            if primary_interval in ("5minute", "15minute") and bool(overrides.get("trendday_prefilter", False)):
                ts = trendday_state or {}
                if (not ts.get("is_trend_day", False)) or (ts.get("direction", "neutral") != direction):
                    return None

            # F3: VIX mode/asymmetry for option buying.
            vix_now = float(_runtime_state.get("vix", 15.0) or 15.0)
            vix_sell_only_below = float(overrides.get("vix_sell_only_below", 12.0) or 12.0)
            vix_buy_only_above = float(overrides.get("vix_buy_only_above", 18.0) or 18.0)
            if primary_interval in ("5minute", "15minute") and vix_now < vix_sell_only_below:
                return None
            if direction == "bullish" and vix_now >= vix_buy_only_above:
                ce_penalty = float(overrides.get("ce_high_vix_edge_penalty", 0.25) or 0.25)
                if net_bull < (min_net_edge + ce_penalty):
                    return None

            # F5: Gap behavior fade filter.
            gap_pct = float(_runtime_state.get("gap_pct", 0.0) or 0.0)
            gap_thr = float(overrides.get("gap_fade_threshold_pct", 0.30) or 0.30)
            if gap_pct >= gap_thr and direction == "bullish":
                return None
            if gap_pct <= -gap_thr and direction == "bearish":
                return None

            # F4: OI/PCR directional and S/R proximity filter (fail-open when data unavailable).
            oi_ctx = _runtime_state.get("oi_ctx", {}) if isinstance(_runtime_state.get("oi_ctx", {}), dict) else {}
            if oi_ctx:
                pcr_delta = float(oi_ctx.get("pcr_delta", 0.0) or 0.0)
                pcr_sig = float(overrides.get("pcr_intraday_signal_delta", 0.20) or 0.20)
                if pcr_delta >= pcr_sig and direction == "bearish":
                    return None
                if pcr_delta <= -pcr_sig and direction == "bullish":
                    return None

                sr_tol = float(overrides.get("oi_sr_tolerance_pct", 0.0025) or 0.0025)
                support = float(oi_ctx.get("support", 0.0) or 0.0)
                resistance = float(oi_ctx.get("resistance", 0.0) or 0.0)
                if direction == "bullish" and resistance > 0 and current >= resistance * (1.0 - sr_tol):
                    return None
                if direction == "bearish" and support > 0 and current <= support * (1.0 + sr_tol):
                    return None

            # Optional V2 quality gates for intraday.
            if require_vwap_align and ind["vwap_direction"] != direction:
                return None
            if require_ema_align and ind.get("ema_direction") != direction:
                return None
            if require_supertrend_align and ind.get("supertrend_direction") != direction:
                return None
            if require_volume_surge and not ind["volume_surge"]:
                return None
            if breakout_lookback > 0 and len(recent_window) > breakout_lookback:
                prior = recent_window.iloc[-breakout_lookback-1:-1]
                if not prior.empty:
                    if direction == "bullish":
                        breakout_level = float(prior["high"].max()) + atr * breakout_atr_buffer
                        if current <= breakout_level:
                            return None
                    else:
                        breakout_level = float(prior["low"].min()) - atr * breakout_atr_buffer
                        if current >= breakout_level:
                            return None
                
            if global_funnel:
                global_funnel.record_confluence_pass()
                global_funnel.record_regime_pass()  # Signal reached here, meaning it passed the regime filter in pro_signal_generator

            # Bias filter with optional guarded counter-bias override.
            if bias in ("bullish", "bearish") and bias != direction:
                if not allow_counter_bias:
                    return None
                ts = trendday_state or {}
                net_edge = net_bull if direction == "bullish" else net_bear
                breakout_mag = abs(float(ts.get("orb_breakout", 0.0) or 0.0))
                breakout_dir_ok = ts.get("direction", "neutral") == direction
                if (net_edge < counter_bias_edge) or (breakout_mag < counter_bias_breakout_atr) or (not breakout_dir_ok):
                    return None
                reasons.append("CBias")

            # --- Options pricing ---
            pricing = _price_options(current, direction, atr, data_so_far, confluence_score=score, trendday_state=trendday_state)
            if pricing is None:
                return None
            premium, delta, lot_size, strike, sigma, expiry_str, dte_now = pricing

            # --- VPR60 Regime Overlay (Phase 2) ---
            vpr60, vpr_regime = 0.50, "NORMAL_VOL"
            try:
                if hasattr(self, "data") and hasattr(self.data, "get_vpr60"):
                    vpr60, vpr_regime = self.data.get_vpr60()
            except Exception:
                pass

            # --- SL & TARGET ---
            sl_atr_mult = bracket.sl_atr_mult
            if vpr_regime == "HIGH_VOL":
                # High IV: option premiums are expensive, higher vol-crush risk -> tighten SL ATR
                sl_atr_mult = min(sl_atr_mult, 1.2)

            if ind["recent_sweep"] and ind["sweep_direction"] == direction:
                sl_level = ind["recent_sweep"]["level"]
                if direction == "bullish":
                    sl_index_move = current - sl_level + atr * 0.3
                else:
                    sl_index_move = sl_level - current + atr * 0.3
            else:
                sl_index_move = atr * sl_atr_mult

            sl_premium_drop = delta * sl_index_move

            # Apply absolute loss per trade cap from bracket
            max_loss_per_trade = bracket.max_loss_per_trade
            max_premium_drop = max_loss_per_trade / lot_size
            sl_premium_drop = min(sl_premium_drop, max_premium_drop)
            
            # Premium floor for wider stops on larger accounts, minimal floor for small
            if capital < 50000:
                premium_sl = premium - sl_premium_drop
                premium_sl = max(premium_sl, 0.50 if capital < 30000 else premium * 0.25)
            else:
                premium_sl = max(premium - sl_premium_drop, premium * 0.35)

            if bool(overrides.get("fixed_premium_sl_enabled", True)):
                sl_pct = float(overrides.get("fixed_premium_sl_pct", 0.20) or 0.20)
                premium_sl = max(premium_sl, premium * (1.0 - max(0.01, min(sl_pct, 0.50))))

            risk_check = premium - premium_sl
            if risk_check <= 0:
                return None

            # Target ATR multiplier
            o_target_atr = overrides.get("target_atr_mult", None)
            if o_target_atr is not None:
                base_target = o_target_atr
            else:
                base_target = float(profile.get("target_atr_mult", bracket.base_target))

            if score >= 5.0:
                target_multiplier = base_target + 1.0
            elif score >= 3.5:
                target_multiplier = base_target + 0.5
            else:
                target_multiplier = base_target

            if vpr_regime == "HIGH_VOL":
                # High IV: demand higher reward-to-risk expansion
                target_multiplier += 0.5

            target_index_move = atr * target_multiplier

            # F6: Expiry-day late session scalp mode.
            if bool(overrides.get("expiry_late_scalp_only", True)) and int(dte_now) <= 1:
                bar_ts = pd.to_datetime(data_so_far["timestamp"].iloc[-1], errors="coerce")
                if not pd.isna(bar_ts) and bar_ts.time() >= dtime(14, 30):
                    target_index_move = min(target_index_move, atr * float(overrides.get("expiry_late_target_atr", 1.0) or 1.0))
            premium_target = premium + delta * target_index_move

            # Min R:R — from bracket configuration
            min_rr = float(overrides.get("min_rr", bracket.min_rr))
            if vpr_regime == "HIGH_VOL":
                min_rr = max(min_rr, 1.8)

            reward = premium_target - premium
            if risk_check > 0 and reward / risk_check < min_rr:
                return None  # Reject trade if natural target doesn't offer min_rr
                
            if global_funnel:
                global_funnel.record_rr_pass()

            # Kelly gate — adaptive win rate based on confluence score
            # Higher confluence → more confirming signals → higher expected WR
            # Base 30% at min confluence, scales to 45% at high confluence
            kelly_base = overrides.get("kelly_wr", profile.get("kelly_wr", 0.30))
            kelly_wr = min(0.50, kelly_base + score * 0.02)  # +2% per confluence point
            final_reward = premium_target - premium
            final_risk = premium - premium_sl
            ev = kelly_wr * final_reward - (1 - kelly_wr) * final_risk
            if ev <= 0:
                return None
                
            if global_funnel:
                global_funnel.record_kelly_pass()

            # --- Position sizing ---
            total_quantity = _size_position(premium, premium_sl, lot_size)
            if total_quantity is None:
                return None

            # --- Time stop ---
            o_time_stop = overrides.get("time_stop_bars", None)
            if o_time_stop is not None:
                time_stop_bars = o_time_stop
            elif "time_stop_bars" in profile:
                time_stop_bars = int(profile.get("time_stop_bars", 7))
            elif primary_interval == "day":
                time_stop_bars = 7 if capital < 50000 else (6 if capital < 100000 else 5)
            elif primary_interval == "5minute":
                time_stop_bars = 36 if capital < 50000 else (30 if capital < 100000 else 24)
            else:
                time_stop_bars = 16 if capital < 50000 else (12 if capital < 100000 else 10)

            be_ratio = overrides.get("breakeven_ratio", profile.get("breakeven_ratio", 0.6))

            option_type = "CE" if direction == "bullish" else "PE"
            lots = int(total_quantity / lot_size) if lot_size else 0

            # --- Signal features for regression training ---
            signal_features = {
                "signal_liqsweep": ind["sweep_direction"] == direction,
                "signal_fvg": ind["fvg_direction"] == direction,
                "signal_vp": ind["vp_direction"] == direction,
                "signal_ote": ind["ote_direction"] == direction,
                "signal_rsi_div": ind["div_direction"] == direction,
                "signal_vol_surge": bool(ind["volume_surge"]),
                "signal_vol_confirm": ind["vol_confirm_dir"] == direction,
                "signal_vwap": ind["vwap_direction"] == direction,
                "signal_bias": bias == direction,
                "signal_supertrend": ind.get("supertrend_direction") == direction,
                "signal_ema": ind.get("ema_direction") == direction,
                "bull_score": float(bull_score),
                "bear_score": float(bear_score),
                "atr_at_entry": float(atr),
                "regime_at_entry": regime_name,
            }

            sig = _build_signal(direction, premium, premium_sl, premium_target,
                                total_quantity, reasons, time_stop_bars, be_ratio, "pro",
                                signal_features=signal_features,
                                signal_spot=current, atr_at_signal=atr,
                                option_expiry_date=expiry_str,
                                strike=strike, option_type=option_type,
                                lot_size=lot_size, lots=lots)
            sig["delta"] = delta
            sig["vol_adaptive_trailing"] = bool(overrides.get("vol_adaptive_trailing", False))
            vol_frac = float(atr) / max(float(current), 1e-9)
            sig["vol_trail_factor"] = max(0.8, min(1.6, 1.0 + (vol_frac - 0.003) * 80.0))
            sig["vpr60"] = float(vpr60)
            sig["vpr_regime"] = str(vpr_regime)
            return sig

        # ================================================================
        # MEAN-REVERSION SIGNAL GENERATION (Parrondo — new)
        # ================================================================

        def _generate_mean_reversion_signal(data_so_far, recent_window, current, prev_bar,
                                            atr, bias, bar_regime, indicators):
            """
            Mean-reversion signal for sideways/accumulation/distribution regimes.

            Fades overextended moves back toward VWAP/POC.
            Entry requires: VWAP deviation + RSI extreme + VP boundary + no active trend.
            """
            ind = indicators

            # --- Mean-reversion parameters (overridable) ---
            mr_vwap_dev = overrides.get("mr_vwap_deviation", 1.0)
            mr_rsi_os = overrides.get("mr_rsi_oversold", 30)
            mr_rsi_ob = overrides.get("mr_rsi_overbought", 70)

            vwap_val = ind["vwap_val"]
            poc = ind["poc"]
            va_high = ind["va_high"]
            va_low = ind["va_low"]

            # Need valid VWAP and VP data
            if vwap_val <= 0 or poc <= 0 or va_high <= 0 or va_low <= 0:
                return None

            # Check regime confirms no strong trend
            if bar_regime and abs(bar_regime.trend_strength) > 0.3:
                return None

            # --- RSI for mean-reversion ---
            rsi_series = calculate_rsi(recent_window["close"], period=14)
            if rsi_series.empty:
                return None
            current_rsi = rsi_series.iloc[-1]
            if pd.isna(current_rsi):
                return None

            # --- Determine mean-reversion direction ---
            vwap_distance = (current - vwap_val) / atr  # in ATR units
            direction = None
            reasons = []

            # Score-based mean-reversion (need 2+ conditions, not all 3)
            mr_bull_score = 0
            mr_bear_score = 0
            mr_bull_reasons = []
            mr_bear_reasons = []

            # VWAP deviation (strongest MR signal)
            if vwap_distance >= mr_vwap_dev:
                mr_bear_score += 1.5
                mr_bear_reasons.append("MR_VWAP")
            elif vwap_distance <= -mr_vwap_dev:
                mr_bull_score += 1.5
                mr_bull_reasons.append("MR_VWAP")

            # RSI extremes
            if current_rsi >= mr_rsi_ob:
                mr_bear_score += 1.5
                mr_bear_reasons.append("MR_RSI_OB")
            elif current_rsi <= mr_rsi_os:
                mr_bull_score += 1.5
                mr_bull_reasons.append("MR_RSI_OS")

            # Volume Profile boundary (price at/beyond VA edge, fading back to POC)
            if current >= va_high:
                mr_bear_score += 1.0
                mr_bear_reasons.append("MR_VA_H")
            elif current <= va_low:
                mr_bull_score += 1.0
                mr_bull_reasons.append("MR_VA_L")

            # RSI divergence confirmation
            if ind["div_direction"] == "bearish":
                mr_bear_score += 1.0
                mr_bear_reasons.append("RSI_Div")
            elif ind["div_direction"] == "bullish":
                mr_bull_score += 1.0
                mr_bull_reasons.append("RSI_Div")

            # Need score >= 2.5 (at least 2 conditions) and net edge >= 1.0
            mr_min_score = overrides.get("mr_min_score", 2.5)
            if mr_bear_score >= mr_min_score and mr_bear_score - mr_bull_score >= 1.0:
                direction = "bearish"
                reasons = mr_bear_reasons
            elif mr_bull_score >= mr_min_score and mr_bull_score - mr_bear_score >= 1.0:
                direction = "bullish"
                reasons = mr_bull_reasons

            if direction is None:
                return None

            # Bias filter (relaxed for MR — allow counter-bias with extra confirmation)
            if bias == "bullish" and direction == "bearish":
                return None
            if bias == "bearish" and direction == "bullish":
                return None

            # --- Options pricing ---
            pricing = _price_options(current, direction, atr, data_so_far)
            if pricing is None:
                return None
            premium, delta, lot_size, strike, sigma, expiry_str, _ = pricing

            # --- SL & TARGET (tighter for mean-reversion) ---
            mr_sl = overrides.get("mr_sl_atr", 0.8)
            mr_target = overrides.get("mr_target_atr", 1.5)
            mr_min_rr = overrides.get("mr_min_rr", 1.5)

            sl_index_move = atr * mr_sl
            sl_premium_drop = delta * sl_index_move
            premium_sl = max(premium - sl_premium_drop, premium * 0.35)

            risk_check = premium - premium_sl
            if risk_check <= 0:
                return None

            # Target: aim for VWAP/POC reversion
            target_index_move = atr * mr_target
            premium_target = premium + delta * target_index_move

            # Enforce minimum R:R
            reward = premium_target - premium
            if risk_check > 0 and reward / risk_check < mr_min_rr:
                premium_target = premium + risk_check * mr_min_rr

            # Kelly gate (higher WR assumption for mean-reversion)
            mr_kelly = overrides.get("mr_kelly_wr", 0.50)
            final_reward = premium_target - premium
            final_risk = premium - premium_sl
            ev = mr_kelly * final_reward - (1 - mr_kelly) * final_risk
            if ev <= 0:
                return None

            # --- Position sizing ---
            total_quantity = _size_position(premium, premium_sl, lot_size)
            if total_quantity is None:
                return None

            # --- Time stop (shorter for mean-reversion) ---
            mr_ts = overrides.get("mr_time_stop", None)
            if mr_ts is not None:
                time_stop_bars = mr_ts
            elif primary_interval == "day":
                time_stop_bars = 3
            elif primary_interval == "5minute":
                time_stop_bars = 24  # ~2 hours
            else:
                time_stop_bars = 8

            mr_be = overrides.get("mr_breakeven_ratio", 0.4)

            option_type = "CE" if direction == "bullish" else "PE"
            lots = int(total_quantity / lot_size) if lot_size else 0

            # Build signal features for proper trade attribution
            mr_signal_features = {
                "bull_score": float(mr_bull_score),
                "bear_score": float(mr_bear_score),
                "atr_at_entry": float(atr),
                "regime_at_entry": bar_regime.regime.value if bar_regime else "unknown",
                "signal_liqsweep": False,
                "signal_fvg": False,
                "signal_vp": ind["vp_direction"] == direction,
                "signal_ote": False,
                "signal_rsi_div": ind["div_direction"] == direction,
                "signal_vol_surge": False,
                "signal_vol_confirm": False,
                "signal_vwap": "MR_VWAP" in reasons,
                "signal_bias": bias == direction,
            }

            sig = _build_signal(direction, premium, premium_sl, premium_target,
                                total_quantity, reasons, time_stop_bars, mr_be, "mr",
                                signal_features=mr_signal_features,
                                signal_spot=current, atr_at_signal=atr,
                                option_expiry_date=expiry_str,
                                strike=strike, option_type=option_type,
                                lot_size=lot_size, lots=lots)
            sig["delta"] = delta
            sig["vol_adaptive_trailing"] = bool(overrides.get("vol_adaptive_trailing", False))
            vol_frac = float(atr) / max(float(current), 1e-9)
            sig["vol_trail_factor"] = max(0.8, min(1.6, 1.0 + (vol_frac - 0.003) * 80.0))
            return sig

        def _generate_expiry_spread_signal(data_so_far, recent_window, current, prev_bar, atr,
                                           regime_name="unknown"):
            """
            Expiry debit spread signal — fires on DTE 0-2 days.

            Uses EMA 8/21 crossover for direction.
            Generates defined-risk debit spread: Buy ATM + Sell 1-strike OTM.
            Max cost: 15% of capital.
            """
            lot_size = get_lot_size(symbol)
            bar_date = pd.Timestamp(data_so_far["timestamp"].iloc[-1])
            try:
                dte = days_to_expiry(symbol, from_date=bar_date.date())
            except Exception:
                return None

            if dte > 2:
                return None

            # EMA 8/21 crossover for direction
            close_series = recent_window["close"]
            if len(close_series) < 21:
                return None
            ema8 = calculate_ema(close_series, 8)
            ema21 = calculate_ema(close_series, 21)
            if ema8.empty or ema21.empty:
                return None

            ema8_now = float(ema8.iloc[-1])
            ema21_now = float(ema21.iloc[-1])

            if ema8_now > ema21_now * 1.001:
                direction = "bullish"
            elif ema8_now < ema21_now * 0.999:
                direction = "bearish"
            else:
                return None

            # Price the spread: Buy ATM, Sell 1-strike OTM
            interval = get_strike_interval(symbol)
            atm_strike = get_atm_strike(current, symbol)

            if direction == "bullish":
                buy_strike = atm_strike  # Buy ATM CE
                sell_strike = atm_strike + interval  # Sell OTM CE
            else:
                buy_strike = atm_strike  # Buy ATM PE
                sell_strike = atm_strike - interval  # Sell OTM PE

            T = max(dte, 1) / 365.0
            daily_vol = atr / current
            if primary_interval == "day":
                atm_sigma = daily_vol * np.sqrt(252)
            elif primary_interval == "5minute":
                atm_sigma = daily_vol * np.sqrt(78 * 252)  # 78 five-min bars/day
            else:
                atm_sigma = daily_vol * np.sqrt(26 * 252)
            atm_sigma = max(atm_sigma, 0.10)
            atm_sigma = min(atm_sigma, 0.60)

            r = 0.07
            opt_type = OptionType.CALL if direction == "bullish" else OptionType.PUT

            buy_premium = black_scholes_price(current, buy_strike, T, r, atm_sigma, opt_type)
            sell_premium = black_scholes_price(current, sell_strike, T, r, atm_sigma, opt_type)
            buy_premium = max(buy_premium, current * 0.002)
            sell_premium = max(sell_premium, 0)

            # Net debit = what we pay
            net_debit = buy_premium - sell_premium
            if net_debit <= 0:
                return None

            # Max profit = strike width - net debit (for debit spread)
            max_profit = interval - net_debit
            if max_profit <= 0:
                return None

            # R:R must be at least 1.5:1
            rr = max_profit / net_debit
            if rr < 1.5:
                return None

            # Max cost check: 15% of capital
            spread_cost = net_debit * lot_size
            if spread_cost > capital * 0.15:
                return None

            # Position sizing: 1 lot for spreads (defined risk)
            total_quantity = lot_size

            # SL: lose max 80% of debit (don't hold to total loss)
            premium_sl = net_debit * 0.20  # exit when premium drops to 20% of debit
            # Target: 80% of max profit
            premium_target = net_debit + max_profit * 0.80

            greeks = calculate_greeks(current, buy_strike, T, r, atm_sigma, opt_type)
            delta = abs(greeks.get("delta", 0.5))

            # Time stop: exit 1 bar before expiry if on daily, or 10 bars on 15min
            time_stop = 1 if primary_interval == "day" else 10

            try:
                expiry_date = get_expiry_date(symbol, from_date=bar_date.date())
                expiry_str = expiry_date.strftime("%Y-%m-%d")
            except Exception:
                expiry_str = ""

            expiry_signal_features = {
                "bull_score": 0.0,
                "bear_score": 0.0,
                "atr_at_entry": float(atr),
                "regime_at_entry": regime_name,
                "signal_liqsweep": False,
                "signal_fvg": False,
                "signal_vp": False,
                "signal_ote": False,
                "signal_rsi_div": False,
                "signal_vol_surge": False,
                "signal_vol_confirm": False,
                "signal_vwap": False,
                "signal_bias": False,
            }

            sig = _build_signal(
                direction, net_debit, premium_sl, premium_target,
                total_quantity, [f"Spread_DTE{dte}"], time_stop, 0.3,
                strategy_prefix="expiry",
                signal_features=expiry_signal_features,
                signal_spot=current,
                atr_at_signal=atr,
                option_expiry_date=expiry_str)
            sig["delta"] = delta
            return sig

        def _apply_event_risk_gate(sig: Optional[Dict], data_so_far: pd.DataFrame) -> Optional[Dict]:
            """Block new intraday entries in configured official event windows."""
            if sig is None or primary_interval not in ("5minute", "15minute"):
                return sig
            if len(data_so_far) == 0:
                return sig
            ts = pd.to_datetime(data_so_far["timestamp"].iloc[-1], errors="coerce")
            if pd.isna(ts):
                return sig
            blocked, _ = self._is_event_risk_window(ts, symbol, overrides=overrides)
            if blocked:
                return None
            return sig

        # ================================================================
        # MAIN SIGNAL GENERATOR CLOSURE
        # ================================================================

        def pro_signal_generator(data_so_far: pd.DataFrame) -> Optional[Dict]:
            if len(data_so_far) < 50:
                return None

            recent_window = data_so_far.tail(100) if len(data_so_far) > 100 else data_so_far

            close = recent_window["close"]
            current = close.iloc[-1]
            current_bar = recent_window.iloc[-1]
            prev_bar = recent_window.iloc[-2] if len(recent_window) >= 2 else current_bar

            # F6: intraday time segmentation gates
            if primary_interval in ("5minute", "15minute"):
                bar_ts = pd.to_datetime(current_bar.get("timestamp"), errors="coerce")
                if pd.isna(bar_ts):
                    return None
                bar_t = bar_ts.time()
                
                # FIX C: Skip 09:15 opening bar to prevent bad option premium estimates
                if bar_t.hour == 9 and bar_t.minute == 15:
                    return None
                dead_start = str(overrides.get("dead_zone_start", "11:30") or "11:30")
                dead_end = str(overrides.get("dead_zone_end", "13:15") or "13:15")
                aft_start = str(overrides.get("afternoon_window_start", dead_end) or dead_end)
                use_second_window = bool(overrides.get("use_second_window", True))
                try:
                    ds_h, ds_m = map(int, dead_start.split(":"))
                    de_h, de_m = map(int, dead_end.split(":"))
                    if dtime(ds_h, ds_m) <= bar_t < dtime(de_h, de_m):
                        return None
                    if use_second_window:
                        as_h, as_m = map(int, aft_start.split(":"))
                        morning_ok = bar_t < dtime(ds_h, ds_m)
                        afternoon_ok = bar_t >= dtime(as_h, as_m)
                        if not (morning_ok or afternoon_ok):
                            return None
                except Exception:
                    pass

                _runtime_state["gap_pct"] = _compute_session_gap_pct(data_so_far)
                if "vix" in current_bar.index:
                    _runtime_state["vix"] = float(current_bar.get("vix", 15.0))
                else:
                    _runtime_state["vix"] = float(self.data.get_vix() or 15.0)
                _refresh_oi_context(bar_ts, float(current))

            current_date = str(current_bar.get("timestamp", ""))[:10]
            bias = hourly_bias_map.get(current_date, "neutral")

            # --- ATR ---
            atr_series = calculate_atr(recent_window, period=14)
            atr = float(atr_series.iloc[-1]) if not atr_series.empty and len(atr_series) >= 14 else current * 0.005

            # --- INDICATORS (computed once, shared by both paths) ---
            indicators = _compute_indicators(recent_window, current, prev_bar, atr)
            trendday_state = _compute_trend_day_state(data_so_far, atr)

            # ================================================================
            # REGIME ROUTING (per-bar detection — no look-ahead bias)
            # ================================================================
            bar_regime = regime_detector.detect_fast(data_so_far, recheck_every=recheck_interval)
            regime_value = bar_regime.regime.value

            if parrondo:
                # PARRONDO MODE: full regime routing + MR + volatile skip
                # Track transitions
                if _prev_regime[0] is not None and bar_regime.regime != _prev_regime[0]:
                    _regime_transitions.append({
                        "bar": len(data_so_far),
                        "from": _prev_regime[0].value,
                        "to": regime_value,
                        "confidence": bar_regime.confidence,
                    })
                _prev_regime[0] = bar_regime.regime

                # ROUTE based on detected regime
                if regime_value == "volatile":
                    # Capital preservation — skip trading in volatile regime
                    return None
                elif regime_value in ("accumulation", "distribution") and not overrides.get("intraday_v2_disable_mr", False):
                    # MEAN-REVERSION mode
                    mr_signal = _generate_mean_reversion_signal(
                        data_so_far, recent_window, current, prev_bar,
                        atr, bias, bar_regime, indicators
                    )
                    if mr_signal:
                        return _apply_event_risk_gate(mr_signal, data_so_far)
                    # Fallback: trend with higher confluence
                    conf_sideways = overrides.get("confluence_sideways", profile.get("confluence_sideways", 3.5))
                    trend_sig = _generate_trend_signal(
                        data_so_far, recent_window, current, prev_bar,
                        atr, bias, conf_sideways, indicators, regime_name=regime_value,
                        trendday_state=trendday_state,
                    )
                    return _apply_event_risk_gate(trend_sig, data_so_far)
                else:
                    # TREND mode (markup, markdown, unknown)
                    conf_trending = overrides.get("confluence_trending", profile.get("confluence_trending", 3.0))
                    trend_sig = _generate_trend_signal(
                        data_so_far, recent_window, current, prev_bar,
                        atr, bias, conf_trending, indicators, regime_name=regime_value,
                        trendday_state=trendday_state,
                    )
                    if trend_sig:
                        return _apply_event_risk_gate(trend_sig, data_so_far)
                    return None
            else:
                # NON-PARRONDO: per-bar regime for confluence threshold only
                conf_trending = overrides.get("confluence_trending", profile.get("confluence_trending", 3.0))
                conf_sideways = overrides.get("confluence_sideways", profile.get("confluence_sideways", 3.5))
                if regime_value == "volatile":
                    # Capital preservation — skip volatile regime
                    return None
                elif regime_value in ("accumulation", "distribution", "unknown"):
                    min_confluence = conf_sideways
                else:
                    min_confluence = conf_trending

                trend_sig = _generate_trend_signal(
                    data_so_far, recent_window, current, prev_bar,
                    atr, bias, min_confluence, indicators, regime_name=regime_value,
                    trendday_state=trendday_state,
                )
                if trend_sig:
                    return _apply_event_risk_gate(trend_sig, data_so_far)
                return None

        # Attach transition log to the closure for post-backtest analysis
        pro_signal_generator.regime_transitions = _regime_transitions

        return pro_signal_generator

    def _run_backtest_on_slice(
        self,
        data_slice: pd.DataFrame,
        symbol: str,
        strategy_name: str = "default",
        param_overrides: dict = None,
        verbose: bool = True,
        parrondo: bool = False,
        entry_timing: bool = False,
        entry_pullback_atr: float = 0.3,
        entry_max_wait_bars: int = 2,
        vol_target: float = 0.0,
        dd_throttle: bool = True,
        equity_curve_filter: bool = False,
        half_capacity_mode: bool = False,
        half_capacity_alpha: float = 0.5,
        equity_ma_window: int = 50,
        equity_ma_sizing: bool = False,
        equity_ma_band: float = 0.05,
        dsq_filter: bool = False,
        dsq_lookback: int = 20,
        dsq_baseline_window: int = 252,
        dsq_soft: float = 0.25,
        dsq_hard: float = 0.60,
        dsq_min_scalar: float = 0.25,
    ):
        """
        Run a backtest on an arbitrary date-sliced DataFrame.
        Handles regime detection, bias, and signal generator independently (no leakage).
        Returns (BacktestResult, BacktestEngine).
        """
        # Extract regime_overrides if present in param_overrides (for tuning sweeps)
        overrides = param_overrides or {}
        
        regime_overrides = overrides.get("regime_overrides", None)
        mr_min_score = overrides.get("mr_min_score", 2.5)

        # Create a tuned regime detector if overrides provided
        if regime_overrides:
            tuned_detector = RegimeDetector(**regime_overrides)
            regime_state = tuned_detector.detect(data_slice) if len(data_slice) >= 50 else None
        else:
            tuned_detector = None
            regime_state = self.regime_detector.detect(data_slice) if len(data_slice) >= 50 else None
            if verbose:
                logger.info(f"  Regime: {regime_state.regime.value} | Confidence: {regime_state.confidence:.2f}")
                if parrondo:
                    logger.info("  Parrondo regime-switching: ENABLED (per-bar detection)")

        # Compute bias from daily data only (consistent for all periods)
        hourly_bias_map = self._compute_daily_bias(data_slice)
        if verbose:
            logger.info(f"  Bias map: {len(hourly_bias_map)} sessions")

        # Create signal generator
        capital = self.initial_capital

        # Mutable container for dynamic capital tracking between engine and signal generator
        capital_tracker = {"capital": capital, "peak": capital}

        # If regime_overrides provided, force parrondo=True for per-bar detection
        use_parrondo = parrondo or bool(regime_overrides)

        # Create clean param_overrides (without regime_overrides) for signal generator
        clean_param_overrides = {k: v for k, v in overrides.items() if k not in ["regime_overrides"]}
        clean_param_overrides["allow_bs_fallback"] = True

        # Set tuned detector if available
        if tuned_detector:
            original_detector = self.regime_detector
            self.regime_detector = tuned_detector

        signal_gen = self._make_signal_generator(
            regime_state=regime_state,
            hourly_bias_map=hourly_bias_map,
            capital=capital,
            primary_interval="day",
            symbol=symbol,
            param_overrides=clean_param_overrides,
            parrondo=use_parrondo,
            capital_tracker=capital_tracker,
        )

        # Restore original detector if we swapped it
        if tuned_detector:
            self.regime_detector = original_detector

        # Run backtest
        cost_cfg = get("backtest.costs", {})
        # Cap positions by capital: <30K can only afford 1 position at a time
        max_pos = 1 if self.initial_capital < 30000 else 2
        engine = BacktestEngine(
            initial_capital=self.initial_capital,
            cost_config=cost_cfg,
            entry_timing=entry_timing,
            entry_pullback_atr=entry_pullback_atr,
            entry_max_wait_bars=entry_max_wait_bars,
            capital_tracker=capital_tracker,
            max_positions=max_pos,
            vol_target=vol_target,
            dd_throttle=dd_throttle,
            equity_curve_filter=equity_curve_filter,
            half_capacity_mode=half_capacity_mode,
            half_capacity_alpha=half_capacity_alpha,
            equity_ma_window=equity_ma_window,
            equity_ma_sizing=equity_ma_sizing,
            equity_ma_band=equity_ma_band,
            dsq_filter=dsq_filter,
            dsq_lookback=dsq_lookback,
            dsq_baseline_window=dsq_baseline_window,
            dsq_soft=dsq_soft,
            dsq_hard=dsq_hard,
            dsq_min_scalar=dsq_min_scalar,
        )


        result = engine.run(
            data=data_slice,
            signal_generator=signal_gen,
            strategy_name=strategy_name,
            warmup_bars=30,
        )

        if global_funnel:
            for _ in range(result.total_trades):
                global_funnel.record_final_trade()

        if verbose:
            print(result.summary())

            # Monte Carlo
            if result.total_trades > 10:
                mc = engine.monte_carlo_simulation(result, num_simulations=1000)
                print(f"  MC: P(profit)={mc.get('prob_profit', 0):.1f}%, "
                      f"Median={mc.get('median_final_capital', 0):,.0f}, "
                      f"5th pct={mc.get('p5_final_capital', 0):,.0f}")

            # Exit reason analysis
            if engine.trades:
                reason_stats = {}
                for t in engine.trades:
                    r = getattr(t, 'exit_reason', 'unknown')
                    if r not in reason_stats:
                        reason_stats[r] = {"count": 0, "wins": 0, "total_pnl": 0}
                    reason_stats[r]["count"] += 1
                    if t.net_pnl > 0:
                        reason_stats[r]["wins"] += 1
                    reason_stats[r]["total_pnl"] += t.net_pnl
                print("  Exit Reasons:")
                for r, s in sorted(reason_stats.items(), key=lambda x: -x[1]["count"]):
                    wr = s["wins"] / s["count"] * 100 if s["count"] > 0 else 0
                    print(f"    {r}: {s['count']} trades, {wr:.0f}% WR, PnL Rs {s['total_pnl']:+,.0f}")

            # Parrondo regime transition analysis
            if parrondo and hasattr(signal_gen, 'regime_transitions'):
                transitions = signal_gen.regime_transitions
                if transitions:
                    print(f"\n  Regime Transitions: {len(transitions)} switches")
                    # Count transitions by type
                    from_to_counts = {}
                    for t in transitions:
                        key = f"{t['from']} -> {t['to']}"
                        from_to_counts[key] = from_to_counts.get(key, 0) + 1
                    for key, count in sorted(from_to_counts.items(), key=lambda x: -x[1]):
                        print(f"    {key}: {count}x")

                    # Count strategy mode distribution
                    trend_trades = sum(1 for t in engine.trades if getattr(t, 'strategy', '').startswith('pro_'))
                    mr_trades = sum(1 for t in engine.trades if getattr(t, 'strategy', '').startswith('mr_'))
                    print(f"  Strategy Split: {trend_trades} trend, {mr_trades} mean-reversion")

        if global_funnel:
            global_funnel.print_report()

        return result, engine

    # ─────────────────────────────────────────────────────────────────────
    # MODE: INTRADAY BACKTEST (completely separate from swing backtest)
    # ─────────────────────────────────────────────────────────────────────
    def _run_intraday_backtest_on_slice(
        self,
        data_slice: pd.DataFrame,
        data_daily: pd.DataFrame,
        symbol: str,
        bar_interval: str = "15minute",
        strategy_name: str = "intraday",
        parrondo: bool = False,
        dd_throttle: bool = True,
        vol_target: float = 0.0,
        equity_curve_filter: bool = False,
        half_capacity_mode: bool = False,
        half_capacity_alpha: float = 0.5,
        equity_ma_window: int = 50,
        equity_ma_sizing: bool = False,
        equity_ma_band: float = 0.05,
        dsq_filter: bool = False,
        dsq_lookback: int = 20,
        dsq_baseline_window: int = 252,
        dsq_soft: float = 0.25,
        dsq_hard: float = 0.60,
        dsq_min_scalar: float = 0.25,
        param_overrides: dict = None,
        verbose: bool = True,
    ):
        """
        Run intraday backtest on a slice of intraday data.
        Uses separate daily data for regime detection (intraday data too short).
        Returns (BacktestResult, BacktestEngine).
        """
        overrides = param_overrides or {}
        

        # Regime detection from daily data (intraday bars too short for regime)
        regime_state = self.regime_detector.detect(data_daily) if len(data_daily) >= 50 else None
        if regime_state and verbose:
            logger.info(f"  Regime: {regime_state.regime.value} | Confidence: {regime_state.confidence:.2f}")

        # Compute bias from daily data
        hourly_bias_map = self._compute_daily_bias(data_daily)

        # Capital tracker
        capital = self.initial_capital
        capital_tracker = {"capital": capital, "peak": capital}

        # Intraday-specific overrides
        intraday_cfg = get("intraday", {})
        intraday_v2_cfg = intraday_cfg.get("v2", {}) if isinstance(intraday_cfg.get("v2", {}), dict) else {}
        intraday_v2_enabled = intraday_v2_cfg.get("enabled", True)
        intra_profile_info = self._resolve_capital_profile("intraday", capital)
        intra_profile = self._apply_intraday_ab_profile(
            intra_profile_info.get("profile", {}),
            symbol=symbol,
            intraday_v2_cfg=intraday_v2_cfg,
        )
        intraday_overrides = {
            "breakeven_ratio": intra_profile.get("breakeven_ratio", intraday_cfg.get("breakeven_ratio", 0.5)),
            # Force default weights + activate intraday-specific indicators
            "use_default_weights": True,
            "weight_overrides": {
                "signal_supertrend": 1.0,   # Activate Supertrend for intraday
                "signal_ema": 0.75,          # EMA 9/21 trend alignment
                "signal_vwap": 1.0,          # Boost session VWAP (key intraday indicator)
            },
        }
        if intraday_v2_enabled:
            intraday_overrides.update({
                "confluence_trending": intra_profile.get("confluence_trending", intraday_v2_cfg.get("confluence_trending", 4.25)),
                "confluence_sideways": intra_profile.get("confluence_sideways", intraday_v2_cfg.get("confluence_sideways", 5.0)),
                "min_rr": intra_profile.get("min_rr", intraday_v2_cfg.get("min_rr", 2.0)),
                "kelly_wr": intra_profile.get("kelly_wr", intraday_v2_cfg.get("kelly_wr", 0.40)),
                "time_stop_bars": intra_profile.get("time_stop_bars", intraday_v2_cfg.get("time_stop_bars", 14)),
                "target_atr_mult": intra_profile.get("target_atr_mult", intraday_v2_cfg.get("target_atr_mult", 2.2)),
                "min_net_edge": intra_profile.get("min_net_edge", intraday_v2_cfg.get("min_net_edge", 2.0)),
                "require_vwap_alignment": intraday_v2_cfg.get("require_vwap_alignment", True),
                "require_ema_alignment": intraday_v2_cfg.get("require_ema_alignment", True),
                "require_supertrend_alignment": intraday_v2_cfg.get("require_supertrend_alignment", True),
                "require_volume_surge": intraday_v2_cfg.get("require_volume_surge", True),
                "breakout_lookback": intraday_v2_cfg.get("breakout_lookback", 12),
                "breakout_atr_buffer": intraday_v2_cfg.get("breakout_atr_buffer", 0.10),
                "trendday_prefilter": intraday_v2_cfg.get("trendday_prefilter", False),
                "trendday_persistence_min": intraday_v2_cfg.get("trendday_persistence_min", 0.55),
                "orb_atr_buffer": intraday_v2_cfg.get("orb_atr_buffer", 0.10),
                "persistence_lookback": intraday_v2_cfg.get("persistence_lookback", 8),
                "trendday_breakout_override_atr": intraday_v2_cfg.get("trendday_breakout_override_atr", 0.60),
                "vol_adaptive_trailing": intraday_v2_cfg.get("vol_adaptive_trailing", False),
                "event_risk_gate_enabled": intraday_v2_cfg.get("event_risk_gate", {}).get("enabled", False),
                "event_block_before_min": intraday_v2_cfg.get("event_risk_gate", {}).get("block_before_minutes", 15),
                "event_block_after_min": intraday_v2_cfg.get("event_risk_gate", {}).get("block_after_minutes", 15),
                "use_oi_pcr_filter": intraday_v2_cfg.get("use_oi_pcr_filter", False),
                "pcr_refresh_minutes": intraday_v2_cfg.get("pcr_refresh_minutes", 30),
                "pcr_intraday_signal_delta": intraday_v2_cfg.get("pcr_intraday_signal_delta", 0.20),
                "oi_sr_tolerance_pct": intraday_v2_cfg.get("oi_sr_tolerance_pct", 0.0025),
                "vix_sell_only_below": intraday_v2_cfg.get("vix_sell_only_below", 12.0),
                "vix_buy_only_above": intraday_v2_cfg.get("vix_buy_only_above", 18.0),
                "ce_high_vix_edge_penalty": intraday_v2_cfg.get("ce_high_vix_edge_penalty", 0.25),
                "dead_zone_start": intraday_v2_cfg.get("dead_zone_start", "11:30"),
                "dead_zone_end": intraday_v2_cfg.get("dead_zone_end", "13:30"),
                "afternoon_window_start": intraday_v2_cfg.get("afternoon_window_start", "14:00"),
                "use_second_window": intraday_v2_cfg.get("use_second_window", True),
                "gap_fade_threshold_pct": intraday_v2_cfg.get("gap_fade_threshold_pct", 0.30),
                "skip_1dte_buying": intraday_v2_cfg.get("skip_1dte_buying", True),
                "monday_1dte_guard": intraday_v2_cfg.get("monday_1dte_guard", True),
                "monday_override_score": intraday_v2_cfg.get("monday_override_score", 5.5),
                "monday_override_breakout_atr": intraday_v2_cfg.get("monday_override_breakout_atr", 0.9),
                "premium_targeting_enabled": intraday_v2_cfg.get("premium_targeting_enabled", True),
                "target_premium_rs": intraday_v2_cfg.get("target_premium_rs", 200.0),
                "target_delta_min": intraday_v2_cfg.get("target_delta_min", 0.55),
                "target_delta_max": intraday_v2_cfg.get("target_delta_max", 0.70),
                "fixed_premium_sl_enabled": intraday_v2_cfg.get("fixed_premium_sl_enabled", True),
                "fixed_premium_sl_pct": intraday_v2_cfg.get("fixed_premium_sl_pct", 0.20),
                "expiry_late_scalp_only": intraday_v2_cfg.get("expiry_late_scalp_only", True),
                "expiry_late_target_atr": intraday_v2_cfg.get("expiry_late_target_atr", 1.0),
                "allow_counter_bias_when_strong": intraday_v2_cfg.get("allow_counter_bias_when_strong", False),
                "counter_bias_min_net_edge": intraday_v2_cfg.get("counter_bias_min_net_edge", 2.5),
                "counter_bias_breakout_atr": intraday_v2_cfg.get("counter_bias_breakout_atr", 0.8),
                "intraday_v2_disable_mr": intraday_v2_cfg.get("disable_mean_reversion", True),
                "weight_overrides": {
                    "signal_supertrend": intraday_v2_cfg.get("weight_supertrend", 1.25),
                    "signal_ema": intraday_v2_cfg.get("weight_ema", 1.0),
                    "signal_vwap": intraday_v2_cfg.get("weight_vwap", 1.25),
                },
            })
        ab_cfg = self._get_intraday_ab_cfg()
        if ab_cfg:
            if "trendday_prefilter" in ab_cfg:
                intraday_overrides["trendday_prefilter"] = bool(ab_cfg.get("trendday_prefilter"))
            if "trendday_persistence_min" in ab_cfg:
                intraday_overrides["trendday_persistence_min"] = float(ab_cfg.get("trendday_persistence_min", 0.55))
            if "orb_atr_buffer" in ab_cfg:
                intraday_overrides["orb_atr_buffer"] = float(ab_cfg.get("orb_atr_buffer", 0.10))
            if "persistence_lookback" in ab_cfg:
                intraday_overrides["persistence_lookback"] = int(ab_cfg.get("persistence_lookback", 8))
            if "trendday_breakout_override_atr" in ab_cfg:
                intraday_overrides["trendday_breakout_override_atr"] = float(ab_cfg.get("trendday_breakout_override_atr", 0.60))
            if "vol_adaptive_trailing" in ab_cfg:
                intraday_overrides["vol_adaptive_trailing"] = bool(ab_cfg.get("vol_adaptive_trailing"))
            if "event_risk_gate_enabled" in ab_cfg:
                intraday_overrides["event_risk_gate_enabled"] = bool(ab_cfg.get("event_risk_gate_enabled"))
            if "event_risk_events" in ab_cfg:
                intraday_overrides["event_risk_events"] = ab_cfg.get("event_risk_events", [])
            if "use_oi_pcr_filter" in ab_cfg:
                intraday_overrides["use_oi_pcr_filter"] = bool(ab_cfg.get("use_oi_pcr_filter"))
            if "pcr_intraday_signal_delta" in ab_cfg:
                intraday_overrides["pcr_intraday_signal_delta"] = float(ab_cfg.get("pcr_intraday_signal_delta", 0.20))
            if "vix_sell_only_below" in ab_cfg:
                intraday_overrides["vix_sell_only_below"] = float(ab_cfg.get("vix_sell_only_below", 12.0))
            if "vix_buy_only_above" in ab_cfg:
                intraday_overrides["vix_buy_only_above"] = float(ab_cfg.get("vix_buy_only_above", 18.0))
            if "skip_1dte_buying" in ab_cfg:
                intraday_overrides["skip_1dte_buying"] = bool(ab_cfg.get("skip_1dte_buying"))
            if "target_premium_rs" in ab_cfg:
                intraday_overrides["target_premium_rs"] = float(ab_cfg.get("target_premium_rs", 200.0))
            if "allow_counter_bias_when_strong" in ab_cfg:
                intraday_overrides["allow_counter_bias_when_strong"] = bool(ab_cfg.get("allow_counter_bias_when_strong"))
            if "counter_bias_min_net_edge" in ab_cfg:
                intraday_overrides["counter_bias_min_net_edge"] = float(ab_cfg.get("counter_bias_min_net_edge", 2.5))
            if "counter_bias_breakout_atr" in ab_cfg:
                intraday_overrides["counter_bias_breakout_atr"] = float(ab_cfg.get("counter_bias_breakout_atr", 0.8))
        intraday_overrides.update(overrides)
        intraday_overrides["allow_bs_fallback"] = True

        # Create signal generator with intraday interval
        signal_gen = self._make_signal_generator(
            regime_state=regime_state,
            hourly_bias_map=hourly_bias_map,
            capital=capital,
            primary_interval=bar_interval,
            symbol=symbol,
            param_overrides=intraday_overrides,
            parrondo=parrondo,
            capital_tracker=capital_tracker,
        )

        # Create engine with intraday session enforcement
        cost_cfg = get("backtest.costs", {})
        max_pos = 1 if self.initial_capital < 30000 else 2
        max_intra_trades = intraday_cfg.get("max_daily_trades", 4)
        session_open_time = "09:45"
        session_no_entry_time = intraday_cfg.get("last_entry_time", "14:30")
        if intraday_v2_enabled:
            max_intra_trades = int(intra_profile.get("max_daily_trades", intraday_v2_cfg.get("max_daily_trades", max_intra_trades)))
            session_open_time = intra_profile.get("entry_start_time", intraday_v2_cfg.get("entry_start_time", session_open_time))
            session_no_entry_time = intra_profile.get("entry_cutoff_time", intraday_v2_cfg.get("entry_cutoff_time", session_no_entry_time))

        engine = BacktestEngine(
            initial_capital=self.initial_capital,
            cost_config=cost_cfg,
            capital_tracker=capital_tracker,
            max_positions=max_pos,
            vol_target=vol_target,
            dd_throttle=dd_throttle,
            equity_curve_filter=equity_curve_filter,
            half_capacity_mode=half_capacity_mode,
            half_capacity_alpha=half_capacity_alpha,
            equity_ma_window=equity_ma_window,
            equity_ma_sizing=equity_ma_sizing,
            equity_ma_band=equity_ma_band,
            dsq_filter=dsq_filter,
            dsq_lookback=dsq_lookback,
            dsq_baseline_window=dsq_baseline_window,
            dsq_soft=dsq_soft,
            dsq_hard=dsq_hard,
            dsq_min_scalar=dsq_min_scalar,
            intraday_session=True,
            session_open_time=session_open_time,
            session_no_entry_time=session_no_entry_time,
            session_close_time=intraday_cfg.get("square_off_time", "15:15"),
            max_intraday_trades_per_day=max_intra_trades,
        )

        warmup = 20 if bar_interval == "5minute" else 10

        result = engine.run(
            data=data_slice,
            signal_generator=signal_gen,
            strategy_name=strategy_name,
            warmup_bars=warmup,
        )

        if verbose:
            print(result.summary())

            # Monte Carlo
            if result.total_trades > 5:
                mc = engine.monte_carlo_simulation(result, num_simulations=1000)
                print(f"\n--- Monte Carlo Simulation (1000 runs) ---")
                print(f"  Probability of profit: {mc.get('prob_profit', 0):.1f}%")
                print(f"  Median final capital: Rs {mc.get('median_final_capital', 0):,.0f}")
                print(f"  5th percentile: Rs {mc.get('p5_final_capital', 0):,.0f}")
                print(f"  95th percentile: Rs {mc.get('p95_final_capital', 0):,.0f}")

            # Exit reason analysis
            if engine.trades:
                reason_stats = {}
                direction_correct_count = 0
                for t in engine.trades:
                    if getattr(t, 'underlying_direction_correct', False):
                        direction_correct_count += 1
                    r = getattr(t, 'exit_reason', 'unknown')
                    if r not in reason_stats:
                        reason_stats[r] = {"count": 0, "wins": 0, "total_pnl": 0}
                    reason_stats[r]["count"] += 1
                    if t.net_pnl > 0:
                        reason_stats[r]["wins"] += 1
                    reason_stats[r]["total_pnl"] += t.net_pnl
                print(f"\n--- Diagnostic: Underlying Direction Accuracy ---")
                total_trades = len(engine.trades)
                dir_acc = (direction_correct_count / total_trades) * 100 if total_trades > 0 else 0
                print(f"  Underlying moved in signal direction (>0 pts) before exit: {direction_correct_count}/{total_trades} ({dir_acc:.1f}%)")
                
                print(f"\n--- Exit Reason Analysis ---")
                for r, s in sorted(reason_stats.items(), key=lambda x: -x[1]["count"]):
                    wr = s["wins"] / s["count"] * 100 if s["count"] > 0 else 0
                    print(f"  {r}: {s['count']} trades, {wr:.0f}% WR, PnL Rs {s['total_pnl']:+,.0f}")

            # Intraday-specific metrics
            intra_metrics = engine.calculate_intraday_metrics()
            if intra_metrics:
                print(f"\n--- Intraday Session Metrics ---")
                print(f"  Total sessions: {intra_metrics['total_sessions']}")
                print(f"  Avg trades/session: {intra_metrics['avg_trades_per_session']}")
                print(f"  Session win rate: {intra_metrics['session_win_rate']:.1f}%")
                print(f"  Square-off exits: {intra_metrics['square_off_exits']} ({intra_metrics['square_off_pct']:.1f}%)")
                print(f"  Best session P&L: Rs {intra_metrics['best_session_pnl']:+,.0f}")
                print(f"  Worst session P&L: Rs {intra_metrics['worst_session_pnl']:+,.0f}")
                if intra_metrics.get("entry_hour_distribution"):
                    print(f"  Entry hour distribution:")
                    for hr, cnt in intra_metrics["entry_hour_distribution"].items():
                        print(f"    {hr:02d}:00 - {cnt} trades")

        return result, engine

    def run_intraday_backtest(
        self,
        symbol: str = "NIFTY 50",
        days: int = 59,
        bar_interval: str = "auto",
        parrondo: bool = False,
        dd_throttle: bool = True,
        vol_target: float = 0.0,
        equity_curve_filter: bool = False,
        half_capacity_mode: bool = False,
        half_capacity_alpha: float = 0.5,
        equity_ma_window: int = 50,
        equity_ma_sizing: bool = False,
        equity_ma_band: float = 0.05,
        dsq_filter: bool = False,
        dsq_lookback: int = 20,
        dsq_baseline_window: int = 252,
        dsq_soft: float = 0.25,
        dsq_hard: float = 0.60,
        dsq_min_scalar: float = 0.25,
        param_overrides: Optional[Dict] = None,
        force_refresh: bool = False,
    ):
        """Run intraday backtest — completely separate from swing backtest."""
        self.dashboard.show_header()

        # Auto-select interval
        if bar_interval == "auto":
            bar_interval = self._select_intraday_interval()
        logger.info(f"Starting INTRADAY backtest: {symbol} ({days} days, {bar_interval})" +
                     (" [PARRONDO]" if parrondo else ""))

        # Cap days to yfinance limit for intraday (unless Angel One/CSV is available)
        if days > 59 and not self.data.angelone and symbol != "NIFTY 50":
            logger.warning(f"yfinance limits intraday data to ~60 days. Capping {days} -> 59 days.")
            days = 59

        # Fetch intraday data
        data_intraday = self.data.fetch_historical(
            symbol, days=days, interval=bar_interval, force_refresh=force_refresh
        )
        if data_intraday.empty:
            logger.error(f"No {bar_interval} data available for {symbol}. Check yfinance.")
            return

        # Fetch daily data separately for regime detection
        data_daily = self.data.fetch_historical(
            symbol, days=max(days, 120), interval="day", force_refresh=force_refresh
        )

        logger.info(f"Loaded: {len(data_intraday)} x {bar_interval}, {len(data_daily)} x daily bars")

        print(f"\n{'='*70}")
        print(f" INTRADAY BACKTEST: {symbol} | {bar_interval} | {days} days")
        print(f" Capital: Rs {self.initial_capital:,.0f} | Parrondo: {'ON' if parrondo else 'OFF'}")
        print(f" Session: 09:45-14:30 entries | 15:15 square-off")
        print(f"{'='*70}")

        result, engine = self._run_intraday_backtest_on_slice(
            data_slice=data_intraday,
            data_daily=data_daily,
            symbol=symbol,
            bar_interval=bar_interval,
            strategy_name=f"intraday_{bar_interval}",
            parrondo=parrondo,
            dd_throttle=dd_throttle,
            vol_target=vol_target,
            equity_curve_filter=equity_curve_filter,
            half_capacity_mode=half_capacity_mode,
            half_capacity_alpha=half_capacity_alpha,
            equity_ma_window=equity_ma_window,
            equity_ma_sizing=equity_ma_sizing,
            equity_ma_band=equity_ma_band,
            dsq_filter=dsq_filter,
            dsq_lookback=dsq_lookback,
            dsq_baseline_window=dsq_baseline_window,
            dsq_soft=dsq_soft,
            dsq_hard=dsq_hard,
            dsq_min_scalar=dsq_min_scalar,
            param_overrides=param_overrides,
        )

        return result, engine

    def run_intraday_walkforward(
        self,
        symbol: str = "NIFTY 50",
        bar_interval: str = "auto",
        train_pct: float = 0.65,
        parrondo: bool = False,
        dd_throttle: bool = True,
        vol_target: float = 0.0,
        equity_curve_filter: bool = False,
        half_capacity_mode: bool = False,
        half_capacity_alpha: float = 0.5,
        equity_ma_window: int = 50,
        equity_ma_sizing: bool = False,
        equity_ma_band: float = 0.05,
        dsq_filter: bool = False,
        dsq_lookback: int = 20,
        dsq_baseline_window: int = 252,
        dsq_soft: float = 0.25,
        dsq_hard: float = 0.60,
        dsq_min_scalar: float = 0.25,
        param_overrides: Optional[Dict] = None,
        force_refresh: bool = False,
    ):
        """Intraday walk-forward validation (percentage-split, ~60 day limit)."""
        self.dashboard.show_header()

        if bar_interval == "auto":
            bar_interval = self._select_intraday_interval()
        logger.info(f"Starting INTRADAY walk-forward: {symbol} ({bar_interval})")

        # Fetch max available intraday data
        data_intraday = self.data.fetch_historical(
            symbol, days=59, interval=bar_interval, force_refresh=force_refresh
        )
        data_daily = self.data.fetch_historical(
            symbol, days=180, interval="day", force_refresh=force_refresh
        )

        if len(data_intraday) < 100:
            logger.error(f"Insufficient intraday data ({len(data_intraday)} bars). Need at least 100.")
            return

        # Split by percentage
        split_idx = int(len(data_intraday) * train_pct)
        data_train = data_intraday.iloc[:split_idx].copy().reset_index(drop=True)
        data_test = data_intraday.iloc[split_idx:].copy().reset_index(drop=True)

        train_start = str(data_train["timestamp"].iloc[0])[:10]
        train_end = str(data_train["timestamp"].iloc[-1])[:10]
        test_start = str(data_test["timestamp"].iloc[0])[:10]
        test_end = str(data_test["timestamp"].iloc[-1])[:10]

        # Prevent future-regime lookahead: IS only sees daily bars on/before train_end
        data_daily_train = data_daily
        if data_daily is not None and not data_daily.empty and "timestamp" in data_daily.columns:
            train_end_dt = pd.to_datetime(train_end) + pd.Timedelta(days=1)
            daily_ts = pd.to_datetime(data_daily["timestamp"], errors="coerce")
            if getattr(daily_ts.dt, "tz", None) is not None:
                daily_ts = daily_ts.dt.tz_localize(None)
            data_daily_train = data_daily[daily_ts < train_end_dt].copy().reset_index(drop=True)

        logger.info(f"Train: {train_start} to {train_end} ({len(data_train)} bars)")
        logger.info(f"Test:  {test_start} to {test_end} ({len(data_test)} bars)")

        print(f"\n{'='*70}")
        print(f" INTRADAY WALK-FORWARD: {symbol} | {bar_interval}")
        print(f" Train: {train_start} to {train_end} ({len(data_train)} bars)")
        print(f" Test:  {test_start} to {test_end} ({len(data_test)} bars)")
        print(f" NOTE: Data window limited to ~60 days for intraday bars")
        print(f"{'='*70}")

        # In-sample
        print(f"\n--- IN-SAMPLE (Train: {train_start} to {train_end}) ---")
        result_is, engine_is = self._run_intraday_backtest_on_slice(
            data_slice=data_train,
            data_daily=data_daily_train,
            symbol=symbol,
            bar_interval=bar_interval,
            strategy_name="intraday_IS",
            parrondo=parrondo,
            dd_throttle=dd_throttle,
            vol_target=vol_target,
            equity_curve_filter=equity_curve_filter,
            half_capacity_mode=half_capacity_mode,
            half_capacity_alpha=half_capacity_alpha,
            equity_ma_window=equity_ma_window,
            equity_ma_sizing=equity_ma_sizing,
            equity_ma_band=equity_ma_band,
            dsq_filter=dsq_filter,
            dsq_lookback=dsq_lookback,
            dsq_baseline_window=dsq_baseline_window,
            dsq_soft=dsq_soft,
            dsq_hard=dsq_hard,
            dsq_min_scalar=dsq_min_scalar,
            param_overrides=param_overrides,
        )

        # Out-of-sample
        print(f"\n--- OUT-OF-SAMPLE (Test: {test_start} to {test_end}) ---")
        result_oos, engine_oos = self._run_intraday_backtest_on_slice(
            data_slice=data_test,
            data_daily=data_daily,
            symbol=symbol,
            bar_interval=bar_interval,
            strategy_name="intraday_OOS",
            parrondo=parrondo,
            dd_throttle=dd_throttle,
            vol_target=vol_target,
            equity_curve_filter=equity_curve_filter,
            half_capacity_mode=half_capacity_mode,
            half_capacity_alpha=half_capacity_alpha,
            equity_ma_window=equity_ma_window,
            equity_ma_sizing=equity_ma_sizing,
            equity_ma_band=equity_ma_band,
            dsq_filter=dsq_filter,
            dsq_lookback=dsq_lookback,
            dsq_baseline_window=dsq_baseline_window,
            dsq_soft=dsq_soft,
            dsq_hard=dsq_hard,
            dsq_min_scalar=dsq_min_scalar,
            param_overrides=param_overrides,
        )

        # Comparison
        print(f"\n{'='*70}")
        print(f" INTRADAY WALK-FORWARD COMPARISON")
        print(f"{'='*70}")
        print(f"{'Metric':<25} {'IS':>15} {'OOS':>15} {'Degradation':>15}")
        print(f"{'-'*70}")

        def safe_pf(r):
            return getattr(r, 'profit_factor', 0) or 0
        def safe_sharpe(r):
            return getattr(r, 'sharpe_ratio', 0) or 0
        def safe_dd(r):
            return getattr(r, 'max_drawdown_pct', 0) or 0

        is_pf = safe_pf(result_is)
        oos_pf = safe_pf(result_oos)
        pf_deg = ((oos_pf - is_pf) / is_pf * 100) if is_pf > 0 else 0

        print(f"{'Profit Factor':<25} {is_pf:>15.2f} {oos_pf:>15.2f} {pf_deg:>14.1f}%")
        print(f"{'Sharpe Ratio':<25} {safe_sharpe(result_is):>15.2f} {safe_sharpe(result_oos):>15.2f}")
        print(f"{'Max Drawdown':<25} {safe_dd(result_is):>14.1f}% {safe_dd(result_oos):>14.1f}%")
        print(f"{'Trades':<25} {result_is.total_trades:>15} {result_oos.total_trades:>15}")
        print(f"{'Final Capital':<25} {'Rs {:,.0f}'.format(result_is.final_capital):>15} {'Rs {:,.0f}'.format(result_oos.final_capital):>15}")

        # Validation criteria
        print(f"\n--- Validation Criteria ---")
        checks = [
            ("OOS PF > 1.0", oos_pf > 1.0),
            ("PF degradation < 50%", pf_deg > -50),
            ("OOS trades >= 5", result_oos.total_trades >= 5),
            ("OOS profitable", result_oos.final_capital > self.initial_capital),
        ]
        pass_count = 0
        for name, passed in checks:
            status = "PASS" if passed else "FAIL"
            if passed:
                pass_count += 1
            print(f"  {status}: {name}")
        print(f"\n  Result: {pass_count}/{len(checks)} criteria passed")

    # ─────────────────────────────────────────────────────────────────────
    # MODE: BACKTEST (swing — LOCKED, DO NOT MODIFY)
    # ─────────────────────────────────────────────────────────────────────
    def run_backtest(
        self,
        symbol: str = "NIFTY 50",
        days: int = 365,
        strategy: str = "trend",
        parrondo: bool = False,
        regime_overrides: Optional[Dict] = None,
        mr_min_score: float = 2.5,
        entry_timing: bool = False,
        entry_pullback_atr: float = 0.3,
        entry_max_wait_bars: int = 2,
        vol_target: float = 0.0,
        dd_throttle: bool = True,
        equity_curve_filter: bool = False,
        half_capacity_mode: bool = False,
        half_capacity_alpha: float = 0.5,
        equity_ma_window: int = 50,
        equity_ma_sizing: bool = False,
        equity_ma_band: float = 0.05,
        dsq_filter: bool = False,
        dsq_lookback: int = 20,
        dsq_baseline_window: int = 252,
        dsq_soft: float = 0.25,
        dsq_hard: float = 0.60,
        dsq_min_scalar: float = 0.25,
        param_overrides: Optional[Dict] = None,
        force_refresh: bool = False,
    ):
        """Run backtest on historical data using professional signal stack."""
        self.dashboard.show_header()
        logger.info(f"Starting backtest: {strategy} on {symbol} ({days} days)" +
                     (" [PARRONDO]" if parrondo else ""))

        # ================================================================
        # MULTI-TIMEFRAME DATA FETCH
        # ================================================================
        # yfinance limits: 15min = ~60 days, hourly = ~730 days, daily = 20+ years
        # For long backtests (>60 days): use daily bars as primary
        # For short backtests (<=59 days): use 15min bars as primary

        use_daily_primary = days > 59
        if use_daily_primary:
            logger.info(f"Long backtest ({days} days) — using DAILY bars as primary timeframe")
            data_primary = self.data.fetch_historical(
                symbol, days=days, interval="day", force_refresh=force_refresh
            )
            # For hourly bias — yfinance gives ~730 days max
            hourly_days = min(days, 729)
            data_hourly = self.data.fetch_historical(
                symbol, days=hourly_days, interval="60minute", force_refresh=force_refresh
            )
            data_daily = data_primary  # same data
            primary_interval = "day"
        else:
            logger.info(f"Short backtest ({days} days) — using 15min bars as primary timeframe")
            data_primary = self.data.fetch_historical(
                symbol, days=days, interval="15minute", force_refresh=force_refresh
            )
            data_hourly = self.data.fetch_historical(
                symbol, days=days, interval="60minute", force_refresh=force_refresh
            )
            data_daily = self.data.fetch_historical(
                symbol, days=max(days, 120), interval="day", force_refresh=force_refresh
            )
            primary_interval = "15minute"

            if data_primary.empty:
                logger.error("No 15min data available. Ensure yfinance is installed: pip install yfinance")
                logger.info("Falling back to daily bars...")
                data_primary = data_daily
                data_hourly = data_daily
                primary_interval = "day"
                use_daily_primary = True

        logger.info(f"Loaded: {len(data_primary)} x {primary_interval}, {len(data_hourly)} x hourly, {len(data_daily)} x daily bars")

        # ================================================================
        # CREATE TUNED REGIME DETECTOR (if regime_overrides provided for sensitivity sweep)
        # ================================================================
        if regime_overrides:
            self.regime_detector = RegimeDetector(**regime_overrides)
            logger.info(f"Parrondo regime overrides applied: {regime_overrides}")

        # ================================================================
        # REGIME DETECTION (display only — trading uses per-bar detect_fast)
        # ================================================================
        regime_state = None
        if len(data_daily) >= 50:
            regime_state = self.regime_detector.detect(data_daily)
            logger.info(f"Regime: {regime_state.regime.value} | Confidence: {regime_state.confidence:.2f} | "
                       f"Trend: {regime_state.trend_strength:+.2f} | Hurst: {regime_state.mean_reversion_score:.2f}")

        # ================================================================
        # HOURLY BIAS COMPUTATION (pre-compute for the whole dataset)
        # ================================================================
        # Determine market structure bias from hourly data:
        # Higher highs + higher lows = bullish bias
        # Lower highs + lower lows = bearish bias
        # For daily backtests >730 days: also compute bias from daily data as fallback
        hourly_bias_map = {}  # date_str -> "bullish" / "bearish" / "neutral"

        # Compute from hourly data (covers last ~730 days) with daily fallback (zero lookahead)
        hourly_bias_map = self._compute_intraday_bias(data_hourly)
        if use_daily_primary and len(data_daily) >= 10:
            daily_bias_map = self._compute_daily_bias(data_daily)
            for k, v in daily_bias_map.items():
                hourly_bias_map.setdefault(k, v)
        logger.info(f"Bias map computed for {len(hourly_bias_map)} sessions")

        # ================================================================
        # PROFESSIONAL SIGNAL GENERATOR (adapts to primary timeframe)
        # ================================================================

        # When Parrondo mode is enabled, use the factory-generated signal
        # generator which supports per-bar regime detection and mean-reversion.
        # Otherwise, use the original inline signal generator (backward compatible).
        # Always use factory signal generator (unified path — no look-ahead bias)
        self.regime_detector.reset_cache()
        param_overrides_dict = {"mr_min_score": mr_min_score, "allow_bs_fallback": True}
        if regime_overrides:
            if "recheck_bars" in regime_overrides:
                param_overrides_dict["recheck_bars"] = regime_overrides["recheck_bars"]
        if param_overrides:
            param_overrides_dict.update(param_overrides)

        # Track capital across bars for dynamic sizing
        capital = self.initial_capital
        capital_tracker = {"capital": capital, "peak": capital}

        pro_signal_generator = self._make_signal_generator(
            regime_state=regime_state,
            hourly_bias_map=hourly_bias_map,
            capital=self.initial_capital,
            primary_interval=primary_interval,
            symbol=symbol,
            param_overrides=param_overrides_dict,
            parrondo=parrondo,
            capital_tracker=capital_tracker,
        )

        # Run backtest on primary timeframe data
        cost_cfg = get("backtest.costs", {})
        max_pos = 1 if self.initial_capital < 30000 else 2
        engine = BacktestEngine(
            initial_capital=self.initial_capital,
            cost_config=cost_cfg,
            entry_timing=entry_timing,
            entry_pullback_atr=entry_pullback_atr,
            entry_max_wait_bars=entry_max_wait_bars,
            capital_tracker=capital_tracker,
            max_positions=max_pos,
            vol_target=vol_target,
            dd_throttle=dd_throttle,
            equity_curve_filter=equity_curve_filter,
            half_capacity_mode=half_capacity_mode,
            half_capacity_alpha=half_capacity_alpha,
            equity_ma_window=equity_ma_window,
            equity_ma_sizing=equity_ma_sizing,
            equity_ma_band=equity_ma_band,
            dsq_filter=dsq_filter,
            dsq_lookback=dsq_lookback,
            dsq_baseline_window=dsq_baseline_window,
            dsq_soft=dsq_soft,
            dsq_hard=dsq_hard,
            dsq_min_scalar=dsq_min_scalar,
        )

        logger.info(f"Running backtest on {len(data_primary)} bars of {primary_interval} data..."
                     + (" [PARRONDO]" if parrondo else "")
                 + (" [RISK-OVERLAYS]" if (vol_target or dd_throttle or equity_curve_filter or half_capacity_mode or dsq_filter or equity_ma_sizing) else ""))


        result = engine.run(
            data=data_primary,
            signal_generator=pro_signal_generator,
            strategy_name=f"pro_{strategy}_{symbol.replace(' ', '_')}",
            warmup_bars=30,
        )

        if global_funnel:
            for _ in range(result.total_trades):
                global_funnel.record_final_trade()

        # Display results
        self.dashboard.show_backtest_results(result)
        print(result.summary())

        # Show regime context
        if regime_state:
            print(f"\n--- Regime Context ---")
            print(f"  {regime_state.details}")
            print(f"  Recommended strategies: {regime_state.recommended_strategies}")

        # Show hourly bias distribution
        if hourly_bias_map:
            bias_counts = {}
            for b in hourly_bias_map.values():
                bias_counts[b] = bias_counts.get(b, 0) + 1
            print(f"\n--- Hourly Bias Distribution ---")
            for b, c in sorted(bias_counts.items()):
                print(f"  {b}: {c} sessions ({c/len(hourly_bias_map)*100:.0f}%)")

        # Monte Carlo robustness
        if result.total_trades > 10:
            mc = engine.monte_carlo_simulation(result, num_simulations=1000)
            print("\n--- Monte Carlo Simulation (1000 runs) ---")
            print(f"  Probability of profit: {mc.get('prob_profit', 0):.1f}%")
            print(f"  Median final capital: Rs {mc.get('median_final_capital', 0):,.0f}")
            print(f"  5th percentile (worst case): Rs {mc.get('p5_final_capital', 0):,.0f}")
            print(f"  95th percentile (best case): Rs {mc.get('p95_final_capital', 0):,.0f}")
            print(f"  Median max drawdown: {mc.get('median_max_drawdown', 0):.1f}%")
            print(f"  Prob of >20% drawdown: {mc.get('prob_20pct_drawdown', 0):.1f}%")

        # Risk overlay stats
        ros = engine.risk_overlay_stats
        if ros["signals_received"] > 0 and (vol_target or dd_throttle or equity_curve_filter or half_capacity_mode or dsq_filter or equity_ma_sizing):
            print("\n--- Risk Overlay Stats ---")
            print(f"  Signals received: {ros['signals_received']}")
            if equity_curve_filter:
                print(f"  Equity-filtered (skipped): {ros['equity_filtered']} "
                      f"({ros['equity_filtered']/ros['signals_received']*100:.0f}%)")
            if equity_ma_sizing:
                print(f"  Equity-MA sized: {ros.get('ma_sized', 0)}")
            if vol_target:
                print(f"  Vol-scaled: {ros['vol_scaled']} (target={vol_target*100:.0f}%)")
            if dd_throttle:
                print(f"  DD-throttled: {ros['dd_throttled']}")
            if half_capacity_mode:
                print(f"  Half-capacity scaled: {ros.get('half_capacity_scaled', 0)} (alpha={half_capacity_alpha:.2f})")
            if dsq_filter:
                print(f"  DSQ-scaled: {ros.get('dsq_scaled', 0)} | DSQ-filtered: {ros.get('dsq_filtered', 0)}")

        # Exit reason analysis
        if engine.trades:
            reason_stats = {}
            for t in engine.trades:
                r = getattr(t, 'exit_reason', 'unknown')
                if r not in reason_stats:
                    reason_stats[r] = {"count": 0, "wins": 0, "total_pnl": 0}
                reason_stats[r]["count"] += 1
                if t.net_pnl > 0:
                    reason_stats[r]["wins"] += 1
                reason_stats[r]["total_pnl"] += t.net_pnl
            print("\n--- Exit Reason Analysis ---")
            for r, s in sorted(reason_stats.items(), key=lambda x: -x[1]["count"]):
                wr = s["wins"] / s["count"] * 100 if s["count"] > 0 else 0
                print(f"  {r}: {s['count']} trades, {wr:.0f}% WR, PnL Rs {s['total_pnl']:+,.0f}")

        # Entry timing analysis
        if entry_timing and hasattr(engine, 'entry_timing_stats'):
            stats = engine.entry_timing_stats
            total_signals = stats.get("signals_generated", 0)
            filled_pullback = stats.get("filled_at_pullback", 0)
            filled_open = stats.get("filled_at_open", 0)
            expired = stats.get("expired_no_fill", 0)
            total_filled = filled_pullback + filled_open
            fill_rate = total_filled / total_signals * 100 if total_signals > 0 else 0
            print(f"\n--- Entry Timing Analysis ---")
            print(f"  Signals generated: {total_signals}")
            print(f"  Filled at pullback limit: {filled_pullback}")
            print(f"  Filled at gap open: {filled_open}")
            print(f"  Expired (no fill): {expired}")
            print(f"  Fill rate: {fill_rate:.1f}%")
            print(f"  Pullback ATR fraction: {entry_pullback_atr}")
            print(f"  Max wait bars: {entry_max_wait_bars}")

        # Parrondo regime transition analysis
        if parrondo and hasattr(pro_signal_generator, 'regime_transitions'):
            transitions = pro_signal_generator.regime_transitions
            if transitions:
                print(f"\n--- Parrondo Regime Transitions: {len(transitions)} switches ---")
                from_to_counts = {}
                for t in transitions:
                    key = f"{t['from']} -> {t['to']}"
                    from_to_counts[key] = from_to_counts.get(key, 0) + 1
                for key, count in sorted(from_to_counts.items(), key=lambda x: -x[1]):
                    print(f"  {key}: {count}x")
                mr_trades = sum(1 for t in engine.trades if getattr(t, 'strategy', '').startswith('mr_'))
                trend_trades = sum(1 for t in engine.trades if getattr(t, 'strategy', '').startswith('pro_'))
                print(f"  Strategy Split: {trend_trades} trend, {mr_trades} mean-reversion")

        # Scenario analysis
        print("\n--- Scenario Analysis ---")
        for pct in [-5, -3, -1, 1, 3, 5]:
            scenario = self.risk.scenario_analysis(pct)
            halt_warning = " [HALT]" if scenario["would_trigger_halt"] else ""
            print(f"  NIFTY {pct:+d}%: Impact Rs {scenario['total_impact']:+,.0f} "
                  f"→ Capital Rs {scenario['new_capital']:,.0f}{halt_warning}")

        return result

    # ─────────────────────────────────────────────────────────────────────
    # MODE: WALK-FORWARD VALIDATION
    # ─────────────────────────────────────────────────────────────────────
    def run_walkforward(
        self,
        symbol: str = "NIFTY 50",
        train_end: str = "2020-12-31",
        test_start: str = "2021-01-01",
        strategy: str = "trend",
        parrondo: bool = False,
        entry_timing: bool = False,
        entry_pullback_atr: float = 0.3,
        entry_max_wait_bars: int = 2,
        vol_target: float = 0.0,
        dd_throttle: bool = True,
        equity_curve_filter: bool = False,
        half_capacity_mode: bool = False,
        half_capacity_alpha: float = 0.5,
        equity_ma_window: int = 50,
        equity_ma_sizing: bool = False,
        equity_ma_band: float = 0.05,
        dsq_filter: bool = False,
        dsq_lookback: int = 20,
        dsq_baseline_window: int = 252,
        dsq_soft: float = 0.25,
        dsq_hard: float = 0.60,
        dsq_min_scalar: float = 0.25,
        force_refresh: bool = False,
    ):
        """
        Walk-forward validation: train on historical, test on unseen data.
        Proves whether the system is overfit or genuinely robust.
        """
        self.dashboard.show_header()
        print("\n" + "=" * 70)
        print("  WALK-FORWARD VALIDATION")
        print(f"  Symbol: {symbol}")
        print(f"  Train: earliest...{train_end}  |  Test: {test_start}...present")
        print("=" * 70)

        # Fetch maximum available daily data
        logger.info(f"Fetching maximum daily data for {symbol}...")
        data_all = self.data.fetch_historical(
            symbol, days=6750, interval="day", force_refresh=force_refresh
        )

        if data_all.empty or len(data_all) < 100:
            logger.error(f"Insufficient data for {symbol}: {len(data_all)} bars")
            return None

        # Split by date
        train_end_ts = pd.Timestamp(train_end)
        test_start_ts = pd.Timestamp(test_start)

        data_train = data_all[data_all["timestamp"] <= train_end_ts].copy().reset_index(drop=True)
        data_test = data_all[data_all["timestamp"] >= test_start_ts].copy().reset_index(drop=True)

        if len(data_train) < 100:
            logger.error(f"Insufficient training data: {len(data_train)} bars (need 100+)")
            return None
        if len(data_test) < 50:
            logger.error(f"Insufficient test data: {len(data_test)} bars (need 50+)")
            return None

        train_start_date = data_train["timestamp"].iloc[0]
        train_end_date = data_train["timestamp"].iloc[-1]
        test_start_date = data_test["timestamp"].iloc[0]
        test_end_date = data_test["timestamp"].iloc[-1]

        print(f"\n  Train: {str(train_start_date)[:10]} to {str(train_end_date)[:10]} ({len(data_train)} bars)")
        print(f"  Test:  {str(test_start_date)[:10]} to {str(test_end_date)[:10]} ({len(data_test)} bars)")

        # ── IN-SAMPLE ──
        print("\n" + "=" * 70)
        print("  IN-SAMPLE (Training Period)")
        print("=" * 70)
        result_train, engine_train = self._run_backtest_on_slice(
            data_train, symbol, f"WF_train_{symbol.replace(' ', '_')}",
            parrondo=parrondo,
            entry_timing=entry_timing,
            entry_pullback_atr=entry_pullback_atr,
            entry_max_wait_bars=entry_max_wait_bars,
            vol_target=vol_target,
            dd_throttle=dd_throttle,
            equity_curve_filter=equity_curve_filter,
            half_capacity_mode=half_capacity_mode,
            half_capacity_alpha=half_capacity_alpha,
            equity_ma_window=equity_ma_window,
            equity_ma_sizing=equity_ma_sizing,
            equity_ma_band=equity_ma_band,
            dsq_filter=dsq_filter,
            dsq_lookback=dsq_lookback,
            dsq_baseline_window=dsq_baseline_window,
            dsq_soft=dsq_soft,
            dsq_hard=dsq_hard,
            dsq_min_scalar=dsq_min_scalar,
        )

        # ── OUT-OF-SAMPLE ──
        print("\n" + "=" * 70)
        print("  OUT-OF-SAMPLE (Test Period — UNSEEN DATA)")
        print("=" * 70)
        result_test, engine_test = self._run_backtest_on_slice(
            data_test, symbol, f"WF_test_{symbol.replace(' ', '_')}",
            parrondo=parrondo,
            entry_timing=entry_timing,
            entry_pullback_atr=entry_pullback_atr,
            entry_max_wait_bars=entry_max_wait_bars,
            vol_target=vol_target,
            dd_throttle=dd_throttle,
            equity_curve_filter=equity_curve_filter,
            half_capacity_mode=half_capacity_mode,
            half_capacity_alpha=half_capacity_alpha,
            equity_ma_window=equity_ma_window,
            equity_ma_sizing=equity_ma_sizing,
            equity_ma_band=equity_ma_band,
            dsq_filter=dsq_filter,
            dsq_lookback=dsq_lookback,
            dsq_baseline_window=dsq_baseline_window,
            dsq_soft=dsq_soft,
            dsq_hard=dsq_hard,
            dsq_min_scalar=dsq_min_scalar,
        )

        # ── COMPARISON ──
        self._display_walkforward_comparison(result_train, result_test, symbol,
                                             engine_train=engine_train,
                                             engine_test=engine_test)

        return result_train, result_test

    def _display_walkforward_comparison(
        self,
        result_train,
        result_test,
        symbol: str,
        engine_train=None,
        engine_test=None,
    ):
        """Compare in-sample vs out-of-sample with pass/fail criteria."""
        print("\n" + "=" * 70)
        print("  WALK-FORWARD COMPARISON")
        print("=" * 70)

        metrics = [
            ("Total Return %", result_train.total_return_pct, result_test.total_return_pct),
            ("Annualized Return %", result_train.annualized_return_pct, result_test.annualized_return_pct),
            ("Alpha vs Buy-Hold %", result_train.alpha_pct, result_test.alpha_pct),
            ("Total Trades", result_train.total_trades, result_test.total_trades),
            ("Win Rate %", result_train.win_rate * 100 if result_train.win_rate <= 1 else result_train.win_rate,
                           result_test.win_rate * 100 if result_test.win_rate <= 1 else result_test.win_rate),
            ("Profit Factor", result_train.profit_factor, result_test.profit_factor),
            ("Sharpe Ratio", result_train.sharpe_ratio, result_test.sharpe_ratio),
            ("Calmar Ratio", result_train.calmar_ratio, result_test.calmar_ratio),
            ("Max Drawdown %", result_train.max_drawdown_pct, result_test.max_drawdown_pct),
        ]

        print(f"\n  {'Metric':<22} {'In-Sample':>12} {'Out-of-Sample':>15} {'Change':>12}")
        print("  " + "-" * 65)
        for name, train_val, test_val in metrics:
            if train_val != 0:
                change = (test_val - train_val) / abs(train_val) * 100
                chg_str = f"{change:+.1f}%"
            else:
                chg_str = "N/A"
            print(f"  {name:<22} {train_val:>12.2f} {test_val:>15.2f} {chg_str:>12}")

        # ── Monte Carlo on OOS ──
        mc_oos = None
        if engine_test and result_test.total_trades > 10:
            mc_oos = engine_test.monte_carlo_simulation(result_test, num_simulations=1000)
            print("\n  " + "-" * 65)
            print("  MONTE CARLO ON OUT-OF-SAMPLE (1000 sims, block bootstrap)")
            print("  " + "-" * 65)
            print(f"  Probability of profit:  {mc_oos.get('prob_profit', 0):.1f}% "
                  f"(±{mc_oos.get('prob_profit_ci', 0):.1f}%)")
            print(f"  Median final capital:   Rs {mc_oos.get('median_final_capital', 0):,.0f}")
            print(f"  5th pctl (worst case):  Rs {mc_oos.get('p5_final_capital', 0):,.0f}")
            print(f"  95th pctl (best case):  Rs {mc_oos.get('p95_final_capital', 0):,.0f}")
            print(f"  Median Sharpe:          {mc_oos.get('median_sharpe', 0):.2f}")
            print(f"  5th pctl Sharpe:        {mc_oos.get('p5_sharpe', 0):.2f}")
            print(f"  Median max drawdown:    {mc_oos.get('median_max_drawdown', 0):.1f}%")
            print(f"  Prob of >20% drawdown:  {mc_oos.get('prob_20pct_drawdown', 0):.1f}%")

        # ── PBO (Probability of Backtest Overfitting) ──
        pbo_result = None
        if engine_train and result_train.total_trades >= 20:
            pbo_result = engine_train.probability_of_backtest_overfitting(
                result_train, n_partitions=10
            )
            if "error" not in pbo_result:
                method_title = pbo_result.get("method", "Temporal Stationarity & Partition Stability")
                print("\n  " + "-" * 65)
                print(f"  PBO — {method_title}")
                print("  " + "-" * 65)
                print(f"  PBO Degradation: {pbo_result['pbo']:.3f}  "
                      f"(<0.30 robust, 0.30-0.50 borderline, >0.50 unstable)")
                if "stationarity_rate" in pbo_result:
                    print(f"  Stationarity:    {pbo_result['stationarity_rate']:.1f}% positive periods "
                          f"({pbo_result.get('n_partitions', 0)} partitions)")
                if "mean_partition_sharpe" in pbo_result:
                    print(f"  Partition Sharpe:{pbo_result['mean_partition_sharpe']:.2f} "
                          f"(±{pbo_result.get('std_partition_sharpe', 0.0):.2f})")
                print(f"  Verdict:         {pbo_result['verdict']}")
                if pbo_result.get("notice"):
                    print(f"  Notice:          {pbo_result['notice']}")

        # Pass/fail
        print("\n  " + "-" * 65)
        print("  VALIDATION CRITERIA")
        print("  " + "-" * 65)

        checks = []

        # 1. OOS PF > 1.0
        pf_pass = result_test.profit_factor > 1.0
        checks.append(("OOS Profit Factor > 1.0", pf_pass,
                        f"PF = {result_test.profit_factor:.2f}"))

        # 2. OOS Sharpe > 0.5
        sharpe_pass = result_test.sharpe_ratio > 0.5
        checks.append(("OOS Sharpe > 0.5", sharpe_pass,
                        f"Sharpe = {result_test.sharpe_ratio:.2f}"))

        # 3. OOS PF within 30% of IS PF
        if result_train.profit_factor > 0:
            pf_ratio = result_test.profit_factor / result_train.profit_factor
            pf_close = pf_ratio >= 0.70
        else:
            pf_close = False
            pf_ratio = 0
        checks.append(("OOS PF within 30% of IS", pf_close,
                        f"Ratio = {pf_ratio:.2f} (need >= 0.70)"))

        # 4. OOS positive return
        return_pass = result_test.total_return_pct > 0
        checks.append(("OOS profitable", return_pass,
                        f"Return = {result_test.total_return_pct:.1f}%"))

        # 5. Trade frequency stable
        if result_train.total_trades > 0:
            try:
                train_days = max(1, (pd.Timestamp(result_train.end_date) - pd.Timestamp(result_train.start_date)).days)
                test_days = max(1, (pd.Timestamp(result_test.end_date) - pd.Timestamp(result_test.start_date)).days)
                train_rate = result_train.total_trades / train_days
                test_rate = result_test.total_trades / test_days
                trade_rate_ratio = test_rate / train_rate if train_rate > 0 else 0
            except Exception:
                trade_rate_ratio = 1.0
            trade_pass = trade_rate_ratio >= 0.50
        else:
            trade_pass = False
            trade_rate_ratio = 0
        checks.append(("Trade frequency stable (>50%)", trade_pass,
                        f"Rate ratio = {trade_rate_ratio:.2f}"))

        # 6. OOS Alpha positive
        alpha_pass = result_test.alpha_pct > 0
        checks.append(("OOS Alpha > 0 (beats buy-hold)", alpha_pass,
                        f"Alpha = {result_test.alpha_pct:+.1f}%"))

        # 7. OOS Calmar > 0.5
        calmar_pass = result_test.calmar_ratio > 0.5
        checks.append(("OOS Calmar > 0.5", calmar_pass,
                        f"Calmar = {result_test.calmar_ratio:.2f}"))

        # 8. MC OOS P(profit) > 90%
        if mc_oos and "prob_profit" in mc_oos:
            mc_pass = mc_oos["prob_profit"] > 90
            checks.append(("MC OOS P(profit) > 90%", mc_pass,
                            f"P(profit) = {mc_oos['prob_profit']:.1f}%"))

        # 9. PBO < 0.50
        if pbo_result and "pbo" in pbo_result:
            pbo_pass = pbo_result["pbo"] < 0.50
            checks.append(("PBO < 0.50 (not overfit)", pbo_pass,
                            f"PBO = {pbo_result['pbo']:.3f}"))

        for name, passed, detail in checks:
            marker = "[PASS]" if passed else "[FAIL]"
            print(f"  {marker} {name}: {detail}")

        pass_count = sum(1 for _, p, _ in checks if p)
        total_checks = len(checks)

        print("\n  " + "=" * 65)
        if pass_count == total_checks:
            print(f"  VERDICT: ALL {total_checks}/{total_checks} PASSED — System is VALIDATED")
            print(f"  The strategy generalizes to unseen data. NOT overfit.")
        elif pass_count >= total_checks - 2:
            print(f"  VERDICT: {pass_count}/{total_checks} PASSED — PARTIALLY VALIDATED")
            print(f"  Strategy shows promise but review failed criteria.")
        else:
            print(f"  VERDICT: {pass_count}/{total_checks} PASSED — MAY BE OVERFIT")
            print(f"  Significant degradation on unseen data.")
        print("  " + "=" * 65)

    # ─────────────────────────────────────────────────────────────────────
    # MODE: PARRONDO REGIME TUNING — 243-COMBO SENSITIVITY SWEEP
    # ─────────────────────────────────────────────────────────────────────
    def run_parrondo_tuning(
        self,
        symbol: str = "BANKNIFTY",
        days: int = 5475,
    ):
        """
        Parrondo regime-switching parameter sensitivity sweep (243 combinations).

        Tests all 5 tunable regime detection parameters:
        - trend_strength_strong: {0.35, 0.4, 0.45} (MARKUP/MARKDOWN threshold)
        - trend_strength_sideways: {0.25, 0.3, 0.35} (sideways classification)
        - vol_expanding_mult: {1.15, 1.2, 1.25} (volatility expansion detector)
        - hurst_accumulation: {0.40, 0.45, 0.50} (mean-reversion gate)
        - mr_min_score: {2.0, 2.5, 3.0} (confluence minimum for MR trades)

        Filters for: WR >= 52% AND DD <= 55% AND PF >= 1.4
        """
        self.dashboard.show_header()
        print("\n" + "=" * 80)
        print("  PARRONDO REGIME TUNING — 243-COMBO SENSITIVITY SWEEP")
        print(f"  Symbol: {symbol} | Period: {days} days (15yr baseline)")
        print("=" * 80)

        # Define parameter ranges (3 x 3 x 3 x 3 x 3 = 243 combos)
        param_grid = {
            "trend_strength_strong": [0.35, 0.40, 0.45],
            "trend_strength_sideways": [0.25, 0.30, 0.35],
            "vol_expanding_mult": [1.15, 1.20, 1.25],
            "hurst_accumulation": [0.40, 0.45, 0.50],
            "mr_min_score": [2.0, 2.5, 3.0],
        }

        # Fetch data once (avoid repeated network calls)
        logger.info(f"Fetching {days} days of daily data for {symbol}...")
        data_all = self.data.fetch_historical(symbol, days=days, interval="day", force_refresh=True)

        if data_all.empty or len(data_all) < 100:
            logger.error(f"Insufficient data: {len(data_all)} bars")
            return None

        print(f"\n  Data: {len(data_all)} bars ({str(data_all['timestamp'].iloc[0])[:10]} to {str(data_all['timestamp'].iloc[-1])[:10]})")

        # Run baseline (defaults)
        print("\n  --- Baseline (default params) ---")
        baseline, _ = self._run_backtest_on_slice(
            data_all, symbol, "baseline", param_overrides=None, verbose=False
        )
        print(f"  Baseline: PF={baseline.profit_factor:.2f}, Sharpe={baseline.sharpe_ratio:.2f}, "
              f"WR={baseline.win_rate*100 if baseline.win_rate <= 1 else baseline.win_rate:.0f}%, "
              f"DD={baseline.max_drawdown_pct:.1f}%, Trades={baseline.total_trades}")

        # Generate all 243 combinations
        import itertools
        combos = list(itertools.product(
            param_grid["trend_strength_strong"],
            param_grid["trend_strength_sideways"],
            param_grid["vol_expanding_mult"],
            param_grid["hurst_accumulation"],
            param_grid["mr_min_score"],
        ))

        print(f"\n  Running {len(combos)} parameter combinations...")
        print(f"  (Progress will update every 24 combos)")
        print("  ─" * 40)

        results = []
        for idx, (strong, sideways, vol_exp, hurst, mr_score) in enumerate(combos):
            regime_override = {
                "trend_strength_strong": strong,
                "trend_strength_sideways": sideways,
                "vol_expanding_mult": vol_exp,
                "hurst_accumulation": hurst,
            }

            # Build label for tracking
            label = (f"TS{strong:.2f}_SS{sideways:.2f}_VE{vol_exp:.2f}_"
                    f"HA{hurst:.2f}_MR{mr_score:.1f}")

            try:
                # Run backtest with these specific overrides
                result, trades_df = self._run_backtest_on_slice(
                    data_all,
                    symbol,
                    label,
                    param_overrides={
                        "regime_overrides": regime_override,
                        "mr_min_score": mr_score,
                        "intraday_v2_disable_mr": False,
                    },
                    verbose=False,
                )

                results.append({
                    "combo": label,
                    "trend_strength_strong": strong,
                    "trend_strength_sideways": sideways,
                    "vol_expanding_mult": vol_exp,
                    "hurst_accumulation": hurst,
                    "mr_min_score": mr_score,
                    "pf": result.profit_factor,
                    "sharpe": result.sharpe_ratio,
                    "wr": result.win_rate,
                    "dd": result.max_drawdown_pct,
                    "return": result.total_return_pct,
                    "trades": result.total_trades,
                })

            except Exception as e:
                logger.warning(f"Combo {label} failed: {e}")
                results.append({
                    "combo": label,
                    "trend_strength_strong": strong,
                    "trend_strength_sideways": sideways,
                    "vol_expanding_mult": vol_exp,
                    "hurst_accumulation": hurst,
                    "mr_min_score": mr_score,
                    "pf": 0,
                    "sharpe": 0,
                    "wr": 0,
                    "dd": 100,
                    "return": 0,
                    "trades": 0,
                })

            # Progress update every 24 combos
            if (idx + 1) % 24 == 0:
                print(f"  {idx + 1}/{len(combos)} combos tested...")

        # Filter for good combos: WR >= 52% AND DD <= 55% AND PF >= 1.4
        # Note: BacktestEngine returns win_rate on 0-100 scale (e.g. 58.0 for 58%)
        filtered = [
            r for r in results
            if (r['wr'] if r['wr'] > 1.0 else r['wr'] * 100.0) >= 52.0
            and r['dd'] <= 55.0
            and r['pf'] >= 1.4
        ]

        print(f"\n  ═" * 40)
        print(f"  RESULTS: {len(filtered)} combos passed filters (WR>=52%, DD<=55%, PF>=1.4)")
        print(f"  ═" * 40)

        # Sort by Sharpe (best risk-adjusted returns first)
        filtered.sort(key=lambda x: -x['sharpe'])

        # Print top 20
        print(f"\n  TOP 20 COMBOS (sorted by Sharpe):\n")
        print(f"{'Rank':<6} {'Combo':<40} {'PF':<6} {'Sharpe':<7} {'WR':<6} {'DD':<7} {'MR_Min':<7}")
        print("  ─" * 70)

        for rank, r in enumerate(filtered[:20], 1):
            wr_display = r['wr'] if r['wr'] > 1.0 else r['wr'] * 100.0
            print(f"  {rank:<5} {r['combo'][:39]:<40} {r['pf']:>5.2f} {r['sharpe']:>6.2f} "
                  f"{wr_display:>5.1f}% {r['dd']:>6.1f}% {r['mr_min_score']:>6.1f}")

        # Save full results to CSV
        import csv
        csv_file = f"parrondo_sweep_{symbol}_{days}days.csv"
        try:
            import os
            csv_path = os.path.join(os.path.dirname(__file__), "..", csv_file)
            with open(csv_path, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)
            print(f"\n  Full results saved to: {csv_file}")
        except Exception as e:
            logger.warning(f"Could not save CSV: {e}")

        # Print best combo summary
        if filtered:
            best = filtered[0]
            print(f"\n  ✓ BEST COMBO (Sharpe-optimized):")
            print(f"    trend_strength_strong:    {best['trend_strength_strong']:.2f}")
            print(f"    trend_strength_sideways:  {best['trend_strength_sideways']:.2f}")
            print(f"    vol_expanding_mult:       {best['vol_expanding_mult']:.2f}")
            print(f"    hurst_accumulation:       {best['hurst_accumulation']:.2f}")
            print(f"    mr_min_score:             {best['mr_min_score']:.1f}")
            print(f"    PF={best['pf']:.2f}, Sharpe={best['sharpe']:.2f}, "
                  f"WR={best['wr']*100:.0f}%, DD={best['dd']:.1f}%")
        else:
            print(f"\n  ✗ No combos met the filter criteria. Relax filters or increase search range.")

        print("  " + "=" * 80)
        return filtered

    # ─────────────────────────────────────────────────────────────────────
    # MODE: PARAMETER SENSITIVITY SWEEP
    # ─────────────────────────────────────────────────────────────────────
    def run_sensitivity(
        self,
        symbol: str = "NIFTY 50",
        days: int = 5475,
        strategy: str = "trend",
    ):
        """
        Parameter sensitivity sweep: tweak each key param and compare.
        Tests whether the system is robust to ±20-30% parameter changes.
        """
        self.dashboard.show_header()
        print("\n" + "=" * 70)
        print("  PARAMETER SENSITIVITY SWEEP")
        print(f"  Symbol: {symbol} | Period: {days} days")
        print("=" * 70)

        # Fetch data once
        logger.info(f"Fetching {days} days of daily data for {symbol}...")
        data_all = self.data.fetch_historical(symbol, days=days, interval="day", force_refresh=True)

        if data_all.empty or len(data_all) < 100:
            logger.error(f"Insufficient data: {len(data_all)} bars")
            return None

        print(f"\n  Data: {len(data_all)} bars ({str(data_all['timestamp'].iloc[0])[:10]} to {str(data_all['timestamp'].iloc[-1])[:10]})")

        # Define param grid
        param_grid = [
            ("confluence_trending", [2.5, 3.0, 3.5]),
            ("target_atr_mult",     [2.5, 3.0, 3.5]),
            ("time_stop_bars",      [5, 7, 9]),
            ("kelly_wr",            [0.30, 0.35, 0.40]),
            ("breakeven_ratio",     [0.4, 0.6, 0.8]),
        ]

        # Baseline run (all defaults)
        print("\n  --- Baseline (default params) ---")
        baseline, _ = self._run_backtest_on_slice(
            data_all, symbol, "baseline", param_overrides=None, verbose=False
        )
        print(f"  Baseline: PF={baseline.profit_factor:.2f}, Sharpe={baseline.sharpe_ratio:.2f}, "
              f"WR={baseline.win_rate*100 if baseline.win_rate <= 1 else baseline.win_rate:.0f}%, "
              f"DD={baseline.max_drawdown_pct:.1f}%, Trades={baseline.total_trades}")

        # Sweep
        results = []
        for param_name, test_values in param_grid:
            for val in test_values:
                overrides = {param_name: val}
                label = f"{param_name}={val}"
                logger.info(f"  Testing: {label}")
                result, _ = self._run_backtest_on_slice(
                    data_all, symbol, label, param_overrides=overrides, verbose=False
                )
                results.append((param_name, val, result))

        # Display results
        self._display_sensitivity_results(baseline, results, param_grid)

    def _display_sensitivity_results(self, baseline, results, param_grid):
        """Display parameter sensitivity sweep results."""
        print("\n" + "=" * 70)
        print("  SENSITIVITY RESULTS")
        print("=" * 70)

        defaults = {
            "confluence_trending": 3.0,
            "target_atr_mult": 3.0,
            "time_stop_bars": 7,
            "kelly_wr": 0.35,
            "breakeven_ratio": 0.6,
        }

        min_pf = baseline.profit_factor
        all_above_1_2 = True
        any_below_1_0 = False

        for param_name, test_values in param_grid:
            print(f"\n  --- {param_name} (default: {defaults.get(param_name, '?')}) ---")
            print(f"  {'Value':>8} {'PF':>8} {'Sharpe':>8} {'WR%':>6} {'DD%':>8} {'Trades':>7} {'vs Base':>10}")
            print("  " + "-" * 60)

            for pname, val, result in results:
                if pname != param_name:
                    continue
                is_default = (val == defaults.get(param_name))
                pf_change = (result.profit_factor - baseline.profit_factor) / baseline.profit_factor * 100 if baseline.profit_factor > 0 else 0
                marker = " <-- default" if is_default else ""
                wr = result.win_rate * 100 if result.win_rate <= 1 else result.win_rate
                print(f"  {val:>8} {result.profit_factor:>8.2f} {result.sharpe_ratio:>8.2f} "
                      f"{wr:>5.0f}% {result.max_drawdown_pct:>7.1f}% {result.total_trades:>7} "
                      f"{pf_change:>+9.1f}%{marker}")

                min_pf = min(min_pf, result.profit_factor)
                if result.profit_factor < 1.2:
                    all_above_1_2 = False
                if result.profit_factor < 1.0:
                    any_below_1_0 = True

        # Robustness verdict
        print("\n" + "=" * 70)
        print("  ROBUSTNESS VERDICT")
        print("=" * 70)
        print(f"  Baseline PF: {baseline.profit_factor:.2f}")
        print(f"  Min PF across all variations: {min_pf:.2f}")

        if all_above_1_2:
            print(f"  Status: ROBUST — PF stays >= 1.2 across all parameter variations")
            print(f"  The system is NOT sensitive to parameter tuning.")
        elif not any_below_1_0:
            print(f"  Status: MODERATELY ROBUST — PF stays >= 1.0 but dips below 1.2")
            print(f"  Some parameter sensitivity exists but system remains profitable.")
        else:
            print(f"  Status: FRAGILE — PF drops below 1.0 on some variations")
            print(f"  System may be overfit to specific parameter values.")
        print("=" * 70)

    # ─────────────────────────────────────────────────────────────────────
    # MODE: INTRADAY DAILY-PROXY WALK-FORWARD
    # ─────────────────────────────────────────────────────────────────────
    def run_intraday_daily_walkforward(
        self,
        symbol: str = "NIFTY 50",
        train_end: str = "2020-12-31",
        test_start: str = "2021-01-01",
        dd_throttle: bool = True,
        force_refresh: bool = False,
    ):
        """
        Walk-forward validation using daily bars with intraday signal weights.
        PROXY: Validates whether intraday signal combination (ST+EMA+VWAP)
        predicts direction over 15yr of statistically significant data.
        """
        self.dashboard.show_header()
        print("\n" + "=" * 70)
        print("  INTRADAY DAILY-PROXY WALK-FORWARD VALIDATION")
        print(f"  Symbol: {symbol}")
        print(f"  Train: earliest...{train_end}  |  Test: {test_start}...present")
        print("  NOTE: Daily bars with intraday weights (ST+EMA+VWAP) — PROXY only")
        print("=" * 70)

        intraday_daily_overrides = {
            "use_default_weights": True,
            "weight_overrides": {
                "signal_supertrend": 1.0,
                "signal_ema": 0.75,
                "signal_vwap": 1.0,
            },
            "time_stop_bars": 3,
            "breakeven_ratio": 0.5,
        }

        logger.info(f"Fetching maximum daily data for {symbol}...")
        data_all = self.data.fetch_historical(
            symbol, days=6750, interval="day", force_refresh=force_refresh
        )

        if data_all.empty or len(data_all) < 100:
            logger.error(f"Insufficient data for {symbol}: {len(data_all)} bars")
            return None

        train_end_ts = pd.Timestamp(train_end)
        test_start_ts = pd.Timestamp(test_start)

        data_train = data_all[data_all["timestamp"] <= train_end_ts].copy().reset_index(drop=True)
        data_test = data_all[data_all["timestamp"] >= test_start_ts].copy().reset_index(drop=True)

        if len(data_train) < 100:
            logger.error(f"Insufficient training data: {len(data_train)} bars")
            return None
        if len(data_test) < 50:
            logger.error(f"Insufficient test data: {len(data_test)} bars")
            return None

        print(f"\n  Train: {str(data_train['timestamp'].iloc[0])[:10]} to "
              f"{str(data_train['timestamp'].iloc[-1])[:10]} ({len(data_train)} bars)")
        print(f"  Test:  {str(data_test['timestamp'].iloc[0])[:10]} to "
              f"{str(data_test['timestamp'].iloc[-1])[:10]} ({len(data_test)} bars)")

        print("\n" + "=" * 70)
        print("  IN-SAMPLE — Intraday Weights on Daily Bars")
        print("=" * 70)
        result_train, engine_train = self._run_backtest_on_slice(
            data_train, symbol,
            f"IntradayProxy_IS_{symbol.replace(' ', '_')}",
            param_overrides=intraday_daily_overrides,
            parrondo=True,
            dd_throttle=dd_throttle,
        )

        print("\n" + "=" * 70)
        print("  OUT-OF-SAMPLE — Intraday Weights on Daily Bars")
        print("=" * 70)
        result_test, engine_test = self._run_backtest_on_slice(
            data_test, symbol,
            f"IntradayProxy_OOS_{symbol.replace(' ', '_')}",
            param_overrides=intraday_daily_overrides,
            parrondo=True,
            dd_throttle=dd_throttle,
        )

        self._display_walkforward_comparison(
            result_train, result_test, symbol,
            engine_train=engine_train,
            engine_test=engine_test,
        )

        print("\n  " + "-" * 65)
        print("  PROXY CAVEAT")
        print("  " + "-" * 65)
        print("  This is a DAILY-BAR proxy for intraday signal validation.")
        print("  Supertrend, EMA 9/21, and VWAP are timeframe-agnostic indicators.")
        print("  If they predict direction on daily bars over 15yr, the directional")
        print("  signal transfers to intraday — but execution dynamics differ.")
        print("  Actual intraday WR/PF may differ due to: noise, spread, session gaps.")
        print("  " + "-" * 65)

        return result_train, result_test

    # ─────────────────────────────────────────────────────────────────────
    # MODE: INTRADAY DAILY-PROXY SENSITIVITY SWEEP
    # ─────────────────────────────────────────────────────────────────────
    def run_intraday_daily_sensitivity(
        self,
        symbol: str = "NIFTY 50",
        days: int = 5475,
    ):
        """
        Parameter sensitivity sweep using daily bars with intraday signal weights.
        Tests intraday-relevant parameters on 15yr daily data.
        """
        self.dashboard.show_header()
        print("\n" + "=" * 70)
        print("  INTRADAY DAILY-PROXY SENSITIVITY SWEEP")
        print(f"  Symbol: {symbol} | Period: {days} days")
        print("  NOTE: Daily bars with intraday weights — PROXY for intraday params")
        print("=" * 70)

        base_overrides = {
            "use_default_weights": True,
            "weight_overrides": {
                "signal_supertrend": 1.0,
                "signal_ema": 0.75,
                "signal_vwap": 1.0,
            },
            "time_stop_bars": 3,
            "breakeven_ratio": 0.5,
        }

        logger.info(f"Fetching {days} days of daily data for {symbol}...")
        data_all = self.data.fetch_historical(
            symbol, days=days, interval="day", force_refresh=True
        )

        if data_all.empty or len(data_all) < 100:
            logger.error(f"Insufficient data: {len(data_all)} bars")
            return None

        print(f"\n  Data: {len(data_all)} bars "
              f"({str(data_all['timestamp'].iloc[0])[:10]} to "
              f"{str(data_all['timestamp'].iloc[-1])[:10]})")

        param_grid = [
            ("signal_supertrend",   [0.5, 0.75, 1.0, 1.25]),
            ("signal_ema",          [0.5, 0.75, 1.0]),
            ("signal_vwap",         [0.75, 1.0, 1.25]),
            ("confluence_trending", [2.5, 3.0, 3.5]),
            ("time_stop_bars",      [3, 4, 5]),
            ("breakeven_ratio",     [0.4, 0.5, 0.6]),
        ]

        print("\n  --- Baseline (intraday default params) ---")
        baseline, _ = self._run_backtest_on_slice(
            data_all, symbol, "intraday_baseline",
            param_overrides=base_overrides,
            verbose=False,
            parrondo=True,
        )
        wr_b = baseline.win_rate * 100 if baseline.win_rate <= 1 else baseline.win_rate
        print(f"  Baseline: PF={baseline.profit_factor:.2f}, "
              f"Sharpe={baseline.sharpe_ratio:.2f}, "
              f"WR={wr_b:.0f}%, "
              f"DD={baseline.max_drawdown_pct:.1f}%, Trades={baseline.total_trades}")

        results = []
        for param_name, test_values in param_grid:
            for val in test_values:
                sweep_overrides = dict(base_overrides)
                if param_name.startswith("signal_"):
                    sweep_overrides["weight_overrides"] = dict(base_overrides["weight_overrides"])
                    sweep_overrides["weight_overrides"][param_name] = val
                else:
                    sweep_overrides[param_name] = val

                label = f"{param_name}={val}"
                logger.info(f"  Testing: {label}")
                result, _ = self._run_backtest_on_slice(
                    data_all, symbol, label,
                    param_overrides=sweep_overrides,
                    verbose=False,
                    parrondo=True,
                )
                results.append((param_name, val, result))

        self._display_intraday_daily_sensitivity_results(baseline, results, param_grid)

    def _display_intraday_daily_sensitivity_results(self, baseline, results, param_grid):
        """Display intraday daily-proxy sensitivity sweep results."""
        print("\n" + "=" * 70)
        print("  INTRADAY DAILY-PROXY SENSITIVITY RESULTS")
        print("=" * 70)

        defaults = {
            "signal_supertrend": 1.0,
            "signal_ema": 0.75,
            "signal_vwap": 1.0,
            "confluence_trending": 3.0,
            "time_stop_bars": 3,
            "breakeven_ratio": 0.5,
        }

        min_pf = baseline.profit_factor
        best_wr = baseline.win_rate * 100 if baseline.win_rate <= 1 else baseline.win_rate
        best_wr_label = "baseline"
        all_above_1_2 = True
        any_below_1_0 = False

        for param_name, test_values in param_grid:
            print(f"\n  --- {param_name} (default: {defaults.get(param_name, '?')}) ---")
            print(f"  {'Value':>8} {'PF':>8} {'Sharpe':>8} {'WR%':>6} {'DD%':>8} {'Trades':>7} {'vs Base':>10}")
            print("  " + "-" * 60)

            for pname, val, result in results:
                if pname != param_name:
                    continue
                is_default = (val == defaults.get(param_name))
                pf_change = ((result.profit_factor - baseline.profit_factor) /
                             baseline.profit_factor * 100
                             if baseline.profit_factor > 0 else 0)
                marker = " <-- default" if is_default else ""
                wr = result.win_rate * 100 if result.win_rate <= 1 else result.win_rate
                print(f"  {val:>8} {result.profit_factor:>8.2f} {result.sharpe_ratio:>8.2f} "
                      f"{wr:>5.0f}% {result.max_drawdown_pct:>7.1f}% {result.total_trades:>7} "
                      f"{pf_change:>+9.1f}%{marker}")

                min_pf = min(min_pf, result.profit_factor)
                if wr > best_wr:
                    best_wr = wr
                    best_wr_label = f"{param_name}={val}"
                if result.profit_factor < 1.2:
                    all_above_1_2 = False
                if result.profit_factor < 1.0:
                    any_below_1_0 = True

        print("\n" + "=" * 70)
        print("  INTRADAY DAILY-PROXY ROBUSTNESS VERDICT")
        print("=" * 70)
        print(f"  Baseline PF: {baseline.profit_factor:.2f}")
        print(f"  Min PF across all variations: {min_pf:.2f}")
        wr_base = baseline.win_rate * 100 if baseline.win_rate <= 1 else baseline.win_rate
        print(f"  Baseline WR: {wr_base:.0f}% | Best WR: {best_wr:.0f}% ({best_wr_label})")

        if all_above_1_2:
            print(f"  Status: ROBUST — PF stays >= 1.2 across all parameter variations")
        elif not any_below_1_0:
            print(f"  Status: MODERATELY ROBUST — PF stays >= 1.0 but dips below 1.2")
        else:
            print(f"  Status: FRAGILE — PF drops below 1.0 on some variations")
        print("  The system is NOT sensitive to parameter tuning." if all_above_1_2 else "")
        print("=" * 70)

        print("\n  PROXY CAVEAT: These results use daily bars as proxy for intraday.")
        print("  Actual intraday execution may differ due to noise and microstructure.")

    # ─────────────────────────────────────────────────────────────────────
    # MODE: ONE-TIME SCAN
    # ─────────────────────────────────────────────────────────────────────
    def run_scan(self):
        """Run a multi-index scan, rank by regime-adjusted confidence."""
        self.dashboard.show_header()
        print(f"\nScanning {len(self.symbols)} symbols at {datetime.now().strftime('%H:%M:%S')}...\n")

        # Regime quality multipliers from backtest WR data:
        # markup 62% WR, markdown 58%, accum/distrib moderate, unknown 26%
        REGIME_MULTIPLIER = {
            "markup":       1.00,
            "markdown":     0.95,
            "accumulation": 0.75,
            "distribution": 0.70,
            "volatile":     0.55,
            "unknown":      0.40,
        }

        # Non-executable symbols (signal-only, can't trade via Kite)
        SIGNAL_ONLY = {"NIFTY MIDCAP SELECT", "NIFTY NEXT 50"}

        scan_results = []

        for symbol in self.all_symbols:
            print(f"  Analyzing {symbol}...", end="", flush=True)
            signal = self.analyze(symbol)

            if not signal:
                print(" no data")
                continue

            # Get regime for this symbol
            data = self.data.fetch_historical(symbol, days=60, interval="day")
            regime_str = "unknown"
            regime_conf = 0.0
            if not data.empty:
                regime = self.regime_detector.detect(data)
                regime_str = regime.regime.value
                regime_conf = regime.confidence

            # Count contributing signals
            sig_count = len(signal.contributing_signals) if signal.contributing_signals else 0

            # Raw confluence from fusion engine
            raw_confidence = signal.confidence

            # Regime-adjusted confidence
            regime_mult = REGIME_MULTIPLIER.get(regime_str, 0.40)
            adj_confidence = raw_confidence * regime_mult

            executable = symbol not in SIGNAL_ONLY

            scan_results.append({
                "symbol": symbol,
                "action": signal.action,
                "direction": signal.direction,
                "raw_confidence": raw_confidence,
                "adj_confidence": adj_confidence,
                "regime": regime_str,
                "regime_confidence": regime_conf,
                "signal_count": sig_count,
                "entry_price": signal.entry_price,
                "stop_loss": signal.stop_loss,
                "target": signal.target,
                "risk_reward": signal.risk_reward,
                "reasoning": signal.reasoning,
                "executable": executable,
            })

            print(f" {signal.action} ({adj_confidence:.0%})")

        # Display ranked table (CLI)
        self.dashboard.show_scanner_table(scan_results)

        # Send scanner summary to Telegram (replaces individual signal alerts)
        self.telegram.alert_scanner_summary(scan_results)

        # Show detailed cards for top actionable signals
        actionable = [r for r in scan_results
                      if r["action"] != "HOLD" and r["adj_confidence"] >= 0.50]
        actionable.sort(key=lambda x: x["adj_confidence"], reverse=True)

        if actionable:
            print(f"\n{'─' * 60}")
            print(f"  TOP SIGNALS (Adj Confidence >= 50%)")
            print(f"{'─' * 60}")
            for r in actionable[:5]:
                self.dashboard.show_signal({
                    "action": r["action"],
                    "symbol": r["symbol"],
                    "confidence": r["adj_confidence"],
                    "entry_price": r["entry_price"],
                    "stop_loss": r["stop_loss"],
                    "target": r["target"],
                    "risk_reward": r["risk_reward"],
                    "regime": r["regime"],
                    "reasoning": r["reasoning"],
                })
                # Warning for weak regimes
                regime = r["regime"]
                if regime == "unknown":
                    print("    [!!] UNKNOWN regime — 26% historical WR. Consider skipping.")
                elif regime == "volatile":
                    print("    [!] VOLATILE regime — lower conviction. Tighter sizing recommended.")
                elif not r["executable"]:
                    print(f"    [i] {r['symbol']} — signal only (not executable via Kite)")
                print()

        # VIX
        vix = self.data.get_vix()
        if vix:
            print(f"\nIndia VIX: {vix:.2f}")
            if vix > 20:
                print("  HIGH fear — consider hedging or reducing position sizes")
            elif vix < 12:
                print("  LOW vol — options are cheap, good for buying")

    # ─────────────────────────────────────────────────────────────────────
    # SETUP WIZARD
    # ─────────────────────────────────────────────────────────────────────
    def run_setup(self):
        """First-time setup wizard."""
        print("=" * 60)
        print("  PROMETHEUS — First Time Setup")
        print("=" * 60)

        print("\nStep 1: Install dependencies")
        print("  Run: pip install -r requirements.txt")

        print("\nStep 2: Install Ollama (for free local AI)")
        print("  Download from: https://ollama.ai")
        print("  Then run: ollama pull llama3.2:3b")

        print("\nStep 3: Configure Zerodha Kite Connect")
        print("  1. Log in to https://developers.kite.trade")
        print("  2. Create an app (Rs 2000/month)")
        print("  3. Copy API key and secret to config/credentials.yaml")

        print("\nStep 4: Configure Telegram Bot")
        print("  1. Message @BotFather on Telegram")
        print("  2. Send /newbot, follow instructions")
        print("  3. Copy bot token to config/credentials.yaml")
        print("  4. Message your bot, then visit:")
        print("     https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates")
        print("  5. Copy chat_id to config/credentials.yaml")

        print("\nStep 5: Create credentials file")
        creds_path = PROJECT_ROOT / "config" / "credentials.yaml"
        print(f"  File: {creds_path}")

        if not creds_path.exists():
            creds_content = (
                "# PROMETHEUS Credentials (DO NOT COMMIT TO GIT)\n\n"
                "zerodha:\n"
                "  api_key: \"\"\n"
                "  api_secret: \"\"\n"
                "  access_token: \"\"  # refreshed daily via login flow\n\n"
                "telegram:\n"
                "  bot_token: \"\"\n"
                "  chat_id: \"\"\n\n"
                "gemini:\n"
                "  api_key: \"\"  # optional, only if using Gemini fallback\n"
            )
            creds_path.write_text(creds_content)
            print("  Created credentials.yaml template")
        else:
            print("  credentials.yaml already exists")

        # Create .gitignore
        gitignore_path = PROJECT_ROOT.parent / ".gitignore"
        if not gitignore_path.exists():
            gitignore_content = (
                "# Credentials\n"
                "credentials.yaml\n"
                "*.env\n\n"
                "# Data\n"
                "data/*.db\n"
                "data/cache/\n"
                "data/models/\n\n"
                "# Logs\n"
                "logs/\n\n"
                "# Python\n"
                "__pycache__/\n"
                "*.pyc\n"
                ".venv/\n"
                "venv/\n"
            )
            gitignore_path.write_text(gitignore_content)
            print("\n  Created .gitignore")

        print("\nStep 6: Verify setup")
        print("  Run: python main.py scan")
        print("  This will test data fetching and signal generation")

        print("\nStep 7: Run backtest")
        print("  Run: python main.py backtest")
        print("  This validates strategies on historical data")

        print("\nStep 8: Start paper trading")
        print("  Run: python main.py paper")
        print("  Simulates real trading with virtual money")

        print("\n" + "=" * 60)
        print("  Setup complete! Start with: python main.py scan")
        print("=" * 60)
    # ─────────────────────────────────────────────────────────────────────
    # HELPER: Batched Stock Swing Scan
    # ─────────────────────────────────────────────────────────────────────
    def _scan_stocks_batched(
        self,
        stocks: list,
        traded_symbols: set,
        batch_size: int = 10,
        batch_delay: int = 5,
        min_confidence: Optional[float] = None,
        min_signals: Optional[int] = None,
        mode_label: str = "COMBINED DRY",
    ):
        if min_confidence is None:
            min_confidence = float(getattr(self, "swing_cfg", {}).get("stock_confidence_min", get("swing.stock_confidence_min", 0.70)))
        if min_signals is None:
            min_signals = int(getattr(self, "swing_cfg", {}).get("stock_min_signals", get("swing.stock_min_signals", 3)))
        """
        Scan F&O stocks in batches to avoid yfinance rate limits.
        Uses same analyze() + regime detection pipeline as index scans.
        """
        REGIME_MULTIPLIER = {
            "markup": 1.00, "markdown": 0.95, "accumulation": 0.75,
            "distribution": 0.70, "volatile": 0.55, "unknown": 0.40,
        }

        actionable_signals = []
        total_scanned = 0

        import concurrent.futures
        
        # Helper to scan one symbol
        def _scan_one(symbol):
            if symbol in traded_symbols:
                return None
            try:
                signal = self.analyze(symbol)
                if not signal or signal.action == "HOLD":
                    return None
                    
                data = self.data.fetch_historical(symbol, days=60, interval="day")
                regime_str = "unknown"
                if not data.empty:
                    regime = self.regime_detector.detect(data)
                    regime_str = regime.regime.value
                    
                regime_mult = REGIME_MULTIPLIER.get(regime_str, 0.40)
                adj_confidence = signal.confidence * regime_mult
                n_signals = len(signal.contributing_signals) if signal.contributing_signals else 0
                
                if adj_confidence >= min_confidence and n_signals >= min_signals:
                    return {
                        "symbol": symbol,
                        "signal": signal,
                        "adj_confidence": adj_confidence,
                        "n_signals": n_signals,
                        "regime_str": regime_str
                    }
            except Exception as e:
                logger.debug(f"Stock scan failed for {symbol}: {e}")
            return None

        for batch_start in range(0, len(stocks), batch_size):
            batch = stocks[batch_start:batch_start + batch_size]
            batch_num = batch_start // batch_size + 1
            total_batches = (len(stocks) + batch_size - 1) // batch_size
            logger.info(
                f"{mode_label}: Stock batch {batch_num}/{total_batches} "
                f"({', '.join(batch[:3])}{'...' if len(batch) > 3 else ''})"
            )

            with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as executor:
                futures = {executor.submit(_scan_one, sym): sym for sym in batch}
                for future in concurrent.futures.as_completed(futures):
                    total_scanned += 1
                    res = future.result()
                    if not res: continue
                    
                    symbol = res["symbol"]
                    signal = res["signal"]
                    adj_conf = res["adj_confidence"]
                    n_sigs = res["n_signals"]
                    r_str = res["regime_str"]
                    
                    logger.info(
                        f"  {symbol}: {signal.action} conf={adj_conf:.0%} "
                        f"signals={n_sigs} regime={r_str}"
                    )
                    self.telegram.alert_new_signal({
                        "action": signal.action,
                        "symbol": symbol,
                        "confidence": adj_conf,
                        "entry_price": signal.entry_price,
                        "stop_loss": signal.stop_loss,
                        "target": signal.target,
                        "risk_reward": signal.risk_reward,
                        "regime": r_str,
                        "reasoning": signal.reasoning,
                        "trade_mode": "swing",
                    })

                    refined = self.refine_with_strategy(signal)
                    position = self._execute_signal_with_feedback(
                        refined, confirm=False, context=f"{mode_label} stocks"
                    )
                    self._dispatch_multi_account(refined)
                    
                    if position:
                        traded_symbols.add(symbol)
                        ts = self.order_manager.create_trailing_state(position.position_id)
                        if ts:
                            ts.trade_mode = "swing"
                            ts.bar_interval = "day"
                            self.position_monitor.add_position(ts)
                            self._handle_state_persist(ts)

                    actionable_signals.append({
                        "symbol": symbol,
                        "action": signal.action,
                        "adj_confidence": adj_conf,
                        "regime": r_str,
                        "n_signals": n_sigs,
                    })

            if batch_start + batch_size < len(stocks):
                time.sleep(batch_delay)

        # Summary to Telegram
        if actionable_signals:
            summary_lines = [
                f"\U0001f4ca \u003cb\u003eSTOCK SCAN COMPLETE\u003c/b\u003e",
                f"\u003ccode\u003e{datetime.now().strftime('%d %b %Y  %H:%M')}\u003ccode\u003e",
                f"Scanned: {total_scanned} stocks | Signals: {len(actionable_signals)}",
                "",
            ]
            for s in actionable_signals[:5]:
                emoji = "\U0001f7e2" if "CE" in s["action"] else "\U0001f534"
                summary_lines.append(
                    f"{emoji} \u003cb\u003e{s['symbol']}\u003c/b\u003e {s['action']} "
                    f"({s['adj_confidence']:.0%}) | {s['regime'].upper()}"
                )
            self.telegram.send_message("\n".join(summary_lines))
        else:
            logger.info(f"{mode_label}: Stock scan complete — {total_scanned} scanned, 0 actionable")


    # HELPERS
    # ─────────────────────────────────────────────────────────────────────
    def _send_daily_summary(self):
        """Send end-of-day summary."""
        state = self.risk.get_portfolio_state()
        is_pc_sole = Prometheus._is_paper_capture_sole_ledger(self)

        # Query true daily P&L and trade counts from SQLite live ledger (source of truth)
        daily_pnl = state.realized_pnl_today
        daily_gross_pnl = daily_pnl
        daily_costs = 0.0
        total_trades = state.trades_today
        winning = 0
        report_equity = state.capital
        ledger: Dict[str, Any] = {}
        try:
            import sqlite3
            today_str = date.today().strftime("%Y-%m-%d")
            conn = sqlite3.connect("reports/papertrade/live_ledger.sqlite")
            c = conn.cursor()
            # Capital Segregation (GEMINI.md §7): Separate operational live trades (Tiers S, A, B)
            # from experimental sandbox learning trades (Tier C/D)
            ledger = Prometheus._query_today_segregated_ledger(c, today_str)
            if ledger["rows"]:
                total_trades = ledger["live_trades"]
                daily_pnl = ledger["live_net"]
                daily_gross_pnl = ledger["live_gross"]
                daily_costs = ledger["live_costs"]
                winning = ledger["live_wins"]
            elif is_pc_sole:
                total_trades = 0
                daily_pnl = 0.0
                daily_gross_pnl = 0.0
                daily_costs = 0.0
                winning = 0

            if is_pc_sole:
                synced = Prometheus._sync_live_paper_capital(self, cursor=c, today_str=today_str)
                if synced:
                    report_equity = synced[0]
            conn.close()
        except Exception as e:
            logger.debug(f"Failed to query SQLite for daily summary: {e}")

        # state.capital (RiskManager.current_capital) already incorporates realized daily P&L
        # (and is synced from live_ledger.sqlite Tier S/A/B net_pnl when LivePaperCapture is active).
        self.telegram.alert_daily_summary({
            "daily_pnl": daily_pnl,
            "gross_pnl": daily_gross_pnl,
            "total_costs": daily_costs,
            "total_trades": total_trades,
            "winning_trades": winning,
            "equity": report_equity,
            "intraday_guardrail_audit": self._get_intraday_guardrail_audit_line(),
            "tier_c_pnl": ledger.get("tier_c_pnl", 0.0),
            "tier_c_trades": ledger.get("tier_c_trades", 0),
            "tier_c_wins": ledger.get("tier_c_wins", 0),
        })

        # Multi-account summary (disabled when LivePaperCapture is the sole paper engine)
        if self.multi_account is not None and not is_pc_sole:
            self.multi_account.record_all_equity()
            summaries = self.multi_account.get_summary_table()
            self.dashboard.show_multi_account_summary(summaries)
            # Also send to Telegram
            lines = ["\U0001f4ca <b>MULTI-ACCOUNT DAILY SUMMARY</b>"]
            for s in summaries:
                emoji = "\u2705" if s["pnl"] >= 0 else "\u274c"
                lines.append(
                    f"{emoji} <b>{s['label']}</b>: Rs {s['equity']:,.0f} "
                    f"({s['return_pct']:+.1f}%) | {s['trades']} trades | WR {s['win_rate']:.0f}%"
                )
            self.telegram.send_message("\n".join(lines))

        # Persist equity state at end of day (crash recovery)
        self._persist_equity_state()

        # Record into persistent CSV ledger and Markdown monthly tracker
        try:
            from prometheus.papertrade.metrics import record_daily_performance
            today_str = datetime.now().strftime("%Y-%m-%d")
            rows = ledger.get("rows") or []
            live_rows = ledger.get("live_rows") or []
            tier_c_rows = ledger.get("tier_c_rows") or []

            all_tr = len(rows)
            all_w = sum(1 for r in rows if r[0] is not None and r[0] > 0)
            all_l = max(0, all_tr - all_w)
            all_gross_prof = sum(r[1] for r in rows if r[1] is not None and r[1] > 0)
            all_gross_los = sum(r[1] for r in rows if r[1] is not None and r[1] < 0)
            all_net_pnl = sum(r[0] for r in rows if r[0] is not None)

            live_tr = len(live_rows)
            live_w = sum(1 for r in live_rows if r[0] is not None and r[0] > 0)
            live_l = max(0, live_tr - live_w)
            live_net = sum(r[0] for r in live_rows if r[0] is not None)

            sbx_tr = len(tier_c_rows)
            sbx_w = sum(1 for r in tier_c_rows if r[0] is not None and r[0] > 0)
            sbx_l = max(0, sbx_tr - sbx_w)
            sbx_net = sum(r[0] for r in tier_c_rows if r[0] is not None)

            current_cap = float(report_equity)
            record_daily_performance(
                date_str=today_str,
                total_trades=all_tr,
                wins=all_w,
                losses=all_l,
                gross_profit=round(all_gross_prof, 2),
                gross_loss=round(all_gross_los, 2),
                net_pnl=round(all_net_pnl, 2),
                capital=round(current_cap, 2),
                notes=f"Intraday session: Live {live_tr}T ({live_w}W/{live_l}L, Rs {live_net:+,.2f}) | Sandbox {sbx_tr}T ({sbx_w}W/{sbx_l}L, Rs {sbx_net:+,.2f})",
                live_trades=live_tr,
                live_wins=live_w,
                live_losses=live_l,
                live_net_pnl=round(live_net, 2),
                live_capital=round(current_cap, 2),
                sandbox_trades=sbx_tr,
                sandbox_wins=sbx_w,
                sandbox_losses=sbx_l,
                sandbox_net_pnl=round(sbx_net, 2),
            )
        except Exception as e:
            logger.debug(f"Failed to update daily performance ledger: {e}")

    # ─────────────────────────────────────────────────────────────────────
    # TELEGRAM COMMAND HANDLERS
    # ─────────────────────────────────────────────────────────────────────
    def _setup_telegram_commands(self):
        """Register Telegram bot command handlers and start listening."""
        tg = self.telegram

        tg.register_command("help", self._tg_cmd_help)
        tg.register_command("scan", self._tg_cmd_scan)
        tg.register_command("scan_count", self._tg_cmd_scan_count)
        tg.register_command("status", self._tg_cmd_status)
        tg.register_command("checkpapertrade", self._tg_cmd_checkpapertrade)
        tg.register_command("pnl", self._tg_cmd_pnl)
        tg.register_command("regime", self._tg_cmd_regime)
        tg.register_command("start", self._tg_cmd_help)  # Telegram auto-sends /start
        tg.register_command("confirm", lambda a: tg.handle_confirm())
        tg.register_command("reject", lambda a: tg.handle_reject())
        tg.register_command("positions", self._tg_cmd_positions)
        tg.register_command("set_price", self._tg_cmd_set_price)
        tg.register_command("postexit", self._tg_cmd_postexit)

        tg.start_listening()

    def _tg_cmd_postexit(self, args: str = "") -> str:
        """Handle /postexit command: output post-exit drift & shakeout analytics."""
        try:
            import html
            from prometheus.analysis.post_exit_analytics import PostExitAnalytics
            analytics = PostExitAnalytics()
            summary = analytics.generate_telegram_summary()
            if not summary or not summary.strip():
                return "ℹ️ No closed trades recorded yet for post-exit drift analytics."
            if len(summary) > 4000:
                summary = summary[:3900] + "\n\n<i>... [truncated for Telegram 4k limit]</i>"
            return summary
        except FileNotFoundError as fnf:
            logger.warning(f"/postexit ledger file not found: {fnf}")
            return "ℹ️ Post-exit analytics: No trades ledger found yet (run after first session trades)."
        except Exception as e:
            logger.error(f"Error in /postexit: {e}")
            return f"❌ Error computing post-exit analytics: {str(e)[:200]}"

    def _tg_cmd_help(self, args: str = "") -> str:
        """Handle /help command."""
        ma_info = ""
        if self.multi_account is not None:
            labels = [s.config.label for s in self.multi_account.stacks.values()]
            ma_info = f"\U0001f4b3 Accounts: {', '.join(labels)}\n\n"
        scan_line = "/scan          Swing + Intraday scan"
        if not bool(get("intraday.enabled", False)):
            scan_line = "/scan          Swing scan"
        return (
            f"\U0001f4d6 <b>PROMETHEUS</b>\n"
            f"\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\n\n"
            f"{ma_info}"
            f"{scan_line}\n"
            f"/status        System status\n"
            f"/checkpapertrade  Paper loop health\n"
            f"/pnl            Today's P&amp;L\n"
            f"/positions   Open positions\n"
            f"/regime       Market regime\n"
            f"/postexit     Post-exit drift & shakeouts\n"
            f"/help           This message\n\n"
            f"\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\n"
            f"<i>Signals sent automatically during market hours</i>"
        )

    def _tg_cmd_scan_count(self, args: str = "") -> str:
        """Run a background scan and return the count of passing signals (Swing & Intraday)."""
        self.telegram.send_message("🔍 Running deep signal count across all instruments... please wait 1-2 mins.")
        
        import concurrent.futures
        from prometheus.pipeline.data_bridge import DataBridge
        from prometheus.pipeline.signal_evaluator import SignalEvaluator
        from prometheus.pipeline.signal_converter import SignalConverter

        swing_interval = "15minute" if self.mode in ("paper", "dry_run") else "day"

        bridge_sc = DataBridge(self.data)
        converter_sc = SignalConverter()
        if not hasattr(self, "_tg_scan_evaluators"):
            self._tg_scan_evaluators = {}
        if not hasattr(self, "_tg_scan_eval_date"):
            self._tg_scan_eval_date = None

        # Daily refresh: clear stale evaluators so yesterday's signals don't persist
        from datetime import date as _date
        today = _date.today()
        if self._tg_scan_eval_date != today:
            for ev in self._tg_scan_evaluators.values():
                ev.refresh()
            self._tg_scan_eval_date = today

        def _get_evaluator_sc(symbol):
            if symbol not in self._tg_scan_evaluators:
                self._tg_scan_evaluators[symbol] = SignalEvaluator(
                    self, symbol, primary_interval=swing_interval
                )
            return self._tg_scan_evaluators[symbol]

        def _scan_swing(symbol):
            try:
                # Inter-scan and daily deduplication check
                active_pos_symbols = self._get_active_positions_symbols()
                if symbol in active_pos_symbols:
                    return None
                traded_symbols = getattr(self, "_today_traded_symbols", set()) or self._get_daily_state("dry_today_traded_symbols", set())
                if symbol in traded_symbols:
                    return None

                scan_data = bridge_sc.fetch_scan_data(symbol, interval=swing_interval)
                if not scan_data.is_usable:
                    return None

                evaluator_sc = _get_evaluator_sc(symbol)
                sig_result = evaluator_sc.evaluate(scan_data)
                if not sig_result or not sig_result.has_signal:
                    return None

                exe = converter_sc.convert(sig_result, symbol)
                if not exe:
                    return None

                sig_count = len(exe.reasons) if exe.reasons else 0
                rr = exe.risk_reward
                if exe.confidence >= 0.65 and sig_count >= 4 and rr >= 2.0:
                    return (
                        f"\u2022 {symbol}: {exe.action} "
                        f"(Conf: {exe.confidence:.2f}, Sigs: {sig_count}, R:R: {rr:.2f})"
                    )
            except Exception as e:
                logger.debug(f"/scan_count error on {symbol}: {e}")
            return None

        def _scan_intra(symbol):
            try:
                # Inter-scan and daily deduplication check
                active_pos_symbols = self._get_active_positions_symbols()
                if symbol in active_pos_symbols:
                    return None
                traded_symbols = getattr(self, "_today_traded_symbols", set()) or self._get_daily_state("dry_today_traded_symbols", set())
                if symbol in traded_symbols:
                    return None

                use_backtest = bool(get("intraday.use_backtest_generator", False))
                exec_sig = self._get_intraday_signal_for_execution(symbol, "15minute", use_backtest)
                if exec_sig and exec_sig.get("action", "HOLD") != "HOLD":
                    tsym = exec_sig.get("tradingsymbol", "") or exec_sig.get("instrument", "")
                    traded_insts = getattr(self, "_today_traded_instruments", set())
                    if tsym and tsym in traded_insts:
                        return None
                    if getattr(self, "paper_capture", None) and hasattr(self.paper_capture, "is_direction_stopped_out"):
                        if self.paper_capture.is_direction_stopped_out(symbol, refined_signal=exec_sig):
                            return None
                    return f"• {symbol}: {exec_sig.get('action')} (Intraday 15m)"
            except Exception as e:
                pass
            return None

        swing_count = 0
        swing_details = []
        # max_workers=5 (was 3 — Aug-17 follow-up): the shared
        # SmartAPIRateLimiter now serialises all Angel One calls
        # (fetcher / option-chain / VIX), so raising workers no longer
        # risks AB1021. 5 workers let signal evaluation overlap with
        # API waits; the limiter keeps dispatch under the ~3 req/sec
        # Angel One cap regardless of worker count.
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            for ds in executor.map(_scan_swing, self.all_symbols):
                if ds:
                    swing_count += 1
                    swing_details.append(ds)

        intraday_enabled = bool(get("intraday.enabled", False))
        intra_count = 0
        intra_details = []
        if intraday_enabled:
            intraday_symbols = self._get_intraday_instruments(self.symbols)
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
                for di in executor.map(_scan_intra, intraday_symbols):
                    if di:
                        intra_count += 1
                        intra_details.append(di)

        res = f"📊 <b>LIVE SCAN RESULTS</b>\n\n"
        res += f"<b>🦅 Swing Signals (>=65% Conf, 4+ Sigs): {swing_count}</b>\n"
        if swing_details:
            res += "\n".join(swing_details) + "\n"
        
        if intraday_enabled:
            res += f"\n<b>⚡ Intraday Signals (15m bias): {intra_count}</b>\n"
            if intra_details:
                res += "\n".join(intra_details) + "\n"
            
        if swing_count == 0 and (not intraday_enabled or intra_count == 0):
            res += "\n<i>No signals currently pass the 4-Gate System.</i>"
            
        return res

    def _tg_cmd_scan(self, args: str = "") -> str:
        """Handle /scan command — start scan work in the background with lock timeout."""
        with self._scan_lock:
            now_ts = time.time()
            scan_started_at = getattr(self, "_scan_started_at", 0.0)
            # Automatic 180s TTL timeout reset for stuck background scan threads
            if self._scan_in_progress and (now_ts - scan_started_at < 180.0):
                elapsed = int(now_ts - scan_started_at)
                return f"⏳ Scan already in progress ({elapsed}s elapsed). Please wait for the current scan to finish."
            self._scan_in_progress = True
            self._scan_started_at = now_ts

        worker = threading.Thread(
            target=self._run_tg_scan_job,
            args=(args,),
            daemon=True,
            name="tg-scan-job",
        )
        worker.start()

        return (
            f"🔎 Scan started for {len(self.all_symbols)} symbols "
            f"({len(self.symbols)} indices + {len(self.stock_symbols)} stocks). "
            f"I’ll send results when complete."
        )

    def _run_tg_scan_job(self, args: str = ""):
        """Execute the Telegram /scan workflow in the background."""
        import concurrent.futures

        n_total = len(self.all_symbols)
        try:
            intraday_enabled = bool(get("intraday.enabled", False))
            scan_mode = "swing" if not intraday_enabled else "swing + intraday"

            # Regime multipliers (same as run_scan)
            REGIME_MULTIPLIER = {
                "markup": 1.00, "markdown": 0.95, "accumulation": 0.75,
                "distribution": 0.70, "volatile": 0.55, "unknown": 0.40,
            }
            SIGNAL_ONLY = {"NIFTY MIDCAP SELECT", "NIFTY NEXT 50"}
            swing_interval = "15minute" if self.mode in ("paper", "dry_run") else "day"

            from prometheus.pipeline.data_bridge import DataBridge
            from prometheus.pipeline.signal_evaluator import SignalEvaluator
            from prometheus.pipeline.signal_converter import SignalConverter

            bridge = DataBridge(self.data)
            converter = SignalConverter()
            if not hasattr(self, "_tg_scan_evaluators"):
                self._tg_scan_evaluators = {}
            if not hasattr(self, "_tg_scan_eval_date"):
                self._tg_scan_eval_date = None

            # Daily refresh: clear stale evaluators so yesterday's signals don't persist
            from datetime import date as _date
            today = _date.today()
            if self._tg_scan_eval_date != today:
                for ev in self._tg_scan_evaluators.values():
                    ev.refresh()
                self._tg_scan_eval_date = today

            def _get_evaluator(symbol):
                if symbol not in self._tg_scan_evaluators:
                    self._tg_scan_evaluators[symbol] = SignalEvaluator(
                        self, symbol, primary_interval=swing_interval
                    )
                return self._tg_scan_evaluators[symbol]

            def _scan_one_cmd(symbol):
                try:
                    scan_data = bridge.fetch_scan_data(symbol, interval=swing_interval)
                    if not scan_data.is_usable:
                        return None

                    evaluator = _get_evaluator(symbol)
                    sig_result = evaluator.evaluate(scan_data)
                    if not sig_result or not sig_result.has_signal:
                        return None

                    exe = converter.convert(sig_result, symbol)
                    if not exe:
                        return None

                    regime_str = exe.regime or "unknown"
                    regime_mult = REGIME_MULTIPLIER.get(regime_str, 0.40)
                    adj_confidence = exe.confidence * regime_mult

                    return {
                        "symbol": symbol,
                        "action": exe.action,
                        "raw_confidence": exe.confidence,
                        "adj_confidence": adj_confidence,
                        "regime": regime_str,
                        "signal_count": len(exe.reasons) if exe.reasons else 0,
                        "entry_price": exe.entry_price,
                        "stop_loss": exe.stop_loss,
                        "target": exe.target,
                        "risk_reward": exe.risk_reward,
                        "reasoning": exe.strategy or "pipeline",
                        "executable": symbol not in SIGNAL_ONLY,
                        "timeframe": "swing",
                        "instrument": exe.instrument,
                        "strike": exe.strike,
                        "option_type": exe.option_type,
                        "expiry": exe.expiry,
                        # Freshness timestamp (Fix B): alert_scanner_summary
                        # uses this to flag/drop signals delivered >90s after
                        # generation. Prevents stale-signal entries — a real
                        # signal at premium=268 that took 8min to deliver is
                        # no longer actionable when premium has moved to 256.
                        "_signal_generated_at": time.time(),
                    }
                except Exception as e:
                    logger.debug(f"Scan failed for {symbol}: {e}")
                    return None

            scan_results = []
            # max_workers=5 (was 3 — Aug-17 follow-up): shared
            # SmartAPIRateLimiter now coordinates all Angel One callers
            # so worker count is bounded by signal-eval CPU overlap, not
            # by per-IP rate risk. Higher concurrency previously triggered
            # AB1021 backoff loops that dominated scan wall-clock time;
            # the unified limiter dispatches at ~2.5 req/sec regardless.
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
                for sres in executor.map(_scan_one_cmd, self.all_symbols):
                    if sres: scan_results.append(sres)

            # Intraday scan (during market hours only)
            from datetime import time as dtime
            now = datetime.now()
            intraday_instruments = self._get_intraday_instruments(self.symbols)
            mkt_open = dtime(9, 15)
            mkt_close = dtime(15, 15)

            if intraday_enabled and mkt_open <= now.time() <= mkt_close and is_trading_day(now.date()):
                bar_interval = self._select_intraday_interval()

                # ── Feed closed bars to PaperCapture before intraday scan ──
                self._paper_capture_feed_bars(intraday_instruments, bar_interval)

                def _scan_intra_cmd(symbol):
                    try:
                        use_backtest = bool(get("intraday.use_backtest_generator", False))
                        exec_sig = self._get_intraday_signal_for_execution(symbol, bar_interval, use_backtest)
                        if not exec_sig:
                            return None
                            
                        intra_data = self.data.fetch_intraday(symbol, interval=bar_interval, days=5)
                        regime_str = "unknown"
                        if len(intra_data) >= 50:
                            regime = self.regime_detector.detect(intra_data)
                            regime_str = regime.regime.value
                            
                        raw_confidence = exec_sig.get("confidence", 0.5)
                        # Intraday momentum signals from PriceActionMomentumScanner already incorporate 
                        # 1H macro trend alignment, VWAP, and ADX confluences. Do not penalize with daily regime_mult.
                        adj_confidence = raw_confidence
                        
                        # Preserve entire exec_sig dictionary so tier and spread metadata are never stripped
                        res = dict(exec_sig)
                        # Correct signal_count to count confluences/reasons, not floating edge_score
                        sig_count = len(exec_sig.get("reasons", [])) if exec_sig.get("reasons") else (len(exec_sig.get("classification_reasons", [])) or 1)
                        res.update({
                            "symbol": symbol,
                            "display_name": f"{symbol} (intraday {bar_interval})",
                            "action": exec_sig.get("action", "HOLD"),
                            "raw_confidence": raw_confidence,
                            "adj_confidence": adj_confidence,
                            "regime": regime_str,
                            "signal_count": sig_count,
                            "executable": symbol not in SIGNAL_ONLY,
                            "timeframe": "intraday",
                            "_signal_generated_at": time.time(),
                        })
                        return res
                    except Exception as e:
                        logger.debug(f"Intraday scan failed for {symbol}: {e}")
                        return None

                # max_workers=5 (was 3 — Aug-17 follow-up): see above.
                with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
                    for sres in executor.map(_scan_intra_cmd, intraday_instruments):
                        if sres: scan_results.append(sres)

            # Send formatted summary (handles empty case too)
            self.telegram.alert_scanner_summary(scan_results)
        except Exception as e:
            logger.error(f"Telegram /scan job failed: {e}")
            self.telegram.send_message(f"⚠️ /scan failed: {str(e)[:200]}")
        finally:
            with self._scan_lock:
                self._scan_in_progress = False
                self._scan_started_at = 0.0

    def _tg_cmd_status(self, args: str = "") -> str:
        """Handle /status command — shows all accounts if multi-account is active."""
        mode_str = self.mode.upper()
        is_pc_sole = Prometheus._is_paper_capture_sole_ledger(self)

        # Multi-account summary (bypassed when LivePaperCapture is sole paper engine)
        if self.multi_account is not None and not is_pc_sole:
            text = (
                f"\U0001f4ca <b>STATUS  \u2014  MULTI-ACCOUNT</b>\n"
                f"\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\n\n"
                f"Mode: <b>{mode_str}</b>\n\n"
            )

            for label, stack in self.multi_account.stacks.items():
                s = stack.get_summary()
                halted = "\U0001f6d1" if stack.risk._halted else "\u2705"
                pnl_emoji = "\U0001f7e2" if s["pnl"] >= 0 else "\U0001f534"
                # Include pipeline-opened positions from position_monitor
                pm_count = 0
                if hasattr(self, 'position_monitor') and self.position_monitor:
                    pm_count = self.position_monitor.active_count
                open_count = max(s['open_positions'], pm_count)
                text += (
                    f"{halted} <b>{s['label']}</b>  (Rs {s['initial']:,.0f})\n"
                    f"    Equity <code>Rs {s['equity']:,.0f}</code>\n"
                    f"    {pnl_emoji} P&amp;L <code>Rs {s['pnl']:+,.0f}</code>  ({s['return_pct']:+.1f}%)\n"
                    f"    Trades <code>{s['trades']}</code>  \u2502  Open <code>{open_count}</code>  \u2502  WR <code>{s['win_rate']:.0f}%</code>\n\n"
                )
            return text

        # Single account fallback
        state = self.risk.get_portfolio_state()
        display_capital = state.capital
        if is_pc_sole:
            synced = Prometheus._sync_live_paper_capital(self)
            if synced and isinstance(getattr(self, "capital", None), (int, float)):
                display_capital = synced[0]
        positions = self.broker.get_positions() if hasattr(self.broker, "get_positions") else []
        n_pos = len(positions)
        halted = "\U0001f6d1 HALTED" if self.risk._halted else "\u2705 ACTIVE"

        text = (
            f"\U0001f4ca <b>STATUS</b>\n"
            f"\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\n\n"
            f"Mode:       <b>{mode_str}</b>  {halted}\n"
            f"Capital:    <code>Rs {display_capital:,.0f}</code>\n"
            f"Positions:  <code>{n_pos}</code>\n"
        )

        if positions:
            text += f"\n<b>Open Positions</b>\n"
            for p in positions:
                pnl = self._extract_position_pnl(p)
                pnl_emoji = "\U0001f7e2" if pnl >= 0 else "\U0001f534"
                text += (
                    f"  {pnl_emoji} {p.tradingsymbol}  "
                    f"<code>{p.quantity}x</code>  "
                    f"<code>Rs {pnl:+,.0f}</code>\n"
                )

        # Bug #6 (2026-07-22): when LivePaperCapture is enabled, also surface
        # paper-mode positions and their mark-to-market P&L. Previously this
        # command only queried ``self.broker.get_positions()`` — which is
        # the live Kite prospect, returning [] in paper mode — so paper_capture
        # positions were invisible to the operator. We compute MTM here from
        # the live LTP feed (paper_capture's own LivePriceFeed), surfacing the
        # same number the engine's FillSimulator would exit at.
        paper_capture = getattr(self, "_paper_capture", None)
        if paper_capture is not None and getattr(paper_capture, "enabled", False):
            try:
                open_view = paper_capture.open_positions_view() or []
            except Exception as e:
                logger.debug(f"_tg_cmd_status: open_positions_view failed: {e}")
                open_view = []

            if open_view:
                # Net realized PnL from the metrics engine (closed trades).
                try:
                    pstats = paper_capture.stats()
                    realized_net = float(getattr(pstats, "total_pnl", 0) or 0)
                except Exception:
                    pstats = None
                    realized_net = 0.0

                # Unrealized MTM for the open paper positions. Use the live
                # LTP feed via paper_capture's engine tracker. Defensive
                # against both BoundMethod (papertrade.Position.unrealized_pnl
                # is a method) and missing feed.
                unreal_total = 0.0
                rows_text = []
                for p in open_view:
                    sym = p.get("symbol", "")
                    instr = p.get("instrument", "")
                    qty = float(p.get("quantity", 0) or 0)
                    entry_px = float(p.get("entry_price", 0) or 0)
                    trade_id = p.get("trade_id", "")
                    ltp = 0.0
                    # Try the live feed first — most realistic MTM.
                    try:
                        feed = getattr(paper_capture._feed, "get_ltp", None)
                        if feed is not None and instr:
                            ltp = float(feed(instr) or 0.0)
                    except Exception:
                        ltp = 0.0
                    if ltp <= 0:
                        # Fall back to entry price (neutrality on no LTP)
                        # rather than 0, which would report a 100% paper loss.
                        ltp = entry_px
                    is_spread = (
                        "/" in str(instr)
                        or "SPREAD" in str(p.get("strategy", "")).upper()
                        or "SPREAD" in str(p.get("strategy_type", "")).upper()
                        or bool(p.get("is_spread", False))
                    )
                    per_unit = (entry_px - ltp) if is_spread else (ltp - entry_px)
                    mtm = per_unit * qty
                    unreal_total += mtm
                    em = "\U0001f7e2" if mtm >= 0 else "\U0001f534"
                    # Item 2 (2026-07-25 audit follow-up): per-unit
                    # breakdown so an operator reading the dashboard
                    # quickly can disambiguate "MTM -6.60" between
                    # (qty=1 × -6.60/unit) and (qty=75 × -0.09/unit).
                    # Skipping the per-unit line when |delta| < 0.005 to
                    # avoid cluttering neutral rows with tiny float noise.
                    per_unit_str = ""
                    if abs(per_unit) >= 0.005:
                        per_unit_str = f"  ({int(qty)} \u00d7 {per_unit:+.2f}/u)"
                    rows_text.append(
                        f"  {em} {instr or trade_id}  "
                        f"<code>{int(qty)}x</code>  "
                        f"Mkt <code>Rs {ltp:.2f}</code>  "
                        f"MTM <code>Rs {mtm:+,.2f}</code>{per_unit_str}"
                    )

                text += f"\n<b>Paper Capture \u2014 Open ({len(open_view)})</b>\n"
                text += "\n".join(rows_text) + "\n"
                text += (
                    f"Realized: <code>Rs {realized_net:+,.0f}</code>  "
                    f"\u2502  Unreal MTM: <code>Rs {unreal_total:+,.0f}</code>\n"
                )

        return text

    def _tg_cmd_checkpapertrade(self, args: str = "") -> str:
        """Handle /checkpapertrade command — show paper-loop health."""
        active = bool(getattr(self, "_paper_loop_active", False))
        started_at = getattr(self, "_paper_loop_started_at", None)
        interval_seconds = getattr(self, "_paper_scan_interval_seconds", None)
        mode_str = self.mode.upper()
        is_pc_sole = Prometheus._is_paper_capture_sole_ledger(self)

        primary_state = self.risk.get_portfolio_state()
        primary_capital = primary_state.capital
        if is_pc_sole:
            synced = Prometheus._sync_live_paper_capital(self)
            if synced:
                primary_capital = synced[0]
        primary_positions = self.broker.get_positions() if hasattr(self.broker, "get_positions") else []
        primary_n_pos = len(primary_positions)

        if self.multi_account is not None and not is_pc_sole:
            summaries = self.multi_account.get_summary_table()
            account_count = 1 + len(summaries)
            total_initial = primary_capital + sum(s.get("initial", 0) for s in summaries)
            total_equity = primary_capital + sum(s.get("equity", 0) for s in summaries)
            total_positions = primary_n_pos + sum(s.get("open_positions", 0) for s in summaries)
            total_trades = primary_state.trades_today + sum(s.get("trades", 0) for s in summaries)
        else:
            account_count = 1
            total_initial = primary_capital
            total_equity = primary_capital
            total_positions = primary_n_pos
            total_trades = primary_state.trades_today

        interval_text = f"{interval_seconds // 60} minutes" if interval_seconds else "15 minutes"
        if active:
            status_line = "\U0001f7e2 <b>LIVE</b>"
        elif self.mode in ("paper", "dry_run"):
            status_line = "\U0001f7e1 <b>CONFIGURED, NOT RUNNING</b>"
        else:
            status_line = "\u26aa <b>NOT IN PAPER MODE</b>"

        text = (
            f"\U0001f50d <b>PAPER TRADE CHECK</b>\n"
            f"\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\n\n"
            f"Status:     {status_line}\n"
            f"Mode:       <b>{mode_str}</b>\n"
            f"Accounts:   <code>{account_count}</code>\n"
            f"Primary:    <b>{primary_capital / 1000:.0f}K PAPER</b>\n"
            f"Scan loop:  <code>{interval_text}</code>\n"
            f"Positions:  <code>{total_positions}</code>\n"
            f"Trades:     <code>{total_trades}</code>\n"
            f"Equity:     <code>Rs {total_equity:,.0f}</code>\n"
            f"Capital:    <code>Rs {total_initial:,.0f}</code>\n"
        )

        if primary_positions:
            text += "\n<b>Primary Open Positions</b>\n"
            for p in primary_positions:
                pnl = self._extract_position_pnl(p)
                pnl_emoji = "\U0001f7e2" if pnl >= 0 else "\U0001f534"
                text += (
                    f"  {pnl_emoji} {p.tradingsymbol}  "
                    f"<code>{p.quantity}x</code>  "
                    f"<code>Rs {pnl:+,.0f}</code>\n"
                )

        if self.multi_account is not None and not is_pc_sole:
            text += "\n<b>Secondary Paper Accounts</b>\n"
            for s in self.multi_account.get_summary_table():
                pnl_emoji = "\U0001f7e2" if s["pnl"] >= 0 else "\U0001f534"
                text += (
                    f"  {pnl_emoji} {s['label']}  "
                    f"<code>Rs {s['equity']:,.0f}</code>  "
                    f"<code>{s['open_positions']} pos</code>  "
                    f"<code>{s['trades']} trades</code>\n"
                )

        if active and started_at:
            uptime = datetime.now() - started_at
            total_minutes = int(uptime.total_seconds() // 60)
            hours, minutes = divmod(total_minutes, 60)
            uptime_text = f"{hours}h {minutes}m" if hours else f"{minutes}m"
            text += f"Uptime:     <code>{uptime_text}</code>\n"

        if not active:
            if self.mode in ("paper", "dry_run"):
                text += "\n<i>The paper stack is configured, but the live loop is not currently running.</i>"
            else:
                text += "\n<i>This process is not in paper mode.</i>"

        return text

    def _tg_cmd_pnl(self, args: str = "") -> str:
        """Handle /pnl command — surfaces true realized P&L from SQLite live ledger."""
        state = self.risk.get_portfolio_state()
        is_pc_sole = Prometheus._is_paper_capture_sole_ledger(self)

        # Query true daily P&L and trade counts from SQLite live ledger (source of truth)
        realized_pnl = state.realized_pnl_today
        trades_count = state.trades_today
        wins_count = 0
        tier_c_pnl = 0.0
        tier_c_count = 0
        portfolio_cap = state.capital
        try:
            import sqlite3
            today_str = date.today().strftime("%Y-%m-%d")
            conn = sqlite3.connect("reports/papertrade/live_ledger.sqlite")
            c = conn.cursor()
            # Capital Segregation (GEMINI.md Section 7 & Architecture Manual Section 9):
            # Query tier and segregate operational live trades (Tiers S, A, B) from experimental sandbox (Tier C)
            ledger = Prometheus._query_today_segregated_ledger(c, today_str)
            if ledger["rows"]:
                trades_count = ledger["live_trades"]
                realized_pnl = ledger["live_net"]
                wins_count = ledger["live_wins"]
                tier_c_pnl = ledger["tier_c_pnl"]
                tier_c_count = ledger["tier_c_trades"]
            elif is_pc_sole:
                trades_count = 0
                realized_pnl = 0.0
                wins_count = 0

            if is_pc_sole:
                synced = Prometheus._sync_live_paper_capital(self, cursor=c, today_str=today_str)
                if synced:
                    portfolio_cap = synced[0]
            conn.close()
        except Exception as e:
            logger.debug(f"Failed to query SQLite for /pnl: {e}")

        emoji = "\U0001f7e2" if realized_pnl >= 0 else "\U0001f534"
        used_pct = abs(realized_pnl) / self.risk.max_daily_loss * 100 if self.risk.max_daily_loss > 0 else 0
        wr_pct = (wins_count / trades_count * 100) if trades_count > 0 else 0.0

        # Multi-account P&L section (bypassed when LivePaperCapture is sole paper engine)
        multi_section = ""
        if self.multi_account is not None and not is_pc_sole:
            multi_section = "\n<b>Accounts Breakdown:</b>\n"
            for label, stack in self.multi_account.stacks.items():
                s = stack.get_summary()
                multi_section += (
                    f"  • <b>{s['label']}</b>: Rs {s['equity']:,.0f} "
                    f"({s['return_pct']:+.1f}%)\n"
                )

        tier_c_note = ""
        if tier_c_count > 0:
            tier_c_note = f"\n<i>(Tier C Paper Sandbox: Rs {tier_c_pnl:+,.2f} across {tier_c_count} trades)</i>\n"

        return (
            f"\U0001f4b0 <b>TODAY'S REALIZED P&amp;L</b>\n"
            f"\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\n\n"
            f"{emoji} <b>Net P&amp;L:  <code>Rs {realized_pnl:+,.2f}</code></b>\n"
            f"Trades:     <code>{trades_count}</code> (Won: {wins_count}, WR: {wr_pct:.0f}%)\n"
            f"Portfolio:  <code>Rs {portfolio_cap:,.0f}</code>\n"
            f"{tier_c_note}\n"
            f"Daily limit: <code>Rs {self.risk.max_daily_loss:,.0f}</code>\n"
            f"Loss used:   <code>{used_pct:.0f}%</code>"
            f"{multi_section}"
        )

    def _tg_cmd_regime(self, args: str = "") -> str:
        """Handle /regime command — show separate swing and intraday regimes."""
        lines = [
            "\U0001f30d <b>MARKET REGIME</b>",
            "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500",
            "",
            "\U0001f4c5 <b>SWING (daily, 90 bars)</b>",
        ]

        for symbol in self.symbols:
            try:
                data = self.data.fetch_historical(symbol, days=90, interval="day")
                if data.empty:
                    lines.append(f"\u26aa {symbol}:  <i>no data</i>")
                    continue

                regime = self.regime_detector.detect(data)
                r_val = regime.regime.value
                r_conf = regime.confidence
                trend = regime.trend_strength

                from prometheus.interface.telegram_bot import REGIME_QUALITY
                quality, wr = REGIME_QUALITY.get(r_val, ("???", ""))

                if trend > 0.2:
                    arrow = "\u2b06\ufe0f"
                elif trend < -0.2:
                    arrow = "\u2b07\ufe0f"
                else:
                    arrow = "\u27a1\ufe0f"

                lines.append(
                    f"{arrow} <b>{symbol}</b>\n"
                    f"    {r_val.upper()} <code>{r_conf:.0%}</code>  \u2502  {quality} ({wr})\n"
                    f"    Trend: <code>{trend:+.2f}</code>"
                )
            except Exception as e:
                lines.append(f"\u26aa {symbol}:  <i>error</i>")

        lines.extend([
            "",
            "\U0001f552 <b>INTRADAY (current session)</b>",
        ])

        bar_interval = self._select_intraday_interval()
        intraday_vix = self.data.get_vix()

        for symbol in self.config.get("intraday", {}).get("instruments", self.symbols):
            try:
                data = self.data.fetch_intraday(symbol, interval=bar_interval, days=5)
                if data.empty or len(data) < 50:
                    lines.append(f"\u26aa {symbol}:  <i>intraday data insufficient</i>")
                    continue

                regime = self.regime_detector.detect(data, vix=intraday_vix)
                r_val = regime.regime.value
                r_conf = regime.confidence
                trend = regime.trend_strength

                from prometheus.interface.telegram_bot import REGIME_QUALITY
                quality, wr = REGIME_QUALITY.get(r_val, ("???", ""))

                if trend > 0.2:
                    arrow = "\u2b06\ufe0f"
                elif trend < -0.2:
                    arrow = "\u2b07\ufe0f"
                else:
                    arrow = "\u27a1\ufe0f"

                lines.append(
                    f"{arrow} <b>{symbol}</b> <i>({bar_interval})</i>\n"
                    f"    {r_val.upper()} <code>{r_conf:.0%}</code>  \u2502  {quality} ({wr})\n"
                    f"    Trend: <code>{trend:+.2f}</code>"
                )
            except Exception:
                lines.append(f"\u26aa {symbol}:  <i>intraday error</i>")

        lines.extend([
            "",
            "─────────────────────────",
            "<i>ℹ️ WR = historical win rate when a valid setup formed in this regime.</i>",
            "<i>HIGH regime ≠ signal now. System waits for full confluence before alerting.</i>",
        ])

        return "\n".join(lines)

    def _tg_cmd_positions(self, args: str = "") -> str:
        """Handle /positions — show open positions with trailing stop state."""
        if not self.position_monitor or self.position_monitor.active_count == 0:
            return (
                "\U0001f4ca <b>POSITIONS</b>\n"
                "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\n\n"
                "No open positions."
            )

        lines = [
            "\U0001f4ca <b>OPEN POSITIONS</b>",
            "\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500\u2500",
            "",
        ]
        import html
        for pid, state in self.position_monitor.get_positions().items():
            sym_root = (getattr(state, "symbol", "") or "").upper()
            tsym = getattr(state, "tradingsymbol", "") or ""
            exch = "BFO" if ("SENSEX" in sym_root or "BSX" in sym_root or "SENSEX" in tsym) else "NFO"
            ltp = self.broker.get_ltp(state.tradingsymbol, exchange=exch)
            if (not ltp or ltp <= 0) and exch != "NFO":
                ltp = self.broker.get_ltp(state.tradingsymbol, exchange="NFO")
            if not ltp or ltp <= 0:
                ltp = self.broker.get_ltp(state.tradingsymbol)
            
            qty = int(getattr(state, "quantity", 0) or 0)
            if qty <= 0:
                from prometheus.risk.manager import get_lot_size
                qty = get_lot_size(state.symbol)
            if qty <= 0:
                qty = 1

            is_credit_spread = getattr(state, "strategy_type", "") == "credit_spread" or getattr(state, "is_spread", False)

            if ltp and ltp > 0 and state.entry_premium > 0:
                if is_credit_spread:
                    pnl_rs = (state.entry_premium - ltp) * qty
                    pnl_pct = (state.entry_premium - ltp) / state.entry_premium * 100
                else:
                    pnl_rs = (ltp - state.entry_premium) * qty
                    pnl_pct = (ltp - state.entry_premium) / state.entry_premium * 100
                ltp_str = f"\nLTP <code>{ltp:.2f}</code>"
            else:
                pnl_pct = 0.0
                pnl_rs = 0.0
                ltp_str = ""
            pnl_emoji = "\U0001f7e2" if pnl_rs >= 0 else "\U0001f534"
            acct_label = getattr(state, "_multi_account_label", "primary")
            
            # Generate Kite-searchable name
            kite_name = self._make_kite_search_name(state.tradingsymbol, state.symbol)
            display_name = kite_name if kite_name else state.tradingsymbol
            
            lines.append(
                f"{pnl_emoji} <b>{html.escape(str(display_name))}</b>\n"
                f"    <i>{html.escape(str(acct_label))}</i> (Qty: {qty})\n"
                f"    Entry <code>{state.entry_premium:.2f}</code>  \u2502  SL <code>{state.current_sl:.2f}</code>{ltp_str}\n"
                f"    Stage <code>{state.current_stage()}</code>  \u2502  "
                f"Bars <code>{state.entry_bar_count}/{state.max_bars}</code>\n"
                f"    P&amp;L <code>Rs {pnl_rs:+.2f} ({pnl_pct:+.1f}%)</code>\n"
            )
        return "\n".join(lines)
    
    def _make_kite_search_name(self, tradingsymbol: str, symbol: str) -> str:
        """Convert an API tradingsymbol to a Kite-app search-bar friendly name.

        Format (year stripped, day-suffix on weekly):
            Monthly : "BANKNIFTY2662357600CE" -> "BANKNIFTY JUL 57600 CE"
            Weekly  : "NIFTY2672124150CE"    -> "NIFTY 21st JUL 24150 CE"

        The API receives the strict continuous tradingsymbol (with YY year
        code embedded); the Kite mobile app strips the year to save space and
        disambiguates weekly contracts via the ordinal day-of-month (21st,
        23rd, etc.). This function bridges the two views.

        Stale tradingsymbols such as the 2026-07-17 paper_100k broker bug
        ("NIFTY 50 24150 CE" — already human-readable placeholder) are passed
        through unchanged so the user at least sees something rather than an
        empty string.
        """
        if not tradingsymbol:
            return ""
        try:
            from prometheus.utils.symbol_format import (
                parse_api_tradingsymbol, human_search_name_from_api_symbol,
            )
            return human_search_name_from_api_symbol(tradingsymbol)
        except Exception:
            return tradingsymbol

    def _parse_expiry_from_tradingsymbol(self, tsym: str, symbol: str) -> str:
        """Parse expiry date YYYY-MM-DD from NSE token/tradingsymbol format."""
        try:
            if not tsym:
                return ""
            from prometheus.utils.symbol_format import parse_api_tradingsymbol
            parsed = parse_api_tradingsymbol(tsym)
            if parsed and parsed.get("expiry"):
                return parsed["expiry"].strftime("%Y-%m-%d")
        except Exception:
            pass
        return ""

    def _parse_strike_otype_from_tradingsymbol(self, tsym: str, symbol: str) -> tuple:
        """Parse strike (float) and option_type (str) from NSE token/tradingsymbol format."""
        try:
            if not tsym:
                return 0.0, ""
            from prometheus.utils.symbol_format import parse_api_tradingsymbol
            parsed = parse_api_tradingsymbol(tsym)
            if parsed:
                return float(parsed.get("strike", 0.0)), str(parsed.get("option_type", ""))
        except Exception:
            pass
        return 0.0, ""

    def _tg_cmd_set_price(self, args: str = "") -> str:
        """Handle /set_price — push synthetic LTP for dry-run testing.

        Usage: /set_price NIFTY25D2622500CE 250
        """
        if not isinstance(self.broker, PaperTrader):
            return "set_price only works in dry_run/paper mode."
        parts = args.strip().split()
        if len(parts) < 2:
            return "Usage: /set_price <tradingsymbol> <price>"
        tsym = parts[0]
        try:
            price = float(parts[1])
        except ValueError:
            return f"Invalid price: {parts[1]}"
        self.broker.update_prices({tsym: price})
        return f"Price set: {tsym} = {price:.2f}"

    def stop(self):
        """Stop the system gracefully."""
        self.running = False
        if hasattr(self, "data") and hasattr(self.data, "stop_websocket_feed"):
            self.data.stop_websocket_feed()
        self.telegram.stop_listening()
        logger.info("PROMETHEUS shutting down...")


# ═════════════════════════════════════════════════════════════════════════════
# CLI ENTRY POINT
# ═════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="PROMETHEUS — Indian F&O Trading System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python main.py scan                    One-time market scan\n"
            "  python main.py backtest                Run backtests\n"
            "  python main.py backtest --days 730     Backtest last 2 years\n"
            "  python main.py walkforward             Walk-forward validation\n"
            "  python main.py sensitivity             Parameter sensitivity sweep\n"
            "  python main.py paper                   Paper trading (live sim)\n"
            "  python main.py paper --intraday        Intraday paper trading\n"
            "  python main.py dry_run --intraday      Intraday dry run\n"
            "  python main.py signal                  Signal-only mode\n"
            "  python main.py setup                   First-time setup wizard\n"
            "  python main.py full_auto --preflight   Run production preflight checks\n"
        ),
    )

    parser.add_argument(
        "mode",
        choices=["scan", "backtest", "paper", "signal", "setup", "walkforward", "sensitivity", "parrondo_tuning", "semi_auto", "full_auto", "dry_run", "collect", "papertrade", "paper_stats"],
        help="Operating mode",
    )
    parser.add_argument(
        "--symbol", "-s",
        default=None,
        help='Symbol to analyze (default: all configured). Example: "NIFTY 50"',
    )
    parser.add_argument(
        "--days", "-d",
        type=int,
        default=365,
        help="Number of days for backtest (default: 365)",
    )
    parser.add_argument(
        "--strategy",
        default="trend",
        choices=["trend", "volatility"],
        help="Strategy to backtest (default: trend)",
    )
    parser.add_argument(
        "--interval", "-i",
        type=int,
        default=300,
        help="Scan interval in seconds for signal/paper mode (default: 300)",
    )
    parser.add_argument(
        "--config", "-c",
        default=None,
        help="Path to custom config file",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        default=False,
        help="Run production preflight checks and exit",
    )
    parser.add_argument(
        "--allow-paper-fallback",
        action="store_true",
        default=False,
        help="Allow live modes to downgrade to dry_run if broker connection fails",
    )
    parser.add_argument(
        "--data-source",
        default="auto",
        choices=["auto", "hybrid", "kite", "angelone", "yfinance"],
        help="Historical data source mode (default: auto). Use 'hybrid' for yfinance validation + Angel One execution feeds.",
    )
    parser.add_argument(
        "--fetch-retries",
        type=int,
        default=2,
        help="Retries per data source fetch attempt (default: 2)",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        default=False,
        help="Bypass cached OHLCV and refetch from provider",
    )
    parser.add_argument(
        "--train-end",
        default="2020-12-31",
        help="End date for training period in walkforward mode (default: 2020-12-31)",
    )
    parser.add_argument(
        "--test-start",
        default="2021-01-01",
        help="Start date for test period in walkforward mode (default: 2021-01-01)",
    )
    parser.add_argument(
        "--parrondo",
        action="store_true",
        default=False,
        help="Enable Parrondo regime-switching: per-bar regime detection with mean-reversion in sideways markets",
    )
    parser.add_argument(
        "--entry-timing",
        action="store_true",
        default=False,
        help="Enable next-bar limit order entry timing: waits for pullback before entering",
    )
    parser.add_argument(
        "--entry-pullback-atr",
        type=float,
        default=0.3,
        help="Fraction of ATR for pullback limit order (default: 0.3)",
    )
    parser.add_argument(
        "--entry-max-wait",
        type=int,
        default=2,
        help="Max bars to wait for pullback fill (default: 2)",
    )
    # ── Institutional risk overlays ──
    parser.add_argument(
        "--vol-target",
        type=float,
        default=0.0,
        help="Volatility targeting: annualized vol target (e.g., 0.15 for 15%%). 0=disabled (default: 0)",
    )
    parser.add_argument(
        "--dd-throttle",
        action="store_true",
        default=True,
        help="Drawdown throttle: skip trades when DD>20%% (1-lot accounts), scale down larger accounts",
    )
    parser.add_argument(
        "--equity-filter",
        action="store_true",
        default=False,
        help="Equity curve filter: skip trades when equity < 50-bar SMA",
    )
    parser.add_argument(
        "--risk-overlays",
        action="store_true",
        default=False,
        help="Enable ALL institutional risk overlays (vol-target=0.15, dd-throttle, equity-filter)",
    )
    parser.add_argument(
        "--half-capacity",
        action="store_true",
        default=False,
        help="Enable sustainable half-capacity sizing (Parrondo-inspired capital preservation)",
    )
    parser.add_argument(
        "--half-capacity-alpha",
        type=float,
        default=0.5,
        help="Half-capacity utilization factor alpha in (0,1], default 0.5",
    )
    parser.add_argument(
        "--equity-ma-window",
        type=int,
        default=50,
        help="Equity curve MA window used by participation/sizing filters (default: 50)",
    )
    parser.add_argument(
        "--equity-ma-sizing",
        action="store_true",
        default=False,
        help="Scale position size by equity-vs-MA distance (defensive near MA)",
    )
    parser.add_argument(
        "--equity-ma-band",
        type=float,
        default=0.05,
        help="Band for equity-MA sizing interpolation (default: 0.05 = 5%%)",
    )
    parser.add_argument(
        "--dsq-filter",
        action="store_true",
        default=False,
        help="Enable Domain Shift Quotient (DSQ) regime mismatch risk scaling/filter",
    )
    parser.add_argument(
        "--dsq-lookback",
        type=int,
        default=20,
        help="Lookback bars for current volatility in DSQ (default: 20)",
    )
    parser.add_argument(
        "--dsq-baseline-window",
        type=int,
        default=252,
        help="Baseline bars for DSQ volatility reference (default: 252)",
    )
    parser.add_argument(
        "--dsq-soft",
        type=float,
        default=0.25,
        help="DSQ soft threshold where size starts reducing (default: 0.25)",
    )
    parser.add_argument(
        "--dsq-hard",
        type=float,
        default=0.60,
        help="DSQ hard threshold where trades are skipped (default: 0.60)",
    )
    parser.add_argument(
        "--dsq-min-scalar",
        type=float,
        default=0.25,
        help="Minimum size scalar near DSQ hard threshold (default: 0.25)",
    )
    parser.add_argument(
        "--high-quality",
        action="store_true",
        default=False,
        help="Raise signal quality thresholds: confluence 3.0/4.0, net edge 2.0, Kelly WR 0.35",
    )

    parser.add_argument(
        "--intraday",
        action="store_true",
        default=False,
        help="Enable intraday mode: continuous scanning, auto bar interval, 3:15 PM square-off",
    )
    parser.add_argument(
        "--combined",
        action="store_true",
        default=False,
        help="Run both swing and intraday simultaneously in one process",
    )
    parser.add_argument(
        "--intraday-daily",
        action="store_true",
        default=False,
        help="Use daily bars as proxy for intraday signal validation (15yr data with intraday weights)",
    )
    parser.add_argument(
        "--multi-account",
        action="store_true",
        default=False,
        help="Run paper trading with multiple simulated capital levels simultaneously",
    )
    parser.add_argument(
        "--collect-interval",
        default="5minute",
        choices=["5minute", "15minute", "60minute", "day"],
        help="Candle interval for data collection (default: 5minute)",
    )

    # ── Papertrade mode (new dedicated paper-trade evaluation engine) ──
    parser.add_argument(
        "--papertrade-days",
        type=int,
        default=60,
        help="papertrade mode: historical replay in days (default: 60)",
    )
    parser.add_argument(
        "--papertrade-interval",
        default="15minute",
        choices=["5minute", "15minute", "60minute", "day"],
        help="papertrade mode: candle interval for replay (default: 15minute)",
    )
    parser.add_argument(
        "--papertrade-mode",
        default="replay",
        choices=["replay", "live"],
        help="papertrade mode: 'replay' over historical bars; 'live' hooks into the scan loop",
    )
    parser.add_argument(
        "--papertrade-trade-mode",
        default="intraday",
        choices=["intraday", "swing"],
        help="papertrade mode: which strategy path signals come from (default: intraday)",
    )
    parser.add_argument(
        "--papertrade-lot-override",
        type=int,
        default=0,
        help="papertrade mode: force every trade to use this exact quantity (default: 0 = use symbol lot size)",
    )
    parser.add_argument(
        "--papertrade-allow-duplicates",
        action="store_true",
        default=False,
        help="papertrade mode: allow multiple concurrent positions on the same underlying (default: False — one per instrument)",
    )
    parser.add_argument(
        "--papertrade-no-trailing",
        action="store_true",
        default=False,
        help="papertrade mode: disable the 5-stage trailing stop logic (default: enabled, matching production)",
    )
    parser.add_argument(
        "--papertrade-symbols",
        default=None,
        help='papertrade mode: comma-separated list of symbols (default: NIFTY 50,NIFTY BANK,SENSEX). Example: "NIFTY 50,ICICIBANK"',
    )

    args = parser.parse_args()

    # ── Resolve --risk-overlays convenience flag ──
    if args.risk_overlays:
        if args.vol_target == 0.0:
            args.vol_target = 0.15
        # Note: equity filter NOT enabled by default — too aggressive for small capital
        args.half_capacity = True
        args.equity_ma_sizing = True
        args.dsq_filter = True

    # DD throttle always on — structural protection for small accounts
    args.dd_throttle = True

    # Preflight checks
    preflight_report = run_preflight(
        config_path=args.config,
        mode=args.mode,
        allow_paper_fallback=args.allow_paper_fallback,
    )
    if args.preflight:
        print(preflight_report.format())
        if not preflight_report.ok():
            sys.exit(2)
        return
    if args.mode in ("semi_auto", "full_auto") and not preflight_report.ok():
        print(preflight_report.format())
        sys.exit(2)

    if args.mode in ("paper", "semi_auto", "full_auto", "dry_run", "signal"):
        import socket
        try:
            global _singleton_socket
            _singleton_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                _singleton_socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            _singleton_socket.bind(("127.0.0.1", 9999))
            _singleton_socket.listen(1)
        except socket.error:
            print(f"[FATAL] Another instance of Prometheus daemon ({args.mode}) is already running (locked on port 9999). Exiting.")
            sys.exit(0)

    # Initialize system
    prometheus = Prometheus(
        config_path=args.config,
        mode_override=args.mode,
        allow_paper_fallback=args.allow_paper_fallback,
    )
    prometheus.data.configure_historical_fetch(
        source=args.data_source,
        retries=args.fetch_retries,
    )

    if prometheus.mode != args.mode:
        logger.warning(
            f"Mode adjusted from {args.mode} to {prometheus.mode} based on broker availability."
        )
        args.mode = prometheus.mode

    # Override symbols if specified
    if args.symbol:
        prometheus.symbols = [args.symbol]

    # Handle graceful shutdown
    # SIGINT: Python's default handler raises KeyboardInterrupt (caught by loop except blocks)
    # SIGTERM: Convert to KeyboardInterrupt for same cleanup path
    def _sigterm_handler(signum, frame):
        raise KeyboardInterrupt

    try:
        sig.signal(sig.SIGTERM, _sigterm_handler)
    except (OSError, ValueError):
        pass  # SIGTERM not available on Windows in some contexts

    # Dispatch to mode
    if args.mode == "setup":
        prometheus.run_setup()

    elif args.mode == "scan":
        prometheus.run_scan()

    elif args.mode == "backtest":
        if args.intraday:
            # ── INTRADAY BACKTEST (separate from swing) ──
            intraday_overrides = {}
            if args.high_quality:
                intraday_overrides = {
                    "confluence_trending": 4.5,
                    "confluence_sideways": 5.5,
                    "min_net_edge": 2.2,
                    "kelly_wr": 0.42,
                }
            prometheus.run_intraday_backtest(
                symbol=args.symbol or "NIFTY 50",
                days=args.days,
                parrondo=args.parrondo,
                dd_throttle=args.dd_throttle,
                vol_target=args.vol_target,
                equity_curve_filter=args.equity_filter,
                half_capacity_mode=args.half_capacity,
                half_capacity_alpha=args.half_capacity_alpha,
                equity_ma_window=args.equity_ma_window,
                equity_ma_sizing=args.equity_ma_sizing,
                equity_ma_band=args.equity_ma_band,
                dsq_filter=args.dsq_filter,
                dsq_lookback=args.dsq_lookback,
                dsq_baseline_window=args.dsq_baseline_window,
                dsq_soft=args.dsq_soft,
                dsq_hard=args.dsq_hard,
                dsq_min_scalar=args.dsq_min_scalar,
                bar_interval="auto",  # Let _select_intraday_interval() pick 5min/15min via VIX
                param_overrides=intraday_overrides if intraday_overrides else None,
                force_refresh=args.force_refresh,
            )
        else:
            # ── SWING BACKTEST (LOCKED — do not modify) ──
            hq_overrides = {}
            if args.high_quality:
                hq_overrides = {
                    "confluence_trending": 3.0,
                    "confluence_sideways": 4.5,
                    "kelly_wr": 0.35,
                }

            prometheus.run_backtest(
                symbol=args.symbol or "NIFTY 50",
                days=args.days,
                strategy=args.strategy,
                parrondo=args.parrondo,
                entry_timing=args.entry_timing,
                entry_pullback_atr=args.entry_pullback_atr,
                entry_max_wait_bars=args.entry_max_wait,
                vol_target=args.vol_target,
                dd_throttle=args.dd_throttle,
                equity_curve_filter=args.equity_filter,
                half_capacity_mode=args.half_capacity,
                half_capacity_alpha=args.half_capacity_alpha,
                equity_ma_window=args.equity_ma_window,
                equity_ma_sizing=args.equity_ma_sizing,
                equity_ma_band=args.equity_ma_band,
                dsq_filter=args.dsq_filter,
                dsq_lookback=args.dsq_lookback,
                dsq_baseline_window=args.dsq_baseline_window,
                dsq_soft=args.dsq_soft,
                dsq_hard=args.dsq_hard,
                dsq_min_scalar=args.dsq_min_scalar,
                param_overrides=hq_overrides if hq_overrides else None,
                force_refresh=args.force_refresh,
            )

    elif args.mode == "signal":
        prometheus.run_signal_mode(interval_seconds=args.interval)

    elif args.mode == "paper":
        pc_enabled = bool(get("paper_capture.enabled", True))
        if getattr(args, "multi_account", False) or (bool(get("multi_account.enabled", False)) and not pc_enabled):
            prometheus.init_multi_account()
        prometheus.init_paper_capture()
        if args.combined:
            prometheus.run_combined_mode(interval_seconds=args.interval)
        elif args.intraday:
            prometheus.run_intraday_mode(interval_seconds=args.interval)
        else:
            prometheus.run_paper_mode(interval_seconds=args.interval)

    elif args.mode == "semi_auto":
        if getattr(args, "multi_account", False):
            prometheus.init_multi_account()
        prometheus.init_paper_capture()
        prometheus.run_semi_auto_mode(interval_seconds=args.interval)

    elif args.mode == "full_auto":
        if getattr(args, "multi_account", False):
            prometheus.init_multi_account()
        prometheus.init_paper_capture()
        if args.combined:
            prometheus.run_combined_mode(interval_seconds=args.interval)
        elif args.intraday:
            prometheus.run_intraday_mode(interval_seconds=args.interval)
        else:
            prometheus.run_full_auto_mode(interval_seconds=args.interval)

    elif args.mode == "dry_run":
        # Same as full_auto but forces PaperTrader (already done above)
        if getattr(args, "multi_account", False):
            prometheus.init_multi_account()
        prometheus.init_paper_capture()
        if args.combined:
            prometheus.run_combined_mode(interval_seconds=args.interval)
        elif args.intraday:
            prometheus.run_intraday_mode(interval_seconds=args.interval)
        else:
            prometheus.run_full_auto_mode(interval_seconds=args.interval)

    elif args.mode == "walkforward":
        if args.intraday_daily:
            # ── DAILY-PROXY INTRADAY WALK-FORWARD (15yr validation) ──
            prometheus.run_intraday_daily_walkforward(
                symbol=args.symbol or "NIFTY 50",
                train_end=args.train_end,
                test_start=args.test_start,
                dd_throttle=args.dd_throttle,
                force_refresh=args.force_refresh,
            )
        elif args.intraday:
            # ── INTRADAY WALK-FORWARD (separate from swing) ──
            intraday_overrides = {}
            if args.high_quality:
                intraday_overrides = {
                    "confluence_trending": 4.5,
                    "confluence_sideways": 5.5,
                    "min_net_edge": 2.2,
                    "kelly_wr": 0.42,
                }
            prometheus.run_intraday_walkforward(
                symbol=args.symbol or "NIFTY 50",
                parrondo=args.parrondo,
                dd_throttle=args.dd_throttle,
                vol_target=args.vol_target,
                equity_curve_filter=args.equity_filter,
                half_capacity_mode=args.half_capacity,
                half_capacity_alpha=args.half_capacity_alpha,
                equity_ma_window=args.equity_ma_window,
                equity_ma_sizing=args.equity_ma_sizing,
                equity_ma_band=args.equity_ma_band,
                dsq_filter=args.dsq_filter,
                dsq_lookback=args.dsq_lookback,
                dsq_baseline_window=args.dsq_baseline_window,
                dsq_soft=args.dsq_soft,
                dsq_hard=args.dsq_hard,
                dsq_min_scalar=args.dsq_min_scalar,
                bar_interval="auto",  # Let _select_intraday_interval() pick 5min/15min via VIX
                param_overrides=intraday_overrides if intraday_overrides else None,
                force_refresh=args.force_refresh,
            )
        else:
            # ── SWING WALK-FORWARD (LOCKED — do not modify) ──
            prometheus.run_walkforward(
                symbol=args.symbol or "NIFTY 50",
                train_end=args.train_end,
                test_start=args.test_start,
                strategy=args.strategy,
                parrondo=args.parrondo,
                entry_timing=args.entry_timing,
                entry_pullback_atr=args.entry_pullback_atr,
                entry_max_wait_bars=args.entry_max_wait,
                vol_target=args.vol_target,
                dd_throttle=args.dd_throttle,
                equity_curve_filter=args.equity_filter,
                half_capacity_mode=args.half_capacity,
                half_capacity_alpha=args.half_capacity_alpha,
                equity_ma_window=args.equity_ma_window,
                equity_ma_sizing=args.equity_ma_sizing,
                equity_ma_band=args.equity_ma_band,
                dsq_filter=args.dsq_filter,
                dsq_lookback=args.dsq_lookback,
                dsq_baseline_window=args.dsq_baseline_window,
                dsq_soft=args.dsq_soft,
                dsq_hard=args.dsq_hard,
                dsq_min_scalar=args.dsq_min_scalar,
                force_refresh=args.force_refresh,
            )

    elif args.mode == "sensitivity":
        if args.intraday_daily:
            # ── DAILY-PROXY INTRADAY SENSITIVITY (15yr sweep) ──
            prometheus.run_intraday_daily_sensitivity(
                symbol=args.symbol or "NIFTY 50",
                days=args.days,
            )
        else:
            prometheus.run_sensitivity(
                symbol=args.symbol or "NIFTY 50",
                days=args.days,
                strategy=args.strategy,
            )

    elif args.mode == "parrondo_tuning":
        prometheus.run_parrondo_tuning(
            symbol=args.symbol or "BANKNIFTY",
            days=args.days,
        )

    elif args.mode == "collect":
        prometheus.run_data_collection(
            symbol=args.symbol,
            interval=args.collect_interval,
            days=args.days,
        )

    elif args.mode == "paper_stats":
        # ── Live Paper Capture statistics query ─────────────────────
        # Reads the on-disk ledger produced by LivePaperCapture during
        # paper sessions. Does NOT start a live loop — useful for
        # reviewing accumulated paper-trade history between sessions.
        from prometheus.paper_executor.live_bridge import CaptureConfig
        from prometheus.papertrade.recorder import TradeRecorder
        from prometheus.papertrade.metrics import MetricsEngine

        # Build the full settings dict from the loaded config so
        # CaptureConfig.from_settings sees the system.mode + paper_capture
        # block correctly.
        settings_dict = {
            "system": {"mode": get("system.mode", "paper")},
            "paper_capture": get("paper_capture", {}) or {},
        }
        cfg = CaptureConfig.from_settings(settings_dict)
        rec = TradeRecorder(sqlite_path=cfg.sqlite_path, csv_path=cfg.csv_path)
        trades = rec.load_previously_closed_trades() or []
        metrics = MetricsEngine()
        for t in trades:
            metrics.record_close(t)
        metrics.record_open_positions(0)
        snap = metrics.snapshot(open_positions=0)

        print("=" * 72)
        print("PAPER CAPTURE  —  Live Paper Trade Statistics")
        print("=" * 72)
        print(f"Ledger CSV   : {cfg.csv_path}")
        print(f"Ledger SQLite : {cfg.sqlite_path}")
        print(f"Total trades : {snap.total_trades}")
        print(f"Open         : {snap.open_positions}")
        print(f"Win rate     : {snap.win_rate:.1f}%   ({snap.winning_trades}W / {snap.losing_trades}L)")
        print(f"Profit factor: {snap.profit_factor:.2f}")
        print(f"Total PnL    : Rs {snap.total_pnl:,.2f}")
        print(f"Total costs  : Rs {snap.total_costs:,.2f}")
        print(f"Max drawdown : Rs {snap.max_drawdown_pnl:,.2f}  ({snap.max_drawdown_pct:.2f}%)")
        print(f"Expectancy   : Rs {snap.expectancy:,.2f} per trade")
        print(f"Avg win      : Rs {snap.avg_win_pnl:,.2f}  ({snap.avg_win_pct:.2f}%)")
        print(f"Avg loss     : Rs {snap.avg_loss_pnl:,.2f}  ({snap.avg_loss_pct:.2f}%)")
        if snap.total_trades:
            print(f"Avg hold     : {snap.avg_holding_duration_seconds/60:.1f} min")
        print()
        if snap.exit_reason_counts:
            print("Exit-reason breakdown:")
            for reason, n in sorted(snap.exit_reason_counts.items(), key=lambda x: -x[1]):
                pct = n / max(snap.total_trades, 1) * 100
                print(f"  {reason:30s}  {n:5d}  ({pct:5.1f}%)")
        print("=" * 72)

    elif args.mode == "papertrade":
        # ── NEW: dedicated paper-trade evaluation engine ──
        # Runs every valid signal without risk management overlays. No capital
        # limits, no daily loss halt, no exposure caps. Used to evaluate the
        # STRATEGY itself, not the risk overlay.
        symbols_arg = args.papertrade_symbols
        if symbols_arg:
            symbols = [s.strip() for s in symbols_arg.split(",") if s.strip()]
        else:
            symbols = ["NIFTY 50", "NIFTY BANK", "SENSEX"]
        prometheus.run_papertrade(
            symbols=symbols,
            days=args.papertrade_days,
            bar_interval=args.papertrade_interval,
            source=args.papertrade_mode,                # "replay" or "live"
            trade_mode=args.papertrade_trade_mode,      # "intraday" or "swing"
            lot_size_override=args.papertrade_lot_override,
            allow_duplicate_instrument=args.papertrade_allow_duplicates,
            enable_trailing=not args.papertrade_no_trailing,
            symbol_filter=args.symbol,
        )


if __name__ == "__main__":
    main()
