"""
LivePaperCapture -- thin adapter that drives ``papertrade.PaperTradeEngine``
from a live signal+bar stream, with no risk gates.

This is the only file the live ``main.py`` interacts with. Everything below
``LivePaperCapture`` is the existing ``prometheus.papertrade`` subsystem.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Dict
import pandas as pd
import time

from prometheus.papertrade.engine import PaperTradeEngine
from prometheus.papertrade.fill_simulator import FillSimulator
from prometheus.papertrade.position_tracker import PositionTracker, CostModel
from prometheus.papertrade.metrics import MetricsEngine
from prometheus.papertrade.recorder import TradeRecorder
from prometheus.papertrade.signal_source import from_signal_dict
from prometheus.papertrade.types import (
    PaperTrade, TradeStats, TradeSnapshot,
    Position, Direction,
)
from prometheus.utils.logger import logger
from prometheus.utils.indian_market import IST


# ---------------------------------------------------------------------
# Live price-feed shim -- bridges prometheus.data engine to PriceFeed
# ---------------------------------------------------------------------

class LivePriceFeed:
    """Implements the ``papertrade.fill_simulator.PriceFeed`` protocol by
    delegating to whatever LTP source the live Prometheus uses (Kite broker
    AngelOne fetcher, or the simulated PaperTrader). Both expose
    ``get_ltp(instrument)`` -- we forward to that.

    Falls back to direct Angel One live option quotes when the primary feed
    does not have the individual option leg in memory.
    """

    def __init__(self, ltp_source: Any, data_engine: Any = None):
        self._ltp = ltp_source
        self._data_engine = data_engine
        self._last_known_prices: Dict[str, float] = {}
        self._last_known_times: Dict[str, float] = {}
        self._last_known_tokens: Dict[str, str] = {}

    def get_ltp(self, instrument: str) -> float:
        cache = None
        tok_cached = ""
        try:
            from prometheus.data.price_micro_cache import get_shared_micro_cache
            cache = get_shared_micro_cache()
            cached = cache.get_by_symbol(instrument)
            if cached and cached.price > 0:
                p = float(cached.price)
                self._last_known_prices[instrument] = p
                self._last_known_times[instrument] = time.monotonic()
                tok = getattr(cached, "symboltoken", "") or cache._by_symbol.get(instrument, "")
                if tok:
                    self._last_known_tokens[instrument] = str(tok)
                return p
            tok_cached = cache._by_symbol.get(instrument, "")
        except Exception:
            pass

        try:
            if self._ltp is not None:
                v = self._ltp.get_ltp(instrument)
                if v is not None and float(v) > 0.0:
                    p = float(v)
                    self._last_known_prices[instrument] = p
                    self._last_known_times[instrument] = time.monotonic()
                    return p
        except Exception as e:
            logger.debug(f"LivePriceFeed.get_ltp({instrument}) failed on primary source: {e}")

        # Real option quote fallback via Angel One
        if self._data_engine and getattr(self._data_engine, "angelone_options", None):
            try:
                ao = self._data_engine.angelone_options
                def _fetch_prem(s, k, o, e):
                    try:
                        return ao.get_real_premium(s, k, o, expiry=e)
                    except TypeError:
                        return ao.get_real_premium(s, k, o)

                # Handle 2-leg credit spreads (e.g. NIFTY2690824000CE/NIFTY2690824150CE)
                if "/" in instrument:
                    legs = [l.strip() for l in instrument.split("/") if l.strip()]
                    if len(legs) == 2:
                        sym1, strike1, opt1, exp1 = self._parse_option_instrument(legs[0])
                        sym2, strike2, opt2, exp2 = self._parse_option_instrument(legs[1])
                        if sym1 and strike1 and opt1 and sym2 and strike2 and opt2:
                            q1 = _fetch_prem(sym1, strike1, opt1, exp1)
                            q2 = _fetch_prem(sym2, strike2, opt2, exp2)
                            if q1 and "ltp" in q1 and q2 and "ltp" in q2:
                                ltp1 = float(q1.get("ltp", 0.0) or 0.0)
                                ltp2 = float(q2.get("ltp", 0.0) or 0.0)
                                spread_val = max(0.05, ltp1 - ltp2)
                                self._last_known_prices[instrument] = spread_val
                                self._last_known_times[instrument] = time.monotonic()
                                return spread_val

                # Single-leg option quote
                sym, strike, opt_type, exp = self._parse_option_instrument(instrument)
                if sym and strike and opt_type:
                    q = _fetch_prem(sym, strike, opt_type, exp)
                    if q and "ltp" in q and q["ltp"] is not None:
                        p = float(q["ltp"])
                        self._last_known_prices[instrument] = p
                        self._last_known_times[instrument] = time.monotonic()
                        if "token" in q:
                            self._last_known_tokens[instrument] = str(q["token"])
                        return p
            except Exception as e:
                logger.debug(f"LivePriceFeed option fallback error for {instrument}: {e}")

        # Non-hallucinatory fallback: log [STALE_DATA_ALERT], freeze trailing ratchets, preserve SL
        try:
            from prometheus.data.price_micro_cache import FallbackPolicy, get_shared_micro_cache
            now = time.monotonic()
            last_known = self._last_known_prices.get(instrument, 0.0)
            last_time = self._last_known_times.get(instrument, 0.0)
            age_sec = (now - last_time) if last_time > 0.0 else 5.0
            token = self._last_known_tokens.get(instrument, "") or tok_cached

            # Check expired micro-cache entry if local memory is blank
            if last_known <= 0.0:
                try:
                    c = cache or get_shared_micro_cache()
                    if not token:
                        token = c._by_symbol.get(instrument, "")
                    if token and token in c._cache:
                        stale_entry = c._cache[token]
                        if stale_entry.price > 0.0:
                            last_known = float(stale_entry.price)
                            age_sec = stale_entry.age(now)
                except Exception:
                    pass

            FallbackPolicy.handle_option_stale(
                symbol=instrument,
                token=token,
                last_known_price=last_known,
                age_seconds=age_sec,
            )
        except Exception:
            pass

        return 0.0

    def _parse_option_instrument(self, ts: str) -> tuple[Optional[str], Optional[int], Optional[str], Optional[str]]:
        """Extract symbol, strike, option_type, and expiry_str (YYYY-MM-DD) from standard Indian option tradingsymbol."""
        ao = getattr(self._data_engine, "angelone_options", None) if self._data_engine else None
        if ao and hasattr(ao, "UNDERLYING_MAP") and hasattr(ao, "_parse_tradingsymbol"):
            for sym_key, underlying in ao.UNDERLYING_MAP.items():
                if ts.startswith(underlying):
                    parsed = ao._parse_tradingsymbol(ts, underlying)
                    if parsed and "strike" in parsed and "option_type" in parsed:
                        return sym_key, int(parsed["strike"]), parsed["option_type"], parsed.get("expiry_str")

        import re
        from datetime import datetime, date
        opt_type = "CE" if ts.endswith("CE") else ("PE" if ts.endswith("PE") else None)
        if not opt_type:
            return None, None, None, None
        
        sym_map = {
            "BANKNIFTY": "NIFTY BANK",
            "MIDCPNIFTY": "NIFTY MIDCAP SELECT",
            "FINNIFTY": "NIFTY FIN SERVICE",
            "NIFTY": "NIFTY 50",
            "SENSEX": "SENSEX",
        }
        for prefix, sym in sym_map.items():
            if ts.startswith(prefix):
                suffix = ts[len(prefix):-2]
                month_map = {
                    "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6,
                    "7": 7, "8": 8, "9": 9, "O": 10, "N": 11, "D": 12,
                }
                # Kite weekly: e.g. 2691523600 -> YY=26, M=9, DD=15, STRIKE=23600
                m_week = re.match(r'^(\d{2})([1-9OND])(\d{2})(\d+)$', suffix)
                if m_week:
                    yy_str, m_char, dd_str, strike_str = m_week.groups()
                    try:
                        exp_dt = date(2000 + int(yy_str), month_map[m_char], int(dd_str))
                        return sym, int(strike_str), opt_type, exp_dt.strftime("%Y-%m-%d")
                    except Exception:
                        return sym, int(strike_str), opt_type, None

                # Angel One format: e.g. 15SEP2623600 -> DD=15, MON=SEP, YY=26, STRIKE=23600
                m_ao = re.match(r'^(\d{2})([A-Z]{3})(\d{2})(\d+)$', suffix)
                if m_ao:
                    dd_str, mon_str, yy_str, strike_str = m_ao.groups()
                    try:
                        month = datetime.strptime(mon_str, "%b").month
                        exp_dt = date(2000 + int(yy_str), month, int(dd_str))
                        return sym, int(strike_str), opt_type, exp_dt.strftime("%Y-%m-%d")
                    except Exception:
                        return sym, int(strike_str), opt_type, None

                # Fallback to strike only
                m = re.search(r'(\d+)$', suffix)
                if m:
                    strike = int(m.group(1))
                    return sym, strike, opt_type, None
        return None, None, None, None

    def get_quote(self, instrument: str):
        # Bid/ask not always available; the FillSimulator falls back to LTP.
        try:
            if hasattr(self._ltp, "get_quote"):
                q = self._ltp.get_quote(instrument)
                if q is not None:
                    return q
        except Exception:
            pass
        ltp = self.get_ltp(instrument)
        if ltp > 0:
            return (ltp, None, None)
        return None


# ---------------------------------------------------------------------
# LivePaperCapture -- owns one PaperTradeEngine + lifecycle plumbing
# ---------------------------------------------------------------------

@dataclass
class CaptureConfig:
    """All paper-capture knobs. Mirrors ``settings.paper_capture`` block."""
    enabled: bool = False
    csv_path: str = "reports/papertrade/live_ledger.csv"
    sqlite_path: str = "reports/papertrade/live_ledger.sqlite"
    max_concurrent_positions: int = 200    # effectively uncapped
    allow_duplicate_instrument: bool = True
    enable_trailing: bool = True
    default_max_bars_intraday: int = 16
    default_max_bars_swing: int = 96
    cost_per_side_bps: float = 1.0
    slippage_bps: int = 15
    block_correlated_duplicate_entries: bool = True
    min_option_buying_score: float = 0.0
    capture_tier_c: bool = True

    @classmethod
    def from_settings(cls, settings: Optional[dict] = None) -> "CaptureConfig":
        if not settings:
            return cls()
        pcfg = settings.get("paper_capture", {}) or {}
        return cls(
            enabled=bool(pcfg.get("enabled", False)),
            csv_path=str(pcfg.get("csv_path", "reports/papertrade/live_ledger.csv")),
            sqlite_path=str(pcfg.get("sqlite_path", "reports/papertrade/live_ledger.sqlite")),
            max_concurrent_positions=int(pcfg.get("max_concurrent_positions", 200)),
            allow_duplicate_instrument=bool(pcfg.get("allow_duplicate_instrument", True)),
            enable_trailing=bool(pcfg.get("enable_trailing", True)),
            default_max_bars_intraday=int(pcfg.get("default_max_bars_intraday", 16)),
            default_max_bars_swing=int(pcfg.get("default_max_bars_swing", 96)),
            cost_per_side_bps=float(pcfg.get("cost_per_side_bps", 1.0)),
            slippage_bps=int(pcfg.get("slippage_bps", 15)),
            block_correlated_duplicate_entries=bool(pcfg.get("block_correlated_duplicate_entries", True)),
            min_option_buying_score=float(pcfg.get("min_option_buying_score", 6.5)),
            capture_tier_c=bool(pcfg.get("capture_tier_c", True)),
        )


class StoppedOutDirectionsDict(dict):
    """Dictionary mapping (symbol, trade_type) -> set of stopped-out tiers.

    Provides backward-compatibility with set operations like .add((symbol, trade_type))
    and membership tests (key in self).
    """
    def add(self, item):
        if len(item) == 2:
            sym, d = item
            tier = "C"
        else:
            sym, d, tier = item
        key = (sym, d)
        if key not in self:
            self[key] = set()
        self[key].add(str(tier).upper())


class LivePaperCapture:
    """Single-instance adapter used by Prometheus.

    Two entry points:

      ``on_signal(refined_signal: dict)`` -- called by main.py after the
      signal has passed quality filters. Opens a paper position via the
      engine.

      ``on_bar(symbol, ohlc)`` -- called by the bar polling loop with the
      most recent closed bar. Drives exit evaluation.

    Reads / writes ``reports/papertrade/live_ledger.csv`` and
    ``reports/papertrade/live_ledger.sqlite`` for trade history.
    """

    def __init__(self, config: CaptureConfig, ltp_source: Any, telegram: Any = None, data_engine: Any = None):
        self.config = config
        self.enabled = bool(config.enabled)
        # Optional telegram forwarder — passed in by Prometheus.init_paper_capture.
        # If None, alert helpers are silently skipped. Telegram is the LIVE
        # production bot instance; we only call its send_message / alert_*
        # methods (which are non-blocking on their own worker) and we never
        # mutate its state. Paper-capture activity must never interfere with
        # the live dispatch path's use of the same singleton.
        self._telegram = telegram
        self._data_engine = data_engine
        # Capture every closed trade so we can alert after each process_bar.
        # The wrapped process_bar (below) emits a callback per close.
        self._on_close_listeners = []
        self._today_closed_instruments = set()
        self._today_stopped_out_symbol_directions = StoppedOutDirectionsDict()
        self._today_stopped_out_scores: dict = {}
        self._today_reentry_counts = {}

        # Construct the recorder (CSV+SQLite) directory-safe.
        Path(config.csv_path).parent.mkdir(parents=True, exist_ok=True)
        Path(config.sqlite_path).parent.mkdir(parents=True, exist_ok=True)

        self._feed = LivePriceFeed(ltp_source, data_engine=data_engine)
        self._recorder = TradeRecorder(
            sqlite_path=config.sqlite_path,
            csv_path=config.csv_path,
        )
        # Build the tracker with the requested cost model.
        # Bug C.2 (2026-07-25 audit): pass the recorder reference so
        # ``PositionTracker.open_position`` / ``close_position`` write to
        # the ``paper_open_positions`` SQLite table. That keeps open
        # position state durable across process restarts (the previous
        # failure mode was that open paper_capture positions were silently
        # abandoned on every restart — the trade simply vanished from the
        # in-memory dict and never got a recorded exit).
        tracker = PositionTracker(
            fill_sim=FillSimulator(
                feed=self._feed,
                slippage_bps=config.slippage_bps,
                use_bid_ask=True,
            ),
            cost_model=CostModel(cost_per_side_bps=config.cost_per_side_bps),
            enable_trailing=config.enable_trailing,
            recorder=self._recorder,
            on_sl_update=self._on_trailing_stop_updated,
            on_heartbeat=self._on_position_heartbeat,
            data_engine=self._data_engine,
            trend_aware=True,
            max_stagnation_bars=6,
            heartbeat_interval_seconds=300,
        )
        self._tracker = tracker
        # PaperTradeEngine with high cap + allow_duplicate_instrument=True
        # so EVERY valid signal becomes a paper position (the user's stated
        # goal: evaluate the strategy itself, not risk management).
        self._engine = PaperTradeEngine(
            feed=self._feed,
            signal_source=None,
            recorder=self._recorder,
            enable_trailing=config.enable_trailing,
            default_max_bars_intraday=config.default_max_bars_intraday,
            default_max_bars_swing=config.default_max_bars_swing,
            max_concurrent_positions=config.max_concurrent_positions,
            allow_duplicate_instrument=config.allow_duplicate_instrument,
            enforce_risk_ceiling=True,
        )
        # Replace the engine's auto-constructed tracker with our own
        # configured one (PaperTradeEngine builds a default in __init__,
        # but we want our config-specific CostModel + slippage).
        self._engine.tracker = tracker
        # MetricsEngine is the metrics aggregator.
        self._metrics: MetricsEngine = self._engine.metrics

        # Bug C.2 (2026-07-25 audit): re-hydrate any open paper positions
        # left in the SQLite table from the previous run. Each row is a
        # ``Position`` snapshot captured when the position was first opened
        # (and kept in step on every bar via the tracker hooks above —
        # well, almost: today we only persist at OPEN and DELETE at CLOSE,
        # which is enough to survive a sudden crash but doesn't keep
        # ``bars_held`` / ``breakeven_set`` / ``high_water_mark`` in step
        # across a restart). The recovered positions lose any in-flight
        # trailing/progress state — they re-enter the exit logic at "fresh
        # entry" status the next bar, which is a conservative behavior:
        # the SL/target/time-stop all still apply; only the BE/trailing
        # progress resets. Acceptable for paper-mode integrity (the goal
        # is to NOT LOSE the position entirely).
        try:
            recovered = self._load_and_rehydrate_open_positions()
            if recovered:
                logger.info(
                    f"[PaperCapture] recovered {recovered} open position(s) "
                    f"from SQLite (Bug C.2 persistence)"
                )
        except Exception as e:
            logger.warning(f"[PaperCapture] open-position rehydrate failed: {e}")

        # Wrap ``self._engine.process_bar`` so we receive a callback every
        # time the engine closes a paper position (SL/target/trailing/time-stop/
        # square_off/end_of_data). Each closed PaperTrade is forwarded to the
        # telegram alert helpers and any other listeners (e.g. real-time
        # statistics aggregator). The original method's return value list is
        # preserved (we don't change its public contract).
        self._engine_process_bar_orig = self._engine.process_bar
        def _wrapped_process_bar(snapshot, is_session_end=False, is_square_off=False):
            closed = self._engine_process_bar_orig(snapshot, is_session_end=is_session_end, is_square_off=is_square_off)
            for trade in closed:
                self._on_trade_closed(trade)
            return closed
        self._engine.process_bar = _wrapped_process_bar

        # Post-Exit Signal Tracking (Shadow Post-Exit Observer)
        try:
            from prometheus.papertrade.post_exit_tracker import PostExitTracker
            self.post_exit_tracker = PostExitTracker(recorder=self._engine.recorder)
        except Exception as pe_init_err:
            logger.debug(f"[PaperCapture] PostExitTracker init failed: {pe_init_err}")
            self.post_exit_tracker = None

        logger.info(
            f"[PaperCapture] initialized "
            f"enabled={self.enabled} csv={config.csv_path} "
            f"sqlite={config.sqlite_path} "
            f"max_pos={config.max_concurrent_positions} "
            f"dup_ok={config.allow_duplicate_instrument} "
            f"trailing={config.enable_trailing} "
            f"telegram={'on' if self._telegram else 'off'}"
        )

    # -----------------------------------------------------------------
    # Public surface (called from main.py)
    # -----------------------------------------------------------------

    def on_signal(self, refined_signal: dict) -> Optional[str]:
        """Forward a refined signal to the engine. Returns trade_id on success
        or None on skip. Never raises.

        Robustness behaviors:
          - If ``strike`` / ``expiry`` / ``instrument`` are missing (live
            path couldn't price an option chain — common for ICICIBANK,
            TATAMOTORS, NIFTY MIDCAP, SENSEX when Angel One searchScrip
            returns no data for the symbol), we synthesize a placeholder
            instrument key and use ``entry_price_hint`` from the strategy
            (the `_price_options` ``source=BS`` fallback). FillSimulator
            fills at the hint price — we still get a tracked paper trade.
          - If, even after the synthetic-instrument fallback, the engine
            skips the signal (rare — only when entry_price_hint is also
            0), we log a ``WARNING`` so you can see exactly which signals
            disappear and why they couldn't be captured.
        """
        if not self.enabled:
            return None
        try:
            notif = self._build_signal_notification(refined_signal)
        except Exception as e:
            logger.warning(f"[PaperCapture] signal convert failed: {e}")
            return None

        # Symbol-Level Lockout on Stop-Outs to Eliminate Martingale Ladders
        sig_symbol = notif.symbol or refined_signal.get("symbol", "")
        sig_direction = self._get_signal_trade_type(refined_signal, notif)
        sig_tier = refined_signal.get("tier") or getattr(notif, "tier", "C")
        is_spread = "/" in (notif.instrument or "") or "SPREAD" in getattr(notif, "strategy", "").upper()

        # Tier C/D Paper Tracking Gate (configurable via settings.paper_capture.capture_tier_c)
        if not getattr(self.config, "capture_tier_c", True) and str(sig_tier).upper() in ("C", "D"):
            logger.info(
                f"[PaperCapture] Skipping Tier {sig_tier} {sig_symbol} {sig_direction}: "
                f"capture_tier_c=false"
            )
            return None

        # Empirical Score Gate for Directional Option Buying (N=6 Clean-Room: 0% WR -Rs 5,815.56)
        min_ob_score = float(getattr(self.config, "min_option_buying_score", 0.0) or 0.0)
        sig_score = float(refined_signal.get("signal_score", refined_signal.get("edge_score", 0.0)) or 0.0)
        if not is_spread and min_ob_score > 0.0 and 0.0 < sig_score < min_ob_score:
            logger.info(
                f"[PaperCapture] Skipping speculative {sig_symbol} {sig_direction}: "
                f"signal_score={sig_score:.1f} < min_option_buying_score={min_ob_score:.1f}"
            )
            return None

        if self.is_direction_stopped_out(sig_symbol, refined_signal=refined_signal, tier=sig_tier):
            logger.info(
                f"Skipping re-entry on {sig_symbol} ({sig_direction}, Tier {sig_tier}): already suffered an intraday stop-out today"
            )
            return None

        # Anti-Overtrading Guard: Never open concurrent duplicate or correlated unhedged positions
        if notif.instrument and notif.instrument in self._today_closed_instruments:
            logger.info(
                f"[PaperCapture] Skipping re-entry of {notif.instrument} on {notif.symbol} "
                f"(already traded and closed today)"
            )
            return None

        _correlated_indices = {"NIFTY 50", "SENSEX", "NIFTY BANK", "NIFTY FIN SERVICE"}
        block_corr = bool(getattr(self.config, "block_correlated_duplicate_entries", True))
        for open_pos in self._engine.tracker.open_positions.values():
            if open_pos.symbol == notif.symbol:
                if is_spread and ("/" in (open_pos.instrument or "") or "SPREAD" in getattr(open_pos, "strategy", "").upper()):
                    logger.info(f"[PaperCapture] Skipping spread on {notif.symbol} — an active spread is already open ({open_pos.trade_id})")
                    return None
                if not is_spread and open_pos.direction == notif.direction:
                    logger.info(
                        f"[PaperCapture] Skipping duplicate {notif.direction.value} position on {notif.symbol} — "
                        f"active trade ({open_pos.trade_id} {open_pos.instrument}) is already open"
                    )
                    return None
            elif (
                block_corr
                and not is_spread
                and notif.symbol in _correlated_indices
                and open_pos.symbol in _correlated_indices
                and "/" not in (open_pos.instrument or "")
                and "SPREAD" not in getattr(open_pos, "strategy", "").upper()
                and open_pos.direction == notif.direction
                and not getattr(open_pos, "breakeven_set", False)
            ):
                logger.info(
                    f"[PaperCapture] Skipping correlated duplicate {notif.symbol} {notif.direction.value}: "
                    f"{open_pos.symbol} ({open_pos.trade_id}) already open in same direction before breakeven"
                )
                return None

        try:
            trade_id = self._engine.process_new_signal(notif)
            if trade_id:
                key = (sig_symbol, sig_direction)
                if key in self._today_stopped_out_symbol_directions:
                    self._today_reentry_counts[key] = self._today_reentry_counts.get(key, 0) + 1
                    logger.info(
                        f"[PaperCapture] Ignition re-entry #{self._today_reentry_counts[key]} opened for {sig_symbol} "
                        f"({sig_direction}, Tier {sig_tier}) TradeID={trade_id}"
                    )
                logger.info(
                    f"[PaperCapture] opened {notif.symbol} {notif.direction.value} "
                    f"{notif.instrument} @ hint={notif.entry_price_hint:.2f} "
                    f"id={trade_id}"
                )
                self._subscribe_ws_token_for_instrument(notif.instrument)
                self._alert_position_opened(notif, trade_id)
            else:
                # The engine logs its own detailed skip reason.
                # Emit a WARNING so you have visibility into silent rejections.
                logger.warning(
                    f"[PaperCapture] SKIP {notif.symbol} {notif.direction.value} "
                    f"instrument={notif.instrument or '<empty>'} "
                    f"hint={notif.entry_price_hint:.2f} "
                    f"(seen={self._engine.signals_seen} "
                    f"skipped_full={self._engine.signals_skipped_full} "
                    f"skipped_dup={self._engine.signals_skipped_duplicate} "
                    f"no_quote={self._engine.signals_skipped_no_quote})"
                )
                # Send a telegram alert so silent rejections are visible.
                self._alert_signal_rejected(notif, refined_signal)
            return trade_id
        except Exception as e:
            logger.error(f"[PaperCapture] on_signal error: {e}")
            return None

    def is_direction_stopped_out(
        self, symbol: str, refined_signal: dict = None, direction: str = None, tier: str = None
    ) -> bool:
        """Check if (symbol, trade_type) has already suffered an intraday stop-out today.

        Tier Isolation Invariant:
        - Tier C is an experimental, paper-only sandbox for observation. A Tier C stop-out
          in chop locks out subsequent Tier C trades, but NEVER locks out high-conviction
          institutional setups (Tier S / Tier B).
        - A Tier S or Tier B stop-out indicates that the institutional trend thesis itself failed,
          so it locks out ALL tiers (S, B, and C) in that direction for the day.
        """
        if not self.enabled:
            return False
        if direction:
            trade_type = str(direction)
        elif refined_signal:
            trade_type = self._get_signal_trade_type(refined_signal)
        else:
            return False

        key = (symbol, trade_type)
        if key not in self._today_stopped_out_symbol_directions:
            return False

        stopped_tiers = self._today_stopped_out_symbol_directions.get(key, set())
        if not stopped_tiers:
            return False

        candidate_tier = str(
            tier or (refined_signal.get("tier") if refined_signal else "C") or "C"
        ).upper()

        # High-conviction institutional setups (Tier S / Tier B) are ONLY locked out
        # if a prior Tier S or Tier B setup stopped out in that direction today.
        # Low-conviction experimental paper setups (Tier C) NEVER veto Tier S or Tier B.
        if candidate_tier in ("S", "B"):
            return ("S" in stopped_tiers) or ("B" in stopped_tiers)

        # High-conviction setups demoted to Tier C due to GEX/microstructure (Score >= 8.0)
        # must NOT be blocked solely by speculative low-conviction morning probes (Score < 6.5).
        candidate_score = float(
            (refined_signal.get("signal_score", refined_signal.get("edge_score", 0.0)) if refined_signal else 0.0) or 0.0
        )
        max_stopped_score = self._today_stopped_out_scores.get(key)
        if (
            candidate_tier == "C"
            and candidate_score >= 8.0
            and ("S" not in stopped_tiers and "B" not in stopped_tiers)
            and (max_stopped_score is not None and 0.0 < max_stopped_score < 6.5)
        ):
            return False

        # Low-conviction setups (Tier C) are locked out if ANY setup stopped out in that direction.
        # Phase 1 Tier 2 Invariant: On confirmed Institutional Ignition Bars (Range >= 1.85x ATR, CLV >= 0.70),
        # permit exactly ONE secondary re-entry in Tier C paper sandbox for empirical tracking.
        is_ignition = bool(refined_signal.get("is_ignition_bar")) if refined_signal else False
        reentry_count = getattr(self, "_today_reentry_counts", {}).get(key, 0)
        if is_ignition and candidate_tier in ("C", "D") and reentry_count < 1:
            return False

        return len(stopped_tiers) > 0

    def get_today_realized_net_pnl(self, tiers: tuple = None) -> float:
        """Return total realized net PnL from live_ledger.sqlite for today.
        If tiers is provided (e.g. ('S', 'A', 'B')), calculates net PnL exclusively
        for those tiers, segregating live capital from Tier C experimental sandbox telemetry.
        """
        try:
            import sqlite3
            from datetime import datetime
            import pytz
            from pathlib import Path
            IST = pytz.timezone("Asia/Kolkata")
            today_str = datetime.now(IST).strftime("%Y-%m-%d")
            ledger_db = getattr(self.config, "sqlite_path", None)
            if not ledger_db or not Path(ledger_db).exists():
                ledger_db = Path("reports/papertrade/live_ledger.sqlite")
            with sqlite3.connect(str(ledger_db)) as conn:
                cur = conn.cursor()
                if tiers:
                    placeholders = ",".join("?" for _ in tiers)
                    cur.execute(
                        f"SELECT COALESCE(SUM(net_pnl), 0.0) FROM paper_trades WHERE entry_time LIKE ? AND tier IN ({placeholders})",
                        (f"{today_str}%", *tiers),
                    )
                else:
                    cur.execute(
                        "SELECT COALESCE(SUM(net_pnl), 0.0) FROM paper_trades WHERE entry_time LIKE ?",
                        (f"{today_str}%",),
                    )
                row = cur.fetchone()
                return float(row[0] or 0.0) if row else 0.0
        except Exception as e:
            logger.debug(f"[PaperCapture] get_today_realized_net_pnl failed: {e}")
            return 0.0

    def get_today_consecutive_losses(self, tiers: tuple = None) -> int:
        """Return count of consecutive losing trades at the end of today's session.
        If tiers is provided (e.g. ('S', 'A', 'B')), only counts consecutive losses
        among setups belonging to those tiers, preventing Tier C sandbox noise from halting the system.
        """
        try:
            import sqlite3
            from datetime import datetime
            import pytz
            from pathlib import Path
            IST = pytz.timezone("Asia/Kolkata")
            today_str = datetime.now(IST).strftime("%Y-%m-%d")
            ledger_db = getattr(self.config, "sqlite_path", None)
            if not ledger_db or not Path(ledger_db).exists():
                ledger_db = Path("reports/papertrade/live_ledger.sqlite")
            with sqlite3.connect(str(ledger_db)) as conn:
                cur = conn.cursor()
                cur.execute(
                    "SELECT net_pnl, tier FROM paper_trades WHERE entry_time LIKE ? ORDER BY entry_time DESC",
                    (f"{today_str}%",),
                )
                rows = cur.fetchall()
                consec = 0
                for net_pnl, tier in rows:
                    if tiers and (not tier or str(tier).upper() not in tiers):
                        continue
                    if float(net_pnl or 0.0) < 0:
                        consec += 1
                    else:
                        break
                return consec
        except Exception as e:
            logger.debug(f"[PaperCapture] get_today_consecutive_losses failed: {e}")
            return 0

    def _build_signal_notification(self, refined_signal: dict):
        """Convert a refined signal dict to a SignalNotification, with
        synthetic-instrument fallback for symbols where Angel One searchScrip
        returned no option chain (TATAMOTORS, ICICIBANK, NIFTY MIDCAP SELECT,
        SENSEX). Uses ``entry_price`` from the strategy (``source=BS`` fallback
        from ``_price_options``) as the fill hint.

        We attempt the standard ``from_signal_dict`` first; if the result has
        an empty instrument, we synthesize one and set ``entry_price_hint``
        from the strategy's premium estimate.
        """
        notif = from_signal_dict(refined_signal)

        # If live path provided no priced strike, attempt synthetic fallback
        # so we still track the signal end-to-end with the strategy's own
        # premium estimate (Black-Scholes theoretical price).
        if not notif.instrument and notif.entry_price_hint > 0:
            synth_id = (
                f"SYNTH_{(notif.symbol or 'UNK').replace(' ', '_')}_"
                f"{notif.direction.value}"
            )
            if notif.expiry:
                synth_id += f"_{notif.expiry.replace('-', '')}"
            if notif.strike > 0:
                synth_id += f"_{int(notif.strike)}{notif.option_type}"
            logger.info(
                f"[PaperCapture] synthetic-instrument fallback for "
                f"{notif.symbol} {notif.direction.value} "
                f"(no live strike; using hint=Rs {notif.entry_price_hint:.2f}): "
                f"id={synth_id}"
            )
            notif.instrument = synth_id

        # If commitment_ratio is missing or <= 0.0, compute residual flow fallback via data engine & OI analyzer
        if (notif.commitment_ratio is None or notif.commitment_ratio <= 0.0) and self._data_engine:
            try:
                spot = notif.entry_spot or (self._data_engine.get_spot_price(notif.symbol) if hasattr(self._data_engine, "get_spot_price") else 0.0) or 0.0
                if hasattr(self._data_engine, "fetch_options_chain"):
                    chain_df = self._data_engine.fetch_options_chain(notif.symbol)
                    if not chain_df.empty:
                        if (spot is None or spot <= 0) and "underlying" in chain_df.columns:
                            und_series = pd.to_numeric(chain_df["underlying"], errors="coerce").dropna()
                            und_series = und_series[und_series > 0]
                            if not und_series.empty:
                                spot = float(und_series.iloc[0])
                        if spot and spot > 0:
                            from prometheus.signals.oi_analyzer import OIAnalyzer
                            oi_analyzer = OIAnalyzer()
                            res = oi_analyzer.analyze(chain_df, spot)
                            cr = res.get("metrics", {}).get("commitment_ratio", 0.0)
                            if cr > 0.0:
                                notif.commitment_ratio = float(cr)
                                refined_signal["commitment_ratio"] = float(cr)
            except Exception as e:
                logger.debug(f"[PaperCapture] fallback commitment_ratio calculation failed: {e}")

        return notif

    def _alert_signal_rejected(self, notif, original_refined: dict) -> None:
        """Send a telegram alert when a signal reached _dispatch_multi_account
        but the PaperCapture engine couldn't open a position. Gives you
        visibility into silent signal loss (e.g. no LTP, no priced strike).
        """
        if self._telegram is None:
            return
        try:
            if not getattr(self.config, "skip_alerts", True):
                return
            reason_parts = []
            if not notif.instrument:
                reason_parts.append("no instrument (Angel One searchScrip returned no data)")
            if notif.entry_price_hint <= 0:
                reason_parts.append("no entry_price hint (strategy premium estimate missing)")
            reason = "; ".join(reason_parts) if reason_parts else "FillSimulator rejected"
            try:
                self._telegram.send_message(
                    f"\u26a0\ufe0f <b>PAPER CAPTURE — signal skipped</b>\n"
                    f"{notif.symbol} {notif.direction.value}\n"
                    f"Reason: {reason}\n"
                    f"Hint price: Rs {notif.entry_price_hint:.2f}\n"
                    f"Strike: {notif.strike}  Expiry: {notif.expiry or 'none'}\n"
                    f"Score: {notif.signal_score:.2f}\n"
                    f"Strategy: {notif.strategy}"
                )
            except Exception:
                pass
        except Exception as e:
            logger.debug(f"[PaperCapture] _alert_signal_rejected failed: {e}")

    # -----------------------------------------------------------------
    # Telegram alert helpers (no-ops if no telegram instance wired)
    # -----------------------------------------------------------------

    def _on_trailing_stop_updated(
        self,
        pos,
        old_sl: float,
        new_sl: float,
        stage: str,
        current_price: float,
        gain_pts: float,
        cost_buffer_pts: float,
    ) -> None:
        """Callback invoked whenever PositionTracker ratchets up the trailing stop."""
        if self._telegram is None:
            return
        try:
            health_score = None
            health_summary = ""
            if self._tracker and getattr(self._tracker, "health_engine", None):
                try:
                    report = self._tracker.health_engine.evaluate_position_health(pos, current_premium=current_price)
                    if report:
                        health_score = getattr(report, "health_score", None)
                        from prometheus.execution.position_health import format_health_summary
                        health_summary = format_health_summary(report)
                except Exception as he:
                    logger.debug(f"[PaperCapture] health eval failed for trailing stop: {he}")

            self._telegram.alert_trailing_stop_updated(
                symbol=pos.symbol,
                instrument=pos.instrument,
                old_sl=old_sl,
                new_sl=new_sl,
                stage=stage,
                current_price=current_price,
                gain_pts=gain_pts,
                cost_pts=cost_buffer_pts,
                entry_price=getattr(pos, "entry_price", 0.0),
                health_score=health_score,
                health_summary=health_summary,
            )
        except Exception as e:
            logger.debug(f"[PaperCapture] alert_trailing_stop_updated failed: {e}")

    def _on_position_heartbeat(
        self,
        pos,
        current_price: float,
        elapsed_seconds: int,
        milestone: int,
        health_report=None,
    ) -> None:
        """Callback invoked whenever PositionTracker hits a 5-minute milestone."""
        if self._telegram is None:
            return
        try:
            is_spread = (
                "/" in (getattr(pos, "instrument", "") or "")
                or "SPREAD" in str(getattr(pos, "strategy", "")).upper()
                or "SPREAD" in str(getattr(pos.direction, "value", "")).upper()
            )
            if is_spread:
                side = "BEAR CALL SPREAD" if getattr(pos.direction, "value", "") == "SHORT" else "BULL PUT SPREAD"
            else:
                side = "BUY CE" if getattr(pos.direction, "value", "") == "LONG" else "BUY PE"

            entry_price = float(getattr(pos, "entry_price", 0.0) or 0.0)
            curr_price = float(current_price or 0.0)
            qty = int(getattr(pos, "quantity", 0) or 0)

            if is_spread:
                gain_pts = round(entry_price - curr_price, 2)
                return_pct = round((gain_pts / entry_price * 100), 2) if entry_price > 0 else 0.0
            else:
                gain_pts = round(curr_price - entry_price, 2)
                return_pct = round((gain_pts / entry_price * 100), 2) if entry_price > 0 else 0.0

            gross_pnl = round(gain_pts * qty, 2) if qty > 0 else round(gain_pts, 2)

            cost_est = 57.0
            tracker = getattr(self, "_tracker", None) or getattr(getattr(self, "_engine", None), "tracker", None)
            if tracker and hasattr(tracker, "cost_model"):
                try:
                    entry_notional = entry_price * qty
                    exit_notional = curr_price * qty
                    if hasattr(tracker.cost_model, "calculate_trade_cost"):
                        cost_est = tracker.cost_model.calculate_trade_cost(
                            entry_notional=entry_notional,
                            exit_notional=exit_notional,
                            is_spread=is_spread,
                        )
                    elif hasattr(tracker.cost_model, "cost_for_notional"):
                        cost_est = tracker.cost_model.cost_for_notional(entry_notional) + tracker.cost_model.cost_for_notional(exit_notional)
                except Exception:
                    cost_est = 57.0
            net_pnl = round(gross_pnl - cost_est, 2)
            net_pnl_pts = round(net_pnl / qty, 2) if qty > 0 else gain_pts

            stage = "INITIAL"
            if getattr(pos, "breakeven_set", False):
                stage = "BREAKEVEN"
            elif getattr(pos, "half_risk_set", False):
                stage = "HALF RISK"

            health_score = None
            health_summary = ""
            report = health_report
            if report is None and tracker and getattr(tracker, "health_engine", None):
                try:
                    report = tracker.health_engine.evaluate_position_health(pos, curr_price)
                except Exception as e:
                    logger.debug(f"[PaperCapture] health engine eval error: {e}")

            if report:
                health_score = getattr(report, "health_score", None)
                from prometheus.execution.position_health import format_health_summary
                health_summary = format_health_summary(report)

            mins = elapsed_seconds // 60
            secs = elapsed_seconds % 60
            duration_str = f"{mins}m {secs}s" if mins < 5 else f"{mins} minutes"

            update_info = {
                "trade_id": getattr(pos, "trade_id", ""),
                "symbol": getattr(pos, "symbol", ""),
                "instrument": getattr(pos, "instrument", ""),
                "direction": side,
                "side": side,
                "quantity": qty,
                "entry_price": entry_price,
                "current_price": curr_price,
                "gross_pnl_pts": gain_pts,
                "gross_pnl": gross_pnl,
                "net_pnl": net_pnl,
                "net_pnl_pts": net_pnl_pts,
                "stop_loss": getattr(pos, "stop_loss", 0.0),
                "target": getattr(pos, "target", 0.0),
                "trailing_stage": stage,
                "holding_duration": duration_str,
                "holding_duration_seconds": elapsed_seconds,
                "health_score": health_score,
                "health_summary": health_summary,
                "health_report": report,
                "milestone": milestone,
            }

            self._telegram.alert_trade_update(update_info)
        except Exception as e:
            logger.warning(f"[PaperCapture] _on_position_heartbeat failed: {e}")

    def _alert_position_opened(self, notif, trade_id: str) -> None:
        # Internal capture logging — main signal alert already sent rank & execution details
        logger.info(
            f"[PaperCapture] Tracked position opened: {notif.symbol} {notif.instrument} "
            f"@{notif.entry_price_hint:.2f} (TradeID: {trade_id})"
        )

    def _alert_position_closed(self, trade) -> None:
        if self._telegram is None:
            return
        try:
            is_spread = "/" in (trade.instrument or "") or "SPREAD" in getattr(trade, "strategy", "").upper()
            if is_spread:
                side = "BEAR CALL SPREAD" if trade.direction.value == "SHORT" else "BULL PUT SPREAD"
            else:
                side = "BUY CE" if trade.direction.value == "LONG" else "BUY PE"
            raw_reason = trade.exit_reason.value if hasattr(trade.exit_reason, "value") else str(trade.exit_reason)

            from prometheus.utils.symbol_format import human_search_name_from_api_symbol
            kite_search = human_search_name_from_api_symbol(trade.instrument) if trade.instrument else trade.symbol

            trade_info = {
                "trade_id": trade.trade_id,
                "symbol": trade.symbol,
                "instrument": trade.instrument,
                "kite_search": kite_search,
                "side": side,
                "quantity": trade.quantity,
                "entry_price": trade.entry_price,
                "exit_price": trade.exit_price,
                "return_pct": trade.return_pct,
                "gross_pnl": trade.gross_pnl,
                "net_pnl": trade.net_pnl,
                "costs": {"total": trade.costs},
                "holding_duration_seconds": trade.holding_duration_seconds,
                "exit_reason": raw_reason,
            }

            self._telegram.alert_trade_closed(trade_info)
        except Exception as e:
            logger.warning(f"[PaperCapture] _alert_position_closed failed: {e}")

    def _get_trade_type(self, trade) -> str:
        if hasattr(trade, "trade_type") and trade.trade_type:
            return str(trade.trade_type)
        is_spread = "/" in (trade.instrument or "") or "SPREAD" in getattr(trade, "strategy", "").upper()
        if is_spread:
            inst_u = (trade.instrument or "").upper()
            strat_u = str(getattr(trade, "strategy", "")).upper()
            if "PE" in inst_u or "PUT" in strat_u:
                return "BULL_PUT_SPREAD"
            if "CE" in inst_u or "CALL" in strat_u:
                return "BEAR_CALL_SPREAD"
            return "BEAR_CALL_SPREAD" if getattr(trade.direction, "value", str(trade.direction)).upper() == "SHORT" else "BULL_PUT_SPREAD"
        opt = "CE" if (trade.instrument and trade.instrument.endswith("CE")) else ("PE" if (trade.instrument and trade.instrument.endswith("PE")) else None)
        if opt:
            return f"BUY_{opt}"
        return "BUY_CE" if getattr(trade.direction, "value", str(trade.direction)).upper() == "LONG" else "BUY_PE"

    def _get_signal_trade_type(self, refined_signal: dict, notif=None) -> str:
        if refined_signal and refined_signal.get("trade_type"):
            return str(refined_signal["trade_type"])
        spread_type = refined_signal.get("spread_type") if refined_signal else None
        if spread_type:
            return str(spread_type)
        action = str(refined_signal.get("action", "") if refined_signal else "").upper()
        if ("BEAR" in action and "SPREAD" in action) or action == "SELL_CALL_SPREAD":
            return "BEAR_CALL_SPREAD"
        if ("BULL" in action and "SPREAD" in action) or action == "SELL_PUT_SPREAD":
            return "BULL_PUT_SPREAD"
        if "SPREAD" in str(refined_signal.get("strategy", "") if refined_signal else "").upper() or (notif and "/" in (notif.instrument or "")):
            inst = ((notif.instrument if notif else "") or (refined_signal.get("instrument", "") if refined_signal else "")).upper()
            if "PE" in inst or "PUT" in action:
                return "BULL_PUT_SPREAD"
            if "CE" in inst or "CALL" in action:
                return "BEAR_CALL_SPREAD"
            if notif and getattr(notif.direction, "value", str(notif.direction)).upper() == "SHORT":
                return "BEAR_CALL_SPREAD"
            return "BULL_PUT_SPREAD"
        if action in ("BUY_CE", "BUY_PE"):
            return action
        opt_type = (refined_signal.get("option_type") if refined_signal else None) or (notif.option_type if notif else None)
        if opt_type:
            return f"BUY_{opt_type.upper()}"
        if notif and notif.instrument:
            if notif.instrument.endswith("CE"):
                return "BUY_CE"
            if notif.instrument.endswith("PE"):
                return "BUY_PE"
        if notif:
            return "BUY_CE" if getattr(notif.direction, "value", str(notif.direction)).upper() == "LONG" else "BUY_PE"
        return "BUY_CE"

    def _on_trade_closed(self, trade) -> None:
        """Single chokepoint invoked by the wrapped process_bar on every
        closed PaperTrade. Updates in-memory listeners and pushes telegram.
        """
        if trade.instrument:
            self._today_closed_instruments.add(trade.instrument)

        raw_reason = trade.exit_reason.value if hasattr(trade.exit_reason, "value") else str(trade.exit_reason)
        is_actual_loss = float(getattr(trade, "net_pnl", 0.0) or 0.0) < 0
        if str(raw_reason).lower() == "stop_loss" and is_actual_loss:
            trade_type = getattr(trade, "trade_type", None) or self._get_trade_type(trade)
            trade_tier = getattr(trade, "tier", None) or "C"
            trade_score = float(getattr(trade, "signal_score", 0.0) or 0.0)
            self._today_stopped_out_symbol_directions.add((trade.symbol, trade_type, trade_tier))
            score_key = (trade.symbol, trade_type)
            prev_score = self._today_stopped_out_scores.get(score_key)
            if prev_score is None or trade_score > prev_score:
                self._today_stopped_out_scores[score_key] = trade_score
            logger.info(
                f"[PaperCapture] Stop-out recorded for {trade.symbol} ({trade_type}, Tier {trade_tier}) with net loss Rs {trade.net_pnl:.2f} - locked out from re-entry today"
            )

        self._alert_position_closed(trade)
        if getattr(self, "post_exit_tracker", None):
            try:
                self.post_exit_tracker.register_closed_trade(trade)
            except Exception as pe_err:
                logger.debug(f"[PaperCapture] post_exit_tracker register failed: {pe_err}")
        for listener in self._on_close_listeners:
            try:
                listener(trade)
            except Exception as e:
                logger.debug(f"[PaperCapture] on_close listener failed: {e}")

    def add_close_listener(self, callback) -> None:
        """Register an additional callback invoked after every close."""
        self._on_close_listeners.append(callback)

    def _get_instrument_ltp(self, instrument: str) -> float:
        """Fetch live LTP for a single option contract or 2-leg credit spread ('SHORT/LONG')."""
        if not instrument:
            return 0.0
        if "/" in instrument:
            parts = instrument.split("/")
            if len(parts) == 2:
                try:
                    s_ltp = float(self._feed.get_ltp(parts[0].strip()) or 0.0)
                    l_ltp = float(self._feed.get_ltp(parts[1].strip()) or 0.0)
                    if s_ltp > 0 or l_ltp > 0:
                        return round(max(0.0, s_ltp - l_ltp), 2)
                except Exception:
                    pass
        try:
            return float(self._feed.get_ltp(instrument) or 0.0)
        except Exception:
            return 0.0

    def _subscribe_ws_token_for_instrument(self, tradingsymbol: str) -> None:
        """Best-effort WebSocket token subscription for newly opened paper option contracts."""
        try:
            if not tradingsymbol or not self._data_engine:
                return
            ao_opts = getattr(self._data_engine, "angelone_options", None)
            if not ao_opts or not hasattr(self._data_engine, "subscribe_option_tokens"):
                return
            token_cache = getattr(ao_opts, "_token_cache", {}) or {}
            legs = [p.strip() for p in tradingsymbol.split("/") if p.strip()] if "/" in tradingsymbol else [tradingsymbol]
            reqs = []
            for leg in legs:
                for u_key, contracts in token_cache.items():
                    base_u = str(u_key).split(":")[0]
                    seg = ao_opts._exchange_for(base_u) if hasattr(ao_opts, "_exchange_for") else "NFO"
                    matched = next((c for c in contracts if c.get("tradingsymbol") == leg and c.get("symboltoken")), None)
                    if matched:
                        reqs.append({
                            "exchange": seg,
                            "tradingsymbol": leg,
                            "symboltoken": str(matched["symboltoken"]),
                        })
                        break
            if reqs:
                self._data_engine.subscribe_option_tokens(reqs)
        except Exception as e:
            logger.debug(f"[PaperCapture] WS option subscribe failed for {tradingsymbol}: {e}")

    def poll_open_positions(self) -> None:
        """Fast periodic poll (e.g. every 15-30s) to evaluate SL/Target exits on live LTPs,
        advance real-time trailing stops, poll active post-exit attribution watches,
        and trigger 5-minute heartbeat status alerts."""
        if not self.enabled or not self._tracker:
            return
        for tid, pos in list(self._tracker.open_positions.items()):
            try:
                ltp = self._get_instrument_ltp(pos.instrument or "")

                if ltp > 0:
                    pos.current_price = ltp
                    if hasattr(self._tracker, "evaluate_ltp_exit"):
                        closed_trade = self._tracker.evaluate_ltp_exit(tid, ltp)
                        if closed_trade is not None:
                            if hasattr(self._engine, "record_closed_trade"):
                                self._engine.record_closed_trade(closed_trade)
                            self._on_trade_closed(closed_trade)
                            continue
                    if self._tracker.enable_trailing:
                        self._tracker._maybe_advance_trailing_stop(pos, ltp)

                self._tracker.check_heartbeat(pos, current_price=ltp if ltp > 0 else pos.entry_price)
            except Exception as e:
                logger.debug(f"[PaperCapture] poll_open_positions error for {tid}: {e}")

        # Actively refresh post-exit shadow watches so closed contracts do not stagnate in WATCHING
        pet = getattr(self, "post_exit_tracker", None)
        if pet and getattr(pet, "_watches", None):
            try:
                with pet._lock:
                    watch_instruments = list({w.instrument for w in pet._watches.values() if w.instrument})
                for inst in watch_instruments:
                    ltp = self._get_instrument_ltp(inst)
                    if ltp > 0:
                        pet.on_tick(inst, ltp)
            except Exception as pe_err:
                logger.debug(f"[PaperCapture] post_exit_tracker poll failed: {pe_err}")

    def finalize_post_exit_session(self) -> None:
        """Finalize active PostExitTracker watches with latest market quotes at EOD."""
        pet = getattr(self, "post_exit_tracker", None)
        if not pet:
            return
        try:
            eod_quotes = {}
            with pet._lock:
                insts = [w.instrument for w in pet._watches.values() if w.instrument]
            for inst in set(insts):
                px = self._get_instrument_ltp(inst)
                if px > 0:
                    eod_quotes[inst] = px
            pet.on_session_end(quotes=eod_quotes)
        except Exception as pe_err:
            logger.debug(f"[PaperCapture] finalize_post_exit_session failed: {pe_err}")

    def on_bar(self, symbol: str, bar: Any,
               is_session_end: bool = False, is_square_off: bool = False):
        """Feed a closed OHLC bar to the engine for exit evaluation.

        Args:
            symbol: display symbol ("NIFTY 50" etc).
            bar: dict or TradeSnapshot with {timestamp, open, high, low, close, volume?}.
            is_session_end: True if this is the last bar of the trading day.
            is_square_off: True if intraday square-off window (>= 15:15 IST)
                has been reached. Caller decides this (prometheus.main drives
                the clock and computes the trigger). Propagated unmodified to
                ``PaperTradeEngine.process_bar`` so the tracker's square-off
                exit branch (otherwise dead code) fires for intraday positions.

        Bug #8 (2026-07-22): previously ``on_bar`` accepted only
        ``is_session_end`` — the live caller at ``main.py:520`` always
        passed ``is_session_end=False`` and never passed
        ``is_square_off=True`` even when the 15:15 IST square-off fired
        (the live-loop branch at main.py:4619 only invokes
        ``_square_off_intraday_positions`` against the legacy broker,
        NOT the paper engine). Result: intraday paper positions never
        force-closed at 15:15, leaving them open across session boundary
        and accumulating phantom P&L. Fix: extend the signature to
        accept ``is_square_off`` and forward it through to the engine,
        so upstream callers (``_paper_capture_feed_bars``, the
        ``_square_off_intraday_positions`` path, etc.) can drive
        square-off semantics for paper_capture just like they do for
        legacy broker positions.
        """
        if not self.enabled:
            return
        try:
            if isinstance(bar, TradeSnapshot):
                snap = bar
            elif isinstance(bar, dict):
                ts = bar.get("timestamp")
                if isinstance(ts, str):
                    try:
                        ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    except Exception:
                        ts = pd.to_datetime(ts).to_pydatetime()
                elif hasattr(ts, "to_pydatetime"):
                    ts = ts.to_pydatetime()
                elif ts is None:
                    ts = datetime.now(IST)
                snap = TradeSnapshot(
                    timestamp=ts,
                    symbol=symbol,
                    instrument=bar.get("instrument", ""),
                    open=float(bar.get("open", 0.0)),
                    high=float(bar.get("high", 0.0)),
                    low=float(bar.get("low", 0.0)),
                    close=float(bar.get("close", 0.0)),
                    volume=float(bar.get("volume", 0.0) or 0.0),
                    bar_interval=str(bar.get("interval", "15minute")),
                )
            else:
                ts = getattr(bar, "timestamp", None)
                if isinstance(ts, str):
                    try:
                        ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    except Exception:
                        ts = pd.to_datetime(ts).to_pydatetime()
                elif hasattr(ts, "to_pydatetime"):
                    ts = ts.to_pydatetime()
                elif ts is None:
                    ts = datetime.now(IST)
                snap = TradeSnapshot(
                    timestamp=ts,
                    symbol=symbol,
                    instrument=getattr(bar, "instrument", ""),
                    open=float(getattr(bar, "open", 0.0) or 0.0),
                    high=float(getattr(bar, "high", 0.0) or 0.0),
                    low=float(getattr(bar, "low", 0.0) or 0.0),
                    close=float(getattr(bar, "close", 0.0) or 0.0),
                    volume=float(getattr(bar, "volume", 0.0) or 0.0),
                    bar_interval=str(getattr(bar, "interval", "15minute")),
                )
            self._engine.process_bar(
                snap,
                is_session_end=is_session_end,
                is_square_off=is_square_off,
            )
            if getattr(self, "post_exit_tracker", None):
                try:
                    self.post_exit_tracker.on_bar(snap)
                    self.post_exit_tracker.poll_micro_cache()
                    if is_session_end:
                        self.finalize_post_exit_session()
                except Exception:
                    pass
        except Exception as e:
            logger.error(f"[PaperCapture] on_bar error for {symbol}: {e}")

    # -----------------------------------------------------------------
    # Query surface (called from CLI / Telegram)
    # -----------------------------------------------------------------

    def stats(self) -> Optional[TradeStats]:
        if not self.enabled:
            return None
        return self._engine.stats()

    def open_positions_view(self):
        if not self.enabled:
            return []
        return [p.to_dict() for p in self._engine.tracker.open_positions.values()]

    def _load_and_rehydrate_open_positions(self) -> int:
        """Bug C.2 (2026-07-25 audit): rehydrate open paper positions from
        the SQLite ``paper_open_positions`` table into the in-memory
        ``PositionTracker.open_positions`` dict.

        Returns the count of rows successfully re-hydrated. Skips rows
        whose schema doesn't match the current ``Position`` dataclass
        (logged at WARNING).

        Re-hydrated positions re-enter the exit logic on the next bar
        with their saved ``stop_loss`` / ``target`` / ``max_bars``
        intact — but their trailing-stop progress (``breakeven_set``,
        ``high_water_mark``, ``trailing_floor``) is whichever value we
        persisted at OPEN time (since the tracker doesn't currently
        update those on every bar). Conservative: positions lose any
        in-flight trailing progress across the restart, but they DO get
        evaluated against SL/target/time-stop on the next bar — that's
        the intended paper-integrity guarantee (no silent ghost-loss).
        """
        if not self.enabled:
            return 0
        rows = self._recorder.load_open_positions()
        if not rows:
            return 0
        count = 0
        for r in rows:
            try:
                from prometheus.papertrade.types import ExitReason  # noqa: F401
                # Parse entry_time (ISO string) back to tz-aware datetime.
                # The recorder stores whatever ``Position.to_dict`` emits
                # (which is ``self.entry_time.isoformat()``). If the entry
                # was IST-aware, the isoformat string preserves the tz.
                entry_time_str = r.get("entry_time") or ""
                entry_time = datetime.fromisoformat(entry_time_str)
                # ``Position.to_dict`` strips the tz from datetimes that
                # were stored tz-naive (Python's isoformat omits tzinfo if
                # it's None). Re-localize to IST to match the live path
                # (consistent with the bug #1 fix at engine.py:215-216).
                if entry_time.tzinfo is None:
                    entry_time = IST.localize(entry_time)
                pos = Position(
                    trade_id=r["trade_id"],
                    symbol=r.get("symbol", ""),
                    instrument=r.get("instrument", ""),
                    underlying=r.get("underlying", ""),
                    direction=Direction(r.get("direction", "LONG")),
                    quantity=int(r.get("quantity") or 0),
                    entry_price=float(r.get("entry_price") or 0),
                    entry_time=entry_time,
                    stop_loss=float(r.get("stop_loss") or 0),
                    target=float(r.get("target") or 0),
                    max_bars=int(r.get("max_bars") or 0),
                    bars_held=int(r.get("bars_held") or 0),
                    max_bars_allowed=None,
                    breakeven_set=bool(int(r.get("breakeven_set") or 0)),
                    trailing_floor=float(r.get("trailing_floor") or 0),
                    high_water_mark=float(r.get("high_water_mark") or 0),
                    strategy=r.get("strategy", "") or "",
                    signal_score=float(r.get("signal_score") or 0),
                    signal_confidence=float(r.get("signal_confidence") or 0),
                    trade_mode=r.get("trade_mode", "intraday") or "intraday",
                    commitment_ratio=r.get("commitment_ratio"),
                    net_gex=r.get("net_gex"),
                    zgl=r.get("zgl"),
                    tier=r.get("tier", "") or "",
                    entry_spot=float(r.get("entry_spot") or 0.0),
                    atr=float(r.get("atr") or 0.0),
                    target_gain_pts=float(r.get("target_gain_pts") or 0.0),
                    initial_sl=float(r.get("initial_sl") or 0.0),
                    initial_risk_distance=float(r.get("initial_risk_distance") or 0.0),
                    half_risk_set=bool(int(r.get("half_risk_set") or 0)),
                )
                # Inject into the tracker's in-memory dict ONLY if not
                # already present (defensive — should never happen, but
                # the engine re-runs ``open_position`` for duplicate IDs
                # and we don't want that to mask a re-hydrated row).
                if pos.trade_id in self._engine.tracker.open_positions:
                    logger.warning(
                        f"[PaperCapture] rehydrate skip existing "
                        f"{pos.trade_id}"
                    )
                    continue
                self._engine.tracker.open_positions[pos.trade_id] = pos
                count += 1
                logger.info(
                    f"[PaperCapture] rehydrated {pos.trade_id} "
                    f"{pos.direction.value} {pos.instrument} @ "
                    f"Rs {pos.entry_price:.2f} from SQLite"
                )
            except Exception as e:
                logger.warning(
                    f"[PaperCapture] rehydrate skip invalid row "
                    f"{r.get('trade_id')}: {e}"
                )
        return count

    def recent_trades(self, n: int = 20):
        """Return the N most-recently closed paper trades as dicts (newest last).

        Uses ``TradeRecorder.load_previously_closed_trades`` which reads the
        SQLite store; falls back to ``[]`` if recorder/SQLite unavailable.
        """
        if not self.enabled:
            return []
        try:
            trades = self._recorder.load_previously_closed_trades() or []
            tail = trades[-n:] if n > 0 else trades
            return [t.to_dict() for t in tail]
        except Exception as e:
            logger.debug(f"[PaperCapture] recent_trades failed: {e}")
            return []

    def close(self):
        """Flush state on shutdown lifecycle."""
        try:
            # Force the recorder to write any pending stats snapshot.
            snap = self.stats()
            if snap is not None:
                self._recorder.record_stats_snapshot(snap)
        except Exception:
            pass


# ---------------------------------------------------------------------
# Module-level convenience helpers (used by main.py)
# ---------------------------------------------------------------------

def is_paper_capture_enabled(settings: Optional[dict] = None) -> bool:
    """Decide, from current settings, whether to instantiate LivePaperCapture.

    Rule (per user requirement): paper-capture must run in paper mode only,
    opt-in via ``settings.paper_capture.enabled``. The production Kite path
    (mode != "paper") never constructs this object.
    """
    if not settings:
        return False
    if str(settings.get("system", {}).get("mode", "")).lower() != "paper":
        return False
    return bool((settings.get("paper_capture", {}) or {}).get("enabled", False))


def get_paper_capture(settings: Optional[dict] = None, ltp_source: Any = None, telegram: Any = None, data_engine: Any = None):
    """Factory called from main.py once at startup.

    Returns a LivePaperCapture if enabled, else None.

    Args:
        settings: full config dict (must include system.* and paper_capture.*).
        ltp_source: object exposing ``get_ltp(instrument) -> float`` for
            fill simulation (live broker, AngelOne fetcher, or test feed).
        telegram: optional telegram bot instance (Object exposing
            ``send_message``, ``alert_order_placed``, ``alert_target_hit``,
            ``alert_stop_loss_hit``, ``alert_trade_closed``). If None,
            telegram alerts are silently skipped.
        data_engine: optional DataEngine instance with AngelOneOptionChain for real option quotes.
    """
    if not is_paper_capture_enabled(settings):
        return None
    return LivePaperCapture(
        CaptureConfig.from_settings(settings),
        ltp_source,
        telegram=telegram,
        data_engine=data_engine,
    )
