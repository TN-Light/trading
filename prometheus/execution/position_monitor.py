# ============================================================================
# PROMETHEUS — Execution: Live Position Monitor
# ============================================================================
"""
Background thread that polls option LTP and manages the 5-stage trailing
stop for all open positions.  Direct port of the backtest engine's trailing
logic (engine.py lines 939-989) to live/paper trading.

5-stage trailing stop:
  Stage 0 — Breakeven trap:  at 0.4R  → SL to entry + 0.10R
  Stage 1 — Lock 20%:        at 1.0R  → SL to entry + 0.20R
  Stage 2 — Lock 50%:        at 2.0R  → SL to entry + 0.50R
  Stage 3 — Lock 70% runner: at 3.0R  → SL to entry + 0.70R, init HWM
  Stage 4 — Dynamic trail:   ratchet 30% below HWM, floor at 0.70R
"""

import threading
import time
from typing import Dict, Optional, Callable, List
from datetime import datetime
from dataclasses import dataclass, field, asdict

from prometheus.utils.logger import logger
from prometheus.utils.indian_market import is_market_open, is_trading_day
from prometheus.execution.broker import OrderStatus


@dataclass
class TrailingState:
    """
    Mirrors the backtest engine's per-position trailing stop state.
    Persisted to SQLite for crash recovery.
    """
    position_id: str
    tradingsymbol: str
    symbol: str
    entry_premium: float
    initial_sl: float
    current_sl: float
    target: float
    direction: str           # "bullish" or "bearish"
    strategy: str = ""
    entry_time: str = ""
    sl_order_id: str = ""
    entry_orders_json: str = ""

    # 5-stage flags (exactly match backtest engine.py:939-989)
    breakeven_set: bool = False
    half_risk_set: bool = False
    trailing_stage0_5: bool = False     # Stage 0.5 (+0.35R profit lock at >=0.65R)
    trailing_activated: bool = False    # Stage 1
    trailing_stage2: bool = False       # Stage 2
    trailing_stage3: bool = False       # Stage 3
    premium_hwm: float = 0.0           # High-water mark for Stage 4

    # Time stop
    entry_bar_count: int = 0
    max_bars: int = 7

    # Config
    breakeven_ratio: float = 0.4
    risk_distance: float = 0.0

    # Intraday support
    bar_interval: str = "day"        # "day", "15minute", "5minute"
    trade_mode: str = "swing"        # "swing" or "intraday"

    # Adverse indicator exit
    adverse_exit_enabled: bool = True
    _last_adverse_check: float = 0.0  # timestamp of last check

    # 3-phase premium floor tracking (1=immunity, 2=buffered, 3=full)
    _current_phase: int = 1

    # Credit Spread support (Theta decay & inverted trailing)
    strategy_type: str = ""
    target_decay_price: float = 0.0
    breakeven_decay_price: float = 0.0
    hard_sl_price: float = 0.0
    low_vix_mode: bool = False
    entry_spot: float = 0.0
    atr: float = 0.0
    tier: str = "B"
    quantity: int = 0
    token: str = ""
    last_ltp: float = 0.0
    _last_heartbeat_milestone: int = 0
    _last_heartbeat_ts: float = 0.0

    @property
    def is_bullish(self) -> bool:
        """Return True if this trade is a bullish market bet, False if bearish."""
        d = str(getattr(self, "direction", "") or "").lower().strip()
        if d in ("bullish", "long", "buy", "buy_ce"):
            return True
        if d in ("bearish", "short", "sell", "buy_pe"):
            return False
        ts = str(getattr(self, "tradingsymbol", "") or "").upper().strip()
        if "/" not in ts:
            if ts.endswith("CE"):
                return True
            if ts.endswith("PE"):
                return False
        strat = str(getattr(self, "strategy", "") or "").lower()
        if "bull" in d or "bull" in strat:
            return True
        if "bear" in d or "bear" in strat:
            return False
        return False

    def __post_init__(self):
        is_credit = (
            getattr(self, "strategy_type", "") == "credit_spread"
            or "credit_spread" in getattr(self, "strategy", "").lower()
            or "spread" in getattr(self, "strategy", "").lower()
        )
        if self.entry_premium > 0:
            if is_credit:
                if self.risk_distance <= 0:
                    self.risk_distance = (
                        abs(self.initial_sl - self.entry_premium)
                        if self.initial_sl > 0
                        else self.entry_premium * 0.5
                    )
            else:
                if self.risk_distance <= 0:
                    self.risk_distance = (
                        self.entry_premium - self.initial_sl
                        if self.initial_sl > 0
                        else self.entry_premium * 0.3
                    )
        if self.risk_distance <= 0:
            self.risk_distance = max(1.0, abs(self.entry_premium - self.initial_sl) if self.initial_sl > 0 else 1.0)

    def current_stage(self) -> str:
        """Human-readable current trailing stage."""
        is_credit = (
            getattr(self, "strategy_type", "") == "credit_spread"
            or "credit_spread" in getattr(self, "strategy", "").lower()
            or "spread" in getattr(self, "strategy", "").lower()
        )
        if is_credit:
            if self.trailing_stage2:
                return "SPREAD LOCK 50%"
            elif self.breakeven_set:
                return "SPREAD BREAKEVEN"
            return "INITIAL"
        if self.trailing_stage3:
            return "RUNNER (75%+)"
        elif self.trailing_stage2:
            return "LOCK 65%"
        elif self.trailing_activated:
            return "LOCK 50%"
        elif getattr(self, "trailing_stage0_5", False):
            return "LOCK 35%"
        elif self.breakeven_set:
            return "BREAKEVEN"
        return "INITIAL"

    def to_dict(self) -> dict:
        return asdict(self)


class PositionMonitor:
    """
    Background daemon thread that manages live position trailing stops.

    For each open position:
    1. Polls LTP via broker.get_ltp() every poll_interval seconds
    2. Runs the 5-stage trailing stop (ported from backtest engine)
    3. Modifies broker SL order when trailing advances
    4. Detects SL breach / target hit as safety net
    5. Increments time-stop bar count once per trading day
    6. Persists state via callbacks for crash recovery
    """

    def __init__(
        self,
        broker,
        poll_interval: int = 15,
        on_exit: Optional[Callable] = None,
        on_trailing_update: Optional[Callable] = None,
        on_state_changed: Optional[Callable] = None,
        data_engine=None,
        on_heartbeat: Optional[Callable] = None,
    ):
        self.broker = broker
        self.poll_interval = poll_interval
        self._data_engine = data_engine
        self._positions: Dict[str, TrailingState] = {}
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Callbacks wired by main.py
        self._on_exit = on_exit
        self._on_trailing_update = on_trailing_update
        self._on_state_changed = on_state_changed
        self._on_heartbeat = on_heartbeat

        self._last_bar_increment_date = ""

        # LTP failure tracking per position
        self._ltp_fail_counts: Dict[str, int] = {}
        self._ltp_alert_sent: Dict[str, bool] = {}
        self._heartbeat_milestones: Dict[str, int] = {}
        self._last_successful_ltp_time: Dict[str, float] = {}

        # 8-Pillar Microstructure Trade Health Engine
        self.health_engine = None
        try:
            from prometheus.execution.position_health import PositionHealthEngine
            self.health_engine = PositionHealthEngine(data_engine=self._data_engine)
        except Exception as e:
            logger.debug(f"PositionMonitor: failed to initialize PositionHealthEngine: {e}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_position(self, state: TrailingState):
        """Register a new position for monitoring."""
        with self._lock:
            self._positions[state.position_id] = state
        if self._on_state_changed:
            self._on_state_changed(state)
        logger.info(
            f"PositionMonitor: tracking {state.position_id} "
            f"({state.tradingsymbol}) entry={state.entry_premium:.2f} "
            f"SL={state.current_sl:.2f} target={state.target:.2f}"
        )

    def remove_position(self, position_id: str):
        """Stop monitoring a position (after close)."""
        with self._lock:
            self._positions.pop(position_id, None)
        self._ltp_fail_counts.pop(position_id, None)
        self._ltp_alert_sent.pop(position_id, None)
        self._heartbeat_milestones.pop(position_id, None)
        self._last_successful_ltp_time.pop(position_id, None)

    def restore_positions(self, states: List[TrailingState]):
        """Restore positions from SQLite persistence (crash recovery)."""
        with self._lock:
            for state in states:
                self._positions[state.position_id] = state
        if states:
            logger.info(
                f"PositionMonitor: restored {len(states)} position(s) from last session"
            )

    @property
    def active_count(self) -> int:
        return len(self._positions)

    @property
    def positions(self) -> Dict[str, TrailingState]:
        return self._positions

    def get_positions(self) -> Dict[str, TrailingState]:
        with self._lock:
            return self._positions.copy()

    def start(self):
        """Start the monitoring daemon thread."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True,
            name="position-monitor",
        )
        self._thread.start()
        logger.info(f"PositionMonitor started (poll every {self.poll_interval}s)")

    def stop(self):
        """Stop the monitoring thread."""
        self._running = False

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _monitor_loop(self):
        while self._running:
            try:
                # Skip polling on non-trading days to save API quota
                if not is_trading_day(datetime.now().date()):
                    time.sleep(60)
                    continue

                with self._lock:
                    positions = list(self._positions.items())

                if not positions:
                    time.sleep(self.poll_interval)
                    continue

                # Time stop: increment bar count once per trading day at 3:30 PM
                self._check_daily_bar_increment()
                # Intraday: increment bar count every N minutes
                self._check_intraday_bar_increment()

                for pid, state in positions:
                    try:
                        sym_check = f"{state.tradingsymbol or ''} {state.symbol or ''}".upper()
                        pos_exchange = "BFO" if ("SENSEX" in sym_check or "BSX" in sym_check or "BANKEX" in sym_check) else "NFO"
                        ltp = self.broker.get_ltp(
                            state.tradingsymbol, exchange=pos_exchange
                        )
                        if ltp <= 0:
                            # Non-Blocking Fallback: Check SharedPriceMicroCache before skipping tick
                            cached_price = 0.0
                            try:
                                from prometheus.data.price_micro_cache import get_shared_micro_cache
                                cache = get_shared_micro_cache()
                                c_entry = cache.get(state.tradingsymbol) or cache.get_by_symbol(state.tradingsymbol)
                                if c_entry and c_entry.price > 0 and c_entry.age() < 5.0:
                                    cached_price = float(c_entry.price)
                            except Exception:
                                pass

                            if cached_price > 0:
                                # Safe fallback: evaluate tick with authenticated cached quote
                                ltp = cached_price
                            else:
                                # Track consecutive LTP failures per position
                                self._ltp_fail_counts[pid] = self._ltp_fail_counts.get(pid, 0) + 1
                                now = time.monotonic()
                                last_ok = self._last_successful_ltp_time.get(pid, 0.0)
                                age = (now - last_ok) if last_ok > 0.0 else float(self._ltp_fail_counts[pid] * self.poll_interval)
                                last_price = getattr(state, "last_ltp", 0.0) or getattr(state, "premium_hwm", 0.0) or getattr(state, "entry_premium", 0.0)
                                token = getattr(state, "token", "") or ""
                                if not token:
                                    try:
                                        from prometheus.data.price_micro_cache import get_shared_micro_cache
                                        token = get_shared_micro_cache()._by_symbol.get(state.tradingsymbol, "")
                                    except Exception:
                                        pass
                                try:
                                    from prometheus.data.price_micro_cache import FallbackPolicy
                                    FallbackPolicy.handle_option_stale(
                                        symbol=state.tradingsymbol or state.symbol or str(pid),
                                        token=token,
                                        last_known_price=float(last_price),
                                        age_seconds=float(age),
                                    )
                                except Exception:
                                    pass

                                if self._ltp_fail_counts[pid] >= 20 and not self._ltp_alert_sent.get(pid, False):
                                    logger.warning(
                                        f"PositionMonitor: LTP unavailable for {pid} "
                                        f"({self._ltp_fail_counts[pid]} consecutive failures) — "
                                        f"trailing stops NOT updating"
                                    )
                                    self._ltp_alert_sent[pid] = True
                                continue
                        # Reset failure counter on success
                        self._ltp_fail_counts[pid] = 0
                        self._last_successful_ltp_time[pid] = time.monotonic()
                        state.last_ltp = float(ltp)
                        self._ltp_alert_sent.pop(pid, None)
                        self._process_tick(state, ltp)
                    except Exception as e:
                        import traceback
                        logger.error(f"PositionMonitor tick error {pid}: {e}\n{traceback.format_exc()}")

                time.sleep(self.poll_interval)

            except Exception as e:
                logger.error(f"PositionMonitor loop error: {e}")
                time.sleep(self.poll_interval)

    # ------------------------------------------------------------------
    # Core trailing stop logic — direct port of engine.py:939-989
    # ------------------------------------------------------------------

    def _process_tick(self, state: TrailingState, current_price: float):
        """
        Run the 5-stage trailing stop on a single position.
        Uses real LTP (current_price) instead of backtest's modeled premium.
        """
        if current_price <= 0.0:
            try:
                from prometheus.data.price_micro_cache import FallbackPolicy
                last_price = getattr(state, "last_ltp", 0.0) or getattr(state, "premium_hwm", 0.0) or getattr(state, "entry_premium", 0.0)
                token = getattr(state, "token", "") or ""
                if not token:
                    try:
                        from prometheus.data.price_micro_cache import get_shared_micro_cache
                        token = get_shared_micro_cache()._by_symbol.get(state.tradingsymbol, "")
                    except Exception:
                        pass
                FallbackPolicy.handle_option_stale(
                    symbol=state.tradingsymbol or state.symbol,
                    token=token,
                    last_known_price=float(last_price),
                    age_seconds=5.0,
                )
            except Exception:
                pass
            return

        entry = state.entry_premium
        old_sl = state.current_sl
        stage_changed = False

        # ── CREDIT SPREAD DECAY & STOP LOSS MONITORING ──
        is_credit = (
            getattr(state, "strategy_type", "") == "credit_spread"
            or "credit_spread" in getattr(state, "strategy", "").lower()
            or "spread" in getattr(state, "strategy", "").lower()
        )
        if is_credit:
            net_credit = state.entry_premium
            target_decay = getattr(state, "target_decay_price", 0.0) or (state.target if 0 < state.target < net_credit else net_credit * 0.30)
            hard_sl = getattr(state, "hard_sl_price", 0.0) or (state.initial_sl if state.initial_sl > net_credit else net_credit * 1.50)

            # 1. Hard Stop Loss: spread jumped above initial credit or hard SL
            effective_sl = state.current_sl if state.current_sl > 0 else hard_sl
            if current_price >= effective_sl and not state.breakeven_set:
                logger.warning(
                    f"[MONITOR] Credit Spread Hard SL: {state.position_id} "
                    f"Spread LTP={current_price:.2f} >= Hard SL={effective_sl:.2f} (Credit={net_credit:.2f})"
                )
                if self._on_exit:
                    self._on_exit(state.position_id, current_price, "stop_loss_credit_spread")
                return

            # 2. Target Decay: 70% of credit decayed (e.g. spread dropped to 30% of entry)
            if current_price <= target_decay and target_decay > 0:
                logger.info(
                    f"[MONITOR] Credit Spread Target Hit (Decay Target): {state.position_id} "
                    f"Spread LTP={current_price:.2f} <= Target={target_decay:.2f} (Credit={net_credit:.2f})"
                )
                if self._on_exit:
                    self._on_exit(state.position_id, current_price, "target_decay_credit_spread")
                return

            # Multi-leg spreads execute 2 legs, paying double brokerage and statutory fees
            sym_root = (getattr(state, "symbol", "") or "").upper()
            qty = int(getattr(state, "quantity", 0) or 0)
            is_fin = ("FIN" in sym_root) or ("FINNIFTY" in sym_root)
            if "SENSEX" in sym_root or "BSX" in sym_root:
                cost_buffer_pts = 8.50 if (qty <= 20 or qty in (10, 1)) else 6.50
            elif "BANK" in sym_root:
                cost_buffer_pts = 8.50 if (qty <= 30 or qty in (15, 1)) else 5.50
            elif is_fin:
                cost_buffer_pts = 4.20 if (qty <= 65 or qty in (40, 1)) else 3.20
            else:
                cost_buffer_pts = 2.80 if (qty <= 75 or qty in (25, 1)) else 2.20

            decay_pts = net_credit - current_price
            decay_pct = decay_pts / max(net_credit, 1e-4)

            # 3. Stage 2 Profit Lock: >= 45% credit decayed -> ratchet SL down to 50% of credit (locks 50% profit!)
            if decay_pct >= 0.45 and not state.trailing_stage2:
                new_sl = round(net_credit * 0.50, 2)
                if new_sl < state.current_sl or state.current_sl <= 0.0 or not state.breakeven_set:
                    old_sl = state.current_sl
                    state.current_sl = new_sl
                    state.breakeven_set = True
                    state.trailing_stage2 = True
                    logger.info(
                        f"[TRAIL] Credit Spread Lock 50% Profit: {state.position_id} "
                        f"SL {old_sl:.2f} -> {new_sl:.2f} (Spread LTP={current_price:.2f}, Decay={decay_pct*100:.1f}%)"
                    )
                    self._modify_broker_sl(state)
                    if self._on_trailing_update:
                        try:
                            self._on_trailing_update(state, old_sl, current_price)
                        except TypeError:
                            self._on_trailing_update(state, old_sl)
                    if self._on_state_changed:
                        self._on_state_changed(state)

            # 4. Stage 1 Breakeven Lock: >= 30% credit decayed -> ratchet SL down to Entry - Cost Buffer
            elif decay_pct >= 0.30 and not state.breakeven_set:
                be_sl = round(net_credit - cost_buffer_pts, 2)
                new_sl = round(min(be_sl, net_credit * 0.85), 2)
                new_sl = max(0.05, new_sl)
                if new_sl < state.current_sl or state.current_sl <= 0.0:
                    old_sl = state.current_sl
                    state.current_sl = new_sl
                    state.breakeven_set = True
                    logger.info(
                        f"[TRAIL] Credit Spread Breakeven Lock: {state.position_id} "
                        f"SL {old_sl:.2f} -> {new_sl:.2f} (Spread LTP={current_price:.2f}, Decay={decay_pct*100:.1f}%)"
                    )
                    self._modify_broker_sl(state)
                    if self._on_trailing_update:
                        try:
                            self._on_trailing_update(state, old_sl, current_price)
                        except TypeError:
                            self._on_trailing_update(state, old_sl)
                    if self._on_state_changed:
                        self._on_state_changed(state)

            # 5. If current price crosses above ratcheted SL
            if state.breakeven_set and current_price >= state.current_sl:
                logger.info(
                    f"[MONITOR] Credit Spread Ratcheted SL Hit: {state.position_id} "
                    f"Spread LTP={current_price:.2f} >= SL={state.current_sl:.2f}"
                )
                if self._on_exit:
                    self._on_exit(state.position_id, current_price, "breakeven_exit_credit_spread")
                return

            self._evaluate_heartbeat(state, current_price)
            return

        rd = state.risk_distance
        if rd <= 0:
            return

        # ── 3-Phase Premium Floor (ported from engine.py L1422-1444) ──
        # Prevents premature exits from IV crush, spread widening, and
        # stop-loss hunts in the first few bars after entry.
        #   Phase 1 (≤3 bars): Total immunity — ignore premium noise
        #   Phase 2 (4-5 bars): Moderate buffer — SL at 80% of original
        #   Phase 3 (>5 bars): Full enforcement — trust options pricing
        #
        # Bug #3 (2026-07-22): The original implementation only consulted
        # `state.current_sl` (the ratcheted trailing-stop SL) in the
        # Phase 3 `else` branch. In Phase 1/2 it only checked the
        # catastrophic floor (entry×0.2) and `initial_sl×0.8`. As the
        # trailing-stop ratchet quickly advanced `state.current_sl` above
        # entry (Stage 0 BREAKEVEN → Stage 4 RUNNER) within minutes, any
        # subsequent drop below the ratcheted SL was SILENTLY IGNORED for
        # the ~5 bars of Phase 1+2 immunity — observed today as a 60+
        # minute uncovered breach on POS-20260722-0001 (57000PE).
        #
        # A compounding bug at line 296 (now fixed below) pushed the
        # broker SL order DOWN to `initial_sl×0.8` (often below entry)
        # on the Phase 1→2 transition, even when `state.current_sl` had
        # already ratcheted well above entry — disarming the broker-side
        # stop too.
        #
        # Fix: insert a UNIVERSAL SL check that ALWAYS honors the
        # ratcheted `state.current_sl` regardless of phase. Phase gating
        # now only adds catastrophic-floor protection on top, never
        # relaxes the ratcheted SL.
        # ── Strict Stop Loss Enforcement (Immediate execution, zero lag, no immunity) ──
        # Mimics live broker SL order execution: the microsecond price touches or breaches
        # SL, exit immediately. No holding through SL hits.
        bars_held = state.entry_bar_count
        effective_sl = state.current_sl if state.current_sl > 0 else state.initial_sl
        if effective_sl > 0 and current_price <= effective_sl:
            if state.current_sl > state.initial_sl:
                phase_label = (
                    "phase1_sl_breach" if bars_held <= 3
                    else "phase2_sl_breach" if bars_held <= 5
                    else "stop_loss_premium_phase3"
                )
            else:
                phase_label = "stop_loss_hit"
            logger.warning(
                f"[MONITOR] SL breach ({phase_label}): {state.position_id} "
                f"LTP={current_price:.2f} <= SL={effective_sl:.2f} "
                f"(initial_sl={state.initial_sl:.2f}, current_sl={state.current_sl:.2f}, bars_held={bars_held})"
            )
            # Do not modify broker SL trigger order right before calling _on_exit to avoid
            # double-exit / naked short race condition. OrderManager will verify and cancel pending orders.
            if self._on_exit:
                self._on_exit(state.position_id, current_price, phase_label)
            return

        # ── Target hit ──
        # Premium rising above target = profit, regardless of direction.
        if state.target > 0 and current_price >= state.target:
            logger.info(f"[MONITOR] Target hit: {state.position_id} LTP={current_price:.2f}")
            if self._on_exit:
                self._on_exit(state.position_id, current_price, "target")
            return

        # ── 8-Pillar Microstructure Trade Health Evaluation (Real Threat & Real Favor) ──
        try:
            from prometheus.config import get
            health_enabled = get("intraday.trade_health.enabled", True)
            if health_enabled and self.health_engine and state.trade_mode == "intraday" and getattr(state, "strategy_type", "") != "credit_spread":
                report = self.health_engine.evaluate_position_health(state, current_price)

                # 1. Real Threat: Pre-SL Structural Bailout (Saves 50-70% of risk before hard SL)
                if report.is_defensive_bailout_recommended():
                    saved_pts = max(0.0, effective_sl - current_price) if effective_sl > 0 else 0.0
                    reason = "real_threat_structural_invalidation"
                    state._adverse_reason = f"Health Score {report.health_score:+.0f}: {', '.join(report.threat_reasons[:2])}"
                    logger.warning(
                        f"[MONITOR] Real Threat Bailout: {state.position_id} Health={report.health_score:+.0f} "
                        f"Threats={report.threat_reasons} — exiting early at LTP={current_price:.2f} "
                        f"(saved ~{saved_pts:.1f} pts risk before hard SL {effective_sl:.2f})"
                    )
                    if self._on_exit:
                        self._on_exit(state.position_id, current_price, reason)
                    return

                # 2. Real Favor: Dynamic Runner Target Expansion (Convexity & Gamma Squeeze Unlock)
                elif report.is_target_expansion_recommended() and not getattr(state, "_target_expanded", False):
                    old_tgt = state.target
                    expansion_pts = report.suggested_target_expansion
                    state.target = round(state.target + expansion_pts, 2)
                    state._target_expanded = True
                    logger.info(
                        f"[MONITOR] Real Favor Acceleration: {state.position_id} Health={report.health_score:+.0f} "
                        f"Favors={report.favor_reasons} — expanding target from {old_tgt:.2f} -> {state.target:.2f} "
                        f"(+{expansion_pts:.1f} pts runner expansion)"
                    )
                    if self._on_trailing_update:
                        try:
                            self._on_trailing_update(state, old_sl, current_price)
                        except TypeError:
                            self._on_trailing_update(state, old_sl)
        except Exception as e:
            logger.debug(f"Position health check error for {state.position_id}: {e}")

        # ── Adverse indicator exit ──
        try:
            from prometheus.config import get
            if get("intraday.adverse_exit.enabled", False) and state.trade_mode == "intraday":
                if self._check_adverse_indicator(state, current_price):
                    if self._on_exit:
                        self._on_exit(state.position_id, current_price, "adverse_reversal")
                    return
        except Exception as e:
            logger.debug(f"Adverse exit check error: {e}")

        # ── Time stop ──
        if state.max_bars > 0 and state.entry_bar_count >= state.max_bars:
            logger.info(
                f"[MONITOR] Time stop: {state.position_id} "
                f"after {state.entry_bar_count} bars"
            )
            if self._on_exit:
                self._on_exit(state.position_id, current_price, "time_stop")
            return

        # ── 45-Minute (3-Bar) Trend-Aware Inactivity Kill-Switch ──
        # Liquidates stagnant option buying positions where underlying momentum has stalled (< 0.5*ATR)
        # after 3 bars (45 min).
        # Intelligent Trend-Aware Guard: If the underlying trend remains intact (consolidation flag),
        # position hold is extended up to 6 bars (90 min) to let runners develop, while adverse reversals
        # are killed immediately at 3 bars to eliminate theta decay.
        is_credit = (
            getattr(state, "is_credit", False)
            or getattr(state, "is_spread", False)
            or getattr(state, "strategy_type", "") == "credit_spread"
            or "credit_spread" in getattr(state, "strategy", "").lower()
            or "spread" in getattr(state, "strategy", "").lower()
            or "/" in getattr(state, "instrument", "")
        )
        if not is_credit and state.trade_mode == "intraday" and state.entry_bar_count >= 3 and not state.breakeven_set:
            is_stagnant = False
            stagnation_detail = ""
            spot_checked = False

            # 1. Evaluate underlying spot progress against ATR and Trend Health
            if self._data_engine and getattr(state, "entry_spot", 0.0) > 0:
                try:
                    data = self._data_engine.fetch_historical(
                        state.symbol, days=3, interval=getattr(state, "bar_interval", "15minute")
                    )
                    if data is not None and len(data) >= 14:
                        spot_checked = True
                        curr_spot = float(data.iloc[-1]["close"])
                        from prometheus.signals.technical import calculate_atr
                        atr_s = calculate_atr(data, period=14)
                        current_atr = float(atr_s.iloc[-1]) if not atr_s.empty else getattr(state, "atr", 0.0)

                        if current_atr > 0:
                            trade_is_bullish = state.is_bullish
                            spot_disp = (curr_spot - state.entry_spot) if trade_is_bullish else (state.entry_spot - curr_spot)
                            min_progress = 0.5 * current_atr
                            if spot_disp < min_progress and current_price < entry * 1.05:
                                # Severe Premium Theta Bleed Guard:
                                premium_decay_pct = (entry - current_price) / max(entry, 1e-4) if entry > 0 else 0.0
                                if premium_decay_pct >= 0.28:
                                    logger.warning(
                                        f"[MONITOR] Inactivity Kill-Switch triggered for {state.position_id}: "
                                        f"Premium decayed {premium_decay_pct*100:.1f}% >= 28% during consolidation "
                                        f"(LTP {current_price:.2f} vs Entry {entry:.2f}). Bypassing consolidation hold."
                                    )
                                    if self._on_exit:
                                        self._on_exit(state.position_id, current_price, "inactivity_kill_switch")
                                    return

                                trend_intact = False
                                health_report = None
                                try:
                                    from prometheus.signals.technical import calculate_ema, calculate_supertrend
                                    ema9 = float(calculate_ema(data["close"], period=9).iloc[-1])
                                    ema21 = float(calculate_ema(data["close"], period=21).iloc[-1])
                                    st_df = calculate_supertrend(data, period=10, multiplier=3.0)
                                    st_dir = int(st_df["supertrend_direction"].iloc[-1]) if len(st_df) > 0 else 0

                                    sym_upper = (state.symbol or "").upper()
                                    default_buf = 35.0 if "SENSEX" in sym_upper else (18.0 if "BANK" in sym_upper else 8.0)
                                    noise_buf = max(default_buf, 0.35 * current_atr) if current_atr > 0 else default_buf
                                    if trade_is_bullish:
                                        trend_intact = (curr_spot >= (state.entry_spot - noise_buf)) and (ema9 >= ema21) and (st_dir == 1)
                                    else:
                                        trend_intact = (curr_spot <= (state.entry_spot + noise_buf)) and (ema9 <= ema21) and (st_dir == -1)
                                except Exception as te:
                                    logger.debug(f"Trend health check error: {te}")
                                    sym_upper = (state.symbol or "").upper()
                                    default_buf = 35.0 if "SENSEX" in sym_upper else (18.0 if "BANK" in sym_upper else 8.0)
                                    noise_buf = max(default_buf, 0.35 * current_atr) if current_atr > 0 else default_buf
                                    trend_intact = (curr_spot >= (state.entry_spot - noise_buf)) if trade_is_bullish else (curr_spot <= (state.entry_spot + noise_buf))

                                # Check Health Engine as an active arbiter
                                health_is_ok = False
                                if self.health_engine and getattr(state, "strategy_type", "") != "credit_spread":
                                    try:
                                        health_report = self.health_engine.evaluate_position_health(state, current_price)
                                        if health_report:
                                            if health_report.real_threat or health_report.health_score <= -15.0:
                                                logger.info(
                                                    f"[MONITOR] Health veto: technical trend intact, but health is critical "
                                                    f"({health_report.health_score:+.0f}, threats={health_report.threat_reasons}). Killing."
                                                )
                                                trend_intact = False
                                            elif trend_intact and health_report.health_score >= -5.0 and not health_report.real_threat:
                                                health_is_ok = True
                                    except Exception as he_err:
                                        logger.debug(f"Health engine check in inactivity kill-switch: {he_err}")

                                max_stagnation_bars = 6  # 90m max hold for intact trends
                                if trend_intact and state.entry_bar_count < max_stagnation_bars:
                                    is_stagnant = False
                                    health_str = f" Health={health_report.health_score:+.0f}" if health_report else ""
                                    logger.info(
                                        f"[MONITOR] Inactivity Kill-Switch deferred for {state.position_id}: "
                                        f"underlying trend is INTACT{health_str} (dir={state.direction}, spot={curr_spot:.2f}, "
                                        f"entry_spot={state.entry_spot:.2f}). Holding in trend consolidation flag "
                                        f"(bar {state.entry_bar_count}/{max_stagnation_bars})."
                                    )
                                else:
                                    is_stagnant = True
                                    if trend_intact and state.entry_bar_count >= max_stagnation_bars:
                                        stagnation_detail = (
                                            f"reached max trend extension ({state.entry_bar_count} bars / 90m) without 0.5*ATR advance; "
                                            f"liquidating to stop theta decay"
                                        )
                                    else:
                                        stagnation_detail = (
                                            f"underlying moved {spot_disp:+.1f} pts < 0.5*ATR ({min_progress:.1f} pts) "
                                            f"and trend is not intact (premium LTP={current_price:.2f})"
                                        )
                except Exception as e:
                    logger.debug(f"Error checking ATR progress in inactivity kill-switch for {state.position_id}: {e}")

            # 2. Fallback: option premium stagnation (< +3% gain after 3 bars / 45 min) when spot check wasn't performed
            if not is_stagnant and not spot_checked and current_price < entry * 1.03:
                premium_decay_pct = (entry - current_price) / max(entry, 1e-4) if entry > 0 else 0.0
                if premium_decay_pct >= 0.28:
                    logger.warning(
                        f"[MONITOR] Inactivity Kill-Switch triggered for {state.position_id}: "
                        f"Premium decayed {premium_decay_pct*100:.1f}% >= 28% during fallback stagnation "
                        f"(LTP {current_price:.2f} vs Entry {entry:.2f})."
                    )
                    if self._on_exit:
                        self._on_exit(state.position_id, current_price, "inactivity_kill_switch")
                    return
                health_report = None
                if self.health_engine and getattr(state, "strategy_type", "") != "credit_spread":
                    try:
                        health_report = self.health_engine.evaluate_position_health(state, current_price)
                    except Exception as he_err:
                        logger.debug(f"Health engine check in fallback inactivity: {he_err}")
                if health_report and health_report.health_score >= -5.0 and not health_report.real_threat and state.entry_bar_count < 6:
                    is_stagnant = False
                    logger.info(
                        f"[MONITOR] Inactivity Kill-Switch deferred for {state.position_id}: "
                        f"Health={health_report.health_score:+.0f} (Neutral/Healthy). Holding in consolidation flag "
                        f"(bar {state.entry_bar_count}/6)."
                    )
                else:
                    is_stagnant = True
                    stagnation_detail = f"premium LTP={current_price:.2f} <= Entry*1.03={entry*1.03:.2f}"

            if is_stagnant:
                logger.warning(
                    f"[MONITOR] Inactivity Kill-Switch triggered: {state.position_id} "
                    f"after {state.entry_bar_count} bars (45m) — {stagnation_detail}"
                )
                if self._on_exit:
                    self._on_exit(state.position_id, current_price, "inactivity_kill_switch")
                return

        # ── 5-STAGE TRAILING STOP (bullish — long options) ──
        # For bearish, we're buying PUTs so premium INCREASES when underlying drops.
        # The trailing logic is the same: premium goes up = profit.
        price_for_trail = current_price
        if price_for_trail > state.premium_hwm:
            state.premium_hwm = price_for_trail

        # ── Compulsive 8-Pillar Trade Health & Heartbeat Evaluation before trailing advancement ──
        health_report = report if ('report' in locals() and report is not None) else None
        if health_report is None and self.health_engine and getattr(state, "strategy_type", "") != "credit_spread":
            try:
                health_report = self.health_engine.evaluate_position_health(state, current_price)
            except Exception as e:
                logger.debug(f"PositionMonitor: health eval in trailing check failed for {state.position_id}: {e}")

        health_score = health_report.health_score if health_report else 0.0
        net_gex = health_report.net_gex if health_report else float(getattr(state, "net_gex", 0.0) or 0.0)
        net_gex_cr = net_gex / 1e7 if abs(net_gex) > 1000 else net_gex
        zgl = health_report.zgl if health_report and health_report.zgl is not None else getattr(state, "zgl", None)
        comm_ratio = health_report.commitment_ratio if health_report else float(getattr(state, "commitment_ratio", 0.0) or 0.0)

        # Contextual spot and direction for Zero Gamma Level (ZGL) integration
        is_bullish = getattr(state, "direction", "bullish").lower() in ("bullish", "long", "buy")
        spot = float(getattr(state, "entry_spot", 0.0) or 0.0)
        if spot <= 0 and self._data_engine and hasattr(self._data_engine, "get_spot_price"):
            try:
                spot = float(self._data_engine.get_spot_price(state.symbol) or 0.0)
            except Exception:
                pass

        zgl_adverse = bool(zgl is not None and zgl > 0 and spot > 0 and ((spot < zgl) if is_bullish else (spot > zgl)))
        zgl_favorable = bool(zgl is not None and zgl > 0 and spot > 0 and ((spot > zgl) if is_bullish else (spot < zgl)))

        # Adhere to GEMINI.md Rule 1: do not treat commitment_ratio == 0.0 or net_gex == 0.0 as weak edge if keys are missing from feed
        is_weak_edge = bool(
            health_report is not None
            and (
                health_score <= -10.0
                or getattr(health_report, "suggested_action", "") in ("TIGHTEN_SL", "PRE_SL_BAILOUT")
                or getattr(health_report, "real_threat", False)
                or (health_score < 0.0 and 0.0 < comm_ratio < 0.15)
                or (zgl_adverse and health_score <= 0.0)
                or (is_bullish and net_gex != 0.0 and net_gex_cr > 2.0 and health_score <= 0.0)
            )
        )
        is_strong_edge = bool(
            health_report is not None
            and (
                health_score >= 25.0
                or getattr(health_report, "real_favor", False)
                or (health_score >= 10.0 and comm_ratio >= 0.40)
                or (net_gex_cr < -1.0 and health_score > 0)
                or (zgl_favorable and net_gex_cr < -0.5 and health_score >= 10.0)
            )
        )

        gain_pts = price_for_trail - entry
        progress = gain_pts / max(rd, 1.0)

        sym_root = (getattr(state, "symbol", "") or "").upper()
        is_fin = ("FIN" in sym_root) or ("FINNIFTY" in sym_root)
        is_tier_runner = (getattr(state, "tier", "") or "").upper() in ("S", "B")
        if "SENSEX" in sym_root or "BSX" in sym_root:
            lock_noise_floor = 22.0
        elif "BANK" in sym_root:
            lock_noise_floor = 20.0
        elif is_fin:
            lock_noise_floor = 16.0
        else:
            lock_noise_floor = 8.0

        apply_noise_cushion = is_tier_runner and not getattr(state, "low_vix_mode", False)

        def _cap_stage_sl(r_sl: float, pct_sl: float = 0.0) -> Optional[float]:
            if pct_sl > 0:
                if apply_noise_cushion:
                    max_safe = round(price_for_trail - lock_noise_floor, 2)
                    pct_sl = min(pct_sl, max_safe) if max_safe > entry else 0.0
                cand = round(max(pct_sl, r_sl), 2)
            else:
                cand = round(r_sl, 2)
            cand = min(cand, round(price_for_trail - 0.5, 2))
            if state.target > entry and cand >= state.target:
                return None
            if apply_noise_cushion and (price_for_trail - cand) < lock_noise_floor:
                return None
            return cand

        # Trigger thresholds for higher stages
        s3_pct = 1.22 if state.low_vix_mode else 1.32
        lock3_pct = 1.18 if state.low_vix_mode else 1.24
        s3_trigger = min(entry + rd * 2.0, entry * s3_pct)

        s2_pct = 1.18 if state.low_vix_mode else 1.25
        lock2_pct = 1.14 if state.low_vix_mode else 1.16
        s2_trigger = min(entry + rd * 1.5, entry * s2_pct)

        s1_trigger = min(entry + rd * 1.0, entry * 1.14) if state.low_vix_mode else (entry + rd * 1.0)
        s05_trigger = entry + rd * 0.65

        # ── Sequential Top-Down Evaluation (Stage 4 -> Stage 3 -> Stage 2 -> Stage 1 -> Stage 0.5 -> Stage 0) ──
        stage_handled = False
        if progress >= 3.5 or (state.trailing_stage3 and progress >= 2.5 and price_for_trail >= state.premium_hwm):
            # Stage 4: Dynamic trail with high-water mark (floor never below Stage 3 +0.75R lock)
            state.breakeven_set = True
            state.half_risk_set = True
            state.trailing_stage0_5 = True
            state.trailing_activated = True
            state.trailing_stage2 = True
            state.trailing_stage3 = True
            if price_for_trail > state.premium_hwm:
                state.premium_hwm = price_for_trail
            floor_sl = round(entry + rd * 0.75, 2)
            trail_mult = 0.15 if is_weak_edge else (0.40 if is_strong_edge else 0.30)
            trail_offset = (state.premium_hwm - entry) * trail_mult
            dynamic_sl = round(state.premium_hwm - trail_offset, 2)
            new_sl = min(round(price_for_trail - 0.5, 2), max(floor_sl, dynamic_sl))
            if state.target > entry:
                new_sl = min(new_sl, round(state.target - 0.05, 2))
            if new_sl > state.current_sl:
                state.current_sl = new_sl
                stage_changed = True
                logger.info(
                    f"[TRAIL] {state.position_id} Stage 4 DYNAMIC (mult={trail_mult:.2f}): "
                    f"SL {old_sl:.2f} -> {new_sl:.2f} (HWM={state.premium_hwm:.2f})"
                )
            stage_handled = True

        if not stage_handled and not state.trailing_stage3 and (price_for_trail >= s3_trigger or progress >= 2.0):
            # Stage 3: Lock +0.75R profit at >= 2.0R gain
            pct_sl = round(entry * lock3_pct, 2) if price_for_trail >= (entry * s3_pct) else 0.0
            new_sl = _cap_stage_sl(entry + rd * 0.75, pct_sl)
            if new_sl is not None:
                state.breakeven_set = True
                state.half_risk_set = True
                state.trailing_stage0_5 = True
                state.trailing_activated = True
                state.trailing_stage2 = True
                state.trailing_stage3 = True
                if new_sl > state.current_sl:
                    state.current_sl = new_sl
                    stage_changed = True
                    logger.info(
                        f"[TRAIL] {state.position_id} Stage 3 RUNNER (+0.75R Lock): "
                        f"SL {old_sl:.2f} -> {new_sl:.2f}, HWM={price_for_trail:.2f}"
                    )
                stage_handled = True

        if not stage_handled and not state.trailing_stage2 and (price_for_trail >= s2_trigger or progress >= 1.5):
            # Stage 2: Lock +0.65R profit at >= 1.5R gain
            pct_sl = round(entry * lock2_pct, 2) if price_for_trail >= (entry * s2_pct) else 0.0
            new_sl = _cap_stage_sl(entry + rd * 0.65, pct_sl)
            if new_sl is not None:
                state.breakeven_set = True
                state.half_risk_set = True
                state.trailing_stage0_5 = True
                state.trailing_activated = True
                state.trailing_stage2 = True
                if new_sl > state.current_sl:
                    state.current_sl = new_sl
                    stage_changed = True
                    logger.info(
                        f"[TRAIL] {state.position_id} Stage 2 LOCK +0.65R: "
                        f"SL {old_sl:.2f} -> {new_sl:.2f} (LTP={price_for_trail:.2f})"
                    )
                stage_handled = True

        if not stage_handled and not state.trailing_activated and (price_for_trail >= s1_trigger or progress >= 1.0):
            # Stage 1: Lock +0.50R profit at >= 1.0R gain
            lock_pct = 1.08
            lock_r = 0.20 if state.low_vix_mode else 0.50
            pct_sl = round(entry * lock_pct, 2) if (state.low_vix_mode and price_for_trail >= entry * 1.14) else 0.0
            new_sl = _cap_stage_sl(entry + rd * lock_r, pct_sl)
            if new_sl is not None:
                state.breakeven_set = True
                state.half_risk_set = True
                state.trailing_stage0_5 = True
                state.trailing_activated = True
                if new_sl > state.current_sl:
                    state.current_sl = new_sl
                    stage_changed = True
                    logger.info(
                        f"[TRAIL] {state.position_id} Stage 1 LOCK: "
                        f"SL {old_sl:.2f} -> {new_sl:.2f} (LTP={price_for_trail:.2f})"
                    )
                stage_handled = True

        if not stage_handled and not getattr(state, "trailing_stage0_5", False) and (price_for_trail >= s05_trigger or progress >= 0.65):
            # Stage 0.5: Lock +0.35R profit at >= 0.65R gain
            new_sl = _cap_stage_sl(entry + rd * 0.35, 0.0)
            if new_sl is not None:
                state.breakeven_set = True
                state.half_risk_set = True
                state.trailing_stage0_5 = True
                if new_sl > state.current_sl:
                    state.current_sl = new_sl
                    stage_changed = True
                    logger.info(
                        f"[TRAIL] {state.position_id} Stage 0.5 LOCK +0.35R: "
                        f"SL {old_sl:.2f} -> {new_sl:.2f} (LTP={price_for_trail:.2f}, gain=+{gain_pts:.2f} pts >= 0.65R)"
                    )
                stage_handled = True

        if not stage_handled and not state.breakeven_set:
            # Stage 0: Progressive Ratchet (Tier C Micro-Lock / Tier S/B Noise Floor Breakeven / Half-Risk Cut)
            sym_root = (getattr(state, "symbol", "") or "").upper()
            qty = int(getattr(state, "quantity", 0) or 0)
            if "SENSEX" in sym_root or "BSX" in sym_root:
                cost_buffer_pts = 3.50 if qty > 20 else 5.50
                min_be_gain = 20.0      # SENSEX option noise floor: need >= 20 pts gain for full breakeven
            elif "BANK" in sym_root:
                cost_buffer_pts = 5.50 if (qty <= 30 or qty in (15, 1)) else 3.50
                min_be_gain = 18.0      # Bank Nifty option noise floor: need >= 18 pts gain for full breakeven
            elif "FINNIFTY" in sym_root:
                cost_buffer_pts = 2.60 if (qty <= 65 or qty in (40, 1)) else 1.80
                min_be_gain = 16.0      # FINNIFTY option noise floor: need >= 16 pts gain for full breakeven
            else:
                cost_buffer_pts = 2.00 if (qty <= 75 or qty in (25, 1)) else 1.20
                is_tier_r = (getattr(state, "tier", "") or "").upper() in ("S", "B")
                min_be_gain = 8.0 if is_tier_r else 2.0  # NIFTY option noise floor: >= 8.0 pts for Tier S/B runners

            if getattr(state, "low_vix_mode", False):
                cost_buffer_pts = max(cost_buffer_pts, entry * 0.015)

            tgt_distance = getattr(state, "target_gain_pts", 0.0) or ((state.target - entry) if state.target > entry else 0.0)
            be_gain_threshold = min(10.0, tgt_distance * 0.50) if tgt_distance > 0 else 10.0
            be_trigger_pts = max(3.0, be_gain_threshold) + cost_buffer_pts

            # Weak Edge Capital Defense: Early half-risk cut without moving SL into entry noise envelope
            is_tier_runner = (getattr(state, "tier", "") or "").upper() in ("S", "B")
            if is_weak_edge and not (state.half_risk_set or state.breakeven_set) and gain_pts >= (cost_buffer_pts + 1.0):
                if gain_pts >= min_be_gain or not is_tier_runner:
                    new_sl = round(entry + cost_buffer_pts, 2)
                    state.breakeven_set = True
                else:
                    # Half-Risk Cut: cuts max risk by 50% while preserving breathing room outside noise envelope below entry
                    new_sl = round(entry - (0.50 * rd), 2)
                if new_sl > state.current_sl:
                    state.current_sl = new_sl
                    state.half_risk_set = True
                    stage_changed = True
                    logger.warning(
                        f"[TRAIL] {state.position_id} WEAK_EDGE_DEFENSIVE_LOCK: "
                        f"SL {old_sl:.2f} -> {new_sl:.2f} (Health={health_score:+.0f}, NetGEX={net_gex_cr:+.1f}Cr, Commitment={comm_ratio:.2f}) "
                        f"at gain=+{gain_pts:.2f} pts"
                    )

            is_tier_c = (getattr(state, "tier", "") or "").upper() == "C"
            micro_lock_pts = 12.0 if ("BANK" in sym_root or "SENSEX" in sym_root) else 5.0

            # Tier C: Offensive Micro-Lock (Capped Scalp Targets)
            if is_tier_c and not state.breakeven_set and gain_pts >= micro_lock_pts:
                new_sl = round(entry + cost_buffer_pts, 2)
                if new_sl > state.current_sl:
                    state.current_sl = new_sl
                    state.breakeven_set = True
                    state.half_risk_set = True
                    stage_changed = True
                    logger.info(
                        f"[TRAIL] {state.position_id} TIER_C_MICRO_LOCK: "
                        f"SL {old_sl:.2f} -> {new_sl:.2f} (gain={gain_pts:.2f} pts >= {micro_lock_pts:.1f} pts, "
                        f"covering entry + Rs {cost_buffer_pts:.2f} costs)"
                    )
            # Tier S / Tier B (and default): Defensive Runner Ladder outside noise floor
            elif not is_tier_c and not state.breakeven_set and (gain_pts >= min_be_gain) and (progress >= 0.4 or gain_pts >= be_trigger_pts):
                new_sl = round(entry + cost_buffer_pts, 2)
                if new_sl > state.current_sl:
                    state.current_sl = new_sl
                    state.breakeven_set = True
                    state.half_risk_set = True
                    stage_changed = True
                    logger.info(
                        f"[TRAIL] {state.position_id} Stage 0B BREAKEVEN: "
                        f"SL {old_sl:.2f} -> {new_sl:.2f} (LTP={price_for_trail:.2f}, Entry={entry:.2f})"
                    )
            # Progressive Ratchet Stage 0A: Half-Risk Cut (for Tier S/B between be_trigger_pts and min_be_gain)
            elif not is_tier_c and not getattr(state, "half_risk_set", False) and not state.breakeven_set and (gain_pts >= be_trigger_pts or progress >= 0.4):
                half_risk_sl = round(entry - 0.50 * rd, 2)
                if half_risk_sl > state.current_sl:
                    state.current_sl = half_risk_sl
                    state.half_risk_set = True
                    stage_changed = True
                    logger.info(
                        f"[TRAIL] {state.position_id} Stage 0A HALF-RISK: "
                        f"SL {old_sl:.2f} -> {half_risk_sl:.2f} (LTP={price_for_trail:.2f}, Entry={entry:.2f})"
                    )
        # ── If SL changed, update broker order + persist ──
        if stage_changed and state.current_sl != old_sl:
            self._modify_broker_sl(state)
            if self._on_trailing_update:
                try:
                    self._on_trailing_update(state, old_sl, current_price)
                except TypeError:
                    self._on_trailing_update(state, old_sl)
            if self._on_state_changed:
                self._on_state_changed(state)

        # ── In-Trade 5-Minute Heartbeat Evaluation ──
        self._evaluate_heartbeat(state, current_price)

    def _evaluate_heartbeat(self, state: TrailingState, current_price: float) -> None:
        """Evaluate and emit in-trade 5-minute heartbeat if milestone reached."""
        if not self._on_heartbeat:
            return
        try:
            elapsed_sec = self._get_elapsed_seconds(state.entry_time)
            m = int(elapsed_sec // 300)
            last_m = getattr(state, "_last_heartbeat_milestone", 0)
            if m >= 1 and m > last_m:
                state._last_heartbeat_milestone = m
                state._last_heartbeat_ts = time.time()
                self._heartbeat_milestones[state.position_id] = m
                health_report = None
                if self.health_engine:
                    try:
                        health_report = self.health_engine.evaluate_position_health(state, current_price)
                    except Exception as e:
                        logger.debug(f"PositionMonitor: health eval failed for heartbeat: {e}")
                try:
                    self._on_heartbeat(state, current_price, int(elapsed_sec), m, health_report)
                except TypeError:
                    try:
                        self._on_heartbeat(state, current_price, int(elapsed_sec), m)
                    except TypeError:
                        self._on_heartbeat(state, current_price)
        except Exception as e:
            logger.error(f"PositionMonitor: error during in-trade heartbeat check: {e}")

    def _check_adverse_indicator(self, state: TrailingState, current_price: float) -> bool:
        """Check if price action has structurally invalidated the trade (VWAP re-cross or SuperTrend flip).
        
        Returns True if an adverse exit should be triggered.
        """
        if not state.adverse_exit_enabled:
            return False
        if not self._data_engine:
            return False
        
        from prometheus.config import get
        cfg = get("intraday.adverse_exit", {})
        min_bars = cfg.get("min_bars_before_check", 1)
        
        # Check after min_bars (default: 1 bar)
        if state.entry_bar_count < min_bars:
            return False
        
        # Throttle: check interval (default: 60s)
        import time as _time
        now = _time.time()
        check_interval = cfg.get("check_interval_seconds", 60)
        if now - state._last_adverse_check < check_interval:
            return False
        state._last_adverse_check = now
        
        try:
            from prometheus.signals.technical import calculate_supertrend, calculate_session_vwap
            symbol = state.symbol
            data = self._data_engine.fetch_historical(symbol, days=5, interval=getattr(state, "bar_interval", "15minute"))
            if data is None or len(data) < 15:
                return False
            
            latest_bar = data.iloc[-1]
            spot = float(latest_bar["close"])
            trade_is_bullish = state.is_bullish  # Normalized bullish check (CE/bull spread)
            
            # 1. VWAP Structural Invalidation Check
            if cfg.get("vwap_exit", True):
                try:
                    vwap_df = calculate_session_vwap(data)
                    vwap = float(vwap_df["vwap"].iloc[-1])
                    buf_pct = float(cfg.get("vwap_buffer_pct", 0.05)) / 100.0
                    
                    # Bearish (PE): spot rallies above VWAP by buffer
                    if not trade_is_bullish and spot > vwap * (1.0 + buf_pct):
                        reason = f"VWAP Bullish Invalidation (Spot {spot:.1f} > VWAP {vwap:.1f})"
                        state._adverse_reason = reason
                        logger.warning(
                            f"[ADVERSE-EXIT] {reason} for BEARISH position: {state.position_id} "
                            f"({state.tradingsymbol}) — triggering early structural cut"
                        )
                        return True
                    
                    # Bullish (CE): spot drops below VWAP by buffer
                    if trade_is_bullish and spot < vwap * (1.0 - buf_pct):
                        reason = f"VWAP Bearish Invalidation (Spot {spot:.1f} < VWAP {vwap:.1f})"
                        state._adverse_reason = reason
                        logger.warning(
                            f"[ADVERSE-EXIT] {reason} for BULLISH position: {state.position_id} "
                            f"({state.tradingsymbol}) — triggering early structural cut"
                        )
                        return True
                except Exception as e:
                    logger.debug(f"VWAP check error for {state.position_id}: {e}")
            
            # 2. SuperTrend Alignment Check
            if cfg.get("supertrend_exit", True):
                st_df = calculate_supertrend(data)
                if not st_df.empty and "supertrend_direction" in st_df.columns:
                    st_direction = st_df["supertrend_direction"].iloc[-1]
                    st_is_bullish = (st_direction == 1)
                    
                    if trade_is_bullish and not st_is_bullish:
                        reason = f"SuperTrend Bearish Flip ({st_df['supertrend'].iloc[-1]:.1f})"
                        state._adverse_reason = reason
                        logger.warning(
                            f"[ADVERSE-EXIT] {reason} vs BULLISH position: {state.position_id} "
                            f"({state.tradingsymbol}) — triggering adverse exit"
                        )
                        return True
                    elif not trade_is_bullish and st_is_bullish:
                        reason = f"SuperTrend Bullish Flip ({st_df['supertrend'].iloc[-1]:.1f})"
                        state._adverse_reason = reason
                        logger.warning(
                            f"[ADVERSE-EXIT] {reason} vs BEARISH position: {state.position_id} "
                            f"({state.tradingsymbol}) — triggering adverse exit"
                        )
                        return True
            
            return False
        except Exception as e:
            logger.debug(f"Adverse indicator check failed for {state.position_id}: {e}")
            return False

    # ------------------------------------------------------------------
    # Broker SL modification
    # ------------------------------------------------------------------

    def _modify_broker_sl(self, state: TrailingState):
        """Modify the SL-M order on the broker to the new trigger price."""
        self._modify_broker_sl_manual(state, state.current_sl)

    def _modify_broker_sl_manual(self, state: TrailingState, manual_trigger: float):
        """Internal helper to modify broker SL to a specific trigger price.

        Bug #3 (2026-07-22) defense-in-depth: NEVER lower the broker SL-M
        order below the ratcheted ``state.current_sl`` — once the trailing
        stop has locked in profit (Stage 0+ engaged), giving back that
        protection by lowering the broker order is a logical error. The
        only legitimate transitions are upward (ratchet advances, or
        phase 3 sync). If a caller passes a trigger below current_sl,
        clamp upward to current_sl.
        """
        if not state.sl_order_id:
            logger.debug(f"No SL order ID for {state.position_id}, skip modify")
            return
        # Defensive: never lower broker SL below the ratcheted current_sl.
        # (Prevents the Phase 1→2 transition from pushing broker order
        # DOWN to `initial_sl×0.8` while `state.current_sl` has ratcheted
        # well above entry — observed today at 10:31:39.)
        if state.current_sl > 0 and manual_trigger < state.current_sl:
            logger.warning(
                f"[MONITOR] Refusing to LOWER broker SL below ratcheted value: "
                f"{state.position_id} requested={manual_trigger:.2f} "
                f"< current_sl={state.current_sl:.2f} — clamping up"
            )
            manual_trigger = state.current_sl
        try:
            # Check if order is still pending/open
            order = self.broker.get_order_status(state.sl_order_id)
            if order.status in (OrderStatus.COMPLETE, OrderStatus.CANCELLED, OrderStatus.REJECTED):
                logger.info(
                    f"SL order {state.sl_order_id} already {order.status.value}, "
                    f"cannot modify"
                )
                return

            aligned_trigger = round(round(manual_trigger / 0.05) * 0.05, 2)
            aligned_limit = round(max(0.05, round((aligned_trigger * 0.95) / 0.05) * 0.05), 2)
            
            # Defensively pass limit price if broker supports it (broker.py, kite_executor, paper_trader)
            import inspect
            try:
                sig = inspect.signature(self.broker.modify_order)
                supports_price = "price" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
            except Exception:
                supports_price = True

            kwargs = {"trigger_price": aligned_trigger}
            if supports_price:
                kwargs["price"] = aligned_limit

            result = self.broker.modify_order(
                state.sl_order_id,
                **kwargs,
            )
            logger.info(
                f"Broker SL modified: {state.sl_order_id} -> "
                f"trigger={aligned_trigger:.2f}, limit={aligned_limit:.2f}"
            )
        except Exception as e:
            logger.error(f"Failed to modify broker SL for {state.position_id}: {e}")

    # ------------------------------------------------------------------
    # Time stop — daily bar counter
    # ------------------------------------------------------------------

    def _check_daily_bar_increment(self):
        """Increment bar count once per trading day at 3:30 PM (swing only)."""
        now = datetime.now()
        today_str = now.strftime("%Y-%m-%d")

        if today_str == self._last_bar_increment_date:
            return
        if not is_trading_day(now.date()):
            return
        if now.hour < 15 or (now.hour == 15 and now.minute < 30):
            return

        with self._lock:
            for state in self._positions.values():
                if state.bar_interval == "day":
                    state.entry_bar_count += 1
        self._last_bar_increment_date = today_str
        logger.info(
            f"PositionMonitor: daily bar count incremented "
            f"({len(self._positions)} positions)"
        )

    def _check_intraday_bar_increment(self):
        """Increment bar count for intraday positions based on elapsed time."""
        now = datetime.now()

        with self._lock:
            for state in self._positions.values():
                if state.bar_interval == "day":
                    continue

                interval_minutes = 5 if state.bar_interval == "5minute" else 15

                # Track last increment per-position using _last_bar_ts
                last_ts = getattr(state, "_last_bar_ts", None)
                if last_ts is None:
                    try:
                        elapsed_sec = self._get_elapsed_seconds(state.entry_time)
                        if elapsed_sec > 0:
                            state.entry_bar_count = int(elapsed_sec // (interval_minutes * 60))
                            logger.info(f"[MONITOR] Initialized bar count for {state.position_id} to {state.entry_bar_count} based on entry time {state.entry_time}")
                    except Exception as e:
                        logger.error(f"[MONITOR] Error parsing entry_time for {state.position_id}: {e}")
                    state._last_bar_ts = now
                    continue

                elapsed = (now - last_ts).total_seconds()
                if elapsed >= interval_minutes * 60:
                    bars_to_add = int(elapsed // (interval_minutes * 60))
                    state.entry_bar_count += bars_to_add
                    state._last_bar_ts = now

    @staticmethod
    def _get_elapsed_seconds(entry_time_val) -> float:
        """Defensively compute elapsed wall-clock seconds from an entry time string or datetime."""
        if not entry_time_val:
            return 0.0
        if isinstance(entry_time_val, datetime):
            entry_dt = entry_time_val
        elif isinstance(entry_time_val, str) and entry_time_val.strip():
            s = entry_time_val.strip()
            try:
                entry_dt = datetime.fromisoformat(s)
            except Exception:
                try:
                    entry_dt = datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
                except Exception:
                    return 0.0
        else:
            return 0.0

        try:
            now = datetime.now(entry_dt.tzinfo) if entry_dt.tzinfo is not None else datetime.now()
            diff = (now - entry_dt).total_seconds()
        except TypeError:
            entry_naive = entry_dt.replace(tzinfo=None)
            now_naive = datetime.now()
            diff = (now_naive - entry_naive).total_seconds()
        return max(0.0, diff)

