# ============================================================================
# PROMETHEUS — Angel One SmartWebSocketV2 Live Stream & Candle Builder
# ============================================================================
"""
Native SmartWebSocketV2 tick stream feeding SharedPriceMicroCache and a gap-safe
IntradayBarBuilder for core indices (NIFTY 50, NIFTY BANK, SENSEX, INDIA VIX)
plus open option tokens.

Design Invariants:
  - Single-Session Reuse: Reuses auth_token + feed_token from AngelOneFetcher's
    authenticated SmartConnect session (no duplicate logins).
  - Non-Blocking Hot Path: Ticks update SharedPriceMicroCache in-memory without
    acquiring REST rate-limiter tokens.
  - Gap-Safe Local Candles: Local 5m/15m/60m bars are ONLY served when seeded
    from verified REST history earlier the same session AND tick continuity has
    no gap > max_gap_sec. After any disconnect/outage, callers fall back cleanly
    to REST backfill which re-seeds the builder.
  - Zero Synthetic Prices: No dummy ticks or forward-filled ghost candles.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, date, timedelta, time as dtime
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from prometheus.data.price_micro_cache import (
    MicroCacheEntry,
    SharedPriceMicroCache,
    get_shared_micro_cache,
)
from prometheus.utils.indian_market import IST
from prometheus.utils.logger import logger


# ExchangeType constants matching SmartApi.smartWebSocketV2.SmartWebSocketV2
NSE_CM = 1
NSE_FO = 2
BSE_CM = 3
BSE_FO = 4

LTP_MODE = 1
SNAP_QUOTE_MODE = 3

CORE_INDEX_SUBSCRIPTIONS: Dict[str, Tuple[int, str, str]] = {
    # token -> (exchangeType, prometheus_symbol, exchange_str)
    "99926000": (NSE_CM, "NIFTY 50", "NSE"),
    "99926009": (NSE_CM, "NIFTY BANK", "NSE"),
    "99926017": (NSE_CM, "INDIA VIX", "NSE"),
    "99919000": (BSE_CM, "SENSEX", "BSE"),
}

SYMBOL_TO_TOKEN: Dict[str, str] = {
    "NIFTY 50": "99926000",
    "NIFTY": "99926000",
    "NIFTY BANK": "99926009",
    "BANKNIFTY": "99926009",
    "INDIA VIX": "99926017",
    "SENSEX": "99919000",
}

EXCHANGE_STR_TO_WS_TYPE: Dict[str, int] = {
    "NSE": NSE_CM,
    "NFO": NSE_FO,
    "BSE": BSE_CM,
    "BFO": BSE_FO,
}


def align_ist_bucket(ts: datetime, interval: str) -> datetime:
    """Align a timestamp to the NSE/BSE candle bucket start (naive IST)."""
    if ts.tzinfo is not None:
        ts_naive = ts.astimezone(IST).replace(tzinfo=None)
    else:
        ts_naive = ts

    iv = str(interval).lower()
    if iv in ("5minute", "5m"):
        minute = (ts_naive.minute // 5) * 5
        return ts_naive.replace(minute=minute, second=0, microsecond=0)
    if iv in ("15minute", "15m"):
        minute = (ts_naive.minute // 15) * 15
        return ts_naive.replace(minute=minute, second=0, microsecond=0)
    if iv in ("60minute", "1h", "hour"):
        # Align 60m bars to 09:15 IST session boundary (09:15, 10:15, 11:15, ...)
        shifted = ts_naive - timedelta(minutes=15)
        floored = shifted.replace(minute=0, second=0, microsecond=0)
        return floored + timedelta(minutes=15)
    return ts_naive.replace(second=0, microsecond=0)


class IntradayBarBuilder:
    """Thread-safe tick-to-OHLCV bar aggregator backed by REST seed history."""

    SUPPORTED_INTERVALS = ("5minute", "15minute", "60minute")

    def __init__(self, max_gap_sec: float = 90.0) -> None:
        self.max_gap_sec = float(max_gap_sec)
        self._lock = threading.RLock()
        self._seeds: Dict[Tuple[str, str], pd.DataFrame] = {}
        self._seed_dates: Dict[Tuple[str, str], date] = {}
        self._seed_mono: Dict[Tuple[str, str], float] = {}
        self._live_bars: Dict[Tuple[str, str], Dict[datetime, Dict[str, float]]] = {}
        self._last_tick_mono: Dict[str, float] = {}
        self._gap_flagged_since: Dict[str, float] = {}

    @staticmethod
    def _normalize_interval(interval: str) -> Optional[str]:
        iv = str(interval).lower().strip()
        if iv in ("5minute", "5m"):
            return "5minute"
        if iv in ("15minute", "15m"):
            return "15minute"
        if iv in ("60minute", "1h", "hour"):
            return "60minute"
        return None

    def mark_disconnected(self, now_mono: Optional[float] = None) -> None:
        """Mark tick continuity broken on socket disconnect so next scan backfills."""
        t = now_mono if now_mono is not None else time.monotonic()
        with self._lock:
            for sym in list(self._last_tick_mono.keys()):
                self._gap_flagged_since[sym] = t

    def seed(
        self,
        symbol: str,
        interval: str,
        df: pd.DataFrame,
        now_mono: Optional[float] = None,
    ) -> None:
        """Seed historical base bars from verified REST output and clear gap state."""
        norm_iv = self._normalize_interval(interval)
        if not norm_iv or df is None or df.empty or "timestamp" not in df.columns:
            return

        now_ist = datetime.now(IST)
        today_d = now_ist.date()
        clean = df.copy()
        ts = pd.to_datetime(clean["timestamp"], errors="coerce")
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_convert(IST).dt.tz_localize(None)
        clean["timestamp"] = ts
        clean = clean.dropna(subset=["timestamp"]).sort_values("timestamp").drop_duplicates("timestamp", keep="last")
        if clean.empty:
            return

        last_bar_date = pd.to_datetime(clean["timestamp"].iloc[-1]).date()
        t_mono = now_mono if now_mono is not None else time.monotonic()

        with self._lock:
            key = (symbol, norm_iv)
            self._seeds[key] = clean.reset_index(drop=True)
            self._seed_dates[key] = last_bar_date
            self._seed_mono[key] = t_mono

            # Prune live bars older than or equal to the latest seeded candle timestamp
            last_seed_ts = pd.to_datetime(clean["timestamp"].iloc[-1]).to_pydatetime()
            bars = self._live_bars.get(key)
            if bars:
                stale_keys = [b for b in bars if b < last_seed_ts]
                for b in stale_keys:
                    del bars[b]

            # A verified REST backfill heals prior continuity gaps for this symbol
            if last_bar_date == today_d:
                self._gap_flagged_since.pop(symbol, None)
                self._last_tick_mono[symbol] = t_mono

    def on_tick(
        self,
        symbol: str,
        price: float,
        tick_dt_ist: Optional[datetime] = None,
        volume: float = 0.0,
        now_mono: Optional[float] = None,
    ) -> None:
        """Incorporate one live market tick into 5m/15m/60m bar buckets."""
        if price <= 0.0 or not symbol:
            return

        dt_ist = tick_dt_ist if tick_dt_ist is not None else datetime.now(IST)
        if dt_ist.tzinfo is not None:
            dt_naive = dt_ist.astimezone(IST).replace(tzinfo=None)
        else:
            dt_naive = dt_ist

        bar_t = dt_naive.time()
        if not (dtime(9, 15) <= bar_t <= dtime(15, 30)):
            return

        t_mono = now_mono if now_mono is not None else time.monotonic()

        with self._lock:
            prev_mono = self._last_tick_mono.get(symbol)
            if prev_mono is not None and (t_mono - prev_mono) > self.max_gap_sec:
                self._gap_flagged_since[symbol] = t_mono
            self._last_tick_mono[symbol] = t_mono

            for iv in self.SUPPORTED_INTERVALS:
                key = (symbol, iv)
                bucket = align_ist_bucket(dt_naive, iv)
                bars = self._live_bars.setdefault(key, {})
                existing = bars.get(bucket)
                if existing is None:
                    bars[bucket] = {
                        "timestamp": bucket,
                        "open": float(price),
                        "high": float(price),
                        "low": float(price),
                        "close": float(price),
                        "volume": float(max(0.0, volume)),
                    }
                else:
                    existing["high"] = max(existing["high"], float(price))
                    existing["low"] = min(existing["low"], float(price))
                    existing["close"] = float(price)
                    if volume > 0:
                        existing["volume"] = max(existing["volume"], float(volume))

    def get_merged_bars_if_healthy(
        self,
        symbol: str,
        interval: str,
        today_d: Optional[date] = None,
        max_stale_sec: float = 90.0,
        now_mono: Optional[float] = None,
    ) -> Optional[pd.DataFrame]:
        """Return merged REST-seed + live WS OHLCV DataFrame ONLY if continuous & fresh."""
        norm_iv = self._normalize_interval(interval)
        if not norm_iv:
            return None

        target_date = today_d or datetime.now(IST).date()
        t_mono = now_mono if now_mono is not None else time.monotonic()

        with self._lock:
            key = (symbol, norm_iv)
            seed_df = self._seeds.get(key)
            seed_date = self._seed_dates.get(key)
            if seed_df is None or seed_df.empty or seed_date != target_date:
                return None

            last_tick = self._last_tick_mono.get(symbol)
            if last_tick is None or (t_mono - last_tick) > max_stale_sec:
                return None

            if symbol in self._gap_flagged_since:
                return None

            live_map = self._live_bars.get(key)
            if not live_map:
                return None

            today_live = [
                row for ts_k, row in sorted(live_map.items())
                if ts_k.date() == target_date
            ]
            if not today_live:
                return None

            live_df = pd.DataFrame(today_live)
            merged = pd.concat([seed_df, live_df], ignore_index=True)
            merged["timestamp"] = pd.to_datetime(merged["timestamp"])
            merged = (
                merged.sort_values("timestamp")
                .groupby("timestamp", as_index=False)
                .agg({
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "max",
                })
                .sort_values("timestamp")
                .reset_index(drop=True)
            )
            return merged


class AngelOneWebSocketFeed:
    """Managed SmartWebSocketV2 client pushing ticks to micro-cache & bar builder."""

    def __init__(
        self,
        credential_provider: Callable[[], Optional[Tuple[str, str, str, str]]],
        micro_cache: Optional[SharedPriceMicroCache] = None,
        bar_builder: Optional[IntradayBarBuilder] = None,
        max_tokens: int = 45,
    ) -> None:
        self._credential_provider = credential_provider
        self.micro_cache = micro_cache if micro_cache is not None else get_shared_micro_cache()
        self.bar_builder = bar_builder if bar_builder is not None else IntradayBarBuilder()
        self.max_tokens = int(max_tokens)

        self._lock = threading.RLock()
        self._running = False
        self._connected = False
        self._ws = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event: Optional[threading.Event] = None
        self._extra_subscriptions: Dict[str, Tuple[int, str]] = {}  # token -> (exch_type, tradingsymbol)
        self._token_to_symbol: Dict[str, str] = {
            tok: meta[1] for tok, meta in CORE_INDEX_SUBSCRIPTIONS.items()
        }
        self._token_to_exchange: Dict[str, str] = {
            tok: meta[2] for tok, meta in CORE_INDEX_SUBSCRIPTIONS.items()
        }
        self.stats: Dict[str, int] = {
            "ticks": 0,
            "reconnects": 0,
            "errors": 0,
        }

    def is_connected(self) -> bool:
        with self._lock:
            return bool(self._running and self._connected)

    def start(self, allow_deferred_auth: bool = False) -> bool:
        """Start background WebSocket connection thread (idempotent)."""
        with self._lock:
            if self._running:
                return True
            creds = self._credential_provider()
            if not allow_deferred_auth and (not creds or not all(creds)):
                logger.debug("AngelOneWebSocketFeed: credentials unavailable; skipping start")
                return False
            if self._stop_event is not None:
                self._stop_event.set()
            stop_event = threading.Event()
            self._stop_event = stop_event
            self._running = True
            self._thread = threading.Thread(
                target=self._run_loop,
                args=(stop_event,),
                name="angelone-ws-feed",
                daemon=True,
            )
            self._thread.start()
            return True

    def stop(self, timeout: float = 2.0) -> None:
        """Stop WebSocket thread and close active socket cleanly."""
        with self._lock:
            self._running = False
            self._connected = False
            if self._stop_event is not None:
                self._stop_event.set()
            ws = self._ws
            self._ws = None
            th = self._thread
        if ws is not None:
            try:
                ws.close_connection()
            except Exception:
                pass
        if th and th.is_alive():
            th.join(timeout=timeout)

    def subscribe_option_tokens(self, requests: List[Dict[str, str]]) -> None:
        """Dynamically subscribe open option tokens (NFO/BFO) under quota limit."""
        to_sub: Dict[int, List[str]] = {}
        with self._lock:
            current_total = len(CORE_INDEX_SUBSCRIPTIONS) + len(self._extra_subscriptions)
            for req in requests or []:
                tok = str(req.get("symboltoken") or req.get("token") or "").strip()
                if not tok or tok in CORE_INDEX_SUBSCRIPTIONS or tok in self._extra_subscriptions:
                    continue
                if current_total >= self.max_tokens:
                    break
                exch_str = str(req.get("exchange", "NFO") or "NFO").strip().upper()
                ws_type = EXCHANGE_STR_TO_WS_TYPE.get(exch_str, NSE_FO)
                tsym = str(req.get("tradingsymbol", "") or "").strip()
                self._extra_subscriptions[tok] = (ws_type, tsym)
                if tsym:
                    self._token_to_symbol[tok] = tsym
                self._token_to_exchange[tok] = exch_str
                to_sub.setdefault(ws_type, []).append(tok)
                current_total += 1
            ws = self._ws
            connected = self._connected

        if ws is not None and connected and to_sub:
            token_list = [{"exchangeType": et, "tokens": toks} for et, toks in to_sub.items()]
            try:
                ws.subscribe("prom_opt", SNAP_QUOTE_MODE, token_list)
            except Exception as e:
                logger.debug(f"AngelOneWebSocketFeed dynamic subscribe failed: {e}")

    def _build_core_token_list(self) -> List[Dict[str, Any]]:
        grouped: Dict[int, List[str]] = {}
        for tok, (ws_type, _, _) in CORE_INDEX_SUBSCRIPTIONS.items():
            grouped.setdefault(ws_type, []).append(tok)
        return [{"exchangeType": et, "tokens": toks} for et, toks in grouped.items()]

    def _run_loop(self, stop_event: Optional[threading.Event] = None) -> None:
        stop_evt = stop_event or threading.Event()
        backoff = 3.0
        auth_wait = 5.0
        while self._running and not stop_evt.is_set():
            creds = self._credential_provider()
            if not creds or not all(creds):
                stop_evt.wait(auth_wait)
                auth_wait = min(auth_wait * 2.0, 60.0)
                continue
            auth_wait = 5.0
            if stop_evt.is_set() or not self._running:
                break
            api_key, client_code, auth_token, feed_token = creds
            try:
                from SmartApi.smartWebSocketV2 import SmartWebSocketV2
                try:
                    import logzero
                    logzero.loglevel(logging.WARNING)
                except Exception:
                    pass

                ws = SmartWebSocketV2(
                    auth_token=auth_token,
                    api_key=api_key,
                    client_code=client_code,
                    feed_token=feed_token,
                    max_retry_attempt=0,
                )

                def _on_open(wsapp):
                    with self._lock:
                        self._connected = True
                    try:
                        ws.subscribe("prom_idx", LTP_MODE, self._build_core_token_list())
                        with self._lock:
                            extra_grouped: Dict[int, List[str]] = {}
                            for tok, (wt, _) in self._extra_subscriptions.items():
                                extra_grouped.setdefault(wt, []).append(tok)
                        if extra_grouped:
                            ws.subscribe(
                                "prom_opt",
                                SNAP_QUOTE_MODE,
                                [{"exchangeType": wt, "tokens": toks} for wt, toks in extra_grouped.items()],
                            )
                        logger.info("AngelOne SmartWebSocketV2 connected & subscribed (indices + VIX + options)")
                    except Exception as sub_err:
                        logger.warning(f"SmartWebSocketV2 subscribe error: {sub_err}")

                def _on_data(wsapp, message):
                    if isinstance(message, dict):
                        self.handle_parsed_tick(message)

                def _on_error(wsapp, error=None):
                    self.stats["errors"] += 1
                    with self._lock:
                        self._connected = False
                    self.bar_builder.mark_disconnected()
                    logger.debug(f"SmartWebSocketV2 error: {error}")

                def _on_close(wsapp, *args):
                    with self._lock:
                        self._connected = False
                    self.bar_builder.mark_disconnected()
                    logger.debug("SmartWebSocketV2 closed")

                ws.on_open = _on_open
                ws.on_data = _on_data
                ws.on_error = _on_error
                ws.on_close = _on_close

                with self._lock:
                    self._ws = ws

                ws.connect()
                backoff = 3.0
            except Exception as e:
                self.stats["errors"] += 1
                with self._lock:
                    self._connected = False
                self.bar_builder.mark_disconnected()
                logger.debug(f"SmartWebSocketV2 loop error: {e}")

            if self._running and not stop_evt.is_set():
                self.stats["reconnects"] += 1
                stop_evt.wait(backoff)
                backoff = min(backoff * 2.0, 30.0)

    def handle_parsed_tick(self, msg: Dict[str, Any], now_mono: Optional[float] = None) -> None:
        """Process one parsed SmartWebSocketV2 tick dictionary into cache and bars."""
        tok = str(msg.get("token", "") or "").strip()
        raw_ltp = msg.get("last_traded_price")
        if not tok or raw_ltp is None:
            return

        try:
            price = float(raw_ltp) / 100.0
        except (TypeError, ValueError):
            return
        if price <= 0.0:
            return

        bid = 0.0
        ask = 0.0
        b5 = msg.get("best_5_buy_data")
        s5 = msg.get("best_5_sell_data")
        if isinstance(b5, list) and b5 and isinstance(b5[0], dict):
            try:
                bid = float(b5[0].get("price", 0) or 0) / 100.0
            except (TypeError, ValueError):
                bid = 0.0
        if isinstance(s5, list) and s5 and isinstance(s5[0], dict):
            try:
                ask = float(s5[0].get("price", 0) or 0) / 100.0
            except (TypeError, ValueError):
                ask = 0.0
        if bid > 0.0 and ask > 0.0 and bid > ask:
            bid, ask = ask, bid

        oi = int(msg.get("open_interest", 0) or 0)
        vol = int(msg.get("volume_trade_for_the_day", 0) or 0)
        tsym = self._token_to_symbol.get(tok, "")
        exch = self._token_to_exchange.get(tok, "NSE")
        t_mono = now_mono if now_mono is not None else time.monotonic()

        entry = MicroCacheEntry(
            price=price,
            bid=bid,
            ask=ask,
            open_interest=oi,
            volume=vol,
            timestamp=t_mono,
            source="websocket",
            is_stale=False,
            tradingsymbol=tsym,
            exchange=exch,
        )
        self.micro_cache.put(tok, entry)
        self.stats["ticks"] += 1

        # Update live OHLC bar builder for spot indices
        core_meta = CORE_INDEX_SUBSCRIPTIONS.get(tok)
        if core_meta is not None:
            core_sym = core_meta[1]
            if core_sym != "INDIA VIX":
                exch_ts_ms = msg.get("exchange_timestamp")
                tick_dt = datetime.now(IST)
                if exch_ts_ms:
                    try:
                        ts_val = float(exch_ts_ms)
                        if ts_val > 1e11:
                            ts_val /= 1000.0
                        tick_dt = datetime.fromtimestamp(ts_val, tz=IST)
                    except Exception:
                        tick_dt = datetime.now(IST)
                self.bar_builder.on_tick(core_sym, price, tick_dt_ist=tick_dt, volume=vol, now_mono=t_mono)

    def get_live_spot(self, symbol: str, max_age: float = 5.0) -> Optional[float]:
        """Return fresh WebSocket spot price for index/symbol if available."""
        tok = SYMBOL_TO_TOKEN.get(symbol)
        if not tok:
            entry = self.micro_cache.get_by_symbol(symbol, max_age=max_age)
        else:
            entry = self.micro_cache.get(tok, max_age=max_age)
        if entry is not None and entry.source == "websocket" and entry.price > 0.0:
            return float(entry.price)
        return None

    def get_live_vix(self, max_age: float = 120.0) -> Optional[float]:
        """Return fresh WebSocket INDIA VIX level if within valid sanity bounds."""
        entry = self.micro_cache.get("99926017", max_age=max_age)
        if entry is not None and entry.source == "websocket" and 5.0 < entry.price < 100.0:
            return float(entry.price)
        return None
