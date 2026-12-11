# ============================================================================
# PROMETHEUS — Angel One Option Chain Fetcher
# ============================================================================
"""
Fetches live option chain data via Angel One SmartAPI.
Replaces NSE website scraping with authenticated, reliable API calls.
Also provides real premium lookups for paper trading.

SmartAPI endpoints used:
- searchScrip("NFO", query) -> discover option contracts + symbol tokens
- getMarketData("FULL", {"NFO": [tokens]}) -> LTP, OI, bid/ask, volume
- optionGreek(params) -> server-computed delta, gamma, theta, vega, IV
"""

import time
import re
import os
import sqlite3
import threading
from dataclasses import dataclass
import pandas as pd
from datetime import datetime, date
from typing import Dict, List, Optional, Any
from prometheus.data.rate_limiter import PriorityTier, EndpointCategory

from prometheus.utils.logger import logger


@dataclass
class ContractOISnapshot:
    """
    In-memory tracking snapshot of a single option contract's open interest.

    Because Angel One SmartAPI getMarketData("FULL") does not provide
    opnInterestChange, Prometheus calculates:
    - delta_oi_session: cumulative change since the contract was first polled today
    - delta_oi_poll: incremental change since the immediately preceding poll
    """
    token: str
    tradingsymbol: str
    session_baseline_oi: int
    prev_poll_oi: int
    current_oi: int
    last_poll_time: float
    poll_count: int = 1
    volume: int = 0
    prev_poll_volume: int = 0

    @property
    def delta_oi_session(self) -> int:
        """Net open interest change since session open (cumulative baseline delta)."""
        return self.current_oi - self.session_baseline_oi

    @property
    def delta_oi_poll(self) -> int:
        """Net open interest change since immediately preceding poll."""
        return self.current_oi - self.prev_poll_oi

    @property
    def delta_volume_poll(self) -> int:
        """Net volume traded since immediately preceding poll."""
        if self.poll_count <= 1:
            return 0
        return max(0, self.volume - self.prev_poll_volume)

    def update(self, new_oi: int, volume: int = 0, timestamp: Optional[float] = None) -> None:
        """Update snapshot with next poll open interest and volume."""
        self.prev_poll_oi = self.current_oi
        self.current_oi = int(new_oi)
        self.prev_poll_volume = self.volume
        self.volume = int(volume)
        self.last_poll_time = float(timestamp if timestamp is not None else time.time())
        self.poll_count += 1


class AngelOneOptionChain:
    """Fetches live option chain and real premiums via Angel One SmartAPI."""

    # Map Prometheus symbol names to NFO underlying names.
    # `searchScrip` queries by *tradingsymbol prefix*, not the long-form NSE name.
    # Earlier versions sent "NIFTY MIDCAP SELECT" verbatim, which returned no data —
    # Angel One's search requires the actual tradingsymbol root ("MIDCPNIFTY").
    # Similarly for FINNIFTY and NIFTY IT (sent as "NIFTY IT" before — also returned nothing).
    # SENSEX is the one exception: Angel One does index it under the long name.
    UNDERLYING_MAP = {
        "NIFTY 50": "NIFTY",
        "NIFTY BANK": "BANKNIFTY",
        "NIFTY FIN SERVICE": "FINNIFTY",
        "SENSEX": "SENSEX",
        "NIFTY IT": "NIFTYIT",
        "NIFTY MIDCAP SELECT": "MIDCPNIFTY",
    }

    # Per-underlying options-exchange segment.
    #
    # Bug (2026-07-28 audit): all five Angel One API calls in this file
    # hardcoded ``"NFO"`` (NSE F&O) as the exchange segment. SENSEX
    # options don't trade on NSE — they trade on BSE F&O (segment code
    # "BFO"). ``searchScrip("NFO", "SENSEX")`` therefore correctly
    # returned empty (the BSE-listed contracts weren't there), and
    # every SENSEX signal generated in production was silently dropped
    # by ``main.py:_price_options`` at line 5493-5503 ("no live LTP
    # from Angel One — signal dropped"). On 2026-07-28 alone, 8 of 8
    # generated signals were SENSEX, and 100% of them were dropped —
    # so the operator got zero paper-trade entries for the entire
    # session despite a working signal engine and a logged-in Angel
    # One account.
    #
    # Fix: per-underlying exchange-segment lookup. ``_exchange_for``
    # returns "BFO" for SENSEX (and any future BSE-listed contract)
    # and "NFO" for everything else (NIFTY 50, NIFTY BANK, FINNIFTY,
    # NIFTY IT, NIFTY MIDCAP SELECT, NIFTY MIDCAP, etc.). The same
    # lookup is applied at every API call site that previously
    # hardcoded "NFO": ``searchScrip``, two ``getMarketData``, two
    # ``ltpData``.
    OPTIONS_EXCHANGE_SEGMENTS = {
        "NIFTY": "NFO",
        "BANKNIFTY": "NFO",
        "FINNIFTY": "NFO",
        "NIFTYIT": "NFO",
        "MIDCPNIFTY": "NFO",
        "SENSEX": "BFO",  # BSE F&O options
    }

    @classmethod
    def _exchange_for(cls, underlying: str) -> str:
        """Resolve the Angel One exchange segment (NFO vs BFO) for an
        underlying root name (``UNDERLYING_MAP`` value). Defaults to NFO
        for unknown underlyings so future NSE-listed contracts don't
        have to update the map."""
        return cls.OPTIONS_EXCHANGE_SEGMENTS.get(underlying, "NFO")

    def __init__(self, fetcher, batch_engine: Optional[Any] = None):
        """
        Reuses existing AngelOneFetcher's SmartConnect session.

        Args:
            fetcher: AngelOneFetcher instance (already has _obj, _ensure_connected)
            batch_engine: Optional BatchMarketDataEngine instance.
        """
        self._fetcher = fetcher
        self._batch_engine = batch_engine
        self._token_cache: Dict[str, List[Dict]] = {}  # keyed by "NIFTY"
        self._cache_date: str = ""  # invalidate daily
        self._last_call: float = 0.0
        self._min_interval: float = 0.35  # ~3 req/sec
        self._disabled_until: float = 0.0
        self._auth_cooldown_sec: int = 300
        self._oi_snapshots: Dict[str, ContractOISnapshot] = {}
        self._oi_lock = threading.Lock()

    def _get_batch_engine(self):
        """Lazily initialize or return BatchMarketDataEngine instance."""
        if getattr(self, "_batch_engine", None) is not None:
            return self._batch_engine

        obj = self._get_obj()
        if not obj:
            return None

        rl = getattr(self._fetcher, "rate_limiter", None) or getattr(self._fetcher, "_rate_limiter", None)
        if hasattr(rl, "_limiter") and rl._limiter is not None:
            rl = rl._limiter

        try:
            from prometheus.data.batch_engine import BatchMarketDataEngine
            from prometheus.data.price_micro_cache import get_shared_micro_cache
            mc = get_shared_micro_cache()
            self._batch_engine = BatchMarketDataEngine(client=obj, limiter=rl, micro_cache=mc)
            return self._batch_engine
        except Exception as e:
            logger.debug(f"Could not initialize BatchMarketDataEngine: {e}")
            return None

    def _ensure_oi_cache_initialized(self) -> None:
        """Defensive initialization for instances created via __new__."""
        if not hasattr(self, "_oi_snapshots"):
            self._oi_snapshots = {}
        if not hasattr(self, "_oi_lock"):
            self._oi_lock = threading.Lock()

    def _check_oi_date_roll(self, current_date: Optional[str] = None) -> bool:
        """
        Check current trading date against self._cache_date and flush cache on a new day.
        Must be called with self._oi_lock held.
        """
        today_str = current_date or date.today().isoformat()
        if self._cache_date != today_str:
            if self._oi_snapshots:
                logger.info(
                    f"Angel One OI cache: date roll detected ({self._cache_date} -> {today_str}). "
                    f"Flushing {len(self._oi_snapshots)} snapshots."
                )
            self._oi_snapshots.clear()
            self._token_cache.clear()
            self._cache_date = today_str
            return True
        return False

    def reset_oi_cache(self) -> None:
        """Explicitly reset the in-memory OI snapshot cache."""
        self._ensure_oi_cache_initialized()
        with self._oi_lock:
            self._oi_snapshots.clear()
            self._cache_date = ""

    def get_oi_snapshot(self, token: str) -> Optional[ContractOISnapshot]:
        """Thread-safe retrieval of an OI snapshot by token."""
        self._ensure_oi_cache_initialized()
        with self._oi_lock:
            return self._oi_snapshots.get(str(token))

    def get_all_oi_snapshots(self) -> Dict[str, ContractOISnapshot]:
        """Thread-safe copy of all active OI snapshots."""
        self._ensure_oi_cache_initialized()
        with self._oi_lock:
            return dict(self._oi_snapshots)

    def _lookup_previous_oi_baseline(
        self,
        token: str,
        tradingsymbol: str,
        trading_date: Optional[str] = None,
    ) -> Optional[int]:
        """Query previous day's closing OI from SQLite options_chain table to seed session baseline OI."""
        if not tradingsymbol:
            return None

        db_paths = ["data/prometheus.db", "prometheus/data/prometheus.db"]
        db_path = next((p for p in db_paths if os.path.exists(p)), None)
        if not db_path:
            return None

        parsed_info = None
        detected_root = None
        for root in ("BANKNIFTY", "MIDCPNIFTY", "FINNIFTY", "NIFTYIT", "NIFTY", "SENSEX"):
            if tradingsymbol.startswith(root):
                detected_root = root
                parsed_info = self._parse_tradingsymbol(tradingsymbol, root)
                break

        if not parsed_info or "strike" not in parsed_info or "option_type" not in parsed_info:
            return None

        strike = float(parsed_info["strike"])
        option_type = str(parsed_info["option_type"]).upper()
        expiry_str = parsed_info.get("expiry_str")

        symbol_pattern = "%"
        if detected_root == "BANKNIFTY":
            symbol_pattern = "%BANK%"
        elif detected_root == "SENSEX":
            symbol_pattern = "%SENSEX%"
        elif detected_root == "NIFTY":
            symbol_pattern = "%NIFTY 50%"
        elif detected_root == "FINNIFTY":
            symbol_pattern = "%FIN%"

        session_date = trading_date or date.today().isoformat()
        cutoff_ts = f"{session_date} 09:15:00"

        conn = None
        try:
            conn = sqlite3.connect(db_path, timeout=5)
            cursor = conn.cursor()
            if expiry_str:
                query_expiry = """
                    SELECT oi FROM options_chain
                    WHERE symbol LIKE ? AND strike = ? AND option_type = ? AND expiry = ? AND timestamp < ?
                    ORDER BY timestamp DESC LIMIT 1
                """
                cursor.execute(query_expiry, (symbol_pattern, strike, option_type, expiry_str, cutoff_ts))
                row = cursor.fetchone()
                if row and row[0] is not None and int(row[0]) > 0:
                    return int(row[0])

            query_fallback = """
                SELECT oi FROM options_chain
                WHERE symbol LIKE ? AND strike = ? AND option_type = ? AND timestamp < ?
                ORDER BY timestamp DESC LIMIT 1
            """
            cursor.execute(query_fallback, (symbol_pattern, strike, option_type, cutoff_ts))
            row = cursor.fetchone()
            if row and row[0] is not None and int(row[0]) > 0:
                return int(row[0])
        except Exception as e:
            logger.debug(f"AngelOne: _lookup_previous_oi_baseline query error: {e}")
        finally:
            if conn:
                try:
                    conn.close()
                except Exception:
                    pass

        return None

    def _update_oi_snapshot(
        self,
        token: str,
        tradingsymbol: str,
        current_oi: int,
        volume: int = 0,
        timestamp: Optional[float] = None,
        trading_date: Optional[str] = None,
    ) -> ContractOISnapshot:
        """
        Thread-safe update of contract OI snapshot.
        Maintains session baseline and previous-poll OI to compute deltas.
        """
        self._ensure_oi_cache_initialized()
        token_str = str(token)
        now_ts = float(timestamp if timestamp is not None else time.time())
        cur_oi_int = int(current_oi or 0)
        cur_vol_int = int(volume or 0)
        with self._oi_lock:
            self._check_oi_date_roll(trading_date)
            if token_str not in self._oi_snapshots:
                baseline_oi = cur_oi_int
                prev_baseline = self._lookup_previous_oi_baseline(
                    token=token_str,
                    tradingsymbol=tradingsymbol,
                    trading_date=trading_date,
                )
                if prev_baseline is not None and prev_baseline > 0:
                    baseline_oi = prev_baseline

                snap = ContractOISnapshot(
                    token=token_str,
                    tradingsymbol=tradingsymbol,
                    session_baseline_oi=baseline_oi,
                    prev_poll_oi=cur_oi_int,
                    current_oi=cur_oi_int,
                    last_poll_time=now_ts,
                    poll_count=1,
                    volume=cur_vol_int,
                )
                self._oi_snapshots[token_str] = snap
            else:
                snap = self._oi_snapshots[token_str]
                snap.update(cur_oi_int, volume=cur_vol_int, timestamp=now_ts)
                if tradingsymbol:
                    snap.tradingsymbol = tradingsymbol
            return snap


    def _is_temporarily_disabled(self) -> bool:
        return time.time() < self._disabled_until

    def _mark_auth_failure(self, reason: str):
        """Disable the option-chain path AND propagate to the shared
        cooldown so the historical fetcher / VIX fetch respect it too.

        Bug (2026-08-17 audit): previously ``_mark_auth_failure`` only
        set ``_disabled_until`` (read by ``_get_obj``), but the historical
        fetcher's SmartAPIRateLimiter was never informed — so after an
        AG8001 the option-chain stayed silent for 5 min while the fetcher
        kept firing at 1.0s pace and either got its own AG8001 or
        competed for the same broken session.
        """
        self._disabled_until = time.time() + self._auth_cooldown_sec
        rl = getattr(self._fetcher, "_rate_limiter", None)
        if rl is not None:
            rl.set_cooldown(float(self._auth_cooldown_sec))
        logger.warning(
            f"Angel One option chain disabled for {self._auth_cooldown_sec}s due to auth failure: {reason}"
        )

    def _mark_rate_limited(self, result, where: str) -> bool:
        """Detect AB1021/AB1020/429 in an API response and propagate a
        20s global cooldown to the shared SmartAPIRateLimiter.

        Returns True iff the response looks rate-limited.  Callers MUST
        skip fallbacks when this returns True — re-trying within
        milliseconds is what triggered the SDK's 131-second urllib3 retry
        cascade (documented in commit fbd9ddd) before August 2026.

        Bug (2026-08-17 audit): ``discover_contracts`` only inspected
        responses for ``AG8001`` ("invalid token") and silently bailed
        on ``AB1021`` ("too many requests") without setting any
        cooldown. Every scan-cycle retry pattern burned through the
        retry budget until the Angel One endpoint itself cooled down.
        """
        if not result or not isinstance(result, dict):
            return False
        if result.get("status"):
            return False
        code = str(result.get("errorcode") or result.get("errorCode") or "")
        msg = str(result.get("message", "") or "")
        is_rl = (
            code in ("AB1021", "AB1020")
            or "too many requests" in msg.lower()
            or "exceeding access rate" in msg.lower()
            or "access denied" in msg.lower()
        )
        if is_rl:
            rl = getattr(self._fetcher, "_rate_limiter", None)
            if rl is not None:
                rl.set_cooldown(20.0)
            logger.warning(
                f"Angel One option-chain rate-limited in {where} "
                f"(code={code or 'unknown'}, msg={msg[:80]}); "
                f"propagated 20s global cooldown"
            )
        return is_rl

    def _rate_limit(
        self,
        priority: PriorityTier = PriorityTier.P3_HEALTH_EVALUATION,
        timeout: float = 10.0,
    ) -> bool:
        """Gate every option-chain API call through the shared
        PrioritizedTokenBucketLimiter (or legacy SmartAPIRateLimiter).

        All option-chain requests (searchScrip, getMarketData, ltpData, optionGreek)
        map to EndpointCategory.QUOTES (Angel One 10.0 req/s quota capped at 8.5 req/s).

        Args:
            priority: PriorityTier (P1 to P4). Default P3_HEALTH_EVALUATION.
            timeout: Maximum wait time in seconds. Default 10.0s.

        Returns:
            bool: True if rate limit token acquired; False on timeout.
        """
        rl = getattr(self._fetcher, "_rate_limiter", None) or getattr(self._fetcher, "rate_limiter", None)
        if rl is not None:
            if hasattr(rl, "acquire"):
                return bool(rl.acquire(EndpointCategory.QUOTES, priority=priority, timeout=timeout))
            elif hasattr(rl, "wait"):
                rl.wait()
                return True

        # Standalone fallback pacer for test fixtures without _rate_limiter
        sleep_dur = 0.0
        lock = getattr(self, "_oi_lock", None)
        if lock is not None:
            with lock:
                now = time.time()
                elapsed = now - self._last_call
                if elapsed < self._min_interval:
                    sleep_dur = self._min_interval - elapsed
                    self._last_call = now + sleep_dur
                else:
                    self._last_call = now
        else:
            now = time.time()
            elapsed = now - self._last_call
            if elapsed < self._min_interval:
                sleep_dur = self._min_interval - elapsed
                self._last_call = now + sleep_dur
            else:
                self._last_call = now

        if sleep_dur > 0:
            if sleep_dur > timeout:
                return False
            time.sleep(sleep_dur)
        return True

    def _get_obj(self):
        """Get authenticated SmartConnect object."""
        if self._is_temporarily_disabled():
            return None
        if not self._fetcher._ensure_connected():
            return None
        return self._fetcher._obj

    # ------------------------------------------------------------------
    # Contract discovery
    # ------------------------------------------------------------------

    def discover_contracts(
        self,
        symbol: str,
        expiry_date: str = None,
        strikes_around_atm: int = 10,
        spot_price: float = None,
        priority: PriorityTier = PriorityTier.P3_HEALTH_EVALUATION,
    ) -> List[Dict]:
        """
        Discover NFO option contracts via searchScrip.

        Args:
            symbol: e.g. "NIFTY 50"
            expiry_date: "YYYY-MM-DD" or None for nearest expiry
            strikes_around_atm: number of strikes above+below ATM
            spot_price: current spot price for ATM calculation

        Returns:
            List of {"tradingsymbol", "symboltoken", "strike", "option_type", "expiry"}
        """
        underlying = self.UNDERLYING_MAP.get(symbol, "NIFTY")
        today_str = date.today().isoformat()

        # Check daily cache
        self._ensure_oi_cache_initialized()
        with self._oi_lock:
            self._check_oi_date_roll(today_str)

        # Anti-Cache Poisoning Guard: key by underlying AND expiry to prevent single-expiry queries poisoning full lookups
        cache_key = f"{underlying}:{expiry_date[:10] if expiry_date else 'ALL'}"
        if self._cache_date == today_str and cache_key in self._token_cache:
            contracts = self._token_cache[cache_key]
        elif self._cache_date == today_str and underlying in self._token_cache:
            contracts = self._token_cache[underlying]
        else:
            obj = self._get_obj()
            if not obj:
                return []

            if not self._rate_limit(priority=priority):
                return []
            try:
                # Bug (2026-07-28 audit): use the per-underlying exchange
                # segment (NFO vs BFO) instead of hardcoded "NFO" — SENSEX
                # options trade on BFO, so searchScrip("NFO", "SENSEX")
                # returned empty and every SENSEX signal was dropped.
                seg = self._exchange_for(underlying)

                # Bug (2026-08-14 audit): Angel One tradingsymbols use the
                # DD-MON-YY format: NIFTY18AUG2624400CE (Aug 18 2026, 24400).
                # searchScrip does prefix-matching, so "NIFTY" matches both
                # NIFTY and NIFTYNXT50 (7120 contaminating results).
                # Fix: build a date-specific query from the expiry date to
                # narrow the search (e.g. "NIFTY18AUG" for Aug 18 expiry).
                # Falls back to bare underlying if no expiry is available.
                search_query = underlying
                if expiry_date:
                    try:
                        from datetime import datetime as _dt
                        exp_dt = _dt.strptime(expiry_date[:10], "%Y-%m-%d")
                        seg = self._exchange_for(underlying)
                        if seg == "BFO":
                            # BSE F&O (SENSEX):
                            # Weekly options use: {UNDERLYING}{YY}{M}{DD} (e.g. SENSEX26910 for 10-Sep-2026)
                            # Monthly options use: {UNDERLYING}{YY}{MON} (e.g. SENSEX26SEP for 24-Sep-2026)
                            yy = f"{exp_dt.year % 100:02d}"
                            mon = exp_dt.strftime("%b").upper()
                            month_codes = {
                                1: "1", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6",
                                7: "7", 8: "8", 9: "9", 10: "O", 11: "N", 12: "D"
                            }
                            m_code = month_codes.get(exp_dt.month, str(exp_dt.month))
                            dd = f"{exp_dt.day:02d}"

                            is_monthly = False
                            try:
                                from prometheus.utils.indian_market import get_monthly_expiry, _resolve_weekly_expiry_day_name
                                exp_day_name = _resolve_weekly_expiry_day_name(underlying, on_date=exp_dt.date())
                                m_exp = get_monthly_expiry(exp_dt.year, exp_dt.month, exp_day_name)
                                is_monthly = (exp_dt.date() == m_exp)
                            except Exception:
                                pass

                            if is_monthly:
                                search_query = f"{underlying}{yy}{mon}"
                            else:
                                search_query = f"{underlying}{yy}{m_code}{dd}"
                        else:
                            # NFO uses DD-MON-YY format: NIFTY26AUG2624400CE
                            dd = f"{exp_dt.day:02d}"
                            mon = exp_dt.strftime("%b").upper()
                            search_query = f"{underlying}{dd}{mon}"
                    except Exception:
                        pass

                result = obj.searchScrip(seg, search_query)
                # Bug (2026-08-17 audit): if the FIRST searchScrip tripped
                # AB1021, do NOT immediately fire the fallback — that
                # would double the rate-limit window. The shared limiter
                # has now set a 20s global cooldown; bail this call so
                # other workers / symbols take the wait too.
                if self._mark_rate_limited(result, f"searchScrip('{seg}', '{search_query}')"):
                    return []

                if not result or not result.get("data"):
                    # Fallback ONLY when the first call returned no data
                    # due to a tradingsymbol format mismatch.
                    # If BFO weekly failed, try BFO monthly before bare underlying.
                    if seg == "BFO" and search_query != f"{underlying}{yy}{mon}":
                        monthly_query = f"{underlying}{yy}{mon}"
                        if not self._rate_limit(priority=priority):
                            return []
                        result = obj.searchScrip(seg, monthly_query)
                        if self._mark_rate_limited(result, f"searchScrip_bfo_monthly('{seg}', '{monthly_query}')"):
                            return []

                    if (not result or not result.get("data")) and search_query != underlying:
                        if not self._rate_limit(priority=priority):
                            return []
                        result = obj.searchScrip(seg, underlying)
                        if self._mark_rate_limited(result, f"searchScrip_fallback('{seg}', '{underlying}')"):
                            return []

                if not result or not result.get("data"):
                    msg = str(result.get("message", "")) if isinstance(result, dict) else ""
                    code = str(result.get("errorCode", "")) if isinstance(result, dict) else ""
                    if code == "AG8001" or "invalid token" in msg.lower():
                        self._mark_auth_failure(msg or code or "Invalid Token")
                    logger.warning(f"searchScrip returned no data for {underlying} on {seg}")
                    return []

                raw_contracts = result["data"]

                # Post-filter: keep ONLY contracts whose tradingsymbol
                # starts with the exact underlying followed by a digit
                # (the day code). This rejects prefix collisions like
                # NIFTYNXT50 when searching for NIFTY.
                contracts = [
                    c for c in raw_contracts
                    if c.get("tradingsymbol", "").startswith(underlying)
                    and len(c.get("tradingsymbol", "")) > len(underlying)
                    and c["tradingsymbol"][len(underlying)].isdigit()
                ]

                self._token_cache[cache_key] = contracts
                if not expiry_date:
                    self._token_cache[underlying] = contracts
                self._cache_date = today_str
                logger.info(
                    f"Angel One: discovered {len(contracts)} {seg} contracts "
                    f"for {underlying} (raw={len(raw_contracts)}, "
                    f"query={search_query})"
                )
            except Exception as e:
                if "invalid token" in str(e).lower() or "AG8001" in str(e):
                    self._mark_auth_failure(str(e))
                logger.error(f"Angel One searchScrip error: {e}")
                return []

        # Filter contracts
        candidates = []
        for c in contracts:
            ts = c.get("tradingsymbol", "")
            token = c.get("symboltoken", "")

            # Parse tradingsymbol to extract strike/type/expiry
            parsed = self._parse_tradingsymbol(ts, underlying)
            if not parsed:
                continue

            # Filter by option type (skip futures)
            if parsed["option_type"] not in ("CE", "PE"):
                continue

            # Filter by strike range around ATM
            if spot_price and spot_price > 0:
                from prometheus.utils.indian_market import get_strike_interval
                interval = get_strike_interval(symbol)
                atm = round(spot_price / interval) * interval
                strike_range = strikes_around_atm * interval
                if abs(parsed["strike"] - atm) > strike_range:
                    continue

            candidates.append({
                "tradingsymbol": ts,
                "symboltoken": token,
                "strike": parsed["strike"],
                "option_type": parsed["option_type"],
                "expiry": parsed.get("expiry_str", ""),
            })

        # Primary: requested expiry only
        if expiry_date:
            filtered = [c for c in candidates if c.get("expiry") == expiry_date]
            if filtered:
                return filtered

            # Fallback: nearest available expiry to avoid empty chain due stale calendar mapping
            today_iso = date.today().isoformat()
            expiries = sorted({c.get("expiry", "") for c in candidates if c.get("expiry", "")})
            future_expiries = [e for e in expiries if e >= today_iso]
            chosen = future_expiries[0] if future_expiries else (expiries[0] if expiries else "")
            if chosen:
                # Plausibility check: don't silently jump to an expiry > 4 days away from requested!
                # E.g. jumping from weekly 10-SEP to monthly 24-SEP (14 days away) fetched
                # Rs 826 / Rs 640 monthly prices instead of Rs 181 / Rs 92 weekly prices.
                try:
                    from datetime import datetime as _dt
                    req_d = _dt.strptime(expiry_date[:10], "%Y-%m-%d").date()
                    chosen_d = _dt.strptime(chosen[:10], "%Y-%m-%d").date()
                    if abs((chosen_d - req_d).days) > 4:
                        logger.error(
                            f"Angel One: requested expiry {expiry_date} for {symbol} not found; "
                            f"nearest available {chosen} is {abs((chosen_d - req_d).days)} days away "
                            f"(exceeds 4-day threshold). Refusing silent fallback to prevent price distortion."
                        )
                        return []
                except Exception:
                    pass
                fallback = [c for c in candidates if c.get("expiry") == chosen]
                if fallback:
                    logger.warning(
                        f"Angel One: requested expiry {expiry_date} unavailable for {symbol}; "
                        f"using nearest {chosen}"
                    )
                    return fallback

        return candidates

    def _parse_tradingsymbol(self, ts: str, underlying: str) -> Optional[Dict]:
        """
        Parse Angel One tradingsymbol to extract strike, option_type, expiry.

        Angel One searchScrip returns tradingsymbols in DD-MON-YY format:
            {SYMBOL}{DD}{MON}{YY}{STRIKE}{CE/PE}
            e.g. NIFTY18AUG2624400CE  -> Aug 18, 2026, strike 24400

        This is DIFFERENT from Kite's format (YY-MON-strike for monthly,
        YY-M-DD-strike for weekly). We try the Angel One format first
        (since this parser only processes searchScrip data), then fall
        back to the Kite formats for compatibility.

        Bug (2026-08-14 audit): the previous parser only handled Kite
        formats, so Angel One's `NIFTY18AUG2624400CE` was parsed as
        YY=18 MON=AUG strike=2624400 (absurd) -> filtered by ATM range
        -> get_real_premium returned None -> ALL NIFTY signals dropped
        since July 28 when the Live LTP Required gate was added.
        """
        try:
            from prometheus.utils.indian_market import (
                get_monthly_expiry, _resolve_weekly_expiry_day_name,
            )
            suffix = ts[len(underlying):]
            if not suffix:
                return None

            # Match option type at end
            if suffix.endswith("CE"):
                option_type = "CE"
                suffix = suffix[:-2]
            elif suffix.endswith("PE"):
                option_type = "PE"
                suffix = suffix[:-2]
            else:
                return None  # futures or unknown

            # ── Angel One format (primary): DD + 3-letter MON + YY + strike ──
            # e.g. "18AUG2624400" → DD=18, MON=AUG, YY=26, strike=24400
            # Plausibility guard: the same regex matches Kite-format symbols
            # (e.g. BANKNIFTY "26JUL56900" → DD=26, MON=JUL, YY=56, strike=900
            # which is year 2056, absurd). We accept the Angel One parse ONLY
            # if the derived year is within ±3 of now, day is 1-31, and strike
            # is > 100. Otherwise fall through to the Kite parser.
            m = re.match(r'^(\d{2})([A-Z]{3})(\d{2})(\d+)$', suffix)
            if m:
                dd_str, mon_str, yy_str, strike_str = m.groups()
                ao_year = 2000 + int(yy_str)
                ao_day = int(dd_str)
                ao_strike = float(strike_str)
                now_year = datetime.now().year
                if (1 <= ao_day <= 31
                        and abs(ao_year - now_year) <= 3
                        and ao_strike > 100):
                    expiry_str = ""
                    try:
                        month = datetime.strptime(mon_str, "%b").month
                        expiry_dt = date(ao_year, month, ao_day)
                        expiry_str = expiry_dt.strftime("%Y-%m-%d")
                    except Exception:
                        pass
                    return {"strike": ao_strike, "option_type": option_type,
                            "expiry_str": expiry_str}

            # ── Kite monthly format (fallback): YY + 3-letter MON + strike ──
            # e.g. "26JUL56900" → YY=26, MON=JUL, strike=56900
            # Also supports DD + 3-letter MON + strike (e.g. "27OCT54200" where 27 is the monthly expiry day)
            m = re.match(r'^(\d{2})([A-Z]{3})(\d+)$', suffix)
            if m:
                yy_str, mon_str, strike_str = m.groups()
                strike = float(strike_str)
                expiry_str = ""
                try:
                    val_2digit = int(yy_str)
                    now_year = datetime.now().year
                    month = datetime.strptime(mon_str, "%b").month
                    expiry_weekday = _resolve_weekly_expiry_day_name(
                        underlying, on_date=date(now_year, month, 15),
                    )
                    # Anti-Collision Guard: 2-digit prefix in Kite monthly format is strictly 2-digit year (e.g. 26=2026, 27=2027)
                    if 20 <= val_2digit <= 40:
                        year = 2000 + val_2digit
                        expiry_dt = get_monthly_expiry(year, month, expiry_weekday)
                    else:
                        monthly_curr = get_monthly_expiry(now_year, month, expiry_weekday)
                        expiry_dt = monthly_curr
                    expiry_str = expiry_dt.strftime("%Y-%m-%d")
                except Exception:
                    pass
                return {"strike": strike, "option_type": option_type,
                        "expiry_str": expiry_str}

            # ── Kite weekly format: YY + single-char M + DD + strike ──
            # M is 1-9 (Jan-Sep), O (Oct), N (Nov), D (Dec)
            month_map = {
                "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6,
                "7": 7, "8": 8, "9": 9, "O": 10, "N": 11, "D": 12,
            }
            m = re.match(r'^(\d{2})([1-9OND])(\d{2})(\d+)$', suffix)
            if m:
                yy_str, m_char, dd_str, strike_str = m.groups()
                strike = float(strike_str)
                expiry_str = ""
                try:
                    year = 2000 + int(yy_str)
                    month = month_map[m_char]
                    day = int(dd_str)
                    expiry_dt = date(year, month, day)
                    expiry_str = expiry_dt.strftime("%Y-%m-%d")
                except Exception:
                    pass
                return {"strike": strike, "option_type": option_type,
                        "expiry_str": expiry_str}

            return None
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Market data (LTP, OI, bid/ask)
    # ------------------------------------------------------------------

    def fetch_market_data(
        self,
        contracts: List[Dict],
        underlying: str = None,
        trading_date: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Batch-fetch market data for a list of contracts.

        Uses getMarketData("FULL", ...) in batches of 50.
        Returns DataFrame with: tradingsymbol, ltp, bid, ask, volume, oi, oi_change, delta_oi

        Bug (2026-07-28 audit): ``underlying`` resolves the exchange segment
        (NFO vs BFO). When omitted, falls back to "NFO" (legacy behavior) —
        but callers passing SENSEX contracts MUST set ``underlying="SENSEX"``
        so the request ships on BFO and not the wrong NSE F&O segment.
        """
        obj = self._get_obj()
        if not obj or not contracts:
            return pd.DataFrame()

        # Bug (2026-07-28 audit): resolve segment from underlying, default NFO.
        seg = self._exchange_for(underlying) if underlying else "NFO"

        tokens = [c["symboltoken"] for c in contracts]
        token_map = {c["symboltoken"]: c for c in contracts}
        results = []

        # Batch in groups of 50
        batch_size = 50
        for i in range(0, len(tokens), batch_size):
            batch = tokens[i:i + batch_size]
            self._rate_limit()
            try:
                # Bug (2026-07-28 audit): route BSE-listed contracts
                # (SENSEX) on BFO instead of hardcoding "NFO".
                response = obj.getMarketData("FULL", {seg: batch})
                # Bug (2026-08-17 audit): detect AB1021 on getMarketData
                # — bail this batch and let the shared cooldown govern
                # subsequent fetches across all symbols.
                if self._mark_rate_limited(response, f"getMarketData({seg}, batch={i})"):
                    # Stop the loop; remaining batches will hit the
                    # shared cooldown automatically and clear in ~20s.
                    break
                if response and response.get("status") and response.get("data"):
                    fetched = response["data"].get("fetched", [])
                    for item in fetched:
                        token = str(item.get("symbolToken", ""))
                        contract = token_map.get(token, {})
                        tsym = contract.get("tradingsymbol", "") or str(item.get("tradingSymbol", ""))
                        cur_oi = int(item.get("opnInterest", 0) or 0)
                        cur_vol = int(item.get("tradeVolume", 0) or 0)
                        snap = self._update_oi_snapshot(
                            token=token,
                            tradingsymbol=tsym,
                            current_oi=cur_oi,
                            volume=cur_vol,
                            trading_date=trading_date,
                        )
                        results.append({
                            "tradingsymbol": tsym,
                            "symboltoken": token,
                            "strike": contract.get("strike", 0),
                            "option_type": contract.get("option_type", ""),
                            "expiry": contract.get("expiry", ""),
                            "ltp": float(item.get("ltp", 0)),
                            "open": float(item.get("open", 0)),
                            "high": float(item.get("high", 0)),
                            "low": float(item.get("low", 0)),
                            "close": float(item.get("close", 0)),
                            "volume": int(item.get("tradeVolume", 0) or 0),
                            "oi": cur_oi,
                            "oi_change": snap.delta_oi_session,
                            "delta_oi": snap.delta_oi_poll,
                            "delta_volume": snap.delta_volume_poll,
                            "bid": float(item.get("bestBidPrice", 0) or 0),
                            "ask": float(item.get("bestAskPrice", 0) or 0),
                            "underlying": float(item.get("ltp", 0)),
                        })
            except Exception as e:
                logger.warning(f"Angel One getMarketData error (batch {i}): {e}")

        if not results:
            return pd.DataFrame()

        return pd.DataFrame(results)

    # ------------------------------------------------------------------
    # Greeks
    # ------------------------------------------------------------------

    def fetch_greeks(self, contracts: List[Dict]) -> Dict[str, Dict]:
        """
        Fetch option Greeks from Angel One for a list of contracts.

        Returns dict keyed by tradingsymbol: {delta, gamma, theta, vega, iv}
        """
        obj = self._get_obj()
        if not obj:
            return {}

        greeks_map = {}
        for c in contracts:
            self._rate_limit()
            try:
                # Format expirydate to uppercase DDMMMYYYY (e.g. 10SEP2026) for Angel One SmartAPI
                raw_c_exp = c.get("expiry")
                if isinstance(raw_c_exp, (date, datetime)):
                    formatted_exp = raw_c_exp.strftime("%d%b%Y").upper()
                else:
                    raw_exp = str(raw_c_exp or "")
                    formatted_exp = raw_exp
                    if "-" in raw_exp:
                        try:
                            formatted_exp = datetime.strptime(raw_exp[:10], "%Y-%m-%d").strftime("%d%b%Y").upper()
                        except Exception:
                            pass
                    else:
                        formatted_exp = raw_exp.upper()

                # Resolve underlying root name (e.g. NIFTY, BANKNIFTY, SENSEX)
                underlying_name = c.get("underlying") or c.get("name") or ""
                if not underlying_name and c.get("tradingsymbol"):
                    # fallback from tradingsymbol prefix
                    for prefix in ["MIDCPNIFTY", "FINNIFTY", "BANKNIFTY", "NIFTY", "SENSEX"]:
                        if c["tradingsymbol"].startswith(prefix):
                            underlying_name = prefix
                            break
                if underlying_name in self.UNDERLYING_MAP:
                    underlying_name = self.UNDERLYING_MAP[underlying_name]

                params = {
                    "name": underlying_name or c.get("tradingsymbol", ""),
                    "expirydate": formatted_exp,
                    "strikeprice": str(c.get("strike", "")),
                    "optiontype": c.get("option_type", ""),
                }
                result = obj.optionGreek(params)
                if isinstance(result, list) and len(result) > 0:
                    result = result[0]
                if isinstance(result, dict) and result.get("status") and result.get("data"):
                    data = result["data"]
                    if isinstance(data, list) and len(data) > 0:
                        data = data[0]
                    if isinstance(data, dict):
                        greeks_map[c["tradingsymbol"]] = {
                            "delta": float(data.get("delta", 0) or 0),
                            "gamma": float(data.get("gamma", 0) or 0),
                            "theta": float(data.get("theta", 0) or 0),
                            "vega": float(data.get("vega", 0) or 0),
                            "iv": float(data.get("impliedVolatility", 0) or 0),
                        }
            except Exception as e:
                logger.debug(f"Angel One optionGreek error for {c.get('tradingsymbol')}: {e}")

        return greeks_map

    # ------------------------------------------------------------------
    # Master: get full option chain
    # ------------------------------------------------------------------

    def get_option_chain(
        self,
        symbol: str,
        spot_price: float = None,
        expiry_date: str = None,
        strikes_around_atm: int = 10,
        include_greeks: bool = False,
    ) -> pd.DataFrame:
        """
        Get full option chain with market data (and optionally Greeks).

        Returns DataFrame with columns matching OI Analyzer format:
        [option_type, strike, expiry, oi, oi_change, volume, iv, ltp, bid, ask, underlying]
        Plus optionally: delta, gamma, theta, vega
        """
        # Get nearest expiry if not specified
        if not expiry_date:
            from prometheus.utils.indian_market import get_expiry_date
            exp = get_expiry_date(symbol)
            expiry_date = exp.isoformat() if exp else None

        # Discover contracts
        contracts = self.discover_contracts(
            symbol, expiry_date, strikes_around_atm, spot_price
        )
        if not contracts:
            logger.warning(f"Angel One: no contracts found for {symbol}")
            return pd.DataFrame()

        # Fetch market data
        # Bug (2026-07-28 audit): pass the underlying so the exchange
        # segment (NFO vs BFO) is routed correctly — SENSEX contracts
        # ship on BFO, others on NFO. Without this, every SENSEX option
        # chain fetch went to NFO and returned empty.
        underlying = self.UNDERLYING_MAP.get(symbol, "NIFTY")
        df = self.fetch_market_data(contracts, underlying=underlying)
        if df.empty:
            return df

        # Set underlying to spot price
        if spot_price:
            df["underlying"] = spot_price

        # Optionally fetch Greeks (expensive: 1 API call per contract)
        if include_greeks and len(contracts) <= 40:
            greeks = self.fetch_greeks(contracts)
            for col in ["delta", "gamma", "theta", "vega", "iv_greek"]:
                df[col] = 0.0
            for idx, row in df.iterrows():
                ts = row.get("tradingsymbol", "")
                if ts in greeks:
                    g = greeks[ts]
                    df.at[idx, "delta"] = g["delta"]
                    df.at[idx, "gamma"] = g["gamma"]
                    df.at[idx, "theta"] = g["theta"]
                    df.at[idx, "vega"] = g["vega"]
                    if g["iv"] > 0:
                        df.at[idx, "iv"] = g["iv"]

        logger.info(
            f"Angel One option chain: {symbol}, {len(df)} contracts, "
            f"spot={spot_price}, expiry={expiry_date}"
        )
        return df

    # ------------------------------------------------------------------
    # Single-contract lookup (for paper trading)
    # ------------------------------------------------------------------

    def get_real_premium(
        self,
        symbol: str,
        strike: float,
        option_type: str,
        expiry: str = None,
        spot_price: float = None,
        priority: PriorityTier = PriorityTier.P2_POSITION_MONITOR,
        include_greeks: bool = False,
    ) -> Optional[Dict]:
        """
        Get real premium for a single option contract via BatchMarketDataEngine.

        Coalesces market data queries into <=50 token getMarketData("FULL") batches,
        extracting LTP, bid, ask, spread, OI, and volume in a single network call.
        Eliminates the legacy redundant ltpData round-trip.
        """
        # Find the contract token
        contracts = self.discover_contracts(
            symbol, expiry_date=expiry, strikes_around_atm=20, spot_price=spot_price, priority=priority
        )

        # If expiry is None, filter to the nearest available expiry to avoid matching longer-dated contracts
        if not expiry and contracts:
            expiries = sorted({c.get("expiry", "") for c in contracts if c.get("expiry", "")})
            today_iso = date.today().isoformat()
            future_expiries = [e for e in expiries if e >= today_iso]
            nearest_expiry = future_expiries[0] if future_expiries else (expiries[0] if expiries else None)
            if nearest_expiry:
                contracts = [c for c in contracts if c.get("expiry") == nearest_expiry]

        # Find exact match
        target = None
        for c in contracts:
            if c["strike"] == strike and c["option_type"] == option_type:
                target = c
                break

        if not target:
            # Try closest strike
            for c in contracts:
                if abs(c["strike"] - strike) < 1 and c["option_type"] == option_type:
                    target = c
                    break

        if not target:
            return None

        underlying = self.UNDERLYING_MAP.get(symbol, "NIFTY")
        seg = self._exchange_for(underlying)
        token = str(target.get("symboltoken", ""))
        tradingsymbol = str(target.get("tradingsymbol", ""))

        # 1. Primary path: Query market data via BatchMarketDataEngine
        batch_engine = self._get_batch_engine()
        quote = None
        if batch_engine is not None:
            batch_req = [{"exchange": seg, "tradingsymbol": tradingsymbol, "symboltoken": token}]
            batch_results = batch_engine.get_quotes_batch(batch_req, priority=priority)
            quote = batch_results.get(token)

        # 2. Defensive extraction with legacy fallback for test fixture backward compatibility
        ltp = float(quote.get("ltp", 0.0)) if quote else 0.0
        bid = float(quote.get("bid", 0.0)) if quote else 0.0
        ask = float(quote.get("ask", 0.0)) if quote else 0.0
        raw_oi = int(quote.get("open_interest", 0)) if quote else 0
        volume = int(quote.get("volume", 0)) if quote else 0

        # If batch quote returned zero LTP (e.g. mock test fixture that only implements ltpData or omits ltp from market_data_responses),
        # fall back to direct ltpData to preserve 100% test compatibility.
        if ltp <= 0.0:
            obj = self._get_obj()
            if not obj or not self._rate_limit(priority=priority):
                return None
            try:
                res = obj.ltpData(seg, tradingsymbol, token)
                if self._mark_rate_limited(res, f"ltpData({seg}, {tradingsymbol})"):
                    return None
                if res and res.get("status") and res.get("data"):
                    ltp = float(res["data"].get("ltp", 0.0) or 0.0)
            except Exception:
                pass

        if ltp <= 0.0:
            return None

        # If batch_engine was not available and raw_oi/volume/bid/ask are still 0,
        # try getMarketData directly (legacy fallback)
        if batch_engine is None or (bid == 0.0 and ask == 0.0 and raw_oi == 0):
            obj = self._get_obj()
            if obj and self._rate_limit(priority=priority):
                try:
                    full = obj.getMarketData("FULL", {seg: [token]})
                    if not self._mark_rate_limited(full, f"getMarketData({seg}, {tradingsymbol})"):
                        if full and full.get("data", {}).get("fetched"):
                            f = full["data"]["fetched"][0]
                            bid = float(f.get("bestBidPrice", 0) or 0)
                            ask = float(f.get("bestAskPrice", 0) or 0)
                            raw_oi = int(f.get("opnInterest", 0) or 0)
                            volume = int(f.get("tradeVolume", 0) or 0)
                except Exception:
                    pass

        # 3. Update in-memory Open Interest snapshot & deltas
        snap = self._update_oi_snapshot(
            token=token,
            tradingsymbol=tradingsymbol,
            current_oi=raw_oi,
            volume=volume,
        )

        premium = {
            "ltp": ltp,
            "bid": bid,
            "ask": ask,
            "spread": max(0.0, ask - bid) if (ask > 0 and bid > 0) else 0.0,
            "tradingsymbol": tradingsymbol,
            "symboltoken": token,
            "oi": raw_oi,
            "oi_change": snap.delta_oi_session,
            "delta_oi": snap.delta_oi_poll,
            "delta_volume": snap.delta_volume_poll,
            "volume": volume,
            "delta": 0.0,
            "gamma": 0.0,
            "theta": 0.0,
            "vega": 0.0,
            "iv": 0.0,
        }

        # 4. Optional Greek evaluation (only when explicitly requested)
        if include_greeks:
            if seg == "BFO" or underlying == "SENSEX" or symbol == "SENSEX":
                logger.debug(f"Angel One: optionGreek skipped for BSE/BFO contract {tradingsymbol} (unsupported by SmartAPI)")
            else:
                obj = self._get_obj()
                if obj and self._rate_limit(priority=priority):
                    try:
                        # Format expirydate to uppercase DDMMMYYYY (e.g. 13OCT2026) for Angel One SmartAPI
                        raw_target_exp = expiry if expiry is not None else target.get("expiry", "")
                        if isinstance(raw_target_exp, (date, datetime)):
                            formatted_exp = raw_target_exp.strftime("%d%b%Y").upper()
                        else:
                            raw_exp = str(raw_target_exp or "")
                            formatted_exp = raw_exp
                            if "-" in raw_exp:
                                try:
                                    formatted_exp = datetime.strptime(raw_exp[:10], "%Y-%m-%d").strftime("%d%b%Y").upper()
                                except Exception:
                                    pass
                            else:
                                formatted_exp = raw_exp.upper()

                        # Resolve underlying root name (e.g. NIFTY, BANKNIFTY, SENSEX)
                        underlying_name = target.get("underlying") or target.get("name") or underlying or ""
                        if not underlying_name and tradingsymbol:
                            for prefix in ["MIDCPNIFTY", "FINNIFTY", "BANKNIFTY", "NIFTY", "SENSEX"]:
                                if tradingsymbol.startswith(prefix):
                                    underlying_name = prefix
                                    break
                        if underlying_name in self.UNDERLYING_MAP:
                            underlying_name = self.UNDERLYING_MAP[underlying_name]

                        g_result = obj.optionGreek({
                            "name": underlying_name or "NIFTY",
                            "expirydate": formatted_exp,
                            "strikeprice": str(strike),
                            "optiontype": option_type,
                        })
                        if isinstance(g_result, list) and len(g_result) > 0:
                            g_result = g_result[0]
                        if not self._mark_rate_limited(g_result, f"optionGreek({tradingsymbol})"):
                            if isinstance(g_result, dict) and g_result.get("data"):
                                gd = g_result["data"]
                                if isinstance(gd, list) and len(gd) > 0:
                                    gd = gd[0]
                                if isinstance(gd, dict):
                                    premium["delta"] = float(gd.get("delta", 0.0) or 0.0)
                                    premium["gamma"] = float(gd.get("gamma", 0.0) or 0.0)
                                    premium["theta"] = float(gd.get("theta", 0.0) or 0.0)
                                    premium["vega"] = float(gd.get("vega", 0.0) or 0.0)
                                    premium["iv"] = float(gd.get("impliedVolatility", 0.0) or 0.0)
                    except Exception as e:
                        logger.warning(f"optionGreek failed for {tradingsymbol}: {e}")

        return premium

    def get_ltp_by_token(
        self,
        tradingsymbol: str,
        priority: PriorityTier = PriorityTier.P2_POSITION_MONITOR,
    ) -> Optional[float]:
        """Quick LTP lookup for position monitoring leveraging BatchMarketDataEngine.

        Coalesces with any concurrent position checks within the 25ms debounce window.
        """
        for underlying, contracts in self._token_cache.items():
            for c in contracts:
                if c.get("tradingsymbol") == tradingsymbol:
                    token = str(c.get("symboltoken", ""))
                    if not token:
                        return None
                    seg = self._exchange_for(underlying)

                    # 0. Fast-path: live WebSocket micro-cache (sub-millisecond, zero REST quota)
                    try:
                        from prometheus.data.price_micro_cache import get_shared_micro_cache
                        mc_entry = get_shared_micro_cache().get(token, max_age=1.5)
                        if mc_entry is not None and mc_entry.source == "websocket" and mc_entry.price > 0.0:
                            return float(mc_entry.price)
                    except Exception:
                        pass

                    # 1. Primary path: Batch Market Data Engine
                    batch_engine = self._get_batch_engine()
                    if batch_engine is not None:
                        quotes = batch_engine.get_quotes_batch(
                            [{"exchange": seg, "tradingsymbol": tradingsymbol, "symboltoken": token}],
                            priority=priority,
                        )
                        if token in quotes and quotes[token].get("ltp", 0.0) > 0.0:
                            return float(quotes[token]["ltp"])

                    # 2. Defensive fallback for test fixtures without BatchMarketDataEngine
                    obj = self._get_obj()
                    if not obj or not self._rate_limit(priority=priority):
                        return None
                    try:
                        result = obj.ltpData(seg, tradingsymbol, token)
                        if self._mark_rate_limited(result, f"ltpData({seg}, {tradingsymbol})"):
                            return None
                        if result and result.get("data"):
                            return float(result["data"].get("ltp", 0.0) or 0.0)
                    except Exception:
                        pass
                    return None
        return None


# ============================================================================
# Factory
# ============================================================================

def create_angelone_option_chain(fetcher: Optional[Any] = None) -> Optional[AngelOneOptionChain]:
    """Create option chain wrapper, reusing an existing AngelOneFetcher when provided."""
    try:
        if fetcher is None:
            from prometheus.data.angelone_fetcher import create_angelone_fetcher
            fetcher = create_angelone_fetcher()
        if fetcher is None:
            return None
        return AngelOneOptionChain(fetcher)
    except Exception as e:
        logger.warning(f"Angel One option chain init failed: {e}")
        return None
