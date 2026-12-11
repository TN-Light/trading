# ============================================================================
# PROMETHEUS — Angel One SmartAPI Data Fetcher
# ============================================================================
"""
Fetches historical candle data from Angel One SmartAPI.
Supports 5min/15min intraday data up to ~5 years back.
Used for intraday backtesting with much larger sample than yfinance (60d).

Rate-limit strategy (Aug 2026):
  Angel One enforces ~3 req/sec and 180 req/min on getCandleData.
  The SmartAPI SDK has its own internal urllib3 retry that escalates to
  131-second waits on HTTP 429.  To prevent that cascade we:
    1. Gate every API call through a thread-safe SmartAPIRateLimiter
       (token-bucket style, 1.0s minimum between calls).
    2. On AB1021 / 429, set a global cooldown timestamp that ALL threads
       respect before their next attempt.
    3. Suppress the SDK's internal retry count so control returns to our
       code quickly on failure.
    4. Use aggressive backoff (5s / 10s / 20s) and fail after 3 retries
       per chunk — then fall back to yfinance in the DataEngine layer.
"""

import pandas as pd
import time
import threading
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, Union

from prometheus.utils.logger import logger
from prometheus.data.rate_limiter import (
    PrioritizedTokenBucketLimiter,
    SmartAPIRateLimiter,
    EndpointCategory,
    PriorityTier,
)


class AngelOneFetcher:
    """Angel One SmartAPI historical data fetcher."""

    # Angel One symbol tokens for NSE indices
    INDEX_TOKENS = {
        "NIFTY 50": "99926000",
        "NIFTY BANK": "99926009",
        "SENSEX": "99919000",       # BSE
        "NIFTY FIN SERVICE": "99926037",
        "NIFTY MIDCAP SELECT": "99926074",
        "INDIA VIX": "99926017",
    }

    # Angel One symbol tokens for NSE equities (F&O stocks)
    STOCK_TOKENS = {
        "HDFCBANK": "1333",
        "RELIANCE": "2885",
        "SBIN": "3045",
        "TATAMOTORS": "3456",
        "INFY": "1594",
        "ICICIBANK": "4963",
    }

    # Exchange mapping
    INDEX_EXCHANGES = {
        "NIFTY 50": "NSE",
        "NIFTY BANK": "NSE",
        "SENSEX": "BSE",
        "NIFTY FIN SERVICE": "NSE",
        "NIFTY MIDCAP SELECT": "NSE",
        "INDIA VIX": "NSE",
    }

    # Interval mapping
    INTERVAL_MAP = {
        "5minute": "FIVE_MINUTE",
        "5m": "FIVE_MINUTE",
        "15minute": "FIFTEEN_MINUTE",
        "15m": "FIFTEEN_MINUTE",
        "60minute": "ONE_HOUR",
        "1h": "ONE_HOUR",
        "day": "ONE_DAY",
        "1d": "ONE_DAY",
    }

    # Max candles per request (Angel One limit ~2000)
    MAX_CANDLES_PER_REQUEST = 2000

    # Candles per day by interval (approx, 9:15 to 15:30)
    CANDLES_PER_DAY = {
        "FIVE_MINUTE": 75,
        "FIFTEEN_MINUTE": 25,
        "ONE_HOUR": 7,
        "ONE_DAY": 1,
    }

    def __init__(
        self,
        api_key: str,
        client_code: str,
        password: str,
        totp_secret: str,
        rate_limiter: Optional[PrioritizedTokenBucketLimiter] = None,
    ):
        self.api_key = api_key
        self.client_code = client_code
        self.password = password
        self.totp_secret = totp_secret
        self._obj = None
        self._auth_token = None
        self._feed_token = None
        self._login_time = None
        self._lock = threading.Lock()
        # Primary prioritized token bucket rate limiter (85% broker ceilings:
        # Historical: 2.5 req/s, Quotes: 8.5 req/s, Orders: 8.5 req/s)
        self.rate_limiter = rate_limiter or PrioritizedTokenBucketLimiter()
        # Backward-compatibility adapter for legacy callers and unit test fixtures
        self._rate_limiter = SmartAPIRateLimiter(delay_between_calls=1.0, limiter=self.rate_limiter)

    def _login(self) -> bool:
        """Login to Angel One SmartAPI with TOTP."""
        try:
            from SmartApi import SmartConnect
            import pyotp

            totp = pyotp.TOTP(self.totp_secret).now()
            self._obj = SmartConnect(api_key=self.api_key)

            # ── Suppress SDK internal urllib3 retries ──────────────────
            # The SDK's HTTP session uses urllib3 Retry with aggressive
            # escalation (up to 131s waits on 429).  We override it so
            # control returns to OUR retry loop on the first failure.
            try:
                from requests.adapters import HTTPAdapter
                from urllib3.util.retry import Retry

                low_retry = Retry(
                    total=1,                    # 1 retry max inside the SDK
                    backoff_factor=0.5,         # 0.5s between retries
                    status_forcelist=[429, 500, 502, 503, 504],
                    allowed_methods=["GET", "POST"],
                    raise_on_status=False,
                )
                adapter = HTTPAdapter(max_retries=low_retry)
                # SmartConnect stores its session in self._obj.session
                if hasattr(self._obj, 'session'):
                    self._obj.session.mount("https://", adapter)
                    self._obj.session.mount("http://", adapter)
                    logger.debug("Angel One: SDK internal retries capped at 1")
                # Some SDK versions use requestInstance / _session
                elif hasattr(self._obj, 'requestInstance'):
                    sess = getattr(self._obj.requestInstance, 'session', None) or \
                           getattr(self._obj.requestInstance, 's', None)
                    if sess:
                        sess.mount("https://", adapter)
                        sess.mount("http://", adapter)
                        logger.debug("Angel One: SDK internal retries capped at 1 (requestInstance)")
            except Exception as e:
                logger.debug(f"Angel One: could not override SDK retries: {e}")

            # Rate limit gate for auth session generation (Priority 1: Immediate)
            self.rate_limiter.acquire(
                endpoint=EndpointCategory.QUOTES,
                priority=PriorityTier.P1_ORDER_EXECUTION,
                timeout=10.0,
            )
            data = self._obj.generateSession(self.client_code, self.password, totp)

            if data.get("status"):
                self._auth_token = data["data"]["jwtToken"]
                self._feed_token = (
                    data["data"].get("feedToken")
                    or (self._obj.getfeedToken() if hasattr(self._obj, "getfeedToken") else None)
                )
                self._login_time = datetime.now()
                logger.info(f"Angel One login successful: {data['data'].get('name', 'unknown')}")
                return True
            else:
                logger.error(f"Angel One login failed: {data}")
                return False
        except Exception as e:
            logger.error(f"Angel One login error: {e}")
            return False

    def get_ws_credentials(self) -> Optional[tuple]:
        """Return (api_key, client_code, auth_token, feed_token) if authenticated."""
        if not self._ensure_connected():
            return None
        feed_tok = getattr(self, "_feed_token", None)
        if not feed_tok and self._obj is not None and hasattr(self._obj, "getfeedToken"):
            try:
                feed_tok = self._obj.getfeedToken()
                self._feed_token = feed_tok
            except Exception:
                feed_tok = None
        if self.api_key and self.client_code and self._auth_token and feed_tok:
            return (self.api_key, self.client_code, self._auth_token, feed_tok)
        return None

    def _ensure_connected(self) -> bool:
        """Ensure we have a valid session (re-login if >6 hours old or date rolled over)."""
        with self._lock:
            now = datetime.now()
            if self._obj is None or self._login_time is None:
                return self._login()
            if (now - self._login_time).total_seconds() > 6 * 3600 or self._login_time.date() != now.date():
                return self._login()
            return True

    @staticmethod
    def _is_rate_limit_error(err_msg: str = "", err_code: str = "") -> bool:
        """Detect SmartAPI or WAF rate-limit responses from codes or exception strings."""
        code_u = str(err_code or "").upper()
        if code_u in ("AB1021", "AB1020"):
            return True
        msg_l = str(err_msg or "").lower()
        return any(
            tok in msg_l
            for tok in (
                "exceeding access rate",
                "access denied",
                "ab1021",
                "ab1020",
                "429",
                "too many requests",
            )
        )

    def _apply_historical_rate_limit_cooldown(self, wait_seconds: float) -> None:
        """Propagate cooldown on EndpointCategory.HISTORICAL across both limiter refs."""
        self.rate_limiter.set_cooldown(wait_seconds, endpoint=EndpointCategory.HISTORICAL)
        self._rate_limiter.set_cooldown(wait_seconds, endpoint=EndpointCategory.HISTORICAL)

    def fetch_historical(
        self,
        symbol: str,
        days: int = 365,
        interval: str = "5minute",
        priority: PriorityTier = PriorityTier.P4_BACKGROUND_SCANNER,
    ) -> pd.DataFrame:
        """
        Fetch historical candle data from Angel One.

        Fetches in 30-day chunks to stay within API limits.
        Returns DataFrame with columns: [timestamp, open, high, low, close, volume]
        """
        if not self._ensure_connected():
            return pd.DataFrame()

        token = self.INDEX_TOKENS.get(symbol) or self.STOCK_TOKENS.get(symbol)
        exchange = self.INDEX_EXCHANGES.get(symbol, "NSE")
        ao_interval = self.INTERVAL_MAP.get(interval)

        if not token:
            logger.error(f"Angel One: unknown symbol '{symbol}'. Known: {list(self.INDEX_TOKENS.keys()) + list(self.STOCK_TOKENS.keys())}")
            return pd.DataFrame()
        if not ao_interval:
            logger.error(f"Angel One: unknown interval '{interval}'. Known: {list(self.INTERVAL_MAP.keys())}")
            return pd.DataFrame()

        # Calculate chunk size (days per request)
        cpd = self.CANDLES_PER_DAY.get(ao_interval, 75)
        days_per_chunk = max(1, self.MAX_CANDLES_PER_REQUEST // cpd)
        # Cap at 30 days per chunk for reliability
        days_per_chunk = min(days_per_chunk, 30)

        end_date = datetime.now()
        # If today is weekend, clamp end_date to previous Friday at 15:30
        if end_date.weekday() == 5:  # Saturday -> Friday
            end_date = end_date.replace(hour=15, minute=30, second=0, microsecond=0) - timedelta(days=1)
        elif end_date.weekday() == 6:  # Sunday -> Friday
            end_date = end_date.replace(hour=15, minute=30, second=0, microsecond=0) - timedelta(days=2)

        start_date = end_date - timedelta(days=days)
        # Skip weekend start dates: align start_date to Monday if it falls on Saturday/Sunday
        if start_date.weekday() == 5:  # Saturday -> Monday
            start_date = (start_date + timedelta(days=2)).replace(hour=9, minute=15, second=0, microsecond=0)
        elif start_date.weekday() == 6:  # Sunday -> Monday
            start_date = (start_date + timedelta(days=1)).replace(hour=9, minute=15, second=0, microsecond=0)

        # Safety: ensure start_date is strictly before end_date
        if start_date >= end_date:
            start_date = end_date - timedelta(days=max(1, days))

        all_candles = []
        chunk_start = start_date
        request_count = 0
        chunk_failed = False

        logger.info(f"Angel One: fetching {symbol} {interval} data from {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')} ({days} days)")

        while chunk_start < end_date:
            chunk_end = min(chunk_start + timedelta(days=days_per_chunk), end_date)

            params = {
                "exchange": exchange,
                "symboltoken": token,
                "interval": ao_interval,
                "fromdate": chunk_start.strftime("%Y-%m-%d 09:15"),
                "todate": chunk_end.strftime("%Y-%m-%d 15:40"),  # F&O extended
            }

            # ── Retry with aggressive backoff for rate limiting ───────
            max_retries = 2
            success = False
            for attempt in range(max_retries):
                try:
                    # Gate through prioritized token bucket (HISTORICAL: 2.5 req/s)
                    acquired = self.rate_limiter.acquire(
                        endpoint=EndpointCategory.HISTORICAL,
                        priority=priority,
                        timeout=16.5,
                    )
                    if not acquired:
                        logger.warning(
                            f"Angel One: HISTORICAL rate-limiter timeout/cooldown active on {symbol}, aborting chunk"
                        )
                        break
                    # Pacing floor across back-to-back getCandleData calls (disabled in 0-delay mocks)
                    rl_legacy = getattr(self, "_rate_limiter", None)
                    if getattr(self.rate_limiter, "delay", 0.0) > 0.0 and getattr(rl_legacy, "delay", 1.0) > 0.0:
                        last_ts = getattr(self, "_last_hist_call_mono", 0.0)
                        gap = time.monotonic() - last_ts
                        if 0.0 <= gap < 0.70:
                            time.sleep(0.70 - gap)
                    self._last_hist_call_mono = time.monotonic()
                    result = self._obj.getCandleData(params)

                    if result and result.get("status") and result.get("data"):
                        candles = result["data"]
                        all_candles.extend(candles)
                        request_count += 1
                        success = True

                        if request_count % 20 == 0:
                            logger.info(f"  ... fetched {len(all_candles)} candles so far ({chunk_start.strftime('%Y-%m-%d')})")
                        break  # Success, exit retry loop

                    # Check for rate limit returned as a dict (status=False, errorcode=AB1021)
                    if result and not result.get("status"):
                        err_code = str(result.get("errorcode", ""))
                        err_msg = str(result.get("message", ""))
                        if self._is_rate_limit_error(err_msg=err_msg, err_code=err_code):
                            if attempt < max_retries - 1:
                                wait = min(1.5 + (1.0 * attempt), 3.0)
                                self._apply_historical_rate_limit_cooldown(wait)
                                logger.warning(
                                    f"Angel One rate limited (AB1021) on {symbol} "
                                    f"at {chunk_start.strftime('%Y-%m-%d')} "
                                    f"(attempt {attempt+1}/{max_retries}), waiting {wait}s..."
                                )
                                time.sleep(wait)
                                continue
                            # Final retry exhausted: leave residual 15s cooldown active so outer callers abort retry storms
                            self._apply_historical_rate_limit_cooldown(15.0)
                            logger.error(
                                f"Angel One: chunk {chunk_start.strftime('%Y-%m-%d')} "
                                f"failed after {max_retries} retries (AB1021)"
                            )
                            break

                    # No data but no error, don't retry
                    break

                except Exception as e:
                    err_msg = str(e)
                    if self._is_rate_limit_error(err_msg=err_msg):
                        if attempt < max_retries - 1:
                            wait = min(1.5 + (1.0 * attempt), 3.0)
                            self._apply_historical_rate_limit_cooldown(wait)
                            logger.warning(
                                f"Angel One rate limited on {symbol} "
                                f"at {chunk_start.strftime('%Y-%m-%d')} "
                                f"(attempt {attempt+1}/{max_retries}), waiting {wait}s..."
                            )
                            time.sleep(wait)
                        else:
                            # Final retry exhausted: keep 15s cooldown active for outer callers
                            self._apply_historical_rate_limit_cooldown(15.0)
                            logger.error(
                                f"Angel One: chunk {chunk_start.strftime('%Y-%m-%d')} "
                                f"failed after {max_retries} retries"
                            )
                            break
                    else:
                        logger.warning(f"Angel One fetch error at {chunk_start.strftime('%Y-%m-%d')}: {e}")
                        time.sleep(1)
                        break  # Non-rate-limit errors don't benefit from retry

            if not success:
                chunk_failed = True
                break

            # Inter-chunk delay — kept at 0.3s (was 1.5s) since the
            # SmartAPIRateLimiter already enforces 0.4s between calls
            # and a 20s cooldown on AB1021. Pre-Aug-17 this was the
            # only throttle and had to be conservative.
            time.sleep(0.3)
            chunk_start = chunk_end

        if chunk_failed:
            logger.error(f"Angel One: data fetch failed because one or more chunks failed for {symbol}")
            return pd.DataFrame()

        if not all_candles:
            logger.warning(f"Angel One: no data returned for {symbol} {interval}")
            return pd.DataFrame()

        # Convert to DataFrame
        # Angel One candle format: [timestamp_str, open, high, low, close, volume]
        df = pd.DataFrame(all_candles, columns=["timestamp", "open", "high", "low", "close", "volume"])

        # Parse timestamp
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        # Remove timezone info to match yfinance format
        if df["timestamp"].dt.tz is not None:
            df["timestamp"] = df["timestamp"].dt.tz_localize(None)

        # Remove duplicates (overlapping chunks)
        df = df.drop_duplicates(subset=["timestamp"], keep="last")
        df = df.sort_values("timestamp").reset_index(drop=True)

        # Ensure numeric types
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        logger.info(f"Angel One: fetched {len(df)} candles for {symbol} {interval} ({request_count} API calls)")

        return df

    def is_available(self) -> bool:
        """Check if Angel One credentials are configured."""
        return bool(self.api_key and self.client_code and self.password and self.totp_secret)

    def get_candles(
        self,
        symbol: str,
        days: int = 365,
        interval: str = "5minute",
        priority: PriorityTier = PriorityTier.P4_BACKGROUND_SCANNER,
    ) -> pd.DataFrame:
        """Fetch candle data with priority scheduling.

        Endpoint Category: HISTORICAL (2.5 req/s)
        Default Priority: P4_BACKGROUND_SCANNER (can be overridden to P3 for health checks).
        """
        return self.fetch_historical(symbol=symbol, days=days, interval=interval, priority=priority)

    def get_candle_data(
        self,
        params: Dict[str, Any],
        priority: PriorityTier = PriorityTier.P4_BACKGROUND_SCANNER,
        timeout: float = 15.0,
    ) -> Optional[Dict[str, Any]]:
        """Low-level wrapper for getCandleData SmartAPI calls with rate-limit protection."""
        if not self._ensure_connected():
            return None

        if not self.rate_limiter.acquire(
            endpoint=EndpointCategory.HISTORICAL,
            priority=priority,
            timeout=timeout,
        ):
            logger.warning("[AngelOneFetcher] get_candle_data rate limiter timeout")
            return None

        try:
            res = self._obj.getCandleData(params)
            if res and not res.get("status"):
                code = str(res.get("errorcode", ""))
                msg = str(res.get("message", ""))
                if self._is_rate_limit_error(err_msg=msg, err_code=code):
                    self._apply_historical_rate_limit_cooldown(20.0)
            return res
        except Exception as e:
            if self._is_rate_limit_error(err_msg=str(e)):
                self._apply_historical_rate_limit_cooldown(20.0)
            logger.warning(f"[AngelOneFetcher] getCandleData failed: {e}")
            return None

    def rate_limit_wait(
        self,
        endpoint: Union[EndpointCategory, str] = EndpointCategory.HISTORICAL,
        priority: PriorityTier = PriorityTier.P4_BACKGROUND_SCANNER,
        timeout: float = 10.0,
    ) -> bool:
        """Block until rate limiter allows dispatch for the specified endpoint."""
        return self.rate_limiter.acquire(endpoint=endpoint, priority=priority, timeout=timeout)


def create_angelone_fetcher() -> Optional[AngelOneFetcher]:
    """Create an AngelOneFetcher from credentials.yaml config."""
    try:
        import yaml
        from pathlib import Path

        cred_path = Path(__file__).parent.parent / "config" / "credentials.yaml"
        if not cred_path.exists():
            return None

        with open(cred_path) as f:
            creds = yaml.safe_load(f)

        ao = creds.get("angelone", {})
        api_key = ao.get("api_key", "")
        client_code = ao.get("client_code", "")
        password = ao.get("password", "")
        totp_secret = ao.get("totp_secret", "")

        if not all([api_key, client_code, password, totp_secret]):
            return None
        if "your_" in client_code or "your_" in password:
            return None

        return AngelOneFetcher(api_key, client_code, password, totp_secret)
    except Exception as e:
        logger.warning(f"Angel One fetcher init failed: {e}")
        return None


# Architecture alias for consistency across dispatchers and documentation
SmartAPIFetcher = AngelOneFetcher

__all__ = [
    "AngelOneFetcher",
    "SmartAPIFetcher",
    "SmartAPIRateLimiter",
    "create_angelone_fetcher",
]
