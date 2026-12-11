# ============================================================================
# PROMETHEUS — Data Engine: Market Data Fetcher
# ============================================================================
"""
Multi-source data fetcher for Indian market data.
Primary: Zerodha Kite Connect
Fallback: yfinance (for historical data when Kite unavailable)
NSE direct: For options chain and OI data
"""

import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
from typing import Optional, List, Dict, Tuple, Any
import time
import threading
import requests
import json

from prometheus.utils.logger import logger
from prometheus.utils.indian_market import IST, is_trading_day


class KiteDataFeed:
    """Zerodha Kite Connect data feed handler."""

    # Kite instrument token mapping for indices
    INDEX_TOKENS = {
        "NIFTY 50": 256265,
        "NIFTY BANK": 260105,
        "NIFTY FIN SERVICE": 257801,
        "INDIA VIX": 264969,
    }

    def __init__(self, api_key: str = "", access_token: str = ""):
        self.api_key = api_key
        self.access_token = access_token
        self.kite = None
        self._instruments_cache = None

        if api_key and access_token:
            self._init_kite()

    def _init_kite(self):
        """Initialize Kite Connect client."""
        try:
            from kiteconnect import KiteConnect
            self.kite = KiteConnect(api_key=self.api_key)
            self.kite.set_access_token(self.access_token)
            logger.info("Kite Connect initialized successfully")
        except ImportError:
            logger.warning("kiteconnect not installed. Run: pip install kiteconnect")
        except Exception as e:
            logger.error(f"Kite Connect init failed: {e}")

    def is_connected(self) -> bool:
        """Check if Kite is connected and authenticated."""
        if self.kite is None:
            return False
        try:
            self.kite.profile()
            return True
        except Exception:
            return False

    def get_historical_data(
        self,
        instrument_token: int,
        from_date: str,
        to_date: str,
        interval: str = "day"
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV data from Kite.

        interval: minute, 3minute, 5minute, 10minute, 15minute, 30minute,
                  60minute, day, week, month
        """
        if not self.kite:
            logger.warning("Kite not connected. Using fallback data source.")
            return pd.DataFrame()

        try:
            data = self.kite.historical_data(
                instrument_token=instrument_token,
                from_date=from_date,
                to_date=to_date,
                interval=interval,
                oi=True
            )
            df = pd.DataFrame(data)
            if not df.empty:
                df.rename(columns={"date": "timestamp"}, inplace=True)
                df["timestamp"] = pd.to_datetime(df["timestamp"])
            return df
        except Exception as e:
            logger.error(f"Historical data fetch failed: {e}")
            return pd.DataFrame()

    def get_ltp(self, symbols: List[str]) -> Dict[str, float]:
        """Get last traded prices for multiple instruments."""
        if not self.kite:
            return {}
        try:
            instruments = [f"NSE:{s}" for s in symbols]
            data = self.kite.ltp(instruments)
            return {
                s.replace("NSE:", ""): v["last_price"]
                for s, v in data.items()
            }
        except Exception as e:
            logger.error(f"LTP fetch failed: {e}")
            return {}

    def get_quote(self, symbols: List[str]) -> dict:
        """Get full quote with OHLC, volume, OI for instruments."""
        if not self.kite:
            return {}
        try:
            instruments = [f"NSE:{s}" for s in symbols]
            return self.kite.quote(instruments)
        except Exception as e:
            logger.error(f"Quote fetch failed: {e}")
            return {}

    def get_instruments(self, exchange: str = "NFO") -> pd.DataFrame:
        """Get instrument list for options/futures discovery."""
        if not self.kite:
            return pd.DataFrame()
        try:
            if self._instruments_cache is None:
                instruments = self.kite.instruments(exchange)
                self._instruments_cache = pd.DataFrame(instruments)
            return self._instruments_cache
        except Exception as e:
            logger.error(f"Instruments fetch failed: {e}")
            return pd.DataFrame()


class YFinanceFallback:
    """Fallback data source using yfinance (free, no API key needed)."""

    # yfinance ticker mapping for Indian instruments
    TICKER_MAP = {
        "NIFTY 50": "^NSEI",
        "NIFTY BANK": "^NSEBANK",
        "SENSEX": "^BSESN",
        "NIFTY FIN SERVICE": "NIFTY_FIN_SERVICE.NS",
        "NIFTY MIDCAP SELECT": "NIFTY_MIDCAP_SELECT.NS",  # May not be available on yfinance
        "NIFTY NEXT 50": "^NSMIDCP",
        "INDIA VIX": "^INDIAVIX",
        # --- F&O Stocks (40+) ---
        # Banks
        "HDFCBANK": "HDFCBANK.NS",
        "ICICIBANK": "ICICIBANK.NS",
        "SBIN": "SBIN.NS",
        "AXISBANK": "AXISBANK.NS",
        "KOTAKBANK": "KOTAKBANK.NS",
        "INDUSINDBK": "INDUSINDBK.NS",
        "PNB": "PNB.NS",
        "IDFCFIRSTB": "IDFCFIRSTB.NS",
        # IT
        "TCS": "TCS.NS",
        "INFY": "INFY.NS",
        "WIPRO": "WIPRO.NS",
        "HCLTECH": "HCLTECH.NS",
        "TECHM": "TECHM.NS",
        "LTIM": "LTIM.NS",
        # Auto
        "TATAMOTORS": "TATAMOTORS.NS",  # Commercial vehicles (post demerger Oct 2025)
        "TMPV": "TMPV.NS",              # Passenger vehicles + JLR (post demerger Oct 2025)
        "M&M": "M%26M.NS",
        "MARUTI": "MARUTI.NS",
        "BAJAJ-AUTO": "BAJAJ-AUTO.NS",
        "HEROMOTOCO": "HEROMOTOCO.NS",
        # Energy & Infra
        "RELIANCE": "RELIANCE.NS",
        "ONGC": "ONGC.NS",
        "NTPC": "NTPC.NS",
        "POWERGRID": "POWERGRID.NS",
        "ADANIENT": "ADANIENT.NS",
        "ADANIPORTS": "ADANIPORTS.NS",
        # Pharma
        "SUNPHARMA": "SUNPHARMA.NS",
        "DRREDDY": "DRREDDY.NS",
        "CIPLA": "CIPLA.NS",
        "DIVISLAB": "DIVISLAB.NS",
        # FMCG
        "ITC": "ITC.NS",
        "HINDUNILVR": "HINDUNILVR.NS",
        "NESTLEIND": "NESTLEIND.NS",
        "BRITANNIA": "BRITANNIA.NS",
        # Finance (non-bank)
        "BAJFINANCE": "BAJFINANCE.NS",
        "BAJAJFINSV": "BAJAJFINSV.NS",
        "SBILIFE": "SBILIFE.NS",
        "HDFCLIFE": "HDFCLIFE.NS",
        # Metals & Cement
        "TATASTEEL": "TATASTEEL.NS",
        "JSWSTEEL": "JSWSTEEL.NS",
        "HINDALCO": "HINDALCO.NS",
        "ULTRACEMCO": "ULTRACEMCO.NS",
        # Others
        "LT": "LT.NS",
        "TITAN": "TITAN.NS",
        "ASIANPAINT": "ASIANPAINT.NS",
        # US indices (backtest only)
        "SPX": "^GSPC",
        "NASDAQ": "^IXIC",
        "DOW": "^DJI",
        # Forex (backtest only)
        "EURUSD": "EURUSD=X",
        "GBPUSD": "GBPUSD=X",
        "USDJPY": "USDJPY=X",
    }

    def get_historical_data(
        self,
        symbol: str,
        start: str,
        end: str,
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Fetch historical data via yfinance.

        interval mapping:
            1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo
        """
        try:
            import yfinance as yf
            ticker = self.TICKER_MAP.get(symbol, f"{symbol}.NS")
            data = yf.download(ticker, start=start, end=end, interval=interval, progress=False)

            if data.empty:
                return pd.DataFrame()

            # Flatten MultiIndex columns if present
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)

            df = data.reset_index()
            col_map = {"Date": "timestamp", "Datetime": "timestamp",
                       "Open": "open", "High": "high", "Low": "low",
                       "Close": "close", "Volume": "volume"}
            df.rename(columns=col_map, inplace=True)

            required_cols = ["timestamp", "open", "high", "low", "close", "volume"]
            for col in required_cols:
                if col not in df.columns:
                    df[col] = 0

            df["timestamp"] = pd.to_datetime(df["timestamp"])
            return df[required_cols]

        except ImportError:
            logger.warning("yfinance not installed. Run: pip install yfinance")
            return pd.DataFrame()
        except Exception as e:
            logger.error(f"yfinance fetch failed for {symbol}: {e}")
            return pd.DataFrame()

    def get_current_price(self, symbol: str) -> Optional[float]:
        """Get current/last price via yfinance."""
        try:
            import yfinance as yf
            ticker = self.TICKER_MAP.get(symbol, f"{symbol}.NS")
            data = yf.Ticker(ticker)
            return data.info.get("regularMarketPrice") or data.info.get("previousClose")
        except Exception as e:
            logger.error(f"Current price fetch failed for {symbol}: {e}")
            return None


class NSEDirectFeed:
    """
    Direct NSE website data fetch for options chain and OI data.
    Uses NSE's public JSON endpoints.
    """

    BASE_URL = "https://www.nseindia.com"
    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Accept": "application/json",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com",
    }

    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(self.HEADERS)
        self._cookies_set = False

    def _set_cookies(self):
        """Visit main page first to get cookies (NSE requires this)."""
        if self._cookies_set:
            return
        try:
            self.session.get(self.BASE_URL, timeout=10)
            self._cookies_set = True
        except Exception:
            pass

    def get_options_chain(self, symbol: str = "NIFTY") -> Optional[dict]:
        """
        Fetch live options chain from NSE.
        Returns raw JSON with all strikes, OI, IV, volume, etc.
        """
        self._set_cookies()
        symbol_map = {
            "NIFTY 50": "NIFTY",
            "NIFTY BANK": "BANKNIFTY",
            "NIFTY FIN SERVICE": "FINNIFTY",
        }
        nse_symbol = symbol_map.get(symbol, symbol)

        url = f"{self.BASE_URL}/api/option-chain-indices?symbol={nse_symbol}"
        if nse_symbol not in ["NIFTY", "BANKNIFTY", "FINNIFTY"]:
            url = f"{self.BASE_URL}/api/option-chain-equities?symbol={nse_symbol}"

        try:
            response = self.session.get(url, timeout=15)
            if response.status_code == 200:
                return response.json()
            logger.warning(f"NSE options chain: HTTP {response.status_code}")
            return None
        except Exception as e:
            logger.error(f"NSE options chain fetch failed: {e}")
            return None

    def parse_options_chain(self, raw_data: dict) -> pd.DataFrame:
        """Parse raw NSE options chain JSON into a clean DataFrame."""
        if not raw_data or "records" not in raw_data:
            return pd.DataFrame()

        records = raw_data["records"]["data"]
        parsed = []

        for record in records:
            strike = record.get("strikePrice", 0)
            expiry = record.get("expiryDate", "")

            # Call data
            ce = record.get("CE", {})
            if ce:
                parsed.append({
                    "strike": strike,
                    "expiry": expiry,
                    "option_type": "CE",
                    "ltp": ce.get("lastPrice", 0),
                    "bid": ce.get("bidprice", 0),
                    "ask": ce.get("askPrice", 0),
                    "volume": ce.get("totalTradedVolume", 0),
                    "oi": ce.get("openInterest", 0),
                    "oi_change": ce.get("changeinOpenInterest", 0),
                    "iv": ce.get("impliedVolatility", 0),
                    "underlying": ce.get("underlyingValue", 0),
                })

            # Put data
            pe = record.get("PE", {})
            if pe:
                parsed.append({
                    "strike": strike,
                    "expiry": expiry,
                    "option_type": "PE",
                    "ltp": pe.get("lastPrice", 0),
                    "bid": pe.get("bidprice", 0),
                    "ask": pe.get("askPrice", 0),
                    "volume": pe.get("totalTradedVolume", 0),
                    "oi": pe.get("openInterest", 0),
                    "oi_change": pe.get("changeinOpenInterest", 0),
                    "iv": pe.get("impliedVolatility", 0),
                    "underlying": pe.get("underlyingValue", 0),
                })

        df = pd.DataFrame(parsed)
        if not df.empty:
            df["timestamp"] = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")
            df.attrs["is_contracts"] = True
            df["source"] = "nse_direct"
            df["unit"] = "contracts"
        return df

    def get_india_vix(self) -> Optional[float]:
        """Query live India VIX from NSE with dynamic fallback."""
        try:
            self._set_cookies()
            url = f"{self.BASE_URL}/api/allIndices"
            resp = self.session.get(url, timeout=5)
            if resp.status_code == 200:
                data = resp.json().get("data", [])
                for item in data:
                    if item.get("index") == "INDIA VIX":
                        return float(item.get("last", 15.0))
        except Exception:
            pass
        return 15.0
    def get_fii_dii_data(self) -> Optional[dict]:
        """Get FII/DII daily activity data."""
        self._set_cookies()
        try:
            url = f"{self.BASE_URL}/api/fiidiiActivity/WEB"
            response = self.session.get(url, timeout=15)
            if response.status_code == 200:
                return response.json()
            return None
        except Exception as e:
            logger.error(f"FII/DII data fetch failed: {e}")
            return None


class DataEngine:
    """
    Unified data engine that combines all data sources.
    Auto-selects best available source.
    """

    def __init__(self, kite_api_key: str = "", kite_access_token: str = ""):
        self.kite = KiteDataFeed(kite_api_key, kite_access_token)
        self.yf = YFinanceFallback()
        self.nse = NSEDirectFeed()
        self.historical_source = "auto"  # auto | hybrid | kite | angelone | yfinance
        self.fetch_retries = 2

        # Angel One for extended intraday history (up to 5yr of 5min data)
        self.angelone = None
        try:
            from prometheus.data.angelone_fetcher import create_angelone_fetcher
            self.angelone = create_angelone_fetcher()
            if self.angelone:
                logger.info("Angel One data source available (extended intraday history)")
        except Exception:
            pass

        # Angel One option chain (real premiums, OI, Greeks) — share primary fetcher & limiter
        self.angelone_options = None
        try:
            from prometheus.data.angelone_options import create_angelone_option_chain
            self.angelone_options = create_angelone_option_chain(fetcher=self.angelone)
            if self.angelone_options:
                logger.info("Angel One option chain available (real premiums + Greeks)")
        except Exception:
            pass

        from prometheus.data.store import DataStore
        self.store = DataStore()
        self.angelone_ws = None
        self._mem_cache: Dict[str, tuple] = {}
        self._mem_cache_ttl_seconds: float = 45.0
        self._mem_cache_lock = threading.RLock()
        self._inflight_locks: Dict[str, threading.Lock] = {}

        logger.info("Data Engine initialized")

    def start_websocket_feed(self) -> bool:
        """Start Angel One SmartWebSocketV2 live stream if Angel One is configured.

        Supports deferred authentication so offline/DNS outages at boot never
        permanently prevent WebSocket streaming once connectivity restores.
        """
        ao = getattr(self, "angelone", None)
        creds_fn = getattr(ao, "get_ws_credentials", None) if ao is not None else None
        if not callable(creds_fn):
            return False
        # Skip unit-test mocks unless real string credentials exist
        api_key = getattr(ao, "api_key", None)
        client_code = getattr(ao, "client_code", None)
        if not isinstance(api_key, str) or not api_key.strip() or not isinstance(client_code, str) or not client_code.strip():
            return False
        if hasattr(ao, "is_available") and callable(ao.is_available) and not ao.is_available():
            return False

        if getattr(self, "angelone_ws", None) is None:
            from prometheus.data.angelone_ws import AngelOneWebSocketFeed
            self.angelone_ws = AngelOneWebSocketFeed(credential_provider=creds_fn)
        return self.angelone_ws.start(allow_deferred_auth=True)

    def stop_websocket_feed(self) -> None:
        """Stop Angel One SmartWebSocketV2 live stream cleanly if running."""
        ws = getattr(self, "angelone_ws", None)
        if ws is not None:
            try:
                ws.stop()
            except Exception:
                pass

    def subscribe_option_tokens(self, requests: List[Dict[str, str]]) -> None:
        """Subscribe open option tokens onto the live WebSocket feed if active."""
        ws = getattr(self, "angelone_ws", None)
        if ws is not None and requests:
            ws.subscribe_option_tokens(requests)

    def _get_cache_lock(self) -> threading.RLock:
        """Return cache RLock, lazily initializing if subclassed via __new__."""
        lock = getattr(self, "_mem_cache_lock", None)
        if lock is None:
            lock = threading.RLock()
            self._mem_cache_lock = lock
        return lock

    def _get_inflight_lock(self, key: str) -> threading.Lock:
        """Return per-(symbol, interval) single-flight lock for coalescing concurrent fetches."""
        with self._get_cache_lock():
            locks = getattr(self, "_inflight_locks", None)
            if locks is None:
                locks = {}
                self._inflight_locks = locks
            if key not in locks:
                locks[key] = threading.Lock()
            return locks[key]

    def _get_mem_cache_ttl(
        self,
        interval: str,
        is_live_trading_hours: bool,
        is_intraday_bar: bool,
    ) -> float:
        """Return memory cache TTL without truncating live intraday scans mid-cycle."""
        mem_ttl = getattr(self, "_mem_cache_ttl_seconds", 45.0)
        if is_live_trading_hours and is_intraday_bar:
            iv = str(interval).lower()
            if iv in ("60minute", "hour", "1h"):
                return max(mem_ttl, 300.0)
            if iv in ("15minute", "15m"):
                return max(mem_ttl, 120.0)
        return mem_ttl

    @staticmethod
    def _extract_last_timestamp(df: pd.DataFrame) -> Optional[Any]:
        if df is None or df.empty:
            return None
        if "timestamp" in df.columns:
            return df.iloc[-1].get("timestamp")
        if isinstance(df.index, pd.DatetimeIndex):
            return df.index[-1]
        return None

    @staticmethod
    def _slice_cached_days(df: pd.DataFrame, target_days: int) -> pd.DataFrame:
        """Slice a superset cached DataFrame down to the requested lookback days."""
        if df is None or df.empty or "timestamp" not in df.columns:
            return df.copy()
        try:
            ts = pd.to_datetime(df["timestamp"], errors="coerce")
            valid_ts = ts.dropna()
            if valid_ts.empty:
                return df.copy()
            anchor_date = valid_ts.iloc[-1].date()
            cutoff_date = anchor_date - timedelta(days=target_days)
            sliced = df.loc[ts.dt.date >= cutoff_date]
            if not sliced.empty:
                return sliced.reset_index(drop=True)
        except Exception:
            pass
        return df.copy()

    def _lookup_mem_cache(
        self,
        symbol: str,
        interval: str,
        days: int,
        is_live_trading_hours: bool,
        is_intraday_bar: bool,
        today_d: date,
        max_ttl: Optional[float] = None,
        require_today_bar: bool = False,
    ) -> Optional[pd.DataFrame]:
        """Look up exact or superset-day cached historical DataFrame under lock."""
        cache = getattr(self, "_mem_cache", None)
        if not cache:
            return None

        mem_ttl = (
            max_ttl
            if max_ttl is not None
            else self._get_mem_cache_ttl(interval, is_live_trading_hours, is_intraday_bar)
        )
        now_ts = time.time()
        exact_key = f"{symbol}:{interval}:{days}"
        prefix = f"{symbol}:{interval}:"

        with self._get_cache_lock():
            candidates: List[Tuple[int, float, pd.DataFrame]] = []
            for k, entry in list(cache.items()):
                if not isinstance(entry, tuple) or len(entry) != 2:
                    continue
                cdf, cts = entry
                if k == exact_key:
                    candidates.append((days, float(cts), cdf))
                elif k.startswith(prefix):
                    suffix = k[len(prefix):]
                    try:
                        cached_days = int(suffix)
                    except ValueError:
                        continue
                    if cached_days >= days:
                        candidates.append((cached_days, float(cts), cdf))

            # Prefer freshest batch first, breaking ties toward exact lookback span
            candidates.sort(key=lambda item: (-item[1], abs(item[0] - days)))

            for cached_days, cached_ts, cached_df in candidates:
                if cached_df is None or cached_df.empty:
                    continue
                if (now_ts - cached_ts) >= mem_ttl:
                    continue

                if (is_live_trading_hours and is_intraday_bar) or require_today_bar:
                    last_ts = self._extract_last_timestamp(cached_df)
                    if last_ts is not None:
                        last_bar_d = pd.to_datetime(last_ts).date()
                        if last_bar_d < today_d:
                            continue
                    elif require_today_bar:
                        continue

                if cached_days > days:
                    return self._slice_cached_days(cached_df, days)
                return cached_df.copy()

        return None

    def clear_mem_cache(self):
        """Clear short-term in-memory historical candle cache."""
        if hasattr(self, "_mem_cache"):
            with self._get_cache_lock():
                self._mem_cache.clear()

    def configure_historical_fetch(self, source: str = "auto", retries: int = 2):
        """Configure historical data provider selection and retry behavior."""
        valid_sources = {"auto", "hybrid", "kite", "angelone", "yfinance"}
        normalized_source = (source or "auto").lower()
        if normalized_source not in valid_sources:
            logger.warning(f"Invalid data source '{source}'. Falling back to auto.")
            normalized_source = "auto"

        self.historical_source = normalized_source
        self.fetch_retries = max(1, int(retries))
        logger.info(
            f"Historical fetch config: source={self.historical_source}, retries={self.fetch_retries}"
        )

    def _get_source_order(self, symbol: str, interval: str, days: int) -> List[str]:
        """Resolve provider priority based on mode and data characteristics."""
        sources: List[str] = []

        is_intraday = str(interval).lower() in {
            "minute", "1minute", "1m", "3minute", "3m", "5minute", "5m",
            "15minute", "15m", "30minute", "30m", "60minute", "1h", "hour"
        }
        from prometheus.utils.indian_market import is_trading_day
        from datetime import time as dtime
        now_ist = datetime.now(IST)
        is_live_trading_hours = is_trading_day(now_ist.date()) and (dtime(9, 15) <= now_ist.time() <= dtime(15, 45))

        # Local CSV override: only for offline backtesting, NEVER during live market hours!
        if not (is_live_trading_hours and is_intraday):
            import os
            if os.path.exists(f"dataset/{symbol}_{interval}.csv"):
                sources.append("csv")

        if self.historical_source != "auto":
            # Hybrid architecture: use yfinance candles for validation gates,
            # while execution-side pricing/option chain still prefers Angel One.
            if self.historical_source == "hybrid":
                if "yfinance" not in sources:
                    sources.append("yfinance")
            else:
                if self.historical_source not in sources:
                    sources.append(self.historical_source)
            return sources

        # In live trading hours for intraday bars, Angel One is the primary real-time provider.
        if self.kite.is_connected() and KiteDataFeed.INDEX_TOKENS.get(symbol):
            if "kite" not in sources:
                sources.append("kite")

        # Prefer Angel One for intraday history when available.
        # Also use as fallback for daily/hourly — it supports day, 60minute, 15minute, 5minute.
        if self.angelone:
            if "angelone" not in sources:
                sources.append("angelone")

        if "yfinance" not in sources:
            sources.append("yfinance")
        return sources

    def _fetch_from_source(
        self,
        source: str,
        symbol: str,
        start_date: str,
        end_date: str,
        interval: str,
        days: int,
    ) -> pd.DataFrame:
        """Fetch raw OHLCV data from a specific source."""
        if source == "csv":
            import os, pandas as pd
            filepath = f"dataset/{symbol}_{interval}.csv"
            if not os.path.exists(filepath):
                logger.warning(f"File not found: {filepath}")
                return pd.DataFrame()
            df = pd.read_csv(filepath, parse_dates=['date'])
            df.rename(columns={'date': 'timestamp'}, inplace=True)
            if start_date and end_date:
                df = df[(df['timestamp'] >= pd.to_datetime(start_date)) & (df['timestamp'] <= pd.to_datetime(end_date) + pd.Timedelta(days=1))]
            return df
        
        if source == "kite":
            if not self.kite.is_connected():
                logger.warning("Kite requested but not connected")
                return pd.DataFrame()
            token = KiteDataFeed.INDEX_TOKENS.get(symbol)
            if not token:
                logger.warning(f"Kite token not found for {symbol}")
                return pd.DataFrame()
            return self.kite.get_historical_data(token, start_date, end_date, interval)

        if source == "angelone":
            if not self.angelone:
                logger.warning("Angel One requested but not configured")
                return pd.DataFrame()
            return self.angelone.fetch_historical(symbol, days=days, interval=interval)

        if source == "yfinance":
            yf_interval_map = {
                "day": "1d", "week": "1wk", "month": "1mo",
                "60minute": "1h", "15minute": "15m", "5minute": "5m",
                "minute": "1m",
            }
            yf_interval = yf_interval_map.get(interval, "1d")
            # yfinance limits intraday data (1m, 5m, 15m, 1h) to the last 60 days.
            # If we request exactly 60 days, timezone offsets can push it over the limit,
            # causing the entire download to fail. Cap at 50 days to ensure success.
            if yf_interval in ("1m", "2m", "5m", "15m", "30m", "60m", "90m", "1h"):
                try:
                    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
                    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
                    if (end_dt - start_dt).days >= 60:
                        start_date = (end_dt - timedelta(days=50)).strftime("%Y-%m-%d")
                        logger.info(f"yfinance: Capped historical intraday fetch days to 50 for {symbol} to fit 60d limit")
                except Exception:
                    pass
            
            return self.yf.get_historical_data(symbol, start_date, end_date, yf_interval)

        logger.warning(f"Unknown source '{source}'")
        return pd.DataFrame()

    def _is_angelone_historical_cooldown(self) -> bool:
        """Return True when the shared Angel One HISTORICAL endpoint is in cooldown."""
        ao = getattr(self, "angelone", None)
        if not ao:
            return False
        rl = getattr(ao, "rate_limiter", None) or getattr(ao, "_rate_limiter", None)
        if rl is None or not hasattr(rl, "is_in_cooldown"):
            return False
        try:
            from prometheus.data.rate_limiter import EndpointCategory
            return bool(rl.is_in_cooldown(EndpointCategory.HISTORICAL))
        except Exception:
            return False

    def _fetch_with_retry(
        self,
        source: str,
        symbol: str,
        start_date: str,
        end_date: str,
        interval: str,
        days: int,
    ) -> pd.DataFrame:
        """Fetch with bounded retries to mitigate transient API/network failures."""
        for attempt in range(1, self.fetch_retries + 1):
            try:
                df = self._fetch_from_source(source, symbol, start_date, end_date, interval, days)
                if not df.empty:
                    # Inter-symbol throttle: paused 2s pre-Aug-17 to
                    # stop the next symbol's burst from tripping the
                    # rate limit. Now redundant — the shared
                    # SmartAPIRateLimiter (angelone_fetcher.py) sets
                    # 0.4s spacing globally and a 20s cooldown on
                    # AB1021 that all callers (fetcher / option-chain /
                    # VIX) respect. Keeping a tiny 0.1s as a safety
                    # margin against SDK-side per-IP accounting jitter.
                    if source == "angelone":
                        time.sleep(0.1)
                    return df
            except Exception as e:
                logger.warning(f"{source} fetch attempt {attempt}/{self.fetch_retries} failed: {e}")

            if source == "angelone" and self._is_angelone_historical_cooldown():
                logger.info(
                    f"Skipping outer retry for {symbol} ({interval}) — Angel One HISTORICAL cooldown active"
                )
                break

            if attempt < self.fetch_retries:
                time.sleep(min(2 * attempt, 5))

        return pd.DataFrame()

    def fetch_historical(
        self,
        symbol: str,
        days: int = 365,
        interval: str = "day",
        force_refresh: bool = False,
        bypass_mem_cache: bool = False,
    ) -> pd.DataFrame:
        """
        Fetch historical data — tries Kite first, then Angel One, then yfinance fallback.
        Caches in SQLite and short-term memory (45s) to avoid duplicate API spam.
        Strictly enforces live broker fetching during market hours.
        """
        from prometheus.utils.indian_market import is_trading_day
        from datetime import time as dtime
        now_ist = datetime.now(IST)
        today_d = now_ist.date()
        is_intraday_bar = str(interval).lower() in (
            "minute", "1minute", "1m", "3minute", "3m", "5minute", "5m",
            "15minute", "15m", "30minute", "30m", "60minute", "1h", "hour"
        )
        is_live_trading_hours = is_trading_day(today_d) and (dtime(9, 15) <= now_ist.time() <= dtime(15, 45))

        # During live market hours on a trading day, ALWAYS force live refresh for intraday intervals.
        # Live intraday signals and open paper positions MUST ONLY be fed fresh broker data.
        if is_live_trading_hours and is_intraday_bar:
            force_refresh = True

        mem_key = f"{symbol}:{interval}:{days}"
        if not bypass_mem_cache:
            mem_hit = self._lookup_mem_cache(
                symbol=symbol,
                interval=interval,
                days=days,
                is_live_trading_hours=is_live_trading_hours,
                is_intraday_bar=is_intraday_bar,
                today_d=today_d,
            )
            if mem_hit is not None:
                logger.debug(
                    f"DataEngine: short-term memory cache hit for {symbol} ({interval}, {days}d)"
                )
                return mem_hit

        end_date = datetime.now(IST).strftime("%Y-%m-%d")
        start_date = (datetime.now(IST) - timedelta(days=days)).strftime("%Y-%m-%d")

        with self._get_inflight_lock(f"{symbol}:{interval}"):
            if not bypass_mem_cache:
                mem_hit = self._lookup_mem_cache(
                    symbol=symbol,
                    interval=interval,
                    days=days,
                    is_live_trading_hours=is_live_trading_hours,
                    is_intraday_bar=is_intraday_bar,
                    today_d=today_d,
                )
                if mem_hit is not None:
                    logger.debug(
                        f"DataEngine: coalesced memory cache hit for {symbol} ({interval}, {days}d)"
                    )
                    return mem_hit

            return self._fetch_historical_uncached(
                symbol=symbol,
                days=days,
                interval=interval,
                start_date=start_date,
                end_date=end_date,
                mem_key=mem_key,
                force_refresh=force_refresh,
                bypass_mem_cache=bypass_mem_cache,
                is_live_trading_hours=is_live_trading_hours,
                is_intraday_bar=is_intraday_bar,
                today_d=today_d,
            )

    def _fetch_historical_uncached(
        self,
        symbol: str,
        days: int,
        interval: str,
        start_date: str,
        end_date: str,
        mem_key: str,
        force_refresh: bool,
        bypass_mem_cache: bool,
        is_live_trading_hours: bool,
        is_intraday_bar: bool,
        today_d: date,
    ) -> pd.DataFrame:
        """Fetch historical OHLCV from SQLite cache or ordered upstream sources."""
        from prometheus.utils.indian_market import is_trading_day
        from datetime import time as dtime
        import os

        now_ist = datetime.now(IST)
        use_cache = (self.historical_source == "auto") and (not force_refresh)
        if os.path.exists(f"dataset/{symbol}_{interval}.csv") and not is_live_trading_hours:
            use_cache = False
        if is_live_trading_hours and is_intraday_bar:
            use_cache = False

        if use_cache:
            cached = self.store.get_ohlcv(symbol, interval, start=start_date, end=end_date)
            if not cached.empty and len(cached) > (days * 0.5):
                is_fresh = True
                if is_trading_day(today_d) and now_ist.time() >= dtime(9, 15):
                    if is_intraday_bar:
                        last_ts = self._extract_last_timestamp(cached)
                        if last_ts is not None:
                            last_bar_date = pd.to_datetime(last_ts).date()
                            if last_bar_date < today_d:
                                is_fresh = False
                if is_fresh:
                    logger.debug(f"Using cached data for {symbol} ({len(cached)} rows)")
                    if hasattr(self, "_mem_cache"):
                        with self._get_cache_lock():
                            self._mem_cache[mem_key] = (cached.copy(), time.time())
                    return cached

        ws_feed = getattr(self, "angelone_ws", None)
        if (
            ws_feed is not None
            and is_live_trading_hours
            and is_intraday_bar
            and not bypass_mem_cache
        ):
            ws_df = ws_feed.bar_builder.get_merged_bars_if_healthy(
                symbol, interval, today_d=today_d
            )
            if ws_df is not None and not ws_df.empty and len(ws_df) >= 2:
                self.store.save_ohlcv(ws_df, symbol, interval)
                if hasattr(self, "_mem_cache"):
                    with self._get_cache_lock():
                        self._mem_cache[mem_key] = (ws_df.copy(), time.time())
                logger.info(
                    f"WS LIVE BARS: {symbol} ({interval}) -> {len(ws_df)} candles (0 REST HISTORICAL calls)"
                )
                return ws_df

        source_order = self._get_source_order(symbol, interval, days)
        for source in source_order:
            df = self._fetch_with_retry(source, symbol, start_date, end_date, interval, days)
            if df.empty:
                logger.warning(
                    f"No data from {source} for {symbol} ({interval}, {days}d)"
                )
                continue

            if source == "kite":
                df["symbol"] = symbol

            df = self._clean_ohlcv(df, source=source, interval=interval)
            if df.empty:
                logger.warning(f"Data cleaned to empty for {symbol} via {source}")
                continue

            # Strict Live Freshness Guard:
            # During live market hours on a trading day, assert that the latest candle is from TODAY.
            if is_live_trading_hours and is_intraday_bar:
                last_ts_raw = self._extract_last_timestamp(df)
                last_ts = pd.to_datetime(last_ts_raw) if last_ts_raw is not None else None
                if last_ts is not None:
                    last_bar_date = last_ts.date()
                    if last_bar_date < today_d:
                        logger.error(
                            f"STALE DATA REJECTED: {source} returned data for {symbol} ({interval}) "
                            f"ending on {last_bar_date}, but today is trading day {today_d}! "
                            f"Rejecting stale batch to ensure only live data is fed to strategies."
                        )
                        continue
                    else:
                        logger.info(
                            f"LIVE DATA VERIFIED: {symbol} ({interval}) via {source} -> "
                            f"{len(df)} candles, latest bar timestamp: {last_ts.strftime('%Y-%m-%d %H:%M')}"
                        )

            if source != "csv":
                self.store.save_ohlcv(df, symbol, interval)
            if ws_feed is not None and is_live_trading_hours and is_intraday_bar:
                ws_feed.bar_builder.seed(symbol, interval, df)
            if hasattr(self, "_mem_cache"):
                with self._get_cache_lock():
                    self._mem_cache[mem_key] = (df.copy(), time.time())
            logger.info(f"Fetched {len(df)} rows for {symbol} via {source}")
            return df

        if is_live_trading_hours and is_intraday_bar and not bypass_mem_cache:
            grace_hit = self._lookup_mem_cache(
                symbol=symbol,
                interval=interval,
                days=days,
                is_live_trading_hours=is_live_trading_hours,
                is_intraday_bar=is_intraday_bar,
                today_d=today_d,
                max_ttl=1080.0,
                require_today_bar=True,
            )
            if grace_hit is not None:
                logger.warning(
                    f"Transient live fetch failure for {symbol} ({interval}, {days}d); "
                    f"serving same-day cached batch (<1080s old, {len(grace_hit)} bars) "
                    f"instead of empty DataFrame."
                )
                return grace_hit

        logger.error(
            f"Historical fetch failed for {symbol} ({interval}, {days}d). "
            f"Tried sources: {', '.join(source_order)}"
        )
        return pd.DataFrame()

    def _fetch_angelone_candle_data(self, params: dict) -> Optional[dict]:
        """Fetch raw Angel One candle data via the HISTORICAL rate-limiter bucket."""
        if not self.angelone or self._is_angelone_historical_cooldown():
            return None
        from prometheus.data.rate_limiter import EndpointCategory, PriorityTier

        if hasattr(self.angelone, "get_candle_data"):
            return self.angelone.get_candle_data(
                params,
                priority=PriorityTier.P4_BACKGROUND_SCANNER,
            )

        if hasattr(self.angelone, "_ensure_connected") and not self.angelone._ensure_connected():
            return None

        rl = getattr(self.angelone, "rate_limiter", None) or getattr(self.angelone, "_rate_limiter", None)
        if rl is not None:
            if hasattr(rl, "acquire"):
                if not rl.acquire(
                    EndpointCategory.HISTORICAL,
                    priority=PriorityTier.P4_BACKGROUND_SCANNER,
                    timeout=5.0,
                ):
                    return None
            else:
                rl.wait(EndpointCategory.HISTORICAL)

        obj = getattr(self.angelone, "_obj", None)
        if obj is None:
            return None
        return obj.getCandleData(params)

    def _clean_ohlcv(self, df: pd.DataFrame, source: str = "", interval: str = "day") -> pd.DataFrame:
        """Ensure OHLCV data is timezone-normalized to IST, sorted, and de-duplicated."""
        if df.empty:
            return df
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
        if getattr(ts.dt, "tz", None) is None:
            # Source-aware default for tz-naive timestamps.
            # Angel One historical candles and CSV datasets are returned in IST clock time.
            if str(source).lower() in ["angelone", "csv", "kite"]:
                ts = ts.dt.tz_localize(IST)
            else:
                ts = ts.dt.tz_localize("UTC")
        else:
            ts = ts.dt.tz_convert("UTC")
        df["timestamp"] = ts.dt.tz_convert(IST).dt.tz_localize(None)
        df = df.dropna(subset=["timestamp"])
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

        # Intraday guardrail: keep only NSE/BSE regular session bars.
        if str(interval).lower() in {"5minute", "5m", "15minute", "15m", "minute", "1m", "60minute", "1h"}:
            t = pd.to_datetime(df["timestamp"], errors="coerce").dt.time
            # Upper bound 15:40 covers F&O extended session (SEBI 2025)
            df = df.loc[(t >= datetime.strptime("09:15", "%H:%M").time()) & (t <= datetime.strptime("15:40", "%H:%M").time())]
            df = df.reset_index(drop=True)
        return df

    def _normalize_options_chain(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Normalize option-chain schema and numeric dtypes for downstream analyzers."""
        if df is None or df.empty:
            return pd.DataFrame()

        # Drop duplicate column names to avoid Series-valued column selections.
        df = df.loc[:, ~df.columns.duplicated()].copy()

        defaults = {
            "timestamp": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"),
            "strike": 0.0,
            "expiry": "",
            "option_type": "",
            "ltp": 0.0,
            "bid": 0.0,
            "ask": 0.0,
            "volume": 0,
            "oi": 0,
            "oi_change": 0,
            "delta_oi": 0,
            "delta_volume": 0,
            "iv": 0.0,
            "underlying": 0.0,
        }

        for col, default in defaults.items():
            if col not in df.columns:
                df[col] = default

        numeric_cols = ["strike", "ltp", "bid", "ask", "volume", "oi", "oi_change", "delta_oi", "delta_volume", "iv", "underlying"]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

        # Keep supported option types only and normalize casing.
        df["option_type"] = df["option_type"].astype(str).str.upper()
        df = df[df["option_type"].isin(["CE", "PE"])]

        # Persist-friendly text fields.
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df["timestamp"] = df["timestamp"].fillna(pd.Timestamp.now(tz=IST))
        if getattr(df, "attrs", {}).get("is_contracts", False) or ("source" in df.columns and (df["source"] == "nse_direct").any()):
            df.attrs["is_contracts"] = True
            if "source" not in df.columns:
                df["source"] = "nse_direct"
            if "unit" not in df.columns:
                df["unit"] = "contracts"
        df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        df["expiry"] = df["expiry"].astype(str)

        df["symbol"] = symbol
        return df.reset_index(drop=True)

    def fetch_intraday(
        self,
        symbol: str,
        interval: str = "5minute",
        days: int = 5,
        bypass_mem_cache: bool = False,
    ) -> pd.DataFrame:
        """
        Fetch intraday bars — always fresh for live scanning.

        yfinance limitation: 15-min delay on intraday data.
        Kite provides real-time when connected.
        """
        return self.fetch_historical(
            symbol, days=days, interval=interval, force_refresh=True, bypass_mem_cache=bypass_mem_cache
        )

    def get_vix(self) -> float:
        """Fetch India VIX from best available source. Caches for 5 minutes."""
        # Return cached value if fresh
        now = datetime.now()
        if hasattr(self, '_vix_cache') and self._vix_cache is not None:
            cached_val, cached_time = self._vix_cache
            if (now - cached_time).total_seconds() < 300:  # 5 min cache
                return cached_val

        vix = self._fetch_vix_live()
        if vix is not None and vix > 0:
            self._vix_cache = (vix, now)
            return vix

        # Fallback: compute realized vol from recent NIFTY daily data
        vix = self._estimate_vix_from_returns()
        if vix is not None and vix > 0:
            self._vix_cache = (vix, now)
            return vix

        # Last resort: return default
        logger.debug("get_vix: all sources failed, using default 15.0")
        return 15.0

    def _fetch_vix_live(self) -> Optional[float]:
        """Try to fetch live India VIX. Priority: WebSocket > Angel One > Kite > yfinance."""
        ws_feed = getattr(self, "angelone_ws", None)
        if ws_feed is not None:
            try:
                ws_vix = ws_feed.get_live_vix()
                if ws_vix is not None and 5 < ws_vix < 100:
                    logger.debug(f"get_vix: Angel One WS LIVE -> {ws_vix:.2f}")
                    return ws_vix
            except Exception:
                pass

        # 1. Angel One (live LTP via QUOTES bucket so HISTORICAL candle quota is never poisoned)
        if self.angelone:
            try:
                from prometheus.data.rate_limiter import EndpointCategory, PriorityTier
                connected = (
                    not hasattr(self.angelone, "_ensure_connected")
                    or self.angelone._ensure_connected()
                )
                obj = getattr(self.angelone, "_obj", None)
                if connected and obj is not None:
                    rl = getattr(self.angelone, "rate_limiter", None) or getattr(self.angelone, "_rate_limiter", None)
                    acquired = True
                    if rl is not None and hasattr(rl, "acquire"):
                        acquired = rl.acquire(
                            endpoint=EndpointCategory.QUOTES,
                            priority=PriorityTier.P3_HEALTH_EVALUATION,
                            timeout=5.0,
                        )
                    if acquired:
                        result = obj.ltpData("NSE", "India VIX", "99926017")
                        if isinstance(result, dict):
                            if result.get("status") and result.get("data"):
                                ltp = float(result["data"].get("ltp", 0.0) or 0.0)
                                if 5 < ltp < 100:
                                    logger.info(f"get_vix: Angel One ltpData LIVE -> {ltp:.2f}")
                                    return ltp
                            elif not result.get("status") and rl is not None:
                                err_code = str(result.get("errorcode", ""))
                                err_msg = str(result.get("message", ""))
                                is_rl = (
                                    hasattr(self.angelone, "_is_rate_limit_error")
                                    and self.angelone._is_rate_limit_error(err_msg=err_msg, err_code=err_code)
                                ) or err_code.upper() in ("AB1021", "AB1020")
                                if is_rl and hasattr(rl, "set_cooldown"):
                                    rl.set_cooldown(10.0, endpoint=EndpointCategory.QUOTES)
            except Exception as e:
                logger.debug(f"get_vix: Angel One ltpData failed: {e}")

        # 2. Kite Connect (live, real-time if authenticated)
        if self.kite.is_connected():
            try:
                data = self.kite.kite.ltp(["NSE:INDIA VIX"])
                vix_data = data.get("NSE:INDIA VIX", {})
                vix = float(vix_data.get("last_price", 0))
                if 5 < vix < 100:
                    logger.info(f"get_vix: Kite LIVE -> {vix:.2f}")
                    return vix
            except Exception as e:
                logger.debug(f"get_vix: Kite failed: {e}")

        # 3. yfinance (delayed 15-20 min, last resort)
        try:
            import yfinance as yf
            ticker = yf.Ticker("^INDIAVIX")
            hist = ticker.history(period="5d")
            if not hist.empty:
                vix = float(hist["Close"].iloc[-1])
                if 5 < vix < 100:
                    logger.info(f"get_vix: yfinance (delayed) -> {vix:.2f}")
                    return vix
        except Exception as e:
            logger.debug(f"get_vix: yfinance failed: {e}")

        return None

    def _estimate_vix_from_returns(self) -> Optional[float]:
        """Estimate VIX from recent NIFTY 50 daily returns (realized vol proxy)."""
        try:
            cached = self.store.get_ohlcv("NIFTY 50", "day",
                                          start=(datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d"),
                                          end=datetime.now().strftime("%Y-%m-%d"))
            if cached is not None and len(cached) >= 20:
                returns = cached["close"].pct_change().dropna().tail(20)
                realized_vol = float(returns.std() * (252 ** 0.5) * 100)
                if 5 < realized_vol < 100:
                    logger.debug(f"get_vix: realized vol proxy -> {realized_vol:.2f}")
                    return realized_vol
        except Exception as e:
            logger.debug(f"get_vix: realized vol estimate failed: {e}")
        return None

    def get_vpr60(self) -> Tuple[float, str]:
        """Compute rolling 60-day India VIX Percentile Rank (VPR60).

        Returns:
            Tuple of (vpr60_percentile, regime_name)
            where regime_name is 'HIGH_VOL' (>0.70), 'LOW_VOL' (<0.30), or 'NORMAL_VOL'.
        """
        now = datetime.now()
        if hasattr(self, '_vpr60_cache') and self._vpr60_cache is not None:
            cached_val, cached_time = self._vpr60_cache
            if (now - cached_time).total_seconds() < 900:  # 15 min cache
                return cached_val

        closes: List[float] = []

        # 1. Angel One daily VIX candles (last 90 calendar days ~ 60 trading days)
        if self.angelone:
            try:
                from datetime import timedelta
                params = {
                    "exchange": "NSE",
                    "symboltoken": "99926017",  # INDIA VIX (OpenAPIScripMaster)
                    "interval": "ONE_DAY",
                    "fromdate": (now - timedelta(days=90)).strftime("%Y-%m-%d 09:15"),
                    "todate": now.strftime("%Y-%m-%d 15:40"),
                }
                res = self._fetch_angelone_candle_data(params)
                if res and res.get("status") and res.get("data"):
                        candles = res["data"]
                        for c in candles:
                            v = float(c[4])
                            if 5 < v < 100:
                                closes.append(v)
            except Exception as e:
                logger.debug(f"get_vpr60: Angel One fetch failed: {e}")

        # 2. Fallback: yfinance (^INDIAVIX)
        if len(closes) < 20:
            try:
                import yfinance as yf
                ticker = yf.Ticker("^INDIAVIX")
                hist = ticker.history(period="3mo")
                if not hist.empty and "Close" in hist:
                    closes = [float(v) for v in hist["Close"].dropna() if 5 < float(v) < 100]
            except Exception as e:
                logger.debug(f"get_vpr60: yfinance fetch failed: {e}")

        # 3. Compute Percentile Rank
        if len(closes) >= 10:
            curr_vix = self.get_vix()
            vpr60 = round(sum(1 for v in closes if v <= curr_vix) / len(closes), 2)
        else:
            vpr60 = 0.50

        if vpr60 > 0.70:
            regime = "HIGH_VOL"
        elif vpr60 < 0.30:
            regime = "LOW_VOL"
        else:
            regime = "NORMAL_VOL"

        result = (vpr60, regime)
        self._vpr60_cache = (result, now)
        logger.info(f"get_vpr60: VPR60={vpr60:.2f} ({regime}) across {len(closes)} daily VIX bars")
        return result


    def fetch_options_chain(self, symbol: str = "NIFTY 50") -> pd.DataFrame:
        """Fetch and parse options chain data. Prefers Angel One, falls back to NSE."""
        # Try Angel One first (authenticated, reliable)
        if self.angelone_options:
            try:
                spot = self.get_spot_price(symbol) or 0
                df = self.angelone_options.get_option_chain(
                    symbol, spot_price=spot, strikes_around_atm=10,
                )
                if not df.empty:
                    df = self._normalize_options_chain(df, symbol)
                    if "oi_change" in df.columns and float(df["oi_change"].abs().sum()) == 0.0:
                        try:
                            nse_raw = self.nse.get_options_chain(symbol)
                            if nse_raw:
                                nse_df = self.nse.parse_options_chain(nse_raw)
                                if not nse_df.empty and "oi_change" in nse_df.columns:
                                    from prometheus.utils.indian_market import get_lot_size
                                    lot_mult = get_lot_size(symbol) if not df.attrs.get("is_contracts", False) else 1
                                    change_map = {
                                        (round(float(r["strike"]), 2), str(r["option_type"]).upper()): float(r["oi_change"]) * lot_mult
                                        for _, r in nse_df.iterrows()
                                        if r.get("oi_change") is not None
                                    }
                                    df["oi_change"] = df.apply(
                                        lambda row: change_map.get(
                                            (round(float(row["strike"]), 2), str(row["option_type"]).upper()),
                                            row["oi_change"]
                                        ),
                                        axis=1
                                    )
                                    df["oi_change"] = pd.to_numeric(df["oi_change"], errors="coerce").fillna(0)
                        except Exception as ne:
                            logger.debug(f"NSE oi_change enrichment failed for {symbol}: {ne}")

                    self.store.save_options_chain(df)
                    return df
            except Exception as e:
                logger.warning(f"Angel One option chain failed: {e}, falling back to NSE")

        # Fallback: NSE scraping
        raw = self.nse.get_options_chain(symbol)
        if raw is None:
            return pd.DataFrame()

        df = self.nse.parse_options_chain(raw)
        if not df.empty:
            df = self._normalize_options_chain(df, symbol)
            self.store.save_options_chain(df)

        return df

    def get_spot_price(self, symbol: str) -> Optional[float]:
        """Get current spot price from best available source."""
        ws_feed = getattr(self, "angelone_ws", None)
        if ws_feed is not None:
            try:
                ws_px = ws_feed.get_live_spot(symbol, max_age=5.0)
                if ws_px is not None and ws_px > 0:
                    return ws_px
            except Exception:
                pass

        # Try Kite first
        if self.kite.is_connected():
            prices = self.kite.get_ltp([symbol])
            if symbol in prices and prices[symbol] > 0:
                return prices[symbol]

        # Try Angel One second before falling back to delayed yfinance
        if self.angelone and hasattr(self.angelone, "_ensure_connected") and self.angelone._ensure_connected():
            try:
                from prometheus.data.rate_limiter import EndpointCategory, PriorityTier
                lookup_sym = "NIFTY 50" if symbol == "NIFTY" else ("NIFTY BANK" if symbol in ("BANKNIFTY", "NIFTY BANK") else ("NIFTY FIN SERVICE" if symbol in ("FINNIFTY", "NIFTY FIN SERVICE") else symbol))
                token = (
                    self.angelone.INDEX_TOKENS.get(lookup_sym)
                    or self.angelone.INDEX_TOKENS.get(symbol)
                    or self.angelone.STOCK_TOKENS.get(symbol)
                )
                exchange = self.angelone.INDEX_EXCHANGES.get(lookup_sym) or self.angelone.INDEX_EXCHANGES.get(symbol, "NSE")
                if token and hasattr(self.angelone, "rate_limiter") and self.angelone.rate_limiter:
                    if self.angelone.rate_limiter.acquire(
                        endpoint=EndpointCategory.QUOTES,
                        priority=PriorityTier.P2_POSITION_MONITOR,
                        timeout=5.0,
                    ):
                        res = self.angelone._obj.ltpData(exchange, lookup_sym, token)
                        if res and res.get("status") and res.get("data"):
                            ltp = float(res["data"].get("ltp", 0.0) or 0.0)
                            if ltp > 0:
                                return ltp
            except Exception as e:
                logger.debug(f"get_spot_price: Angel One ltpData failed for {symbol}: {e}")

        # yfinance fallback
        return self.yf.get_current_price(symbol)
