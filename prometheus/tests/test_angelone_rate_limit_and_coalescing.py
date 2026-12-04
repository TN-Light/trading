# ============================================================================
# PROMETHEUS — Tests: AngelOne Single-Session Limiter & Cache Coalescing
# ============================================================================

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, date, timedelta
from unittest.mock import MagicMock, patch
import types
import time

import pandas as pd
import pytest

from prometheus.data.angelone_fetcher import AngelOneFetcher
from prometheus.data.engine import DataEngine
from prometheus.data.rate_limiter import (
    EndpointCategory,
    PrioritizedTokenBucketLimiter,
    PriorityTier,
)
from prometheus.utils.indian_market import IST


def _make_ohlcv_df(dates_and_times, base_price=52000.0) -> pd.DataFrame:
    rows = []
    for i, ts in enumerate(dates_and_times):
        p = base_price + i * 10.0
        rows.append(
            {
                "timestamp": pd.Timestamp(ts, tz=IST),
                "open": p,
                "high": p + 15.0,
                "low": p - 15.0,
                "close": p + 5.0,
                "volume": 0,
            }
        )
    return pd.DataFrame(rows)


def _make_engine_with_fake_angelone(fake_fetcher=None):
    if fake_fetcher is None:
        limiter = PrioritizedTokenBucketLimiter()
        fake_fetcher = MagicMock()
        fake_fetcher.rate_limiter = limiter
        fake_fetcher._rate_limiter = limiter
        fake_fetcher.get_ltp_by_token = MagicMock(return_value=None)
    with patch(
        "prometheus.data.angelone_fetcher.create_angelone_fetcher",
        return_value=fake_fetcher,
    ), patch("prometheus.data.store.DataStore", return_value=MagicMock()):
        return DataEngine()


def test_data_engine_shares_single_angelone_fetcher_and_rate_limiter():
    """DataEngine must reuse one AngelOneFetcher session + limiter across historical and option chain."""
    limiter = PrioritizedTokenBucketLimiter()
    fake_fetcher = MagicMock()
    fake_fetcher.rate_limiter = limiter
    fake_fetcher._rate_limiter = limiter

    with patch(
        "prometheus.data.angelone_fetcher.create_angelone_fetcher",
        return_value=fake_fetcher,
    ) as mock_create, patch("prometheus.data.store.DataStore", return_value=MagicMock()):
        de = DataEngine()

    assert mock_create.call_count == 1
    assert de.angelone is fake_fetcher
    assert de.angelone_options is not None
    assert de.angelone_options._fetcher is fake_fetcher
    assert de.angelone_options._fetcher.rate_limiter is de.angelone.rate_limiter


def test_vix_and_vpr60_route_via_historical_and_trigger_ab1021_cooldown():
    """VIX and VPR60 fetches must acquire EndpointCategory.HISTORICAL and honor AB1021 cooldown."""
    limiter = PrioritizedTokenBucketLimiter()
    acquire_calls = []
    orig_acquire = limiter.acquire

    def spy_acquire(*args, **kwargs):
        endpoint = kwargs.get("endpoint", args[0] if args else None)
        acquire_calls.append(endpoint)
        return orig_acquire(*args, **kwargs)

    limiter.acquire = spy_acquire

    fake_obj = MagicMock()
    fake_fetcher = AngelOneFetcher.__new__(AngelOneFetcher)
    fake_fetcher.rate_limiter = limiter
    fake_fetcher._rate_limiter = limiter
    fake_fetcher._obj = fake_obj
    fake_fetcher._ensure_connected = MagicMock(return_value=True)

    de = _make_engine_with_fake_angelone(fake_fetcher=fake_fetcher)

    # 1. AB1021 response on VIX must route through HISTORICAL and set 20s cooldown
    fake_obj.getCandleData.return_value = {
        "status": False,
        "errorcode": "AB1021",
        "message": "TooManyRequests",
    }
    de._fetch_vix_live()

    assert acquire_calls == [EndpointCategory.HISTORICAL]
    assert limiter.is_in_cooldown(EndpointCategory.HISTORICAL) is True
    assert limiter.get_remaining_cooldown(EndpointCategory.HISTORICAL) > 10.0

    # 2. Reset cooldown and verify VPR60 also routes through HISTORICAL
    limiter.reset_cooldown(EndpointCategory.HISTORICAL)
    acquire_calls.clear()
    fake_obj.getCandleData.return_value = {
        "status": True,
        "data": [
            ["2026-10-01T09:15:00+05:30", 14.0, 15.0, 13.5, 14.2 + (i * 0.05), 0]
            for i in range(30)
        ],
    }
    pct, regime = de.get_vpr60()

    assert acquire_calls == [
        EndpointCategory.HISTORICAL,
        EndpointCategory.HISTORICAL,
    ]  # 90d VIX history + live VIX check both strictly use HISTORICAL bucket
    assert 0.0 <= pct <= 1.0
    assert regime in ("LOW_VOL", "NORMAL_VOL", "HIGH_VOL")


def test_concurrent_fetch_historical_coalesces_and_reuses_superset_days():
    """Concurrent calls across threads for 5d and 3d must coalesce into 1 upstream fetch."""
    de = _make_engine_with_fake_angelone()
    de.historical_source = "angelone"

    now_ist = datetime(2026, 12, 4, 10, 30, tzinfo=IST)
    today_d = now_ist.date()
    timestamps = [
        datetime(2026, 11, 30, 9, 15),
        datetime(2026, 12, 1, 9, 15),
        datetime(2026, 12, 2, 9, 15),
        datetime(2026, 12, 3, 9, 15),
        datetime(2026, 12, 4, 10, 15),
    ]
    df_5d = _make_ohlcv_df(timestamps)

    fetch_counter = {"count": 0, "days_seen": []}

    def slow_fetch(source, symbol, start_date, end_date, interval, days):
        fetch_counter["count"] += 1
        fetch_counter["days_seen"].append(days)
        time.sleep(0.12)
        if days >= 10:
            extra_ts = [datetime(2026, 11, 25, 9, 15)] + timestamps
            return _make_ohlcv_df(extra_ts)
        return df_5d.copy()

    de._fetch_with_retry = slow_fetch
    de._clean_ohlcv = lambda df, source="", interval="": df

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now_ist if tz is None else now_ist.astimezone(tz)

    with patch("prometheus.data.engine.datetime", FixedDatetime), patch(
        "prometheus.utils.indian_market.is_trading_day", return_value=True
    ):
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs_5d = [
                pool.submit(de.fetch_historical, "NIFTY BANK", 5, "15minute")
                for _ in range(3)
            ]
            # Small stagger so the first 5d call enters the single-flight lock first
            time.sleep(0.02)
            futs_3d = [
                pool.submit(de.fetch_historical, "NIFTY BANK", 3, "15minute")
                for _ in range(3)
            ]
            res_5d = [f.result() for f in futs_5d]
            res_3d = [f.result() for f in futs_3d]

        # Requesting MORE days than cached (10 > 5) must still hit upstream cleanly
        res_10d = de.fetch_historical("NIFTY BANK", 10, "15minute")

    assert fetch_counter["count"] == 2  # 1 coalesced 5d batch + 1 10d batch
    assert fetch_counter["days_seen"] == [5, 10]
    assert all(len(df) == 5 for df in res_5d)
    assert all(len(df) == 4 for df in res_3d)  # Dec 01..Dec 04 slice of 5d batch
    assert all(pd.to_datetime(df.iloc[-1]["timestamp"]).date() == today_d for df in res_3d)
    assert len(res_10d) == 6


def test_live_intraday_45s_ttl_and_same_day_grace_fallback_vs_stale_rejection():
    """Preserve full 45s live intraday TTL, fall back to <900s same-day cache, reject yesterday cache."""
    de = _make_engine_with_fake_angelone()
    de.historical_source = "angelone"
    de._clean_ohlcv = lambda df, source="", interval="": df

    now_ist = datetime(2026, 12, 4, 10, 30, tzinfo=IST)
    today_df = _make_ohlcv_df([datetime(2026, 12, 4, 9, 15), datetime(2026, 12, 4, 10, 15)])
    yesterday_df = _make_ohlcv_df([datetime(2026, 12, 3, 9, 15), datetime(2026, 12, 3, 15, 15)])

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now_ist if tz is None else now_ist.astimezone(tz)

    fake_clock = {"t": 1000.0}
    upstream = {"count": 0, "fail": False}

    def fake_fetch(source, symbol, start_date, end_date, interval, days):
        upstream["count"] += 1
        if upstream["fail"]:
            return pd.DataFrame()
        return today_df.copy()

    de._fetch_with_retry = fake_fetch

    with patch("prometheus.data.engine.datetime", FixedDatetime), patch(
        "prometheus.utils.indian_market.is_trading_day", return_value=True
    ), patch("prometheus.data.engine.time.time", side_effect=lambda: fake_clock["t"]):
        # 1. Populate at t=1000.0
        df1 = de.fetch_historical("NIFTY 50", days=5, interval="15minute")
        assert len(df1) == 2
        assert upstream["count"] == 1

        # 2. At t=1038.0 (38s elapsed < 45s): MUST hit _mem_cache even in live trading hours
        fake_clock["t"] = 1038.0
        df2 = de.fetch_historical("NIFTY 50", days=5, interval="15minute")
        assert len(df2) == 2
        assert upstream["count"] == 1

        # 3. At t=1200.0 (200s elapsed > 45s TTL, < 900s grace): upstream fails -> same-day fallback
        fake_clock["t"] = 1200.0
        upstream["fail"] = True
        df3 = de.fetch_historical("NIFTY 50", days=5, interval="15minute")
        assert len(df3) == 2
        assert upstream["count"] == 2

        # 4. bypass_mem_cache=True must NOT serve grace fallback when caller forces uncached check
        df4 = de.fetch_historical("NIFTY 50", days=5, interval="15minute", bypass_mem_cache=True)
        assert df4.empty

        # 5. Stale yesterday cache in _mem_cache must NEVER be returned even within grace window
        de.clear_mem_cache()
        de._mem_cache["NIFTY 50:15minute:5"] = (yesterday_df.copy(), fake_clock["t"] - 10.0)
        df5 = de.fetch_historical("NIFTY 50", days=5, interval="15minute")
        assert df5.empty


def test_fetch_with_retry_skips_outer_retry_when_angelone_in_historical_cooldown():
    """Outer _fetch_with_retry must abort immediately if AngelOne triggered HISTORICAL cooldown."""
    limiter = PrioritizedTokenBucketLimiter()
    fake_fetcher = MagicMock()
    fake_fetcher.rate_limiter = limiter
    fake_fetcher._rate_limiter = limiter

    de = _make_engine_with_fake_angelone(fake_fetcher=fake_fetcher)
    de.fetch_retries = 3

    attempts = {"count": 0}

    def fake_fetch_from_source(source, symbol, start_date, end_date, interval, days):
        attempts["count"] += 1
        limiter.set_cooldown(20.0, endpoint=EndpointCategory.HISTORICAL)
        return pd.DataFrame()

    de._fetch_from_source = fake_fetch_from_source

    t0 = time.monotonic()
    res = de._fetch_with_retry("angelone", "NIFTY BANK", "2026-12-01", "2026-12-04", "15minute", 3)
    elapsed = time.monotonic() - t0

    assert res.empty
    assert attempts["count"] == 1
    assert elapsed < 0.5
