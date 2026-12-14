"""Tests for lossless option-chain cold archival, SmartWebSocketV2 cache/bar
builder, HISTORICAL rate-limit acquire guard, 120s 15m cache TTL, and
Tier-C isolation from active scan symbols.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from unittest.mock import MagicMock

import pandas as pd
import pytest

from prometheus.data.angelone_fetcher import AngelOneFetcher, SmartAPIRateLimiter
from prometheus.data.angelone_options import AngelOneOptionChain
from prometheus.data.angelone_ws import AngelOneWebSocketFeed, IntradayBarBuilder, align_ist_bucket
from prometheus.data.engine import DataEngine
from prometheus.data.price_micro_cache import MicroCacheEntry, SharedPriceMicroCache, get_shared_micro_cache
from prometheus.data.rate_limiter import EndpointCategory, PrioritizedTokenBucketLimiter
from prometheus.data.store import DataStore
from prometheus.main import Prometheus
from prometheus.utils.indian_market import IST


def test_datastore_archives_options_chain_before_pruning(tmp_path):
    """prune_old_data must cold-archive rows older than options_days to .csv.gz before deletion."""
    db_file = tmp_path / "prom.db"
    store = DataStore(db_path=str(db_file))

    old_ts = (datetime.now() - timedelta(days=45)).strftime("%Y-%m-%d 12:30:00")
    old_date = old_ts[:10]
    new_ts = (datetime.now() - timedelta(days=2)).strftime("%Y-%m-%d 12:30:00")

    df = pd.DataFrame([
        {
            "timestamp": old_ts, "symbol": "NIFTY 50", "expiry": "2026-10-29",
            "strike": 25000.0, "option_type": "CE", "ltp": 120.5,
            "bid": 120.0, "ask": 121.0, "volume": 5000, "oi": 100000,
            "oi_change": 1500, "iv": 13.2,
        },
        {
            "timestamp": new_ts, "symbol": "SENSEX", "expiry": "2026-12-10",
            "strike": 84500.0, "option_type": "PE", "ltp": 85.0,
            "bid": 84.5, "ask": 85.5, "volume": 3000, "oi": 50000,
            "oi_change": 500, "iv": 14.0,
        },
    ])
    store.save_options_chain(df)

    # First prune: archives old_ts row and deletes only old_ts from SQLite
    store.prune_old_data(options_days=30)

    arch_file = tmp_path / "options_archive" / f"options_chain_{old_date}.csv.gz"
    assert arch_file.exists(), "Old option chain date must be cold-archived before SQLite deletion"
    arch_df = pd.read_csv(arch_file, compression="gzip")
    assert len(arch_df) == 1
    assert arch_df.iloc[0]["symbol"] == "NIFTY 50"
    assert float(arch_df.iloc[0]["ltp"]) == 120.5

    # Recent row stays in SQLite
    recent = store.get_options_chain("SENSEX", "2026-12-10")
    assert len(recent) == 1

    # Old row removed from hot SQLite
    old_hot = store.get_options_chain("NIFTY 50", "2026-10-29")
    assert old_hot.empty

    # Fail-safe: if archival fails, rows must NOT be deleted from SQLite
    older_new_ts = (datetime.now() - timedelta(days=35)).strftime("%Y-%m-%d 13:00:00")
    store.save_options_chain(pd.DataFrame([{
        "timestamp": older_new_ts, "symbol": "NIFTY BANK", "expiry": "2026-11-05",
        "strike": 64000.0, "option_type": "CE", "ltp": 210.0,
        "volume": 100, "oi": 2000, "oi_change": 0, "iv": 12.0,
    }]))
    store.archive_options_chain_before = MagicMock(side_effect=OSError("disk full"))
    store.prune_old_data(options_days=30)
    preserved = store.get_options_chain("NIFTY BANK", "2026-11-05")
    assert len(preserved) == 1


def test_angelone_ws_tick_parsing_cache_and_inverted_bid_ask_guard():
    """WebSocket parser must convert paise->rupees, guard SDK swapped bid/ask, and feed live VIX/spot."""
    cache = SharedPriceMicroCache(default_ttl=5.0)
    feed = AngelOneWebSocketFeed(credential_provider=lambda: None, micro_cache=cache)
    now_m = time.monotonic()

    # Core index tick (NIFTY 50: 25888.80)
    feed.handle_parsed_tick({
        "token": "99926000",
        "last_traded_price": 2588880,
        "exchange_timestamp": 1796884800000,
    }, now_mono=now_m)
    assert feed.get_live_spot("NIFTY 50") == pytest.approx(25888.80)

    # Core INDIA VIX tick (14.12) on verified OpenAPIScripMaster token 99926017
    feed.handle_parsed_tick({
        "token": "99926017",
        "last_traded_price": 1412,
    }, now_mono=now_m)
    assert feed.get_live_vix() == pytest.approx(14.12)

    # Option SnapQuote with SDK-swapped best_5_buy_data > best_5_sell_data
    feed.subscribe_option_tokens([{
        "exchange": "BFO",
        "tradingsymbol": "SENSEX26DEC84500CE",
        "symboltoken": "880011",
    }])
    feed.handle_parsed_tick({
        "token": "880011",
        "last_traded_price": 15525,  # Rs 155.25
        "open_interest": 125000,
        "volume_trade_for_the_day": 450000,
        "best_5_buy_data": [{"price": 15600}],   # intentionally higher
        "best_5_sell_data": [{"price": 15450}],  # intentionally lower
    }, now_mono=now_m)
    entry = cache.get("880011", max_age=2.0)
    assert entry is not None
    assert entry.source == "websocket"
    assert entry.price == pytest.approx(155.25)
    assert entry.bid == pytest.approx(154.50)
    assert entry.ask == pytest.approx(156.00)
    assert entry.bid <= entry.ask


def test_intraday_bar_builder_gap_detection_and_nse_60m_alignment():
    """IntradayBarBuilder merges continuous WS bars onto REST seed and falls back after tick gaps."""
    builder = IntradayBarBuilder(max_gap_sec=90.0)
    today_d = datetime.now(IST).date()

    # Check 60-minute NSE 09:15 offset alignment
    t_sample = datetime(today_d.year, today_d.month, today_d.day, 10, 42, 0)
    assert align_ist_bucket(t_sample, "60minute") == datetime(today_d.year, today_d.month, today_d.day, 10, 15, 0)
    assert align_ist_bucket(t_sample, "15minute") == datetime(today_d.year, today_d.month, today_d.day, 10, 30, 0)

    seed_15m = pd.DataFrame([
        {
            "timestamp": datetime(today_d.year, today_d.month, today_d.day, 9, 15),
            "open": 25800.0, "high": 25820.0, "low": 25790.0, "close": 25810.0, "volume": 0.0,
        },
        {
            "timestamp": datetime(today_d.year, today_d.month, today_d.day, 9, 30),
            "open": 25810.0, "high": 25840.0, "low": 25805.0, "close": 25830.0, "volume": 0.0,
        },
    ])
    base_m = 1000.0
    builder.seed("NIFTY 50", "15minute", seed_15m, now_mono=base_m)
    # Feed overlapping tick in 09:30 bucket + new ticks in 09:45 bucket
    builder.on_tick("NIFTY 50", 25850.0, tick_dt_ist=datetime(today_d.year, today_d.month, today_d.day, 9, 44, 0), now_mono=base_m + 10.0)
    builder.on_tick("NIFTY 50", 25860.0, tick_dt_ist=datetime(today_d.year, today_d.month, today_d.day, 9, 46, 0), now_mono=base_m + 20.0)
    builder.on_tick("NIFTY 50", 25890.0, tick_dt_ist=datetime(today_d.year, today_d.month, today_d.day, 9, 55, 0), now_mono=base_m + 30.0)

    merged = builder.get_merged_bars_if_healthy("NIFTY 50", "15minute", today_d=today_d, max_stale_sec=90.0, now_mono=base_m + 40.0)
    assert merged is not None
    assert len(merged) == 3
    # Overlapping 09:30 bucket preserved seed open (25810) and expanded high to 25850
    row_0930 = merged[merged["timestamp"] == pd.Timestamp(datetime(today_d.year, today_d.month, today_d.day, 9, 30))].iloc[0]
    assert row_0930["open"] == 25810.0
    assert row_0930["high"] == 25850.0
    assert row_0930["close"] == 25850.0

    # Tick gap > 90s must invalidate local WS merge until REST backfill re-seeds
    builder.on_tick("NIFTY 50", 25910.0, tick_dt_ist=datetime(today_d.year, today_d.month, today_d.day, 10, 5, 0), now_mono=base_m + 150.0)
    assert builder.get_merged_bars_if_healthy("NIFTY 50", "15minute", today_d=today_d, max_stale_sec=90.0, now_mono=base_m + 155.0) is None


def test_angelone_fetcher_aborts_chunk_when_acquire_times_out():
    """fetch_historical must NOT invoke getCandleData when rate_limiter.acquire returns False."""
    limiter = MagicMock()
    limiter.acquire.return_value = False

    fake_obj = MagicMock()
    fetcher = AngelOneFetcher.__new__(AngelOneFetcher)
    fetcher.rate_limiter = limiter
    fetcher._rate_limiter = limiter
    fetcher._obj = fake_obj
    fetcher._ensure_connected = MagicMock(return_value=True)

    df = fetcher.fetch_historical("NIFTY 50", days=5, interval="15minute")
    assert df.empty
    assert fake_obj.getCandleData.call_count == 0


def test_data_engine_ws_fast_path_15m_ttl_and_option_micro_cache():
    """Verify 120s 15m TTL, zero-REST WS spot/VIX/bar paths, and WS option LTP fast-path."""
    with patch_engine_env() as de:
        assert de._mem_cache_ttl_seconds == 45.0
        assert de._get_mem_cache_ttl("15minute", True, True) >= 120.0
        assert de._get_mem_cache_ttl("60minute", True, True) >= 300.0

        shared_mc = get_shared_micro_cache()
        shared_mc.clear()
        ws = AngelOneWebSocketFeed(credential_provider=lambda: None, micro_cache=shared_mc)
        now_d = datetime.now(IST)
        today_d = now_d.date()

        ws.handle_parsed_tick({"token": "99926000", "last_traded_price": 2591050})
        ws.handle_parsed_tick({"token": "99926017", "last_traded_price": 1395})
        de.angelone_ws = ws

        # Spot & VIX hit WS without touching REST
        assert de.get_spot_price("NIFTY 50") == pytest.approx(25910.50)
        assert de._fetch_vix_live() == pytest.approx(13.95)

        # Option token fast-path via AngelOneOptionChain.get_ltp_by_token skips batch_engine
        shared_mc.put("777123", MicroCacheEntry(
            price=215.40, bid=215.0, ask=215.8, open_interest=1000, volume=5000,
            timestamp=time.monotonic(), source="websocket", tradingsymbol="NIFTY26DEC26000CE",
        ))
        ao_opts = AngelOneOptionChain.__new__(AngelOneOptionChain)
        ao_opts._token_cache = {"NIFTY 50": [{"tradingsymbol": "NIFTY26DEC26000CE", "symboltoken": "777123"}]}
        ao_opts._get_batch_engine = MagicMock()
        assert ao_opts.get_ltp_by_token("NIFTY26DEC26000CE") == pytest.approx(215.40)
        assert ao_opts._get_batch_engine.call_count == 0
        shared_mc.clear()


from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def patch_engine_env():
    limiter = PrioritizedTokenBucketLimiter()
    fake_fetcher = MagicMock()
    fake_fetcher.rate_limiter = limiter
    fake_fetcher._rate_limiter = limiter
    with patch("prometheus.data.angelone_fetcher.create_angelone_fetcher", return_value=fake_fetcher), \
         patch("prometheus.data.store.DataStore", return_value=MagicMock()):
        yield DataEngine()


def test_tier_c_shadow_positions_never_block_active_scan_symbols():
    """Operational active symbol checks (include_tier_c=False) must ignore Tier C PaperCapture shadows."""
    app = Prometheus.__new__(Prometheus)
    app.position_monitor = MagicMock()
    app.position_monitor.active_count = 1
    app.position_monitor.get_positions.return_value = {
        "POS1": MagicMock(symbol="NIFTY 50"),
    }
    mock_pc = MagicMock()
    mock_pc.open_positions_view.return_value = [
        {"symbol": "SENSEX", "tier": "C"},
        MagicMock(symbol="NIFTY BANK", tier="B"),
    ]
    app._paper_capture = mock_pc

    # Default backward-compatible mode includes all
    assert app._get_active_positions_symbols() == {"NIFTY 50", "SENSEX", "NIFTY BANK"}
    assert app._get_active_positions_count() == 3

    # Operational mode excludes Tier C shadow on SENSEX
    assert app._get_active_positions_symbols(include_tier_c=False) == {"NIFTY 50", "NIFTY BANK"}
    assert app._get_active_positions_count(include_tier_c=False) == 2


def test_paper_capture_respects_capture_tier_c_toggle(tmp_path):
    """When capture_tier_c=False, LivePaperCapture skips Tier C/D while still recording Tier S/A/B."""
    from prometheus.paper_executor.live_bridge import CaptureConfig, LivePaperCapture

    cfg = CaptureConfig.from_settings({
        "paper_capture": {
            "enabled": True,
            "capture_tier_c": False,
            "csv_path": str(tmp_path / "ledger.csv"),
            "sqlite_path": str(tmp_path / "ledger.sqlite"),
            "min_option_buying_score": 0.0,
        }
    })
    assert cfg.capture_tier_c is False

    ltp_src = MagicMock()
    ltp_src.get_ltp.return_value = 150.0
    ltp_src.get_quote.return_value = None
    cap = LivePaperCapture(cfg, ltp_source=ltp_src)
    base_sig = {
        "symbol": "NIFTY 50",
        "tradingsymbol": "NIFTY26DEC26000CE",
        "instrument": "NIFTY26DEC26000CE",
        "action": "BUY_CE",
        "direction": "LONG",
        "entry_price": 150.0,
        "stop_loss": 140.0,
        "target": 170.0,
        "signal_score": 8.0,
        "trade_mode": "intraday",
        "strategy": "Golden_Setup",
        "strike": 26000.0,
        "option_type": "CE",
        "expiry": "2026-12-15",
    }

    assert cap.on_signal({**base_sig, "tier": "C"}) is None
    assert cap.on_signal({**base_sig, "tier": "D"}) is None
    tid_b = cap.on_signal({**base_sig, "tier": "B"})
    assert tid_b is not None


def test_start_websocket_feed_defers_auth_when_offline_at_boot():
    """start_websocket_feed must start deferred WS thread even if creds are None at offline boot."""
    fetcher = AngelOneFetcher.__new__(AngelOneFetcher)
    fetcher.api_key = "real_key"
    fetcher.client_code = "CLIENT1"
    fetcher.password = "pass"
    fetcher.totp_secret = "totp"
    fetcher.rate_limiter = PrioritizedTokenBucketLimiter()
    fetcher._rate_limiter = fetcher.rate_limiter
    fetcher._auth_token = None
    fetcher._feed_token = None
    fetcher._ensure_connected = MagicMock(return_value=False)

    with patch("prometheus.data.angelone_fetcher.create_angelone_fetcher", return_value=fetcher), \
         patch("prometheus.data.store.DataStore", return_value=MagicMock()), \
         patch("prometheus.data.angelone_ws.AngelOneWebSocketFeed._run_loop", return_value=None) as mock_loop:
        de = DataEngine()
        started = de.start_websocket_feed()
        assert started is True
        assert de.angelone_ws is not None
        de.stop_websocket_feed()
        assert mock_loop.call_count >= 1


def test_angelone_vix_token_and_calendar_day_relogin():
    """Verify verified INDIA VIX token 99926017 and automatic re-login across date rollover."""
    from datetime import timedelta

    fetcher = AngelOneFetcher("k", "c", "p", "t")
    assert fetcher.INDEX_TOKENS["INDIA VIX"] == "99926017"

    login_calls = []

    def fake_login():
        login_calls.append(1)
        fetcher._obj = MagicMock()
        fetcher._login_time = datetime.now()
        return True

    fetcher._login = fake_login
    fetcher._obj = MagicMock()
    # Even if < 6h elapsed across midnight, date rollover MUST re-login
    fetcher._login_time = datetime.now() - timedelta(days=1)
    assert fetcher._ensure_connected() is True
    assert len(login_calls) == 1


def test_angelone_ws_stop_start_never_resurrects_blocked_thread():
    """Calling stop() then start() while old thread is blocked in creds must retire old thread permanently."""
    import threading

    gate = threading.Event()
    calls = []

    def slow_creds():
        calls.append(1)
        gate.wait(timeout=1.0)
        return None

    ws = AngelOneWebSocketFeed(credential_provider=slow_creds)
    assert ws.start(allow_deferred_auth=True) is True
    old_event = ws._stop_event
    time.sleep(0.05)

    ws.stop(timeout=0.05)
    assert old_event.is_set()
    assert ws.start(allow_deferred_auth=True) is True
    new_event = ws._stop_event
    assert new_event is not old_event
    assert old_event.is_set() and not new_event.is_set()

    gate.set()
    ws.stop(timeout=0.5)


