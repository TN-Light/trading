# Forensic Market & System Audit — Thursday, December 17, 2026

- **Audit Timestamp:** `2026-12-17 15:51 IST` (`15:15:00` square-off check verified; `0` open positions; Task Scheduler `\PrometheusSignalService` started at laptop logon `09:18:52`, `cmd PID 28348 -> python PID 20696 / 29000` on commit `ff3cc63`; `16:00` EOD cron pending at session close)
- **Primary Sources Verified:** `reports/papertrade/live_ledger.sqlite`, `reports/papertrade/live_ledger.csv`, `reports/papertrade/daily_performance_ledger.csv`, `reports/papertrade/monthly_performance_tracker.md`, `data/prometheus.db`, `logs/prometheus_service_20261217_091908.log`, `logs/prometheus.log`, Angel One `15minute` / `60minute` OHLCV & live option-chain captures

---

## 1. Full-Day Market Profile (`Dec 17`: Morning Reversal Bottom → Counter-Trend V-Bounce → Afternoon Range Pin)

| Instrument | Dec 16 `15:30` Close | Dec 17 Open (`Gap`) | `09:15–09:30` ORB Range (`Width`) | Session Low (`Bar`) / High (`Bar`) | `15:15` / `15:30` Close | Day Chg vs Dec 16 | Full Range (`%`) | `15m ADX` (`09:15→12:00→15:15`) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **NIFTY 50 (`5-DTE` `Dec 22`)** | 25,666.70 | 25,596.20 (`-0.27%`) | 25,470.05–25,596.20 (`126.15`) | 25,455.90 (`09:45`) / 25,679.65 (`15:15`) | **25,662.55** | `-4.15` (`-0.02%`) | 223.75 (`0.88%`) | `37.7 → 36.3 → 17.8` |
| **NIFTY BANK (`12-DTE` `Dec 29`)** | 63,250.95 | 63,194.75 (`-0.09%`) | 62,860.15–63,221.35 (`361.20`) | 62,860.15 (`09:30`) / 63,702.70 (`14:15`) | **63,610.00** | `+359.05` (`+0.57%`) | 842.55 (`1.34%`) | `34.3 → 24.1 → 15.1` |
| **SENSEX (`0-DTE` `Dec 17` Expiry)** | 83,536.51 | 83,407.57 (`-0.15%`) | 82,955.14–83,407.57 (`452.43`) | 82,946.72 (`09:45`) / 83,669.79 (`15:15`) | **83,641.06** | `+104.55` (`+0.13%`) | 723.07 (`0.87%`) | `39.5 → 35.0 → 16.5` |

- **INDIA VIX (Angel One):** Prev Close `14.61` → Open `14.58`, High `14.95`, Low `14.09`, Close `14.17` (`-3.0%`).
- **Higher Timeframe (`1H`) Context (`EMA20` vs `EMA50`):**
  - `NIFTY 50`: `EOD Close 25,662.55 < EMA20 25,704.63 < EMA50 25,759.53` → **`BEARISH` all day**
  - `NIFTY BANK`: `EOD Close 63,610.00 < EMA20 63,615.62 < EMA50 63,786.49` → **`BEARISH` (briefly `NEUTRAL` 13:15–14:00)**
  - `SENSEX`: `EOD Close 83,641.06 < EMA20 83,756.64 < EMA50 83,953.58` → **`BEARISH` all day**
- **Market Structure Chronology:**
  1. **Morning Flush Spared Shorting at the Exact Bottom (`09:15–09:45`):** Wide `09:15–09:30` ORBs (`126` / `361` / `452` pts) absorbed the opening dip. Both `NIFTY 50` (`25,473.60` close vs `25,470.05` ORB low) and `SENSEX` (`82,992.80` close vs `82,955.14` ORB low) refused to close below `ORB_low - buffer`, blocking morning `BUY_PE` right before V-rebounds of `+224 pts` (NIFTY) and `+723 pts` (SENSEX).
  2. **Counter-Trend Midday Rally Inside `1H BEARISH` (`10:00–12:00`):** Rebound stayed below `1H EMA20/EMA50` across all 3 indices (`bull_score = -999.0` under `golden_mode=True`). At `10:15:15`, `NIFTY BANK` triggered 1 `[PA-MOMENTUM] Climax plunge veto for BUY_PE` (`1.86x ATR`), avoiding shorting an upward expansion bar (`63,280 -> 63,702`).
  3. **Flat / Choppy Afternoon Pin (`12:00–15:30`):** Across the final 3.5 hours, `NIFTY 50` drifted in `[25,589, 25,679]` (`-4.15 pts` on the day) and `SENSEX` pinned in `[83,373, 83,669]` (`+104.55 pts`, closing right around `83,641`), collapsing `15m ADX` from `35–39.5` down to `15.1–17.8`.

---

## 2. Clean-Room Population & Strategy Audit (`Dec 17`: `0` Live / `0` Sandbox Trades)

### Ledger Reconciliation (`reports/papertrade/live_ledger.sqlite`, Query Verified `N = 47`)
| Population | Trades | W / L | Win Rate | Gross P&L (Rs) | Costs (Rs) | Net P&L (Rs) | Live Equity Impact |
|:---|:---:|:---:|:---:|---:|---:|---:|:---|
| **Tier S** | 1 | 1 / 0 | **100.0%** | +240.51 | 85.15 | **+155.36** | Untouched (`0` Dec 17 trades) |
| **Tier B** | 5 | 3 / 2 | 60.0% | +1,088.48 | 428.59 | **+659.89** | Untouched (`0` Dec 17 trades) |
| **Operational Live (`S + A + B`)** | **6** | **4 / 2** | **66.7%** | **+1,328.99** | **513.74** | **+815.25** | **Rs 100,815.25 (`0.00%` DD today)** |
| **Sandbox (`Tier C`)** | 41 | 14 / 27 | 34.1% | -8,670.68 | 4,131.52 | -12,802.20 | Rs 0.00 (Segregated) |
| **Total Population (`S + B + C = 47`)** | **47** | **18 / 29** | **38.3%** | **-7,341.69** | **4,645.26** | **-11,986.95** | SQLite == CSV == Trackers |

---

## 3. Afternoon Post-Mortem: Why `SENSEX` `0-DTE BULL_PUT_SPREAD` Did Not Fire (`12:30–14:58`)

At `12:00 IST`, our interim outlook noted `SENSEX` (`0-DTE`) tight range (`0.68% <= 1.20%`) and spot above VWAP (`83,480 > 83,267`) could trigger a `BULL_PUT_SPREAD` after `12:30` via [credit_spread.py](file:///c:/Users/amanu/Desktop/Trading/prometheus/strategies/credit_spread.py#L313-L338) (`0-DTE stale-1H override`) **conditional on non-Short-Gamma GEX and >= `Rs 15.00` credit**. Full afternoon replay of live `options_chain` (`1,932` SENSEX rows across `34` afternoon timestamps) proves why **zero** credit spreads executed across all **`33`** post-`12:30` scans:

1. **Dealer Short Gamma Pin Across `32 / 33` Afternoon Scans (`net_gex = -3.3B` to `-225.3B`):**
   - Heavy Put OI concentrated at **`83,000 PE` (`10.2M–10.9M`)** and rolled up to **`83,500 PE` (`14.38M` by `14:58`)** while Call OI peaked higher (`83,700–84,000 CE`), placing `Zero Gamma Level (ZGL)` at **`83,515–83,824`** (above live spot `83,386–83,623` on nearly every scan).
   - Consequently, [credit_spread.py](file:///c:/Users/amanu/Desktop/Trading/prometheus/strategies/credit_spread.py#L122-L127) logged `Dealer Short Gamma regime (net_gex < -0.5)` on **`32`** of `33` afternoon SENSEX evaluations (`12:45–14:58`).
2. **At `13:45:27` (The One Scan Clearing GEX), `400-pt` OTM `0-DTE` Credit Was Only `Rs 1.05` (`<< Rs 15.00` Fee Floor):**
   - At `13:45:27` (`spot = 83,521.55`), SENSEX briefly poked above `ZGL`, clearing the GEX ban and triggering `CreditSpread 0-DTE stale-1H override for SENSEX (Range 0.84% <= 1.20%, Bullish=True)` as modeled.
   - However, because `today_low` was `82,946.72` and `min_index_buffer = 400.0`, the sub-morning-low `0-DTE` Put Spread (`82,900 PE = Rs 3.30` / `82,600 PE = Rs 2.30`) quoted only **`Rs 1.05` net credit** (`Rs 21` gross per lot vs `~Rs 115–125` 4-leg statutory fees), and `credit_spread.py:584` cleanly rejected it (`Net credit Rs 1.05 < Rs 15.00 minimum threshold`).

---

## 4. Code & System Telemetry Findings (`46` Scans, `901` Service Lines)

### Runtime & Resilience Metrics
- **Cadence & WebSocket Efficiency:** Executed **`46` scans** (`09:30:28`–`14:58:47`: `13` 15-minute scans + `33` 3-minute `0-DTE` Power Hour scans), **`212` `WS LIVE BARS` hits** (`129` `15minute` + `83` `60minute`), **`45` `60m` memory-cache hits**, and **`139` Angel One option-chain fetches** (`5,796` rows saved in `data/prometheus.db`).
- **Auto-Recovery Telemetry:**
  - *Cold-Boot Wi-Fi Delay (`09:19:15–09:20:36`):* Initial DNS failures cleared cleanly; Telegram connected (`09:20:26`) and sent startup/reset alerts (`09:20:27–09:20:28`, `130` OK probes vs `2` brief relay DNS blips at `11:40:34` & `12:04:48` seamlessly handled via `api.telegram.org` failover); Angel One login & `SmartWebSocketV2` started `09:20:35–09:20:36`.
  - *2-Hour WS Reconnects (`12:19:05`, `14:18:54`):* Both `Connection closed due to max retry attempts reached` events recovered automatically in `3–4s` (`12:19:09`, `14:18:57`). Post-reconnect scan at `12:30` hit 1 NIFTY BANK REST rate limit and served same-day `<1080s` memory cache cleanly.
  - *Morning `60m` Rate Limits (`09:30–10:15`):* `13` Angel One rate limits (`7` chunk failures, `6` `Synthesized 22 1-Hour candles` fallbacks) all resolved once caches populated (`10:30+` = `0 REST HISTORICAL` calls under WS).
- **CreditSpread Skip Accounting (`138` total = `100%` accounted):** `39` pre-`12:30` window + `66` DTE `> limit` (`33` NIFTY `5-DTE > 3`, `33` BN `12-DTE > 1`) + `32` SENSEX Short Gamma + `1` SENSEX low credit (`Rs 1.05 < Rs 15.00`).

### Technical Bugs & Calibration Fixes Implemented (`ff3cc63 -> HEAD`)
1. **Fixed `calculate_supertrend` Ratchet-Comparison Defect ([prometheus/signals/technical.py](file:///c:/Users/amanu/Desktop/Trading/prometheus/signals/technical.py#L500-L561)):**
   - Replaced raw `upper_band[i - 1]` / `lower_band[i - 1]` comparisons with canonical ratcheted `final_up` / `final_dn` band tracking (`close > final_up` for Bullish flip, `close < final_dn` for Bearish flip).
   - **Verified Post-Fix on Dec 17 Candles:** `NIFTY BANK` cleanly flipped `+1` at `12:00` (`63,492.80 > 63,457.73`), `SENSEX` at `12:30` (`83,564.52 > 83,563.00`), and `NIFTY 50` at `14:00` (`25,658.30 > 25,651.05`). Entry counts for Dec 17 remain unchanged (`0` trades) since `1H` trend stayed `BEARISH` all day, while `supertrend_exit` now detects reversals accurately.
2. **Fixed GEX `dte` Passing & Crore Unit Normalization ([prometheus/signals/gamma_engine.py](file:///c:/Users/amanu/Desktop/Trading/prometheus/signals/gamma_engine.py), [prometheus/strategies/credit_spread.py](file:///c:/Users/amanu/Desktop/Trading/prometheus/strategies/credit_spread.py), [prometheus/signals/tier_classifier.py](file:///c:/Users/amanu/Desktop/Trading/prometheus/signals/tier_classifier.py), [prometheus/main.py](file:///c:/Users/amanu/Desktop/Trading/prometheus/main.py)):**
   - Extracted shared `normalize_net_gex_cr(net_gex, net_gex_cr=None)` helper in `gamma_engine.py` and applied it uniformly across both `credit_spread.py` and `tier_classifier.py` so raw INR values (`-70B` -> `-7,016 Cr`, `-2M` -> `-0.20 Cr`) match `-0.5 Cr` / `+1.5 Cr` thresholds without breaking Crore unit tests.
   - Updated `main.py` GEX call sites (`2310`, `2400`, `2695`) to pass actual `days_to_expiry(symbol)` (`dte=0.0` on expiry days) and propagate `net_gex_cr` cleanly into `evaluate_spread` and signal dictionaries.
   - Added 4 adversarial regression tests in [prometheus/tests/test_dec17_supertrend_and_gex_fixes.py](file:///c:/Users/amanu/Desktop/Trading/prometheus/tests/test_dec17_supertrend_and_gex_fixes.py).
3. **`0-DTE` Sub-Morning-Low Put Spread Economics:** After a morning downside flush followed by V-recovery, short strikes placed below `today_low - 100` + `400-pt` OTM buffer yield `< Rs 3` gross on `0-DTE`, structurally unable to clear `Rs 15.00` fee floor.

---

## 5. End-of-Session Verification
- Recorded `2026-12-17` idempotently into `reports/papertrade/daily_performance_ledger.csv` and `reports/papertrade/monthly_performance_tracker.md` (`Live 0T`, `Sandbox 0T`, `Equity Rs 100,815.25`, `Cumulative_PnL -11,986.95`).
- **Full Repository Suite (`python -m pytest prometheus/papertrade/tests/ prometheus/tests/ -q`):** **`958 passed in 174.61s (0:02:54)`** (`0` failures, `0` skipped).
- `PrometheusSignalService` confirmed healthy & standing by post-close (`cmd PID 28348 -> python PID 20696 / 29000` prior to code-fix restart).
