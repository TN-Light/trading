# Forensic Market & System Audit — Monday, December 7, 2026

- **Audit Timestamp:** `2026-12-07 17:04 IST` (`0` open positions; `15:15` square-off + `16:00:15` EOD summary completed; daemon PID `13784 / 22888 / 18104` active on commit `09b1552`)
- **Primary Sources Verified:** `reports/papertrade/live_ledger.sqlite`, `reports/papertrade/daily_performance_ledger.csv`, `reports/papertrade/monthly_performance_tracker.md`, `data/prometheus.db`, `logs/prometheus_service_20261207_091008.log`, `logs/prometheus_service_20261207_131935.log`, `logs/prometheus.log`

---

## 1. Full-Day Market Profile (`Dec 07`: Oversized Morning ORB → Dead Intraday Compression)

| Instrument | Dec 04 Close | Dec 07 Open (Gap) | `09:15–09:45` ORB Range | Session Low / High (`09:15–15:00`) | Close (`14:45` bar) | Day Chg vs Dec 04 | Full Range (`%`) | `15m ADX` Trajectory |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **NIFTY 50 (`1-DTE` `Dec 08`)** | 25,698.90 | 25,726.90 (`+10.9 bps`) | 25,688.40–25,792.35 (`103.9`) | 25,677.00 / 25,796.45 | 25,753.05 | `+54.15` (`+21.1 bps`) | 119.45 (`0.46%`) | `17.6` → **`8.3`** |
| **NIFTY BANK (`22-DTE` `Dec 29`)** | 64,118.75 | 64,198.75 (`+12.5 bps`) | 63,951.75–64,277.00 (`325.2`) | 63,698.35 / 64,277.00 | 63,901.85 | `-216.90` (`-33.8 bps`) | 578.65 (`0.90%`) | `11.7` → `17.9` → `15.2` |
| **SENSEX (`3-DTE` `Dec 10`)** | 83,796.94 | 83,941.63 (`+17.3 bps`) | 83,796.74–84,123.47 (`326.7`) | 83,694.59 / 84,123.47 | 83,942.25 | `+145.31` (`+17.3 bps`) | 428.88 (`0.51%`) | `11.5` → **`5.5`** |

- **INDIA VIX (`yfinance`):** Steady at `15.00–15.21` all session (`42+` readings).
- **Afternoon Compression (`13:15–15:00` IST):**
  - `NIFTY 50` drifted inside a **`32.5`-point range** (`25,733.40–25,765.90`) for 1.75 hours (`13:15` close `25,746.60` → `14:45` close `25,753.05`), while `ADX` fell from `10.0` → **`8.3`**.
  - `SENSEX` drifted inside a **`115`-point (`0.14%`) range** (`83,881.30–83,996.31`, closing `83,942.25` vs `83,941.63` open), while `ADX` collapsed to **`5.5`**.
  - `NIFTY BANK` oscillated inside `63,850.10–63,982.90` (`+29.4 pts` net from `13:15` to `14:45`), while `ADX` cooled from `17.9` → `15.2`.
  - `15m SuperTrend(10,3)` remained **`-1` on all 3 indices for all 23 intraday bars**.

---

## 2. Trades & Clean-Room Ledger Reconciliation (`live_ledger.sqlite`)

- **Today (`2026-12-07`) Trades:** **`0` Live / `0` Tier C Sandbox (`₹0.00`)**.
- **Clean-Room Population (`Nov 16 – Dec 07`, `N = 42` Total):**
  - **Tier S:** `1` trade (`1W / 0L`, `100.0%` WR) | Gross `+₹240.51` | Costs `₹85.15` | **Net `+₹155.36`**
  - **Tier B:** `2` trades (`2W / 0L`, `100.0%` WR) | Gross `+₹735.05` | Costs `₹185.13` | **Net `+₹549.92`**
  - **Operational Live Capital (`S/A/B` Sum, `N=3`):** **`₹100,705.28`** (`+0.71%`, `0.00%` Max Drawdown)
  - **Tier C Experimental Sandbox (`N=39`):** `14W / 25L` (`35.9%` WR) | Gross `-₹7,439.14` | Costs `₹3,884.66` | Net `-₹11,323.80` (quarantined)
  - **Combined DB Check (`1 + 2 + 39 = 42`):** Gross `-₹6,463.58` | Costs `₹4,154.94` | Net `-₹10,618.52`

---

## 3. Why Both Arms of the Barbell Stayed Flat (Correct Capital Preservation)

1. **Directional Option Buying (`PriceActionMomentumScanner`, `golden_mode=True`):**
   - **NIFTY 50 & SENSEX:** `ORB = INSIDE` on every single `15m` bar (`09:30–14:45`) with `SuperTrend = -1`. Base confluence peaked at `3.5–4.5 < 5.0` threshold (`1H = EMERGING_BULLISH` turning `BULLISH` afternoon on `days=15`).
   - **NIFTY BANK:** Although spots broke ORB Low (`63,951.75`) under `-1` SuperTrend, converged `15d` `1H_Trend` remained **`BULLISH`** all session, vetoing `BUY_PE` (`bear_score = -999.0`), avoiding repeated `+89 to +118 pt` upward snap-backs (`10:15`, `11:00`, `13:30`).
2. **Option Selling (`CreditSpreadStrategy`, `12:30–15:00` afternoon window):**
   - `09:30–12:15`: `36` morning skips (`outside 12:30–15:00 window`).
   - `12:30–14:45`:
     - **NIFTY BANK (`22 DTE`):** Skipped on every afternoon scan (`> 1 DTE`).
     - **SENSEX (`3 DTE`):** Banned by **Dealer `SHORT_GAMMA`** (`-5.23B` to `-31.51B < -0.5`).
     - **NIFTY 50 (`1 DTE`):** Skipped at `12:31` by Macro Co-alignment (`1H Bullish=True`, Spot `<= VWAP`), then banned across all subsequent scans (`12:46–14:45`) by deep **Dealer `SHORT_GAMMA` (`-4.48B` to `-158.34B < -0.5`)**, preventing expiry-eve short-gamma squeeze exposure.

---

## 4. Engineering Upgrades Deployed & Verified Live (`13:19–17:00`)

Comparing pure morning daemon telemetry ([prometheus_service_20261207_091008.log](file:///c:/Users/amanu/Desktop/Trading/logs/prometheus_service_20261207_091008.log)) vs. post-fix afternoon daemon telemetry ([prometheus_service_20261207_131935.log](file:///c:/Users/amanu/Desktop/Trading/logs/prometheus_service_20261207_131935.log)):

| Telemetry Metric | Morning Pre-Fix (`09:10–13:19`, 16 scans) | Afternoon Post-Fix (`13:19–17:00`, 7 scans) | Observed Impact |
|:---|:---:|:---:|:---|
| **Option Chain Calls / Scan** | `96` (`6.00 / scan`) | `21` (**`3.00 / scan`**) | **-50% API calls** (`1x` per index via prefetch reuse) |
| **Rate-Limit Warnings / Scan** | `171` (`10.7 / scan`) | `45` (**`6.4 / scan`**) | **-40% warnings** (`24` outer retries aborted cleanly) |
| **Scan Schedule Alignment** | Drifted `09:30:24` → `13:16:27` | **`13:30:06`, `13:45:12`, `14:00:08`, `14:15:10`, `14:30:08`, `14:45:14`** | Locked to `:00/:15/:30/:45 + ~10s` |
| **1H `EMA50` Warmup Window** | `days=5` (`25` bars, truncated) | **`days=15` (`69` bars, converged)** | Accurate `EMERGING_BULLISH` vs `BULLISH` |
| **Completed-Candle Check** | Graded `~35s`-old forming bar | Drops forming bar via `_get_completed_intraday_df` | Evaluates closed 15m OHLC cleanly |
| **Grace-Cache Recovery** | `1` | Used cleanly whenever transient throttle hit | Zero blind spots on `NIFTY 50`/`SENSEX` |

### Remaining Engineering Observation for Next Polish
- At `13:30:06`, `13:45:12`, `14:15:10`, `14:30:08`, and `14:45:14`, the **first** `getCandleData` call (`NIFTY 50 15minute` or `14:15:10` VIX) right after a 14-minute idle gap immediately tripped Angel One's Cloudflare `b'Access denied because of exceeding access rate'`, whereas calls at `+30s` (`14:45:34–14:45:49`) succeeded cleanly 6/6 times (`< 1s` consecutive `HISTORICAL` dispatch at `14:45:34` & `14:45:37` still triggered a `1.0s` retry).
- **Hypothesized next refinement (not yet tested):** Shifting scan anchor from `:05s` to `:25s` past the `15m` boundary (`:00:25`, `:15:25`, `:30:25`, `:45:25`) and bumping `HISTORICAL` minimum spacing slightly (`0.4s -> 1.0–1.2s`, updating existing `0.4s` unit test thresholds in lockstep) may eliminate the initial `:15` gateway spike and consecutive-call retries.
