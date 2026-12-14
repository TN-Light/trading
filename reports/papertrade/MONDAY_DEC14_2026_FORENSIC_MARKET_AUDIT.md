# Forensic Market & System Audit — Monday, December 14, 2026

- **Audit Timestamp:** `2026-12-14 17:48 IST` (`15:15` square-off + `16:00:11` EOD summary complete; `0` open positions; standalone Task Scheduler runtime `wscript PID 14852 -> cmd PID 18616 -> python PID 28444 / 16652` active since `09:13:29 IST` on commit `39eed9e`)
- **Primary Sources Verified:** `reports/papertrade/live_ledger.sqlite`, `reports/papertrade/daily_performance_ledger.csv`, `reports/papertrade/monthly_performance_tracker.md`, `data/prometheus.db`, `logs/prometheus_service_20261214_091329.log`, `logs/prometheus.log`
- **Previous Session Note (`Dec 11`):** Partial morning window (`09:15–10:17:56 IST`, `0` trades); excluded from `daily_performance_ledger.csv` (`Dec 10 -> Dec 14`).

---

## 1. Full-Day Market Profile (`Dec 14`: Opening Gap Fade → `12:15` Bottom → Afternoon Mean-Reversion Pin)

| Instrument | Dec 11 Close | Dec 14 Open (`Gap`) | `09:15–09:45` ORB Range (`Width`) | Session Low (`Bar`) / High (`Bar`) | `15:15` Close | Day Chg vs Dec 11 | Full Range (`%`) | `15m ADX` Trajectory |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **NIFTY 50 (`1-DTE` `Dec 15`)** | 25,921.80 | 25,989.15 (`+26.0 bps`) | 25,885.50–26,046.40 (`160.9`) | 25,798.10 (`12:15`) / 26,046.40 (`09:15`) | 25,885.85 | `-35.95` (`-13.9 bps`) | 248.30 (`0.96%`) | `34.7` → `37.1` → **`19.2`** |
| **NIFTY BANK (`15-DTE` `Dec 29`)** | 64,552.90 | 64,640.45 (`+13.6 bps`) | 64,296.15–64,682.60 (`386.4`) | 63,899.45 (`12:15`) / 64,682.60 (`09:15`) | 64,241.60 | `-311.30` (`-48.2 bps`) | 783.15 (`1.21%`) | `40.1` → **`13.1`** |
| **SENSEX (`3-DTE` `Dec 17`)** | 84,591.60 | 84,916.24 (`+38.4 bps`) | 84,438.01–84,980.45 (`542.4`) | 84,098.32 (`12:15`) / 84,980.45 (`09:15`) | 84,427.54 | `-164.06` (`-19.4 bps`) | 882.13 (`1.04%`) | `38.2` → `39.8` → **`19.8`** |

- **INDIA VIX (Angel One Native Token `99926017`):** `23/23` live Angel One checks (`1` boot `ltpData` `14.85` at `09:13:43` + `22` `SmartWebSocketV2` live reads across scans), tight range **`14.85–15.08`** (`0` `yfinance` fallbacks all day).
- **Intraday Structure:**
  1. **Gap-Up Opening Top (`09:15`):** All three indices printed their exact session highs on the opening `09:15` bar (`26,046.40` NIFTY, `64,682.60` BANKNIFTY, `84,980.45` SENSEX), creating wide morning ORBs (`160.9` / `386.4` / `542.4` pts).
  2. **Morning Fade to `12:15` Low:** Steady opening-gap unwind carried all three indices into synchronous `12:15` intraday lows (`25,798.10` / `63,899.45` / `84,098.32`) while `15m ADX` bled steadily from `37–40` down below `20`.
  3. **Afternoon Consolidation (`12:30–15:15`):** Rebounded off `12:15` lows into tight midday-to-close mean reversion (`15:15` closes at `25,885.85` / `64,241.60` / `84,427.54` — NIFTY closing virtually on its `09:45` ORB Low).

---

## 2. Clean-Room Population & Skipped Candidates (`Dec 14`: `0` Live / `0` Sandbox Trades)

### Ledger Reconciliation (`reports/papertrade/live_ledger.sqlite`, Query Verified `N = 43`)
| Population | Trades | Wins | Losses | Win Rate | Gross P&L (₹) | Costs (₹) | Net P&L (₹) | Live Equity Impact |
|:---|:---:|:---:|:---:|:---:|---:|---:|---:|:---|
| **Operational Live (`Tier S, A, B`)** | 3 | 3 | 0 | **100.0%** | +975.56 | 270.28 | **+705.28** | **₹100,705.28 (`0.00%` DD)** |
| **Sandbox Telemetry (`Tier C`, Pre-`Dec 10` Cutover)** | 40 | 14 | 26 | 35.0% | -7,760.14 | 4,009.64 | -11,769.78 | ₹0.00 (Segregated) |
| **Total Ledger Population (`S + B + C = 43`)** | **43** | **17** | **26** | **39.5%** | **-6,784.58** | **4,279.92** | **-11,064.50** | — |

- `OPEN_POS`: `[]` | `DEC14_TRADES`: `[]` (`capture_tier_c: false` active in `settings.yaml`).

### Skipped Candidate Counterfactual Telemetry (`data/prometheus.db` Option Marks)
1. **`10:45:09` `NIFTY BANK` `BUY_PE` (`BANKNIFTY29DEC2664100PE` @ `Rs 799.5`, Spot `64,144.1`, `score=5.5`, `Tier C`):**
   - Telegram scanner banner dispatched at `10:45:11` (`len=1580`); `LivePaperCapture` skipped opening (`capture_tier_c=false`).
   - **Option-chain trajectory (`options_chain`):** Dropped immediately `-47.45 pts` to `751.60` at `11:00:14` and `740.35` at `11:45:14` (beyond single-lot `-Rs 850` / `-28 pt` risk budget; closed `748.15` at `14:45:07`). Skipping prevented a choppy stop-out.
2. **`12:00:09` `SENSEX` `BUY_PE` (`SENSEX26D1784300PE` @ `Rs 541.4`, Spot `84,302.6`):**
   - Blocked upstream by **`[Lunch Dead Zone Gate]`** (`11:30–13:15 IST`), sending zero Telegram alerts or paper orders.
   - **Option-chain trajectory (`options_chain`):** Spiked at the exact `12:15:13` low (`651.00`), then faded to `548.85` (`12:30:16`), `480.45` (`12:45:09`), `472.90` (`13:45:12`), and `489.05` (`14:45:08`).
3. **`14:15:15` & `14:30:15` `SENSEX` `BEAR_CALL_SPREAD` (`85300CE/85600CE`, Net Credit `Rs 54.30` / `54.60`, `score=7.7`, `Tier C`):**
   - Banner alerted once at `14:15:17` (`len=1830`); `14:30:15` repeat deduped cleanly; `LivePaperCapture` skipped both (`capture_tier_c=false`).
   - **Option-chain trajectory (`options_chain`):** Short call `85300 CE` rose from `173.70` (`14:30:13`) to `201.85` (`14:45:08`) during the late afternoon SENSEX bounce (`84,253 → 84,428`).

---

## 3. Strategy Gate & System Infrastructure Performance (`1,453` Service Lines)

- **`CreditSpread` Gate Breakdown (`62` Skips across `22` Scans):**
  - `37` outside afternoon `12:30–15:00` window (`13` SENSEX, `12` NIFTY 50, `12` NIFTY BANK).
  - `9` `NIFTY BANK` `15-DTE > 3` monthly expiry filter (`Dec 29`).
  - `14` Macro trend co-alignment (`7` `NIFTY 50`, `7` `SENSEX`: `1H Bullish=True` vs Spot `< VWAP`).
  - `2` `NIFTY 50` minimum net credit threshold reject.
- **WebSocket Bar Builder & API Resilience (`39eed9e` Validation):**
  - **`22/22` scheduled scans** executed cleanly (`09:30:14` through `14:45:05`), `15:15:08` square-off verified `0` open positions, and `16:00:11` EOD summary sent (`len=291`) and updated `daily_performance_ledger.csv` + `monthly_performance_tracker.md`.
  - **Initial cold seed (`09:30–09:45`):** `4` rate-limit warnings & `3` historical chunk failures during cold start (`2` `1H` fallback syntheses cleanly covered `SENSEX`).
  - **Steady-state session (`10:00–14:45`, `19` consecutive cycles):** **`0` rate-limit warnings**, **`0` historical fetch failures**, **`122` `WS LIVE BARS` hits (`0 REST HISTORICAL calls`)**, and `2,772` `options_chain` contracts archived (`22` unique timestamps × `3` indices).
  - **Post-market network tolerance (`16:36–16:56`):** Temporary Wi-Fi outage triggered `SmartWebSocketV2` & Telegram transport recovery; both auto-reconnected cleanly by `16:56:05` with zero process crashes.
