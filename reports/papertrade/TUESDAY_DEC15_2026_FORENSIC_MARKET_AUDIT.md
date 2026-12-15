# Forensic Market & System Audit — Tuesday, December 15, 2026

- **Audit Timestamp:** `2026-12-15 16:02 IST` (`15:15:01` square-off + `16:00:03` EOD summary complete; `0` open positions; Task Scheduler `PrometheusSignalService` started on laptop boot at `12:11:25 IST`, `cmd PID 22444 -> python PID 17712 / 7580` on commit `bfabd63`)
- **Primary Sources Verified:** `reports/papertrade/live_ledger.sqlite`, `reports/papertrade/daily_performance_ledger.csv`, `reports/papertrade/monthly_performance_tracker.md`, `data/prometheus.db`, `logs/prometheus_service_20261215_121135.log`, `logs/prometheus.log`
- **Session Coverage Disclosure:** Laptop/service booted mid-session at `12:11:25 IST` (`09:15–12:11` offline; `12:11:54–14:57:03` covered `28` scans across midday & NIFTY 0-DTE Expiry Power Hour).

---

## 1. Full-Day Market Profile (`Dec 15`: Gap-Up Top → Morning Dip → Flat Midday Recovery)

| Instrument | Dec 14 Close | Dec 15 Open (`Gap`) | `09:15–09:45` ORB Range (`Width`) | Session Low (`Bar`) / High (`Bar`) | `15:15` Close | Day Chg vs Dec 14 | Full Range (`%`) | `15m ADX` Trajectory |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **NIFTY 50 (`0-DTE` `Dec 15` Expiry)** | 25,931.50 | 26,017.20 (`+33.0 bps`) | 25,892.05–26,050.20 (`158.2`) | 25,815.25 (`09:45`) / 26,050.20 (`09:15`) | 25,939.65 | `+8.15` (`+3.1 bps`) | 234.95 (`0.91%`) | `22.8` → `18.8` → `27.9` → `24.6` |
| **NIFTY BANK (`14-DTE` `Dec 29`)** | 64,391.65 | 64,519.70 (`+19.9 bps`) | 64,390.90–64,843.45 (`452.5`) | 63,950.05 (`11:45`) / 64,843.45 (`09:15`) | 64,235.15 | `-156.50` (`-24.3 bps`) | 893.40 (`1.39%`) | `18.0` → `21.0` → **`9.6`** |
| **SENSEX (`2-DTE` `Dec 17`)** | 84,601.41 | 84,907.71 (`+36.2 bps`) | 84,489.28–84,984.44 (`495.2`) | 84,212.80 (`10:30`) / 84,984.44 (`09:15`) | 84,547.23 | `-54.18` (`-6.4 bps`) | 771.64 (`0.91%`) | `23.2` → `19.7` → `28.0` → `25.0` |

- **INDIA VIX (Angel One `99926017`):** `1` boot `ltpData` (`14.64` at `12:11:53`) + `15` `SmartWebSocketV2` live reads (`14.33–14.64`), plus `1` brief `16.17` realized-vol fallback strictly during the `14:19:36–14:20:44` internet drop (`0` `yfinance` fallbacks).
- **Intraday Structure:**
  1. **Gap-Up Opening Highs (`09:15`):** All three indices peaked immediately on the opening `09:15` bar (`26,050.20` NIFTY, `64,843.45` BANKNIFTY, `84,984.44` SENSEX), printing wide `09:15–09:45` ORBs (`158.2` / `452.5` / `495.2` pts) while `NIFTY BANK` dropped through `11:45` (`63,950.05`, finishing weak at `ADX 9.6`).
  2. **Range-Bound Afternoon (`12:15–15:15`):** From service boot (`12:11:35`) through close, `NIFTY 50` and `SENSEX` ground inside narrow afternoon ranges inside their morning ORBs (`NIFTY` finished flat `+3.1 bps` at `25,939.65`, `SENSEX` `-6.4 bps` at `84,547.23`).

---

## 2. Clean-Room Population & Candidate Telemetry (`Dec 15`: `0` Live / `0` Sandbox Trades)

### Ledger Reconciliation (`reports/papertrade/live_ledger.sqlite`, Query Verified `N = 43`)
| Population | Trades | Wins | Losses | Win Rate | Gross P&L (₹) | Costs (₹) | Net P&L (₹) | Live Equity Impact |
|:---|:---:|:---:|:---:|:---:|---:|---:|---:|:---|
| **Operational Live (`Tier S, A, B`)** | 3 | 3 | 0 | **100.0%** | +975.56 | 270.28 | **+705.28** | **₹100,705.28 (`0.00%` DD)** |
| **Sandbox Telemetry (`Tier C`, Pre-`Dec 10` Cutover)** | 40 | 14 | 26 | 35.0% | -7,760.14 | 4,009.64 | -11,769.78 | ₹0.00 (Segregated) |
| **Total Ledger Population (`S + B + C = 43`)** | **43** | **17** | **26** | **39.5%** | **-6,784.58** | **4,279.92** | **-11,064.50** | — |

- `OPEN_POS`: `[]` | `DEC15_TRADES`: `[]` (`capture_tier_c: false` active).

### Skipped Candidate Counterfactual Telemetry (`SENSEX26D1783900PE / 83600PE`)
- **`SENSEX` `BULL_PUT_SPREAD` (`83900PE / 83600PE`, `2-DTE` `Dec 17`, `Tier C`, `score=7.7`):**
  - Fired continuously across `24` scan cycles (`12:45:28` through `14:57:11`, net credit `Rs 46.40–64.95`).
  - **Telegram Dedupe & Tier C Isolation:** Dispatched **1** Telegram alert banner at `12:45:31` (`len=1828`), cleanly deduped all **`23`** repeats (`Signal dedupe: SENSEX SELL_PUT_SPREAD`), and blocked paper trade opening across all **`24/24`** repeats (`capture_tier_c=false`).
  - **Option-chain trajectory (`options_chain`):** At `12:45:23`, `83900 PE` was `178.25` vs `83600 PE` `113.50` (`64.75` spread). At `13:36:27`, `83900 PE` dipped to `127.55`, then expanded back to `158.35` vs `97.55` (`60.80` spread) at `14:57:08` — realizing only `-3.95 pts` net decay (`~6%` of credit vs `70%` target), which would have lost money after `~Rs 125` statutory round-trip friction had it been entered.

---

## 3. Strategy Gates & Infrastructure Resilience (`895` Service Lines across `28` Scans)

- **`CreditSpread` Gate Breakdown (`55` Skips):**
  - `23` `NIFTY 50` (`0-DTE` `Dec 15`): Net credit below minimum threshold (`< Rs 30` / `< 10%` of width) due to collapsed same-day OTM put/call premiums in tight range.
  - `23` `NIFTY BANK` (`14-DTE` `Dec 29`): Expiry `> 3` DTE filter.
  - `9` pre-`12:30` window skips (`3` each on `NIFTY 50`, `NIFTY BANK`, `SENSEX` at `12:11–12:12` boot).
- **WebSocket, Outage Recovery & Expiry Scheduling:**
  - **`28` scans** executed across `12:11:54–14:57:03` (automatically accelerating to `180s` `3-minute` Expiry Power Hour cadence after `13:30` because `NIFTY 50` was on weekly expiry `Dec 15`).
  - Served **`118 WS LIVE BARS`** locally with **`0` REST rate limits or fetch errors** throughout all normal scan cycles (`12:15–14:15` and `14:25–14:57`), archiving **`3,402` `options_chain` rows** across `27` timestamps.
  - **1-minute Network Drop Recovery (`14:19:36–14:20:44`):** Brief connectivity loss triggered clean WS reconnect at `14:20:44`, gap-safe REST re-seed across `14:22–14:23` (`4` expected cold-start retry warnings), and immediate return to `0`-error WS live streaming by `14:25:40`.
  - **Clean End-of-Day Sequence:** `15:15:01` square-off check verified `0` open positions, and **`16:00:03`** EOD cron sent the Telegram daily summary (`len=291`) and appended `2026-12-15` to `daily_performance_ledger.csv` and `monthly_performance_tracker.md`.
