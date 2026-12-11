# Forensic Market & System Audit — Wednesday, December 9, 2026

- **Audit Timestamp:** `2026-12-09 15:44 IST` (`15:15` square-off complete, `0` open positions, pre-`16:00` EOD cron; runtime PID `16256 / 13940 / 17668` started `09:15:34 IST` on commit `09b1552`)
- **Primary Sources Verified:** `reports/papertrade/live_ledger.sqlite`, `reports/papertrade/daily_performance_ledger.csv`, `data/prometheus.db`, `logs/prometheus_service_20261209_091535.log`, `logs/prometheus.log`
- **Previous Session Note (`Dec 08`):** `0` log lines recorded (`2026-12-08` daemon did not run).

---

## 1. Full-Day Market Profile (`Dec 09`: Opening Top Sweep → Midday Pullback → Late Squeeze Reversal)

| Instrument | Dec 08 Close | Dec 09 Open (Gap) | `09:15–09:45` ORB Range | Session Low / High | Last Logged Bar Close | Day Chg vs Dec 08 | Full Range (`%`) | `15m ADX` Trajectory |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| **NIFTY 50 (`6-DTE` `Dec 15`)** | 25,935.35 | 25,937.90 (`+1.0 bps`) | 25,912.95–26,036.65 (`123.7`) | 25,840.20 (`13:45`) / 26,041.85 (`09:45`) | 25,920.55 (`14:45`) | `-14.80` (`-5.7 bps`) | 201.65 (`0.78%`) | `26.9` → `13.1–15.1` |
| **NIFTY BANK (`20-DTE` `Dec 29`)** | 64,155.65 | 64,196.70 (`+6.4 bps`) | 64,167.10–64,570.75 (`403.7`) | 63,985.80 / 64,570.75 (`09:30`) | 64,190.85 (`14:30`) | `+35.20` (`+5.5 bps`) | 584.95 (`0.91%`) | `18.3` → `14.5` |
| **SENSEX (`1-DTE` `Dec 10`)** | 84,406.94 | 84,692.28 (`+33.8 bps`) | 84,523.06–84,886.01 (`362.9`) | 84,222.16 (`13:45`) / 84,925.69 (`09:45`) | 84,515.79 (`14:45`) | `+108.85` (`+12.9 bps`) | 703.53 (`0.83%`) | `25.0` → `13.1` |

- **INDIA VIX (`yfinance`):** Stable at `14.41–14.61` across `68` checks (`0` Angel One VIX failures).
- **Session Structure:**
  1. **Morning Spike & Top Rejection (`09:30–09:45`):** All 3 indices spiked to session highs (`26,041.85` NIFTY, `64,570.75` BN, `84,925.69` SENSEX) before reversing sharply at `09:45`–`10:15`.
  2. **Choppy Downdrift (`10:30–13:45`):** `NIFTY 50` and `SENSEX` drifted below ORB Low down to `13:45` session lows (`25,840.20` / `84,222.16`) while `NIFTY BANK` diverged higher (`11:30–12:45` up to `64,474.30`) before dumping `-483 pts` (`13:00–13:45` low `63,991.20`).
  3. **Afternoon Squeeze Reversal (`14:00–14:45`):** All 3 indices snapped back `+150–338 pts` from `13:45` lows (`SENSEX 84,222 → 84,560.90`, `NIFTY 25,840 → 25,940`, `BN 63,991 → 64,213`).

---

## 2. Executed Trades & Post-Exit Telemetry (`Dec 09`: `N = 1`, Tier C Sandbox `-₹445.98`)

| Trade ID | Symbol & Spread (`Qty`) | Tier / Score | GEX (`Regime`) | Entry → Exit | Reason (`Hold`) | Gross (₹) | Costs (₹) | Net P&L (₹) | Post-Exit Telemetry (`Status`) |
|:---|:---|:---:|:---|:---|:---:|---:|---:|---:|:---|
| `PAPER-20261209081556-F15823` | `SENSEX` `85200CE/85500CE` `BEAR_CALL_SPREAD` (`20x`) | `C` / `7.70` | `+4.27B` (`LONG_GAMMA`) | `30.80 -> 46.85` | `stop_loss` (`2,842s`) | -321.00 | 124.98 | **-445.98** | `t5m=46.60`, `t15m=53.05`, `t30m=52.80`, `t60m=52.80`, `MFE=68.70` (**`+₹437` loss avoided**; never reclaimed entry/target) (`COMPLETED`) |

- **What Worked on `F15823`:**
  1. **Capital Segregation:** Classified `Tier C` (Sandbox Paper Only), keeping **Operational Live Capital (`Tier S/A/B`) untouched at ₹100,705.28 (`3W/0L`, `100.0%`, `0.00%` DD)**.
  2. **Stop-Loss Efficacy:** `46.85` stop triggered during the `14:30` SENSEX bounce (`84,410 → 84,560.90`), saving `21.85 pts` (`~₹437`) against the post-exit spread spike to `68.70`.
  3. **Duplicate Spread Guard:** `14:15:29` re-signal was cleanly blocked by `[PaperCapture] Skipping spread on SENSEX — an active spread is already open`.
- **Clean-Room Population (`Nov 16 – Dec 09`, `N = 43` Total):**
  - `Tier S`: `1` (`1W/0L`, `+₹155.36`, Gross `+₹240.51`, Costs `₹85.15`)
  - `Tier B`: `2` (`2W/0L`, `+₹549.92`, Gross `+₹735.05`, Costs `₹185.13`)
  - `Tier C`: `40` (`14W/26L`, `35.0%` WR, `-₹11,769.78`, Gross `-₹7,760.14`, Costs `₹4,009.64`)
  - Combined (`1 + 2 + 40 = 43`): Gross `-₹6,784.58` | Costs `₹4,279.92` | **Net `-₹11,064.50`**.

---

## 3. Gate Protection & Operational Telemetry (`3,906` Daemon Lines across `22` Scans)

- **Bull-Trap & Reversal Prevention:**
  - `09:30` `Bull = 6.0` across all 3 indices occurred **inside the `09:15–09:45` ORB** (right before `-56.8` NIFTY / `-155.3` SENSEX reversals at `09:45`).
  - `11:30–12:45` `NIFTY BANK` `Bull = 6.0` (while `ADX = 16.8–18.3 < 25.0`) was gated by the **Lunch Dead Zone**, avoiding buying `64,425–64,474` minutes before a **`-483 pt` plunge (`13:00–13:45`)**.
  - Afternoon `13:15–14:45` directional buying saw `ADX 13.1–16.9 < 25` (`SuperTrend +1` against bearish breakdowns, `15m ORB = INSIDE` on up moves).
- **CreditSpread Filters (`64` Skips):** `39` morning skips (`outside 12:30–15:00`); `9` `NIFTY 50` `6-DTE > 3`; `9` `NIFTY BANK` Dealer `SHORT_GAMMA` (`-2.70B` to `-6.83B`); `4` `SENSEX` Macro Co-alignment (`1H Bullish=True` vs Spot `< VWAP`); `2` `SENSEX` `SHORT_GAMMA`; `1` insufficient credit (`Rs 29.90 < 30.00`).
- **System Stability on `09b1552`:**
  - **`22` scans ran strictly on the `:00/:15/:30/:45` schedule** (`09:30:26` through `14:45:09`).
  - **Rate-limit resilience:** `188` rate-limit warnings (`8.5/scan` across `22` scans) triggered **`91` clean outer-retry aborts**, **`79` GraceHits** (e.g., `14:45:35` & `14:45:52` NIFTY BANK kept strategy scans intact), `5` synthesized `1H` fallbacks, **`3.55` option-chain calls/scan**, and `194` `LIVE DATA VERIFIED` fetches.
