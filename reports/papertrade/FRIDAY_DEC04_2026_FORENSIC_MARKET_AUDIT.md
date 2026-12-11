# Forensic Market & System Audit — Friday, December 4, 2026

- **Audit Timestamp:** `2026-12-04 15:54 IST` (`0` open paper positions after `15:15` square-off; runtime PID `14592 / 27032` on commit `03ed304`)
- **Primary Sources Verified:** `reports/papertrade/live_ledger.sqlite`, `data/prometheus.db`, `logs/prometheus.log`
- **Previous Session Note (`Dec 03`):** `0` log lines recorded (`2026-12-03` daemon did not run).

---

## 1. Market Profile (`Dec 04`: Sharp Flush to `10:00` Low → V-Reversal Surge → Afternoon Range)

| Instrument | Dec 03 Close | Dec 04 Open | Session Low (`Bar`) | Session High (`Bar`) | Last `14:45` Bar Close | Total Range | Open → Close |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **NIFTY 50 (`4-DTE`)** | 25,648.75 | 25,677.65 | 25,457.15 (`10:00`) | 25,802.65 (`10:45`) | 25,710.20 | 345.50 (`1.35%`) | +0.13% |
| **NIFTY BANK (`25-DTE`)** | 63,275.70 | 63,285.70 | 62,616.00 (`10:00`) | 64,379.70 (`10:45`) | 64,121.60 | 1,763.70 (`2.79%`) | +1.32% |
| **SENSEX (`6-DTE`)** | 83,367.37 | 83,683.07 | 82,962.25 (`10:00`) | 84,178.36 (`11:00`) | 83,841.46 | 1,216.11 (`1.45%`) | +0.19% |

India VIX (`yfinance`): `15.68` (`09:30`) → `16.00` (`10:06`) → `15.00–15.03` (`15:08–15:13`).

---

## 2. Executed Trades & Post-Exit Telemetry (`Dec 04`: `N = 3`, `1W / 2L`, Net `+₹2,469.32`)

| Trade ID | Symbol & Contract | Tier / Score | GEX (`Regime`) | Entry → Exit | Reason (`Hold`) | Gross (₹) | Costs (₹) | Net P&L (₹) | Post-Exit MFE / MAE (`Status`) |
|:---|:---|:---:|:---|:---|:---:|---:|---:|---:|:---|
| `PAPER-20261204044622-17D057` | `NIFTY BANK` `63700CE` (`30x`) | `C` / `7.0` | `+14.79B` (`LONG_GAMMA`) | `1261.84 -> 1375.10` | `target` (`218s`) | +3,397.80 | 178.76 | **+3,219.04** | `1653.65` (`+278.55` left) / `1199.70` (`COMPLETED`) |
| `PAPER-20261204051637-3020E2` | `NIFTY 50` `25800CE` (`65x`) | `C` / `7.0` | `+201.08B` (`LONG_GAMMA`) | `169.50 -> 169.20` | `trailing_stop` (`149s`) | -19.75 | 91.44 | **-111.19** | `171.90` / `136.15` (`33.05` saved) (`COMPLETED`) |
| `PAPER-20261204053112-13B789` | `SENSEX` `84100CE` (`20x`) | `C` / `7.0` | `-11.44B` (`SHORT_GAMMA`) | `762.54 -> 735.75` | `stop_loss` (`93s`) | -535.84 | 102.69 | **-638.53** | `802.25` / `635.25` (`COMPLETED`) |

- **Live-Eligible (`Tier S / A / B`) Today:** `0` trades (`₹0.00`). Cumulative Operational Capital preserved at **`₹100,705.28`** (`3W / 0L`, `100.0%` WR, `+₹705.28`, `0.00%` DD).
- **Clean-Room Population (`Nov 16 – Dec 04`, `N = 42`):**
  - `Tier S`: `1` (`1W/0L`, `+₹155.36`) | `Tier A`: `0` (`₹0.00`) | `Tier B`: `2` (`2W/0L`, `+₹549.92`)
  - `Tier C OptionBuying`: `37` (`12W/25L`, `32.4%`, `-₹11,907.46`) | `Tier C CreditSpread`: `2` (`2W/0L`, `+₹583.66`)
  - Combined Total (`N=42`): Gross `-₹6,463.58`, Costs `₹4,154.94`, Net `-₹10,618.52`.

---

## 3. Guardrail Interventions & Operational Telemetry (`1,866` Log Lines)

- **Microstructure Vetoes:** `10` (`10:16` marginal SENSEX poke; `9` Daily ATR Exhaustion checks up to `144%` BN / `112%` SX / `94%` NIFTY) + `4` Wrong-Color/Wick candle invalidations (`10:31`, `11:00`, `11:16`).
- **Correlation / Score / Lunch Filters:** `2` correlated duplicates blocked (`10:16` SX, `10:46` SX); `2` speculative scores blocked (`Score 5.0`, `5.5 < 6.5`); `6` Lunch Dead Zone suppressions (`11:31`, `11:46`).
- **CreditSpread Skips (`66` total):** `36` outside `12:30–15:00` window; `11` Dealer Short Gamma ban (`NIFTY -1.99B` at `12:31`, `SENSEX -29.07B` to `-44.73B`); `10` BN `25-DTE > 1`; `9` NIFTY `4-DTE > 3`.
- **Operational Issue (`AngelOne Rate Limits`):** `219` rate-limit retries (`86` in `10:00` hour) + `18` `Historical fetch failed` errors (`2026-11-30` chunk) + `35` `get_vix` AngelOne fallbacks to `yfinance`, triggered by overlapping uncached `5d/3d` historical fetches across background price refresh / position monitor / 15m scanner threads.
