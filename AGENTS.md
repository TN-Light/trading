# Quantitative Microstructure, Empirical Benchmarks & Clean-Room Invariants

## 7. The Golden Balance & Multi-Year Empirical Microstructure Laws

- **The Golden Balance & Asymmetric Payoff Invariant (Reward-Over-Risk Mandate)**:
  - Directional option buying must NEVER enter a trade where potential risk exceeds potential reward (Reward-to-Risk < 1.0).
  - When profit targets are compressed to scalp boundaries (e.g. 22–32 pts on SENSEX, 8–14 pts on NIFTY) due to chop or positive Dealer GEX, the stop-loss MUST also be compressed to $\le \text{Target} \times 0.80$ ($\text{Target} \ge 1.25 \times \text{SL}$, ensuring $\text{Gross R:R} \ge 1.25:1$ and $\text{Net R:R} \ge 1.0:1$) while preserving the instrument noise floor.
  - If a compressed target is smaller than the instrument's noise floor (e.g. Target 27 pts < Noise Floor 30 pts on SENSEX), the trade is structurally unviable and MUST be strictly REJECTED (`is_rejected = True`).
  - Historical Forensic Proof: In `live_ledger.sqlite`, 38 trades entered with inverted Risk/Reward (SL > Target), resulting in 14 mega-losses (< -Rs 1,000) that destroyed -Rs 21,800.56 (more than the entire database deficit). Enforcing the Golden Balance eliminates this structural leakage.

- **The Single-Lot Absolute Rupee Risk Ceiling**:
  - On single-lot option buying (`max_lots_per_trade: 1`), the maximum allowable rupee risk on any single entry must never exceed a hard risk budget ($\le$ Rs 800–Rs 850).
  - Stop loss points are strictly capped by $\text{Max SL Points} = \min(\text{base\_max\_sl}, \text{Rs 850} / \text{lot\_size})$, preventing bloated -Rs 1,500+ losses on single-lot trades.

- **The Option Depreciating Asset Invariant (The Zero-Reversal Law)**:
  - Unlike equity shares or futures, options contracts are decaying wasting assets governed by non-linear theta decay ($d\Theta/dt$) and delta collapse.
  - Empirical Population Proof: Across all 95 trades in `live_ledger.sqlite`, 23 trades experienced an adverse drawdown exceeding -Rs 800 (40 pts SENSEX / 13 pts NIFTY). Exactly **ZERO (0 out of 23 = 0.0%)** ever reverted to hit target or close in profit. Every single one continued bleeding, realizing an average loss of -Rs 1,287.48.
  - Quantitative Invariant: Once an intraday option contract violates its structural stop level (beyond the noise floor), hoping for a reversal is a mathematical fallacy that transforms a controlled -Rs 800 loss into a catastrophic -Rs 2,500 wipeout. Stop-losses must execute immediately without discretion.

- **Capital Segregation & Continuous Learning Invariant**:
  - Operational Live Capital is calculated strictly from live-eligible setups:
    `SELECT COALESCE(SUM(net_pnl), 0.0) FROM paper_trades WHERE tier IN ('S', 'A', 'B')`.
  - Experimental learning sandbox trades (`tier = 'C'`) account for Rs 16,339.57 (94.5%) of historical paper drawdown and must NEVER bleed into operational capital, equity drawdowns, or live emergency brakes.
  - Continuous Learning Mandate: Tier C is NEVER suppressed by daily alpha goal locks or session targets. It paper-tracks 24/7 in the background to continuously record market microstructure telemetry without risking operational capital.

- **The 11-Year Benchmark Invariant (1,159 Trades across 2015–2026)**:
  - All multi-year macro evaluations and liquidity sweep rules are benchmarked against the 11-year empirical NIFTY dataset (`reports/swing_15m_trades_2026-05-04_NIFTY_50_base.csv`):
    - **Architectural Attribution Disclosure**: This dataset originates from the unconstrained multi-day Swing ICT engine (`intraday_session=False`, mean holding duration `12.72 hours`, `30.8%` overnight gap holds) utilizing `pro_LiqSweep + VP + FVG`. While it demonstrates institutional multi-year macro expectancy, it must NEVER be cited as proof of intraday option buying performance (`intraday_session=True`, forced `15:15 IST` square-off).
    - Population: 1,159 trades, 61.35% Win Rate (711 Wins / 448 Losses).
    - Gross P&L: Rs 10,95,087.66 | Statutory Costs: Rs 82,960.71 | Net P&L: +Rs 10,12,126.95.
    - Profit Factor: 12.55 | Max Drawdown: -Rs 9,264.45 | Recovery Factor: 109.25 | Annualized Sharpe: 4.77.
    - Convex Payoff Ratio: Average Win = Rs 1,546.77 vs Average Loss = -Rs 195.60 (**7.91 : 1 Payoff**).
    - Every single calendar year from 2015 to 2026 produced positive net returns after statutory friction.
  - Core Alpha Drivers:
    1. *Liquidity Sweeps + Volume Profile (`pro_LiqSweep + VP`)*: 244 trades, 65.2% Win Rate, +Rs 2,52,137.78 Net Profit (Avg: +Rs 1,033.35/trade).
    2. *Afternoon Power Session (13:15–15:30)*: 453 trades, 65.6% Win Rate, +Rs 5,88,421.92 Net Profit (Avg: +Rs 1,298.94/trade — more than double the morning session).
    3. *3-Phase Trailing Stop*: Phase 2 hard stops cut losses to -Rs 125.46 avg; Phase 3 trailing profit-locks generated +Rs 3,22,625.82; full Targets generated +Rs 7,15,994.52.

## 8. Clean-Room Validation, Historical Datasets & Anti-Fakeout Architecture

- **The Clean-Room Epoch & Legacy Decoupling Invariant (Anti-Contamination Mandate)**:
  - Historical paper trades executed prior to November 13, 2026 (`live_ledger.sqlite` trades 1–116) ran under legacy code containing 22+ verified defects (e.g. inverted OI scoring, trailing stops placed above LTP, unassigned paper trade counters causing re-entry churn, single-leg decay miscalculations, and precision risk ceiling mismatches).
  - Evaluating strategy alpha or making discretionary parameter tweaks based on unadjusted legacy paper trades is strictly prohibited, as it conflates algorithmic edge with execution engine defects.
  - Multi-year strategy validation, parameter sweeps, and regime backtests must strictly anchor to the 11-year pristine datasets in `dataset/` (`dataset/NIFTY 50_15minute.csv`, `dataset/NIFTY BANK_15minute.csv`, `dataset/INDIA VIX_15minute.csv`, spanning 2015–2026 across 68,000+ bars).
  - Forward operational tracking is segregated into a clean-room forward validation epoch (Post-Audit v2.0) starting November 14, 2026.

- **The Liquidity Sweep & Reversal Pin Bar Invariant (Anti-Fakeout Mandate)**:
  - Breakouts piercing an Opening Range (ORB) High or key multi-session resistance must NEVER trigger directional Call Buying if the triggering bar prints an institutional rejection candle (Bearish Shooting Star / Upper Wick Pin Bar):
    $$\text{Upper Wick} > 0.40 \times (\text{High} - \text{Low}) \quad \text{OR} \quad \text{Close} \le \text{Low} + 0.33 \times (\text{High} - \text{Low})$$
  - In auction market microstructure, a breakout candle that pierces resistance to trigger retail buy-stops but closes in the lower third of its range represents institutional supply absorption and inventory unloading. Entering Call options into a completed reversal pin bar is strictly prohibited.

- **The Intermarket Breadth Divergence (SMT) Mandate**:
  - High-conviction trend setups (Tier S / Tier B) in benchmark indices (SENSEX, NIFTY 50) must verify directional breadth alignment with leading banking peers (NIFTY BANK, HDFCBANK, ICICIBANK).
  - If SENSEX prints a new high while NIFTY BANK prints a lower high below its VWAP (bearish SMT divergence), breakout momentum is unconfirmed by underlying institutional order flow, gating directional buying to Tier C paper tracking.

- **The Late-Morning Climax Exhaustion Window (10:30–11:30 IST)**:
  - Empirically across the historical population, morning breakouts between 10:30 and 11:30 IST represent the late-stage exhaustion of morning impulse waves ahead of the midday liquidity drop (37.8% win rate across 74 trades).
  - Option buying setups in this window must demand strict structural confirmation, while the Afternoon Power Session (13:15–15:30 IST, 56.3% win rate) remains the primary institutional trend continuation window.
