# StockSignals v1.4 — Optimized Implementation Plan (Backtest-Verified)

*Updated: 2026-12-18 (after Livermore synthesis & Round 1–2 Mark-to-Market optimization backtests). No code or DB changes have been made yet.*

---

## 1. Comparative Mark-to-Market Backtest Results *(₹50,00,000 Start · 0.90% Round-Trip Cost + Slippage)*

All simulations use **strictly leak-free quarterly expanding OOS predictions (2023–2026)** on real daily OHLCV across **1,601 NSE stocks** (`₹50K` starter pilot, `0.90%` round-trip brokerage/STT/slippage, daily MTM equity & drawdown).

### A. Full 4-Year MTM Comparison (Jan 2023 – Dec 2026)

| Strategy | Trades | P1 / P2 / P3 | Win % | PF | End Cap | Total % | **CAGR** | **MTM Max DD** | 2023 / 2024 / 2025 / 2026 |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Old Flat `₹50K` (No Pyramid, Trail10) | 801 | 0 / 0 / 0 | 41.6% | — | ₹64.45L | +28.9% | +6.6% | -8.2% | `+18%` / `+10%` / `-1.6%` / `+0.7%` |
| Prev Best: Inverted Pyr `₹50K→1L→1L` + `≤6%` 20EMA | 704 | 384 / 128 / 0 | 24.7% | 2.21 | ₹89.51L | +79.0% | +15.9% | -12.1% | `+52%` / `+21%` / `-2.2%` / `-0.1%` |
| `L1`: Non-Inverted Cont Pyr + Trail10 (40 slots) | 691 | 354 / 122 / 0 | 28.2% | 2.24 | ₹79.72L | +59.4% | +12.5% | -10.8% | `+38%` / `+17%` / `-1.7%` / `+0.8%` |
| `L6`: `L1` + Hard Breadth Halt (`<48%/<35%`) *(REJECTED)* | 448 | 205 / 64 / 0 | 27.5% | 1.43 | ₹57.55L | +15.1% | +3.6% | -11.0% | `+10%` / `+2%` / `+0.3%` / `+2.2%` |
| `R2-1`: Accum+EG + `Trail10` + `50K→50/1L→1L` | 387 | 220 / 122 / 0 | 24.0% | 2.75 | ₹78.87L | +57.7% | +12.2% | -11.2% | `+25%` / `+24%` / `+0.3%` / `+1.4%` |
| `R2-3`: Accum+EG + `Trail12` + `50K→75/1L→1L` | 363 | 228 / 137 / 0 | 26.2% | 2.79 | ₹89.78L | +79.6% | +16.0% | -11.6% | `+49%` / `+21%` / `+3.7%` / `-3.7%` |
| **`R2-5`: Accum+EG + `Trail15` + `50K→75/1L→1L` (Max 30)** | **251** | **178 / 129 / 0** | **31.1%** | **3.33** | **₹1.04 Cr** | **+107.1%** | **+20.3%** | **-9.7%** | **`+42%` / `+36%` / `+5.5%` / `+1.8%`** |
| **`R2-6`: Accum+EG + `Trail15` + `50K→1L→1L→1L` (Max 30)** | **248** | **174 / 125 / 71** | **25.8%** | **3.59** | **₹1.17 Cr** | **+134.6%** | **+24.1%** | **-10.6%** | **`+49%` / `+43%` / `+6.6%` / `+2.9%`** |

### B. Choppy Market Stress Test *(Fresh ₹50L Start · Jan 2025 – Dec 2026)*

| Strategy | Trades | Win % | PF | End Cap | Total % | **CAGR** | **MTM Max DD** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Old Flat `₹50K` (No Pyramid, Trail10) | 393 | — | — | ₹49.20L | -1.6% | -0.8% | -8.6% |
| Prev Best: Inverted Pyr + `≤6%` 20EMA | 339 | 19.5% | 1.00 | ₹50.04L | +0.1% | +0.0% | -12.2% |
| **`R2-5`: Accum+EG + `Trail15` + `50K→75/1L→1L`** | **140** | **22.1%** | **1.45** | **₹60.65L** | **+21.3%** | **+10.4%** | **-11.4%** |
| **`R2-6`: Accum+EG + `Trail15` + `50K→1L→1L→1L`** | **139** | **18.7%** | **1.66** | **₹65.49L** | **+31.0%** | **+14.8%** | **-12.1%** |

---

## 2. What the Backtest Proved (Adopt vs. Reject)

### Proven Winners (Keep & Implement)
1. **`6M` Horizon Focus (`1M / 3M / 6M`, drop `2W`):** `2W` had negative OOS expectancy (`-0.09%`, PF `0.97`). `6M` had `+4.08%` OOS expectancy (PF `1.50`).
2. **Accumulation + Early→Golden Sequence Focus:** Filtering out isolated/repeated `Golden cross` whipsaws and `3+` signal clusters—allowing `Steady Accumulation`, `Early Accumulation`, and `Early Accum → Golden cross`—cut trades by **65%** (`704 → 248`) and boosted PF from **`2.21 → 3.59`**.
3. **Overextension Filter (`≤ +6%` above 20 EMA & `≤ +20%` 20d run-up):** Proven sweet spot (`PF 2.25–2.41` vs `PF 1.66` when stretched).
4. **`Trail15` ("Sit Tight" for 6M Swing/Positional Winners):** Widening trailing stop from `10%` to `15%` (matching `6M` `SL -15%`!) stopped shaking out real 6M multi-month winners during normal reactions—doubling choppy 2025–2026 PF and turning 2025–2026 from `+0.1%` to **`+21%–31%`** while actually **reducing** 4Y MTM Max DD to **`-9.7%` to `-10.6%`**.
5. **Climax Reversal Exit:** Cut 4Y Max DD from `-10.8%` to `-10.0%` and improved 2026 returns without hurting upside.
6. **Staged `₹50K` Pilot → `₹50K–₹1L` Pyramid:** Up to 3 staged adds (`₹50K` pilot → `+₹50K–1L` at `+8%–12%` → `+₹50K–1L` at `+18%` → optional `+₹50K–1L` at `+35%`, capped at 12% position weight) while keeping `Trail15` intact (never choke SL to `-6%` right after adding).

### Rejected Ideas (Disproven by Backtest — Do NOT Implement)
1. **Hard Market Breadth Halt (`<48% / <35%` > 50 EMA):** Cut 4Y CAGR from `+12.5%` down to **`+3.6%`** because it blocked entries right at market bottoms when the best 6M signals fire. **Instead:** Market Pulse (`Nifty 500`, `Midcap 100`, `Smallcap 100` + Sectors) will guide **sector leaning** and **position-size nudges** (`₹50K` vs `₹1L` pyramid tranches), NOT hard entry blocks.
2. **20-Day Stale-Probe Exit (`< +2%` after 20d):** Increased churn (`691 → 866` trades) and turned choppy 2025–2026 from `+0.5%` to **`-4.4%`** (PF `0.85`). Good 6M accumulation stocks often base 3–6 weeks before breaking out. Keep the longer `TIME STOP` (`180d` for 6M), not an aggressive 20-day exit.
3. **All Livermore Market-Moving / Syndicate / Shorting Tricks:** Explicitly excluded for ₹50L retail NSE delivery trading.

---

## 3. Final Implementation Blueprint (4 Workstreams)

### Workstream A — `1M / 3M / 6M` Horizons (Drop `2W`) + Ordered Sequence & Overextension Filters
- **`src/recommendation_engine.py`:**
  - `HORIZON_CONFIG` strictly ordered: `1M` (SL `-7%`, T1 `+12%`, Trail `6%`), `3M` (SL `-11%`, T1 `+20%`, Trail `10%`), `6M` (SL `-15%`, T1 `+35%`, Trail `15%`). Remove `2W`.
  - Output columns in strict order: `*_1M`, `*_3M`, `*_6M`.
  - Add ordered sequence features (`early_to_steady_30d`, `early_golden_pair_30d`, `golden_repeat_30d`, `over_cluster_3plus_60d`) to `FEATURE_COLS`.
  - Compute live **% above 20 EMA** and **20-day run-up** on candidates:
    - Anchor **Ideal Buy Zone** near `20 EMA - 2%` to `20 EMA + 6%` (bounded by `Signal_Price`).
    - If `pct_above_20ema > 6%` or `run20 > 20%`: label `WAIT BASE / PULLBACK` with exact ideal entry band near 20 EMA instead of chasing.
    - Compute live `R:R` from `Current_Price`.
  - Add **Climax Reversal** danger flag (`gain ≥ 15%`, `vol ≥ 2.5x 20D avg`, closes in bottom 25% of range `≥ 5%` off intraday high).
- **`src/export_web_data.py`, `docs/queries.js`, `docs/index.html`, `docs/recommendations.js`, `tests/test_recommendation_engine.py`:**
  - Replace `2W` with `6M` in strict `1M / 3M / 6M` order everywhere (Timeframe pills, Drawer table, PDF report, unit tests).

### Workstream B — Market Pulse (`MARKET_INDEX_HISTORY` + `MARKET_PULSE`)
- **`src/market_pulse.py` (new):**
  - Separate table `MARKET_INDEX_HISTORY` (`Ticker`, `Index_Name`, `Category`, `Date`, `Open`, `High`, `Low`, `Close`, `Volume`, PK `(Ticker, Date)`).
  - Supports `--backfill` (one-time 2021+ historical load) and default daily mode (**7-day fetch & upsert/merge**).
  - Tracks `Nifty 50`, `Nifty 500`, `Nifty Midcap 100`, `Nifty Smallcap 100` + 12 NSE sectors (`Bank`, `IT`, `Pharma`, `Auto`, `FMCG`, `Metal`, `Realty`, `Energy`, `Infra`, `FinService`, `PSU Bank`, `Media`).
  - Builds `MARKET_PULSE` summary (`Close`, `1W/1M/3M/6M %`, `% vs 50/200 EMA`, `RS vs Nifty 500`, `Verdict`: `Lean In` / `Neutral` / `Avoid`) and exports into `docs/data/web_core.json`.
  - **UI (`docs/`):** Compact collapsible **Market Pulse** strip on Picks showing Cap Tiers + **Sectors to Lean Into** vs **Sectors to Avoid**.
  - **CI (`.github/workflows/run_notebook.yml`):** Run `python src/market_pulse.py` daily before `recommendation_engine.py` and `export_web_data.py`.

### Workstream C — Dynamic `₹50K` Pilot → `₹50K–₹1L` Pyramid + `Trail15` (`docs/portfolio.js`, `docs/recommendations.js`)
- Keep Risk Calculator starter default at **`0.1%` (`₹5,000` max loss/trade ≈ `₹50K` pilot)**.
- Upgrade `PYRAMID` logic in `docs/portfolio.js`:
  - **Stage 1 → Pyramid #1 (`+₹50K` to `+₹1L`):** Trigger when holding gain is `+8%` to `+15%`, price is `> 20 EMA` and `≤ +9%` above 20 EMA (not overextended), and Market Pulse is not `Avoid`. Recommend **`₹75K–₹1L`** if gain `≥ +12%` & Market Pulse is `Lean In`, else **`₹50K`**.
  - **Stage 2 → Pyramid #2 (`+₹50K` to `+₹1L`):** Trigger at `+18%` to `+30%` (and optional Stage 3 at `+35%+`) when `≤ +12%` above 20 EMA, up to 12% position cap.
  - Display **exact add shares & `₹` amount**, **exact continuation buy price zone**, and **exact GTT `Trail15` Stop-Loss price** (never choke SL to `-6%` right after adding).

### Workstream D — Expected Portfolio Performance Forecast (`1M / 3M / 6M` Prediction in `docs/portfolio.js`)
- Browser-local value-weighted forecast over active holdings for **`1M`**, **`3M`**, and **`6M`**:
  - Uses signal-backed `Exp_Net_1M/3M/6M`, `Target1_1M/3M/6M`, `SL_1M/3M/6M` where available, and Market-Pulse-adjusted empirical baseline for non-signal holdings.
  - Displays **Bear / Base / Bull** `₹` & `%` ranges, **Total SL Risk Budget**, and **% Signal-Backed Coverage** in a compact **Expected Portfolio Outlook (`1M / 3M / 6M`)** card on **My Portfolio**.
