# Stock Recommendation Engine & Signal Upgrade Plan

**Branch:** `dev/stock-recommendation-engine-5Dec2026`  
**Started:** 2026-12-05  

## Goals
1. **Never modify `main` directly** — all work on `dev/stock-recommendation-engine-5Dec2026`.
2. **Review & Upgrade Signals (`src/accumulation_signal.py`, `src/ema_signal.py`, `notebooks/Stock_signals_execution_daily.ipynb`):**
   - Fix `raw_data_needed` in `notebooks/Stock_signals_execution_daily.ipynb` (currently `analysis_period + 30` = 45 days, which breaks `200ema`, `30dv`, and accumulation windows) back to ~2.6 years (`950` days).
   - Upgrade **Accumulation Signal** to detect **steady, multi-period accumulation** (14d, 30d, 60d, 90d) using normalized Chaikin Money Flow (CMF), Up/Down Volume Ratio, A/D monotonicity/consistency (rejecting one-day spikes), volatility contraction, and Stage 2 trend alignment (`Close > 200ema`, `Close > 50ema`).
   - Review **EMA Crossovers (Golden Cross / Death Cross)** against `SIGNAL_RETURNS` historical win rates and tighten/improve filters.
3. **Statistical Stock Recommendation Engine (`src/recommendation_engine.py`):**
   - Train/calibrate a statistical scoring model on `SIGNAL_RETURNS` (historical win rate, expected return, max drawdown, days-to-peak by signal type, trend regime, CMF/RSI/volume).
   - Generate `SIGNAL_RECOMMENDATIONS` table in `data/stocks.db` with public generic actions (`BUY`, `HOLD`, `REDUCE`, `SELL` / `AVOID`), confidence score (0–100), and human-readable rationale.
4. **Web UI & Private Portfolio Integration (`docs/`):**
   - Add a **Recommendations** page/tab alongside **All Signals** in `docs/index.html`.
   - Support **100% client-side** upload of Zerodha tradebook CSVs (`tradebook-*.csv` format) or standard portfolio CSVs, stored **only in browser `localStorage`** (zero personal data in Git or on any server).
   - Merge local holdings with `stocks.db` signals/recommendations to show personalized **BUY / SELL / HOLD / REDUCE** for the user, while public visitors only see generic recommendations.

## Progress Log
- [x] Branch `dev/stock-recommendation-engine-5Dec2026` created
- [x] Plan saved to `docs/STOCK_RECOMMENDATION_PLAN.md`
- [ ] Step 1: Fix `raw_data_needed` & review/upgrade Steady Accumulation + EMA signals
- [ ] Step 2: Build & test `src/recommendation_engine.py`
- [ ] Step 3: Build Recommendations page + private Zerodha CSV portfolio integration in `docs/`
