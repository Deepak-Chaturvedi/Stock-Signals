# Future Requirements

## 1. Rolling NSE Delivery % History (`DELIVERY_HISTORY`)
- **Status:** Planned (noted 2026-12-19)
- **Goal:** Replace the current single-day `Delivery_Pct` snapshot in `STOCK_PRICES` with a rolling multi-day history so we can separate genuine multi-week institutional delivery accumulation from one-off daily noise.

### Storage Options to Decide Later (Inside `data/stocks.db`, currently ~28.4 MB)
- **Option A — `DELIVERY_HISTORY` Table (90d or 180d inside `stocks.db`):** Keeps day-by-day `(Symbol, Date, Delivery_Pct, Deliv_Qty)` for 90 trading days (~3.5–4.5 MB) or 180 trading days (~7–9 MB), enabling pattern backtests (e.g., multi-day >60% delivery streaks) and rolling 5d/20d/60d metrics.
- **Option B — Hybrid (180d in `stocks.db` + Local Cache):** Keeps 180 trading days in `stocks.db` for daily CI/UI and stores older NSE `MTO` files in untracked `data/backups/delivery_cache/` for multi-year backtests.
- **Option C — Columns-Only on `STOCK_PRICES` (~0 KB growth):** Adds `Deliv_EMA5`, `Deliv_EMA20`, and `Deliv_Spike` to `STOCK_PRICES` and stamps signal-day values onto `SIGNAL_RETURNS` (no day-by-day non-signal history).
2. **Data Ingestion (`src/get_stocks_data.py`):**
   - **One-time backfill:** Fetch the last 60–90 trading days from NSE's free `MTO_DDMMYYYY.DAT` archive (`https://nsearchives.nseindia.com/archives/equities/mto/`).
   - **Daily CI update:** Append/upsert the latest trading day's NSE MTO delivery data automatically during the daily GitHub Actions run (failsafe on holidays/network errors).
3. **Recommendation Engine & UI (`src/recommendation_engine.py`, `src/export_web_data.py`, `docs/recommendations.js`):**
   - Compute `Deliv_5d_Avg`, `Deliv_20d_Avg`, and `Deliv_Spike_Ratio` (`today / 20d avg`) per stock.
   - Make delivery scoring **direction-aware**: reward rising/high delivery on up/flat days, and penalize heavy delivery on sharp red distribution days.
   - Display rolling delivery trend (`Deliv: 59% (20d avg 44%)`) in the Stock Detail Drawer's Live Technical Health grid.
4. **Backtest Gate Before Engine Integration:**
   - Once sufficient `DELIVERY_HISTORY` accumulates (at least 6–12+ months of daily history), run walk-forward OOS + MTM backtests via `src/run_backtest_benchmark.py` (logged in `tests/backtests/`).
   - **Promote** `Deliv_5d_Avg`, `Deliv_20d_Avg`, and `Deliv_Spike_Ratio` into `FEATURE_COLS` and live scoring weights in `src/recommendation_engine.py` **only if** the backtest proves a measurable edge (improved OOS Profit Factor / Net Expectancy or lower Max Drawdown vs. baseline).
