# Changelog

All notable changes to this project will be documented here.

## [1.3.4] - 2026-12-12

### Added
- Wired `recommendation_engine.generate_recommendations(db_path)` into `notebooks/Stock_signals_execution_daily.ipynb` for daily automated updates.
- Added `Early Accumulation` (14d/25d/30d windows with `Close <= 1.15 * 50ema` entry guard) alongside `Steady Accumulation` via `Signal_Stage` in `src/accumulation_signal.py`.

### Changed
- Added an extension penalty to `src/recommendation_engine.py` to downgrade signals that have already rallied >15%–50%+ since signal date.
- Propagated `Signal_Stage` (`Early Accumulation` / `Steady Accumulation`) into `SIGNAL_RETURNS` (`src/signal_returns.py`) and `SIGNAL_RECOMMENDATIONS` (`src/recommendation_engine.py`).

## [1.3.3] - 2026-12-05

### Added
- Add a statistical stock recommendation engine with BUY/HOLD/REDUCE/SELL classifications.
- Upgrade accumulation signals using multi-horizon CMF and AD consistency.
- Add a Recommendations page with a private, client-side Zerodha CSV portfolio interface.
- Restore the daily notebook raw_data_needed lookback to 2.6 years.
- Incorporate the stock recommendation engine and signal upgrade plan.

## [1.3.2] - 2026-12-05

### Added
- Added US stocks support (`STOCK_DETAILS_US` table) and modular stock universe loaders (`src/modules/get_indian_stocks.py`, `src/modules/get_us_stocks.py`).
- Updated `get_company_symbols()` in `src/get_stocks_data.py` with `india_only` flag to load Indian or combined India + US equities.
- Added unit tests for accumulation signal handling in `tests/test_accumulation_signal.py`.

### Changed
- Updated Indian listed equities data in `data/stocks.db` and notebook execution in `notebooks/Stock_signals_execution_daily.ipynb` (`raw_data_needed` and India/US stock handling).
- Pinned `yfinance == 1.3.0` in `requirements.txt`.
- Updated `.gitignore` to ignore `data/transactions/`, `docs/data/`, `test/`, `data/securities/*`, and `__pycache__/*`.

### Fixed
- Added empty DataFrame and missing-column guards in `detect_gradual_accumulation()` and `filter_accumulation()` (`src/accumulation_signal.py`).
- Added metadata column mapping (`COLUMN_MAP`) and missing-column placeholder fallback in `generate_ema_signals()` (`src/ema_signal.py`).
- Increased file descriptor limit (`ulimit -n 4096`) in `.github/workflows/run_notebook.yml` to prevent `Too many open files` errors during CI runs.

## [1.3.1] - 2026-05-02

### Changed
- Use all timeframes to calculate days to peak instead of just considering 1m timeframe.
- bump version to 1.3.1 from 1.3.0 

## [1.3.0] - 2026-04-19

### Added
- Max return metrics (1W, 2W, 1M, etc.)
- Drawdown and From Peak calculations
- Days in Profit %

### Improved
- Mobile UI optimization
- Quick filters (Strong, Momentum, Low Risk)
- Frozen Symbol column

### Fixed
- Column mismatch issues
- DB sync issues across branches

## [1.1.1] - 2025-11-10
### Fixed
- Refreshed stock database and notebook outputs to reflect analysis on a larger set of tickers and a shorter analysis period (15 days).
- Updated signal generation,  and error handling for failed downloads. 


## [1.1.0] - 2025-11-09
### Added
- Added `generate_ema_signals()` to add ema_crossovers in past 30 days into the Database
- Added `clean_signal_columns()` function to sanitize signal-related columns before saving to SQLite.
- Integrated NaN-safe handling in `generate_ema_signals()` pipeline.
- Ensured text/date fields are blank instead of `NaN` or `None`.

### Fixed
- Prevented numeric columns (Price, Vol, Ratios) from being overwritten with zeros during cleanup.

---

## [1.0.0] - 2025-10-01
### Initial Release
- Added `generate_ema_signals()` pipeline for EMA crossovers.
- Added metadata and accumulation/distribution modules.
