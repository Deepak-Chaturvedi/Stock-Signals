# 📊 StockSignals

**Multi-Horizon Technical Signals, ML Recommendation Engine & Browser-Local Portfolio Tracker for Indian Equities (NSE)**

[![Daily Update](https://img.shields.io/badge/Update-Daily%209%3A30%20PM%20IST-2563eb)](#daily-automation)
[![Version](https://img.shields.io/badge/Version-v1.4.x-16a34a)](CHANGELOG.md)
[![Privacy](https://img.shields.io/badge/Portfolio%20Data-100%25%20Local%20Browser-0f172a)](#my-portfolio-100-private)
[![License](https://img.shields.io/badge/License-MIT%20(Educational)-64748b)](#license)

> **Live Dashboard:** Deployed via GitHub Pages from `docs/` using compact static JSON payloads (`web_core.json` ~300 KB gzipped + lazy-loaded `web_signals.json`).

---

## ✨ Key Features

### 1. Multi-Horizon Recommendation Engine (`1M / 3M / 6M`)
- **Self-Learning Walk-Forward Models (`src/recommendation_engine.py`):** Per-horizon L2-regularized logistic regression with 180-day exponential time-decay weighting trained strictly on leak-free, matured **2022+** outcomes in `SIGNAL_RETURNS` (net of 0.40% NSE delivery transaction costs).
- **Big-Winner Structural Archetype:** Scores Stage-2 EMA alignment (`Close > 20 > 50 > 200 EMA` & rising 200 EMA), proximity to 52-week high, Volatility Contraction Ratio (`VCR 10/50`), Wilder RSI (`21 / 50`), A/D Line trend, 60-day Chaikin Money Flow (`CMF 60`), Up/Down volume ratio, and price efficiency (`Eff 20`).
- **Entry, Sequence & Risk Guards:** Anchors Entry Zones near the 20 EMA, flags extended stocks (`Stretched — Wait Base`), detects ordered signal sequences (`Early → Steady`, `Early ↔ Golden`), flags `Climax Reversal` volume spikes, and gates weak setups (`BROKEN TREND`, `BELOW ENTRY — WEAK`, `WEAK RS — LAGGARD`).
- **Rolling NSE Delivery % EMAs (`src/get_stocks_data.py`, `src/backfill_delivery_ema.py`):** Zero-bloat rolling `Deliv_EMA5`, `Deliv_EMA20`, `Deliv_EMA50`, and `Deliv_Spike` (`Today / 20d EMA`) tracked directly on `STOCK_PRICES` and stamped onto new `SIGNAL_RETURNS` rows for display and future walk-forward backtesting before entering ML weights.

### 2. Market Pulse (`src/market_pulse.py`)
- Tracks **Nifty 50, Nifty 500, Midcap 100, Smallcap 100**, and **12 NSE sectoral indices** inside `MARKET_INDEX_HISTORY` (2021+ daily OHLCV with incremental 7-day daily updates).
- Classifies sectors into **`Lean In`**, **`Neutral`**, and **`Avoid`** by relative strength vs. Nifty 500 and 50/200 EMA trend posture.

### 3. Interactive Stock 360° Drawer
- **Embedded TradingView Charts:** Collapsible `BSE | NSE` candlestick chart with Volume, EMA, Wilder RSI, A/D Line, and fullscreen modal (zero DB storage overhead).
- **Live Technical Health & Archetype Check:** 2×2/2×3 diagnostic grid including Stage-2 status, vs. 52W High, vs. 20 EMA, A/D flow, Wilder RSI 50, Base VCR, and Delivery % (`5d / 20d / 50d` EMAs).
- **Dynamic Position Size & Risk Calculator:** Capital-scaling sizing (`3%` base / `5%` high-conviction pilot, `8%` hard buy cap, `-14%` survival cushion) with 1-click links to **Zerodha Kite**, **TradingView**, **Screener.in**, and printable **PDF Reports**.

### 4. My Portfolio (100% Private & Browser-Local)
- **Zero Server Uploads:** Tradebooks, holdings, dividends, and watchlist live strictly inside your browser's `localStorage` with JSON Backup/Restore.
- **Universal CSV Loader & ISIN Resolver (`docs/portfolio.js`, `src/build_isin_map.py`):** Auto-parses Zerodha, Groww, Upstox, Angel One, ValueResearch, and custom CSVs with an interactive column mapper and 5,489+ ISIN mappings.
- **Lot-Level FIFO Accounting & Timeframes:** `All | CY | PY | 1Y | YTD | 6M | 3M | 1M` slices powering Active vs. Sold-Off KPIs, grouped past transactions, and Buy Date sorting.
- **XIRR & Benchmark Comparison (PME):** Hybrid Newton-Raphson + bisection **XIRR** and lot-matched **Public Market Equivalent (PME)** comparison against **Nifty 500** and **Nifty 50** (exact same buy/sell dates and rupee amounts) showing XIRR Alpha and `₹` Alpha.
- **Execution Engine & Outlook:** Automated `Exit`, `Book Profit`, `Reduce`, `Pyramid` (dynamic `+2.5%` adds up to `8%` cap, `≤4` Core Winners `>5%`, `Max 18` holdings, `≤30%` sector cap, `-12%` SL, `T1 +35%` book 40% + `Trail15`), and a `1M / 3M / 6M` Bear/Base/Bull portfolio forecast.

### 5. Cross-Platform PWA (Android, iPhone & Desktop)
- **Installable Home Screen App:** Ships with PNG (`192×192`, `512×512`), Android adaptive maskable (`512×512`), and iPhone `apple-touch-icon` (`180×180`) icons (**34.1 KB** total), icon-only **Install** button on Chrome/Edge, and a dismissible Safari *"Add to Home Screen"* hint on iOS.
- **Offline Support & Controlled Updates:** Network-first UI caching, Tabulator CDN runtime caching for offline **Signals**, amber **`Offline`** badge, and a **"New version available — Reload"** toast.
- **Mobile Ergonomics & Native Share:** iPhone notch / Dynamic Island safe-area padding, dynamic Light/Dark status-bar `theme-color`, long-press app shortcuts (**Picks, Portfolio, Signals, News**), manual **`↻` Refresh** button, `?symbol=` deep links, and native Web Share Sheet in the Stock 360° drawer.

---

## 🏗️ Architecture & Repository Structure

```text
Stock-Signals/
├── .github/workflows/
│   └── run_notebook.yml              # Daily 9:30 PM IST automation pipeline
├── data/
│   ├── stocks.db                     # SQLite database (optimized zero-loss schema)
│   └── backups/                      # Local DB backups & cached NSE MTO files (gitignored)
├── docs/                             # GitHub Pages frontend (HTML / CSS / JS PWA)
│   ├── index.html                    # Main dashboard UI & modals
│   ├── style.css                     # Dark/Light responsive theme
│   ├── db.js                         # JSON-first loader + IndexedDB cache + SQLite fallback
│   ├── queries.js                    # SQL queries for SQLite fallback mode
│   ├── recommendations.js            # Picks view, Market Pulse, Stock Drawer & TV charts
│   ├── portfolio.js                  # CSV parser, FIFO, Timeframes, XIRR & PME Benchmark
│   ├── script.js                     # All Signals tab (2025+ lazy-loaded)
│   ├── isin_map.json                 # ISIN-to-symbol lookup map
│   ├── manifest.json                 # PWA manifest & app shortcuts
│   ├── icons/                        # PNG icons (192, 512, maskable, apple-touch-icon)
│   ├── sw.js                         # Network-first SW + offline Tabulator CDN cache
│   └── data/
│       ├── web_core.json             # Compact recs, prices, pulse, audit & benchmark series
│       └── web_signals.json          # Lazy-loaded 2025+ historical signals
├── notebooks/
│   ├── Stock_signals_execution_daily.ipynb
│   └── Backfill_historical_signals_2022.ipynb
├── src/
│   ├── get_stocks_data.py            # OHLCV, technicals & incremental NSE delivery EMAs
│   ├── backfill_delivery_ema.py      # One-time NSE MTO archive EMA bootstrapper
│   ├── accumulation_signal.py        # Steady / Early Accumulation detector + Wilder RSI
│   ├── ema_signal.py                 # Golden Cross / Death Cross detector
│   ├── signal_returns.py             # Non-destructive upsert & daily trailing simulator
│   ├── recommendation_engine.py      # Multi-horizon ML scoring & live trade gates
│   ├── market_pulse.py               # Broad, cap-tier & 12 NSE sector RS tracker
│   ├── export_web_data.py            # Builds web_core.json & web_signals.json
│   ├── optimize_db.py                # Zero-loss SQLite column/snapshot optimizer
│   ├── build_isin_map.py             # Generates docs/isin_map.json
│   └── run_backtest_benchmark.py     # Walk-forward OOS & MTM benchmark logger
├── tests/
│   ├── test_accumulation_signal.py
│   └── test_recommendation_engine.py
├── CHANGELOG.md
├── VERSION
└── requirements.txt
```

---

## 🚀 Quick Start (Local Development & Testing)

### Setup
```powershell
git clone https://github.com/Deepak-Chaturvedi/Stock-Signals.git
cd Stock-Signals
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Common Commands
```powershell
# Run automated unit tests
.\venv\Scripts\python.exe -m pytest tests/ -v

# Update Market Pulse (7-day incremental index merge)
.\venv\Scripts\python.exe src/market_pulse.py

# Bootstrap NSE Delivery % rolling EMAs (5d / 20d / 50d)
.\venv\Scripts\python.exe src/backfill_delivery_ema.py

# Re-run recommendation engine & regenerate web JSON payloads
.\venv\Scripts\python.exe -c "import sys; sys.path.insert(0, 'src'); from recommendation_engine import generate_recommendations; generate_recommendations('data/stocks.db')"
.\venv\Scripts\python.exe src/export_web_data.py

# Zero-loss SQLite optimization (creates backup automatically under data/backups/)
.\venv\Scripts\python.exe src/optimize_db.py

# Preview the web dashboard locally
python -m http.server 8000 --directory docs
```

---

## 🕒 Daily Automation

GitHub Actions (`.github/workflows/run_notebook.yml`) runs automatically every day at **2:00 PM UTC (9:30 PM IST)**:
1. Runs `src/market_pulse.py` (7-day incremental NSE index merge).
2. Executes `notebooks/Stock_signals_execution_daily.ipynb` via `papermill` (OHLCV refresh, incremental NSE delivery EMAs, signal generation, non-destructive `SIGNAL_RETURNS` upsert, and `SIGNAL_RECOMMENDATIONS` rebuild).
3. Runs `src/export_web_data.py` to publish updated `docs/data/web_core.json` and `docs/data/web_signals.json`.
4. Commits updated `data/stocks.db` and web JSON exports back to `main`.

---

## ⚠️ SEBI-Compliant Legal Disclaimer

1. This project is developed and maintained for **educational, research, and informational purposes only**.
2. The creator of this project is **not registered with the Securities and Exchange Board of India (SEBI)** as a Research Analyst or Investment Adviser under the SEBI (Research Analysts) Regulations, 2014 or SEBI (Investment Advisers) Regulations, 2013.
3. The signals, scores, charts, entry zones, stop-losses, targets, forecasts, and portfolio metrics provided by this project **do not constitute investment advice, stock recommendations, or trading tips** of any kind.
4. This tool does not solicit, endorse, or encourage any person to buy, sell, or hold any securities.
5. No warranties or representations are made regarding the accuracy, completeness, or reliability of the data or statistical outputs.
6. Any action taken based on information from this project is at the **sole risk of the user**.
7. Users are strongly advised to consult a SEBI-registered investment adviser or research analyst before making any financial decisions.

By using or viewing this project, you acknowledge and agree to these terms.

---

## 📜 License & Author

- **License:** MIT License (educational and research use only; commercial or advisory redistribution is prohibited).
- **Author:** Maintained by [@Deepak-Chaturvedi](https://github.com/Deepak-Chaturvedi).
