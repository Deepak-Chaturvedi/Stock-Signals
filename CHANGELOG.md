# Changelog

All notable changes to this project will be documented here.

## [1.4.20] - 2026-12-26

### Changed
- **Deduplicated Guardrail Micro-Pills (`docs/recommendations.js`):** Hid the redundant `5%` / `2%` circuit price-band pill whenever a stock already displays an NSE surveillance badge (`ASM` / `ESM` / `GSM` / `IRP`, whose tooltip already shows `Price Band ±5%`), reserving standalone `5%` / `2%` pills for non-surveillance tight-band stocks.
- **Execution Check Lucide Icons (`docs/portfolio.js`, `docs/style.css`):** Replaced raw `⚠️` / `✅` emojis on Sold-Off Performance Execution Check with matching Lucide `alert-triangle` (amber) and `check-circle` (green) SVG icons.
- **Rebalanced News Semantic Color Palette (`docs/style.css`, `docs/news.js`):** Moved **Deal/Stake** (`.cat-deal`, `.np-deal`) to **Violet (`#A855F7` dark / `#7E22CE` light)** and **Div/Split** (`.cat-dividend`, `.np-dividend`) to **Teal (`#14B8A6` dark / `#0D9488` light)** so **Gold/Amber (`#F59E0B`)** is reserved uniquely for **★ Picks** chips.
- **Cache Busting (`docs/index.html`, `docs/sw.js`):** Bumped `style.css?v=71`, `portfolio.js?v=49`, `news.js?v=25`, `recommendations.js?v=91`, and `sw.js` → `stock-signals-ui-v94`.

## [1.4.19] - 2026-12-26

### Added
- **NSE Price-Band & Surveillance Guardrails (`src/nse_guardrails.py`, `src/modules/get_indian_stocks.py`, `src/export_web_data.py`, `.github/workflows/run_notebook.yml`, `docs/db.js`, `docs/recommendations.js`, `docs/portfolio.js`):** Fetches NSE public `sec_list.csv` (daily price bands) and `REG_IND` surveillance files (ESM / ASM / GSM / IRP, handling NSE's `100` clean sentinel), stores nullable `PRICE_BAND` & `SURVEILLANCE` columns on `STOCK_DETAILS` (preserved across refreshes), exports only flagged symbols (`guardrails`) into `web_core.json`, and displays zero-clutter micro-pills (`ESM-1`, `ASM-LT1`, `5%`, `2%`) on Picks, active Portfolio holdings, and the Stock 360° drawer header.
- **Upcoming Financial Results Indicator (`src/fetch_news.py`, `docs/news.js`, `docs/recommendations.js`, `docs/portfolio.js`):** Extracts scheduled financial-results board meeting dates from NSE `Board_Meetings.xml` into `upcomingResults` in `web_news.json` and displays a compact amber `Res Xd` micro-pill when results are within 10 days.
- **Publicly Trending News & Sentiment Icons (`src/fetch_news.py`, `docs/news.js`, `docs/index.html`, `docs/style.css`):** Added Google News India Business Top Headlines RSS, multi-outlet story clustering (`sc` / `tr`), and headline-only positive/negative sentiment classification (`sent`); added the **`Trending`** filter pill in the News Feed bar, a clean **`Trending`** badge on trending cards, and compact green/red positive/negative trend icons.
- **Scalable Passive News Logging for Future ML (`src/signal_returns.py`):** Added a frozen, point-in-time `News_Context` JSON column on `SIGNAL_RETURNS` (`{"v":1,"n7":...,"d7":...,"tr":...,"out":...,"pos":...,"neg":...,"s":...,"c":...,"sm":...}`) strictly capped at `<= Signal_date 15:30 IST` (leaving historical pre-news rows `NULL`) to accumulate leak-free news, trending, sentiment, catalyst, and smart-money features for future walk-forward backtesting.
- **Unit Tests & Regression Backtest (`tests/test_market_pulse.py`, `tests/test_nse_guardrails.py`, `tests/test_signal_returns_news_context.py`, `tests/test_fetch_news.py`):** Expanded suite to `64 passed` and logged `v1.4.19` benchmark audit (`OOS PF 1.63`, `4Y CAGR +5.4%`, zero drift vs. `v1.4.18_audit`).

### Changed
- **Monochrome Lucide Icon Unification (`docs/portfolio.js`, `docs/recommendations.js`):** Replaced remaining emojis (`📊`, `🔮`, `📉`, `ℹ️`, `📡`) across Portfolio Insights & Actions, Performance vs. Benchmark, Expected Portfolio Outlook, Sold-Off Performance, and Market Pulse with matching monochrome Lucide SVGs.
- **Flexible Mobile-Safe Table Sizing & `maxHeight` (`docs/recommendations.js`, `docs/script.js`, `docs/portfolio.js`):** Switched Picks (`66vh`), Signals (`68vh`), and Portfolio (`62vh`) Tabulator tables from fixed `height` to `maxHeight` with `fitDataStretch` and explicit numeric `minWidth` (unfreezing `Rank` and using compact `Symbol` width on `< 768px` Table view) to eliminate empty vertical scroll voids and header clipping.
- **App-Wide Sleek Scrollbars (`docs/style.css`):** Added `color-scheme: dark/light`, unified thin (`8px`) floating rounded scrollbars across the entire app (tables, drawer, modals, page), and added `12px` breathing room below the last Tabulator row.
- **Faster Signals Web Export (`src/export_web_data.py`):** Added `_load_signals_2025()` mapping `Company Name` via an in-memory `STOCK_DETAILS` dictionary to avoid SQLite 3.28 `ROW_NUMBER()` join overhead.
- **Roadmap Update (`docs/FUTURE_REQUIREMENTS.md`):** Marked Smooth Stretch Penalty as Implemented (`v1.4.11`) and logged Indian FY Realized Tax Summary (STCG vs. LTCG), Brand Logo Redesign, and Public Android App (Play Store TWA) under Future.
- **Cache Busting (`docs/index.html`, `docs/sw.js`):** Bumped `style.css?v=70`, `db.js?v=13`, `portfolio.js?v=48`, `script.js?v=20`, `news.js?v=24`, `recommendations.js?v=90`, and `sw.js` → `stock-signals-ui-v93`.

### Fixed
- **Nifty Midcap 100 & Nifty Smallcap 100 Market Pulse (`src/market_pulse.py`):** Removed mismatched `^NSEMDCP50` fallback, prevented cross-ticker mixing in `build_market_pulse_table()`, added NSE official `ind_close_all_DDMMYYYY.csv` backfill & daily fallback, and guarded `yfinance` import for local Python 3.7 venv compatibility.

## [1.4.18] - 2026-12-26

### Added
- **News Read / Unread Tracking (`docs/news.js`, `docs/portfolio.js`, `docs/style.css`):** Clicking any headline/link or tapping the per-card `✓` button marks a story as read and hides it by default. Added compact **`Show Read (N)` / `Hide Read`** toggle and **`Mark all read`** action in the News meta strip, dimmed styling with one-tap mark-unread when viewing read stories, and full sync in Universal Backup & Restore JSON (`appPrefs.newsRead` for both `Smart Merge` and `Replace All`).
- **News `Watchlist` Multi-Select Filter & Unread Dot (`docs/index.html`, `docs/news.js`):** Added the **`Watchlist`** filter pill (matching Bookmark icon) between `Portfolio` and `Smart Money` in the News Feed bar for multi-select combos (`Watchlist + Catalysts`, `Watchlist + NSE Filings`, etc.), and included Watchlist stocks in the News tab unread indicator dot.
- **Plain-English "How to Use" Playbook in Info Modal (`docs/index.html`, `docs/recommendations.js`, `docs/style.css`):** Upgraded the Info modal (`Guide, Glossary & Info`) with a default **How to Use** tab covering the 5-minute evening routine, Stock 360° pre-buy checklist, 10-minute weekly Sunday routine, and Quick Badge & Icon Key (while footer `"Read Full Disclaimer"` continues opening Disclaimer directly).
- **Stock 360° Printable PDF Report Sync (`docs/recommendations.js`):** Added a clickable **`Link` (`Open ↗`)** column to Recent News & Filings, header **`In Portfolio` / `Previously Sold Off` / `Watchlisted`** status pills, **Personal Notes & Price Alerts** section, **Grouped Past Transactions** table, **Best Horizon `★`** marker, and clickable **Quick Links** footer (TradingView, Screener.in, Zerodha Kite).

### Changed
- **Distinct Picks (Star) vs. Watchlist (Bookmark) Icons (`docs/index.html`, `docs/recommendations.js`, `docs/script.js`, `docs/news.js`, `docs/style.css`):** Resolved icon overlap by switching all Watchlist toggles, filter pills, and badges to a crisp Lucide **Bookmark** icon (outline when unsaved, filled blue when saved) while keeping the 5-point **Star** exclusively for **Picks** — enabling dual Pick + Watchlist badges on News chips.
- **Mobile 5-KPI Dashboard Readability (`docs/style.css`):** Enlarged mobile KPI labels and values across both **Picks** (`#recKpiStrip`: labels `10px`, values `18px`) and **Portfolio** (`#portfolioKpis`: labels/subtext `10px`, values `13.5px` / `14.5px` on 4-col) with narrow-screen (`<= 375px`) safeguards.
- **Restored `🎯` Big-Winner Archetype Badge (`docs/recommendations.js`, `docs/style.css`):** Brought back the original `🎯` archetype badge on Picks cards to match the Stock 360° drawer and PDF report.
- **Plain-English User-Focused `README.md`:** Rewrote `README.md` as a concise, plain-English guide to using the live StockSignals Dashboard (web & mobile PWA), stripping out internal developer setup and repository jargon.
- **Cache Busting (`docs/index.html`, `docs/sw.js`):** Bumped `style.css?v=67`, `db.js?v=12`, `portfolio.js?v=46`, `script.js?v=19`, `news.js?v=23`, `recommendations.js?v=88`, and `sw.js` → `stock-signals-ui-v89`.

### Fixed
- **Corporate Action / Stock Split Price Handling (`src/recommendation_engine.py`, `src/get_stocks_data.py`, `src/signal_returns.py`, `tests/test_recommendation_engine.py`):**
  - Updated `generate_recommendations()` to use split-adjusted `SIGNAL_RETURNS.Updated_Signal_Price` (scaling fallback `Signal_EMA20` and `post_max_p`, plus guarding against stale pre-split live EMAs) — immediately fixing `BOSCHLTD` (`₹56,600 → ₹2,830`) and `SBCL` (`₹1,170.6 → ₹390.2`) from false `STOP HIT / SELL` back to accurate `BUY · IN ENTRY ZONE`.
  - Added `sanitize_unadjusted_splits()` in `fetch_stock_data()` before EMA calculation to catch and back-adjust overnight split/bonus discontinuities on Day 0 when NSE Bhavcopy updates ahead of Yahoo Finance.
  - Hardened `_upsert_signal_returns()` with same-day split propagation and idempotent cross-row split back-adjustment for older preserved signals (fixing `BESTAGRO` 2025 preserved rows from `-97.35%` to `-59.97%`).
- **Privacy & XSS Hardening (`docs/index.html`, `docs/db.js`, `docs/recommendations.js`):** Added `<meta name="referrer" content="no-referrer" />`, strict `?symbol=` and `?branch=` parameter sanitization, HTML escaping (`_escHtml`) in Backup modal and PDF report, `_safeHttpUrl()` validation on News links, and `rel="noopener noreferrer"` on external drawer links.

## [1.4.17] - 2026-12-26

### Added
- **Per-Stock Notes, Price Alerts + Snooze & Global `Alerts | Notes` Notebook (`docs/user_state.js`, `docs/index.html`, `docs/recommendations.js`, `docs/portfolio.js`, `docs/script.js`, `docs/news.js`, `docs/style.css`):**
  - Auto-expanding **Notes & Price Alerts** section inside Stock 360° drawer with tag pills (`Watching`, `Planned`, `Holding`, `Avoid`, `Mistake`), thesis textarea, 1-tap `SL` / `Entry` / `T1` preset price chips, `Once` / `Re-Cross` (1.5% pullback hysteresis), `Snooze (1D / 3D / 1W / Re-Cross)` with weekend-skipping `1D`, inline `Adjust`, and `Done` (auto-logs to note).
  - Header 🔔 **`Alerts | Notes`** modal with smart auto-alerts (Holdings SL/T1, Holdings Risk/Smart Money SELL news, Watchlist Entry Zone), tag-filterable **Notes** notebook tab, clickable inline micro-icons across Picks/Signals/Portfolio, Note tag & text matching in global search, and micro-dot indicators on News ticker chips.
- **Universal Broker Import — CSV, XLS, XLSX (`docs/portfolio.js`, `docs/index.html`, `docs/recommendations.js`, `docs/sw.js`):** Unified `parseNormalizedMatrix()` + `parseBrokerFile()` pipeline with lazy-loaded SheetJS (cached offline in `sw.js`), automatic header-row detection across preamble rows and blank leading columns, multi-sheet workbook scanning, `value / qty` price derivation for Groww-style exports, non-executed order & footer filtering, universal datetime / Excel-serial date normalization, and upgraded `Map File Columns` modal with optional `Total Value`.
- **Universal Backup & Restore JSON (`docs/portfolio.js`, `docs/user_state.js`, `docs/recommendations.js`, `docs/index.html`):** Single compact Lucide SVG **`Backup`** button in Portfolio with unsaved-changes dot, IST-timestamped `StockSignals_backup_YYYYMMDD_HHMM.json` (`version: 3`) capturing Portfolio, Watchlist, Notes, Alerts, Snoozes & App Preferences, Drag-and-Drop / File Picker restore preview with **`Smart Merge`** vs **`Replace All`**, mobile Share Sheet support with graceful download fallback, and live full-app refresh.
- **Watchlist `☆/★` Star Toggle on All Signals (`docs/script.js`, `docs/recommendations.js`):** Quick star/unstar buttons on both All Signals desktop table and mobile cards.

### Changed
- **UI & Icon Consistency Pass (`docs/style.css`, `docs/index.html`, `docs/recommendations.js`):** Unified desktop (`12.5px`) and mobile (`13px`) typography across all inputs, search boxes, selects, and textareas, aligned mobile header icon heights, replaced remaining raw emojis/Unicode chars with monochrome Lucide `<svg class="ui-icon">` icons, removed redundant `YTD` pill from Portfolio Timeframe selector, and bumped cache versions (`style.css?v=64`, `portfolio.js?v=45`, `user_state.js?v=4`, `script.js?v=18`, `news.js?v=20`, `recommendations.js?v=84`, `sw.js` → `stock-signals-ui-v84`).

## [1.4.16] - 2026-12-25

### Added
- **Multi-Select News Filters (`docs/news.js`):** Converted Feed scopes (`Picks`, `Signals`, `Portfolio`, `Smart Money`, `NSE Filings`, `Catalysts`) and Catalyst subfilters (`Results`, `Order Win`, `Div/Split`, `Deal/Stake`, `Risk`) into `Set`-based multi-select pills — AND across Feed scopes (requiring matching symbol intersection when multiple entity scopes are selected) and OR across Catalyst subfilters within `Catalysts`. Clicking **`All`** clears the group; clicking an active pill toggles it off.
- **Active vs Sold-Off Portfolio Badge Everywhere (`docs/portfolio.js`, `docs/recommendations.js`, `docs/script.js`, `docs/news.js`, `docs/style.css`):** Added `PORTFOLIO_BADGE_SOLD_HTML` (`.held-tag.held-sold-off` — same briefcase icon with transparent background and muted neutral color/border, tooltip `"Previously Held (Sold Off)"`), `getClosedHoldingsSummary()`, `getPortfolioSymbolStatus()`, and `getPortfolioBadgeHtml()`. Active holdings (including partially-sold lots) keep the solid blue briefcase icon unchanged; fully sold-off stocks now show the transparent/muted briefcase icon across **Picks** (desktop & mobile), **All Signals** (desktop & mobile), **Portfolio** (desktop & mobile), **News** (trending & story chips), and the **Stock 360°** drawer header.

### Changed
- **Cache Busting (`docs/index.html`, `docs/sw.js`):** Bumped `style.css?v=59`, `portfolio.js?v=37`, `script.js?v=16`, `news.js?v=18`, `recommendations.js?v=78`, and `sw.js` → `stock-signals-ui-v74`.

## [1.4.15] - 2026-12-25

### Changed
- **News & NSE Filing Deduplication (`src/fetch_news.py`, `docs/data/web_news.json`, `tests/test_fetch_news.py`):** Expanded pairwise deduplication window to **72 hours**, added `normalize_filing_event()` (strips leading `<prefix>:` and trailing `-XBRL`/`-PDF` suffixes), added `/corporate/xbrl/` URL symbol extraction, deduplicated repeated NSE filings (including `HORIZONIND` 10× → 1×), same-day `NSE Bulk` cards, and short/syndicated news (`token_overlap` ≥ 0.80), and raised `MAX_ITEMS` from `1200` to `3000` (keeping `MAX_AGE_DAYS = 90`).
- **Entity Linking, Catalyst Classification & Trending Hygiene (`src/fetch_news.py`, `docs/data/web_news.json`, `tests/test_fetch_news.py`):** Narrowed `COMPANY_SUFFIX_RE` to legal suffixes only (restoring blue-chips like `ICICIBANK`, `BOSCHLTD`, `IOC`, and eliminating `MAHLOG`/`RPOWER`/`HCG`/`HNDFDS`/`PERSISTENT` false positives), prioritized primary equities over `-PP`/`-RE`/`DVR` tickers, excluded `NSE`/`BSE`, stripped brokerage attribution phrases (`BROKERAGE_QUOTE_RE`), added exact filing-prefix resolution and `" INDIA"` aliases, switched news catalyst tagging to **headline-only** with `RESULTS_EXCLUDE_RE` and `RISK_POLICY_RE` (removed `fii|dii` from `DEAL` and `capex` from `ORDER`, stripped stock-specific catalysts from unlinked news), and skipped 5+ symbol roundup listicles in `compute_trending()`.
- **Cache Busting (`docs/index.html`, `docs/sw.js`):** Bumped `recommendations.js?v=77` and `sw.js` → `stock-signals-ui-v73`.

### Fixed
- **Desktop Picks Portfolio Badge (`docs/recommendations.js`):** Replaced the hardcoded `HELD` text pill in the desktop Picks Symbol column with `PORTFOLIO_BADGE_HTML` (briefcase icon) to match mobile cards and the Stock 360° drawer.
- **Included Since `v1.4.14` (`3174a56`, `e7a5317`):** Stock 360° live technicals & turnover polish, mobile News/Picks filter refinements, and PDF sync.

## [1.4.14] - 2026-12-24

### Added
- **Cross-Platform Progressive Web App (PWA) for Android, iPhone/iPad & Desktop (`docs/manifest.json`, `docs/icons/*`, `docs/sw.js`, `docs/index.html`, `docs/style.css`, `docs/recommendations.js`, `docs/db.js`):**
  - **Native App Icons & Adaptive Maskable Support (`docs/icons/`):** Generated crisp anti-aliased PNG icons (`icon-192.png`, `icon-512.png`, `icon-maskable-512.png` with 80% Android adaptive safe zone, and `apple-touch-icon.png` `180×180` opaque PNG for iPhone/iPad Home Screen) — only **34.1 KB** total.
  - **App Shortcuts & Deep-Link Routing (`docs/manifest.json`, `docs/recommendations.js`):** Added long-press icon shortcuts for **Picks**, **Portfolio**, **Signals**, and **News** (`?tab=...`), plus `?symbol=...` deep links that auto-open the Stock 360° drawer.
  - **Universal Install Flow:** Captures `beforeinstallprompt` on Android & Desktop Chrome/Edge to show an icon-only header **Install** button matching the `ui-icon` aesthetic; displays a dismissible one-time *"Tap Share → Add to Home Screen"* banner in iPhone/iPad Safari (auto-hidden once installed).
  - **True Offline Mode & Controlled Updates (`docs/sw.js`):** Added `stock-signals-cdn-v1` runtime caching for Tabulator (`unpkg.com`) so the **Signals** tab works offline, `ignoreSearch: true` fallback for versioned assets & shortcut URLs, an amber **`Offline`** header pill, and controlled `SKIP_WAITING` activation with a non-intrusive **"New version available — Reload"** toast.
  - **iPhone Standalone Usability (`docs/db.js`, `docs/style.css`, `docs/index.html`, `docs/recommendations.js`):** Added `env(safe-area-inset-top/left/right)` header padding for iPhone notch / Dynamic Island, dynamic `<meta name="theme-color">` synced to Light/Dark mode, a manual **`↻` Refresh** button (`StockDB.reloadAll()`), a one-time iOS standalone Portfolio backup restore hint, `overscroll-behavior-y: contain`, `16px` mobile input fonts (prevents iOS Safari auto-zoom), and `44px` minimum mobile tap targets.
  - **Native Share Sheet (`docs/recommendations.js`):** Added Web Share API integration (`shareStockSetup`) in the Stock 360° drawer to share a stock's setup summary + deep link directly via Android/iPhone share sheets (with clipboard fallback on desktop).

### Changed
- **Compact Recommendation Cards (Option C) (`docs/recommendations.js`, `docs/style.css`):** Merged Action and exact Score into a single non-wrapping pill (`Strong Buy · 97.9`) via `cardActionScoreBadge()`, kept Row 1 strictly to Star + Rank + Symbol + Action/Score, moved secondary badges onto a single-line Row 2 (`Steady Accumulation • 6M • 5d ago`) in **Portfolio (briefcase icon) → Archetype (`🎯`) → News** order, dropped the redundant date string (kept in hover tooltip), and removed the duplicate `₹` from the `Current` label.
- **Stock 360° Drawer Polish (`docs/recommendations.js`, `docs/style.css`):** Aligned the Recommendation heading order with cards (`Recommendation (Steady Accumulation • 6M • 5d ago)`), added the Portfolio briefcase icon badge after the Action badge in the drawer header when held, and converted the 5 drawer actions (**Report, Share, Zerodha, TradingView, Screener.in**) into a single compact icon-only horizontal row.
- **Cache Busting (`docs/index.html`, `docs/sw.js`):** Bumped `style.css?v=56`, `db.js?v=10`, `recommendations.js?v=73`, and `sw.js` → `stock-signals-ui-v69`.

## [1.4.13] - 2026-12-24

### Changed
- **Bulk-Only `Smart Money` Sourcing (`src/fetch_news.py`, `docs/data/web_news.json`, `tests/test_fetch_news.py`):** Removed NSE `block.csv` fetching so `Smart Money` now sources only NSE Bulk Deals (`bulk.csv`) and Superstar Investors; `load_existing_news()` automatically purges any legacy `"NSE Block"` records on refresh. Updated unit tests (`44 passed`).
- **Cache Busting (`docs/index.html`, `docs/sw.js`):** Bumped `style.css?v=50` and `sw.js` → `stock-signals-ui-v63`.

### Fixed
- **Single-Line Navigation Tabs (`docs/style.css`):** Switched `.mobile-bottom-nav` from a 4-column grid to a single-row flex bar (`flex-wrap: nowrap`) so all 5 tabs (`Picks`, `Signals`, `Portfolio`, `News`, `Info`) stay on one line on mobile, and added `flex-wrap: nowrap` / `white-space: nowrap` to desktop `.nav-tabs` / `.nav-tab`.

## [1.4.12] - 2026-12-24

### Added
- **Zerodha-Pulse-Style News Tab (`src/fetch_news.py`, `docs/news.js`, `docs/data/web_news.json`):** Zero-DB-bloat, stdlib-only news aggregator reading `data/stocks.db` strictly in read-only mode (`?mode=ro`) and serving Indian financial RSS feeds (Economic Times, LiveMint, Business Standard, BusinessLine, Google News India, targeted top-30 Picks & Superstar Investor queries) with Pulse-style headline deduplication, 48H **Trending** strip, 90-day / 1,200-item rolling history, and CSV export.
- **4 Official NSE Corporate Filings RSS Feeds (`src/fetch_news.py`):** Pulls `Online_announcements.xml`, `Corporate_action.xml`, `Financial_Results.xml`, and `Board_Meetings.xml` (JSON API fallback), keying dedupe on `(url, headline)` so distinct companies sharing NSE index URLs are preserved.
- **Grouped `Smart Money` Tracker (`src/fetch_news.py`, `docs/news.js`):** Fetches NSE daily public `bulk.csv` and `block.csv`, drops intraday round-trips, deduplicates bulk/block overlaps, applies Option A filters (Superstar Investors any size, Institutions/MFs/FIIs `≥ ₹10 Cr`, mega deals `≥ ₹25 Cr`), and groups into **1 card per `(date, symbol)`** with green **`BUY`** / red **`SELL`** badges.
- **4×/Day Automated News Workflow (`.github/workflows/refresh_news.yml`):** Scheduled at **9:00 AM, 12:00 PM, 3:00 PM, and 9:00 PM IST** (`cron: "30 3,6,9,15 * * *"`), zero `pip install`, concurrency guard, and `git pull --rebase` before pushing `docs/data/web_news.json`.
- **Cross-Tab News Integrations (`docs/news.js`, `docs/recommendations.js`, `docs/script.js`, `docs/portfolio.js`):** Background `warmNewsIndex()` loader, 7D clickable inline SVG catalyst/news icons on **Picks**, **Signals**, and **Portfolio**, 1-row **`Holdings in the News`** strip with URL-styled **`News`** pill inside Portfolio Insights, collapsible **`Recent News & Filings`** inside the Stock 360° Drawer (auto-expanded when clicking an inline news icon), confluence Action/Score tooltips & `STRONG BUY` highlight on News ticker chips, Market Pulse verdicts (`Lean In`/`Neutral`/`Avoid`) in the News `Sector` dropdown, and unread indicator dot on the **`News`** nav tab.
- **Stock 360° Drawer Fundamentals Line (`src/export_web_data.py`, `docs/db.js`, `docs/recommendations.js`):** Exports compact `[Capitalization, MCap_Cr, PE, PB, Debt_pct]` for **2,609** stocks into `web_core.json` (0 KB DB growth) and displays a matching muted `11px` line below Sector (`Large Cap · ₹16.6L Cr · P/E 20 · P/B 1.8 · Debt 44%`).
- **Active Tab Persistence (`docs/recommendations.js`):** Remembers the active tab (`Picks`, `Signals`, `Portfolio`, `News`) in `localStorage` across page refreshes.
- **Unit Tests (`tests/test_fetch_news.py`):** 12 unit tests covering RSS 2.0/Atom parsing, `&` XML sanitization, NSE announcements & action/results RSS, short-word/ambiguous entity guards, catalyst tagging, bulk/block Smart Money grouping, rolling dedupe/prune, and read-only `stocks.db` check.

### Changed
- **News UI & Unified Iconography (`docs/index.html`, `docs/style.css`, `docs/news.js`):** Single-row Feed bar (`All | Picks | Signals | Portfolio | Smart Money | NSE Filings | Catalysts`) + Sector + Range (`1D | 7D | 30D | All`), contextual `Catalysts` sub-bar shown only when active, reused top header `Updated:` pill for News sync time, unified Lucide-style inline SVG icons across desktop & mobile nav/filters, removed redundant Refresh button, and 2-line clamped Pulse cards.
- **Compact `Action Needed Today` (`docs/portfolio.js`):** Impact-sorted within each bucket (`Exit`/`Reduce` by `CurrentValue`, `Book Profit` by `PnlRs`, `Pyramid` by `PnlPct`), guaranteeing ≥2 items per active bucket and hard-capped at **10** compact chips with hover hints and `+N more` counter.
- **Cache Busting (`docs/index.html`, `docs/sw.js`):** Bumped asset versions (`style.css?v=49`, `db.js?v=9`, `portfolio.js?v=36`, `script.js?v=15`, `news.js?v=17`, `recommendations.js?v=68`, `sw.js` → `stock-signals-ui-v62`).

### Fixed
- **Signals Tabulator Alignment (`docs/script.js`):** Removed `minWidth: undefined` which broke Tabulator 5.5.2 `fitDataStretch` column widths.
- **Git Tracking for News Payload (`.gitignore`):** Added `!docs/data/web_news.json` so `docs/data/web_news.json` is tracked locally and by GitHub Actions.
- **Empty-Fetch Overwrite Guard & Pacing (`src/fetch_news.py`):** Preserves existing `web_news.json` if a fetch returns `0` items, strips `INFORMED` / `MARKETS` / `DOLLAR` / `NSE` / `BSE` false positives, and paces Google News batches by `0.5s` to prevent `429` errors.

## [1.4.11] - 2026-12-23

### Added
- **In-Memory NSE Full Bhavcopy EOD Overlay (`src/get_stocks_data.py`):** Added `parse_nse_bhavcopy_csv()` and `fetch_latest_nse_bhavcopy()` to overlay official NSE Bhavcopy EOD prices strictly in memory (zero CSV files written to disk), closing Yahoo Finance's overnight `.NS` settlement gap. Skips redundant stale `.NS` Yahoo retries when Bhavcopy covers the latest trading day while preserving non-zero Yahoo `Dividends` and `Stock Splits`.
- **Exact Stock-Fetch IST Timestamp (`src/get_stocks_data.py`, `src/export_web_data.py`, `docs/db.js`, `docs/recommendations.js`, `docs/script.js`):** Stamped `STOCK_PRICES.UPDATE_DATE` with the exact IST ISO timestamp when prices are fetched (no new tables/columns), exported `lastUpdatedAt` alongside `lastUpdated` (`YYYY-MM-DD`) in `docs/data/web_core.json` and `web_signals.json`, and formatted the header pill as `23 Dec, 10:19 AM` / `22 Dec, 3:30 PM` (always IST without printing `"IST"`, capping at `3:30 PM` after market close or for prior trading days).

### Changed
- **Soft-Weighted Entry Penalties (`src/recommendation_engine.py`, `docs/recommendations.js`):** Replaced hard `HOLD` vetoes for stretched (`>8%` above 20 EMA), extended, below-entry, weak-RS (`<-35%` vs 52W High), and marginal-R:R (`1.0–1.5`) setups with backtest-tuned probability penalties (`Knee=8%, -1.0pp/%, cap -15pp`; removed `Mom2 > 25%` hard veto; 2022–2026 Holistic MTM `+93.2% → +126.4%`, CAGR `15.9% → 20.0%`, MaxDD `-19.3% → -16.7%`, Calmar `0.82 → 1.20`). Ultra-strong penalized setups can now earn `BUY` / `STRONG BUY` (within the Top-5% cap and `Priority_Rank`) with amber caution statuses (`STRETCHED — BUY`, `EXTENDED — BUY`, `PULLBACK — BUY`, `WEAK RS — BUY`) and tailored guidance. Lifecycle/risk hard exits remain unchanged.
- **Accurate Price-Update Logging & Cache Busting (`src/get_stocks_data.py`, `docs/index.html`, `docs/sw.js`):** Reported exact latest-date vs. older symbol counts in `update_current_stock_prices()`, and bumped static asset cache versions (`db.js?v=6`, `script.js?v=13`, `recommendations.js?v=57`, `sw.js` → `stock-signals-ui-v36`).

### Fixed
- **Pandas 2.2 `Date_1`/`Date_2` Accessor Fix (`src/ema_signal.py`):** Wrapped `Date_1`/`Date_2` in `pd.to_datetime(..., errors="coerce")` before `.dt.strftime("%Y-%m-%d")` to prevent `AttributeError` when a column is all-`NaN` object dtype.
- **Bytecode Ignore & Untrack (`.gitignore`):** Added universal `__pycache__/`, `*.py[cod]`, and `*$py.class` ignore rules and untracked all 6 previously tracked `.pyc` files from git.

### Tests & Data
- **Unit Tests (`tests/test_delivery_and_export.py`, `tests/test_recommendation_engine.py`):** Added/updated tests for Bhavcopy parsing and overlay, exact IST fetch timestamps, soft-weighted entry penalties, and `live_rr` boundaries (**31 passed**).
- **Refreshed Local Data (`data/stocks.db`, `docs/data/web_core.json`, `docs/data/web_signals.json`):** Updated from the `2026-12-23` run (`2,511` stocks at `2026-12-23`, `1,686` recommendations, `lastUpdatedAt: "2026-12-23T10:19:00+05:30"`).

## [1.4.10] - 2026-12-22

### Added
- **Monthly `STOCK_DETAILS` Fundamentals Cache (`src/refresh_stock_fundamentals.py`):** Idempotently added 10 columns directly on `STOCK_DETAILS` (`MCap`, `Capitalization`, `PE`, `PB`, `EPS`, `PS`, `debtToEquity`, `CashperShare`, `beta`, `META_UPDATED_DATE`) — zero new tables, **+0.26 MB** DB size, **2,620 / 2,620 (100%)** NSE stocks populated in `data/stocks.db` (`workers=2`, `pause_sec=0.8` defaults with zero rate limits).
- **Monthly Fundamentals GitHub Actions Workflow (`.github/workflows/refresh_fundamentals.yml`):** Scheduled monthly (`0 15 1 * *`, 1st of every month at 8:30 PM IST) with manual `workflow_dispatch` (`force`, `max_age_days` inputs), committing updated `data/stocks.db` via `secrets.PAT_TOKEN`.
- **Unit Tests (`tests/test_fundamentals_cache.py`, `tests/test_recommendation_engine.py`):** Added tests for idempotent column creation, TTL skip/refresh, zero-Yahoo cache hits in `generate_ema_signals()`, `optimize_db.py` column preservation, and matured-signal skipping + incremental extreme updates in `generate_signal_returns()`.

### Changed / Performance
- **Fast EMA Signal Generation (`src/ema_signal.py`, `notebooks/Stock_signals_execution_daily.ipynb`):** ~9–10 min → **~2–5 sec** by reading cached fundamentals from `STOCK_DETAILS` (fetching only uncached symbols), computing live `currentPrice` / `upFrom52wlow` / `PricetoCash` / `PBXPE` from `stock_df`, pre-filtering to crossover tickers before CMO/AD, removing the dead merge loop, and fixing the all-`NaN` `Date_1`/`Date_2` comparison bug.
- **Fast Signal Returns (`src/signal_returns.py`):** ~7+ min → **~15–25 sec** by vectorizing `Updated_Signal_Price` fallback and `ret_sinceSignal_perc`, skipping already-matured pre-420d signals in `generate_signal_returns()`, and incrementally updating `ret_sinceSignal_max`/`dd` and split adjustments for preserved rows.
- **Stock List Reload Protection (`src/modules/get_indian_stocks.py`):** Updated `preserve_cols` to carry all 10 new fundamental columns across future NSE/BSE reloads.

## [1.4.9] - 2026-12-22

### Fixed
- **`yfinance == 1.3.0` Price Fetching & Stale-Bar Recovery (`src/get_stocks_data.py`):** Switched `fetch_stock_data()` to rate-limit-safe batching (`batch_size=100`, `threads=8`, `timeout=20`, `pause_sec=1.5`), omitted the exclusive `end` cutoff so Yahoo Finance returns up to the latest trading day, added a retry pass for both missing and stale tickers (`batch_size<=40`, `threads=4`), stripped phantom `Close=NaN` / `<= 0` rows from `actions=True` (`_stack_yf_download`), and added a date-monotonicity guard in `update_current_stock_prices()`.
- **`NaN` Close Hardening & Healing (`src/signal_returns.py`, `src/accumulation_signal.py`):** Filtered out null/non-positive `Close` rows before signal return merges and accumulation detection, selected the last valid non-null `Price` row in `compute_returns()`, and updated `_upsert_signal_returns()` to heal null/stale `current_price` values from `STOCK_PRICES` (restoring 2,410 live stocks and clearing 7,282 `NULL` `SIGNAL_RETURNS.current_price` rows).

### Added
- **Notebook Web JSON Export Cell (`notebooks/Stock_signals_execution_daily.ipynb`):** Added a final cell calling `export_web_data.export_web_data(db_path=Path(db_path))` so manual notebook runs automatically refresh `docs/data/web_core.json` and `docs/data/web_signals.json`.
- **Unit Tests (`tests/test_delivery_and_export.py`, `tests/test_accumulation_signal.py`, `tests/test_recommendation_engine.py`):** Added tests covering phantom `NaN` close stripping, batched fetching with missing/stale retry and omitted `end`, monotonic `STOCK_PRICES` updates, `SIGNAL_RETURNS` healing, and trailing `NaN` handling in `detect_gradual_accumulation()`.

### Data
- **Refreshed Local Database & Web Exports (`data/stocks.db`, `docs/data/web_core.json`, `docs/data/web_signals.json`):** Updated from the verified `2026-12-22` run (2,410 stocks on `2026-12-22`, `PRIVISCL` = `4132.6`, `0` `NULL` `SIGNAL_RETURNS.current_price` rows).

## [1.4.8] - 2026-12-21

### Added
- **Clickable Sectors in `📡 Mood & Pulse` (`docs/recommendations.js`, `docs/style.css`):** Made all `Lean Into`, `Neutral`, and `Avoid / Caution` sector chips clickable to filter **Picks** by `PULSE_INDEX`, with a clearable `Filter: <Sector> ✕` pill in the collapsed header.
- **Portfolio Guardrails Strip (`docs/portfolio.js`):** Added live `Holdings (X / 18)`, `Core Winners >5% (Y / 4)`, `Buy Cap (8%)`, and `Top Sector (≤30%)` tracking inside `📊 Portfolio Insights & Actions`.
- **Holistic Backtest Suite (`src/backtest_sizing_exit_tuning.py`, `src/backtest_holistic_system.py`):** Leak-free 2022–2026 sweeps covering dynamic sizing, core winner concentration, entry stretch gates, Market Mood throttles, Early Warning trim, sector caps, drift trims, and year-by-year comparison vs Nifty 500.

### Changed
- **Holistic `Max 18 + +8%` Engine & Portfolio Rules (`src/recommendation_engine.py`, `docs/portfolio.js`, `docs/recommendations.js`, `docs/index.html`):**
  - **Engine:** Relaxed `is_stretched` gate from `>6%` → `>8%` above 20 EMA (`Mom2 > 20%` → `> 25%`), widened `Entry_Zone_High` and `Archetype_Match` band to `+8%`, and tightened `6M` SL from `-15%` (`12–18%`) → `-12%` (`10–14%`).
  - **Dynamic Equity-% Sizing:** Replaced hardcoded `₹50K / ₹75K / ₹1L / ₹2.1L` sizing with capital-scaling `%` rules (`3%` base pilot, `5%` high-conviction pilot, `+2.5%` staged pyramids, `8%` hard buy cap, max `4` Core Winners `>5%`, max `18` holdings, `≤30%` sector cap).
  - **Risk & Exit Rules:** Removed the noisy `Early Warning -6%` 50% trim, tightened soft winner drift trim to `>12% → 10%`, and tuned Market Mood cash bands to `95% / 80% / 60%`.
  - **Risk Calculator & Glossary:** Updated drawer Risk Calculator to compute dynamic `%` / `₹` qty with `8%` cap and `-14%` survival cushion, and updated the in-app Glossary.
- **UI Polish (`docs/index.html`, `docs/sw.js`):** Unified desktop/mobile tab names (`Picks`, `Signals`, `Portfolio`), shortened Portfolio timeframe buttons (`All`, `CY`, `PY`), changed `Pyramid / Add` → `Pyramid`, and bumped cache versions (`style.css?v=33`, `portfolio.js?v=28`, `recommendations.js?v=56`, `sw.js` → `stock-signals-ui-v35`).

## [1.4.7] - 2026-12-20

### Added
- **Bounded Sector Pulse Score Nudge (`src/recommendation_engine.py`, `src/run_backtest_benchmark.py`, `tests/test_recommendation_engine.py`):** Promoted the backtest-proven `sec-weight-asym` adjustment into `live_struct_adj` (`+4` for `Lean In`, `+6` for `Lean In` with `0% <= 3M RS <= +5%`, `0` for `Neutral`/unmapped, `-6` for `Avoid`) reading `STOCK_DETAILS.PULSE_INDEX` and `MARKET_PULSE`, with concise `Sector:` notes in `Rationale` and the 25 ML `FEATURE_COLS` kept untouched. Backtested across 2022–2026 via `--test-sector-weights` (4Y MTM `+24.6% → +32.1%`, MaxDD `-4.7% → -4.5%`; 2Y choppy MTM `+7.7% → +10.6%`, PF `1.41 → 2.06`). Added unit test `test_sector_pulse_nudge_and_feature_cols_unchanged`.
- **All Signals `Sector` Column (`docs/script.js`):** Added `Sector` right after `Company Name` (enriched in memory from cached `web_core.json` `sectors` map — zero DB or `web_signals.json` bloat), included in the Overview preset, global search, and mobile cards.

### Changed
- **My Portfolio Default Sort (`docs/portfolio.js`):** Defaulted My Portfolio to sort by `Buy Date` descending (`NEWEST` + Tabulator `initialSort: [{ column: "BuyDate", dir: "desc" }]`) across Table and Cards views so newest holdings always appear on top.
- **Refreshed Live Data & Cache Busting (`data/stocks.db`, `docs/data/web_core.json`, `docs/index.html`, `docs/sw.js`):** Regenerated `SIGNAL_RECOMMENDATIONS` (1,682 recs, 12 `STRONG BUY`, 218 `BUY`; `web_core.json` `367.6 KB` gzip) and bumped static asset cache versions (`portfolio.js?v=27`, `script.js?v=12`, `sw.js` → `stock-signals-ui-v32`).

## [1.4.6] - 2026-12-20

### Added
- **Stock-to-Sector Mapping on `STOCK_DETAILS` (`src/backfill_stock_sectors.py`, `src/modules/get_indian_stocks.py`, `src/optimize_db.py`, `src/export_web_data.py`, `docs/db.js`, `docs/recommendations.js`, `docs/style.css`):** Added `SECTOR`, `INDUSTRY`, and `PULSE_INDEX` directly on `STOCK_DETAILS` (zero new tables; **+0.17 MB** total DB growth, **99.8%** `STOCK_PRICES` & **99.6%** `SIGNAL_RECOMMENDATIONS` coverage via official NSE constituent CSVs + Yahoo `quoteSummary` crumb backfill). Preserved automatically across `get_indian_stocks.py` refreshes and `optimize_db.py` deduplication, exported compactly in `docs/data/web_core.json` (**364.9 KB gzipped**), and displayed as a succinct 1-line subtitle under the company name in the **Stock Detail Drawer** (e.g., `IT · Nifty IT (Lean In)`).
- **Compact 1-Row Mobile Portfolio View (`docs/portfolio.js`, `docs/index.html`, `docs/recommendations.js`, `docs/style.css`):** Fitted all 5 Portfolio KPI cards into 1 crisp horizontal row on mobile (`≤ 767px`) using Indian compact notation (**2 decimals for `Cr`**, **1 decimal for `L`**, **whole `K`**), full `Unrealized` / `Dividends` headings and `Active` / `Sold` counts (Desktop keeps exact `₹` values), single-row horizontal-scrolling `Timeframe` & `Action` pills, and a 1-tap `⚙️ Manage` toggle for Capital/CSV controls.
- **Sector RS Backtest Mode & Unit Tests (`src/run_backtest_benchmark.py`, `tests/test_delivery_and_export.py`):** Added `--test-sector` leak-free 4-year walk-forward OOS & MTM benchmark mode (ML scoring weights kept untouched) and unit test `test_sectors_export_and_optimize_preserves_columns`.

### Changed
- **Repo Hygiene & Cache Busting (`.gitignore`, `docs/index.html`, `docs/sw.js`):** Added `AGENTS.md` to `.gitignore` and bumped static asset cache versions (`style.css?v=32`, `db.js?v=5`, `portfolio.js?v=26`, `recommendations.js?v=54`, `sw.js` → `stock-signals-ui-v31`).

## [1.4.5] - 2026-12-20

### Added
- **Portfolio XIRR & Benchmark Comparison (`vs. Nifty 500` & `vs. Nifty 50`):** Added exact hybrid Newton-Raphson/bisection `computeXIRR` (with `<15d` guard) and lot-matched Public Market Equivalent (PME) `computeBenchmarkComparison` across all timeframes in `docs/portfolio.js`, powered by 1,473 trading days of forward-filled `benchmarkSeries` (`2021–2026`) in `docs/data/web_core.json` (exported by `src/export_web_data.py` with SQLite fallback in `docs/db.js`).
- **Rolling NSE Delivery % EMAs (`5d / 20d / 50d`) Tie-Breaker:** Added zero-bloat rolling delivery EMA tracking and idempotent daily incremental updates in `src/get_stocks_data.py`, one-time archive bootstrapper `src/backfill_delivery_ema.py`, signal-day delivery stamping in `src/signal_returns.py`, and a concise tie-breaker display (`Strong ↑`, `Strong`, `Rising ↑`, `Steady`, `Fading ↓`, `Dist?`, `Low Churn`) in the Stock Detail Drawer (`docs/recommendations.js`). ML scoring weights remain untouched after 2022–2026 walk-forward backtesting via `src/backtest_delivery_experiment.py` and `src/run_backtest_benchmark.py --test-delivery`.
- **Total Invested in Stock Detail Drawer (`docs/recommendations.js`, `docs/style.css`):** Upgraded the Portfolio Position section to a clean 2×2 `.drawer-pos-metrics` grid showing `Qty @ Avg`, `Invested` (with current `Value`), `Now`, and `Unreal P&L`.
- **Zero-Loss SQLite Optimizer (`src/optimize_db.py`, `src/signal_returns.py`):** Shrunk `data/stocks.db` from **30.90 MB → 21.77 MB (-29.5%)** by dropping 42 strictly derivable/duplicate fixed-horizon columns from `SIGNAL_RETURNS` (20,548 rows preserved; spot-checked max derivable diff `0.0047%`) and deduplicating `STOCK_DETAILS` per `(ISIN_NUMBER, SYMBOL, EXCHANGE)` (`14,385 → 5,610` rows) with `PRAGMA integrity_check: ok`.
- **Unit Tests (`tests/test_delivery_and_export.py`):** Added tests covering NSE MTO parsing, idempotent delivery EMAs, clean `SIGNAL_RETURNS` schema, and `benchmarkSeries` web export.

### Changed
- **Compact & Consistent Top Layouts (`docs/index.html`, `docs/portfolio.js`, `docs/recommendations.js`, `docs/style.css`):**
  - **My Portfolio:** Moved the 5 KPI cards to the very top (folding `🔒 Private · active · sold` counts into KPI subtitles), combined `Action Needed Today`, `Performance vs. Benchmark`, `Expected Portfolio Outlook`, and `Sold-Off Performance` into one collapsed-by-default `📊 Portfolio Insights & Actions` panel, merged `Timeframe` + `Capital ₹` + `Upload CSV / Backup / Restore / + Add / Clear` into one compact toolbar row, and removed the redundant `Sort` dropdown.
  - **Recommendations:** Combined `Market Mood` and `Market Pulse` into one collapsed-by-default `📡 Mood & Pulse` bar with full details on expand.
- **Docs & Repo Hygiene:** Refreshed `README.md` for v1.4.x, updated stale `2W`/`2024+` docstrings in `src/recommendation_engine.py` and `src/accumulation_signal.py`, added `docs/*PLAN*.md` and `docs/FUTURE_REQUIREMENTS.md` to `.gitignore` (untracked via `git rm --cached`, local copies preserved), and bumped cache versions (`style.css?v=30`, `db.js?v=4`, `queries.js?v=11`, `portfolio.js?v=23`, `recommendations.js?v=52`, `sw.js` → `stock-signals-ui-v27`).

## [1.4.4] - 2026-12-19

### Fixed
- **Mobile TradingView Chart Loading (`docs/recommendations.js`):** Removed the mobile `range: "6M"` override that caused TradingView to request intraday bars and show `"Only D, W, M intervals are available for this symbol"`.
- **Mobile Chart Sizing & Indicator Order (`docs/recommendations.js`, `docs/style.css`):** Forced 100% width/height on TradingView widget containers and iframes, deferred initial drawer chart mounting until after the drawer opens so mobile charts fill their full frame, and reordered `studies` so RSI renders in the middle pane with A/D Line below it.
- **Expanded Chart Mobile Back Button (`docs/recommendations.js`):** Added dedicated browser history state (`chartModalHistoryPushed`) for `#chartExpandModal` so pressing Back closes only the fullscreen chart instead of closing the entire stock drawer.
- **Cache Busting (`docs/index.html`, `docs/sw.js`):** Bumped asset query versions (`style.css?v=26`, `recommendations.js?v=48`) and service worker cache (`stock-signals-ui-v20`).

## [1.4.3] - 2026-12-19

### Added
- **Interactive TradingView Chart in Stock Drawer (`docs/recommendations.js`, `docs/index.html`, `docs/style.css`):** Added a collapsible `Chart (BSE)` section right after Recommendation with `BSE | NSE` toggle, `⤢` fullscreen expand modal, Candlesticks + Volume + EMA + RSI + A/D Line, and mobile-optimized compact & fullscreen layouts — adding zero bytes to `data/stocks.db`.
- **Collapsible Grouped Past Transactions (`docs/portfolio.js`, `docs/recommendations.js`):** Added `getGroupedTransactions()` grouping browser-local trades by `(Date, Buy/Sell)` with summed quantity and weighted average price inside the Stock Detail Drawer's Portfolio Position section.
- **Portfolio Timeframe Analysis (`docs/portfolio.js`, `docs/index.html`):** Added `All Time | Current FY | Prev FY | 1Y | YTD | 6M | 3M | 1M` timeframe pills powered by lot-level FIFO accounting so top KPI cards, Sold-Off Performance Forensics, and Tables/Cards dynamically update for any chosen period.
- **Buy Date Column & Portfolio Sort (`docs/portfolio.js`, `docs/index.html`, `docs/style.css`):** Added a sortable `Buy Date` column/label and a `Sort` dropdown (`Default`, `Latest Bought`, `Oldest Bought`, `P&L %`, `P&L ₹`) across both Table and Cards views.
- **Future Requirements Tracker (`docs/FUTURE_REQUIREMENTS.md`):** Documented planned rolling NSE delivery history options and backtest gate criteria.

### Changed
- **Cleaner Navigation & Toolbars (`docs/index.html`, `docs/portfolio.js`, `docs/recommendations.js`, `docs/script.js`):** Moved **How Score, Entry/Exit Rules & Walk-Forward Audit** into a dedicated `📘 Rules & Audit` tab inside the Info modal, removed the redundant Capital Deployment bar from My Portfolio, and removed the duplicate inline search bar and Signal pill group from the All Signals toolbar.

## [1.4.2] - 2026-12-18

### Added
- **Browser-Local Portfolio-Aware Stock Drawer (`docs/recommendations.js`):** When you hold a stock in your browser's local portfolio, the Stock Detail Drawer's one-line Recommendation guidance and Risk Calculator automatically adapt to show your `Pyramid / Add`, `Hold`, `Reduce`, or `Exit` context instead of generic "pilot entry" text (100% browser-local; no personal holdings are ever published).

### Changed
- **Smarter Option C Pyramiding (`docs/portfolio.js`, `docs/index.html`):** Upgraded My Portfolio pyramiding to a 2-pyramid maximum (3 buys total): Pilot (`₹50K`) → Pyramid #1 (`+₹50K–₹1L`) at `+6%` → Pyramid #2 (`+₹50K–₹1L`) at `+14%`, or earlier at `≥ +2%` when a fresh `BUY` / `STRONG BUY` signal fires within `+6%` of 20 EMA (tightened stretch cap to `≤ +8%` vs 20 EMA; updated Glossary).

### Fixed
- **Past Signals & All Signals `Now %` Scaling (`src/signal_returns.py`, `docs/recommendations.js`, `docs/data/web_signals.json`):** Fixed a decimal-vs-percent scaling bug in `_upsert_signal_returns()` where refreshed/stub rows stored `0.61` instead of `60.87`, repaired existing `SIGNAL_RETURNS` rows in `data/stocks.db`, re-exported `web_signals.json`, and added regression test `test_upsert_signal_returns_percent_scale`.

## [1.4.1] - 2026-12-18

### Added
- **Big-Winner Structural Archetype & Live Health Diagnostics (`src/get_stocks_data.py`, `src/backfill_archetype_features.py`, `src/recommendation_engine.py`):** Scores stocks using Stage-2 EMA alignment (`Close > 20 > 50 > 200 EMA` & rising 200 EMA), proximity to 52-week high, Volatility Contraction Ratio (`VCR 10/50`), Wilder RSI (21/50), A/D line trend, 60-day Money Flow (`CMF 60`), Up/Down volume ratio, price efficiency, and optional NSE MTO Delivery %, and flags setups matching all 4 big-winner criteria with a `🎯 Big-Winner Archetype` badge.
- **One-Line Action Guidance & Enriched Stock Drawer (`docs/recommendations.js`, `docs/style.css`):** Added plain-English one-line guidance under every status badge, a 2×3 Live Technical Health grid + 4-check Archetype breakdown, `Exp Net` + Best Fit highlight in the 1M/3M/6M table, and a staged Pilot → Pyramid (+8%) → Book 40% & Trail plan in the Risk Calculator.
- **Comprehensive In-App Glossary (`docs/index.html`):** Expanded the Glossary modal to explain all recommendation actions, live statuses, badges, technical indicators, Market Mood/Pulse, and Portfolio rules.
- **Untracked Backtest Benchmark History (`src/run_backtest_benchmark.py`, `.gitignore`):** Added a read-only benchmark script that logs OOS and MTM portfolio comparisons into `tests/backtests/` (ignored by git).

### Changed
- **Smooth Freshness & Low-Weight Same-Stock History (`src/recommendation_engine.py`):** Replaced the hard 30-day freshness cutoff with smooth `1M / 2M / 3M / 6M` age weighting, capped same-stock history (`prior_sym_edge`) to a very low weight, and added a live drawdown penalty for falling stocks.
- **Strict Live Entry & Trend Gates (`src/recommendation_engine.py`):** Added `BROKEN TREND` (`SELL` when below live 50/200 EMA with negative return), `BELOW ENTRY — WEAK` (`HOLD` when below `Entry_Zone_Low`), and `WEAK RS — LAGGARD` (`HOLD` when >35% off 52-week high).
- **Test Folder Cleanup (`tests/`):** Moved `test/US stocks test.ipynb` into `tests/` and removed the empty `test/` folder.

### Fixed
- **TradingView-Compatible Wilder's RSI (`src/accumulation_signal.py`):** Switched `calculate_rsi()` from SMA to Wilder's RMA smoothing and fixed the all-up (`loss == 0`) edge case to return `100.0` instead of `50.0`.
- **Stale / Falling Stock Recommendations (`src/recommendation_engine.py`):** Prevented stocks trading below Entry Zone or in broken downtrends (such as `PARIN`) from receiving `BUY` or `STRONG BUY` ratings.

## [1.4.0] - 2026-12-18

### Added
- **Market Pulse (`src/market_pulse.py`, `docs/index.html`, `docs/recommendations.js`):** Tracks Nifty 50, Nifty 500, Midcap 100, Smallcap 100, and 12 NSE sectors in a dedicated `MARKET_INDEX_HISTORY` table (one-time backfill + 7-day incremental daily updates with NSE API fallback) so you can see which sectors to lean into and which to avoid.
- **Expected Portfolio Outlook — 1M / 3M / 6M Forecast (`docs/portfolio.js`):** Estimates your active portfolio's expected return and Bear/Base/Bull range over the next 1, 3, and 6 months based on signal-backed holdings and Market Pulse posture.
- **Staged Pyramiding & Climax Reversal Alerts (`docs/portfolio.js`, `src/recommendation_engine.py`):** Keeps starter risk at ₹50K (0.1% max loss) and tells you when, how much (₹50K–₹1L), and at what price to add to winning stocks with a 15% trailing stop (`Trail15`), plus climax reversal warnings on heavy-volume intraday reversals.

### Changed
- **6-Month Horizon Replaces 2-Week Everywhere (`src/recommendation_engine.py`, `src/export_web_data.py`, `docs/`):** Replaced the noisy 2W timeframe with 6M across the engine, database, web exports, and UI in strict `1M / 3M / 6M` order.
- **Smarter Entry Timing & Signal Ordering (`src/recommendation_engine.py`):** Flags stocks stretched more than 6% above their 20 EMA as `Stretched — Wait Base`, checks live risk-to-reward from current price, boosts strong signal sequences (`Early → Steady`, `Early ↔ Golden`), and penalizes repeated whipsaws.
- **One Recommendation Per Stock (`src/recommendation_engine.py`):** Deduplicated recommendations strictly per symbol so each stock shows one clear verdict based on its latest signal and latest price (shrinking `web_core.json` to ~303 KB gzipped).

## [1.3.14] - 2026-12-16

### Added
- **Static JSON Web Exporter (`src/export_web_data.py`, `.github/workflows/run_notebook.yml`, `docs/data/web_core.json`, `docs/data/web_signals.json`):** Exports compact columnar JSON for GitHub Pages (~452 KB gzipped core payload + ~311 KB gzipped 2025+ All Signals), replacing the 28.3 MB `stocks.db` mobile download while keeping all 2022–2026 history in `data/stocks.db` for ML training.
- **My Portfolio View Toggle (`docs/index.html`, `docs/portfolio.js`, `docs/recommendations.js`):** Added `Auto` / `Table` / `Cards` view switcher on **My Portfolio** so all 3 tabs support Table and Cards views.

### Changed
- **JSON-First & Lazy-Loading Frontend (`docs/db.js`, `docs/recommendations.js`, `docs/script.js`, `docs/index.html`, `docs/sw.js`):** Boot Picks & Portfolio from `web_core.json` without loading `sql.js` WASM on startup; lazy-load `2025+` signals from `web_signals.json` on demand when opening **All Signals** or a stock drawer (with automatic SQLite fallback).
- **Drawer & Portfolio Copy (`docs/portfolio.js`, `docs/recommendations.js`):** Renamed `Active vs. Sold-Off Forensics` heading to **`Sold-Off Performance`** and removed duplicate recommendation summary commentary from the Stock Detail Drawer.

### Fixed
- **Mobile Risk Calculator Overflow (`docs/style.css`):** Fixed `Max Loss / Trade (₹)` input overflowing the drawer on mobile screens.
- **Mobile Drawer Scroll Lock & Back Button (`docs/style.css`, `docs/recommendations.js`):** Fixed background scroll bleed while scrolling inside the stock drawer and wired the browser Back button (`history.pushState` / `popstate`) and `Escape` key to close the open drawer cleanly.

## [1.3.13] - 2026-12-15

### Added
- **2022+ Historical Signal Backfill (`src/backfill_historical_signals.py`, `notebooks/Backfill_historical_signals_2022.ipynb`, `src/accumulation_signal.py`):** Added resumable 2021+ OHLCV downloader and vectorized historical Accumulation/EMA scanner, populating 20,437 `SIGNAL_RETURNS` rows and 2,620 `STOCK_PRICES` symbols without removing existing signals.
- **Disclaimer & Glossary Modal (`docs/index.html`, `docs/style.css`, `docs/recommendations.js`):** Added a tabbed `ℹ️ Disclaimer & Glossary` modal (Disclaimer & Privacy first, Glossary second covering Portfolio Actions, Statuses including `Stalling / Over-Invested` & `d to LTCG`, and Signals/Metrics including Risk-to-Reward `R:R`).

### Changed
- **Signal Retention & Split Safety (`src/signal_returns.py`, `src/get_stocks_data.py`, `docs/queries.js`):** Replaced destructive `SIGNAL_RETURNS` table replacement with non-destructive upsert/merge, enabled `actions=True` split tracking, locked matured horizons, and fixed `QUERY_SIGNAL_ACCUMULATION` `LEFT JOIN` so renamed/delisted/BSE signals never vanish.
- **2022+ Model Training & Daily Window Optimization (`src/recommendation_engine.py`, `notebooks/Stock_signals_execution_daily.ipynb`):** Expanded self-learning walk-forward training to 2022+ matured outcomes while cutting ongoing daily OHLCV fetch window from 964 days to 420 days.
- **All Signals & Portfolio UI Polish (`docs/script.js`, `docs/portfolio.js`, `docs/recommendations.js`):** Preloaded last 12M signals on **All Signals** with on-demand full history, switched Portfolio Cash Allocator to **Invested (Cost)** basis, removed internal score from Drawer Recommendation heading, and added Signal Price with `DD MMM YYYY` dates in Past Signals.

## [1.3.12] - 2026-12-15

### Added
- **My Portfolio Execution Command Center (`docs/portfolio.js`, `docs/index.html`, `docs/style.css`):** 100% browser-local portfolio tracker with universal CSV upload + Column Mapper, true FIFO Active vs. Sold-Off accounting (same-day buy-before-sell ordering & deterministic partial-fill deduplication), ₹50,00,000 comma-formatted capital allocator, scope-aware KPIs (`Active Only` / `Sold-Off` / `All` including All-Time Invested, Realized, Unrealized & Dividends), collapsible Action Needed Today strip, CSV LTP fallback + honest `No LTP` state, and JSON Backup/Restore.
- **ISIN Auto-Resolver (`src/build_isin_map.py`, `docs/isin_map.json`, `docs/portfolio.js`):** 5,489-ISIN NSE/BSE + historical `STOCK_DETAILS` lookup with 9-character Indian equity prefix fallback for post-split ISINs, plus ValueResearch split/bonus/dividend/demerger parsing.
- **Stock 360° Right Drawer & PDF Report (`docs/recommendations.js`, `docs/portfolio.js`):** Holistic drawer across Recommendations, All Signals, and My Portfolio (`Recommendation` → `Portfolio Position` with total stock P&L → `Past Signals` → collapsible `Risk Calculator` with ₹50L capital & ₹5,000 max loss/trade survival cushion) and full-detail PDF Report.

### Changed
- **Price Retention (`src/get_stocks_data.py`):** Upsert/merge `STOCK_PRICES` across batches and include BSE stocks so rate-limited runs do not wipe out prior prices.

## [1.3.11] - 2026-12-14

### Changed
- **Mobile Layout Density (`docs/style.css`):** Fitted all 5 KPI cards into a single compact horizontal row (`repeat(5, 1fr)`), made the action filter bar (`All`, `🔥 Top 10`, `Strong Buy`, `Buy`, `Book Profit`, `Hold`, `Sell`) scroll cleanly in a single row on mobile, and hid the duplicate Market Mood banner on mobile (already shown in the header pill).
- **Consistent Title Case & Icons (`docs/index.html`, `docs/recommendations.js`, `docs/style.css`):** Standardized KPI labels, toolbar labels, card metrics, drawer headings, and action badges to clean Title Case, and replaced mobile bottom navigation emojis with 4 matching 20×20 inline SVG line icons.
- Set default **Max Risk %** in the Position Size & Risk Calculator to **`0.5%`**.

## [1.3.10] - 2026-12-13

### Changed
- Updated the **Zerodha** drawer button in `docs/recommendations.js` to launch the native Zerodha Kite Android app (`com.zerodha.kite3`) via `intent://` on Android mobile devices (with automatic fallback to the Kite Web chart and automatic clipboard copy of the symbol).

## [1.3.9] - 2026-12-13

### Added
- Added failsafe `refresh_kite_tokens()` in `src/recommendation_engine.py` to sync Zerodha's public NSE instrument tokens into `KITE_TOKENS` in `data/stocks.db`.
- Added 1-click **Zerodha** chart link (`kite.zerodha.com/chart/ext/tvc/NSE/<SYMBOL>/<TOKEN>`) in the Stock Detail Drawer alongside **Report**, **TradingView**, and **Screener.in**.

### Changed
- Arranged the Stock Detail Drawer action buttons into a clean 2×2 grid (`docs/style.css`) with official **Zerodha**, **TradingView**, and **Screener.in** brand logos (`docs/recommendations.js`).

## [1.3.8] - 2026-12-13

### Added
- **Daily Trailing-Stop Exit Simulator (`src/signal_returns.py`):** Added `simulate_daily_exits()` to walk day-by-day on post-signal `Close` prices and compute `sim_trail10_ret`, `sim_2stage_ret`, and `sim_ema20_ret` (net of 0.40% transaction costs), enabling `recommendation_engine.py` to train directly on true simulated P&L.
- **Adaptive Engine v4 Guards & Priority Ranking (`src/recommendation_engine.py`):**
  - Penny-stock exclusion (`Signal_Price < ₹10` or `Current_Price < ₹10`) and `₹25 Lakh/day` liquidity floor.
  - Negative 2-week money flow (`CMF_14 < 0`) penalty/disqualification from `STRONG BUY` and stronger `Accum_Score` + `AD_Consistency` weighting.
  - Top 5% `STRONG BUY` cap across actionable (`IN ENTRY ZONE`) setups alongside walk-forward auto-calibrated thresholds and strict `Priority_Rank` (`#1, #2, #3…`).
- **UI & Stock Detail Drawer Upgrades (`docs/`):**
  - Added **`🔥 Top 10 Picks`** filter, dedicated **`Rank`** column, and all 5 clickable KPI cards (`Strong Buy`, `Buy`, `Book Profit`, `Hold`, `Sell`).
  - Enhanced Stock Detail Drawer with compact `2W / 1M / 3M` comparison table, inline `Win Prob` and `Size Hint`, `₹1,000,000` default Position Size & Risk Calculator with **`+ Add to My Portfolio`**, and single-row **`📄 Report` | `📈 TradingView` | `📊 Screener`** footer (with 1-page printable PDF report).
- Added unit tests for penny-stock exclusion and `simulate_daily_exits()` in `tests/test_recommendation_engine.py`.

### Changed
- Replaced linear score clipping with a smooth asymptotic S-curve (capped at `98.0`) to eliminate `100.0` score clumping.
- Simplified `Position_Size_Hint` labels (`Full Size`, `Half Size`, `Wait Pullback`, `Book 40% + Trail`, `Trail Stop`, `Exit / Skip`).
- Unified header brand icon to use `docs/icon.svg` matching the browser tab favicon.

### Fixed
- Fixed `Best Fit` KPI & table projection in `docs/recommendations.js` to read the capped `Action` / `Trade_Status` columns directly.
- Switched all 3 Tabulator 5.5 tables (`#recTable`, `#table`, `#portfolioTable`) to `.on("rowClick", ...)` so clicking any row reliably opens the Stock Detail Drawer.

## [1.3.7] - 2026-12-13

### Changed
- Consolidated recommendation actions into 5 unified labels (`STRONG BUY`, `BUY`, `BOOK PROFIT`, `HOLD`, `SELL`) by merging `EXIT` and `AVOID` into `SELL` and renaming `BOOK PARTIAL` to `BOOK PROFIT` across `src/recommendation_engine.py`, `data/stocks.db`, `tests/test_recommendation_engine.py`, and `docs/`.
- Enabled the `View: Auto | Table | Cards` toggle on mobile for both **Recommendations** and **All Signals**, and renamed `Full 15-Col` to **`All Columns`**.
- Streamlined **All Signals** quick filters to **`All` | `Top Performers` | `In Profit (+5%+)` | `Low Drawdown (<5%)` | `Big Winners (+20%+)`** with hover tooltips.

### Fixed
- Delayed Tabulator initialization until `#signalsView` is visible and added `redraw(true)` on view/column switches (with automatic switch to `Table` when tapping `All Columns` on mobile).
- Unregistered the Service Worker on `localhost` / `127.0.0.1` so local edits appear immediately on refresh.

## [1.3.6] - 2026-12-13

### Added
- **Dark-Grey Fintech UI & Mobile/PWA Experience (`docs/`):**
  - Default charcoal-grey dark theme (`#111317` / `#1A1D24`) with Light/Dark theme toggle (`localStorage` persisted), sticky header, global symbol search, context-aware CSV export, and clean footer + SEBI Disclaimer modal.
  - Shared single SQLite DB loader (`docs/db.js`) with `IndexedDB` ETag caching, instant `localhost` loading, and dynamic `?branch=` selection.
  - PWA packaging (`docs/manifest.json`, `docs/icon.svg`, `docs/sw.js`) and fixed mobile bottom navigation bar (`Picks` | `Signals` | `Portfolio` | `Info`).
  - **Stock Detail Drawer (Desktop) / Bottom Sheet (Mobile):** Interactive Position Size & Risk Calculator, visual Stop-Loss to Target 1 price bar, 2024+ signal history, ★ Watchlist toggle, and TradingView / Screener.in links.
  - **Watchlist (`★`)** with instant golden fill and `★ Watchlist` scope filter, **clickable KPI filter cards** (`Strong Buys`, `Buys`, `In Entry Zone`, `Book Partial / Trail`), and **Quick Add Holding** manual form in `My Portfolio`.

### Changed
- Set **Recommendations** as the default landing tab (`Recommendations` → `All Signals` → `My Portfolio`).
- Simplified the Market Mood banner and header pill into plain-English labels (`Strong` / `Mixed` / `Weak` with % winners).
- Upgraded **All Signals** with instant live search, Signal Type & Date Range pills (`7D` / `30D` / `90D` / `1Y` / `All`), stackable Quick Filters, `Overview` vs `Full 15-Col` column presets, and responsive mobile cards.

### Fixed
- Fixed `Last Updated` query in `docs/db.js` to use `MAX(DATE(Date))` from `STOCK_PRICES` instead of SQLite's `current_date` keyword.
- Eliminated duplicate `stocks.db` downloads when switching between tabs.

## [1.3.5] - 2026-12-13

### Added
- **Self-Learning Multi-Horizon Recommendation Engine v3 (`src/recommendation_engine.py`):**
  - Per-horizon (`2W`, `1M`, `3M`) L2-regularized logistic regression models with 180-day exponential recency weighting trained on 2024+ matured `SIGNAL_RETURNS` outcomes.
  - 2-Stage Profit-Lock + Trailing Stop exit plan (`Entry_Zone_Low`/`High`, `Target1_Price`, `Stop_Loss_Price`, `Trail_Stop_Pct`, `RR_Ratio`, `Max_Hold_Days`, `Expected_Net_Return_Pct` net of 0.40% transaction costs) and live price-tracked `Trade_Status` / `Action` (`STRONG BUY`, `BUY`, `BOOK PARTIAL`, `HOLD`, `EXIT`, `AVOID`, `SELL`).
  - Zero-lookahead Signal Breadth Regime (`HOT` / `NEUTRAL` / `COLD`) and 12-month recommendation history window (`lookback_days=365`).
  - `SIGNAL_PERFORMANCE_SUMMARY` (2024+ empirical 2W/1M/3M/6M/1Y metrics) and `MODEL_PERFORMANCE_LOG` (out-of-sample walk-forward audit) tables in `data/stocks.db`.
- **3-Tab Web Dashboard (`docs/`):**
  - Overhauled **Recommendations** tab with Timeframe selector (`Best Fit` / `2W` / `1M` / `3M`), History filter (`30D` / `90D` / `6M` / `12M`), Portfolio filter, Signal Breadth Regime banner, and collapsible Score Guide + Walk-Forward Audit panel.
  - Dedicated **My Portfolio** tab (100% browser-local CSV upload in `localStorage`, zero preloaded personal data) with live P&L KPIs and Target 1 / Stop-Loss alerts.
  - Dynamic `?branch=<name>` and `localhost` DB resolution in `docs/script.js` and `docs/recommendations.js`.
- Added unit tests in `tests/test_recommendation_engine.py`.

### Changed
- Rounded all displayed prices and percentage values to whole numbers in `docs/recommendations.js` while preserving full decimal precision in `data/stocks.db`.
- Updated Cell 7 in `notebooks/Stock_signals_execution_daily.ipynb` to pass full `stock_df` to `update_current_stock_prices()`.

### Fixed
- Fixed SQL `NULL` win-rate bug in `compute_historical_signal_stats()` so immature signals are excluded rather than counted as losses.
- Added Empirical Bayes shrinkage (`k=20`) for `Early Accumulation` and `Steady Accumulation` toward parent `Accumulation`.
- Blacklisted post-signal overwritten columns (`upFrom52wlow`, `currentPrice`) and enforced strictly matured prior-signal lookups to eliminate lookahead leakage.
- Fixed `STOCK_PRICES` coverage in `src/get_stocks_data.py` to retain the latest available non-null `Close` per symbol, with fallback to `SIGNAL_RETURNS.current_price` and `Signal_Price`.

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
