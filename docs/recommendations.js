// recommendations.js — Default Picks View, Watchlist, Drawer + Risk Calc, Private Portfolio, Theme & PWA

const PORTFOLIO_STORAGE_KEY = "stock_signals_private_portfolio_v1";
const WATCHLIST_STORAGE_KEY = "stock_signals_watchlist_v1";
const THEME_STORAGE_KEY = "stock_signals_theme_v1";

let activeView = "recommendations";
let recTableInstance = null;
let recTableIsMobile = null;
let portfolioTableInstance = null;
let dbLoaded = false;

let cachedRecommendations = [];
let cachedPerfSummary = [];
let cachedModelAudit = [];
let cachedMarketPulse = [];
let cachedBenchmarkSeries = null;
let cachedLastUpdated = null;
let cachedPriceMap = {};
let cachedKiteMap = {};
let cachedSectors = {};
let cachedFundamentals = {};
let cachedGuardrails = {};

function getStockGuardrailBadgesHtml(symbol) {
  const sym = String(symbol || "").trim().toUpperCase();
  if (!sym) return "";
  const parts = [];
  const resInfo = window.getUpcomingResult ? window.getUpcomingResult(sym) : null;
  if (resInfo && resInfo.daysAway >= 0 && resInfo.daysAway <= 10) {
    const lbl = resInfo.daysAway === 0 ? "Res Today" : `Res ${resInfo.daysAway}d`;
    parts.push(`<span class="micro-pill pill-results" title="Financial Results Board Meeting: ${resInfo.date}">${lbl}</span>`);
  }
  const g = cachedGuardrails[sym];
  if (Array.isArray(g)) {
    const [surv, band] = g;
    if (surv) {
      parts.push(`<span class="micro-pill pill-surv" title="NSE Surveillance: ${surv}${band ? ` · Price Band ±${band}%` : ""}">${surv}</span>`);
    } else if (band != null && Number(band) <= 5) {
      parts.push(`<span class="micro-pill pill-band" title="NSE Circuit Price Band: ±${band}%">${band}%</span>`);
    }
  }
  return parts.length ? ` ${parts.join("")}` : "";
}
window.getStockGuardrailBadgesHtml = getStockGuardrailBadgesHtml;
let cachedTechnicals = {};
let drawerCurrentSymbol = null;
let drawerChartExchange = "BSE";
let drawerSavedScrollY = 0;
let drawerHistoryPushed = false;
let chartModalHistoryPushed = false;

const recState = {
  horizon: "BEST",    // BEST | 1M | 3M | 6M
  days: 30,           // 30 | 90 | 180 | 365
  pfilter: "ALL",     // ALL | WATCHLIST | HELD | NEW
  sector: "",         // active PULSE_INDEX filter (e.g. "Nifty IT")
  action: "ALL",      // ALL | STRONG BUY | BUY | BOOK PARTIAL | HOLD | EXIT | AVOID | SELL
  entryOnly: false,
  viewMode: "AUTO",   // AUTO | TABLE | CARDS
  search: ""
};

/* ==========================================================
   Integer Rounding Helpers (DB keeps decimals, UI rounds)
   ========================================================== */
function fmtInt(v) {
  if (v === null || v === undefined || v === "" || isNaN(Number(v))) return "-";
  return String(Math.round(Number(v)));
}

function fmtPct(v, signed = false) {
  if (v === null || v === undefined || v === "" || isNaN(Number(v))) return "-";
  const r = Math.round(Number(v));
  return `${signed && r >= 0 ? "+" : ""}${r}%`;
}

/* ==========================================================
   Theme, Modal, Navigation & Service Worker
   ========================================================== */
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem(THEME_STORAGE_KEY, theme);
  const metaTheme = document.getElementById("themeColorMeta");
  if (metaTheme) metaTheme.setAttribute("content", theme === "light" ? "#FFFFFF" : "#1A1D24");
  const btn = document.getElementById("themeToggleBtn");
  if (btn) {
    btn.innerHTML = theme === "light"
      ? `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>`
      : `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/><line x1="4.22" y1="19.78" x2="5.64" y2="18.36"/><line x1="18.36" y1="5.64" x2="19.78" y2="4.22"/></svg>`;
  }
  if (drawerCurrentSymbol) {
    const drawerOpen = document.getElementById("stockDrawer")?.classList.contains("open");
    const chartDetails = document.getElementById("drawerChartDetails");
    if (drawerOpen && chartDetails && chartDetails.open) {
      mountTradingViewChart("drawerTvChartMount", drawerCurrentSymbol, drawerChartExchange, false);
    }
    const expModal = document.getElementById("chartExpandModal");
    if (expModal && expModal.classList.contains("open")) {
      mountTradingViewChart("expandedTvChartMount", drawerCurrentSymbol, drawerChartExchange, true);
    }
  }
}

function mountTradingViewChart(containerId, symbol, exchange = "BSE", isExpanded = false) {
  const container = document.getElementById(containerId);
  if (!container || !symbol) return;
  const theme = document.documentElement.getAttribute("data-theme") === "light" ? "light" : "dark";
  const cleanEx = exchange === "NSE" ? "NSE" : "BSE";
  const fullSym = `${cleanEx}:${symbol}`;
  container.innerHTML = "";

  const wrap = document.createElement("div");
  wrap.className = "tradingview-widget-container";
  wrap.style.height = "100%";
  wrap.style.width = "100%";

  const widgetDiv = document.createElement("div");
  widgetDiv.className = "tradingview-widget-container__widget";
  widgetDiv.style.height = "100%";
  widgetDiv.style.width = "100%";
  wrap.appendChild(widgetDiv);

  const isMobile = window.innerWidth < 768;
  const compactMobile = isMobile && !isExpanded;

  const script = document.createElement("script");
  script.type = "text/javascript";
  script.src = "https://s3.tradingview.com/external-embedding/embed-widget-advanced-chart.js";
  script.async = true;
  const cfg = {
    autosize: true,
    width: "100%",
    height: "100%",
    symbol: fullSym,
    interval: "D",
    timezone: "Asia/Kolkata",
    theme,
    style: "1",
    locale: "en",
    hide_top_toolbar: compactMobile,
    hide_side_toolbar: isMobile ? true : !isExpanded,
    withdateranges: !compactMobile,
    hide_legend: compactMobile,
    allow_symbol_change: !compactMobile,
    save_image: false,
    hide_volume: false,
    studies: ["STD;EMA", "STD;Accumulation_Distribution", "STD;RSI"],
    support_host: "https://www.tradingview.com"
  };
  script.textContent = JSON.stringify(cfg);
  wrap.appendChild(script);
  container.appendChild(wrap);
}

function switchDrawerChartExchange(ex, ev) {
  if (ev) { ev.stopPropagation(); ev.preventDefault(); }
  drawerChartExchange = ex === "NSE" ? "NSE" : "BSE";
  document.querySelectorAll(".chart-ex-btn").forEach(btn => {
    btn.classList.toggle("active", btn.getAttribute("data-ex") === drawerChartExchange);
  });
  const titleEl = document.getElementById("drawerChartExLabel");
  if (titleEl) titleEl.textContent = drawerChartExchange;
  const expTitleEl = document.getElementById("expandChartExLabel");
  if (expTitleEl) expTitleEl.textContent = drawerChartExchange;
  if (drawerCurrentSymbol) {
    const details = document.getElementById("drawerChartDetails");
    if (details && details.open) {
      mountTradingViewChart("drawerTvChartMount", drawerCurrentSymbol, drawerChartExchange, false);
    }
    const expModal = document.getElementById("chartExpandModal");
    if (expModal && expModal.classList.contains("open")) {
      mountTradingViewChart("expandedTvChartMount", drawerCurrentSymbol, drawerChartExchange, true);
    }
  }
}

function openChartExpandModal(symbol, ev) {
  if (ev) { ev.stopPropagation(); ev.preventDefault(); }
  const sym = symbol || drawerCurrentSymbol;
  if (!sym) return;
  drawerCurrentSymbol = sym;
  const modal = document.getElementById("chartExpandModal");
  const wasOpen = modal?.classList.contains("open");
  const symEl = document.getElementById("expandChartSymbol");
  const exEl = document.getElementById("expandChartExLabel");
  if (symEl) symEl.textContent = sym;
  if (exEl) exEl.textContent = drawerChartExchange;
  if (modal) modal.classList.add("open");
  if (!wasOpen && !chartModalHistoryPushed && window.history && window.history.pushState) {
    window.history.pushState({ chartModalOpen: true, symbol: sym }, "");
    chartModalHistoryPushed = true;
  }
  mountTradingViewChart("expandedTvChartMount", sym, drawerChartExchange, true);
}

function closeChartExpandModal(fromPopState = false) {
  const modal = document.getElementById("chartExpandModal");
  const wasOpen = modal?.classList.contains("open");
  if (modal) modal.classList.remove("open");
  const mount = document.getElementById("expandedTvChartMount");
  if (mount) mount.innerHTML = "";
  if (fromPopState) {
    chartModalHistoryPushed = false;
  } else if (wasOpen && chartModalHistoryPushed) {
    chartModalHistoryPushed = false;
    window.history.back();
  }
}

window.switchDrawerChartExchange = switchDrawerChartExchange;
window.openChartExpandModal = openChartExpandModal;
window.closeChartExpandModal = closeChartExpandModal;

function _escHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function _sanitizeSymbol(val) {
  return String(val || "").trim().toUpperCase().replace(/[^A-Z0-9&.-]/g, "").slice(0, 24);
}

function _safeHttpUrl(val) {
  const s = String(val || "").trim();
  return /^https?:\/\//i.test(s) ? s : "";
}

function switchInfoTab(tab = "howto") {
  const hTab = document.getElementById("infoHowtoTab");
  const dTab = document.getElementById("infoDisclaimerTab");
  const gTab = document.getElementById("infoGlossaryTab");
  const aTab = document.getElementById("infoAuditTab");
  const hBtn = document.getElementById("infoTabHowtoBtn");
  const dBtn = document.getElementById("infoTabDisclaimerBtn");
  const gBtn = document.getElementById("infoTabGlossaryBtn");
  const aBtn = document.getElementById("infoTabAuditBtn");
  const active = tab === "glossary" ? "glossary" : (tab === "audit" ? "audit" : (tab === "disclaimer" ? "disclaimer" : "howto"));
  if (hTab) hTab.style.display = active === "howto" ? "block" : "none";
  if (dTab) dTab.style.display = active === "disclaimer" ? "block" : "none";
  if (gTab) gTab.style.display = active === "glossary" ? "block" : "none";
  if (aTab) aTab.style.display = active === "audit" ? "block" : "none";
  if (hBtn) hBtn.classList.toggle("active", active === "howto");
  if (dBtn) dBtn.classList.toggle("active", active === "disclaimer");
  if (gBtn) gBtn.classList.toggle("active", active === "glossary");
  if (aBtn) aBtn.classList.toggle("active", active === "audit");
}

function openDisclaimerModal(tab = "howto") {
  switchInfoTab(typeof tab === "string" ? tab : "howto");
  document.getElementById("disclaimerModal")?.classList.add("open");
}

function closeDisclaimerModal() {
  document.getElementById("disclaimerModal")?.classList.remove("open");
}

function _fmtBackupTime(iso) {
  if (!iso) return "";
  const dt = new Date(iso);
  if (isNaN(dt.getTime())) return "";
  const d = dt.toLocaleDateString("en-IN", { day: "numeric", month: "short", timeZone: "Asia/Kolkata" });
  const t = dt.toLocaleTimeString("en-IN", { hour: "numeric", minute: "2-digit", hour12: true, timeZone: "Asia/Kolkata" }).toUpperCase();
  return `${d}, ${t}`;
}

function _fmtBackupSummary(s) {
  if (!s) return "0 items";
  const parts = [];
  if (s.trades) parts.push(`${s.trades} trade${s.trades > 1 ? "s" : ""}`);
  if (s.dividends) parts.push(`${s.dividends} div${s.dividends > 1 ? "s" : ""}`);
  if (s.watchlist) parts.push(`${s.watchlist} watchlist`);
  if (s.notes) parts.push(`${s.notes} note${s.notes > 1 ? "s" : ""}`);
  if (s.alerts) parts.push(`${s.alerts} alert${s.alerts > 1 ? "s" : ""}`);
  return parts.length ? parts.join(" · ") : "No saved data yet";
}

function _refreshAllViewsAfterRestore(restoredData) {
  const savedTheme = (restoredData && restoredData.appPrefs && restoredData.appPrefs.theme)
    || localStorage.getItem(THEME_STORAGE_KEY);
  if (savedTheme === "light" || savedTheme === "dark") {
    applyTheme(savedTheme);
  }
  if (dbLoaded) renderRecommendations();
  if (window.refreshPortfolioTab) window.refreshPortfolioTab();
  if (window.refreshAllSignalsView) window.refreshAllSignalsView();
  if (window.refreshNewsView && activeView === "news") window.refreshNewsView();
  if (window.UserState) {
    window.UserState.refreshAlertsUI();
    window.UserState.updateBackupDirtyIndicator();
  }
}

function renderBackupModal(pendingRestore = null, feedback = null) {
  const body = document.getElementById("backupModalBody");
  if (!body || !window.PortfolioEngine) return;
  const curPayload = window.PortfolioEngine.buildBackupPayload();
  const curSum = curPayload.summary || {};
  const hasCurData = (curSum.trades + curSum.dividends + curSum.watchlist + curSum.notes + curSum.alerts) > 0;
  const status = window.UserState ? window.UserState.getBackupStatus() : { lastBackupAt: null, hasUnsavedChanges: false };
  const canShare = window.PortfolioEngine.canShareBackupFile && window.PortfolioEngine.canShareBackupFile();
  const fileName = window.PortfolioEngine.getBackupFilename();

  const statusLine = status.lastBackupAt
    ? (status.hasUnsavedChanges
      ? `<div class="backup-status-sub dirty">Unsaved changes since last backup (${_fmtBackupTime(status.lastBackupAt)})</div>`
      : `<div class="backup-status-sub">Last backed up: ${_fmtBackupTime(status.lastBackupAt)} · Up to date</div>`)
    : (hasCurData ? `<div class="backup-status-sub dirty">Not backed up on this device yet</div>` : `<div class="backup-status-sub">Ready to restore a backup from another device</div>`);

  const previewHtml = pendingRestore ? `
    <div class="backup-preview-card">
      <div><strong>Ready to restore:</strong> ${_fmtBackupSummary(pendingRestore.summary)}</div>
      <div class="backup-preview-meta">${_escHtml(pendingRestore.fileName)}${pendingRestore.exportedAt ? ` · Saved ${_fmtBackupTime(pendingRestore.exportedAt)}` : ""}</div>
      <div class="backup-action-row" style="margin-bottom:0;">
        <button type="button" id="confirmMergeRestoreBtn" class="backup-action-btn ${hasCurData ? "primary" : ""}">Smart Merge</button>
        <button type="button" id="confirmReplaceRestoreBtn" class="backup-action-btn ${!hasCurData ? "primary" : ""}">Replace All</button>
        <button type="button" id="cancelRestoreBtn" class="backup-action-btn">Cancel</button>
      </div>
    </div>` : "";

  const feedbackHtml = feedback
    ? `<div class="backup-feedback-msg ${feedback.ok ? "ok" : "err"}">${_escHtml(feedback.text)}</div>`
    : "";

  body.innerHTML = `
    <div class="backup-status-card">
      <div class="backup-status-counts">On this device: ${_fmtBackupSummary(curSum)}</div>
      ${statusLine}
    </div>

    <div class="alerts-section-head">Export Full Backup</div>
    <div class="backup-action-row">
      <button type="button" id="modalDownloadBackupBtn" class="backup-action-btn primary">
        <svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
        <span>Download JSON</span>
      </button>
      ${canShare ? `
      <button type="button" id="modalShareBackupBtn" class="backup-action-btn">
        <svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/></svg>
        <span>Share to Drive / Phone</span>
      </button>` : ""}
    </div>
    <div class="alerts-footer-hint" style="margin-top:-6px;margin-bottom:12px;">File: <code>${fileName}</code> (Portfolio, Watchlist, Notes, Alerts &amp; Preferences)</div>

    <div class="alerts-section-head">Restore From Backup</div>
    <label id="backupDropzone" class="backup-dropzone" style="display:block;">
      Drop <code>StockSignals_backup_*.json</code> here or <strong>tap to choose file</strong>
      <input type="file" id="modalBackupFileInput" accept=".json,application/json" style="display:none;" />
    </label>
    ${previewHtml}
    ${feedbackHtml}
  `;

  body.querySelector("#modalDownloadBackupBtn")?.addEventListener("click", () => {
    const out = window.PortfolioEngine.exportBackupJSON();
    renderBackupModal(null, { ok: true, text: `Downloaded ${out.filename}` });
  });

  body.querySelector("#modalShareBackupBtn")?.addEventListener("click", async () => {
    try {
      const out = await window.PortfolioEngine.shareBackupJSON();
      const verb = out.fallbackDownloaded ? "Downloaded" : "Shared";
      renderBackupModal(null, { ok: true, text: `${verb} ${out.filename}` });
    } catch (err) {
      if (err && err.name === "AbortError") return;
      renderBackupModal(null, { ok: false, text: "Could not share — please use Download JSON." });
    }
  });

  const handleFile = async file => {
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = window.PortfolioEngine.parseBackupJSON(text);
      let exportedAt = parsed.exportedAt;
      if (!exportedAt && file.name) {
        const m = file.name.match(/(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})/);
        if (m) exportedAt = `${m[1]}-${m[2]}-${m[3]}T${m[4]}:${m[5]}:00+05:30`;
      }
      renderBackupModal({ ...parsed, exportedAt, rawText: text, fileName: file.name }, null);
    } catch (err) {
      renderBackupModal(null, { ok: false, text: err.message || "Could not read backup JSON." });
    }
  };

  body.querySelector("#modalBackupFileInput")?.addEventListener("change", e => {
    handleFile(e.target.files?.[0]);
  });

  const dz = body.querySelector("#backupDropzone");
  if (dz) {
    dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("drag-over"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("drag-over"));
    dz.addEventListener("drop", e => {
      e.preventDefault();
      dz.classList.remove("drag-over");
      handleFile(e.dataTransfer?.files?.[0]);
    });
  }

  if (pendingRestore) {
    const runRestore = mode => {
      try {
        const parsed = window.PortfolioEngine.importBackupJSON(
          pendingRestore.rawText,
          p => _refreshAllViewsAfterRestore(p.data),
          { mode }
        );
        renderBackupModal(null, {
          ok: true,
          text: `Restored via ${mode === "MERGE" ? "Smart Merge" : "Replace All"} (${_fmtBackupSummary(parsed.summary)})`
        });
      } catch (err) {
        renderBackupModal(null, { ok: false, text: err.message || "Restore failed." });
      }
    };
    body.querySelector("#confirmMergeRestoreBtn")?.addEventListener("click", () => runRestore("MERGE"));
    body.querySelector("#confirmReplaceRestoreBtn")?.addEventListener("click", () => runRestore("REPLACE"));
    body.querySelector("#cancelRestoreBtn")?.addEventListener("click", () => renderBackupModal(null, null));
  }
}

function openBackupModal() {
  const modal = document.getElementById("backupModal");
  if (!modal) return;
  renderBackupModal(null, null);
  modal.classList.add("open");
}

function closeBackupModal() {
  document.getElementById("backupModal")?.classList.remove("open");
}

const ACTIVE_TAB_STORAGE_KEY = "stock_signals_active_tab_v1";
const VALID_VIEWS = new Set(["recommendations", "signals", "portfolio", "news"]);

function switchView(view) {
  if (!VALID_VIEWS.has(view)) view = "recommendations";
  activeView = view;
  try {
    localStorage.setItem(ACTIVE_TAB_STORAGE_KEY, view);
  } catch {}
  const views = {
    recommendations: document.getElementById("recommendationsView"),
    signals: document.getElementById("signalsView"),
    portfolio: document.getElementById("portfolioView"),
    news: document.getElementById("newsView")
  };
  const desktopTabs = {
    recommendations: document.getElementById("tabRecs"),
    signals: document.getElementById("tabSignals"),
    portfolio: document.getElementById("tabPortfolio"),
    news: document.getElementById("tabNews")
  };
  const mobileTabs = {
    recommendations: document.getElementById("mTabRecs"),
    signals: document.getElementById("mTabSignals"),
    portfolio: document.getElementById("mTabPortfolio"),
    news: document.getElementById("mTabNews")
  };

  Object.keys(views).forEach(k => {
    if (views[k]) views[k].style.display = k === view ? "block" : "none";
    if (desktopTabs[k]) desktopTabs[k].classList.toggle("active", k === view);
    if (mobileTabs[k]) mobileTabs[k].classList.toggle("active", k === view);
  });

  if (view === "news") {
    if (window.refreshNewsView) window.refreshNewsView();
  } else if (typeof updateHeaderLastUpdated === "function" && window.StockDB) {
    const lu =
      (window.StockDB.getLastUpdatedAtValue && window.StockDB.getLastUpdatedAtValue()) ||
      (window.StockDB.getLastUpdatedValue && window.StockDB.getLastUpdatedValue());
    if (lu) updateHeaderLastUpdated(lu);
  }
  if (view === "recommendations" && dbLoaded) renderRecommendations();
  if (view === "signals" && window.refreshAllSignalsView) window.refreshAllSignalsView();
  if (view === "portfolio" && dbLoaded) renderPortfolioView();
}

/* ==========================================================
   Watchlist & Local Portfolio (100% On-Device)
   ========================================================== */
const WATCHLIST_ICON_EMPTY = `<svg class="ui-icon watch-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/></svg>`;
const WATCHLIST_ICON_SAVED = `<svg class="ui-icon watch-icon" viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/></svg>`;

function getWatchlistIconHtml(isSaved) {
  return isSaved ? WATCHLIST_ICON_SAVED : WATCHLIST_ICON_EMPTY;
}

function getWatchlist() {
  try {
    const raw = localStorage.getItem(WATCHLIST_STORAGE_KEY);
    return new Set(raw ? JSON.parse(raw) : []);
  } catch {
    return new Set();
  }
}

function toggleWatchlist(sym, evt) {
  if (evt) evt.stopPropagation();
  const s = getWatchlist();
  const isNowStarred = !s.has(sym);
  if (isNowStarred) s.add(sym);
  else s.delete(sym);
  localStorage.setItem(WATCHLIST_STORAGE_KEY, JSON.stringify([...s]));
  if (window.UserState && typeof window.UserState.markModified === "function") {
    window.UserState.markModified();
  }

  const iconHtml = getWatchlistIconHtml(isNowStarred);
  const tip = isNowStarred ? "Remove from Watchlist" : "Add to Watchlist";

  // Instant visual update on all matching watchlist bookmark buttons (table, cards, drawer)
  document.querySelectorAll(`.star-btn[data-sym="${sym}"]`).forEach(btn => {
    btn.innerHTML = iconHtml;
    btn.classList.toggle("starred", isNowStarred);
    btn.title = tip;
    btn.setAttribute("aria-label", tip);
  });

  if (drawerCurrentSymbol === sym) {
    const btn = document.getElementById("drawerStarBtn");
    if (btn) {
      btn.innerHTML = iconHtml;
      btn.classList.toggle("starred", isNowStarred);
      btn.title = tip;
      btn.setAttribute("aria-label", tip);
    }
  }
  if (dbLoaded && activeView === "recommendations") {
    if (recState.pfilter === "WATCHLIST") renderRecommendations();
    else if (recTableInstance) recTableInstance.redraw(true);
  }
}

function getLocalPortfolio() {
  return window.PortfolioEngine ? window.PortfolioEngine.getActiveHoldingsSummary() : [];
}

function getLocalPortfolioStatus() {
  if (window.PortfolioEngine && typeof window.PortfolioEngine.getPortfolioSymbolStatus === "function") {
    return window.PortfolioEngine.getPortfolioSymbolStatus();
  }
  return { active: new Set(getLocalPortfolio().map(h => h.symbol)), soldOff: new Set() };
}

/* ==========================================================
   Initial Load from Shared StockDB (JSON-First)
   ========================================================== */
function _renderLastUpdatedPill(val) {
  const el = document.getElementById("lastUpdated");
  if (!el) return;
  if (!val) {
    el.textContent = "Updated: N/A";
    return;
  }
  const formatted = window.StockDB.formatLastUpdated
    ? window.StockDB.formatLastUpdated(val)
    : new Date(val).toLocaleDateString("en-IN", { day: "numeric", month: "short" });
  const src = window.StockDB.getSourceLabel ? window.StockDB.getSourceLabel() : "";
  el.textContent = src ? `${formatted} (${src})` : `Updated: ${formatted}`;
}

async function loadRecommendationsFromDB() {
  const core = await window.StockDB.loadCore();
  cachedPriceMap = core.prices || {};
  cachedRecommendations = core.recommendations || [];
  cachedPerfSummary = core.perfSummary || [];
  cachedModelAudit = core.modelAudit || [];
  cachedMarketPulse = core.marketPulse || [];
  cachedBenchmarkSeries = core.benchmarkSeries || null;
  cachedLastUpdated = core.lastUpdated || null;
  cachedKiteMap = core.kiteTokens || {};
  cachedSectors = core.sectors || {};
  cachedFundamentals = core.fundamentals || {};
  cachedGuardrails = core.guardrails || {};
  cachedTechnicals = core.technicals || {};
  _renderLastUpdatedPill(core.lastUpdatedAt || core.lastUpdated);
  dbLoaded = true;

  renderRegimeBanner();
  renderMarketPulsePanel();
  renderGuideTables();
  renderRecommendations();
  if (activeView === "portfolio") renderPortfolioView();

  if (window.UserState && typeof window.UserState.setContextProvider === "function") {
    window.UserState.setContextProvider(() => ({
      priceMap: cachedPriceMap,
      recommendations: cachedRecommendations,
      newsItems: window.getCachedNewsItems ? window.getCachedNewsItems() : [],
      watchlist: getWatchlist(),
      portfolioActiveRows: window.PortfolioEngine && typeof window.PortfolioEngine.getEvaluatedActiveSummary === "function"
        ? window.PortfolioEngine.getEvaluatedActiveSummary(cachedRecommendations, cachedPriceMap, cachedSectors, cachedMarketPulse)
        : []
    }));
    window.UserState.refreshAlertsUI();
  }

  if (pendingDeepLinkSymbol) {
    const sym = pendingDeepLinkSymbol;
    pendingDeepLinkSymbol = null;
    const exists = cachedRecommendations.some(r => r.Symbol === sym) || (cachedPriceMap && cachedPriceMap[sym] != null);
    if (exists) openStockDrawer(sym);
  }

  // Warm cached News index silently in background so inline badges & unread dot appear with 0ms render delay
  const scheduleWarm = () => {
    if (window.warmNewsIndex) window.warmNewsIndex();
  };
  if (typeof window.requestIdleCallback === "function") {
    window.requestIdleCallback(scheduleWarm, { timeout: 1500 });
  } else {
    setTimeout(scheduleWarm, 600);
  }
}

function _getMarketMoodInfo() {
  if (!cachedRecommendations.length) return null;
  const sample = cachedRecommendations[0];
  const regime = sample.Market_Breadth_Regime || "NEUTRAL";
  const wr = sample.Breadth_WR_1M_Pct != null ? fmtPct(sample.Breadth_WR_1M_Pct) : "N/A";
  const cls = regime === "HOT" ? "regime-hot" : (regime === "COLD" ? "regime-cold" : "regime-neutral");
  const moodWord = regime === "HOT" ? "Strong" : (regime === "COLD" ? "Weak" : "Mixed");
  const desc = regime === "HOT"
    ? `${wr} of last month's signals are in profit. Favorable environment for 1M, 3M, and 6M trades.`
    : (regime === "COLD"
      ? `Only ${wr} of last month's signals are in profit. Short-term trades (1M) are risky right now; focus on 6-month Accumulation setups or hold cash.`
      : `${wr} of last month's signals are in profit. Be selective, buy ≤6% above 20 EMA, and follow Trailing Stops.`);
  return { regime, wr, cls, moodWord, desc };
}

function togglePulseSectorFilter(indexName, ev) {
  if (ev) {
    ev.preventDefault();
    ev.stopPropagation();
  }
  recState.sector = (!indexName || recState.sector === indexName) ? "" : indexName;
  renderMarketPulsePanel();
  renderRecommendations();
}
window.togglePulseSectorFilter = togglePulseSectorFilter;

function renderMarketPulsePanel() {
  const panel = document.getElementById("marketPulsePanel");
  if (!panel) return;
  const mood = _getMarketMoodInfo();
  const hasPulse = Boolean(cachedMarketPulse && cachedMarketPulse.length);
  if (!mood && !hasPulse) {
    panel.style.display = "none";
    return;
  }

  const wasOpen = panel.hasAttribute("open");
  const caps = hasPulse ? cachedMarketPulse.filter(m => m.Category === "BROAD" || m.Category === "CAP_TIER") : [];
  const sectors = hasPulse ? cachedMarketPulse.filter(m => m.Category === "SECTOR") : [];
  const leanSectors = sectors.filter(s => s.Verdict === "Lean In");
  const neutralSectors = sectors.filter(s => s.Verdict !== "Lean In" && s.Verdict !== "Avoid");
  const avoidSectors = sectors.filter(s => s.Verdict === "Avoid");

  const n500 = caps.find(c => c.Index_Name === "Nifty 500") || caps[0];
  const leanStr = leanSectors.length ? leanSectors.slice(0, 3).map(s => s.Index_Name.replace("Nifty ", "")).join(", ") : "None";
  const vCls = v => (v === "Lean In" ? "pulse-lean" : (v === "Avoid" ? "pulse-avoid" : "pulse-neutral"));
  const escAttr = s => String(s || "").replace(/'/g, "\\'").replace(/"/g, "&quot;");
  const sectorBtn = (s, cls) => {
    const idx = s.Index_Name || "";
    const shortName = idx.replace("Nifty ", "");
    const isActive = recState.sector === idx;
    const safeIdx = escAttr(idx);
    return `<button type="button" class="pulse-chip ${cls} pulse-chip-btn${isActive ? " active" : ""}" onclick="togglePulseSectorFilter('${safeIdx}', event)" title="Filter Picks by ${safeIdx}">${shortName} (${fmtPct(s.RS_1M_Vs_Nifty500, true)} RS)</button>`;
  };

  const sumParts = [];
  if (mood) sumParts.push(`Mood: <strong>${mood.moodWord}</strong> (${mood.wr})`);
  if (n500) sumParts.push(`Nifty 500: <strong>${n500.Trend || "-"} (${fmtPct(n500.Ret_1M_Pct, true)} 1M)</strong>`);
  if (sectors.length) sumParts.push(`Lean In: <span class="positive">${leanStr}</span>`);

  const activeFilterHtml = recState.sector
    ? ` <button type="button" class="pulse-chip pulse-filter-active" onclick="togglePulseSectorFilter('', event)" title="Clear sector filter">Filter: ${recState.sector.replace("Nifty ", "")} ✕</button>`
    : "";

  const moodHtml = mood
    ? `<div class="regime-banner mood-inline-banner ${mood.cls}"><strong>Market Mood: ${mood.moodWord}</strong> — ${mood.desc}</div>`
    : "";

  const pulseHtml = hasPulse ? `
    <div class="market-pulse-caps">
      ${caps.map(c => `
        <div class="pulse-cap-card">
          <div class="pulse-cap-top">
            <strong>${c.Index_Name}</strong>
            <span class="pulse-chip ${vCls(c.Verdict)}">${c.Verdict || c.Trend}</span>
          </div>
          <div style="color:var(--text-secondary);font-size:11.5px;">
            ${c.Trend || "-"} · 1M <strong class="${(c.Ret_1M_Pct ?? 0) >= 0 ? "positive" : "negative"}">${fmtPct(c.Ret_1M_Pct, true)}</strong>
            ${c.Ret_3M_Pct !== null && c.Ret_3M_Pct !== undefined ? `· 3M <strong class="${c.Ret_3M_Pct >= 0 ? "positive" : "negative"}">${fmtPct(c.Ret_3M_Pct, true)}</strong>` : ""}
          </div>
        </div>
      `).join("")}
    </div>
    ${sectors.length ? `
      <div class="pulse-sectors-row">
        <span class="control-label">Lean Into:</span>
        ${leanSectors.length
          ? leanSectors.map(s => sectorBtn(s, "pulse-lean")).join("")
          : `<span style="font-size:11.5px;color:var(--text-secondary);">No strong leading sectors</span>`}
      </div>
      ${neutralSectors.length ? `
      <div class="pulse-sectors-row">
        <span class="control-label">Neutral:</span>
        ${neutralSectors.map(s => sectorBtn(s, "pulse-neutral")).join("")}
      </div>` : ""}
      <div class="pulse-sectors-row">
        <span class="control-label">Avoid / Caution:</span>
        ${avoidSectors.length
          ? avoidSectors.map(s => sectorBtn(s, "pulse-avoid")).join("")
          : `<span style="font-size:11.5px;color:var(--text-secondary);">No lagging sectors flagged</span>`}
      </div>
    ` : ""}
  ` : "";

  const ICON_PULSE = `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4.9 19.1C1 15.2 1 8.8 4.9 4.9"/><path d="M7.8 16.2c-2.3-2.3-2.3-6.1 0-8.5"/><circle cx="12" cy="12" r="2"/><path d="M16.2 7.8c2.3 2.3 2.3 6.1 0 8.5"/><path d="M19.1 4.9C23 8.8 23 15.1 19.1 19"/></svg>`;
  panel.style.display = "block";
  panel.innerHTML = `
    <summary>${ICON_PULSE}<span>${sumParts.join(" · ")}</span>${activeFilterHtml}</summary>
    ${moodHtml}
    ${pulseHtml}
  `;
  if (wasOpen) panel.setAttribute("open", "");
  else panel.removeAttribute("open");
}

function renderRegimeBanner() {
  const headerPill = document.getElementById("headerRegimePill");
  const mood = _getMarketMoodInfo();
  if (headerPill && mood) {
    headerPill.className = `regime-pill ${mood.cls}`;
    headerPill.textContent = `Market: ${mood.moodWord} (${mood.wr} winners)`;
  }
}

function renderMiniHtmlTable(rows, columns) {
  if (!rows || !rows.length) return "<em>No data yet.</em>";
  const ths = columns.map(c => `<th>${c.label}</th>`).join("");
  const trs = rows.map(r => {
    const tds = columns.map(c => {
      const val = r[c.key];
      if (val === null || val === undefined) return "<td>-</td>";
      if (c.roundPct) return `<td>${fmtPct(val)}</td>`;
      return `<td>${val}</td>`;
    }).join("");
    return `<tr>${tds}</tr>`;
  }).join("");
  return `<table class="mini-table"><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table>`;
}

function renderGuideTables() {
  const auditEl = document.getElementById("modelAuditContainer");
  if (auditEl) {
    auditEl.innerHTML = renderMiniHtmlTable(cachedModelAudit, [
      { key: "Horizon", label: "Horizon" },
      { key: "Tier", label: "Score Tier" },
      { key: "OOS_Signals", label: "OOS n" },
      { key: "Win_Rate_Pct", label: "Win %", roundPct: true },
      { key: "Net_Expectancy_Pct", label: "Net Exp %", roundPct: true },
      { key: "Profit_Factor", label: "PF" }
    ]);
  }
  const perfEl = document.getElementById("perfSummaryContainer");
  if (perfEl) {
    perfEl.innerHTML = renderMiniHtmlTable(cachedPerfSummary, [
      { key: "Signal_Type", label: "Signal Type" },
      { key: "Horizon", label: "Horizon" },
      { key: "Matured_Signals", label: "Matured n" },
      { key: "Win_Rate_Pct", label: "Win %", roundPct: true },
      { key: "Avg_Return_Pct", label: "Avg Ret %", roundPct: true },
      { key: "Med_Max_Gain_Pct", label: "Med Max %", roundPct: true },
      { key: "Win_P25_DD_Pct", label: "Win P25 DD %", roundPct: true },
      { key: "Net_Expectancy_Pct", label: "SL Net Exp %", roundPct: true },
      { key: "Profit_Factor", label: "PF" }
    ]);
  }
}

/* ==========================================================
   Formatters & Projection
   ========================================================== */
function normalizeAction(a) {
  if (!a) return "HOLD";
  if (a === "BOOK PARTIAL") return "BOOK PROFIT";
  if (a === "EXIT" || a === "AVOID") return "SELL";
  return a;
}

function projectRowForHorizon(r, horizon) {
  const isBest = horizon === "BEST";
  const h = isBest ? (r.Best_Horizon || "6M") : horizon;
  const sigP = Number(r["Signal Price"] || 0);
  const score = isBest ? r.Score : (h === "1M" ? r.Score_1M : (h === "3M" ? r.Score_3M : r.Score_6M));
  const rawAction = isBest ? r.Action : (h === "1M" ? r.Action_1M : (h === "3M" ? r.Action_3M : r.Action_6M));
  const action = normalizeAction(rawAction);
  const status = isBest ? r.Trade_Status : (h === "1M" ? r.Status_1M : (h === "3M" ? r.Status_3M : r.Status_6M));
  const t1 = isBest ? r.Target1_Price : (h === "1M" ? r.Target1_1M : (h === "3M" ? r.Target1_3M : r.Target1_6M));
  const sl = isBest ? r.Stop_Loss_Price : (h === "1M" ? r.SL_1M : (h === "3M" ? r.SL_3M : r.SL_6M));
  const expNet = isBest ? r.Expected_Net_Return_Pct : (h === "1M" ? r.Exp_Net_1M : (h === "3M" ? r.Exp_Net_3M : r.Exp_Net_6M));
  const maxHold = h === "1M" ? 30 : (h === "3M" ? 90 : 180);
  const trailPct = h === "1M" ? 6.0 : (h === "3M" ? 10.0 : 15.0);

  const expProfitPct = sigP > 0 && t1 ? ((t1 / sigP) - 1) * 100 : r.Expected_Profit_Pct;
  const expLossPct = sigP > 0 && sl ? ((sl / sigP) - 1) * 100 : r.Expected_Loss_Pct;
  const rr = expLossPct && Math.abs(expLossPct) > 0 ? Number((expProfitPct / Math.abs(expLossPct)).toFixed(2)) : r.RR_Ratio;

  return {
    ...r,
    _ViewHorizon: h,
    _Score: score,
    _Action: action,
    _Status: status,
    _Target1: t1,
    _StopLoss: sl,
    _ExpProfitPct: expProfitPct,
    _ExpLossPct: expLossPct,
    _RR: rr,
    _TrailPct: trailPct,
    _MaxHold: maxHold,
    _ExpNet: expNet,
    _EntryZone: r.Entry_Zone_Low && r.Entry_Zone_High ? `${fmtInt(r.Entry_Zone_Low)}–${fmtInt(r.Entry_Zone_High)}` : fmtInt(sigP)
  };
}

function actionBadgeFormatter(cell) {
  const v = normalizeAction(typeof cell === "string" ? cell : (cell.getValue() || "HOLD"));
  const clsMap = {
    "STRONG BUY": "strong-buy",
    "BUY": "buy",
    "BOOK PROFIT": "book-profit",
    "BOOK PARTIAL": "book-partial",
    "HOLD": "hold",
    "EXIT": "exit",
    "AVOID": "avoid",
    "SELL": "sell"
  };
  const labelMap = {
    "STRONG BUY": "Strong Buy",
    "BUY": "Buy",
    "BOOK PROFIT": "Book Profit",
    "HOLD": "Hold",
    "SELL": "Sell"
  };
  return `<span class="action-badge action-${clsMap[v] || "hold"}">${labelMap[v] || v}</span>`;
}

const PORTFOLIO_BADGE_HTML = (window.PortfolioEngine && window.PortfolioEngine.PORTFOLIO_BADGE_ACTIVE_HTML)
  || `<span class="held-tag held-icon-only" title="In Your Portfolio" aria-label="In Your Portfolio"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="7" width="20" height="14" rx="2" ry="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/></svg></span>`;
const PORTFOLIO_SOLD_BADGE_HTML = (window.PortfolioEngine && window.PortfolioEngine.PORTFOLIO_BADGE_SOLD_HTML)
  || `<span class="held-tag held-icon-only held-sold-off" title="Previously Held (Sold Off)" aria-label="Previously Held (Sold Off)"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="7" width="20" height="14" rx="2" ry="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/></svg></span>`;

function cardActionScoreBadge(action, score) {
  const v = normalizeAction(action || "HOLD");
  const clsMap = {
    "STRONG BUY": "strong-buy",
    "BUY": "buy",
    "BOOK PROFIT": "book-profit",
    "BOOK PARTIAL": "book-partial",
    "HOLD": "hold",
    "EXIT": "exit",
    "AVOID": "avoid",
    "SELL": "sell"
  };
  const labelMap = {
    "STRONG BUY": "Strong Buy",
    "BUY": "Buy",
    "BOOK PROFIT": "Book Profit",
    "HOLD": "Hold",
    "SELL": "Sell"
  };
  const hasScore = score !== undefined && score !== null && score !== "";
  const scoreHtml = hasScore
    ? `<span class="action-score-sep">·</span><span class="action-score-val">${score}</span>`
    : "";
  return `<span class="action-badge action-${clsMap[v] || "hold"}">${labelMap[v] || v}${scoreHtml}</span>`;
}

function statusPillFormatter(cell) {
  const v = typeof cell === "string" ? cell : (cell.getValue() || "");
  let cls = "status-neutral";
  if (v.includes("ENTRY ZONE")) cls = "status-entry";
  else if (v.includes("TARGET 1")) cls = "status-target";
  else if (v.includes("STOP HIT") || v.includes("BEARISH") || v.includes("BROKEN TREND")) cls = "status-stop";
  else if (v.includes("EXTENDED") || v.includes("TIME STOP") || v.includes("BELOW ENTRY") || v.includes("PULLBACK") || v.includes("STRETCHED") || v.includes("WEAK RS")) cls = "status-warn";
  return `<span class="status-pill ${cls}">${v}</span>`;
}

function computeRangeDotPct(cur, sl, t1) {
  const c = Number(cur), s = Number(sl), t = Number(t1);
  if (!t || t <= s || isNaN(c)) return 50;
  return Math.max(4, Math.min(96, ((c - s) / (t - s)) * 100));
}

/* ==========================================================
   Tab 1 (Default): Recommendations
   ========================================================== */
function filterByKpi(type) {
  if (type === "ENTRY_ZONE") {
    recState.entryOnly = !recState.entryOnly;
    if (recState.entryOnly) recState.action = "ALL";
  } else {
    recState.entryOnly = false;
    recState.action = recState.action === type ? "ALL" : type;
  }

  document.querySelectorAll("#recSummary button").forEach(b => {
    b.classList.toggle("active", b.getAttribute("data-action") === recState.action);
  });

  renderRecommendations();
}

window.filterByKpi = filterByKpi;

function renderRecKpis(rows) {
  const el = document.getElementById("recKpiStrip");
  if (!el) return;
  const strongBuys = rows.filter(r => r._Action === "STRONG BUY").length;
  const buys = rows.filter(r => r._Action === "BUY").length;
  const bookProfits = rows.filter(r => r._Action === "BOOK PROFIT").length;
  const holds = rows.filter(r => r._Action === "HOLD").length;
  const sells = rows.filter(r => r._Action === "SELL").length;

  const act = recState.action;

  el.innerHTML = `
    <div class="kpi-card kpi-clickable ${act === "STRONG BUY" ? "active" : ""}" onclick="filterByKpi('STRONG BUY')" title="Click to filter Strong Buys">
      <div class="kpi-label">Strong Buy</div><div class="kpi-val positive">${strongBuys}</div>
    </div>
    <div class="kpi-card kpi-clickable ${act === "BUY" ? "active" : ""}" onclick="filterByKpi('BUY')" title="Click to filter Buys">
      <div class="kpi-label">Buy</div><div class="kpi-val positive">${buys}</div>
    </div>
    <div class="kpi-card kpi-clickable ${act === "BOOK PROFIT" ? "active" : ""}" onclick="filterByKpi('BOOK PROFIT')" title="Click to filter Book Profit">
      <div class="kpi-label">Book Profit</div><div class="kpi-val" style="color:var(--amber)">${bookProfits}</div>
    </div>
    <div class="kpi-card kpi-clickable ${act === "HOLD" ? "active" : ""}" onclick="filterByKpi('HOLD')" title="Click to filter Hold">
      <div class="kpi-label">Hold</div><div class="kpi-val" style="color:var(--accent)">${holds}</div>
    </div>
    <div class="kpi-card kpi-clickable ${act === "SELL" ? "active" : ""}" onclick="filterByKpi('SELL')" title="Click to filter Sell">
      <div class="kpi-label">Sell</div><div class="kpi-val negative">${sells}</div>
    </div>
  `;
}

function renderRecCards(rows, watchlist) {
  const wrap = document.getElementById("recCardsContainer");
  if (!wrap) return;
  const slice = rows.slice(0, 80);
  if (!slice.length) {
    wrap.innerHTML = `<div class="empty-portfolio-card">No recommendations match your current filters.</div>`;
    return;
  }

  wrap.innerHTML = slice.map(r => {
    const dotPct = computeRangeDotPct(r["Current Price"], r._StopLoss, r._Target1);
    const isStarred = watchlist.has(r.Symbol);
    const star = getWatchlistIconHtml(isStarred);
    const starCls = isStarred ? "starred" : "";
    const starTip = isStarred ? "Remove from Watchlist" : "Add to Watchlist";
    const heldTag = r._IsHeld ? PORTFOLIO_BADGE_HTML : (r._IsSoldOff ? PORTFOLIO_SOLD_BADGE_HTML : "");
    const guardTag = getStockGuardrailBadgesHtml(r.Symbol);
    const newsTag = window.getNewsBadgeHtml ? window.getNewsBadgeHtml(r.Symbol) : "";
    const userTag = window.UserState ? window.UserState.getInlineBadgesHtml(r.Symbol) : "";
    const archTag = Number(r.Archetype_Match) === 1
      ? `<span class="archetype-badge archetype-icon-only" title="Matches Historical Big-Winner Archetype">🎯</span>`
      : "";
    const subBadges = `${heldTag}${archTag}${guardTag}${newsTag}${userTag}`;
    const rankTag = r.Priority_Rank ? `<span class="card-score" style="color:var(--accent)">#${r.Priority_Rank}</span>` : "";
    const retCls = (r["Return %"] ?? 0) >= 0 ? "positive" : "negative";
    const expCls = (r._ExpNet ?? 0) >= 0 ? "positive" : "negative";
    return `
      <div class="stock-card" onclick="window.openStockDrawer('${r.Symbol}')">
        <div class="card-top">
          <div class="card-sym">
            <button class="star-btn ${starCls}" data-sym="${r.Symbol}" title="${starTip}" aria-label="${starTip}" onclick="toggleWatchlist('${r.Symbol}', event)">${star}</button>
            ${rankTag}
            <span class="card-sym-text">${r.Symbol}</span>
          </div>
          <div class="card-top-right">
            ${cardActionScoreBadge(r._Action, r._Score)}
          </div>
        </div>
        <div class="card-sub">
          <span class="card-sub-text" title="${r["Signal Type"]} • ${r["Signal Date"] || ""}">${r["Signal Type"]} • ${r._ViewHorizon} • ${r.Days_Since_Signal}d ago</span>
          ${subBadges ? `<span class="card-sub-badges">${subBadges}</span>` : ""}
        </div>
        <div class="card-metrics">
          <div><div class="card-metric-label">Current</div><strong>₹${fmtInt(r["Current Price"])}</strong> <span class="${retCls}">(${fmtPct(r["Return %"], true)})</span></div>
          <div><div class="card-metric-label">Entry Zone</div><strong>₹${r._EntryZone}</strong></div>
          <div><div class="card-metric-label">Exp Net</div><strong class="${expCls}">${fmtPct(r._ExpNet, true)}</strong></div>
        </div>
        <div class="range-bar-wrap">
          <div class="range-bar-labels">
            <span class="negative">SL ₹${fmtInt(r._StopLoss)} (${fmtPct(r._ExpLossPct)})</span>
            <span class="positive">T1 ₹${fmtInt(r._Target1)} (${fmtPct(r._ExpProfitPct, true)})</span>
          </div>
          <div class="range-bar"><div class="range-dot" style="left:${dotPct}%"></div></div>
        </div>
        <div class="card-bottom">
          ${statusPillFormatter(r._Status)}
          <span>R:R <strong>${r._RR ?? "-"}</strong> • Trail ${fmtPct(r._TrailPct)}</span>
        </div>
      </div>
    `;
  }).join("");
}

function renderRecommendations() {
  const { active: heldSet, soldOff: soldOffSet } = getLocalPortfolioStatus();
  const watchlist = getWatchlist();
  const q = (recState.search || (document.getElementById("globalSearchInput")?.value || "")).trim().toLowerCase();

  let rows = cachedRecommendations
    .filter(r => (r.Days_Since_Signal ?? 0) <= recState.days)
    .map(r => {
      const proj = projectRowForHorizon(r, recState.horizon);
      proj._IsHeld = heldSet.has(r.Symbol);
      proj._IsSoldOff = !proj._IsHeld && soldOffSet.has(r.Symbol);
      proj._IsStarred = watchlist.has(r.Symbol);
      return proj;
    });

  if (q) {
    rows = rows.filter(r =>
      String(r.Symbol || "").toLowerCase().includes(q) ||
      String(r["Company Name"] || "").toLowerCase().includes(q) ||
      Boolean(window.UserState && window.UserState.matchesNoteQuery(r.Symbol, q))
    );
  }

  if (recState.pfilter === "WATCHLIST") rows = rows.filter(r => r._IsStarred);
  else if (recState.pfilter === "HELD") rows = rows.filter(r => r._IsHeld);
  else if (recState.pfilter === "NEW") rows = rows.filter(r => !r._IsHeld);

  if (recState.sector) {
    rows = rows.filter(r => {
      const secPair = cachedSectors[r.Symbol];
      return secPair && secPair[1] === recState.sector;
    });
  }

  renderRecKpis(rows);

  if (recState.entryOnly) {
    rows = rows.filter(r => (r._Status || "").includes("ENTRY ZONE"));
  } else if (recState.action === "TOP10") {
    rows = rows.filter(r => r.Priority_Rank !== null && r.Priority_Rank !== undefined && Number(r.Priority_Rank) <= 10);
  } else if (recState.action !== "ALL") {
    rows = rows.filter(r => r._Action === recState.action);
  }

  rows.sort((a, b) => {
    const ra = a.Priority_Rank != null ? Number(a.Priority_Rank) : 999999;
    const rb = b.Priority_Rank != null ? Number(b.Priority_Rank) : 999999;
    if (ra !== rb) return ra - rb;
    return (b._Score - a._Score) || (a.Days_Since_Signal - b.Days_Since_Signal);
  });

  const useCards = recState.viewMode === "CARDS" || (recState.viewMode === "AUTO" && window.innerWidth < 768);
  const tableWrap = document.getElementById("recTableContainer");
  const cardsWrap = document.getElementById("recCardsContainer");

  if (useCards) {
    if (tableWrap) tableWrap.style.display = "none";
    if (cardsWrap) cardsWrap.style.display = "grid";
    renderRecCards(rows, watchlist);
    return;
  }

  if (tableWrap) tableWrap.style.display = "block";
  if (cardsWrap) cardsWrap.style.display = "none";

  const isMobile = window.innerWidth < 768;
  const columns = [
    {
      title: "Rank",
      field: "Priority_Rank",
      frozen: !isMobile,
      minWidth: 58,
      hozAlign: "center",
      formatter: cell => {
        const v = cell.getValue();
        return v ? `<span style="color:var(--accent);font-weight:700">#${v}</span>` : "";
      }
    },
    {
      title: "Symbol",
      field: "Symbol",
      frozen: true,
      minWidth: isMobile ? 128 : 170,
      formatter: cell => {
        const d = cell.getRow().getData();
        const isStarred = getWatchlist().has(d.Symbol);
        const star = getWatchlistIconHtml(isStarred);
        const starCls = isStarred ? "starred" : "";
        const starTip = isStarred ? "Remove from Watchlist" : "Add to Watchlist";
        const badge = d._IsHeld ? ` ${PORTFOLIO_BADGE_HTML}` : (d._IsSoldOff ? ` ${PORTFOLIO_SOLD_BADGE_HTML}` : "");
        const guardBadge = getStockGuardrailBadgesHtml(d.Symbol);
        const newsBadge = window.getNewsBadgeHtml ? ` ${window.getNewsBadgeHtml(d.Symbol)}` : "";
        const userBadge = window.UserState ? window.UserState.getInlineBadgesHtml(d.Symbol) : "";
        return `<button class="star-btn ${starCls}" data-sym="${d.Symbol}" title="${starTip}" aria-label="${starTip}" onclick="toggleWatchlist('${d.Symbol}', event)">${star}</button>${d.Symbol}${badge}${guardBadge}${newsBadge}${userBadge}`;
      }
    },
    { title: "Action", field: "_Action", minWidth: 112, formatter: actionBadgeFormatter },
    { title: "Score", field: "_Score", minWidth: 68, hozAlign: "right" },
    { title: "Horizon", field: "_ViewHorizon", minWidth: 84, hozAlign: "center" },
    { title: "Live Status", field: "_Status", minWidth: 156, formatter: statusPillFormatter },
    { title: "Signal Type", field: "Signal Type", minWidth: 142 },
    { title: "Date", field: "Signal Date", minWidth: 104 },
    { title: "Entry Zone ₹", field: "_EntryZone", minWidth: 118, hozAlign: "right" },
    { title: "Current ₹", field: "Current Price", minWidth: 96, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
    {
      title: "Return %",
      field: "Return %",
      minWidth: 94,
      hozAlign: "right",
      formatter: c => {
        const v = c.getValue();
        if (v === null || v === undefined) return "-";
        return `<span class="${v >= 0 ? "positive" : "negative"}">${fmtPct(v, true)}</span>`;
      }
    },
    {
      title: "Target 1 ₹ (+%)",
      field: "_Target1",
      minWidth: 142,
      hozAlign: "right",
      formatter: c => {
        const d = c.getRow().getData();
        return `${fmtInt(c.getValue())} <span class="positive">(${fmtPct(d._ExpProfitPct, true)})</span>`;
      }
    },
    {
      title: "Stop-Loss ₹ (-%)",
      field: "_StopLoss",
      minWidth: 146,
      hozAlign: "right",
      formatter: c => {
        const d = c.getRow().getData();
        return `${fmtInt(c.getValue())} <span class="negative">(${fmtPct(d._ExpLossPct)})</span>`;
      }
    },
    { title: "Trail %", field: "_TrailPct", minWidth: 80, hozAlign: "right", formatter: c => fmtPct(c.getValue()) },
    { title: "R:R", field: "_RR", minWidth: 64, hozAlign: "right" },
    {
      title: "Exp Net %",
      field: "_ExpNet",
      minWidth: 98,
      hozAlign: "right",
      formatter: c => {
        const v = c.getValue();
        if (v === null || v === undefined) return "-";
        return `<span class="${v >= 0 ? "positive" : "negative"}">${fmtPct(v, true)}</span>`;
      }
    },
    { title: "Hold Days", field: "_MaxHold", minWidth: 96, hozAlign: "right" },
    { title: "Size Hint", field: "Position_Size_Hint", minWidth: 118 },
    { title: "Rationale", field: "Rationale", minWidth: 260 }
  ];

  if (recTableInstance) {
    if (recTableIsMobile !== isMobile) {
      recTableIsMobile = isMobile;
      recTableInstance.setColumns(columns);
    }
    recTableInstance.replaceData(rows);
    requestAnimationFrame(() => recTableInstance.redraw(true));
  } else {
    recTableIsMobile = isMobile;
    recTableInstance = new Tabulator("#recTable", {
      data: rows,
      columns,
      layout: "fitDataStretch",
      maxHeight: "66vh",
      pagination: "local",
      paginationSize: 25,
      movableColumns: true
    });
    recTableInstance.on("rowClick", (e, row) => {
      if (e.target && e.target.closest(".star-btn")) return;
      const sym = row.getData().Symbol;
      if (sym) openStockDrawer(sym);
    });
  }
}

function isIosDevice() {
  return /iphone|ipad|ipod/i.test(navigator.userAgent || "");
}

function isStandaloneMode() {
  return window.navigator.standalone === true ||
    (window.matchMedia && window.matchMedia("(display-mode: standalone)").matches);
}

let pendingDeepLinkSymbol = null;

function renderPortfolioView() {
  if (window.PortfolioEngine) {
    window.PortfolioEngine.renderPortfolioView(
      cachedRecommendations,
      cachedPriceMap,
      cachedMarketPulse,
      cachedPerfSummary,
      cachedBenchmarkSeries,
      cachedLastUpdated,
      cachedSectors
    );
    const iosHint = document.getElementById("iosPortfolioHint");
    if (iosHint) {
      let tradeCount = 0;
      try {
        tradeCount = (window.PortfolioEngine.getTrades ? window.PortfolioEngine.getTrades() : []).length;
      } catch {}
      const dismissed = (() => {
        try { return localStorage.getItem("ss_ios_pf_hint_dismissed") === "1"; } catch { return true; }
      })();
      iosHint.style.display = (isIosDevice() && isStandaloneMode() && tradeCount === 0 && !dismissed) ? "flex" : "none";
    }
  }
}

window.renderRecommendations = renderRecommendations;
window.refreshPortfolioTab = () => {
  renderPortfolioView();
  if (dbLoaded && activeView === "recommendations") renderRecommendations();
};

/* ==========================================================
   Stock Detail Drawer + Position Size & Risk Calculator
   ========================================================== */
function _fmtRs(v) {
  if (v === null || v === undefined || isNaN(Number(v))) return "-";
  return "₹" + Math.round(Number(v)).toLocaleString("en-IN");
}

function _fmtDate(raw) {
  if (!raw) return "-";
  const d = new Date(raw);
  if (isNaN(d.getTime())) return String(raw);
  return d.toLocaleDateString("en-IN", { day: "2-digit", month: "short", year: "numeric" });
}

function _fmtSignedRs(v) {
  if (v === null || v === undefined || isNaN(Number(v))) return "-";
  const r = Math.round(Number(v));
  return `${r >= 0 ? "+" : "-"}₹${Math.abs(r).toLocaleString("en-IN")}`;
}

function _parsePctVal(raw) {
  if (raw === null || raw === undefined || raw === "" || raw === "-") return null;
  const n = parseFloat(String(raw).replace(/[%,\s]/g, ""));
  return isNaN(n) ? null : n;
}

function _computeSignalSummary(allSigs) {
  if (!allSigs || !allSigs.length) return null;
  const m1 = allSigs.map(s => _parsePctVal(s["1M Best %"])).filter(v => v !== null);
  const m3 = allSigs.map(s => _parsePctVal(s["3M Best %"])).filter(v => v !== null);
  const avg1M = m1.length ? m1.reduce((a, b) => a + b, 0) / m1.length : null;
  const avg3M = m3.length ? m3.reduce((a, b) => a + b, 0) / m3.length : null;
  return { count: allSigs.length, avg1M, avg3M };
}

function _buildRecReason(rec, p) {
  if (rec.Rationale && String(rec.Rationale).trim() && String(rec.Rationale).trim() !== "-") {
    return String(rec.Rationale).trim();
  }
  const age = rec.Days_Since_Signal !== undefined ? `${rec.Days_Since_Signal}d ago` : rec["Signal Date"];
  const parts = [
    `${rec["Signal Type"]} triggered ${age}`,
    `${p._ViewHorizon} horizon`,
    p._Status
  ];
  if (rec.Prob_Profit_Pct) parts.push(`Hist. win prob ${fmtPct(rec.Prob_Profit_Pct)}`);
  return parts.join(" • ");
}

function _getStatusGuidance(rec, p, snap = null) {
  const st = String(p._Status || "");
  const act = String(p._Action || "");
  const slStr = _fmtRs(p._StopLoss);
  const entryLowStr = rec.Entry_Zone_Low ? _fmtRs(rec.Entry_Zone_Low) : _fmtRs(rec["Signal Price"]);
  const entryHighStr = rec.Entry_Zone_High ? _fmtRs(rec.Entry_Zone_High) : _fmtRs(rec["Signal Price"]);
  const ema20Str = rec.EMA20_Price ? _fmtRs(rec.EMA20_Price) : entryLowStr;
  const vs20 = rec.Pct_Above_EMA20 !== null && rec.Pct_Above_EMA20 !== undefined ? fmtPct(rec.Pct_Above_EMA20, true) : "";
  const trailStr = fmtPct(p._TrailPct);

  // Browser-local portfolio-aware guidance when user holds this stock
  if (snap && snap.active) {
    const a = snap.active;
    const qtyStr = Number(a.Qty).toLocaleString("en-IN");
    const valStr = _fmtRs(a.CurrentValue);
    const pnlStr = a.PnlPct !== null ? fmtPct(a.PnlPct, true) : "";
    if (a.Action === "PYRAMID") {
      return { cls: "guide-good", text: `You hold ${qtyStr} sh (${valStr}${pnlStr ? `, ${pnlStr}` : ""}) — ${a.Status} ready: ${a.ExecHint}` };
    }
    if (a.Action === "EXIT") {
      return { cls: "guide-stop", text: `You hold ${qtyStr} sh (${pnlStr}) — Portfolio Alert (${a.Status}): ${a.ExecHint}` };
    }
    if (a.Action === "REDUCE") {
      return { cls: "guide-warn", text: `You hold ${qtyStr} sh (${pnlStr}) — Portfolio Alert (${a.Status}): ${a.ExecHint}` };
    }
    if (a.Action === "BOOK PROFIT") {
      return { cls: "guide-good", text: `You hold ${qtyStr} sh (${pnlStr}) — ${a.Status}: ${a.ExecHint}` };
    }
    if (st.includes("IN ENTRY ZONE") && (act === "STRONG BUY" || act === "BUY")) {
      if (a.WeightPct >= 7.5) {
        return { cls: "guide-good", text: `Fresh ${act} in zone — you already hold ${qtyStr} sh (${valStr}, ${pnlStr}) at full 8% cap. Hold & trail SL at ${_fmtRs(a.StopLoss)}.` };
      }
      if (a.PnlPct !== null && a.PnlPct < 2) {
        const trigPx = _fmtRs(a.AvgBuy * 1.02);
        return { cls: "guide-warn", text: `Fresh ${act} in zone, and you hold ${qtyStr} sh (${valStr}, ${pnlStr}). Don't average down — Pyramid unlocks at ≥+2% (${trigPx}) if cash is available.` };
      }
      return { cls: "guide-warn", text: `Fresh ${act} in zone, and you hold ${qtyStr} sh (${valStr}, ${pnlStr}). Hold for now — check deployable cash, 8% cap, 4-core limit, or 30% sector cap before adding.` };
    }
  }

  if (st.includes("IN ENTRY ZONE")) {
    if (act === "STRONG BUY" || act === "BUY") {
      return { cls: "guide-good", text: `Inside the buy zone with valid R:R — eligible for a pilot entry (keep GTT stop at ${slStr}).` };
    }
    return { cls: "guide-warn", text: "Inside entry zone, but model edge is marginal — wait for a higher-conviction setup." };
  }
  if (st.includes("STRETCHED — BUY")) {
    return { cls: "guide-warn", text: `Strong setup despite being stretched above live 20 EMA${vs20 ? ` (${vs20})` : ""} (penalized in rank) — eligible for a smaller pilot or wait for a pullback toward ${ema20Str} (SL ${slStr}).` };
  }
  if (st.includes("EXTENDED — BUY")) {
    return { cls: "guide-warn", text: `Strong setup despite trading above Entry Zone High (${entryHighStr}) (penalized in rank) — eligible for a smaller pilot or wait for a pullback into ₹${p._EntryZone} (SL ${slStr}).` };
  }
  if (st.includes("PULLBACK — BUY")) {
    return { cls: "guide-warn", text: `Strong setup pulling back below Entry Zone Low (${entryLowStr}) (penalized in rank) — eligible for a smaller pilot or wait for reclaim of ${entryLowStr} (SL ${slStr}).` };
  }
  if (st.includes("WEAK RS — BUY")) {
    return { cls: "guide-warn", text: `High-conviction setup despite being >35% below its 52-week high (heavily penalized in rank) — keep position small (SL ${slStr}).` };
  }
  if (st.includes("BELOW ENTRY")) {
    return { cls: "guide-warn", text: `Slipped below entry support (${entryLowStr}) — wait for buyers to reclaim ${entryLowStr} before buying.` };
  }
  if (st.includes("BROKEN TREND")) {
    return { cls: "guide-stop", text: "Below live 50/200 EMA trend — skip new buys; exit if held." };
  }
  if (st.includes("WEAK RS")) {
    return { cls: "guide-warn", text: "More than 35% below its 52-week high — weak relative strength, avoid chasing laggards." };
  }
  if (st.includes("STRETCHED")) {
    return { cls: "guide-warn", text: `Stretched above live 20 EMA${vs20 ? ` (${vs20})` : ""} — don't chase; wait for a tight base or pullback toward ${ema20Str}.` };
  }
  if (st.includes("EXTENDED")) {
    return { cls: "guide-warn", text: `Price moved above Entry Zone High (${entryHighStr}) — wait for a pullback into ₹${p._EntryZone}.` };
  }
  if (st.includes("TARGET 1 HIT")) {
    return { cls: "guide-good", text: `Target 1 reached — book ~40% to lock gains, move stop to breakeven, and trail 60% by ${trailStr}.` };
  }
  if (st.includes("BREAKEVEN TRAIL")) {
    return { cls: "guide-good", text: `Previously hit Target 1 — protect entry at breakeven and trail by ${trailStr}.` };
  }
  if (st.includes("TRENDING")) {
    return { cls: "guide-good", text: `Past Max Hold (${p._MaxHold}d) but still trending in profit — keep trailing your stop by ${trailStr}.` };
  }
  if (st.includes("TRAIL STOP HIT")) {
    return { cls: "guide-stop", text: `Pulled back ${trailStr} from post-T1 peak — trailing stop triggered; exit remaining shares.` };
  }
  if (st.includes("STOP HIT")) {
    return { cls: "guide-stop", text: `Stop-loss breached (${slStr}) — skip new buys or exit to protect capital.` };
  }
  if (st.includes("TIME STOP")) {
    return { cls: "guide-stop", text: `Stayed flat past Max Hold (${p._MaxHold}d) — rotate dead capital into fresher setups.` };
  }
  if (st.includes("BEARISH")) {
    return { cls: "guide-stop", text: "Bearish Death Cross signal — avoid new buys or exit." };
  }
  return { cls: "guide-stop", text: "Weak historical edge — skip this setup." };
}

function _buildFundHeaderLine(symbol) {
  const f = cachedFundamentals[symbol];
  if (!Array.isArray(f)) return "";
  const [capTier, mcapCr, pe, pb, debtPct] = f;
  const parts = [];
  if (capTier) parts.push(String(capTier));
  if (mcapCr != null && Number(mcapCr) > 0) {
    const v = Number(mcapCr);
    if (v >= 100000) parts.push(`₹${(v / 100000).toFixed(1)}L Cr`);
    else if (v >= 1000) parts.push(`₹${(v / 1000).toFixed(1)}K Cr`);
    else parts.push(`₹${Math.round(v)} Cr`);
  }
  if (pe != null && Number(pe) > 0) {
    parts.push(`P/E ${Math.round(Number(pe))}`);
  }
  if (pb != null && Number(pb) > 0) {
    parts.push(`P/B ${Number(pb).toFixed(1)}`);
  }
  if (debtPct != null && Number(debtPct) >= 0) {
    parts.push(`Debt ${Math.round(Number(debtPct))}%`);
  }
  return parts.length ? `<div class="drawer-sector-line">${parts.join(" · ")}</div>` : "";
}

function _getTechnicalSnapshot(symbol) {
  const arr = cachedTechnicals[symbol];
  if (!Array.isArray(arr)) return null;
  const [
    Stage2_Trend,
    Pct_From_52WH,
    Pct_Above_EMA20,
    AD_Trend_Up,
    Live_RSI50,
    VCR_10_50,
    Delivery_Pct,
    Deliv_EMA5,
    Deliv_EMA20,
    Deliv_EMA50,
    Avg_Turnover_Cr,
    Vol_Ratio_7d_30d
  ] = arr;
  return {
    Stage2_Trend,
    Pct_From_52WH,
    Pct_Above_EMA20,
    AD_Trend_Up,
    Live_RSI50,
    VCR_10_50,
    Delivery_Pct,
    Deliv_EMA5,
    Deliv_EMA20,
    Deliv_EMA50,
    Avg_Turnover_Cr,
    Vol_Ratio_7d_30d
  };
}

function _formatTurnoverInfo(turnoverCr, volRatio) {
  if (turnoverCr === null || turnoverCr === undefined || Number(turnoverCr) <= 0) return null;
  const v = Number(turnoverCr);
  let valStr = "";
  if (v >= 1000) valStr = `₹${(v / 1000).toFixed(1)}K Cr/d`;
  else if (v >= 10) valStr = `₹${Math.round(v)} Cr/d`;
  else if (v >= 1) valStr = `₹${v.toFixed(1)} Cr/d`;
  else valStr = `₹${v.toFixed(2)} Cr/d`;
  const tag = v >= 10 ? "Liquid" : (v >= 2 ? "Moderate" : "Thin");
  const cls = v >= 10 ? "positive" : (v < 2 ? "amber-txt" : "");
  let subStr = "";
  if (volRatio !== null && volRatio !== undefined && Number.isFinite(Number(volRatio))) {
    const r = Number(volRatio);
    const arrow = r >= 1.2 ? " ↑" : (r <= 0.8 ? " ↓" : "");
    subStr = `7d/30d ${r.toFixed(2)}×${arrow}`;
  }
  return { valStr, tag, cls, subStr };
}

function _buildTechnicalHealthHtml(rec, symbol = null, isLiveOnly = false) {
  const sym = symbol || (rec && rec.Symbol) || null;
  const tech = sym ? _getTechnicalSnapshot(sym) : null;
  const pick = (field) => {
    if (rec && rec[field] !== null && rec[field] !== undefined) return rec[field];
    if (tech && tech[field] !== null && tech[field] !== undefined) return tech[field];
    return null;
  };
  const cells = [];

  const s2Val = pick("Stage2_Trend");
  if (s2Val !== null) {
    const ok = Number(s2Val) === 1;
    cells.push(`<div class="tech-cell"><div class="tech-cell-label">Stage-2 Trend</div><div class="tech-cell-val ${ok ? "positive" : "negative"}">${ok ? "Uptrend ✓" : "Not Stage-2 ✗"}</div></div>`);
  }
  const whVal = pick("Pct_From_52WH");
  if (whVal !== null) {
    const v = Number(whVal);
    const cls = v >= -10 ? "positive" : (v < -25 ? "negative" : "");
    const tag = v >= -10 ? "Leader" : (v < -25 ? "Laggard" : "Mid");
    cells.push(`<div class="tech-cell"><div class="tech-cell-label">vs 52W High</div><div class="tech-cell-val ${cls}">${fmtPct(v, true)} · ${tag}</div></div>`);
  }
  const e20Val = pick("Pct_Above_EMA20");
  if (e20Val !== null) {
    const e = Number(e20Val);
    const cls = e >= -2 && e <= 8 ? "positive" : (e > 8 ? "amber-txt" : "negative");
    const tag = e > 8 ? "Stretched" : (e < -2 ? "Below" : "Tight");
    cells.push(`<div class="tech-cell"><div class="tech-cell-label">vs 20 EMA</div><div class="tech-cell-val ${cls}">${fmtPct(e, true)} · ${tag}</div></div>`);
  }
  const adVal = pick("AD_Trend_Up");
  if (adVal !== null) {
    const up = Number(adVal) === 1;
    cells.push(`<div class="tech-cell"><div class="tech-cell-label">A/D Flow</div><div class="tech-cell-val ${up ? "positive" : "negative"}">${up ? "Accumulating ↑" : "Distributing ↓"}</div></div>`);
  }
  const r50Val = pick("Live_RSI50");
  if (r50Val !== null) {
    const r50 = Number(r50Val);
    const bull = r50 >= 50;
    cells.push(`<div class="tech-cell"><div class="tech-cell-label">Wilder RSI 50</div><div class="tech-cell-val ${bull ? "positive" : "negative"}">${r50.toFixed(1)} · ${bull ? "Bullish" : "Weak"}</div></div>`);
  }
  const vcrVal = pick("VCR_10_50");
  if (vcrVal !== null) {
    const vcr = Number(vcrVal);
    const cls = vcr <= 0.85 ? "positive" : (vcr > 1.1 ? "amber-txt" : "");
    const tag = vcr <= 0.85 ? "Tight" : (vcr > 1.1 ? "Loose" : "Normal");
    cells.push(`<div class="tech-cell"><div class="tech-cell-label">Base VCR (10/50)</div><div class="tech-cell-val ${cls}">${vcr.toFixed(2)} · ${tag}</div></div>`);
  }
  const delivVal = pick("Delivery_Pct");
  if (delivVal !== null) {
    const dToday = Number(delivVal);
    const d5Raw = pick("Deliv_EMA5");
    const d20Raw = pick("Deliv_EMA20");
    const d50Raw = pick("Deliv_EMA50");
    const d5 = d5Raw !== null ? Number(d5Raw) : null;
    const d20 = d20Raw !== null ? Number(d20Raw) : null;
    const d50 = d50Raw !== null ? Number(d50Raw) : null;
    const retNum = rec && rec["Return %"] !== null && rec["Return %"] !== undefined ? Number(rec["Return %"]) : 0;
    const rising = d5 !== null && d50 !== null && d5 >= d50 * 1.05;
    const fading = d5 !== null && d50 !== null && d5 < d50 * 0.95;
    let tag = "Steady";
    let cls = "";
    if (d20 !== null && d20 < 30) { tag = "Low Churn"; cls = "negative"; }
    else if (((d20 !== null && d20 >= 45) || dToday >= 50) && retNum < -2) { tag = "Dist?"; cls = "amber-txt"; }
    else if (d20 !== null && d20 >= 45 && rising) { tag = "Strong ↑"; cls = "positive"; }
    else if (d20 !== null && d20 >= 45) { tag = "Strong"; cls = "positive"; }
    else if (rising) { tag = "Rising ↑"; cls = "positive"; }
    else if (fading) { tag = "Fading ↓"; cls = ""; }
    const emaParts = [];
    if (d5 !== null) emaParts.push(`5d ${d5.toFixed(0)}%`);
    if (d20 !== null) emaParts.push(`20d ${d20.toFixed(0)}%`);
    if (d50 !== null) emaParts.push(`50d ${d50.toFixed(0)}%`);
    const subLine = emaParts.length ? `<div class="tech-cell-sub">${emaParts.join(" · ")}</div>` : "";
    cells.push(`<div class="tech-cell"><div class="tech-cell-label">Delivery %</div><div class="tech-cell-val ${cls}">${dToday.toFixed(0)}% · ${tag}</div>${subLine}</div>`);
  }
  const tInfo = tech ? _formatTurnoverInfo(tech.Avg_Turnover_Cr, tech.Vol_Ratio_7d_30d) : null;
  if (tInfo) {
    const subLine = tInfo.subStr ? `<div class="tech-cell-sub">${tInfo.subStr}</div>` : "";
    cells.push(`<div class="tech-cell"><div class="tech-cell-label">Avg Turnover</div><div class="tech-cell-val ${tInfo.cls}">${tInfo.valStr} · ${tInfo.tag}</div>${subLine}</div>`);
  }

  if (!cells.length) return "";

  let bottomRow = "";
  if (isLiveOnly || !rec) {
    bottomRow = `<div class="arch-check-row" style="color:var(--text-secondary);">Live Technical Health · no active signal in last 12M</div>`;
  } else {
    const s2Ok = Number(s2Val) === 1;
    const whOk = whVal !== null && Number(whVal) >= -15;
    const e20Ok = e20Val !== null && Number(e20Val) >= -2 && Number(e20Val) <= 8;
    const ageOk = rec.Days_Since_Signal !== null && rec.Days_Since_Signal !== undefined && Number(rec.Days_Since_Signal) <= 45;
    const passCnt = [s2Ok, whOk, e20Ok, ageOk].filter(Boolean).length;
    const missing = [];
    if (!s2Ok) missing.push("Stage-2 ✓");
    if (!whOk) missing.push("within 15% of 52WH");
    if (!e20Ok) missing.push("-2%..+8% vs 20EMA");
    if (!ageOk) missing.push("signal ≤45d");

    bottomRow = Number(rec.Archetype_Match) === 1
      ? `<div class="arch-check-row"><span class="archetype-badge">🎯 Big-Winner Archetype (4/4 criteria met)</span></div>`
      : `<div class="arch-check-row" style="color:var(--text-secondary);">Archetype check: <strong>${passCnt}/4</strong> — needs: ${missing.join(", ")}</div>`;
  }

  return `
    <div class="tech-health-box">
      <div class="tech-health-grid">${cells.join("")}</div>
      ${bottomRow}
    </div>
  `;
}

function updatePositionCalculator(entry, sl, t1, heldVal = 0, trailPct = 15, isHighConviction = false) {
  const capRaw = String(document.getElementById("calcCapital")?.value || "5000000").replace(/[^0-9.]/g, "");
  const lossRaw = String(document.getElementById("calcMaxLoss")?.value || "18000").replace(/[^0-9.]/g, "");
  const cap = Math.max(10000, parseFloat(capRaw) || 5000000);
  const maxLossRs = Math.max(100, parseFloat(lossRaw) || 18000);
  const out = document.getElementById("calcOutput");
  if (!out) return;

  const pilotPct = isHighConviction ? 5.0 : 3.0;
  const pyrAddRs = cap * 0.025;
  const hardCapRs = cap * 0.08;
  const riskPerShare = Math.max(0.01, entry - sl);
  const qtyByRisk = Math.floor(maxLossRs / riskPerShare);
  const roomRs = Math.max(0, hardCapRs - heldVal);
  const qtyByCap = entry > 0 ? Math.floor(roomRs / entry) : qtyByRisk;
  const capped = qtyByCap >= 0 && qtyByCap < qtyByRisk;
  const qty = Math.max(0, Math.min(qtyByRisk, qtyByCap));

  const invested = qty * entry;
  const allocPct = cap > 0 ? (invested / cap) * 100 : 0;
  const actualLoss = qty * (entry - sl);
  const riskPctCap = cap > 0 ? (actualLoss / cap) * 100 : 0;
  const t1Profit = qty * Math.max(0, t1 - entry);
  const survivalTrades = maxLossRs > 0 ? Math.floor((cap * 0.14) / maxLossRs) : 0;

  out.innerHTML = `
    <div>Buy <strong>${qty} shares</strong> (<strong>${_fmtRs(invested)}</strong> · ${allocPct.toFixed(1)}% of cap${capped ? ", capped at 8%" : ""})</div>
    <div style="margin-top:3px;">Max Loss: <span class="negative">-${_fmtRs(actualLoss)}</span> (${riskPctCap.toFixed(2)}% of cap) • At T1: <span class="positive">+${_fmtRs(t1Profit)}</span></div>
    <div style="margin-top:3px;color:var(--text-secondary);font-size:11px;">Survival cushion: <strong>${survivalTrades} consecutive full SLs</strong> before -14% portfolio drawdown</div>
    ${entry > 0 && t1 > entry ? (heldVal > 0
      ? `<div style="margin-top:3px;color:var(--text-secondary);font-size:11px;">Add-on Plan: Held <strong>${_fmtRs(heldVal)}</strong> &rarr; Add +2.5% (<strong>${_fmtRs(pyrAddRs)}</strong>) at +6% / +14% (max 8% / <strong>${_fmtRs(hardCapRs)}</strong>, &le;4 core winners) &rarr; Book 40% at T1 (<strong>${_fmtRs(t1)}</strong>) &amp; Trail ${fmtPct(trailPct)}.</div>`
      : `<div style="margin-top:3px;color:var(--text-secondary);font-size:11px;">Plan: ${pilotPct.toFixed(0)}% Pilot (<strong>${_fmtRs(invested)}</strong>) &rarr; Pyramid #1 (+2.5% / <strong>${_fmtRs(pyrAddRs)}</strong>) at +6% (<strong>${_fmtRs(entry * 1.06)}</strong>) &rarr; Pyramid #2 (+2.5%) at +14% (max 8% / <strong>${_fmtRs(hardCapRs)}</strong>, &le;4 core winners) &rarr; Book 40% at T1 (<strong>${_fmtRs(t1)}</strong>) &amp; Trail ${fmtPct(trailPct)}.</div>`
    ) : ""}
  `;
  out.dataset.qty = String(qty);
  out.dataset.entry = String(entry);
}

function quickAddFromDrawer(symbol, btn) {
  const out = document.getElementById("calcOutput");
  const qty = parseFloat(out?.dataset?.qty || "1");
  const price = parseFloat(out?.dataset?.entry || "0");
  if (!symbol || isNaN(qty) || isNaN(price) || qty <= 0 || price <= 0) return;

  if (window.PortfolioEngine) {
    const clean = window.PortfolioEngine.cleanSymbol(symbol);
    const dt = new Date().toISOString().slice(0, 10);
    window.PortfolioEngine.mergeTrades([{ id: `${clean}|${dt}|buy|${qty}|${price}`, symbol: clean, date: dt, type: "buy", qty, price }]);
  }
  if (btn) {
    btn.textContent = "✓ Added to Portfolio";
    setTimeout(() => { btn.textContent = "+ Add to My Portfolio"; }, 1800);
  }
  if (dbLoaded && activeView === "recommendations") renderRecommendations();
  if (activeView === "portfolio") renderPortfolioView();
}

async function generateStockReport(symbol) {
  if (window.ensureSignalsLoaded) await window.ensureSignalsLoaded();
  let newsItems = [];
  if (window.StockDB && typeof window.StockDB.loadNews === "function") {
    try {
      const payload = await window.StockDB.loadNews();
      newsItems = Array.isArray(payload && payload.items) ? payload.items : [];
    } catch {}
  }

  const rec = cachedRecommendations.find(r => r.Symbol === symbol);
  const allSigs = (window.getAllSignalsRows ? window.getAllSignalsRows() : []).filter(r => r.Symbol === symbol);
  const snap = window.PortfolioEngine
    ? window.PortfolioEngine.getSymbolSnapshot(symbol, cachedRecommendations, cachedPriceMap, cachedSectors)
    : null;
  const curPrice = cachedPriceMap[symbol]
    || (rec ? Number(rec["Current Price"]) : null)
    || (snap && snap.active ? snap.active.CurrentPrice : null)
    || (snap && snap.closed ? snap.closed.currentPrice : null);
  const company = (rec && rec["Company Name"]) || (allSigs[0] && allSigs[0]["Company Name"]) || symbol;
  const todayStr = new Date().toLocaleDateString("en-IN", { day: "2-digit", month: "short", year: "numeric" });

  // Header metadata: Sector + Market Pulse verdict + Fundamentals
  const secPair = cachedSectors[symbol];
  const secParts = [];
  if (secPair && (secPair[0] || secPair[1])) {
    if (secPair[0]) secParts.push(secPair[0]);
    if (secPair[1]) {
      const pulseEntry = (cachedMarketPulse || []).find(m => m.Index_Name === secPair[1]);
      const verdict = pulseEntry && pulseEntry.Verdict ? pulseEntry.Verdict : "";
      secParts.push(verdict ? `${secPair[1]} (${verdict})` : secPair[1]);
    }
  }
  const f = cachedFundamentals[symbol];
  const fundParts = [];
  if (Array.isArray(f)) {
    const [capTier, mcapCr, pe, pb, debtPct] = f;
    if (capTier) fundParts.push(String(capTier));
    if (mcapCr != null && Number(mcapCr) > 0) {
      const v = Number(mcapCr);
      if (v >= 100000) fundParts.push(`₹${(v / 100000).toFixed(1)}L Cr`);
      else if (v >= 1000) fundParts.push(`₹${(v / 1000).toFixed(1)}K Cr`);
      else fundParts.push(`₹${Math.round(v)} Cr`);
    }
    if (pe != null && Number(pe) > 0) fundParts.push(`P/E ${Math.round(Number(pe))}`);
    if (pb != null && Number(pb) > 0) fundParts.push(`P/B ${Number(pb).toFixed(1)}`);
    if (debtPct != null && Number(debtPct) >= 0) fundParts.push(`Debt ${Math.round(Number(debtPct))}%`);
  }
  const isWatchlisted = getWatchlist().has(symbol);
  const isHeld = Boolean(snap && snap.active);
  const isSoldOff = !isHeld && Boolean(snap && snap.closed);
  const statusTags = [];
  if (isHeld) statusTags.push('<span class="tag tag-blue">In Portfolio</span>');
  else if (isSoldOff) statusTags.push('<span class="tag">Previously Sold Off</span>');
  if (isWatchlisted) statusTags.push('<span class="tag tag-blue">Watchlisted</span>');
  const metaLinesHtml = [
    statusTags.length ? `<div class="sub-meta" style="margin-top:4px;display:flex;gap:6px;flex-wrap:wrap;">${statusTags.join("")}</div>` : "",
    secParts.length ? `<div class="sub-meta">${_escHtml(secParts.join(" · "))}</div>` : "",
    fundParts.length ? `<div class="sub-meta">${_escHtml(fundParts.join(" · "))}</div>` : ""
  ].join("");

  let planHtml = "<p>No active signal in the last 12 months.</p>";
  let techHtml = "";
  let horizonHtml = "";
  let portfolioHtml = "";
  let sizingHtml = "";

  if (rec) {
    const p = projectRowForHorizon(rec, recState.horizon === "BEST" ? "BEST" : recState.horizon);
    planHtml = `
      <table>
        <tr><th>Action</th><td><strong>${p._Action}</strong> (${p._Status})</td><th>Best Horizon</th><td>${p._ViewHorizon} (Max Hold ${p._MaxHold}d)</td></tr>
        <tr><th>Score</th><td>${p._Score} / 100</td><th>Win Probability</th><td>${fmtPct(rec.Prob_Profit_Pct)}</td></tr>
        <tr><th>Signal Date</th><td>${_fmtDate(rec["Signal Date"])} (${rec["Signal Type"]})</td><th>Size Hint</th><td>${rec.Position_Size_Hint || "-"}</td></tr>
        <tr><th>Entry Zone</th><td>₹${p._EntryZone}</td><th>Current Price</th><td>${curPrice ? _fmtRs(curPrice) : "-"} (${fmtPct(rec["Return %"], true)})</td></tr>
        <tr><th>Target 1 (GTT)</th><td>₹${fmtInt(p._Target1)} (${fmtPct(p._ExpProfitPct, true)})</td><th>Stop-Loss (GTT)</th><td>₹${fmtInt(p._StopLoss)} (${fmtPct(p._ExpLossPct)})</td></tr>
        <tr><th>Trailing Stop</th><td>${fmtPct(p._TrailPct)}</td><th>Risk : Reward</th><td>${p._RR}</td></tr>
        <tr><th>Exp Net Return</th><td>${fmtPct(p._ExpNet, true)}</td><th>Action Guidance</th><td>${_getStatusGuidance(rec, p, snap).text}</td></tr>
      </table>
    `;

    // Technical Health & Archetype check (synced with drawer)
    const techSnap = _getTechnicalSnapshot(symbol);
    const pickTech = (field) => {
      if (rec[field] !== null && rec[field] !== undefined) return rec[field];
      if (techSnap && techSnap[field] !== null && techSnap[field] !== undefined) return techSnap[field];
      return null;
    };
    const techPairs = [];
    const s2v = pickTech("Stage2_Trend");
    if (s2v !== null) techPairs.push(["Stage-2 Trend", Number(s2v) === 1 ? "Uptrend ✓" : "Not Stage-2 ✗"]);
    const whv = pickTech("Pct_From_52WH");
    if (whv !== null) {
      const v = Number(whv);
      const tag = v >= -10 ? "Leader" : (v < -25 ? "Laggard" : "Mid");
      techPairs.push(["vs 52W High", `${fmtPct(v, true)} · ${tag}`]);
    }
    const e20v = pickTech("Pct_Above_EMA20");
    if (e20v !== null) {
      const e = Number(e20v);
      const tag = e > 8 ? "Stretched" : (e < -2 ? "Below" : "Tight");
      techPairs.push(["vs 20 EMA", `${fmtPct(e, true)} · ${tag}`]);
    }
    const adv = pickTech("AD_Trend_Up");
    if (adv !== null) techPairs.push(["A/D Flow", Number(adv) === 1 ? "Accumulating ↑" : "Distributing ↓"]);
    const r50v = pickTech("Live_RSI50");
    if (r50v !== null) {
      const r50 = Number(r50v);
      techPairs.push(["Wilder RSI 50", `${r50.toFixed(1)} · ${r50 >= 50 ? "Bullish" : "Weak"}`]);
    }
    const vcrv = pickTech("VCR_10_50");
    if (vcrv !== null) {
      const vcr = Number(vcrv);
      const tag = vcr <= 0.85 ? "Tight" : (vcr > 1.1 ? "Loose" : "Normal");
      techPairs.push(["Base VCR (10/50)", `${vcr.toFixed(2)} · ${tag}`]);
    }
    const delivv = pickTech("Delivery_Pct");
    if (delivv !== null) {
      const dToday = Number(delivv);
      const d5r = pickTech("Deliv_EMA5");
      const d20r = pickTech("Deliv_EMA20");
      const d50r = pickTech("Deliv_EMA50");
      const d5 = d5r !== null ? Number(d5r) : null;
      const d20 = d20r !== null ? Number(d20r) : null;
      const d50 = d50r !== null ? Number(d50r) : null;
      const retNum = rec["Return %"] !== null && rec["Return %"] !== undefined ? Number(rec["Return %"]) : 0;
      const rising = d5 !== null && d50 !== null && d5 >= d50 * 1.05;
      const fading = d5 !== null && d50 !== null && d5 < d50 * 0.95;
      let tag = "Steady";
      if (d20 !== null && d20 < 30) tag = "Low Churn";
      else if (((d20 !== null && d20 >= 45) || dToday >= 50) && retNum < -2) tag = "Dist?";
      else if (d20 !== null && d20 >= 45 && rising) tag = "Strong ↑";
      else if (d20 !== null && d20 >= 45) tag = "Strong";
      else if (rising) tag = "Rising ↑";
      else if (fading) tag = "Fading ↓";
      const emaParts = [];
      if (d5 !== null) emaParts.push(`5d ${d5.toFixed(0)}%`);
      if (d20 !== null) emaParts.push(`20d ${d20.toFixed(0)}%`);
      if (d50 !== null) emaParts.push(`50d ${d50.toFixed(0)}%`);
      techPairs.push(["Delivery %", `${dToday.toFixed(0)}% · ${tag}${emaParts.length ? ` (${emaParts.join(" · ")})` : ""}`]);
    }
    const tInfo = techSnap ? _formatTurnoverInfo(techSnap.Avg_Turnover_Cr, techSnap.Vol_Ratio_7d_30d) : null;
    if (tInfo) {
      techPairs.push(["Avg Turnover", `${tInfo.valStr} · ${tInfo.tag}${tInfo.subStr ? ` (${tInfo.subStr})` : ""}`]);
    }
    const s2Ok = Number(s2v) === 1;
    const whOk = whv !== null && Number(whv) >= -15;
    const e20Ok = e20v !== null && Number(e20v) >= -2 && Number(e20v) <= 8;
    const ageOk = rec.Days_Since_Signal !== null && rec.Days_Since_Signal !== undefined && Number(rec.Days_Since_Signal) <= 45;
    const passCnt = [s2Ok, whOk, e20Ok, ageOk].filter(Boolean).length;
    const missing = [];
    if (!s2Ok) missing.push("Stage-2 ✓");
    if (!whOk) missing.push("within 15% of 52WH");
    if (!e20Ok) missing.push("-2%..+8% vs 20EMA");
    if (!ageOk) missing.push("signal ≤45d");
    const archText = Number(rec.Archetype_Match) === 1
      ? "🎯 Big-Winner Archetype (4/4 criteria met)"
      : `Archetype check: ${passCnt}/4 — needs: ${missing.join(", ")}`;
    const flagsLine = [
      rec.Sequence_Tag ? `Sequence: ${rec.Sequence_Tag}` : "",
      Number(rec.Climax_Warning) === 1 ? "⚠️ Climax Reversal Warning" : ""
    ].filter(Boolean).join(" · ");

    if (techPairs.length) {
      const rows = [];
      for (let i = 0; i < techPairs.length; i += 2) {
        const a = techPairs[i];
        const b = techPairs[i + 1];
        rows.push(`<tr><th>${a[0]}</th><td>${a[1]}</td>${b ? `<th>${b[0]}</th><td>${b[1]}</td>` : "<th></th><td></td>"}</tr>`);
      }
      techHtml = `
        <h3>Technical Health</h3>
        <table>${rows.join("")}</table>
        <p style="margin:4px 0 8px;"><strong>${archText}</strong>${flagsLine ? ` &nbsp;|&nbsp; ${flagsLine}` : ""}</p>
      `;
    }

    const bestH = rec.Best_Horizon || "6M";
    horizonHtml = `
      <h3>Multi-Horizon Comparison</h3>
      <table>
        <thead><tr><th>Horizon</th><th>Score</th><th>Action</th><th>Status</th><th>Target 1 ₹</th><th>Stop-Loss ₹</th><th>Exp Net %</th></tr></thead>
        <tbody>
          ${["1M", "3M", "6M"].map(hk => {
            const ph = projectRowForHorizon(rec, hk);
            return `<tr><td><strong>${hk}${hk === bestH ? " ★" : ""}</strong></td><td>${ph._Score}</td><td>${ph._Action}</td><td>${ph._Status}</td><td>₹${fmtInt(ph._Target1)}</td><td>₹${fmtInt(ph._StopLoss)}</td><td>${fmtPct(ph._ExpNet, true)}</td></tr>`;
          }).join("")}
        </tbody>
      </table>
    `;
  } else {
    const techSnap = _getTechnicalSnapshot(symbol);
    if (techSnap) {
      const techPairs = [];
      if (techSnap.Stage2_Trend !== null && techSnap.Stage2_Trend !== undefined) {
        techPairs.push(["Stage-2 Trend", Number(techSnap.Stage2_Trend) === 1 ? "Uptrend ✓" : "Not Stage-2 ✗"]);
      }
      if (techSnap.Pct_From_52WH !== null && techSnap.Pct_From_52WH !== undefined) {
        const v = Number(techSnap.Pct_From_52WH);
        const tag = v >= -10 ? "Leader" : (v < -25 ? "Laggard" : "Mid");
        techPairs.push(["vs 52W High", `${fmtPct(v, true)} · ${tag}`]);
      }
      if (techSnap.Pct_Above_EMA20 !== null && techSnap.Pct_Above_EMA20 !== undefined) {
        const e = Number(techSnap.Pct_Above_EMA20);
        const tag = e > 8 ? "Stretched" : (e < -2 ? "Below" : "Tight");
        techPairs.push(["vs 20 EMA", `${fmtPct(e, true)} · ${tag}`]);
      }
      if (techSnap.AD_Trend_Up !== null && techSnap.AD_Trend_Up !== undefined) {
        techPairs.push(["A/D Flow", Number(techSnap.AD_Trend_Up) === 1 ? "Accumulating ↑" : "Distributing ↓"]);
      }
      if (techSnap.Live_RSI50 !== null && techSnap.Live_RSI50 !== undefined) {
        const r50 = Number(techSnap.Live_RSI50);
        techPairs.push(["Wilder RSI 50", `${r50.toFixed(1)} · ${r50 >= 50 ? "Bullish" : "Weak"}`]);
      }
      if (techSnap.VCR_10_50 !== null && techSnap.VCR_10_50 !== undefined) {
        const vcr = Number(techSnap.VCR_10_50);
        const tag = vcr <= 0.85 ? "Tight" : (vcr > 1.1 ? "Loose" : "Normal");
        techPairs.push(["Base VCR (10/50)", `${vcr.toFixed(2)} · ${tag}`]);
      }
      if (techSnap.Delivery_Pct !== null && techSnap.Delivery_Pct !== undefined) {
        const dToday = Number(techSnap.Delivery_Pct);
        const emaParts = [];
        if (techSnap.Deliv_EMA5 !== null && techSnap.Deliv_EMA5 !== undefined) emaParts.push(`5d ${Number(techSnap.Deliv_EMA5).toFixed(0)}%`);
        if (techSnap.Deliv_EMA20 !== null && techSnap.Deliv_EMA20 !== undefined) emaParts.push(`20d ${Number(techSnap.Deliv_EMA20).toFixed(0)}%`);
        if (techSnap.Deliv_EMA50 !== null && techSnap.Deliv_EMA50 !== undefined) emaParts.push(`50d ${Number(techSnap.Deliv_EMA50).toFixed(0)}%`);
        techPairs.push(["Delivery %", `${dToday.toFixed(0)}%${emaParts.length ? ` (${emaParts.join(" · ")})` : ""}`]);
      }
      const tInfo = _formatTurnoverInfo(techSnap.Avg_Turnover_Cr, techSnap.Vol_Ratio_7d_30d);
      if (tInfo) {
        techPairs.push(["Avg Turnover", `${tInfo.valStr} · ${tInfo.tag}${tInfo.subStr ? ` (${tInfo.subStr})` : ""}`]);
      }
      if (techPairs.length) {
        const rows = [];
        for (let i = 0; i < techPairs.length; i += 2) {
          const a = techPairs[i];
          const b = techPairs[i + 1];
          rows.push(`<tr><th>${a[0]}</th><td>${a[1]}</td>${b ? `<th>${b[0]}</th><td>${b[1]}</td>` : "<th></th><td></td>"}</tr>`);
        }
        techHtml = `<h3>Technical Health (Live)</h3><table>${rows.join("")}</table>`;
      }
    }
  }

  if (snap && snap.hasPosition) {
    const a = snap.active;
    const c = snap.closed;
    const groupedTx = Array.isArray(snap.groupedTransactions) ? snap.groupedTransactions.slice(0, 15) : [];
    const pastTxTableHtml = groupedTx.length ? `
      <h4 style="margin:10px 0 6px;font-size:12px;color:#334155;">Past Transactions (${groupedTx.length} grouped)</h4>
      <table>
        <thead><tr><th>Date</th><th>Type</th><th>Qty</th><th>Avg ₹</th><th>Value ₹</th></tr></thead>
        <tbody>
          ${groupedTx.map(t => `<tr><td>${_fmtDate(t.date)}</td><td><strong>${t.type === "buy" ? "BUY" : "SELL"}</strong></td><td>${t.qty}${t.fills > 1 ? ` (${t.fills})` : ""}</td><td>₹${fmtInt(t.avgPrice)}</td><td>${_fmtRs(t.totalValue)}</td></tr>`).join("")}
        </tbody>
      </table>
    ` : "";
    portfolioHtml = `
      <h3>Portfolio Position</h3>
      <table>
        <tr>
          <th>Net Stock P&amp;L</th><td><strong>${_fmtSignedRs(snap.netPnl)}</strong></td>
          <th>Unrealized</th><td>${a && a.PnlRs !== null ? `${_fmtSignedRs(a.PnlRs)} (${fmtPct(a.PnlPct, true)})` : "-"}</td>
          <th>Realized</th><td>${c ? `${_fmtSignedRs(c.realizedPnl)} (${fmtPct(c.realizedPct, true)})` : "-"}</td>
          <th>Dividends</th><td>${snap.dividends > 0 ? _fmtSignedRs(snap.dividends) : "₹0"}</td>
        </tr>
      </table>
      ${a ? `
        <table>
          <tr><th>Active Verdict</th><td><strong>${_escHtml(a.Action)}</strong> (${_escHtml(a.Status)})</td><th>Mode / Hold</th><td>${_escHtml(a.Mode)} • ${_escHtml(a.HoldRemaining)}</td></tr>
          <tr><th>Qty &amp; Avg Buy</th><td>${a.Qty} sh @ ${_fmtRs(a.AvgBuy)} (Cost ${_fmtRs(a.Invested)})</td><th>Current Price</th><td>${a.HasLtp ? `${_fmtRs(a.CurrentPrice)} (${_escHtml(snap.priceSource)})` : "No LTP"} • Wt ${fmtPct(a.WeightPct)}</td></tr>
          <tr><th>Target 1 / SL</th><td>T1 ${_fmtRs(a.Target1)} • SL ${_fmtRs(a.StopLoss)}</td><th>Reasoning</th><td>${_escHtml(a.ExecHint)}</td></tr>
        </table>
      ` : ""}
      ${c ? `<p><strong>Sold-Off History:</strong> Sold ${Number(c.qtySold.toFixed(2))} sh @ ${_fmtRs(c.avgExit)} (Buy ${_fmtRs(c.avgBuy)}) • Realized ${_fmtSignedRs(c.realizedPnl)} (${fmtPct(c.realizedPct, true)}) • ${c.holdDays}d held${c.postExitPct !== null ? ` • Post-Exit: ${_escHtml(c.postExitLabel)} (${fmtPct(c.postExitPct, true)})` : ""}</p>` : ""}
      ${pastTxTableHtml}
    `;
  }

  const pForCalc = rec ? projectRowForHorizon(rec, recState.horizon === "BEST" ? "BEST" : recState.horizon) : null;
  const calcEntry = Number(curPrice || (pForCalc && pForCalc["Signal Price"]) || (snap?.active?.AvgBuy) || 0);
  const calcSl = Number((pForCalc && pForCalc._StopLoss) || (snap?.active?.StopLoss) || 0);
  const calcT1 = Number((pForCalc && pForCalc._Target1) || (snap?.active?.Target1) || 0);
  const calcTrail = pForCalc ? pForCalc._TrailPct : 15;

  if (calcEntry > 0 && calcSl > 0 && calcEntry > calcSl) {
    const capRaw = String(document.getElementById("calcCapital")?.value || String(snap?.capital || 5000000)).replace(/[^0-9.]/g, "");
    const cap = Math.max(10000, parseFloat(capRaw) || 5000000);
    const isHighConv = Boolean((pForCalc && pForCalc._Action === "STRONG BUY") || (rec && Number(rec.Archetype_Match) === 1));
    const pilotPct = isHighConv ? 5.0 : 3.0;
    const slFrac = Math.max(0.05, (calcEntry - calcSl) / calcEntry);
    const defaultMaxLoss = Math.round(cap * (pilotPct / 100) * slFrac);
    const lossRaw = String(document.getElementById("calcMaxLoss")?.value || String(defaultMaxLoss)).replace(/[^0-9.]/g, "");
    const maxLossRs = Math.max(100, parseFloat(lossRaw) || defaultMaxLoss);
    const heldVal = snap?.active ? snap.active.CurrentValue : 0;
    const pyrAddRs = cap * 0.025;
    const hardCapRs = cap * 0.08;
    const qtyByRisk = Math.floor(maxLossRs / Math.max(0.01, calcEntry - calcSl));
    const qtyByCap = Math.floor(Math.max(0, hardCapRs - heldVal) / calcEntry);
    const qty = Math.max(0, Math.min(qtyByRisk, qtyByCap));
    const survival = Math.floor((cap * 0.14) / maxLossRs);
    const capped = qtyByCap >= 0 && qtyByCap < qtyByRisk;
    const planLine = calcT1 > calcEntry
      ? (heldVal > 0
        ? `Add-on Plan: Held <strong>${_fmtRs(heldVal)}</strong> &rarr; Add +2.5% (<strong>${_fmtRs(pyrAddRs)}</strong>) at +6% / +14% (max 8% / <strong>${_fmtRs(hardCapRs)}</strong>, &le;4 core winners) &rarr; Book 40% at T1 (<strong>${_fmtRs(calcT1)}</strong>) &amp; Trail ${fmtPct(calcTrail)}.`
        : `Plan: ${pilotPct.toFixed(0)}% Pilot (<strong>${_fmtRs(qty * calcEntry)}</strong>) &rarr; Pyramid #1 (+2.5% / <strong>${_fmtRs(pyrAddRs)}</strong>) at +6% (<strong>${_fmtRs(calcEntry * 1.06)}</strong>) &rarr; Pyramid #2 (+2.5%) at +14% (max 8% / <strong>${_fmtRs(hardCapRs)}</strong>, &le;4 core winners) &rarr; Book 40% at T1 (<strong>${_fmtRs(calcT1)}</strong>) &amp; Trail ${fmtPct(calcTrail)}.`)
      : "";

    sizingHtml = `
      <h3>Risk Calculator (Capital ${_fmtRs(cap)} • ${pilotPct.toFixed(0)}% Pilot • Cap 8% • Max Loss ${_fmtRs(maxLossRs)}/trade)</h3>
      <p>Suggested Qty: <strong>${qty} shares</strong> • Investment: <strong>${_fmtRs(qty * calcEntry)}</strong> (${((qty * calcEntry / cap) * 100).toFixed(1)}% of cap${capped ? ", capped at 8%" : ""}) • Max Loss at SL: <strong>-${_fmtRs(qty * (calcEntry - calcSl))}</strong> • Profit at T1: <strong>+${_fmtRs(qty * Math.max(0, calcT1 - calcEntry))}</strong> • Survival Cushion: <strong>${survival} consecutive full SLs</strong> before -14% drawdown.</p>
      ${planLine ? `<p style="font-size:12px;color:#334155;">${planLine}</p>` : ""}
    `;
  }

  const sigSummary = _computeSignalSummary(allSigs);
  const histHtml = allSigs.length ? `
    <h3>Past Signals</h3>
    <p>${sigSummary.count} historical signal(s)${sigSummary.avg1M !== null ? ` • Avg 1M Best: <strong>${fmtPct(sigSummary.avg1M, true)}</strong>` : ""}${sigSummary.avg3M !== null ? ` • Avg 3M Best: <strong>${fmtPct(sigSummary.avg3M, true)}</strong>` : ""}</p>
    <table>
      <thead><tr><th>Date</th><th>Signal Type</th><th>Signal ₹</th><th>Current %</th><th>1M Best %</th><th>3M Best %</th><th>Max DD %</th></tr></thead>
      <tbody>
        ${allSigs.slice(0, 12).map(s => `<tr><td>${_fmtDate(s["Signal Date"])}</td><td>${s["Signal Type"]}</td><td>₹${s["Signal Price"] ?? "-"}</td><td>${s["Current Return %"] ?? "-"}</td><td>${s["1M Best %"] ?? "-"}</td><td>${s["3M Best %"] ?? "-"}</td><td>${s["Max Drawdown %"] ?? "-"}</td></tr>`).join("")}
      </tbody>
    </table>
  ` : "";

  const matchedNews = newsItems
    .filter(it => Array.isArray(it.syms) && it.syms.includes(symbol))
    .slice(0, 5);
  const newsHtml = matchedNews.length ? `
    <h3>Recent News &amp; Filings (${matchedNews.length})</h3>
    <table>
      <thead><tr><th>Source</th><th>Published</th><th>Headline</th><th>Link</th></tr></thead>
      <tbody>
        ${matchedNews.map(it => {
          const dtStr = it.p ? new Date(it.p).toLocaleDateString("en-IN", { day: "2-digit", month: "short" }) : "-";
          const catsArr = Array.isArray(it.cat) ? it.cat.map(c => (c === "SMART_MONEY" && it.side ? `SMART_MONEY · ${it.side}` : c)) : [];
          const cats = catsArr.length ? ` [${catsArr.join(", ")}]` : "";
          const safeU = _safeHttpUrl(it.u);
          const linkCell = safeU
            ? `<a href="${_escHtml(safeU)}" target="_blank" rel="noopener noreferrer">Open ↗</a>`
            : "-";
          return `<tr><td>${_escHtml(it.s || (it.k === "filing" ? "NSE Filing" : "News"))}</td><td>${_escHtml(dtStr)}</td><td>${_escHtml((it.t || "") + cats)}</td><td style="white-space:nowrap;">${linkCell}</td></tr>`;
        }).join("")}
      </tbody>
    </table>
  ` : "";

  let notesAlertsHtml = "";
  if (window.UserState) {
    const uNote = typeof window.UserState.getNote === "function" ? window.UserState.getNote(symbol) : null;
    const uAlerts = typeof window.UserState.getAlerts === "function"
      ? window.UserState.getAlerts(symbol).filter(a => a.status !== "DONE")
      : [];
    if (uNote || uAlerts.length) {
      const noteBlock = uNote ? `
        <p style="margin:6px 0 8px;">
          ${uNote.tag ? `<span class="tag tag-blue">${_escHtml(uNote.tag)}</span> ` : ""}
          ${uNote.updatedAt ? `<span class="sub-meta">Updated ${_escHtml(_fmtBackupTime(uNote.updatedAt))}</span><br>` : ""}
          <span style="white-space:pre-wrap;">${_escHtml(uNote.text || "")}</span>
        </p>
      ` : "";
      const alertsBlock = uAlerts.length ? `
        <table>
          <thead><tr><th>Condition</th><th>Target ₹</th><th>Repeat</th><th>Status</th><th>Note</th></tr></thead>
          <tbody>
            ${uAlerts.map(al => `<tr><td>${_escHtml(al.condition)}</td><td>₹${fmtInt(al.price)}</td><td>${_escHtml(al.repeat || "ONCE")}</td><td><strong>${_escHtml(al.status)}</strong></td><td>${_escHtml(al.note || "-")}</td></tr>`).join("")}
          </tbody>
        </table>
      ` : "";
      notesAlertsHtml = `<h3>Personal Notes &amp; Price Alerts</h3>${noteBlock}${alertsBlock}`;
    }
  }

  const kiteToken = cachedKiteMap[symbol];
  const refLinks = [
    `<a href="https://www.tradingview.com/chart/?symbol=NSE%3A${encodeURIComponent(symbol)}" target="_blank" rel="noopener noreferrer">TradingView ↗</a>`,
    `<a href="https://www.screener.in/company/${encodeURIComponent(symbol)}/" target="_blank" rel="noopener noreferrer">Screener.in ↗</a>`,
    kiteToken ? `<a href="https://kite.zerodha.com/chart/ext/tvc/NSE/${encodeURIComponent(symbol)}/${encodeURIComponent(kiteToken)}" target="_blank" rel="noopener noreferrer">Zerodha Kite ↗</a>` : ""
  ].filter(Boolean).join(" &nbsp;·&nbsp; ");

  const safeSym = _escHtml(symbol);
  const safeComp = _escHtml(company);
  const win = window.open("", "_blank");
  if (!win) return;
  win.document.write(`<!DOCTYPE html><html><head><title>${safeSym} — StockSignals Report</title>
    <style>
      body { font-family: system-ui, -apple-system, sans-serif; color: #111; max-width: 820px; margin: 24px auto; padding: 0 16px; font-size: 13px; }
      .top { display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 2px solid #0f172a; padding-bottom: 10px; margin-bottom: 16px; }
      h1 { margin: 0; font-size: 22px; }
      .sub-meta { font-size: 11.5px; color: #475569; margin-top: 2px; }
      .tag { display: inline-block; padding: 1px 7px; border-radius: 999px; font-size: 10.5px; font-weight: 600; border: 1px solid #cbd5e1; color: #334155; background: #f8fafc; }
      .tag-blue { border-color: #93c5fd; color: #1d4ed8; background: #eff6ff; }
      h3 { margin: 18px 0 8px; font-size: 14px; text-transform: uppercase; color: #334155; }
      table { width: 100%; border-collapse: collapse; margin-bottom: 12px; }
      th, td { border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }
      th { background: #f1f5f9; font-size: 12px; }
      a { color: #2563eb; text-decoration: none; font-weight: 600; }
      a:hover { text-decoration: underline; }
      .print-btn { padding: 8px 14px; background: #2563eb; color: #fff; border: none; border-radius: 6px; cursor: pointer; font-weight: 600; }
      .ref-links { margin-top: 14px; font-size: 12px; color: #475569; }
      .disc { margin-top: 18px; padding-top: 10px; border-top: 1px solid #cbd5e1; font-size: 11px; color: #64748b; }
      @media print { .print-btn { display: none; } }
    </style></head><body>
    <div class="top">
      <div><h1>${safeSym} — ${safeComp}</h1>${metaLinesHtml}<div class="sub-meta">Generated: ${_escHtml(todayStr)}</div></div>
      <button class="print-btn" onclick="window.print()">Print / Save PDF</button>
    </div>
    <h3>Recommendation</h3>
    ${planHtml}
    ${techHtml}
    ${horizonHtml}
    ${portfolioHtml}
    ${notesAlertsHtml}
    ${histHtml}
    ${newsHtml}
    ${sizingHtml}
    <div class="ref-links"><strong>Quick Links:</strong> ${refLinks}</div>
    <div class="disc">Educational &amp; research use only. Not SEBI-registered investment advice. Verify prices and liquidity before placing orders.</div>
  </body></html>`);
  win.document.close();
}

function _buildPastSignalsHtml(allSigs, curPrice = null) {
  if (!allSigs.length) return "";
  const sum = _computeSignalSummary(allSigs);
  const items = allSigs.slice(0, 5).map(s => {
    const dbNow = _parsePctVal(s["Current Return %"]);
    const sigP = Number(s["Signal Price"] || 0);
    const liveNow = (curPrice && sigP > 0) ? ((curPrice / sigP) - 1) * 100 : null;
    const nowVal = dbNow !== null ? dbNow : liveNow;
    const nowCls = nowVal === null ? "" : (nowVal >= 0 ? "positive" : "negative");
    const nowStr = nowVal !== null ? `<strong class="${nowCls}">${Math.round(nowVal) > 0 ? "+" : ""}${Math.round(nowVal)}%</strong>` : "-";
    return `
      <div style="display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid var(--border);font-size:12px;">
        <span><strong>${s["Signal Type"]}</strong> (${_fmtDate(s["Signal Date"])} @ ₹${s["Signal Price"] ?? "-"})</span>
        <span>Now ${nowStr} • 3M ${s["3M Best %"] ?? "-"}</span>
      </div>
    `;
  }).join("");
  return `
    <div class="drawer-section">
      <h4>Past Signals (2025+)</h4>
      <div style="font-size:11.5px;color:var(--text-secondary);margin-bottom:6px;">
        <strong>${sum.count}</strong> signal(s)${sum.avg1M !== null ? ` • Avg 1M: <strong>${fmtPct(sum.avg1M, true)}</strong>` : ""}${sum.avg3M !== null ? ` • Avg 3M: <strong>${fmtPct(sum.avg3M, true)}</strong>` : ""}
      </div>
      ${items}
    </div>
  `;
}

function openStockDrawer(rawSymbol, opts = {}) {
  const symbol = _sanitizeSymbol(rawSymbol);
  if (!symbol) return;
  drawerCurrentSymbol = symbol;
  const signalsReady = window.isSignalsLoaded ? window.isSignalsLoaded() : true;
  const rec = cachedRecommendations.find(r => r.Symbol === symbol);
  const allSigs = (window.getAllSignalsRows ? window.getAllSignalsRows() : []).filter(r => r.Symbol === symbol);
  const snap = window.PortfolioEngine
    ? window.PortfolioEngine.getSymbolSnapshot(symbol, cachedRecommendations, cachedPriceMap, cachedSectors)
    : null;
  const curPrice = cachedPriceMap[symbol]
    || (rec ? Number(rec["Current Price"]) : null)
    || (snap && snap.active ? snap.active.CurrentPrice : null)
    || (snap && snap.closed ? snap.closed.currentPrice : null);
  const company = (rec && rec["Company Name"]) || (allSigs[0] && allSigs[0]["Company Name"]) || symbol;

  const watchlist = getWatchlist();
  document.getElementById("drawerSymbol").textContent = symbol;
  const drawerCompanyEl = document.getElementById("drawerCompany");
  const fundLine = _buildFundHeaderLine(symbol);
  const secPair = cachedSectors[symbol];
  if (secPair && (secPair[0] || secPair[1])) {
    const secLabel = secPair[0] || "";
    const pulseIdx = secPair[1] || "";
    const pulseEntry = pulseIdx ? (cachedMarketPulse || []).find(m => m.Index_Name === pulseIdx) : null;
    const verdict = pulseEntry && pulseEntry.Verdict ? pulseEntry.Verdict : "";
    const vCls = verdict === "Lean In" ? "positive" : (verdict === "Avoid" ? "negative" : "");
    const parts = [];
    if (secLabel) parts.push(secLabel);
    if (pulseIdx) {
      parts.push(verdict ? `${pulseIdx} (<span class="${vCls}">${verdict}</span>)` : pulseIdx);
    }
    drawerCompanyEl.innerHTML = `${company}<div class="drawer-sector-line">${parts.join(" · ")}</div>${fundLine}`;
  } else {
    drawerCompanyEl.innerHTML = `${company}${fundLine}`;
  }

  const starBtn = document.getElementById("drawerStarBtn");
  const isStarred = watchlist.has(symbol);
  const starTip = isStarred ? "Remove from Watchlist" : "Add to Watchlist";
  starBtn.innerHTML = getWatchlistIconHtml(isStarred);
  starBtn.classList.toggle("starred", isStarred);
  starBtn.title = starTip;
  starBtn.setAttribute("aria-label", starTip);
  starBtn.setAttribute("data-sym", symbol);
  starBtn.onclick = e => toggleWatchlist(symbol, e);

  // Header badge: Engine signal + Portfolio icon if held or previously sold off
  const badgeEl = document.getElementById("drawerActionBadge");
  const isHeld = Boolean(snap && snap.active);
  const isSoldOff = !isHeld && Boolean(snap && snap.closed);
  const actionHtml = rec ? actionBadgeFormatter(rec.Action) : "";
  const heldHtml = isHeld ? PORTFOLIO_BADGE_HTML : (isSoldOff ? PORTFOLIO_SOLD_BADGE_HTML : "");
  const guardHtml = getStockGuardrailBadgesHtml(symbol);
  badgeEl.innerHTML = `${actionHtml}${heldHtml}${guardHtml}`;

  const body = document.getElementById("drawerBody");
  let html = "";

  // SECTION 1: Recommendation
  const p = rec ? projectRowForHorizon(rec, recState.horizon === "BEST" ? "BEST" : recState.horizon) : null;
  if (rec && p) {
    const dotPct = computeRangeDotPct(curPrice, p._StopLoss, p._Target1);
    const horizonsOpenAttr = snap && snap.active ? "" : " open";
    const guidance = _getStatusGuidance(rec, p, snap);
    const sigPrice = Number(rec["Signal Price"] || 0);
    const retCls = (rec["Return %"] ?? 0) >= 0 ? "positive" : "negative";
    const bestH = rec.Best_Horizon || "6M";

    html += `
      <div class="drawer-section">
        <h4>Recommendation (${rec["Signal Type"]} • ${p._ViewHorizon}${rec.Days_Since_Signal !== undefined ? ` • ${rec.Days_Since_Signal}d ago` : ""})</h4>
        <div class="card-metrics">
          <div>
            <div class="card-metric-label">Current ₹</div>
            <strong>${curPrice ? _fmtRs(curPrice) : "-"}</strong>
            ${sigPrice > 0 ? `<div style="font-size:10.5px;color:var(--text-secondary);">Sig ₹${fmtInt(sigPrice)} · <span class="${retCls}">${fmtPct(rec["Return %"], true)}</span></div>` : ""}
          </div>
          <div><div class="card-metric-label">Entry Zone</div><strong>₹${p._EntryZone}</strong></div>
          <div><div class="card-metric-label">Exp Net</div><strong class="${p._ExpNet >= 0 ? "positive" : "negative"}">${fmtPct(p._ExpNet, true)}</strong></div>
        </div>
        <div class="range-bar-wrap">
          <div class="range-bar-labels">
            <span class="negative">SL ₹${fmtInt(p._StopLoss)} (${fmtPct(p._ExpLossPct)})</span>
            <span class="positive">T1 ₹${fmtInt(p._Target1)} (${fmtPct(p._ExpProfitPct, true)})</span>
          </div>
          <div class="range-bar"><div class="range-dot" style="left:${dotPct}%"></div></div>
        </div>
        <div style="margin-top:8px;font-size:12px;color:var(--text-secondary)">
          ${statusPillFormatter(p._Status)} • Trail <strong>${fmtPct(p._TrailPct)}</strong> • R:R <strong>${p._RR}</strong> • Max Hold <strong>${p._MaxHold}d</strong>
        </div>
        <div class="drawer-guide-line ${guidance.cls}">${guidance.text}</div>
        <div style="margin-top:6px;font-size:11.5px;color:var(--text-secondary)">
          Score: <strong>${p._Score}</strong> • Win Prob: <strong>${fmtPct(rec.Prob_Profit_Pct)}</strong> • Size: <strong>${rec.Position_Size_Hint || "-"}</strong>
        </div>
        ${(rec.Sequence_Tag || Number(rec.Climax_Warning) === 1) ? `
          <div style="margin-top:6px;display:flex;flex-wrap:wrap;gap:6px;">
            ${rec.Sequence_Tag ? `<span class="seq-badge">🔁 ${rec.Sequence_Tag}</span>` : ""}
            ${Number(rec.Climax_Warning) === 1 ? `<span class="climax-badge">⚠️ Climax Reversal Warning</span>` : ""}
          </div>
        ` : ""}
        ${_buildTechnicalHealthHtml(rec, symbol, false)}
        <details style="margin-top:8px;"${horizonsOpenAttr}>
          <summary style="cursor:pointer;font-size:11.5px;font-weight:600;color:var(--text-secondary);">Timeframe Comparison (1M / 3M / 6M)</summary>
          <table class="mini-table" style="margin-top:6px;">
            <thead><tr><th>Horizon</th><th>Score</th><th>Action</th><th>Exp Net</th><th>T1 ₹</th><th>SL ₹</th></tr></thead>
            <tbody>
              ${["1M", "3M", "6M"].map(hk => {
                const ph = projectRowForHorizon(rec, hk);
                const isBestRow = hk === bestH ? ' class="best-row"' : "";
                return `<tr${isBestRow}><td><strong>${hk}${hk === bestH ? " ★" : ""}</strong></td><td>${ph._Score}</td><td>${ph._Action}</td><td class="${ph._ExpNet >= 0 ? "positive" : "negative"}">${fmtPct(ph._ExpNet, true)}</td><td>₹${fmtInt(ph._Target1)}</td><td>₹${fmtInt(ph._StopLoss)}</td></tr>`;
              }).join("")}
            </tbody>
          </table>
        </details>
      </div>
    `;
  } else {
    html += `
      <div class="drawer-section">
        <h4>Recommendation</h4>
        <div style="font-size:12px;color:var(--text-secondary);">
          No active signal in the last 12 months.
        </div>
        ${_buildTechnicalHealthHtml(null, symbol, true)}
      </div>
    `;
  }

  // SECTION 1B: Interactive TradingView Chart (placed after Recommendation, zero DB storage)
  html += `
    <details id="drawerChartDetails" class="drawer-section" open>
      <summary class="drawer-chart-summary">
        <span>Chart (<span id="drawerChartExLabel">${drawerChartExchange}</span>)</span>
        <span class="chart-header-controls">
          <span class="chart-mini-toggle">
            <button type="button" class="chart-ex-btn ${drawerChartExchange === "BSE" ? "active" : ""}" data-ex="BSE" onclick="switchDrawerChartExchange('BSE', event)">BSE</button>
            <button type="button" class="chart-ex-btn ${drawerChartExchange === "NSE" ? "active" : ""}" data-ex="NSE" onclick="switchDrawerChartExchange('NSE', event)">NSE</button>
          </span>
          <button type="button" class="chart-expand-btn" title="Expand chart fullscreen" onclick="openChartExpandModal('${symbol}', event)">⤢ Expand</button>
        </span>
      </summary>
      <div id="drawerTvChartMount" class="tv-chart-wrap"></div>
      <div class="chart-footnote">Showing BSE feed · For NSE-only stocks, open via the TradingView link below.</div>
    </details>
  `;

  // SECTION 2: Portfolio Position (when held or previously traded)
  if (snap && snap.hasPosition) {
    const a = snap.active;
    const c = snap.closed;
    const netCls = snap.netPnl >= 0 ? "positive" : "negative";
    const netParts = [
      a && a.PnlRs !== null ? `Unreal ${_fmtSignedRs(a.PnlRs)}` : "",
      c ? `Real ${_fmtSignedRs(c.realizedPnl)}` : "",
      snap.dividends > 0 ? `Div +${_fmtRs(snap.dividends)}` : ""
    ].filter(Boolean).join(" · ");

    let activeHtml = "";
    if (a) {
      const posDot = a.HasLtp ? computeRangeDotPct(a.CurrentPrice, a.StopLoss, a.Target1) : 50;
      const ltpTag = snap.priceSource === "DB" ? "DB" : (snap.priceSource === "CSV" ? "CSV" : "");
      activeHtml = `
        <div class="drawer-verdict-box">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:4px;">
            <div>${actionBadgeFormatter(a.Action)} <span style="font-size:11.5px;color:var(--text-secondary);">${a.Status}</span></div>
            <button class="link-btn" onclick="window.PortfolioEngine && window.PortfolioEngine.openEditModal('${symbol}')">Edit</button>
          </div>
          <div style="font-size:12px;color:var(--text-primary);">${a.ExecHint}</div>
        </div>
        <div class="drawer-pos-metrics">
          <div><div class="card-metric-label">Qty @ Avg</div><strong>${a.Qty} @ ₹${fmtInt(a.AvgBuy)}</strong></div>
          <div><div class="card-metric-label">Invested</div><strong>${_fmtRs(a.Invested)}</strong>${a.HasLtp ? `<div class="metric-sub">Value ${_fmtRs(a.CurrentValue)}</div>` : ""}</div>
          <div><div class="card-metric-label">Now ${ltpTag ? `(${ltpTag})` : ""}</div><strong>${a.HasLtp ? _fmtRs(a.CurrentPrice) : '<span style="color:var(--text-secondary)">No LTP</span>'}</strong></div>
          <div><div class="card-metric-label">Unreal P&amp;L</div><strong class="${a.PnlRs === null ? "" : (a.PnlRs >= 0 ? "positive" : "negative")}">${a.PnlRs !== null ? `${_fmtSignedRs(a.PnlRs)} (${fmtPct(a.PnlPct, true)})` : "-"}</strong></div>
        </div>
        ${a.HasLtp ? `
          <div class="range-bar-wrap">
            <div class="range-bar-labels">
              <span class="negative">SL ${_fmtRs(a.StopLoss)}</span>
              <span class="positive">T1 ${_fmtRs(a.Target1)}</span>
            </div>
            <div class="range-bar"><div class="range-dot" style="left:${posDot}%"></div></div>
          </div>
        ` : ""}
        <div style="margin-top:6px;font-size:11.5px;color:var(--text-secondary);">
          Weight <strong>${fmtPct(a.WeightPct)}</strong> • Mode <strong>${a.Mode}</strong> • ${a.HoldRemaining}
        </div>
      `;
    }

    const closedHtml = c ? `
      <div style="margin-top:8px;padding-top:8px;border-top:1px solid var(--border);font-size:12px;color:var(--text-secondary);">
        <strong>Sold-Off:</strong> ${Number(c.qtySold.toFixed(2))} sh @ ${_fmtRs(c.avgExit)} (Buy ${_fmtRs(c.avgBuy)}) •
        <span class="${c.realizedPnl >= 0 ? "positive" : "negative"}">${_fmtSignedRs(c.realizedPnl)} (${fmtPct(c.realizedPct, true)})</span> • ${c.holdDays}d held
        ${c.postExitPct !== null ? `• ${c.postExitLabel} (${fmtPct(c.postExitPct, true)})` : ""}
      </div>
    ` : "";

    const groupedTx = snap.groupedTransactions || [];
    const pastTxHtml = groupedTx.length ? `
      <details class="past-tx-details">
        <summary>🧾 Past Transactions (${groupedTx.length} grouped · click to open/hide)</summary>
        <div class="past-tx-wrap">
          <table class="mini-table past-tx-table">
            <thead><tr><th>Date</th><th>Type</th><th>Qty</th><th>Avg ₹</th><th>Value ₹</th></tr></thead>
            <tbody>
              ${groupedTx.map(t => {
                const isBuy = t.type === "buy";
                const fillsTip = t.fills > 1 ? ` title="${t.fills} fills merged"` : "";
                return `<tr${fillsTip}>
                  <td>${_fmtDate(t.date)}</td>
                  <td><span class="${isBuy ? "tx-pill-buy" : "tx-pill-sell"}">${isBuy ? "BUY" : "SELL"}</span></td>
                  <td>${t.qty}${t.fills > 1 ? ` <span class="tx-fills">(${t.fills})</span>` : ""}</td>
                  <td>₹${fmtInt(t.avgPrice)}</td>
                  <td>${_fmtRs(t.totalValue)}</td>
                </tr>`;
              }).join("")}
            </tbody>
          </table>
        </div>
      </details>
    ` : "";

    html += `
      <div class="drawer-section">
        <h4>Portfolio Position</h4>
        <div class="drawer-pnl-strip">
          <div><span style="font-size:11px;color:var(--text-secondary);">Total Stock P&amp;L</span><br><strong class="${netCls}" style="font-size:14px;">${_fmtSignedRs(snap.netPnl)}</strong></div>
          <div style="font-size:11.5px;color:var(--text-secondary);text-align:right;">${netParts}</div>
        </div>
        ${activeHtml}
        ${closedHtml}
        ${pastTxHtml}
      </div>
    `;
  }

  // SECTION 3: Past Signals (lazy-loaded if signals haven't been fetched yet)
  if (signalsReady) {
    html += `<div id="drawerPastSignalsSlot">${_buildPastSignalsHtml(allSigs, curPrice)}</div>`;
  } else {
    html += `<div id="drawerPastSignalsSlot"><div class="drawer-section"><h4>Past Signals (2025+)</h4><div style="font-size:12px;color:var(--text-secondary);">Loading past signals…</div></div></div>`;
    if (window.ensureSignalsLoaded) {
      window.ensureSignalsLoaded().then(rows => {
        const slot = document.getElementById("drawerPastSignalsSlot");
        const drawer = document.getElementById("stockDrawer");
        if (!slot || drawerCurrentSymbol !== symbol || !drawer?.classList.contains("open")) return;
        const symSigs = (rows || []).filter(r => r.Symbol === symbol);
        slot.innerHTML = _buildPastSignalsHtml(symSigs, curPrice);
      }).catch(() => {});
    }
  }

  // SECTION 3.5: Recent News & Filings (lazy-loaded from cached web_news.json)
  const expandNews = Boolean(opts && opts.expandNews);
  html += `<div id="drawerNewsSlot"></div>`;
  if (window.StockDB && typeof window.StockDB.loadNews === "function" && window.renderDrawerNewsHtml) {
    window.StockDB.loadNews().then(payload => {
      const slot = document.getElementById("drawerNewsSlot");
      const drawer = document.getElementById("stockDrawer");
      if (!slot || drawerCurrentSymbol !== symbol || !drawer?.classList.contains("open")) return;
      slot.innerHTML = window.renderDrawerNewsHtml(symbol, payload && payload.items, expandNews);
    }).catch(() => {});
  }

  // SECTION 3.6: Personal Notes & Price Alerts (localStorage + Backup JSON)
  const expandNotes = Boolean(opts && opts.expandNotes);
  const presetSl = Number((p && p._StopLoss) || (snap?.active?.StopLoss) || 0);
  const presetEntry = Number((p && p._EntryLow) || (p && p["Signal Price"]) || 0);
  const presetT1 = Number((p && p._Target1) || (snap?.active?.Target1) || 0);
  html += `<div id="drawerNotesAlertsSlot"></div>`;

  // SECTION 4: Risk Calculator (collapsible)
  const calcEntry = Number(curPrice || (p && p["Signal Price"]) || (snap?.active?.AvgBuy) || 0);
  const calcSl = Number((p && p._StopLoss) || (snap?.active?.StopLoss) || 0);
  const calcT1 = Number((p && p._Target1) || (snap?.active?.Target1) || 0);
  const hasCalc = calcEntry > 0 && calcSl > 0 && calcEntry > calcSl;

  if (hasCalc) {
    const capNum = Math.round(snap?.capital || 5000000);
    const defaultCap = capNum.toLocaleString("en-IN");
    const isHighConv = Boolean((p && p._Action === "STRONG BUY") || (rec && Number(rec.Archetype_Match) === 1));
    const pilotPct = isHighConv ? 5.0 : 3.0;
    const slFrac = Math.max(0.05, (calcEntry - calcSl) / calcEntry);
    const defaultLossNum = Math.round(capNum * (pilotPct / 100) * slFrac);
    const defaultLossStr = defaultLossNum.toLocaleString("en-IN");
    const heldVal = snap?.active ? snap.active.CurrentValue : 0;
    const calcOpenAttr = snap && snap.active ? "" : " open";
    html += `
      <details class="drawer-section"${calcOpenAttr}>
        <summary style="cursor:pointer;font-size:12.5px;font-weight:700;color:var(--text-secondary);">Risk Calculator (${pilotPct.toFixed(0)}% Pilot · Cap 8% · Max Loss ₹${defaultLossStr})</summary>
        <div class="calc-grid" style="margin-top:8px;">
          <label>Capital (₹)<input id="calcCapital" type="text" inputmode="numeric" value="${defaultCap}" /></label>
          <label>Max Loss / Trade (₹)<input id="calcMaxLoss" type="text" inputmode="numeric" value="${defaultLossStr}" /></label>
        </div>
        <div id="calcOutput" style="font-size:12px;"></div>
      </details>
    `;

    const calcTrail = p ? p._TrailPct : 15;
    setTimeout(() => {
      updatePositionCalculator(calcEntry, calcSl, calcT1, heldVal, calcTrail, isHighConv);
      document.getElementById("calcCapital")?.addEventListener("input", () => updatePositionCalculator(calcEntry, calcSl, calcT1, heldVal, calcTrail, isHighConv));
      document.getElementById("calcMaxLoss")?.addEventListener("input", () => updatePositionCalculator(calcEntry, calcSl, calcT1, heldVal, calcTrail, isHighConv));
    }, 0);
  }

  const kiteToken = cachedKiteMap[symbol];
  const isAndroid = /Android/i.test(navigator.userAgent);
  const kiteWebUrl = kiteToken
    ? `https://kite.zerodha.com/chart/ext/tvc/NSE/${encodeURIComponent(symbol)}/${kiteToken}`
    : "https://kite.zerodha.com/";
  const kiteHref = isAndroid
    ? `intent://kite.zerodha.com/#Intent;scheme=https;package=com.zerodha.kite3;S.browser_fallback_url=${encodeURIComponent(kiteWebUrl)};end`
    : kiteWebUrl;
  const kiteAttrs = isAndroid
    ? `onclick="navigator.clipboard && navigator.clipboard.writeText('${symbol}').catch(()=>{})"`
    : `target="_blank" rel="noopener noreferrer"`;
  const kiteLinkHtml = (kiteToken || isAndroid)
    ? `<a href="${kiteHref}" ${kiteAttrs} title="Open on Zerodha" aria-label="Open on Zerodha"><img class="btn-logo" src="https://www.google.com/s2/favicons?domain=kite.zerodha.com&amp;sz=32" alt="Zerodha" /></a>`
    : "";

  html += `
    <div class="drawer-links">
      <button class="drawer-btn drawer-btn-primary" type="button" title="Download PDF Report" aria-label="Download PDF Report" onclick="generateStockReport('${symbol}')"><svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg></button>
      <button class="drawer-btn" id="drawerShareBtn" type="button" title="Share Setup" aria-label="Share Setup" onclick="shareStockSetup('${symbol}')"><svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/><line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/></svg></button>
      ${kiteLinkHtml}
      <a href="https://www.tradingview.com/chart/?symbol=NSE%3A${encodeURIComponent(symbol)}" target="_blank" rel="noopener noreferrer" title="Open on TradingView" aria-label="Open on TradingView"><img class="btn-logo" src="https://www.google.com/s2/favicons?domain=tradingview.com&amp;sz=32" alt="TradingView" /></a>
      <a href="https://www.screener.in/company/${encodeURIComponent(symbol)}/" target="_blank" rel="noopener noreferrer" title="Open on Screener.in" aria-label="Open on Screener.in"><img class="btn-logo" src="https://www.google.com/s2/favicons?domain=screener.in&amp;sz=32" alt="Screener.in" /></a>
    </div>
  `;

  const drawerEl = document.getElementById("stockDrawer");
  const wasOpen = drawerEl?.classList.contains("open");
  body.innerHTML = html;
  body.scrollTop = 0;

  if (window.UserState && typeof window.UserState.renderDrawerNotesAlertsHtml === "function") {
    const mountDrawerNotes = (forceOpenNow) => {
      const slot = document.getElementById("drawerNotesAlertsSlot");
      if (!slot || drawerCurrentSymbol !== symbol) return;
      slot.innerHTML = window.UserState.renderDrawerNotesAlertsHtml(
        symbol,
        curPrice,
        { sl: presetSl, entry: presetEntry, t1: presetT1 },
        forceOpenNow
      );
      window.UserState.bindDrawerNotesAlerts(slot, symbol, () => {
        mountDrawerNotes(true);
        if (activeView === "recommendations") renderRecommendations();
        else if (activeView === "signals" && window.refreshAllSignalsView) window.refreshAllSignalsView();
        else if (activeView === "portfolio" && window.refreshPortfolioTab) window.refreshPortfolioTab();
      });
    };
    mountDrawerNotes(expandNotes);
  }
  if (!wasOpen) {
    drawerSavedScrollY = window.scrollY || window.pageYOffset || 0;
    document.body.classList.add("drawer-open");
    document.body.style.top = `-${drawerSavedScrollY}px`;
    if (!drawerHistoryPushed && window.history && window.history.pushState) {
      window.history.pushState({ stockDrawerOpen: true, symbol }, "");
      drawerHistoryPushed = true;
    }
  }
  document.getElementById("drawerBackdrop").classList.add("open");
  drawerEl?.classList.add("open");
  requestAnimationFrame(() => {
    setTimeout(() => {
      const dEl = document.getElementById("stockDrawer");
      const cDet = document.getElementById("drawerChartDetails");
      if (drawerCurrentSymbol === symbol && dEl?.classList.contains("open") && (!cDet || cDet.open)) {
        mountTradingViewChart("drawerTvChartMount", symbol, drawerChartExchange, false);
      }
    }, 80);
  });
  const chartDetails = document.getElementById("drawerChartDetails");
  if (chartDetails) {
    chartDetails.addEventListener("toggle", () => {
      if (chartDetails.open) {
        mountTradingViewChart("drawerTvChartMount", symbol, drawerChartExchange, false);
      } else {
        const m = document.getElementById("drawerTvChartMount");
        if (m) m.innerHTML = "";
      }
    });
  }
}

function closeStockDrawer(fromPopState = false) {
  const backdrop = document.getElementById("drawerBackdrop");
  const drawer = document.getElementById("stockDrawer");
  const wasOpen = drawer?.classList.contains("open");
  const tvMount = document.getElementById("drawerTvChartMount");
  if (tvMount) tvMount.innerHTML = "";
  closeChartExpandModal(true);
  backdrop?.classList.remove("open");
  drawer?.classList.remove("open");
  if (document.body.classList.contains("drawer-open")) {
    document.body.classList.remove("drawer-open");
    document.body.style.top = "";
    window.scrollTo(0, drawerSavedScrollY);
  }
  if (fromPopState) {
    drawerHistoryPushed = false;
  } else if (wasOpen && drawerHistoryPushed) {
    drawerHistoryPushed = false;
    window.history.back();
  }
}

window.openStockDrawer = openStockDrawer;
window.closeStockDrawer = closeStockDrawer;
window.quickAddFromDrawer = quickAddFromDrawer;
window.generateStockReport = generateStockReport;
window.getWatchlist = getWatchlist;
window.toggleWatchlist = toggleWatchlist;
window.getWatchlistIconHtml = getWatchlistIconHtml;
window.switchView = switchView;
window.switchInfoTab = switchInfoTab;
window.openDisclaimerModal = openDisclaimerModal;
window.closeDisclaimerModal = closeDisclaimerModal;

/* ==========================================================
   Event Bindings & Startup
   ========================================================== */
function bindPillGroup(containerId, attr, onChange) {
  const wrap = document.getElementById(containerId);
  if (!wrap) return;
  const btns = wrap.querySelectorAll("button");
  btns.forEach(btn => {
    btn.addEventListener("click", () => {
      btns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      onChange(btn.getAttribute(attr));
    });
  });
}

document.addEventListener("DOMContentLoaded", () => {
  // Apply saved theme (default: dark)
  const savedTheme = localStorage.getItem(THEME_STORAGE_KEY) || "dark";
  applyTheme(savedTheme);

  // Read URL params for PWA shortcuts / deep links (?tab=portfolio, ?symbol=RELIANCE)
  const urlParams = new URLSearchParams(window.location.search);
  const urlTab = (urlParams.get("tab") || "").toLowerCase();
  const urlSym = _sanitizeSymbol(urlParams.get("symbol"));
  if (urlSym) pendingDeepLinkSymbol = urlSym;

  if (urlTab && VALID_VIEWS.has(urlTab)) {
    switchView(urlTab);
  } else {
    // Restore last active tab on reload
    try {
      const savedTab = localStorage.getItem(ACTIVE_TAB_STORAGE_KEY);
      if (savedTab && VALID_VIEWS.has(savedTab) && savedTab !== "recommendations") {
        switchView(savedTab);
      }
    } catch {}
  }

  document.getElementById("alertsBellBtn")?.addEventListener("click", () => {
    if (window.UserState && typeof window.UserState.openAlertsModal === "function") {
      window.UserState.openAlertsModal();
    }
  });
  document.getElementById("themeToggleBtn")?.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  document.getElementById("openDisclaimerBtn")?.addEventListener("click", () => openDisclaimerModal("howto"));

  document.getElementById("globalSearchInput")?.addEventListener("input", e => {
    const val = e.target.value;
    recState.search = val;
    if (activeView === "recommendations" && dbLoaded) renderRecommendations();
    if (activeView === "signals" && window.refreshAllSignalsView) {
      window.refreshAllSignalsView();
    }
    if (activeView === "portfolio" && window.PortfolioEngine) {
      const pInput = document.getElementById("portfolioSearchInput");
      if (pInput) pInput.value = val;
      window.PortfolioEngine.setSearch(val);
      renderPortfolioView();
    }
    if (activeView === "news" && window.refreshNewsView) {
      window.refreshNewsView();
    }
  });

  document.getElementById("portfolioCapitalInput")?.addEventListener("change", e => {
    if (window.PortfolioEngine) {
      const cleaned = String(e.target.value || "").replace(/[^0-9]/g, "");
      const val = parseInt(cleaned, 10);
      if (!isNaN(val) && val >= 10000) {
        const meta = window.PortfolioEngine.getMeta();
        meta.capital = val;
        window.PortfolioEngine.saveMeta(meta);
        e.target.value = Math.round(val).toLocaleString("en-IN");
        renderPortfolioView();
      }
    }
  });

  document.getElementById("togglePortfolioManageBtn")?.addEventListener("click", () => {
    const actions = document.querySelector("#portfolioTimeframeBar .portfolio-actions-compact");
    if (actions) actions.classList.toggle("mobile-open");
  });

  document.getElementById("toggleManualAddBtn")?.addEventListener("click", () => {
    const drawer = document.getElementById("manualAddDrawer");
    if (drawer) {
      drawer.style.display = drawer.style.display === "none" ? "flex" : "none";
    }
  });

  bindPillGroup("portfolioTimeframeSelector", "data-ptf", val => {
    if (window.PortfolioEngine) {
      window.PortfolioEngine.setTimeframe(val);
      renderPortfolioView();
    }
  });

  bindPillGroup("portfolioScopeSelector", "data-pscope", val => {
    if (window.PortfolioEngine) {
      window.PortfolioEngine.setScope(val);
      renderPortfolioView();
    }
  });

  bindPillGroup("portfolioActionSelector", "data-paction", val => {
    if (window.PortfolioEngine) {
      window.PortfolioEngine.setAction(val);
      renderPortfolioView();
    }
  });

  bindPillGroup("portfolioViewToggle", "data-viewmode", val => {
    if (window.PortfolioEngine) {
      window.PortfolioEngine.setViewMode(val);
      renderPortfolioView();
    }
  });

  window.addEventListener("popstate", () => {
    const exp = document.getElementById("chartExpandModal");
    if (exp && exp.classList.contains("open")) {
      closeChartExpandModal(true);
      return;
    }
    const d = document.getElementById("stockDrawer");
    if (d && d.classList.contains("open")) {
      closeStockDrawer(true);
    } else {
      drawerHistoryPushed = false;
    }
  });

  document.addEventListener("keydown", e => {
    if (e.key === "Escape") {
      const exp = document.getElementById("chartExpandModal");
      if (exp && exp.classList.contains("open")) {
        closeChartExpandModal();
        return;
      }
      const d = document.getElementById("stockDrawer");
      if (d && d.classList.contains("open")) closeStockDrawer();
    }
  });

  document.getElementById("downloadCSV")?.addEventListener("click", () => {
    if (activeView === "recommendations" && recTableInstance) {
      recTableInstance.download("csv", "stock_recommendations.csv");
    } else if (activeView === "signals" && window.getSignalsTabulator && window.getSignalsTabulator()) {
      window.getSignalsTabulator().download("csv", "stock_signals.csv");
    } else if (activeView === "portfolio" && window.PortfolioEngine && window.PortfolioEngine.getTabulator()) {
      window.PortfolioEngine.getTabulator().download("csv", "my_portfolio_execution.csv");
    } else if (activeView === "news" && window.exportNewsCSV) {
      window.exportNewsCSV();
    }
  });

  const recFiltersPanel = document.getElementById("recFiltersPanel");
  if (recFiltersPanel) recFiltersPanel.open = window.innerWidth >= 768;

  const updateRecFiltersSummary = () => {
    const el = document.getElementById("recFiltersSummaryText");
    if (!el) return;
    const hLabel = recState.horizon === "BEST" ? "Best Fit" : recState.horizon;
    const dLabel = recState.days === 180 ? "6M" : (recState.days === 365 ? "12M" : `${recState.days}D`);
    const pMap = { ALL: "All", WATCHLIST: "Watchlist", HELD: "Portfolio", NEW: "New Ideas" };
    const pLabel = pMap[recState.pfilter] || "All";
    const parts = [hLabel, dLabel, pLabel];
    if (recState.viewMode && recState.viewMode !== "AUTO") {
      parts.push(recState.viewMode === "TABLE" ? "Table" : "Cards");
    }
    el.textContent = parts.join(" · ");
    const isCustom = recState.horizon !== "BEST" || recState.days !== 30 || recState.pfilter !== "ALL" || recState.viewMode !== "AUTO";
    el.classList.toggle("is-custom", isCustom);
  };
  updateRecFiltersSummary();

  bindPillGroup("horizonSelector", "data-horizon", val => {
    recState.horizon = val;
    updateRecFiltersSummary();
    renderRecommendations();
  });
  bindPillGroup("historySelector", "data-days", val => {
    recState.days = parseInt(val, 10) || 30;
    updateRecFiltersSummary();
    renderRecommendations();
  });
  bindPillGroup("portfolioFilterSelector", "data-pfilter", val => {
    recState.pfilter = val;
    updateRecFiltersSummary();
    renderRecommendations();
  });
  bindPillGroup("recViewToggle", "data-viewmode", val => {
    recState.viewMode = val;
    updateRecFiltersSummary();
    renderRecommendations();
  });
  bindPillGroup("recSummary", "data-action", val => {
    recState.entryOnly = false;
    recState.action = val;
    renderRecommendations();
  });

  document.getElementById("portfolioFileInput")?.addEventListener("change", async e => {
    const files = Array.from(e.target.files || []);
    if (!files.length || !window.PortfolioEngine) return;
    const lblText = document.getElementById("portfolioUploadText");
    const statusEl = document.getElementById("portfolioStatus");
    if (lblText) lblText.textContent = "Importing…";
    try {
      await window.PortfolioEngine.loadIsinMap();
      for (const f of files) {
        try {
          const parsed = await window.PortfolioEngine.parseBrokerFile(f);
          if (parsed.kind === "TRADES") {
            window.PortfolioEngine.mergeTrades(parsed.rows);
            if (Array.isArray(parsed.dividends) && parsed.dividends.length) {
              window.PortfolioEngine.mergeDividends(parsed.dividends);
            }
            if (parsed.csvPrices && Object.keys(parsed.csvPrices).length) {
              window.PortfolioEngine.mergeCsvPrices(parsed.csvPrices);
            }
          } else if (parsed.kind === "DIVIDEND") {
            window.PortfolioEngine.mergeDividends(parsed.rows);
          } else if (parsed.kind === "NEEDS_MAPPER") {
            window.PortfolioEngine.openCsvMapper(parsed.rows, parsed.headers, () => window.refreshPortfolioTab());
          }
        } catch (err) {
          console.error("Import failed for", f.name, err);
          if (statusEl) statusEl.textContent = `• Import failed for ${f.name}`;
        }
      }
    } finally {
      if (lblText) lblText.textContent = "Import";
      e.target.value = "";
      window.refreshPortfolioTab();
    }
  });

  if (window.UserState && typeof window.UserState.updateBackupDirtyIndicator === "function") {
    window.UserState.updateBackupDirtyIndicator();
  }

  document.getElementById("openBackupModalBtn")?.addEventListener("click", () => {
    openBackupModal();
  });

  document.getElementById("clearPortfolioBtn")?.addEventListener("click", () => {
    window.PortfolioEngine?.clearAll();
    window.refreshPortfolioTab();
  });

  document.getElementById("manualAddForm")?.addEventListener("submit", e => {
    e.preventDefault();
    if (!window.PortfolioEngine) return;
    const sym = window.PortfolioEngine.cleanSymbol(document.getElementById("manualSym").value);
    const qty = parseFloat(document.getElementById("manualQty").value);
    const price = parseFloat(document.getElementById("manualPrice").value);
    if (!sym || isNaN(qty) || isNaN(price) || qty <= 0 || price <= 0) return;

    const dt = new Date().toISOString().slice(0, 10);
    window.PortfolioEngine.mergeTrades([{ id: `${sym}|${dt}|buy|${qty}|${price}`, symbol: sym, date: dt, type: "buy", qty, price }]);
    e.target.reset();
    window.refreshPortfolioTab();
  });

  // Load DB immediately for default Recommendations tab
  loadRecommendationsFromDB().catch(err => console.error("Recommendations load failed:", err));

  // Initialize cross-platform PWA features (install prompt, iOS hints, offline pill, refresh, SW updates)
  initPwaExperience();
});

window.shareStockSetup = async function shareStockSetup(symbol) {
  const sym = String(symbol || "").toUpperCase();
  if (!sym) return;
  const rec = (cachedRecommendations || []).find(r => r.Symbol === sym);
  const price = (cachedPriceMap && cachedPriceMap[sym]) || (rec ? Number(rec["Current Price"]) : null);
  const parts = [];
  if (rec) {
    const action = rec.Recommended_Action || rec.Action || "WATCH";
    parts.push(`${sym} — ${action}`);
    if (rec.Confidence_Score != null && !isNaN(Number(rec.Confidence_Score))) {
      parts.push(`Score ${Math.round(Number(rec.Confidence_Score))}/100`);
    }
    const ezLo = rec.Entry_Zone_Low ?? rec.Entry_Low;
    const ezHi = rec.Entry_Zone_High ?? rec.Entry_High;
    if (ezLo != null && ezHi != null && !isNaN(Number(ezLo)) && !isNaN(Number(ezHi))) {
      parts.push(`Entry ${_fmtRs(ezLo)}–${_fmtRs(ezHi)}`);
    } else if (price) {
      parts.push(`CMP ${_fmtRs(price)}`);
    }
    const sl = rec.Stop_Loss_Price ?? rec.SL_Price;
    if (sl != null && !isNaN(Number(sl))) parts.push(`SL ${_fmtRs(sl)}`);
    const t1 = rec.Target_Price ?? rec.T1_Price;
    if (t1 != null && !isNaN(Number(t1))) parts.push(`T1 ${_fmtRs(t1)}`);
  } else {
    parts.push(price ? `${sym} — CMP ${_fmtRs(price)}` : sym);
  }
  const summary = parts.join(" | ");
  const shareUrl = `${window.location.origin}${window.location.pathname}?symbol=${encodeURIComponent(sym)}`;

  if (navigator.share) {
    try {
      await navigator.share({ title: `StockSignals: ${sym}`, text: summary, url: shareUrl });
      return;
    } catch (err) {
      if (err && err.name === "AbortError") return;
    }
  }
  const btn = document.getElementById("drawerShareBtn");
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(`${summary}\n${shareUrl}`);
    }
    if (btn) {
      const origHtml = btn.innerHTML;
      btn.textContent = "✓";
      setTimeout(() => { btn.innerHTML = origHtml; }, 1600);
    }
  } catch {}
};

function initPwaExperience() {
  // 1) Offline / Online status pill
  const offlinePill = document.getElementById("offlineStatusPill");
  const syncOnlineState = () => {
    if (offlinePill) offlinePill.style.display = navigator.onLine ? "none" : "inline-flex";
  };
  syncOnlineState();
  window.addEventListener("online", syncOnlineState);
  window.addEventListener("offline", syncOnlineState);

  // 2) Manual refresh button (essential for iPhone standalone PWA without reload chrome)
  const refreshBtn = document.getElementById("refreshDataBtn");
  refreshBtn?.addEventListener("click", async () => {
    if (refreshBtn.classList.contains("spinning")) return;
    refreshBtn.classList.add("spinning");
    try {
      if (window.StockDB && typeof window.StockDB.reloadAll === "function") {
        await window.StockDB.reloadAll();
      }
      await loadRecommendationsFromDB();
      if (activeView === "signals" && window.refreshAllSignalsView) {
        window.refreshAllSignalsView();
      }
      if (activeView === "news" && window.refreshNewsView) {
        window.refreshNewsView(true);
      }
    } catch (err) {
      console.warn("Manual refresh failed:", err);
    } finally {
      setTimeout(() => refreshBtn.classList.remove("spinning"), 350);
    }
  });

  // 3) Android / Desktop Install prompt (beforeinstallprompt)
  const installBtn = document.getElementById("installAppBtn");
  let deferredInstallPrompt = null;
  window.addEventListener("beforeinstallprompt", e => {
    e.preventDefault();
    deferredInstallPrompt = e;
    if (installBtn && !isStandaloneMode()) installBtn.style.display = "inline-flex";
  });
  installBtn?.addEventListener("click", async () => {
    if (!deferredInstallPrompt) return;
    deferredInstallPrompt.prompt();
    try { await deferredInstallPrompt.userChoice; } catch {}
    deferredInstallPrompt = null;
    installBtn.style.display = "none";
  });
  window.addEventListener("appinstalled", () => {
    deferredInstallPrompt = null;
    if (installBtn) installBtn.style.display = "none";
  });

  // 4) iPhone / iPad Safari Install Hint Banner
  const iosBanner = document.getElementById("iosInstallBanner");
  const isSafariIos = isIosDevice() && !/CriOS|FxiOS|EdgiOS|OPiOS/i.test(navigator.userAgent || "");
  if (iosBanner && isSafariIos && !isStandaloneMode()) {
    const dismissed = (() => {
      try { return localStorage.getItem("ss_ios_install_dismissed") === "1"; } catch { return true; }
    })();
    if (!dismissed) iosBanner.style.display = "flex";
  }
  document.getElementById("dismissIosInstallBtn")?.addEventListener("click", () => {
    if (iosBanner) iosBanner.style.display = "none";
    try { localStorage.setItem("ss_ios_install_dismissed", "1"); } catch {}
  });

  // 5) Dismiss button for iOS standalone empty-portfolio hint
  document.getElementById("dismissIosPortfolioHint")?.addEventListener("click", () => {
    const el = document.getElementById("iosPortfolioHint");
    if (el) el.style.display = "none";
    try { localStorage.setItem("ss_ios_pf_hint_dismissed", "1"); } catch {}
  });

  // 6) Service Worker Registration & Update Toast (production only)
  if (!("serviceWorker" in navigator)) return;
  const isLocal = window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";
  if (isLocal) {
    navigator.serviceWorker.getRegistrations().then(regs => regs.forEach(r => r.unregister())).catch(() => {});
    return;
  }

  const toast = document.getElementById("pwaUpdateToast");
  const reloadBtn = document.getElementById("pwaReloadBtn");
  const dismissToastBtn = document.getElementById("dismissPwaToastBtn");
  let waitingWorker = null;
  let reloadingForSw = false;

  const showUpdateToast = worker => {
    waitingWorker = worker;
    if (toast) toast.style.display = "flex";
  };

  reloadBtn?.addEventListener("click", () => {
    if (waitingWorker) {
      waitingWorker.postMessage({ type: "SKIP_WAITING" });
    } else {
      window.location.reload();
    }
  });
  dismissToastBtn?.addEventListener("click", () => {
    if (toast) toast.style.display = "none";
  });

  navigator.serviceWorker.addEventListener("controllerchange", () => {
    if (reloadingForSw) return;
    reloadingForSw = true;
    window.location.reload();
  });

  navigator.serviceWorker.register("./sw.js").then(reg => {
    if (reg.waiting && navigator.serviceWorker.controller) {
      showUpdateToast(reg.waiting);
    }
    reg.addEventListener("updatefound", () => {
      const installing = reg.installing;
      if (!installing) return;
      installing.addEventListener("statechange", () => {
        if (installing.state === "installed" && navigator.serviceWorker.controller) {
          showUpdateToast(installing);
        }
      });
    });
  }).catch(() => {});
}
