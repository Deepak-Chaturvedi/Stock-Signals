// recommendations.js — Default Picks View, Watchlist, Drawer + Risk Calc, Private Portfolio, Theme & PWA

const PORTFOLIO_STORAGE_KEY = "stock_signals_private_portfolio_v1";
const WATCHLIST_STORAGE_KEY = "stock_signals_watchlist_v1";
const THEME_STORAGE_KEY = "stock_signals_theme_v1";

let activeView = "recommendations";
let recTableInstance = null;
let portfolioTableInstance = null;
let dbLoaded = false;

let cachedRecommendations = [];
let cachedPerfSummary = [];
let cachedModelAudit = [];
let cachedPriceMap = {};
let cachedKiteMap = {};
let drawerCurrentSymbol = null;

const recState = {
  horizon: "BEST",    // BEST | 2W | 1M | 3M
  days: 30,           // 30 | 90 | 180 | 365
  pfilter: "ALL",     // ALL | WATCHLIST | HELD | NEW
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
  const btn = document.getElementById("themeToggleBtn");
  if (btn) btn.textContent = theme === "light" ? "🌙" : "☀️";
}

function openDisclaimerModal() {
  document.getElementById("disclaimerModal")?.classList.add("open");
}

function closeDisclaimerModal() {
  document.getElementById("disclaimerModal")?.classList.remove("open");
}

function switchView(view) {
  activeView = view;
  const views = {
    recommendations: document.getElementById("recommendationsView"),
    signals: document.getElementById("signalsView"),
    portfolio: document.getElementById("portfolioView")
  };
  const desktopTabs = {
    recommendations: document.getElementById("tabRecs"),
    signals: document.getElementById("tabSignals"),
    portfolio: document.getElementById("tabPortfolio")
  };
  const mobileTabs = {
    recommendations: document.getElementById("mTabRecs"),
    signals: document.getElementById("mTabSignals"),
    portfolio: document.getElementById("mTabPortfolio")
  };

  Object.keys(views).forEach(k => {
    if (views[k]) views[k].style.display = k === view ? "block" : "none";
    if (desktopTabs[k]) desktopTabs[k].classList.toggle("active", k === view);
    if (mobileTabs[k]) mobileTabs[k].classList.toggle("active", k === view);
  });

  if (view === "recommendations" && dbLoaded) renderRecommendations();
  if (view === "signals" && window.refreshAllSignalsView) window.refreshAllSignalsView();
  if (view === "portfolio" && dbLoaded) renderPortfolioView();
}

/* ==========================================================
   Watchlist & Local Portfolio (100% On-Device)
   ========================================================== */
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

  // Instant visual update on all matching star buttons (table, cards, drawer)
  document.querySelectorAll(`.star-btn[data-sym="${sym}"]`).forEach(btn => {
    btn.textContent = isNowStarred ? "★" : "☆";
    btn.classList.toggle("starred", isNowStarred);
  });

  if (drawerCurrentSymbol === sym) {
    const btn = document.getElementById("drawerStarBtn");
    if (btn) {
      btn.textContent = isNowStarred ? "★" : "☆";
      btn.classList.toggle("starred", isNowStarred);
    }
  }
  if (dbLoaded && activeView === "recommendations") {
    if (recState.pfilter === "WATCHLIST") renderRecommendations();
    else if (recTableInstance) recTableInstance.redraw(true);
  }
}

function getLocalPortfolio() {
  try {
    const raw = localStorage.getItem(PORTFOLIO_STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveLocalPortfolio(holdings) {
  localStorage.setItem(PORTFOLIO_STORAGE_KEY, JSON.stringify(holdings));
}

function parseTradebookCSV(csvText) {
  const lines = csvText.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const headers = lines[0].split(",").map(h => h.trim().toLowerCase().replace(/"/g, ""));
  const idx = {
    symbol: headers.indexOf("symbol"),
    date: headers.indexOf("trade_date"),
    type: headers.indexOf("trade_type"),
    qty: headers.indexOf("quantity") !== -1 ? headers.indexOf("quantity") : headers.indexOf("qty"),
    price: headers.indexOf("price") !== -1 ? headers.indexOf("price") : headers.indexOf("avg_price")
  };
  if (idx.symbol === -1 || idx.qty === -1 || idx.price === -1) return [];

  const trades = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(",").map(c => c.trim().replace(/"/g, ""));
    if (cols.length <= Math.max(idx.symbol, idx.qty, idx.price)) continue;
    const sym = (cols[idx.symbol] || "").toUpperCase();
    const qty = parseFloat(cols[idx.qty]);
    const price = parseFloat(cols[idx.price]);
    const type = idx.type !== -1 ? (cols[idx.type] || "buy").toLowerCase() : "buy";
    const date = idx.date !== -1 ? cols[idx.date] : "";
    if (sym && !isNaN(qty) && !isNaN(price) && qty > 0) {
      trades.push({ symbol: sym, date, type, qty, price });
    }
  }
  return trades;
}

function aggregateHoldings(trades) {
  const map = {};
  trades.sort((a, b) => (a.date || "").localeCompare(b.date || ""));
  trades.forEach(t => {
    if (!map[t.symbol]) {
      map[t.symbol] = { symbol: t.symbol, qty: 0, totalCost: 0, avgPrice: 0, lastDate: t.date };
    }
    const h = map[t.symbol];
    if (t.type === "buy") {
      h.totalCost += t.qty * t.price;
      h.qty += t.qty;
      h.avgPrice = h.qty > 0 ? h.totalCost / h.qty : 0;
      h.lastDate = t.date || h.lastDate;
    } else if (t.type === "sell") {
      h.qty = Math.max(0, h.qty - t.qty);
      h.totalCost = h.qty * h.avgPrice;
    }
  });
  return Object.values(map).filter(h => h.qty > 0.0001);
}

/* ==========================================================
   Initial Load from Shared StockDB
   ========================================================== */
async function loadRecommendationsFromDB() {
  const db = await window.StockDB.load();
  cachedPriceMap = window.StockDB.getPriceMap(db);
  cachedRecommendations = window.StockDB.queryObjects(db, window.QUERY_RECOMMENDATIONS);
  cachedPerfSummary = window.StockDB.queryObjects(db, window.QUERY_SIGNAL_PERFORMANCE_SUMMARY);
  cachedModelAudit = window.StockDB.queryObjects(db, window.QUERY_MODEL_PERFORMANCE_LOG);
  cachedKiteMap = {};
  window.StockDB.queryObjects(db, "SELECT UPPER(Symbol) AS Symbol, Instrument_Token FROM KITE_TOKENS;").forEach(r => {
    if (r.Symbol && r.Instrument_Token) cachedKiteMap[r.Symbol] = r.Instrument_Token;
  });
  dbLoaded = true;

  renderRegimeBanner();
  renderGuideTables();
  renderRecommendations();
  if (activeView === "portfolio") renderPortfolioView();
}

function renderRegimeBanner() {
  const banner = document.getElementById("regimeBanner");
  const headerPill = document.getElementById("headerRegimePill");
  if (!cachedRecommendations.length) {
    if (banner) banner.textContent = "No recommendation data available.";
    return;
  }
  const sample = cachedRecommendations[0];
  const regime = sample.Market_Breadth_Regime || "NEUTRAL";
  const wr = sample.Breadth_WR_1M_Pct != null ? fmtPct(sample.Breadth_WR_1M_Pct) : "N/A";
  const cls = regime === "HOT" ? "regime-hot" : (regime === "COLD" ? "regime-cold" : "regime-neutral");
  const moodWord = regime === "HOT" ? "Strong" : (regime === "COLD" ? "Weak" : "Mixed");
  const desc = regime === "HOT"
    ? `${wr} of last month's signals are in profit. Favorable environment for 2W, 1M, and 3M trades.`
    : (regime === "COLD"
      ? `Only ${wr} of last month's signals are in profit. Short-term trades (2W / 1M) are risky right now; stick to top 3-month setups or hold cash.`
      : `${wr} of last month's signals are in profit. Be selective, buy only inside the Entry Zone, and follow Stop-Losses.`);

  if (banner) {
    banner.className = `regime-banner ${cls}`;
    banner.innerHTML = `<strong>Market Mood: ${moodWord}</strong> — ${desc}`;
  }
  if (headerPill) {
    headerPill.className = `regime-pill ${cls}`;
    headerPill.textContent = `Market: ${moodWord} (${wr} winners)`;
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
  const h = isBest ? (r.Best_Horizon || "3M") : horizon;
  const sigP = Number(r["Signal Price"] || 0);
  const score = isBest ? r.Score : (h === "2W" ? r.Score_2W : (h === "1M" ? r.Score_1M : r.Score_3M));
  const rawAction = isBest ? r.Action : (h === "2W" ? r.Action_2W : (h === "1M" ? r.Action_1M : r.Action_3M));
  const action = normalizeAction(rawAction);
  const status = isBest ? r.Trade_Status : (h === "2W" ? r.Status_2W : (h === "1M" ? r.Status_1M : r.Status_3M));
  const t1 = isBest ? r.Target1_Price : (h === "2W" ? r.Target1_2W : (h === "1M" ? r.Target1_1M : r.Target1_3M));
  const sl = isBest ? r.Stop_Loss_Price : (h === "2W" ? r.SL_2W : (h === "1M" ? r.SL_1M : r.SL_3M));
  const expNet = isBest ? r.Expected_Net_Return_Pct : (h === "2W" ? r.Exp_Net_2W : (h === "1M" ? r.Exp_Net_1M : r.Exp_Net_3M));
  const maxHold = h === "2W" ? 14 : (h === "1M" ? 30 : 90);
  const trailPct = h === "2W" ? 4.0 : (h === "1M" ? 6.0 : 10.0);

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

function statusPillFormatter(cell) {
  const v = typeof cell === "string" ? cell : (cell.getValue() || "");
  let cls = "status-neutral";
  if (v.includes("ENTRY ZONE")) cls = "status-entry";
  else if (v.includes("TARGET 1")) cls = "status-target";
  else if (v.includes("STOP HIT") || v.includes("BEARISH")) cls = "status-stop";
  else if (v.includes("EXTENDED") || v.includes("TIME STOP")) cls = "status-warn";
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
    const star = isStarred ? "★" : "☆";
    const starCls = isStarred ? "starred" : "";
    const heldTag = r._IsHeld ? `<span class="held-tag">HELD</span>` : "";
    const rankTag = r.Priority_Rank ? `<span class="card-score" style="color:var(--accent)">#${r.Priority_Rank}</span>` : "";
    const retCls = (r["Return %"] ?? 0) >= 0 ? "positive" : "negative";
    const expCls = (r._ExpNet ?? 0) >= 0 ? "positive" : "negative";
    return `
      <div class="stock-card" onclick="window.openStockDrawer('${r.Symbol}')">
        <div class="card-top">
          <div class="card-sym">
            <button class="star-btn ${starCls}" data-sym="${r.Symbol}" onclick="toggleWatchlist('${r.Symbol}', event)">${star}</button>
            ${rankTag}
            <span>${r.Symbol}</span>
            ${heldTag}
          </div>
          <div style="display:flex;align-items:center;gap:6px;">
            <span class="card-score">${r._Score}</span>
            ${actionBadgeFormatter(r._Action)}
          </div>
        </div>
        <div class="card-sub">${r["Signal Type"]} • ${r._ViewHorizon} • ${r["Signal Date"]} (${r.Days_Since_Signal}d ago)</div>
        <div class="card-metrics">
          <div><div class="card-metric-label">Current ₹</div><strong>₹${fmtInt(r["Current Price"])}</strong> <span class="${retCls}">(${fmtPct(r["Return %"], true)})</span></div>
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
  const holdings = getLocalPortfolio();
  const heldSet = new Set(holdings.map(h => h.symbol));
  const watchlist = getWatchlist();
  const q = (recState.search || (document.getElementById("globalSearchInput")?.value || "")).trim().toLowerCase();

  let rows = cachedRecommendations
    .filter(r => (r.Days_Since_Signal ?? 0) <= recState.days)
    .map(r => {
      const proj = projectRowForHorizon(r, recState.horizon);
      proj._IsHeld = heldSet.has(r.Symbol);
      proj._IsStarred = watchlist.has(r.Symbol);
      return proj;
    });

  if (q) {
    rows = rows.filter(r =>
      String(r.Symbol || "").toLowerCase().includes(q) ||
      String(r["Company Name"] || "").toLowerCase().includes(q)
    );
  }

  if (recState.pfilter === "WATCHLIST") rows = rows.filter(r => r._IsStarred);
  else if (recState.pfilter === "HELD") rows = rows.filter(r => r._IsHeld);
  else if (recState.pfilter === "NEW") rows = rows.filter(r => !r._IsHeld);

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

  const columns = [
    {
      title: "Rank",
      field: "Priority_Rank",
      frozen: true,
      width: 65,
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
      width: 140,
      formatter: cell => {
        const d = cell.getRow().getData();
        const isStarred = getWatchlist().has(d.Symbol);
        const star = isStarred ? "★" : "☆";
        const starCls = isStarred ? "starred" : "";
        const badge = d._IsHeld ? ' <span class="held-tag">HELD</span>' : "";
        return `<button class="star-btn ${starCls}" data-sym="${d.Symbol}" onclick="toggleWatchlist('${d.Symbol}', event)">${star}</button>${d.Symbol}${badge}`;
      }
    },
    { title: "Action", field: "_Action", width: 120, formatter: actionBadgeFormatter },
    { title: "Score", field: "_Score", width: 70, hozAlign: "right" },
    { title: "Horizon", field: "_ViewHorizon", width: 75, hozAlign: "center" },
    { title: "Live Status", field: "_Status", width: 160, formatter: statusPillFormatter },
    { title: "Signal Type", field: "Signal Type", width: 135 },
    { title: "Date", field: "Signal Date", width: 100 },
    { title: "Entry Zone ₹", field: "_EntryZone", width: 115, hozAlign: "right" },
    { title: "Current ₹", field: "Current Price", width: 90, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
    {
      title: "Return %",
      field: "Return %",
      width: 85,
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
      width: 120,
      hozAlign: "right",
      formatter: c => {
        const d = c.getRow().getData();
        return `${fmtInt(c.getValue())} <span class="positive">(${fmtPct(d._ExpProfitPct, true)})</span>`;
      }
    },
    {
      title: "Stop-Loss ₹ (-%)",
      field: "_StopLoss",
      width: 120,
      hozAlign: "right",
      formatter: c => {
        const d = c.getRow().getData();
        return `${fmtInt(c.getValue())} <span class="negative">(${fmtPct(d._ExpLossPct)})</span>`;
      }
    },
    { title: "Trail %", field: "_TrailPct", width: 70, hozAlign: "right", formatter: c => fmtPct(c.getValue()) },
    { title: "R:R", field: "_RR", width: 60, hozAlign: "right" },
    {
      title: "Exp Net %",
      field: "_ExpNet",
      width: 90,
      hozAlign: "right",
      formatter: c => {
        const v = c.getValue();
        if (v === null || v === undefined) return "-";
        return `<span class="${v >= 0 ? "positive" : "negative"}">${fmtPct(v, true)}</span>`;
      }
    },
    { title: "Hold Days", field: "_MaxHold", width: 85, hozAlign: "right" },
    { title: "Size Hint", field: "Position_Size_Hint", width: 115 },
    { title: "Rationale", field: "Rationale", width: 300 }
  ];

  if (recTableInstance) {
    recTableInstance.replaceData(rows);
    requestAnimationFrame(() => recTableInstance.redraw(true));
  } else {
    recTableInstance = new Tabulator("#recTable", {
      data: rows,
      columns,
      layout: "fitData",
      height: "66vh",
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

/* ==========================================================
   Tab 3: My Portfolio (100% Browser-Local, Zero Preload)
   ========================================================== */
function removeHolding(sym) {
  const updated = getLocalPortfolio().filter(h => h.symbol !== sym);
  saveLocalPortfolio(updated);
  renderPortfolioView();
  if (dbLoaded && activeView === "recommendations") renderRecommendations();
}

function renderPortfolioCards(rows) {
  const wrap = document.getElementById("portfolioCardsContainer");
  if (!wrap) return;
  wrap.innerHTML = rows.map(r => {
    const pnlCls = (r.PnlPct ?? 0) >= 0 ? "positive" : "negative";
    const dotPct = computeRangeDotPct(r.CurrentPrice, r.StopLoss, r.Target1);
    return `
      <div class="stock-card" onclick="window.openStockDrawer('${r.Symbol}')">
        <div class="card-top">
          <div class="card-sym">${r.Symbol} <span class="card-sub" style="margin:0">(${r.Qty} @ ₹${fmtInt(r.AvgBuy)})</span></div>
          ${actionBadgeFormatter(r.Action)}
        </div>
        <div class="card-metrics" style="margin-top:8px">
          <div><div class="card-metric-label">Current ₹</div><strong>₹${fmtInt(r.CurrentPrice)}</strong></div>
          <div><div class="card-metric-label">P&amp;L ₹</div><strong class="${pnlCls}">${r.PnlRs >= 0 ? "+" : ""}₹${fmtInt(r.PnlRs)}</strong></div>
          <div><div class="card-metric-label">P&amp;L %</div><strong class="${pnlCls}">${fmtPct(r.PnlPct, true)}</strong></div>
        </div>
        <div class="range-bar-wrap">
          <div class="range-bar-labels">
            <span class="negative">SL ₹${fmtInt(r.StopLoss)}</span>
            <span class="positive">T1 ₹${fmtInt(r.Target1)}</span>
          </div>
          <div class="range-bar"><div class="range-dot" style="left:${dotPct}%"></div></div>
        </div>
        <div class="card-bottom">
          ${statusPillFormatter(r.Status)}
          <button class="link-btn" onclick="event.stopPropagation(); removeHolding('${r.Symbol}')">Remove</button>
        </div>
      </div>
    `;
  }).join("");
}

function renderPortfolioView() {
  const holdings = getLocalPortfolio();
  const statusEl = document.getElementById("portfolioStatus");
  const clearBtn = document.getElementById("clearPortfolioBtn");
  const emptyCard = document.getElementById("portfolioEmptyState");
  const tableWrap = document.getElementById("portfolioTableContainer");
  const cardsWrap = document.getElementById("portfolioCardsContainer");
  const kpiEl = document.getElementById("portfolioKpis");

  if (!holdings.length) {
    statusEl.textContent = "No CSV uploaded yet. Upload transactions or add holdings manually below — nothing ever leaves your browser.";
    clearBtn.style.display = "none";
    emptyCard.style.display = "block";
    tableWrap.style.display = "none";
    if (cardsWrap) cardsWrap.style.display = "none";
    kpiEl.style.display = "none";
    return;
  }

  statusEl.textContent = `${holdings.length} open position(s) stored locally on your device.`;
  clearBtn.style.display = "inline-block";
  emptyCard.style.display = "none";
  kpiEl.style.display = "grid";

  const recMap = {};
  cachedRecommendations.forEach(r => {
    if (!recMap[r.Symbol] || r.Score > recMap[r.Symbol].Score) recMap[r.Symbol] = r;
  });

  let totalInvested = 0, totalCurrent = 0, winners = 0, losers = 0;

  const rows = holdings.map(h => {
    const rec = recMap[h.symbol];
    const curPrice = cachedPriceMap[h.symbol] || (rec ? Number(rec["Current Price"]) : null);
    const invested = h.qty * h.avgPrice;
    const currentVal = curPrice ? h.qty * curPrice : invested;
    const pnlRs = curPrice ? currentVal - invested : 0;
    const pnlPct = curPrice && h.avgPrice > 0 ? ((curPrice / h.avgPrice) - 1) * 100 : null;

    totalInvested += invested;
    totalCurrent += currentVal;
    if (pnlPct !== null) {
      if (pnlPct >= 0) winners++;
      else losers++;
    }

    const t1 = rec ? Number(rec.Target1_Price) : h.avgPrice * 1.15;
    const sl = rec ? Number(rec.Stop_Loss_Price) : h.avgPrice * 0.90;

    let action = "HOLD", status = "ACTIVE";
    let rationale = rec ? rec.Rationale : "No recent signal — default +15% T1 / -10% SL";

    if (curPrice && curPrice <= sl) {
      action = "SELL"; status = "STOP HIT";
      rationale = `Current ₹${fmtInt(curPrice)} <= Stop-Loss ₹${fmtInt(sl)} — cut loss.`;
    } else if (curPrice && curPrice >= t1) {
      action = "BOOK PROFIT"; status = "TARGET 1 HIT — TRAIL";
      rationale = `Current ₹${fmtInt(curPrice)} >= Target 1 ₹${fmtInt(t1)} — book 40% & trail rest.`;
    } else if (rec && normalizeAction(rec.Action) === "SELL") {
      action = "SELL"; status = rec.Trade_Status || "BEARISH SIGNAL";
    } else if (rec && (rec.Action === "STRONG BUY" || rec.Action === "BUY")) {
      action = "BUY"; status = rec.Trade_Status;
      rationale = `Held + ${rec.Action} signal (${rec.Score}/100).`;
    } else if (pnlPct !== null && pnlPct < -12) {
      action = "SELL"; status = "DRAWDOWN > 12%";
    }

    return {
      Symbol: h.symbol,
      Qty: Number(h.qty.toFixed(2)),
      AvgBuy: h.avgPrice,
      CurrentPrice: curPrice,
      Invested: invested,
      CurrentValue: currentVal,
      PnlRs: pnlRs,
      PnlPct: pnlPct,
      ActiveSignal: rec ? `${rec["Signal Type"]} (${rec.Best_Horizon})` : "-",
      Target1: t1,
      StopLoss: sl,
      Status: status,
      Action: action,
      Rationale: rationale
    };
  });

  const totalPnl = totalCurrent - totalInvested;
  const totalPnlPct = totalInvested > 0 ? ((totalCurrent / totalInvested) - 1) * 100 : 0;
  const pnlCls = totalPnl >= 0 ? "positive" : "negative";

  kpiEl.innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Invested</div><div class="kpi-val">₹${Math.round(totalInvested).toLocaleString("en-IN")}</div></div>
    <div class="kpi-card"><div class="kpi-label">Current Value</div><div class="kpi-val">₹${Math.round(totalCurrent).toLocaleString("en-IN")}</div></div>
    <div class="kpi-card"><div class="kpi-label">Overall P&amp;L</div><div class="kpi-val ${pnlCls}">${totalPnl >= 0 ? "+" : ""}₹${Math.round(totalPnl).toLocaleString("en-IN")} (${fmtPct(totalPnlPct, true)})</div></div>
    <div class="kpi-card"><div class="kpi-label">Positions (W / L)</div><div class="kpi-val">${holdings.length} (${winners}W / ${losers}L)</div></div>
  `;

  if (window.innerWidth < 768) {
    tableWrap.style.display = "none";
    if (cardsWrap) cardsWrap.style.display = "grid";
    renderPortfolioCards(rows);
    return;
  }

  tableWrap.style.display = "block";
  if (cardsWrap) cardsWrap.style.display = "none";

  const columns = [
    { title: "Symbol", field: "Symbol", frozen: true, width: 115 },
    { title: "Action", field: "Action", width: 120, formatter: actionBadgeFormatter },
    { title: "Live Status", field: "Status", width: 160, formatter: statusPillFormatter },
    { title: "Qty", field: "Qty", width: 70, hozAlign: "right" },
    { title: "Avg Buy ₹", field: "AvgBuy", width: 90, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
    { title: "Current ₹", field: "CurrentPrice", width: 90, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
    {
      title: "P&L ₹",
      field: "PnlRs",
      width: 100,
      hozAlign: "right",
      formatter: c => {
        const v = Math.round(c.getValue() || 0);
        return `<span class="${v >= 0 ? "positive" : "negative"}">${v >= 0 ? "+" : ""}₹${v.toLocaleString("en-IN")}</span>`;
      }
    },
    {
      title: "P&L %",
      field: "PnlPct",
      width: 85,
      hozAlign: "right",
      formatter: c => {
        const v = c.getValue();
        if (v === null || v === undefined) return "-";
        return `<span class="${v >= 0 ? "positive" : "negative"}">${fmtPct(v, true)}</span>`;
      }
    },
    { title: "Target 1 ₹", field: "Target1", width: 90, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
    { title: "Stop-Loss ₹", field: "StopLoss", width: 95, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
    { title: "Active Signal", field: "ActiveSignal", width: 165 },
    { title: "Rationale", field: "Rationale", width: 280 },
    {
      title: "",
      field: "Symbol",
      width: 75,
      hozAlign: "center",
      formatter: c => `<button class="link-btn" onclick="event.stopPropagation(); removeHolding('${c.getValue()}')">Remove</button>`
    }
  ];

  if (portfolioTableInstance) {
    portfolioTableInstance.replaceData(rows);
  } else {
    portfolioTableInstance = new Tabulator("#portfolioTable", {
      data: rows,
      columns,
      layout: "fitData",
      height: "58vh",
      pagination: "local",
      paginationSize: 25
    });
    portfolioTableInstance.on("rowClick", (e, row) => {
      if (e.target && e.target.closest("button")) return;
      openStockDrawer(row.getData().Symbol);
    });
  }
}

/* ==========================================================
   Stock Detail Drawer + Position Size & Risk Calculator
   ========================================================== */
function updatePositionCalculator(entry, sl, t1) {
  const cap = parseFloat(document.getElementById("calcCapital")?.value || "1000000");
  const riskPct = parseFloat(document.getElementById("calcRiskPct")?.value || "0.5");
  const out = document.getElementById("calcOutput");
  if (!out) return;

  const riskPerShare = Math.max(1, entry - sl);
  const maxRiskRs = (cap * riskPct) / 100;
  const qty = Math.max(1, Math.floor(maxRiskRs / riskPerShare));
  const invested = qty * entry;
  const maxLoss = qty * (entry - sl);
  const t1Profit = qty * (t1 - entry);

  out.innerHTML = `
    Buy <strong>${qty} shares</strong> (Invest <strong>₹${Math.round(invested).toLocaleString("en-IN")}</strong>)
    • Max Loss: <span class="negative">-₹${Math.round(maxLoss).toLocaleString("en-IN")}</span>
    • At T1: <span class="positive">+₹${Math.round(t1Profit).toLocaleString("en-IN")}</span>
  `;
  out.dataset.qty = String(qty);
  out.dataset.entry = String(entry);
}

function quickAddFromDrawer(symbol, btn) {
  const out = document.getElementById("calcOutput");
  const qty = parseFloat(out?.dataset?.qty || "1");
  const price = parseFloat(out?.dataset?.entry || "0");
  if (!symbol || isNaN(qty) || isNaN(price) || qty <= 0 || price <= 0) return;

  const holdings = getLocalPortfolio();
  const existing = holdings.find(h => h.symbol === symbol);
  if (existing) {
    const totalCost = existing.qty * existing.avgPrice + qty * price;
    existing.qty += qty;
    existing.avgPrice = totalCost / existing.qty;
  } else {
    holdings.push({
      symbol,
      qty,
      totalCost: qty * price,
      avgPrice: price,
      lastDate: new Date().toISOString().slice(0, 10)
    });
  }
  saveLocalPortfolio(holdings);
  if (btn) {
    btn.textContent = "✓ Added to Portfolio";
    setTimeout(() => { btn.textContent = "+ Add to My Portfolio"; }, 1800);
  }
  if (dbLoaded && activeView === "recommendations") renderRecommendations();
  if (activeView === "portfolio") renderPortfolioView();
}

function generateStockReport(symbol) {
  const rec = cachedRecommendations.find(r => r.Symbol === symbol);
  const allSigs = (window.getAllSignalsRows ? window.getAllSignalsRows() : []).filter(r => r.Symbol === symbol);
  const curPrice = cachedPriceMap[symbol] || (rec ? Number(rec["Current Price"]) : null);
  const company = (rec && rec["Company Name"]) || (allSigs[0] && allSigs[0]["Company Name"]) || symbol;
  const todayStr = new Date().toLocaleDateString("en-IN", { day: "2-digit", month: "short", year: "numeric" });

  let planHtml = "<p>No active recommendation in the last 12 months.</p>";
  let horizonHtml = "";
  let sizingHtml = "";

  if (rec) {
    const p = projectRowForHorizon(rec, recState.horizon === "BEST" ? "BEST" : recState.horizon);
    const cap = parseFloat(document.getElementById("calcCapital")?.value || "1000000");
    const riskPct = parseFloat(document.getElementById("calcRiskPct")?.value || "0.5");
    const entryP = Number(curPrice || p["Signal Price"]);
    const qty = Math.max(1, Math.floor(((cap * riskPct) / 100) / Math.max(1, entryP - Number(p._StopLoss))));

    planHtml = `
      <table>
        <tr><th>Action</th><td><strong>${p._Action}</strong> (${p._Status})</td><th>Best Horizon</th><td>${p._ViewHorizon} (Max Hold ${p._MaxHold}d)</td></tr>
        <tr><th>Score</th><td>${p._Score} / 100</td><th>Win Probability</th><td>${fmtPct(rec.Prob_Profit_Pct)}</td></tr>
        <tr><th>Signal Date</th><td>${rec["Signal Date"]} (${rec["Signal Type"]})</td><th>Size Hint</th><td>${rec.Position_Size_Hint || "-"}</td></tr>
        <tr><th>Entry Zone</th><td>₹${p._EntryZone}</td><th>Current Price</th><td>₹${fmtInt(curPrice)} (${fmtPct(rec["Return %"], true)})</td></tr>
        <tr><th>Target 1 (GTT)</th><td>₹${fmtInt(p._Target1)} (${fmtPct(p._ExpProfitPct, true)})</td><th>Stop-Loss (GTT)</th><td>₹${fmtInt(p._StopLoss)} (${fmtPct(p._ExpLossPct)})</td></tr>
        <tr><th>Trailing Stop</th><td>${fmtPct(p._TrailPct)}</td><th>Risk : Reward</th><td>${p._RR}</td></tr>
        <tr><th>Exp Net Return</th><td>${fmtPct(p._ExpNet, true)}</td><th>Rationale</th><td>${rec.Rationale || "-"}</td></tr>
      </table>
    `;

    horizonHtml = `
      <h3>Multi-Horizon Comparison</h3>
      <table>
        <thead><tr><th>Horizon</th><th>Score</th><th>Action</th><th>Status</th><th>Target 1 ₹</th><th>Stop-Loss ₹</th><th>Exp Net %</th></tr></thead>
        <tbody>
          ${["2W", "1M", "3M"].map(hk => {
            const ph = projectRowForHorizon(rec, hk);
            return `<tr><td>${hk}</td><td>${ph._Score}</td><td>${ph._Action}</td><td>${ph._Status}</td><td>₹${fmtInt(ph._Target1)}</td><td>₹${fmtInt(ph._StopLoss)}</td><td>${fmtPct(ph._ExpNet, true)}</td></tr>`;
          }).join("")}
        </tbody>
      </table>
    `;

    sizingHtml = `
      <h3>Position Sizing (Capital ₹${Math.round(cap).toLocaleString("en-IN")} • Risk ${riskPct}%)</h3>
      <p>Suggested Qty: <strong>${qty} shares</strong> • Investment: <strong>₹${Math.round(qty * entryP).toLocaleString("en-IN")}</strong> • Max Loss at SL: <strong>-₹${Math.round(qty * (entryP - Number(p._StopLoss))).toLocaleString("en-IN")}</strong> • Profit at T1: <strong>+₹${Math.round(qty * (Number(p._Target1) - entryP)).toLocaleString("en-IN")}</strong></p>
    `;
  }

  const histHtml = allSigs.length ? `
    <h3>Signal History (2024+)</h3>
    <table>
      <thead><tr><th>Date</th><th>Signal Type</th><th>Signal ₹</th><th>Current %</th><th>1M Best %</th><th>3M Best %</th><th>Max DD %</th></tr></thead>
      <tbody>
        ${allSigs.slice(0, 12).map(s => `<tr><td>${s["Signal Date"]}</td><td>${s["Signal Type"]}</td><td>₹${s["Signal Price"] ?? "-"}</td><td>${s["Current Return %"] ?? "-"}</td><td>${s["1M Best %"] ?? "-"}</td><td>${s["3M Best %"] ?? "-"}</td><td>${s["Max Drawdown %"] ?? "-"}</td></tr>`).join("")}
      </tbody>
    </table>
  ` : "";

  const win = window.open("", "_blank");
  if (!win) return;
  win.document.write(`<!DOCTYPE html><html><head><title>${symbol} — StockSignals Report</title>
    <style>
      body { font-family: system-ui, -apple-system, sans-serif; color: #111; max-width: 820px; margin: 24px auto; padding: 0 16px; font-size: 13px; }
      .top { display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #0f172a; padding-bottom: 10px; margin-bottom: 16px; }
      h1 { margin: 0; font-size: 22px; }
      h3 { margin: 18px 0 8px; font-size: 14px; text-transform: uppercase; color: #334155; }
      table { width: 100%; border-collapse: collapse; margin-bottom: 12px; }
      th, td { border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }
      th { background: #f1f5f9; font-size: 12px; }
      .print-btn { padding: 8px 14px; background: #2563eb; color: #fff; border: none; border-radius: 6px; cursor: pointer; font-weight: 600; }
      .disc { margin-top: 24px; padding-top: 10px; border-top: 1px solid #cbd5e1; font-size: 11px; color: #64748b; }
      @media print { .print-btn { display: none; } }
    </style></head><body>
    <div class="top">
      <div><h1>${symbol} — ${company}</h1><div>Generated: ${todayStr}</div></div>
      <button class="print-btn" onclick="window.print()">Print / Save PDF</button>
    </div>
    <h3>Active Trade Plan</h3>
    ${planHtml}
    ${horizonHtml}
    ${sizingHtml}
    ${histHtml}
    <div class="disc">Educational &amp; research use only. Not SEBI-registered investment advice. Verify prices and liquidity before placing orders.</div>
  </body></html>`);
  win.document.close();
}

function openStockDrawer(symbol) {
  drawerCurrentSymbol = symbol;
  const rec = cachedRecommendations.find(r => r.Symbol === symbol);
  const allSigs = (window.getAllSignalsRows ? window.getAllSignalsRows() : []).filter(r => r.Symbol === symbol);
  const curPrice = cachedPriceMap[symbol] || (rec ? Number(rec["Current Price"]) : null);
  const company = (rec && rec["Company Name"]) || (allSigs[0] && allSigs[0]["Company Name"]) || symbol;

  const watchlist = getWatchlist();
  document.getElementById("drawerSymbol").textContent = symbol;
  document.getElementById("drawerCompany").textContent = company;

  const starBtn = document.getElementById("drawerStarBtn");
  const isStarred = watchlist.has(symbol);
  starBtn.textContent = isStarred ? "★" : "☆";
  starBtn.classList.toggle("starred", isStarred);
  starBtn.setAttribute("data-sym", symbol);
  starBtn.onclick = e => toggleWatchlist(symbol, e);

  const badgeEl = document.getElementById("drawerActionBadge");
  badgeEl.innerHTML = rec ? actionBadgeFormatter(rec.Action) : "";

  const body = document.getElementById("drawerBody");
  let html = "";

  if (rec) {
    const p = projectRowForHorizon(rec, recState.horizon === "BEST" ? "BEST" : recState.horizon);
    const dotPct = computeRangeDotPct(curPrice, p._StopLoss, p._Target1);
    const entryP = Number(curPrice || p["Signal Price"]);

    html += `
      <div class="drawer-section">
        <h4>Active Plan (${p._ViewHorizon} • Score ${p._Score}/100)</h4>
        <div class="card-metrics">
          <div><div class="card-metric-label">Current ₹</div><strong>₹${fmtInt(curPrice)}</strong></div>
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
        <div style="margin-top:4px;font-size:11.5px;color:var(--text-secondary)">
          Win Prob: <strong>${fmtPct(rec.Prob_Profit_Pct)}</strong> • Size: <strong>${rec.Position_Size_Hint || "-"}</strong>
        </div>
      </div>

      <div class="drawer-section">
        <h4>Timeframe Comparison</h4>
        <table class="mini-table">
          <thead><tr><th>Horizon</th><th>Score</th><th>Action</th><th>T1 ₹</th><th>SL ₹</th></tr></thead>
          <tbody>
            ${["2W", "1M", "3M"].map(hk => {
              const ph = projectRowForHorizon(rec, hk);
              return `<tr><td><strong>${hk}</strong></td><td>${ph._Score}</td><td>${ph._Action}</td><td>₹${fmtInt(ph._Target1)}</td><td>₹${fmtInt(ph._StopLoss)}</td></tr>`;
            }).join("")}
          </tbody>
        </table>
      </div>

      <div class="drawer-section">
        <h4>Position Size &amp; Risk Calculator</h4>
        <div class="calc-grid">
          <label>Capital (₹)<input id="calcCapital" type="number" value="1000000" min="1000" step="10000" /></label>
          <label>Max Risk %<input id="calcRiskPct" type="number" value="0.5" min="0.25" max="5" step="0.25" /></label>
        </div>
        <div id="calcOutput" style="font-size:12px;"></div>
        <button class="drawer-btn drawer-btn-full" onclick="quickAddFromDrawer('${symbol}', this)">+ Add to My Portfolio</button>
      </div>
    `;

    setTimeout(() => {
      updatePositionCalculator(entryP, Number(p._StopLoss), Number(p._Target1));
      document.getElementById("calcCapital")?.addEventListener("input", () => updatePositionCalculator(entryP, Number(p._StopLoss), Number(p._Target1)));
      document.getElementById("calcRiskPct")?.addEventListener("input", () => updatePositionCalculator(entryP, Number(p._StopLoss), Number(p._Target1)));
    }, 0);
  }

  if (allSigs.length) {
    const items = allSigs.slice(0, 6).map(s => `
      <div style="display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid var(--border);font-size:12px;">
        <span><strong>${s["Signal Type"]}</strong> (${s["Signal Date"]})</span>
        <span>Now ${s["Current Return %"] ?? "-"} • 3M ${s["3M Best %"] ?? "-"}</span>
      </div>
    `).join("");
    html += `<div class="drawer-section"><h4>Recent Signal History (2024+)</h4>${items}</div>`;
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
    : `target="_blank" rel="noopener"`;
  const kiteLinkHtml = (kiteToken || isAndroid)
    ? `<a href="${kiteHref}" ${kiteAttrs}><img class="btn-logo" src="https://www.google.com/s2/favicons?domain=kite.zerodha.com&amp;sz=32" alt="" onerror="this.style.display='none'" />Zerodha</a>`
    : "";

  html += `
    <div class="drawer-links">
      <button class="drawer-btn drawer-btn-primary" onclick="generateStockReport('${symbol}')">📄 Report</button>
      ${kiteLinkHtml}
      <a href="https://www.tradingview.com/chart/?symbol=NSE%3A${encodeURIComponent(symbol)}" target="_blank" rel="noopener"><img class="btn-logo" src="https://www.google.com/s2/favicons?domain=tradingview.com&amp;sz=32" alt="" onerror="this.style.display='none'" />TradingView</a>
      <a href="https://www.screener.in/company/${encodeURIComponent(symbol)}/" target="_blank" rel="noopener"><img class="btn-logo" src="https://www.google.com/s2/favicons?domain=screener.in&amp;sz=32" alt="" onerror="this.style.display='none'" />Screener.in</a>
    </div>
  `;

  body.innerHTML = html;
  document.getElementById("drawerBackdrop").classList.add("open");
  document.getElementById("stockDrawer").classList.add("open");
}

function closeStockDrawer() {
  document.getElementById("drawerBackdrop")?.classList.remove("open");
  document.getElementById("stockDrawer")?.classList.remove("open");
}

window.openStockDrawer = openStockDrawer;
window.closeStockDrawer = closeStockDrawer;
window.quickAddFromDrawer = quickAddFromDrawer;
window.generateStockReport = generateStockReport;
window.toggleWatchlist = toggleWatchlist;
window.removeHolding = removeHolding;
window.switchView = switchView;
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

  document.getElementById("themeToggleBtn")?.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  document.getElementById("openDisclaimerBtn")?.addEventListener("click", openDisclaimerModal);

  document.getElementById("globalSearchInput")?.addEventListener("input", e => {
    const val = e.target.value;
    recState.search = val;
    if (activeView === "recommendations" && dbLoaded) renderRecommendations();
    if (activeView === "signals" && window.refreshAllSignalsView) {
      const sigInput = document.getElementById("sigSearchInput");
      if (sigInput) sigInput.value = val;
      window.refreshAllSignalsView();
    }
  });

  document.getElementById("downloadCSV")?.addEventListener("click", () => {
    if (activeView === "recommendations" && recTableInstance) {
      recTableInstance.download("csv", "stock_recommendations.csv");
    } else if (activeView === "signals" && window.getSignalsTabulator && window.getSignalsTabulator()) {
      window.getSignalsTabulator().download("csv", "stock_signals.csv");
    } else if (activeView === "portfolio" && portfolioTableInstance) {
      portfolioTableInstance.download("csv", "my_portfolio_alerts.csv");
    }
  });

  bindPillGroup("horizonSelector", "data-horizon", val => {
    recState.horizon = val;
    renderRecommendations();
  });
  bindPillGroup("historySelector", "data-days", val => {
    recState.days = parseInt(val, 10) || 30;
    renderRecommendations();
  });
  bindPillGroup("portfolioFilterSelector", "data-pfilter", val => {
    recState.pfilter = val;
    renderRecommendations();
  });
  bindPillGroup("recViewToggle", "data-viewmode", val => {
    recState.viewMode = val;
    renderRecommendations();
  });
  bindPillGroup("recSummary", "data-action", val => {
    recState.entryOnly = false;
    recState.action = val;
    renderRecommendations();
  });

  document.getElementById("portfolioFileInput")?.addEventListener("change", async e => {
    const files = Array.from(e.target.files || []);
    let allTrades = [];
    for (const f of files) {
      const text = await f.text();
      allTrades = allTrades.concat(parseTradebookCSV(text));
    }
    const holdings = aggregateHoldings(allTrades);
    saveLocalPortfolio(holdings);
    renderPortfolioView();
    if (dbLoaded && activeView === "recommendations") renderRecommendations();
  });

  document.getElementById("clearPortfolioBtn")?.addEventListener("click", () => {
    localStorage.removeItem(PORTFOLIO_STORAGE_KEY);
    renderPortfolioView();
    if (dbLoaded && activeView === "recommendations") renderRecommendations();
  });

  document.getElementById("manualAddForm")?.addEventListener("submit", e => {
    e.preventDefault();
    const sym = document.getElementById("manualSym").value.trim().toUpperCase();
    const qty = parseFloat(document.getElementById("manualQty").value);
    const price = parseFloat(document.getElementById("manualPrice").value);
    if (!sym || isNaN(qty) || isNaN(price) || qty <= 0 || price <= 0) return;

    const holdings = getLocalPortfolio();
    const existing = holdings.find(h => h.symbol === sym);
    if (existing) {
      const totalCost = existing.qty * existing.avgPrice + qty * price;
      existing.qty += qty;
      existing.avgPrice = totalCost / existing.qty;
    } else {
      holdings.push({ symbol: sym, qty, totalCost: qty * price, avgPrice: price, lastDate: new Date().toISOString().slice(0, 10) });
    }
    saveLocalPortfolio(holdings);
    e.target.reset();
    renderPortfolioView();
    if (dbLoaded && activeView === "recommendations") renderRecommendations();
  });

  // Load DB immediately for default Recommendations tab
  loadRecommendationsFromDB().catch(err => console.error("Recommendations load failed:", err));

  // Register PWA Service Worker in production; unregister on localhost for instant live edits
  if ("serviceWorker" in navigator) {
    const isLocal = window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";
    if (isLocal) {
      navigator.serviceWorker.getRegistrations().then(regs => regs.forEach(r => r.unregister())).catch(() => {});
    } else {
      navigator.serviceWorker.register("./sw.js").catch(() => {});
    }
  }
});
