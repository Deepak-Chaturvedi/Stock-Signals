// recommendations.js — 3-Tab Multi-Horizon Recommendations & 100% Browser-Local Portfolio

const PORTFOLIO_STORAGE_KEY = "stock_signals_private_portfolio_v1";

let recTableInstance = null;
let portfolioTableInstance = null;
let dbLoaded = false;
let cachedRecommendations = [];
let cachedPerfSummary = [];
let cachedModelAudit = [];
let cachedPriceMap = {};

const recState = {
  horizon: "BEST",   // BEST | 2W | 1M | 3M
  days: 30,          // 30 | 90 | 180 | 365
  pfilter: "ALL",    // ALL | HELD | NEW
  action: "ALL"      // ALL | STRONG BUY | BUY | BOOK PARTIAL | HOLD | EXIT | AVOID | SELL
};

function fmtInt(v) {
  if (v === null || v === undefined || v === "" || isNaN(Number(v))) return "-";
  return String(Math.round(Number(v)));
}

function fmtPct(v, signed = false) {
  if (v === null || v === undefined || v === "" || isNaN(Number(v))) return "-";
  const r = Math.round(Number(v));
  return `${signed && r >= 0 ? "+" : ""}${r}%`;
}

function switchView(view) {
  const views = {
    signals: document.getElementById("signalsView"),
    recommendations: document.getElementById("recommendationsView"),
    portfolio: document.getElementById("portfolioView")
  };
  const tabs = {
    signals: document.getElementById("tabSignals"),
    recommendations: document.getElementById("tabRecs"),
    portfolio: document.getElementById("tabPortfolio")
  };

  Object.keys(views).forEach(k => {
    if (views[k]) views[k].style.display = k === view ? "block" : "none";
    if (tabs[k]) tabs[k].classList.toggle("active", k === view);
  });

  if (view === "recommendations" || view === "portfolio") {
    if (!dbLoaded) {
      loadRecommendationsFromDB().then(() => {
        if (view === "portfolio") renderPortfolioView();
      });
    } else if (view === "recommendations") {
      renderRecommendations();
    } else if (view === "portfolio") {
      renderPortfolioView();
    }
  }
}

async function fetchStocksDbBuffer() {
  const urlBranch = new URLSearchParams(window.location.search).get("branch");
  const isLocal = window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1";

  const urls = [];
  if (urlBranch) {
    const safeBranch = encodeURIComponent(urlBranch).replace(/%2F/g, "/");
    urls.push(`https://raw.githubusercontent.com/Deepak-Chaturvedi/Stock-Signals/${safeBranch}/data/stocks.db`);
  } else {
    if (isLocal) urls.push("../data/stocks.db");
    urls.push("https://raw.githubusercontent.com/Deepak-Chaturvedi/Stock-Signals/main/data/stocks.db");
  }

  for (const url of urls) {
    try {
      const res = await fetch(url);
      if (res.ok) return await res.arrayBuffer();
    } catch (err) {
      console.warn("DB fetch failed for", url, err);
    }
  }
  throw new Error("Could not load stocks.db from any source");
}

function queryToObjects(db, sql) {
  try {
    const res = db.exec(sql);
    if (!res.length || !res[0].values.length) return [];
    const cols = res[0].columns;
    return res[0].values.map(r => {
      const obj = {};
      cols.forEach((c, i) => { obj[c] = r[i]; });
      return obj;
    });
  } catch (e) {
    console.warn("Query skipped:", e);
    return [];
  }
}

async function loadRecommendationsFromDB() {
  const SQL = await initSqlJs({
    locateFile: file => `https://cdnjs.cloudflare.com/ajax/libs/sql.js/1.8.0/${file}`
  });

  const buf = await fetchStocksDbBuffer();
  const db = new SQL.Database(new Uint8Array(buf));

  try {
    const priceRes = db.exec("SELECT UPPER(SYMBOL) AS Symbol, Close FROM STOCK_PRICES;");
    if (priceRes.length && priceRes[0].values.length) {
      priceRes[0].values.forEach(([sym, close]) => {
        if (close !== null && !isNaN(Number(close))) {
          cachedPriceMap[sym] = Number(close);
        }
      });
    }
  } catch (e) {
    console.warn("Could not load STOCK_PRICES:", e);
  }

  cachedRecommendations = queryToObjects(db, window.QUERY_RECOMMENDATIONS);
  cachedPerfSummary = queryToObjects(db, window.QUERY_SIGNAL_PERFORMANCE_SUMMARY);
  cachedModelAudit = queryToObjects(db, window.QUERY_MODEL_PERFORMANCE_LOG);
  dbLoaded = true;

  renderRegimeBanner();
  renderGuideTables();
  renderRecommendations();
}

function renderRegimeBanner() {
  const el = document.getElementById("regimeBanner");
  if (!el) return;
  if (!cachedRecommendations.length) {
    el.innerHTML = "No recommendation data available.";
    return;
  }
  const sample = cachedRecommendations[0];
  const regime = sample.Market_Breadth_Regime || "NEUTRAL";
  const wr = sample.Breadth_WR_1M_Pct != null ? fmtPct(sample.Breadth_WR_1M_Pct) : "N/A";
  const cls = regime === "HOT" ? "regime-hot" : (regime === "COLD" ? "regime-cold" : "regime-neutral");
  const desc = regime === "HOT"
    ? "Strong signal breadth — full 2W/1M/3M setups active."
    : (regime === "COLD"
      ? "Weak short-term breadth — 2W/1M scores tightened; focus on 3M setups or cash."
      : "Mixed breadth — be selective, respect Entry Zones & Stop-Losses.");
  el.className = `regime-banner ${cls}`;
  el.innerHTML = `<strong>Signal Breadth Regime: ${regime}</strong> (Rolling 1M Win Rate: ${wr}) — ${desc}`;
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
   Browser-Local Portfolio CSV Storage (Zero Server/Git)
   ========================================================== */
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
   Tab 2: Recommendations (Multi-Horizon, 12M History)
   ========================================================== */
function projectRowForHorizon(r, horizon) {
  const h = horizon === "BEST" ? (r.Best_Horizon || "3M") : horizon;
  const sigP = Number(r["Signal Price"] || 0);
  const score = h === "2W" ? r.Score_2W : (h === "1M" ? r.Score_1M : (h === "3M" ? r.Score_3M : r.Score));
  const action = h === "2W" ? r.Action_2W : (h === "1M" ? r.Action_1M : (h === "3M" ? r.Action_3M : r.Action));
  const status = h === "2W" ? r.Status_2W : (h === "1M" ? r.Status_1M : (h === "3M" ? r.Status_3M : r.Trade_Status));
  const t1 = h === "2W" ? r.Target1_2W : (h === "1M" ? r.Target1_1M : (h === "3M" ? r.Target1_3M : r.Target1_Price));
  const sl = h === "2W" ? r.SL_2W : (h === "1M" ? r.SL_1M : (h === "3M" ? r.SL_3M : r.Stop_Loss_Price));
  const expNet = h === "2W" ? r.Exp_Net_2W : (h === "1M" ? r.Exp_Net_1M : (h === "3M" ? r.Exp_Net_3M : r.Expected_Net_Return_Pct));
  const maxHold = h === "2W" ? 14 : (h === "1M" ? 30 : 90);
  const trailPct = h === "2W" ? 4.0 : (h === "1M" ? 6.0 : 10.0);

  const expProfitPct = sigP > 0 && t1 ? Number((((t1 / sigP) - 1) * 100).toFixed(1)) : r.Expected_Profit_Pct;
  const expLossPct = sigP > 0 && sl ? Number((((sl / sigP) - 1) * 100).toFixed(1)) : r.Expected_Loss_Pct;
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
  const v = cell.getValue() || "HOLD";
  const clsMap = {
    "STRONG BUY": "strong-buy",
    "BUY": "buy",
    "BOOK PARTIAL": "book-partial",
    "HOLD": "hold",
    "EXIT": "exit",
    "AVOID": "avoid",
    "SELL": "sell"
  };
  const cls = clsMap[v] || "hold";
  return `<span class="action-badge action-${cls}">${v}</span>`;
}

function statusPillFormatter(cell) {
  const v = cell.getValue() || "";
  let cls = "status-neutral";
  if (v.includes("ENTRY ZONE")) cls = "status-entry";
  else if (v.includes("TARGET 1")) cls = "status-target";
  else if (v.includes("STOP HIT") || v.includes("BEARISH")) cls = "status-stop";
  else if (v.includes("EXTENDED") || v.includes("TIME STOP")) cls = "status-warn";
  return `<span class="status-pill ${cls}">${v}</span>`;
}

function renderRecommendations() {
  const holdings = getLocalPortfolio();
  const heldSet = new Set(holdings.map(h => h.symbol));

  let rows = cachedRecommendations
    .filter(r => (r.Days_Since_Signal ?? 0) <= recState.days)
    .map(r => {
      const proj = projectRowForHorizon(r, recState.horizon);
      proj._IsHeld = heldSet.has(r.Symbol);
      return proj;
    });

  if (recState.pfilter === "HELD") {
    rows = rows.filter(r => r._IsHeld);
  } else if (recState.pfilter === "NEW") {
    rows = rows.filter(r => !r._IsHeld);
  }

  if (recState.action !== "ALL") {
    rows = rows.filter(r => r._Action === recState.action);
  }

  rows.sort((a, b) => (b._Score - a._Score) || (a.Days_Since_Signal - b.Days_Since_Signal));

  const columns = [
    {
      title: "Symbol",
      field: "Symbol",
      frozen: true,
      width: 130,
      formatter: cell => {
        const d = cell.getRow().getData();
        const badge = d._IsHeld ? ' <span class="held-tag" title="In My Portfolio">HELD</span>' : "";
        return `${cell.getValue()}${badge}`;
      }
    },
    { title: "Action", field: "_Action", width: 125, formatter: actionBadgeFormatter },
    { title: "Score", field: "_Score", width: 75, hozAlign: "right" },
    { title: "Horizon", field: "_ViewHorizon", width: 80, hozAlign: "center" },
    { title: "Live Status", field: "_Status", width: 165, formatter: statusPillFormatter },
    { title: "Signal Type", field: "Signal Type", width: 135 },
    { title: "Date", field: "Signal Date", width: 105 },
    { title: "Entry Zone ₹", field: "_EntryZone", width: 120, hozAlign: "right" },
    { title: "Current ₹", field: "Current Price", width: 95, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
    {
      title: "Return %",
      field: "Return %",
      width: 90,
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
      width: 125,
      hozAlign: "right",
      formatter: c => {
        const d = c.getRow().getData();
        return `${fmtInt(c.getValue())} <span class="positive">(${fmtPct(d._ExpProfitPct, true)})</span>`;
      }
    },
    {
      title: "Stop-Loss ₹ (-%)",
      field: "_StopLoss",
      width: 125,
      hozAlign: "right",
      formatter: c => {
        const d = c.getRow().getData();
        return `${fmtInt(c.getValue())} <span class="negative">(${fmtPct(d._ExpLossPct)})</span>`;
      }
    },
    { title: "Trail %", field: "_TrailPct", width: 75, hozAlign: "right", formatter: c => fmtPct(c.getValue()) },
    { title: "R:R", field: "_RR", width: 65, hozAlign: "right" },
    {
      title: "Exp Net %",
      field: "_ExpNet",
      width: 95,
      hozAlign: "right",
      formatter: c => {
        const v = c.getValue();
        if (v === null || v === undefined) return "-";
        return `<span class="${v >= 0 ? "positive" : "negative"}">${fmtPct(v, true)}</span>`;
      }
    },
    { title: "Hold Days", field: "_MaxHold", width: 90, hozAlign: "right" },
    { title: "Size Hint", field: "Position_Size_Hint", width: 120 },
    { title: "Rationale", field: "Rationale", width: 320 }
  ];

  if (recTableInstance) {
    recTableInstance.replaceData(rows);
  } else {
    recTableInstance = new Tabulator("#recTable", {
      data: rows,
      columns,
      layout: "fitData",
      pagination: "local",
      paginationSize: 25,
      movableColumns: true
    });
  }
}

/* ==========================================================
   Tab 3: My Portfolio (100% Browser-Local, Zero Preload)
   ========================================================== */
function renderPortfolioView() {
  const holdings = getLocalPortfolio();
  const statusEl = document.getElementById("portfolioStatus");
  const clearBtn = document.getElementById("clearPortfolioBtn");
  const emptyCard = document.getElementById("portfolioEmptyState");
  const tableWrap = document.getElementById("portfolioTableContainer");
  const kpiEl = document.getElementById("portfolioKpis");

  if (!holdings.length) {
    statusEl.textContent = "No CSV uploaded yet. Upload your Zerodha / Tradebook transactions CSV to track live P&L and exit alerts locally.";
    clearBtn.style.display = "none";
    emptyCard.style.display = "block";
    tableWrap.style.display = "none";
    kpiEl.style.display = "none";
    return;
  }

  statusEl.textContent = `${holdings.length} open position(s) loaded locally (private to your browser — never uploaded).`;
  clearBtn.style.display = "inline-block";
  emptyCard.style.display = "none";
  tableWrap.style.display = "block";
  kpiEl.style.display = "grid";

  const recMap = {};
  cachedRecommendations.forEach(r => {
    if (!recMap[r.Symbol] || r.Score > recMap[r.Symbol].Score) {
      recMap[r.Symbol] = r;
    }
  });

  let totalInvested = 0;
  let totalCurrent = 0;
  let winners = 0;
  let losers = 0;

  const rows = holdings.map(h => {
    const rec = recMap[h.symbol];
    const curPrice = cachedPriceMap[h.symbol] || (rec ? Number(rec["Current Price"]) : null);
    const invested = h.qty * h.avgPrice;
    const currentVal = curPrice ? h.qty * curPrice : invested;
    const pnlRs = curPrice ? currentVal - invested : 0;
    const pnlPct = curPrice && h.avgPrice > 0 ? Number((((curPrice / h.avgPrice) - 1) * 100).toFixed(2)) : null;

    totalInvested += invested;
    totalCurrent += currentVal;
    if (pnlPct !== null) {
      if (pnlPct >= 0) winners++;
      else losers++;
    }

    const t1 = rec ? Number(rec.Target1_Price) : Number((h.avgPrice * 1.15).toFixed(2));
    const sl = rec ? Number(rec.Stop_Loss_Price) : Number((h.avgPrice * 0.90).toFixed(2));

    let action = "HOLD";
    let status = "ACTIVE";
    let rationale = rec ? rec.Rationale : `No recent signal — using default +15% T1 / -10% SL`;

    if (curPrice && curPrice <= sl) {
      action = "EXIT";
      status = "STOP HIT";
      rationale = `Current ₹${fmtInt(curPrice)} <= Stop-Loss ₹${fmtInt(sl)} — cut loss.`;
    } else if (curPrice && curPrice >= t1) {
      action = "BOOK PARTIAL";
      status = "TARGET 1 HIT — TRAIL";
      rationale = `Current ₹${fmtInt(curPrice)} >= Target 1 ₹${fmtInt(t1)} — book 40% & trail rest.`;
    } else if (rec && rec.Action === "SELL") {
      action = "SELL";
      status = "BEARISH SIGNAL";
    } else if (rec && (rec.Action === "STRONG BUY" || rec.Action === "BUY")) {
      action = "BUY";
      status = rec.Trade_Status;
      rationale = `Held + ${rec.Action} signal (${rec.Score}/100) — can add/hold.`;
    } else if (pnlPct !== null && pnlPct < -12) {
      action = "EXIT";
      status = "DRAWDOWN > 12%";
    }

    return {
      Symbol: h.symbol,
      Qty: Number(h.qty.toFixed(2)),
      AvgBuy: Number(h.avgPrice.toFixed(2)),
      CurrentPrice: curPrice ? Number(curPrice.toFixed(2)) : null,
      Invested: Number(invested.toFixed(0)),
      CurrentValue: Number(currentVal.toFixed(0)),
      PnlRs: Number(pnlRs.toFixed(0)),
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
    <div class="kpi-card"><div class="kpi-label">Invested</div><div class="kpi-val">₹${totalInvested.toLocaleString("en-IN", { maximumFractionDigits: 0 })}</div></div>
    <div class="kpi-card"><div class="kpi-label">Current Value</div><div class="kpi-val">₹${totalCurrent.toLocaleString("en-IN", { maximumFractionDigits: 0 })}</div></div>
    <div class="kpi-card"><div class="kpi-label">Overall P&amp;L</div><div class="kpi-val ${pnlCls}">${totalPnl >= 0 ? "+" : ""}₹${totalPnl.toLocaleString("en-IN", { maximumFractionDigits: 0 })} (${fmtPct(totalPnlPct, true)})</div></div>
    <div class="kpi-card"><div class="kpi-label">Positions (W / L)</div><div class="kpi-val">${holdings.length} (${winners}W / ${losers}L)</div></div>
  `;

  const columns = [
    { title: "Symbol", field: "Symbol", frozen: true, width: 120 },
    { title: "Action", field: "Action", width: 125, formatter: actionBadgeFormatter },
    { title: "Live Status", field: "Status", width: 165, formatter: statusPillFormatter },
    { title: "Qty", field: "Qty", width: 75, hozAlign: "right" },
    { title: "Avg Buy ₹", field: "AvgBuy", width: 95, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
    { title: "Current ₹", field: "CurrentPrice", width: 95, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
    {
      title: "P&L ₹",
      field: "PnlRs",
      width: 100,
      hozAlign: "right",
      formatter: c => {
        const v = c.getValue();
        return `<span class="${v >= 0 ? "positive" : "negative"}">${v >= 0 ? "+" : ""}₹${Number(v).toLocaleString("en-IN")}</span>`;
      }
    },
    {
      title: "P&L %",
      field: "PnlPct",
      width: 90,
      hozAlign: "right",
      formatter: c => {
        const v = c.getValue();
        if (v === null || v === undefined) return "-";
        return `<span class="${v >= 0 ? "positive" : "negative"}">${fmtPct(v, true)}</span>`;
      }
    },
    { title: "Target 1 ₹", field: "Target1", width: 95, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
    { title: "Stop-Loss ₹", field: "StopLoss", width: 100, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
    { title: "Active Signal", field: "ActiveSignal", width: 170 },
    { title: "Rationale", field: "Rationale", width: 320 }
  ];

  if (portfolioTableInstance) {
    portfolioTableInstance.replaceData(rows);
  } else {
    portfolioTableInstance = new Tabulator("#portfolioTable", {
      data: rows,
      columns,
      layout: "fitData",
      pagination: "local",
      paginationSize: 25,
      movableColumns: true
    });
  }
}

/* ==========================================================
   Event Listeners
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
  bindPillGroup("recSummary", "data-action", val => {
    recState.action = val;
    renderRecommendations();
  });

  const fileInput = document.getElementById("portfolioFileInput");
  const clearBtn = document.getElementById("clearPortfolioBtn");

  if (fileInput) {
    fileInput.addEventListener("change", async e => {
      const files = Array.from(e.target.files || []);
      let allTrades = [];
      for (const f of files) {
        const text = await f.text();
        allTrades = allTrades.concat(parseTradebookCSV(text));
      }
      const holdings = aggregateHoldings(allTrades);
      saveLocalPortfolio(holdings);
      renderPortfolioView();
      if (recTableInstance) renderRecommendations();
    });
  }

  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      localStorage.removeItem(PORTFOLIO_STORAGE_KEY);
      renderPortfolioView();
      if (recTableInstance) renderRecommendations();
    });
  }
});
