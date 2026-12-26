// script.js — All Signals View (Shared StockDB, Instant Search, Stackable Filters, Mobile Cards)

let sigTable = null;
let allSignalsRows = [];
let sigMaxDate = null;
let signalsLoaded = false;
let signalsLoadingPromise = null;

const sigState = {
  search: "",
  sigType: "ALL",
  rangeDays: "90",   // 7 | 30 | 90 | 365 | ALL
  quick: "reset",    // reset | strong | momentum | lowrisk
  colPreset: "OVERVIEW", // OVERVIEW | FULL
  viewMode: "AUTO"   // AUTO | TABLE | CARDS
};

const OVERVIEW_FIELDS = new Set([
  "Symbol",
  "Company Name",
  "Sector",
  "Signal Type",
  "Signal Date",
  "Signal Price",
  "Current Price",
  "Current Return %",
  "1M Best %",
  "3M Best %",
  "6M Best %",
  "Max Drawdown %"
]);

function parseSigPercent(val) {
  return parseFloat((val || "0").toString().replace(/[^\d.-]/g, "")) || 0;
}

function updateHeaderLastUpdated(val) {
  const el = document.getElementById("lastUpdated");
  if (!el) return;
  if (!val) {
    el.textContent = "Updated: N/A";
    return;
  }
  const formatted = window.StockDB.formatLastUpdated
    ? window.StockDB.formatLastUpdated(val)
    : new Date(val).toLocaleDateString("en-IN", { day: "numeric", month: "short" });
  const src = window.StockDB.getSourceLabel();
  el.textContent = src ? `${formatted} (${src})` : `Updated: ${formatted}`;
}

async function ensureSignalsLoaded() {
  if (signalsLoaded) return allSignalsRows;
  if (!signalsLoadingPromise) {
    signalsLoadingPromise = (async () => {
      const [rows, core] = await Promise.all([
        window.StockDB.loadSignals(),
        window.StockDB.loadCore ? window.StockDB.loadCore().catch(() => null) : Promise.resolve(null)
      ]);
      const secMap = (core && core.sectors) || {};
      const rawRows = Array.isArray(rows) ? rows : [];
      allSignalsRows = rawRows.map(r => {
        const sym = String(r["Symbol"] || "").toUpperCase();
        const sectorVal = (secMap[sym] && secMap[sym][0]) ? secMap[sym][0] : "-";
        const enriched = {};
        let inserted = false;
        Object.keys(r).forEach(k => {
          enriched[k] = r[k];
          if (k === "Company Name") {
            enriched["Sector"] = sectorVal;
            inserted = true;
          }
        });
        if (!inserted) {
          return Object.assign({ "Sector": sectorVal }, enriched);
        }
        return enriched;
      });
      const dates = allSignalsRows
        .map(r => r["Signal Date"])
        .filter(Boolean)
        .sort();
      sigMaxDate = dates.length ? new Date(dates[dates.length - 1]) : new Date();
      signalsLoaded = true;
      const lu =
        (window.StockDB.getLastUpdatedAtValue && window.StockDB.getLastUpdatedAtValue()) ||
        (window.StockDB.getLastUpdatedValue && window.StockDB.getLastUpdatedValue());
      if (lu) updateHeaderLastUpdated(lu);
      return allSignalsRows;
    })().catch(err => {
      signalsLoadingPromise = null;
      console.error("All Signals load failed:", err);
      return [];
    });
  }
  return signalsLoadingPromise;
}

function getFilteredSignals() {
  const q = (document.getElementById("globalSearchInput")?.value || "").trim().toLowerCase();

  return allSignalsRows.filter(d => {
    if (q) {
      const sym = String(d["Symbol"] || "").toLowerCase();
      const comp = String(d["Company Name"] || "").toLowerCase();
      const sec = String(d["Sector"] || "").toLowerCase();
      const inNote = Boolean(window.UserState && window.UserState.matchesNoteQuery(d["Symbol"], q));
      if (!sym.includes(q) && !comp.includes(q) && !sec.includes(q) && !inNote) return false;
    }

    if (sigState.sigType !== "ALL") {
      const st = String(d["Signal Type"] || "");
      if (sigState.sigType === "Early/Steady") {
        if (!st.includes("Early") && !st.includes("Steady")) return false;
      } else if (st !== sigState.sigType) {
        return false;
      }
    }

    if (sigState.rangeDays !== "ALL" && sigMaxDate && d["Signal Date"]) {
      const dt = new Date(d["Signal Date"]);
      const diffDays = (sigMaxDate - dt) / (1000 * 60 * 60 * 24);
      if (diffDays > Number(sigState.rangeDays)) return false;
    }

    if (sigState.quick !== "reset") {
      const best1M = parseSigPercent(d["1M Best %"]);
      const best3M = parseSigPercent(d["3M Best %"]);
      const maxRet = parseSigPercent(d["Max Return %"]);
      const dd = parseSigPercent(d["Max Drawdown %"]);
      const current = parseSigPercent(d["Current Return %"]);

      if (sigState.quick === "strong") {
        if (!((best1M > 10 || best3M > 15 || maxRet > 20) && dd > -5)) return false;
      } else if (sigState.quick === "momentum") {
        if (!(current > 5)) return false;
      } else if (sigState.quick === "lowrisk") {
        if (!(dd > -5)) return false;
      } else if (sigState.quick === "bigwinners") {
        if (!(maxRet >= 20)) return false;
      }
    }

    return true;
  });
}

function buildSignalColumns(sampleRow) {
  const isMobile = window.innerWidth < 768;
  return Object.keys(sampleRow).map(c => {
    const isNumericCol = c.includes("%") || c.includes("Price") || c === "Days to Peak";
    let sorter = "string";
    if (isNumericCol) {
      sorter = (a, b) => {
        const num = v => parseFloat((v || "0").toString().replace(/[^\d.-]/g, "")) || 0;
        return num(a) - num(b);
      };
    } else if (c === "Signal Date") {
      sorter = (a, b) => new Date(a) - new Date(b);
    }

    const visible = sigState.colPreset === "FULL" || OVERVIEW_FIELDS.has(c);
    let minWidth = 96;
    if (c === "Symbol") minWidth = isMobile ? 128 : 165;
    else if (c === "Company Name") minWidth = 165;
    else if (c === "Signal Type") minWidth = 142;
    else if (c === "Signal Date") minWidth = 106;
    else if (c === "Sector") minWidth = 120;

    const colDef = {
      title: c,
      field: c,
      visible,
      minWidth,
      headerFilter: "input",
      sorter,
      frozen: c === "Symbol",
      formatter: cell => {
        const val = cell.getValue();
        if (c === "Symbol" && val) {
          const isStarred = window.getWatchlist ? window.getWatchlist().has(val) : false;
          const star = window.getWatchlistIconHtml
            ? window.getWatchlistIconHtml(isStarred)
            : (isStarred
              ? `<svg class="ui-icon watch-icon" viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/></svg>`
              : `<svg class="ui-icon watch-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/></svg>`);
          const starCls = isStarred ? "starred" : "";
          const starTip = isStarred ? "Remove from Watchlist" : "Add to Watchlist";
          const starBtn = `<button class="star-btn ${starCls}" data-sym="${val}" title="${starTip}" aria-label="${starTip}" onclick="toggleWatchlist('${val}', event)">${star}</button>`;
          const pb = window.PortfolioEngine && typeof window.PortfolioEngine.getPortfolioBadgeHtml === "function"
            ? window.PortfolioEngine.getPortfolioBadgeHtml(val)
            : "";
          const nb = window.getNewsBadgeHtml ? window.getNewsBadgeHtml(val) : "";
          const ub = window.UserState ? window.UserState.getInlineBadgesHtml(val) : "";
          return `${starBtn}${val}${pb ? ` ${pb}` : ""}${nb ? ` ${nb}` : ""}${ub}`;
        }
        if (typeof val === "string" && val.includes("%")) {
          const num = parseFloat(val.replace(/[^\d.-]/g, ""));
          if (num > 0) return `<span class="positive">${val}</span>`;
          if (num < 0) return `<span class="negative">${val}</span>`;
        }
        return val ?? "-";
      }
    };
    if (c === "Company Name") colDef.maxWidth = 260;
    if (isNumericCol) colDef.hozAlign = "right";
    return colDef;
  });
}

function renderSignalsCards(rows) {
  const wrap = document.getElementById("signalsCardsContainer");
  if (!wrap) return;
  const slice = rows.slice(0, 60);
  if (!slice.length) {
    wrap.innerHTML = `<div class="empty-portfolio-card">No signals match your current filters.</div>`;
    return;
  }

  const portStatus = window.PortfolioEngine && typeof window.PortfolioEngine.getPortfolioSymbolStatus === "function"
    ? window.PortfolioEngine.getPortfolioSymbolStatus()
    : null;
  const watchlist = window.getWatchlist ? window.getWatchlist() : new Set();

  wrap.innerHTML = slice.map(d => {
    const curRet = parseSigPercent(d["Current Return %"]);
    const retCls = curRet >= 0 ? "positive" : "negative";
    const secStr = d["Sector"] && d["Sector"] !== "-" ? ` • ${d["Sector"]}` : "";
    const sym = d["Symbol"];
    const isStarred = watchlist.has(sym);
    const star = window.getWatchlistIconHtml
      ? window.getWatchlistIconHtml(isStarred)
      : (isStarred
        ? `<svg class="ui-icon watch-icon" viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/></svg>`
        : `<svg class="ui-icon watch-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/></svg>`);
    const starCls = isStarred ? "starred" : "";
    const starTip = isStarred ? "Remove from Watchlist" : "Add to Watchlist";
    const starBtn = `<button class="star-btn ${starCls}" data-sym="${sym}" title="${starTip}" aria-label="${starTip}" onclick="toggleWatchlist('${sym}', event)">${star}</button>`;
    const pb = window.PortfolioEngine && typeof window.PortfolioEngine.getPortfolioBadgeHtml === "function"
      ? window.PortfolioEngine.getPortfolioBadgeHtml(sym, portStatus)
      : "";
    const nb = window.getNewsBadgeHtml ? window.getNewsBadgeHtml(sym) : "";
    const ub = window.UserState ? window.UserState.getInlineBadgesHtml(sym) : "";
    return `
      <div class="stock-card" onclick="window.openStockDrawer && window.openStockDrawer('${sym}')">
        <div class="card-top">
          <div class="card-sym">${starBtn}${sym}${pb ? ` ${pb}` : ""}${nb ? ` ${nb}` : ""}${ub}</div>
          <span class="status-pill status-neutral">${d["Signal Type"]}</span>
        </div>
        <div class="card-sub">${d["Company Name"] || d["Symbol"]}${secStr} • ${d["Signal Date"]}</div>
        <div class="card-metrics">
          <div><div class="card-metric-label">Sig / Now ₹</div><strong>${d["Signal Price"] ?? "-"} → ${d["Current Price"] ?? "-"}</strong></div>
          <div><div class="card-metric-label">Current</div><strong class="${retCls}">${d["Current Return %"] ?? "-"}</strong></div>
          <div><div class="card-metric-label">1M / 3M / 6M Best</div><strong>${d["1M Best %"] ?? "-"} / ${d["3M Best %"] ?? "-"} / ${d["6M Best %"] ?? "-"}</strong></div>
        </div>
        <div class="card-bottom">
          <span>Max DD: <strong class="negative">${d["Max Drawdown %"] ?? "-"}</strong></span>
          <span>Peak: <strong>${d["Days to Peak"] ?? "-"}d</strong></span>
        </div>
      </div>
    `;
  }).join("");
}

function renderSignalsView() {
  const useCards = sigState.viewMode === "CARDS" || (sigState.viewMode === "AUTO" && window.innerWidth < 768);
  const tableWrap = document.getElementById("tableContainer");
  const cardsWrap = document.getElementById("signalsCardsContainer");

  if (!signalsLoaded) {
    const sigView = document.getElementById("signalsView");
    if (sigView && sigView.style.display === "none") return;
    if (useCards && cardsWrap) {
      if (tableWrap) tableWrap.style.display = "none";
      cardsWrap.style.display = "grid";
      cardsWrap.innerHTML = `<div class="empty-portfolio-card">Loading 2025+ signals…</div>`;
    } else if (tableWrap) {
      tableWrap.style.display = "block";
      if (cardsWrap) cardsWrap.style.display = "none";
    }
    ensureSignalsLoaded().then(() => {
      if (signalsLoaded) renderSignalsView();
    });
    return;
  }

  if (!allSignalsRows.length) return;
  const filtered = getFilteredSignals();

  if (useCards) {
    if (tableWrap) tableWrap.style.display = "none";
    if (cardsWrap) cardsWrap.style.display = "grid";
    renderSignalsCards(filtered);
    return;
  }

  if (tableWrap) tableWrap.style.display = "block";
  if (cardsWrap) cardsWrap.style.display = "none";

  const sigView = document.getElementById("signalsView");
  if (sigView && sigView.style.display === "none") return;

  const cols = buildSignalColumns(allSignalsRows[0]);
  if (sigTable) {
    sigTable.setColumns(cols);
    sigTable.replaceData(filtered);
    requestAnimationFrame(() => sigTable.redraw(true));
  } else {
    sigTable = new Tabulator("#table", {
      data: filtered,
      layout: "fitDataStretch",
      maxHeight: "68vh",
      pagination: "local",
      paginationSize: 25,
      columns: cols,
      initialSort: [{ column: "Signal Date", dir: "desc" }]
    });
    sigTable.on("rowClick", (e, row) => {
      const sym = row.getData()["Symbol"];
      if (sym && window.openStockDrawer) window.openStockDrawer(sym);
    });
  }
}

window.getAllSignalsRows = () => allSignalsRows;
window.ensureSignalsLoaded = ensureSignalsLoaded;
window.isSignalsLoaded = () => signalsLoaded;
window.ensureFullSignalsLoaded = () => allSignalsRows;
window.getSignalsTabulator = () => sigTable;
window.refreshAllSignalsView = renderSignalsView;

document.addEventListener("DOMContentLoaded", () => {
  const bindGroup = (id, attr, cb) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.querySelectorAll("button").forEach(btn => {
      btn.addEventListener("click", () => {
        el.querySelectorAll("button").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        cb(btn.getAttribute(attr));
      });
    });
  };

  bindGroup("sigRangeSelector", "data-range", v => {
    sigState.rangeDays = v;
    renderSignalsView();
  });

  bindGroup("sigColPreset", "data-cols", v => {
    sigState.colPreset = v;
    if (v === "FULL" && window.innerWidth < 768 && sigState.viewMode !== "TABLE") {
      sigState.viewMode = "TABLE";
      document.querySelectorAll("#sigViewToggle button").forEach(b => {
        b.classList.toggle("active", b.getAttribute("data-viewmode") === "TABLE");
      });
    }
    renderSignalsView();
  });

  bindGroup("sigViewToggle", "data-viewmode", v => {
    sigState.viewMode = v;
    renderSignalsView();
  });

  bindGroup("quickFilters", "data-filter", v => {
    sigState.quick = v;
    renderSignalsView();
  });
});
