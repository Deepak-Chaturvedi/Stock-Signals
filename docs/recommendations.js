// recommendations.js — Client-side Recommendations & Private Portfolio (Zero Server/Git Storage)

const PORTFOLIO_STORAGE_KEY = "stock_signals_private_portfolio_v1";
let recTableInstance = null;
let cachedRecommendations = [];
let cachedPriceMap = {};

function switchView(view) {
  const sigView = document.getElementById("signalsView");
  const recView = document.getElementById("recommendationsView");
  const tabSig = document.getElementById("tabSignals");
  const tabRec = document.getElementById("tabRecs");

  if (view === "recommendations") {
    sigView.style.display = "none";
    recView.style.display = "block";
    tabSig.classList.remove("active");
    tabRec.classList.add("active");
    if (!recTableInstance) {
      loadRecommendationsFromDB();
    }
  } else {
    recView.style.display = "none";
    sigView.style.display = "block";
    tabRec.classList.remove("active");
    tabSig.classList.add("active");
  }
}

async function loadRecommendationsFromDB() {
  const SQL = await initSqlJs({
    locateFile: file => `https://cdnjs.cloudflare.com/ajax/libs/sql.js/1.8.0/${file}`
  });

  const branch = "main";
  const url = `https://raw.githubusercontent.com/Deepak-Chaturvedi/Stock-Signals/${branch}/data/stocks.db`;
  const res = await fetch(url);
  const buf = await res.arrayBuffer();
  const db = new SQL.Database(new Uint8Array(buf));

  // Load latest prices for portfolio P&L calculation
  try {
    const priceRes = db.exec("SELECT UPPER(SYMBOL) AS Symbol, Close FROM STOCK_PRICES;");
    if (priceRes.length && priceRes[0].values.length) {
      priceRes[0].values.forEach(([sym, close]) => {
        cachedPriceMap[sym] = Number(close);
      });
    }
  } catch (e) {
    console.warn("Could not load STOCK_PRICES:", e);
  }

  // Load recommendations
  try {
    const recRes = db.exec(window.QUERY_RECOMMENDATIONS);
    if (recRes.length && recRes[0].values.length) {
      const cols = recRes[0].columns;
      cachedRecommendations = recRes[0].values.map(r => {
        const obj = {};
        cols.forEach((c, i) => obj[c] = r[i]);
        return obj;
      });
    }
  } catch (e) {
    console.warn("SIGNAL_RECOMMENDATIONS table not found yet:", e);
    cachedRecommendations = [];
  }

  renderRecommendations();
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
    qty: headers.indexOf("quantity"),
    price: headers.indexOf("price")
  };
  if (idx.symbol === -1 || idx.qty === -1 || idx.price === -1) return [];

  const trades = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(",").map(c => c.trim().replace(/"/g, ""));
    if (cols.length <= idx.price) continue;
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

function mergePortfolioWithRecommendations(recs, holdings) {
  const recMap = {};
  recs.forEach(r => { recMap[r.Symbol] = r; });

  const portfolioRows = holdings.map(h => {
    const rec = recMap[h.symbol];
    const curPrice = cachedPriceMap[h.symbol] || (rec ? rec["Current Price"] : null);
    const pnlPct = curPrice && h.avgPrice > 0 ? Number((((curPrice / h.avgPrice) - 1) * 100).toFixed(2)) : null;

    let action = "HOLD";
    let rationale = `Held (${h.qty} @ ₹${h.avgPrice.toFixed(1)})`;
    if (rec) {
      if (rec.Action === "SELL") {
        action = "SELL";
        rationale = `Held + ${rec.Rationale}`;
      } else if (rec.Action === "REDUCE" || (pnlPct !== null && pnlPct < -12)) {
        action = "REDUCE";
        rationale = `Held (${pnlPct !== null ? pnlPct + "%" : "N/A"} P&L) — ${rec.Rationale}`;
      } else if (rec.Action === "BUY") {
        action = "HOLD";
        rationale = `Held & Strong Signal (${rec.Score}/100)`;
      }
    } else if (pnlPct !== null && pnlPct < -15) {
      action = "REDUCE";
      rationale = `Held (${pnlPct}% P&L — risk check)`;
    }

    return {
      Symbol: h.symbol,
      "Company Name": rec ? rec["Company Name"] : h.symbol,
      Action: action,
      Score: rec ? rec.Score : 50,
      "Signal Type": rec ? rec["Signal Type"] : "Portfolio Holding",
      "Signal Date": h.lastDate || (rec ? rec["Signal Date"] : "-"),
      "Signal Price": Number(h.avgPrice.toFixed(2)),
      "Current Price": curPrice ? Number(curPrice.toFixed(2)) : null,
      "Return %": pnlPct,
      "Hist 1M Win %": rec ? rec["Hist 1M Win %"] : null,
      Rationale: rationale
    };
  });

  const heldSet = new Set(holdings.map(h => h.symbol));
  const otherRecs = recs.filter(r => !heldSet.has(r.Symbol));
  return [...portfolioRows, ...otherRecs];
}

function renderRecommendations(actionFilter = "ALL") {
  const holdings = getLocalPortfolio();
  const statusEl = document.getElementById("portfolioStatus");
  const clearBtn = document.getElementById("clearPortfolioBtn");

  let rows = cachedRecommendations;
  if (holdings.length > 0) {
    statusEl.textContent = `${holdings.length} open position(s) loaded locally (private to your browser).`;
    clearBtn.style.display = "inline-block";
    rows = mergePortfolioWithRecommendations(cachedRecommendations, holdings);
  } else {
    statusEl.textContent = "No portfolio loaded — showing generic signal recommendations.";
    clearBtn.style.display = "none";
  }

  if (actionFilter !== "ALL") {
    rows = rows.filter(r => r.Action === actionFilter);
  }

  const columns = [
    { title: "Symbol", field: "Symbol", frozen: true, width: 120 },
    { title: "Company", field: "Company Name", width: 170 },
    {
      title: "Action",
      field: "Action",
      width: 100,
      formatter: cell => {
        const v = cell.getValue();
        const cls = (v || "hold").toLowerCase();
        return `<span class="action-badge action-${cls}">${v}</span>`;
      }
    },
    { title: "Score", field: "Score", width: 85, hozAlign: "right" },
    { title: "Signal Type", field: "Signal Type", width: 130 },
    { title: "Date", field: "Signal Date", width: 110 },
    { title: "Entry/Sig ₹", field: "Signal Price", width: 110, hozAlign: "right" },
    { title: "Current ₹", field: "Current Price", width: 105, hozAlign: "right" },
    { title: "Return %", field: "Return %", width: 100, hozAlign: "right" },
    { title: "Hist 1M Win %", field: "Hist 1M Win %", width: 120, hozAlign: "right" },
    { title: "Rationale", field: "Rationale", width: 280 }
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

document.addEventListener("DOMContentLoaded", () => {
  const fileInput = document.getElementById("portfolioFileInput");
  const clearBtn = document.getElementById("clearPortfolioBtn");
  const summaryBtns = document.querySelectorAll("#recSummary button");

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
      renderRecommendations();
    });
  }

  if (clearBtn) {
    clearBtn.addEventListener("click", () => {
      localStorage.removeItem(PORTFOLIO_STORAGE_KEY);
      renderRecommendations();
    });
  }

  summaryBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      summaryBtns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderRecommendations(btn.getAttribute("data-action"));
    });
  });
});
