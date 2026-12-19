// portfolio.js — Universal CSV Loader, FIFO Accounting, Capital Allocator & Ruthless Execution Engine
// 100% Browser-Local (Zero Preloaded Data, Zero Server Uploads)

(function (global) {
  const LEGACY_HOLDINGS_KEY = "stock_signals_private_portfolio_v1";
  const TRADES_STORAGE_KEY = "stock_signals_portfolio_trades_v2";
  const DIVIDENDS_STORAGE_KEY = "stock_signals_portfolio_dividends_v1";
  const META_STORAGE_KEY = "stock_signals_portfolio_meta_v1";

  let portfolioTableInstance = null;
  let pendingMapperData = null;
  let isinMap = {};
  let isinPrefixMap = {};
  let isinMapPromise = null;

  const MONTHS = {
    jan: "01", feb: "02", mar: "03", apr: "04", may: "05", jun: "06",
    jul: "07", aug: "08", sep: "09", oct: "10", nov: "11", dec: "12"
  };

  function _buildPrefixMap(map) {
    const out = {};
    const ambiguous = new Set();
    for (const [k, v] of Object.entries(map || {})) {
      if (!/^INE[A-Z0-9]{4}01[A-Z0-9]{3}$/.test(k)) continue;
      const pref = k.slice(0, 9);
      const sym = cleanSymbol(v);
      if (!sym || ambiguous.has(pref)) continue;
      if (out[pref] && out[pref] !== sym) {
        delete out[pref];
        ambiguous.add(pref);
      } else {
        out[pref] = sym;
      }
    }
    isinPrefixMap = out;
  }

  function setIsinMap(map) {
    isinMap = map && typeof map === "object" ? map : {};
    _buildPrefixMap(isinMap);
  }

  async function loadIsinMap() {
    if (Object.keys(isinMap).length > 0) return isinMap;
    if (isinMapPromise) return isinMapPromise;
    if (typeof fetch !== "function") return isinMap;
    isinMapPromise = fetch("./isin_map.json")
      .then(res => (res && res.ok ? res.json() : {}))
      .then(data => {
        if (data && typeof data === "object") {
          isinMap = data;
          _buildPrefixMap(isinMap);
        }
        return isinMap;
      })
      .catch(() => isinMap);
    return isinMapPromise;
  }

  function _lookupIsin(code) {
    if (!/^IN[A-Z0-9]{10}$/.test(code)) return "";
    if (isinMap[code]) return cleanSymbol(isinMap[code]);
    if (/^INE[A-Z0-9]{4}01[A-Z0-9]{3}$/.test(code) && isinPrefixMap[code.slice(0, 9)]) {
      return isinPrefixMap[code.slice(0, 9)];
    }
    return "";
  }

  function resolveSymbol(rawSym, rawIsin) {
    const isin = String(rawIsin || "").trim().toUpperCase();
    const fromIsin = _lookupIsin(isin);
    if (fromIsin) return fromIsin;

    const symCandidate = String(rawSym || "").trim().toUpperCase();
    const fromSym = _lookupIsin(symCandidate);
    if (fromSym) return fromSym;

    return cleanSymbol(rawSym || rawIsin);
  }

  function normalizeDate(raw) {
    const s = String(raw || "").trim();
    if (!s) return "";
    // YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS
    const iso = s.match(/^(\d{4})-(\d{2})-(\d{2})/);
    if (iso) return `${iso[1]}-${iso[2]}-${iso[3]}`;
    // DD-MMM-YY or DD-MMM-YYYY (e.g., 08-May-26, 08-May-2026)
    const dmyText = s.match(/^(\d{1,2})[-/\s]([A-Za-z]{3})[-/\s](\d{2,4})/);
    if (dmyText) {
      const dd = dmyText[1].padStart(2, "0");
      const mm = MONTHS[dmyText[2].toLowerCase()];
      if (mm) {
        let yyyy = dmyText[3];
        if (yyyy.length === 2) {
          const yy = parseInt(yyyy, 10);
          yyyy = String(yy <= 79 ? 2000 + yy : 1900 + yy);
        }
        return `${yyyy}-${mm}-${dd}`;
      }
    }
    // DD/MM/YYYY or DD-MM-YYYY
    const dmyNum = s.match(/^(\d{1,2})[-/](\d{1,2})[-/](\d{4})/);
    if (dmyNum) {
      const dd = dmyNum[1].padStart(2, "0");
      const mm = dmyNum[2].padStart(2, "0");
      return `${dmyNum[3]}-${mm}-${dd}`;
    }
    return "";
  }

  const pState = {
    scope: "ACTIVE",   // ACTIVE | SOLD | ALL
    action: "ALL",     // ALL | EXIT | BOOK PROFIT | REDUCE | PYRAMID | HOLD
    timeframe: "ALL",  // ALL | CUR_FY | PREV_FY | 1Y | YTD | 6M | 3M | 1M
    sortBy: "DEFAULT", // DEFAULT | NEWEST | OLDEST | PNL_PCT | PNL_RS
    search: "",
    viewMode: "AUTO"   // AUTO | TABLE | CARDS
  };

  function _fmtShortDate(iso) {
    if (!iso) return "-";
    const d = new Date(`${String(iso).slice(0, 10)}T00:00:00`);
    if (isNaN(d.getTime())) return String(iso);
    return d.toLocaleDateString("en-IN", { day: "2-digit", month: "short", year: "numeric" });
  }

  function fmtInt(v) {
    if (v === null || v === undefined || v === "" || isNaN(Number(v))) return "-";
    return String(Math.round(Number(v)));
  }

  function fmtPct(v, signed = false) {
    if (v === null || v === undefined || v === "" || isNaN(Number(v))) return "-";
    const r = Math.round(Number(v));
    return `${signed && r >= 0 ? "+" : ""}${r}%`;
  }

  function cleanSymbol(raw) {
    return String(raw || "")
      .trim()
      .toUpperCase()
      .replace(/\.(NS|BO)$/i, "")
      .replace(/-(EQ|BE|SM|ST|BZ)$/i, "")
      .trim();
  }

  /* ==========================================================
     RFC-4180 CSV Line Parser & Universal Broker Auto-Detector
     ========================================================== */
  function parseCSVMatrix(csvText) {
    const rows = [];
    let row = [];
    let field = "";
    let inQuotes = false;
    const text = String(csvText || "").replace(/^\uFEFF/, "");

    for (let i = 0; i < text.length; i++) {
      const ch = text[i];
      const next = text[i + 1];
      if (inQuotes) {
        if (ch === '"' && next === '"') {
          field += '"';
          i++;
        } else if (ch === '"') {
          inQuotes = false;
        } else {
          field += ch;
        }
      } else {
        if (ch === '"') {
          inQuotes = true;
        } else if (ch === ",") {
          row.push(field.trim());
          field = "";
        } else if (ch === "\r" && next === "\n") {
          row.push(field.trim());
          if (row.some(c => c !== "")) rows.push(row);
          row = [];
          field = "";
          i++;
        } else if (ch === "\n" || ch === "\r") {
          row.push(field.trim());
          if (row.some(c => c !== "")) rows.push(row);
          row = [];
          field = "";
        } else {
          field += ch;
        }
      }
    }
    row.push(field.trim());
    if (row.some(c => c !== "")) rows.push(row);
    return rows;
  }

  function findColIndex(headers, aliases) {
    const norm = headers.map(h => h.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, ""));
    for (const a of aliases) {
      const idx = norm.indexOf(a);
      if (idx !== -1) return idx;
    }
    return -1;
  }

  function parseNum(raw) {
    if (raw === null || raw === undefined) return NaN;
    const cleaned = String(raw).replace(/[₹,\s]/g, "");
    return parseFloat(cleaned);
  }

  function parseNormalizedCSV(csvText) {
    const matrix = parseCSVMatrix(csvText);
    if (matrix.length < 2) return { kind: "INVALID", rows: [], headers: [] };

    const headers = matrix[0];
    const normHeaders = headers.map(h => h.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, ""));

    const symIdx = findColIndex(headers, ["symbol", "instrument", "scrip", "stock", "stock_name", "trading_symbol", "tradingsymbol", "ticker", "company"]);
    const isinIdx = findColIndex(headers, ["isin", "isin_no", "isin_number", "isin_code"]);
    const divIdx = findColIndex(headers, ["dividend", "net_dividend", "dividend_amount", "net_dividend_amount", "div_amount", "amount"]);
    const amountIdx = findColIndex(headers, ["amount", "net_amount", "dividend", "net_dividend", "dividend_amount", "net_dividend_amount", "div_amount"]);
    const isDividend = (symIdx !== -1 || isinIdx !== -1) && divIdx !== -1 && normHeaders.some(h => h.includes("dividend"));

    if (isDividend) {
      const dtIdx = findColIndex(headers, ["ex_date", "date", "dividend_date", "payment_date", "trade_date"]);
      const divs = [];
      const divOcc = {};
      for (let i = 1; i < matrix.length; i++) {
        const cols = matrix[i];
        const sym = resolveSymbol(symIdx !== -1 ? cols[symIdx] : "", isinIdx !== -1 ? cols[isinIdx] : "");
        const amt = Math.abs(parseNum(cols[divIdx]));
        const dt = dtIdx !== -1 ? normalizeDate(cols[dtIdx]) : "";
        if (sym && !isNaN(amt) && amt > 0) {
          const base = `${sym}|${dt}|${amt}`;
          divOcc[base] = (divOcc[base] || 0) + 1;
          divs.push({ id: `${base}|#${divOcc[base]}`, symbol: sym, date: dt, amount: amt });
        }
      }
      return { kind: "DIVIDEND", rows: divs, headers };
    }

    const qtyIdx = findColIndex(headers, ["quantity", "qty", "net_qty", "net_quantity", "shares", "units", "avail_qty"]);
    const priceIdx = findColIndex(headers, ["price", "avg_price", "average_price", "avg_cost", "buy_avg", "buy_price", "rate", "execution_price", "trade_price"]);
    const typeIdx = findColIndex(headers, ["trade_type", "type", "buy_sell", "side", "action", "transaction_type"]);
    const dateIdx = findColIndex(headers, ["trade_date", "date", "execution_date", "order_execution_time", "buy_date", "timestamp", "transaction_date"]);
    const idIdx = findColIndex(headers, ["trade_id", "order_id", "id"]);
    const ltpIdx = findColIndex(headers, ["ltp", "last_price", "close", "current_price", "cmp", "market_price"]);
    const mktValIdx = findColIndex(headers, ["market_value", "cur_val", "current_value", "present_value"]);
    const balQtyIdx = findColIndex(headers, ["balance_quantity", "bal_qty", "balance_qty"]);

    if ((symIdx === -1 && isinIdx === -1) || qtyIdx === -1 || priceIdx === -1) {
      return { kind: "NEEDS_MAPPER", rows: matrix, headers };
    }

    const trades = [];
    const inlineDividends = [];
    const csvPrices = {};
    const tradeOcc = {};
    const divOcc = {};
    for (let i = 1; i < matrix.length; i++) {
      const cols = matrix[i];
      const maxReqIdx = Math.max(symIdx, isinIdx, qtyIdx, priceIdx);
      if (cols.length <= maxReqIdx) continue;

      const sym = resolveSymbol(symIdx !== -1 ? cols[symIdx] : "", isinIdx !== -1 ? cols[isinIdx] : "");
      if (!sym) continue;

      const dt = dateIdx !== -1 ? normalizeDate(cols[dateIdx]) : "";

      // Extract fallback LTP from LTP column or Market Value / Balance Quantity
      let impliedLtp = ltpIdx !== -1 ? parseNum(cols[ltpIdx]) : NaN;
      if ((isNaN(impliedLtp) || impliedLtp <= 0) && mktValIdx !== -1 && balQtyIdx !== -1) {
        const mv = parseNum(cols[mktValIdx]);
        const bq = parseNum(cols[balQtyIdx]);
        if (!isNaN(mv) && !isNaN(bq) && mv > 0 && bq > 0) {
          impliedLtp = mv / bq;
        }
      }
      if (!isNaN(impliedLtp) && impliedLtp > 0 && isFinite(impliedLtp)) {
        const prev = csvPrices[sym];
        if (!prev || (dt && (!prev.date || dt > prev.date))) {
          csvPrices[sym] = { price: impliedLtp, date: dt || "" };
        }
      }

      const rawType = typeIdx !== -1 ? String(cols[typeIdx] || "").trim().toLowerCase() : "";
      const rawQty = parseNum(cols[qtyIdx]);
      const rawPrice = parseNum(cols[priceIdx]);
      const rawAmt = amountIdx !== -1 ? parseNum(cols[amountIdx]) : NaN;

      if (rawType.includes("dividend")) {
        const amt = !isNaN(rawAmt) ? Math.abs(rawAmt) : (!isNaN(rawPrice) ? Math.abs(rawPrice) : NaN);
        if (!isNaN(amt) && amt > 0) {
          const base = `${sym}|${dt}|${amt}`;
          divOcc[base] = (divOcc[base] || 0) + 1;
          inlineDividends.push({ id: `${base}|#${divOcc[base]}`, symbol: sym, date: dt, amount: amt });
        }
        continue;
      }

      if (rawType.includes("bonus") || rawType.includes("split")) {
        const qty = Math.abs(rawQty);
        if (!isNaN(qty) && qty > 0) {
          const base = `${sym}|${dt}|corp|${qty}|0`;
          tradeOcc[base] = (tradeOcc[base] || 0) + 1;
          trades.push({ id: `${base}|#${tradeOcc[base]}`, symbol: sym, date: dt, type: "buy", qty, price: 0 });
        }
        continue;
      }

      if (rawType.includes("demerger")) {
        if (rawType.includes("investment") || rawType.includes("buy")) {
          const qty = Math.abs(rawQty);
          const price = isNaN(rawPrice) ? 0 : rawPrice;
          if (!isNaN(qty) && qty > 0) {
            const base = `${sym}|${dt}|demerger|${qty}|${price}`;
            tradeOcc[base] = (tradeOcc[base] || 0) + 1;
            trades.push({ id: `${base}|#${tradeOcc[base]}`, symbol: sym, date: dt, type: "buy", qty, price });
          }
        }
        continue;
      }

      let tType = "buy";
      if (rawType === "s" || rawType.includes("sell") || rawType.includes("redemption") || (typeIdx === -1 && rawQty < 0)) {
        tType = "sell";
      }

      const qty = Math.abs(rawQty);
      let price = rawPrice;
      if (!isNaN(qty) && qty > 0 && isNaN(price)) {
        price = (!isNaN(rawAmt) && Math.abs(rawAmt) > 0) ? Math.abs(rawAmt) / qty : 0;
      }
      const tid = idIdx !== -1 ? String(cols[idIdx] || "") : "";
      if (!isNaN(qty) && !isNaN(price) && qty > 0 && price >= 0) {
        let dedupId;
        if (tid) {
          dedupId = `${sym}|${tid}`;
        } else {
          const base = `${sym}|${dt}|${tType}|${qty}|${price}`;
          tradeOcc[base] = (tradeOcc[base] || 0) + 1;
          dedupId = `${base}|#${tradeOcc[base]}`;
        }
        trades.push({ id: dedupId, symbol: sym, date: dt, type: tType, qty, price });
      }
    }
    return { kind: "TRADES", rows: trades, dividends: inlineDividends, csvPrices, headers };
  }

  /* ==========================================================
     Local Storage Helpers (100% Browser-Only)
     ========================================================== */
  function _getStorage(key, fallback) {
    try {
      if (typeof localStorage === "undefined") return fallback;
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function _setStorage(key, val) {
    try {
      if (typeof localStorage !== "undefined") {
        localStorage.setItem(key, JSON.stringify(val));
      }
    } catch {
      // Ignore storage quota errors
    }
  }

  function migrateLegacyHoldingsIfNeeded() {
    const trades = _getStorage(TRADES_STORAGE_KEY, null);
    if (trades !== null) return;
    const legacy = _getStorage(LEGACY_HOLDINGS_KEY, []);
    if (Array.isArray(legacy) && legacy.length) {
      const migrated = legacy
        .filter(h => h && h.symbol && h.qty > 0)
        .map(h => ({
          id: `${cleanSymbol(h.symbol)}|${h.lastDate || ""}|buy|${h.qty}|${h.avgPrice}`,
          symbol: cleanSymbol(h.symbol),
          date: h.lastDate || "",
          type: "buy",
          qty: Number(h.qty),
          price: Number(h.avgPrice || 0)
        }));
      _setStorage(TRADES_STORAGE_KEY, migrated);
    }
  }

  function getTrades() {
    migrateLegacyHoldingsIfNeeded();
    return _getStorage(TRADES_STORAGE_KEY, []);
  }

  function saveTrades(trades) {
    _setStorage(TRADES_STORAGE_KEY, trades);
  }

  function getDividends() {
    return _getStorage(DIVIDENDS_STORAGE_KEY, []);
  }

  function saveDividends(divs) {
    _setStorage(DIVIDENDS_STORAGE_KEY, divs);
  }

  function getMeta() {
    const meta = _getStorage(META_STORAGE_KEY, {});
    let capital = Number(meta.capital) > 0 ? Number(meta.capital) : 5000000;
    let capitalMigrated50L = Boolean(meta.capitalMigrated50L);
    if (!capitalMigrated50L && (capital === 1000000 || capital === 10000000)) {
      capital = 5000000;
      capitalMigrated50L = true;
      saveMeta({ ...meta, capital, capitalMigrated50L });
    }
    return {
      capital,
      capitalMigrated50L,
      peaks: meta.peaks || {},
      overrides: meta.overrides || {},
      csvPrices: meta.csvPrices || {}
    };
  }

  function saveMeta(meta) {
    _setStorage(META_STORAGE_KEY, meta);
  }

  function mergeCsvPrices(newPrices) {
    if (!newPrices || typeof newPrices !== "object") return;
    const meta = getMeta();
    const merged = { ...(meta.csvPrices || {}) };
    for (const [sym, info] of Object.entries(newPrices)) {
      const s = cleanSymbol(sym);
      const p = Number(info && info.price);
      const dt = String((info && info.date) || "");
      if (!s || isNaN(p) || p <= 0) continue;
      const prev = merged[s];
      if (!prev || (dt && (!prev.date || dt > prev.date))) {
        merged[s] = { price: p, date: dt };
      }
    }
    meta.csvPrices = merged;
    saveMeta(meta);
  }

  function mergeTrades(newTrades) {
    const existing = getTrades();
    const seen = new Set(existing.map(t => t.id));
    let added = 0;
    for (const t of newTrades) {
      if (!seen.has(t.id)) {
        seen.add(t.id);
        existing.push(t);
        added++;
      }
    }
    saveTrades(existing);
    return { total: existing.length, added };
  }

  function mergeDividends(newDivs) {
    const existing = getDividends();
    const seen = new Set(existing.map(d => d.id));
    let added = 0;
    for (const d of newDivs) {
      if (!seen.has(d.id)) {
        seen.add(d.id);
        existing.push(d);
        added++;
      }
    }
    saveDividends(existing);
    return { total: existing.length, added };
  }

  /* ==========================================================
     True FIFO Lot Accounting (Active, Sold-Off, Unmatched)
     ========================================================== */
  function daysBetween(d1, d2) {
    if (!d1 || !d2) return 0;
    const t1 = new Date(d1).getTime();
    const t2 = new Date(d2).getTime();
    if (isNaN(t1) || isNaN(t2)) return 0;
    return Math.max(0, Math.round((t2 - t1) / (1000 * 60 * 60 * 24)));
  }

  function computePortfolioFIFO(trades, dividends = [], overrides = {}, refDateStr = null) {
    const refDate = refDateStr || new Date().toISOString().slice(0, 10);
    const sorted = [...trades].sort((a, b) => {
      const dc = (a.date || "").localeCompare(b.date || "");
      if (dc !== 0) return dc;
      if (a.type === b.type) return 0;
      return a.type === "buy" ? -1 : 1;
    });

    const divMap = {};
    let totalDividends = 0;
    for (const d of dividends) {
      const sym = cleanSymbol(d.symbol);
      divMap[sym] = (divMap[sym] || 0) + Number(d.amount || 0);
      totalDividends += Number(d.amount || 0);
    }

    const lotsBySym = {};
    const closedAgg = {};
    const closedEvents = [];
    const unmatchedSells = [];
    const dividendsList = dividends.map(d => ({
      symbol: cleanSymbol(d.symbol),
      date: d.date || "",
      amount: Number(d.amount || 0)
    })).filter(d => d.symbol && d.amount !== 0);

    for (const t of sorted) {
      const sym = cleanSymbol(t.symbol);
      if (!sym || t.qty <= 0) continue;
      if (!lotsBySym[sym]) lotsBySym[sym] = [];

      if (t.type === "buy") {
        lotsBySym[sym].push({ qty: t.qty, price: t.price, date: t.date || refDate });
      } else if (t.type === "sell") {
        let rem = t.qty;
        let matchedQty = 0;
        let matchedCost = 0;
        let weightedHoldDays = 0;
        let firstBuyDt = null;
        const sellDate = t.date || refDate;

        while (rem > 1e-6 && lotsBySym[sym].length > 0) {
          const lot = lotsBySym[sym][0];
          const take = Math.min(rem, lot.qty);
          const evCost = take * lot.price;
          const evProc = take * t.price;
          const evPnl = evProc - evCost;
          const evHold = daysBetween(lot.date, sellDate);
          closedEvents.push({
            symbol: sym,
            qtySold: take,
            cost: evCost,
            proceeds: evProc,
            realizedPnl: evPnl,
            realizedPct: evCost > 0 ? (evPnl / evCost) * 100 : 0,
            buyDate: lot.date,
            exitDate: sellDate,
            holdDays: evHold
          });
          matchedQty += take;
          matchedCost += evCost;
          if (!firstBuyDt) firstBuyDt = lot.date;
          weightedHoldDays += take * evHold;
          lot.qty -= take;
          rem -= take;
          if (lot.qty <= 1e-6) lotsBySym[sym].shift();
        }

        if (matchedQty > 1e-6) {
          if (!closedAgg[sym]) {
            closedAgg[sym] = {
              symbol: sym,
              qtySold: 0,
              totalCost: 0,
              totalProceeds: 0,
              weightedHoldDays: 0,
              firstBuyDate: firstBuyDt,
              exitDate: sellDate
            };
          }
          const c = closedAgg[sym];
          c.qtySold += matchedQty;
          c.totalCost += matchedCost;
          c.totalProceeds += matchedQty * t.price;
          c.weightedHoldDays += weightedHoldDays;
          if (t.date && t.date > c.exitDate) c.exitDate = t.date;
        }

        if (rem > 1e-4) {
          unmatchedSells.push({ symbol: sym, qty: Number(rem.toFixed(2)), price: t.price, date: t.date });
        }
      }
    }

    const active = [];
    for (const sym of Object.keys(lotsBySym)) {
      const lots = lotsBySym[sym].filter(l => l.qty > 1e-4);
      const ov = overrides[sym] || {};
      let qty = lots.reduce((s, l) => s + l.qty, 0);
      let cost = lots.reduce((s, l) => s + l.qty * l.price, 0);
      let avgBuy = qty > 0 ? cost / qty : 0;

      if (ov.customQty > 0) qty = Number(ov.customQty);
      if (ov.customAvg > 0) {
        avgBuy = Number(ov.customAvg);
        cost = qty * avgBuy;
      }
      if (qty <= 1e-4) continue;

      const firstBuyDate = lots.length ? lots[0].date : refDate;
      const lastBuyDate = lots.length ? lots[lots.length - 1].date : firstBuyDate;
      const daysHeld = daysBetween(firstBuyDate, refDate);
      active.push({
        symbol: sym,
        qty,
        avgBuy,
        invested: cost,
        firstBuyDate,
        lastBuyDate,
        daysHeld,
        dividends: divMap[sym] || 0,
        lots: lots.map(l => ({ qty: l.qty, price: l.price, cost: l.qty * l.price, date: l.date }))
      });
    }

    const closed = Object.values(closedAgg).map(c => {
      const realizedPnl = c.totalProceeds - c.totalCost;
      const realizedPct = c.totalCost > 0 ? (realizedPnl / c.totalCost) * 100 : 0;
      return {
        symbol: c.symbol,
        qtySold: c.qtySold,
        avgBuy: c.totalCost / c.qtySold,
        avgExit: c.totalProceeds / c.qtySold,
        realizedPnl,
        realizedPct,
        firstBuyDate: c.firstBuyDate,
        exitDate: c.exitDate,
        holdDays: Math.round(c.weightedHoldDays / c.qtySold),
        dividends: divMap[c.symbol] || 0
      };
    });

    const wins = closed.filter(c => c.realizedPnl > 0);
    const losses = closed.filter(c => c.realizedPnl <= 0);
    const grossWin = wins.reduce((s, c) => s + c.realizedPnl, 0);
    const grossLoss = Math.abs(losses.reduce((s, c) => s + c.realizedPnl, 0));

    const closedAggVals = Object.values(closedAgg);
    const activeInvested = active.reduce((s, a) => s + a.invested, 0);
    const closedCost = closedAggVals.reduce((s, c) => s + c.totalCost, 0);
    const closedProceeds = closedAggVals.reduce((s, c) => s + c.totalProceeds, 0);
    const totalInvestedAllTime = activeInvested + closedCost;
    const realizedPnl = closed.reduce((s, c) => s + c.realizedPnl, 0);
    const realizedPct = closedCost > 0 ? (realizedPnl / closedCost) * 100 : 0;

    const forensics = {
      realizedPnl,
      realizedPct,
      closedCost,
      closedProceeds,
      activeInvested,
      totalInvestedAllTime,
      closedCount: closed.length,
      winRate: closed.length ? (wins.length / closed.length) * 100 : 0,
      profitFactor: grossLoss > 0 ? Number((grossWin / grossLoss).toFixed(2)) : (grossWin > 0 ? 9.99 : 0),
      avgWinPct: wins.length ? wins.reduce((s, c) => s + c.realizedPct, 0) / wins.length : 0,
      avgLossPct: losses.length ? losses.reduce((s, c) => s + c.realizedPct, 0) / losses.length : 0,
      avgWinDays: wins.length ? Math.round(wins.reduce((s, c) => s + c.holdDays, 0) / wins.length) : 0,
      avgLossDays: losses.length ? Math.round(losses.reduce((s, c) => s + c.holdDays, 0) / losses.length) : 0,
      totalDividends,
      hasDividends: dividends.length > 0
    };

    return { active, closed, closedEvents, dividendsList, unmatchedSells, forensics };
  }

  function _isoDate(dt) {
    const y = dt.getFullYear();
    const m = String(dt.getMonth() + 1).padStart(2, "0");
    const d = String(dt.getDate()).padStart(2, "0");
    return `${y}-${m}-${d}`;
  }

  function getTimeframeBounds(tf, refDateStr = null) {
    const ref = refDateStr ? new Date(`${refDateStr}T00:00:00`) : new Date();
    const today = _isoDate(ref);
    const y = ref.getFullYear();
    const m = ref.getMonth(); // 0=Jan, 3=Apr
    const curFyStart = m >= 3 ? y : y - 1;

    switch (tf) {
      case "CUR_FY":
        return { startDate: `${curFyStart}-04-01`, endDate: `${curFyStart + 1}-03-31`, label: `FY ${curFyStart}-${String(curFyStart + 1).slice(-2)}` };
      case "PREV_FY": {
        const ps = curFyStart - 1;
        return { startDate: `${ps}-04-01`, endDate: `${curFyStart}-03-31`, label: `FY ${ps}-${String(curFyStart).slice(-2)}` };
      }
      case "YTD":
        return { startDate: `${y}-01-01`, endDate: today, label: "YTD" };
      case "1Y": {
        const d = new Date(ref); d.setDate(d.getDate() - 365);
        return { startDate: _isoDate(d), endDate: today, label: "1Y" };
      }
      case "6M": {
        const d = new Date(ref); d.setDate(d.getDate() - 180);
        return { startDate: _isoDate(d), endDate: today, label: "6M" };
      }
      case "3M": {
        const d = new Date(ref); d.setDate(d.getDate() - 90);
        return { startDate: _isoDate(d), endDate: today, label: "3M" };
      }
      case "1M": {
        const d = new Date(ref); d.setDate(d.getDate() - 30);
        return { startDate: _isoDate(d), endDate: today, label: "1M" };
      }
      default:
        return { startDate: null, endDate: null, label: "All Time" };
    }
  }

  function slicePortfolioByTimeframe(fifo, tf = "ALL", refDateStr = null) {
    const bounds = getTimeframeBounds(tf, refDateStr);
    if (!bounds.startDate || !bounds.endDate) {
      return {
        bounds,
        active: fifo.active,
        closed: fifo.closed,
        forensics: { ...fifo.forensics, allActiveInvested: fifo.forensics.activeInvested },
        isFiltered: false
      };
    }

    const refDate = refDateStr || _isoDate(new Date());
    const inRange = dt => Boolean(dt && dt >= bounds.startDate && dt <= bounds.endDate);

    // Period dividends
    const divMap = {};
    let totalDividends = 0;
    for (const d of (fifo.dividendsList || [])) {
      if (!inRange(d.date)) continue;
      divMap[d.symbol] = (divMap[d.symbol] || 0) + Number(d.amount || 0);
      totalDividends += Number(d.amount || 0);
    }

    // Period closed exits (re-aggregated per symbol from lot-level FIFO events)
    const closedAgg = {};
    for (const ev of (fifo.closedEvents || [])) {
      if (!inRange(ev.exitDate)) continue;
      if (!closedAgg[ev.symbol]) {
        closedAgg[ev.symbol] = {
          symbol: ev.symbol,
          qtySold: 0,
          totalCost: 0,
          totalProceeds: 0,
          weightedHoldDays: 0,
          firstBuyDate: ev.buyDate,
          exitDate: ev.exitDate
        };
      }
      const c = closedAgg[ev.symbol];
      c.qtySold += ev.qtySold;
      c.totalCost += ev.cost;
      c.totalProceeds += ev.proceeds;
      c.weightedHoldDays += ev.qtySold * ev.holdDays;
      if (ev.buyDate && (!c.firstBuyDate || ev.buyDate < c.firstBuyDate)) c.firstBuyDate = ev.buyDate;
      if (ev.exitDate && ev.exitDate > c.exitDate) c.exitDate = ev.exitDate;
    }

    const periodClosed = Object.values(closedAgg).map(c => {
      const realizedPnl = c.totalProceeds - c.totalCost;
      const realizedPct = c.totalCost > 0 ? (realizedPnl / c.totalCost) * 100 : 0;
      return {
        symbol: c.symbol,
        qtySold: c.qtySold,
        avgBuy: c.totalCost / c.qtySold,
        avgExit: c.totalProceeds / c.qtySold,
        realizedPnl,
        realizedPct,
        firstBuyDate: c.firstBuyDate,
        exitDate: c.exitDate,
        holdDays: Math.round(c.weightedHoldDays / c.qtySold),
        dividends: divMap[c.symbol] || 0
      };
    });

    // Period active lots (lots bought inside [startDate, endDate])
    const periodActive = [];
    for (const a of fifo.active) {
      const lots = Array.isArray(a.lots) && a.lots.length
        ? a.lots.filter(l => inRange(l.date))
        : (inRange(a.firstBuyDate) ? [{ qty: a.qty, price: a.avgBuy, cost: a.invested, date: a.firstBuyDate }] : []);
      if (!lots.length) continue;
      const qty = lots.reduce((s, l) => s + l.qty, 0);
      const cost = lots.reduce((s, l) => s + l.cost, 0);
      if (qty <= 1e-4) continue;
      const firstBuyDate = lots[0].date;
      const lastBuyDate = lots[lots.length - 1].date;
      periodActive.push({
        symbol: a.symbol,
        qty,
        avgBuy: cost / qty,
        invested: cost,
        firstBuyDate,
        lastBuyDate,
        daysHeld: daysBetween(firstBuyDate, refDate),
        dividends: divMap[a.symbol] || 0,
        lots
      });
    }

    const wins = periodClosed.filter(c => c.realizedPnl > 0);
    const losses = periodClosed.filter(c => c.realizedPnl <= 0);
    const grossWin = wins.reduce((s, c) => s + c.realizedPnl, 0);
    const grossLoss = Math.abs(losses.reduce((s, c) => s + c.realizedPnl, 0));
    const closedAggVals = Object.values(closedAgg);
    const activeInvested = periodActive.reduce((s, a) => s + a.invested, 0);
    const closedCost = closedAggVals.reduce((s, c) => s + c.totalCost, 0);
    const closedProceeds = closedAggVals.reduce((s, c) => s + c.totalProceeds, 0);
    const realizedPnl = periodClosed.reduce((s, c) => s + c.realizedPnl, 0);
    const realizedPct = closedCost > 0 ? (realizedPnl / closedCost) * 100 : 0;

    return {
      bounds,
      active: periodActive,
      closed: periodClosed,
      isFiltered: true,
      forensics: {
        realizedPnl,
        realizedPct,
        closedCost,
        closedProceeds,
        activeInvested,
        allActiveInvested: fifo.forensics.activeInvested,
        totalInvestedAllTime: activeInvested + closedCost,
        closedCount: periodClosed.length,
        winRate: periodClosed.length ? (wins.length / periodClosed.length) * 100 : 0,
        profitFactor: grossLoss > 0 ? Number((grossWin / grossLoss).toFixed(2)) : (grossWin > 0 ? 9.99 : 0),
        avgWinPct: wins.length ? wins.reduce((s, c) => s + c.realizedPct, 0) / wins.length : 0,
        avgLossPct: losses.length ? losses.reduce((s, c) => s + c.realizedPct, 0) / losses.length : 0,
        avgWinDays: wins.length ? Math.round(wins.reduce((s, c) => s + c.holdDays, 0) / wins.length) : 0,
        avgLossDays: losses.length ? Math.round(losses.reduce((s, c) => s + c.holdDays, 0) / losses.length) : 0,
        totalDividends,
        hasDividends: fifo.forensics.hasDividends
      }
    };
  }

  function getGroupedTransactions(symbol) {
    const sym = cleanSymbol(symbol);
    const trades = getTrades().filter(t => cleanSymbol(t.symbol) === sym && Number(t.qty) > 0);
    const groups = {};
    for (const t of trades) {
      const dt = t.date || "";
      const typ = t.type === "sell" ? "sell" : "buy";
      const key = `${dt}|${typ}`;
      if (!groups[key]) {
        groups[key] = { date: dt, type: typ, qty: 0, totalValue: 0, fills: 0 };
      }
      const q = Number(t.qty || 0);
      const px = Number(t.price || 0);
      groups[key].qty += q;
      groups[key].totalValue += q * px;
      groups[key].fills += 1;
    }
    return Object.values(groups)
      .map(g => ({
        date: g.date,
        type: g.type,
        qty: Number(g.qty.toFixed(2)),
        avgPrice: g.qty > 0 ? g.totalValue / g.qty : 0,
        totalValue: g.totalValue,
        fills: g.fills
      }))
      .sort((a, b) => {
        const dc = (b.date || "").localeCompare(a.date || "");
        if (dc !== 0) return dc;
        return a.type === b.type ? 0 : (a.type === "sell" ? -1 : 1);
      });
  }

  /* ==========================================================
     Capital Allocator & Scientific Execution Engine
     ========================================================== */
  function computeCapitalAllocation(capital, currentMarketVal, regime) {
    const cap = Math.max(1000, Number(capital) || 1000000);
    const bands = {
      HOT: { minPct: 80, maxPct: 90, label: "Strong" },
      NEUTRAL: { minPct: 55, maxPct: 65, label: "Mixed" },
      COLD: { minPct: 30, maxPct: 40, label: "Weak" }
    };
    const b = bands[regime] || bands.NEUTRAL;
    const investedPct = (currentMarketVal / cap) * 100;
    const freeCash = cap - currentMarketVal;
    const targetMinRs = (cap * b.minPct) / 100;
    const targetMaxRs = (cap * b.maxPct) / 100;
    const deployableCash = Math.max(0, targetMaxRs - currentMarketVal);
    const overInvestedRs = Math.max(0, currentMarketVal - targetMaxRs);

    return {
      capital: cap,
      currentMarketVal,
      investedPct,
      freeCash,
      targetMinPct: b.minPct,
      targetMaxPct: b.maxPct,
      targetMinRs,
      targetMaxRs,
      deployableCash,
      overInvestedRs,
      moodLabel: b.label
    };
  }

  function evaluateActivePosition(pos, curPrice, rec, alloc, meta, marketPulse = []) {
    const ov = (meta.overrides || {})[pos.symbol] || {};
    const mode = ov.mode || (pos.daysHeld > 180 ? "LT" : "SWING");
    const isLT = mode === "LT";
    const hasLtp = curPrice !== null && curPrice !== undefined && !isNaN(Number(curPrice)) && Number(curPrice) > 0;
    const sl = rec && rec.Stop_Loss_Price
      ? Number(rec.Stop_Loss_Price)
      : pos.avgBuy * (isLT ? 0.85 : 0.88);
    const t1 = rec && rec.Target1_Price
      ? Number(rec.Target1_Price)
      : pos.avgBuy * (isLT ? 1.30 : 1.25);

    if (!hasLtp) {
      return {
        Symbol: pos.symbol,
        Mode: mode,
        HasLtp: false,
        Action: "HOLD",
        Status: "No LTP",
        Qty: Number(pos.qty.toFixed(2)),
        AvgBuy: pos.avgBuy,
        CurrentPrice: null,
        Invested: pos.invested,
        CurrentValue: pos.invested,
        WeightPct: alloc.capital > 0 ? (pos.invested / alloc.capital) * 100 : 0,
        PnlRs: null,
        PnlPct: null,
        Dividends: pos.dividends,
        DaysHeld: pos.daysHeld,
        FirstBuyDate: pos.firstBuyDate || "",
        LastBuyDate: pos.lastBuyDate || pos.firstBuyDate || "",
        BuyDate: pos.lastBuyDate || pos.firstBuyDate || "",
        HoldRemaining: isLT ? `LT (${pos.daysHeld}d)` : `${Math.max(0, 90 - pos.daysHeld)}d left`,
        Target1: t1,
        StopLoss: sl,
        PeakPrice: pos.avgBuy,
        ActiveSignal: rec ? `${rec["Signal Type"]} (${rec.Best_Horizon})` : "-",
        ExecHint: "Missing LTP in DB — upload Holdings CSV with LTP or run daily price update",
        PossibleSplit: false,
        IsClosed: false
      };
    }

    const price = Number(curPrice);
    const currentVal = pos.qty * price;
    const pnlRs = (price - pos.avgBuy) * pos.qty;
    const pnlPct = pos.avgBuy > 0 ? ((price / pos.avgBuy) - 1) * 100 : 0;
    const weightPct = alloc.capital > 0 ? (currentVal / alloc.capital) * 100 : 0;

    // Track highest observed price locally for trailing stop checks
    const prevPeak = Number((meta.peaks || {})[pos.symbol] || 0);
    const peakPrice = Math.max(prevPeak, price, pos.avgBuy);

    // Split / Bonus sanity check (price < 35% of recorded avgBuy)
    const possibleSplit = curPrice && pos.avgBuy > 0 && curPrice < pos.avgBuy * 0.35;

    // Targets & Stop-Losses (Trail15 default for 6M / LT / Accumulation)
    const trailPct = isLT ? 15 : (rec && rec.Trail_Stop_Pct ? Number(rec.Trail_Stop_Pct) : 15);
    const maxHold = isLT ? 365 : (rec && rec.Max_Hold_Days ? Number(rec.Max_Hold_Days) : 180);

    // Hold Period Remaining label
    let holdRemaining = "";
    if (isLT) {
      if (pos.daysHeld >= 270 && pos.daysHeld < 365) {
        holdRemaining = `${365 - pos.daysHeld}d to LTCG`;
      } else {
        holdRemaining = `LT (${pos.daysHeld}d)`;
      }
    } else {
      const rem = maxHold - pos.daysHeld;
      if (rem > 0) holdRemaining = `${rem}d left`;
      else if (pnlPct > 2) holdRemaining = `Runner (${pos.daysHeld}d)`;
      else holdRemaining = `Overdue (+${Math.abs(rem)}d)`;
    }

    const hasBullSignal = rec && (rec.Action === "STRONG BUY" || rec.Action === "BUY" || Number(rec.Score || 0) >= 65);
    const hasDeathSignal = rec && (rec.Trade_Status === "BEARISH SIGNAL" || (rec["Signal Type"] || "").toLowerCase().includes("death"));
    const hasClimaxWarning = rec && Number(rec.Climax_Warning) === 1 && pnlPct >= 15;
    const trailStopPrice = Math.max(sl, peakPrice * (1 - trailPct / 100));
    const n500Pulse = (marketPulse || []).find(m => m.Index_Name === "Nifty 500") || (marketPulse || [])[0];
    const pulseLeanIn = !n500Pulse || n500Pulse.Verdict === "Lean In";
    const pulseAvoid = n500Pulse && n500Pulse.Verdict === "Avoid";
    const pctAboveEma20 = rec && rec.Pct_Above_EMA20 !== null && rec.Pct_Above_EMA20 !== undefined ? Number(rec.Pct_Above_EMA20) : null;
    const notStretchedForPyramid = pctAboveEma20 === null || pctAboveEma20 <= 8;
    const isFreshActionableSignal = Boolean(
      rec
      && (rec.Action === "STRONG BUY" || rec.Action === "BUY")
      && String(rec.Trade_Status || "").includes("ENTRY ZONE")
      && (pctAboveEma20 === null || pctAboveEma20 <= 6)
    );
    const isArchetype = Boolean(rec && Number(rec.Archetype_Match) === 1);

    let action = "HOLD";
    let status = isLT ? "LT Hold" : "Active";
    let execHint = `Hold (${holdRemaining}). Keep GTT SL at ₹${fmtInt(sl)}.`;

    if (possibleSplit) {
      action = "HOLD";
      status = "Check Split";
      execHint = `Price ₹${fmtInt(price)} is >65% below Avg ₹${fmtInt(pos.avgBuy)} — check split/bonus & edit cost.`;
    } else if (price <= sl) {
      action = "EXIT";
      status = "Stop Hit";
      execHint = `Sell 100% (${fmtInt(pos.qty)} sh) — breached SL ₹${fmtInt(sl)}. Frees ₹${fmtInt(currentVal)}.`;
    } else if (hasDeathSignal) {
      action = "EXIT";
      status = "Bearish Signal";
      execHint = `Sell 100% (${fmtInt(pos.qty)} sh) — Death Cross breakdown.`;
    } else if (peakPrice >= t1 && price <= peakPrice * (1 - trailPct / 100)) {
      action = "EXIT";
      status = "Trail Stop Hit";
      execHint = `Sell 100% (${fmtInt(pos.qty)} sh) — pulled back ${trailPct}% from peak ₹${fmtInt(peakPrice)}.`;
    } else if (!isLT && pos.daysHeld > maxHold && pnlPct <= 2) {
      action = "EXIT";
      status = "Time Stop";
      execHint = `Sell 100% (${fmtInt(pos.qty)} sh) — flat past ${maxHold}d; rotate dead capital.`;
    } else if (hasClimaxWarning) {
      const trimSh = Math.max(1, Math.round(pos.qty * 0.4));
      action = "REDUCE";
      status = "Climax Reversal";
      execHint = `⚠️ Climax reversal on heavy vol — trim 40% (${trimSh} sh) & trail rest at ₹${fmtInt(trailStopPrice)}.`;
    } else if (price >= t1) {
      const bookSh = Math.max(1, Math.round(pos.qty * 0.4));
      action = "BOOK PROFIT";
      status = "Target 1 Hit";
      execHint = `Sell 40% (${bookSh} sh, ~₹${fmtInt(bookSh * price)}); trail rest at ₹${fmtInt(trailStopPrice)} (${trailPct}%).`;
    } else if (weightPct > 15) {
      const excessVal = currentVal - alloc.capital * 0.15;
      const trimSh = Math.max(1, Math.floor(excessVal / price));
      action = "REDUCE";
      status = "Overweight >15%";
      execHint = `Trim ${trimSh} sh (~₹${fmtInt(trimSh * price)}) to cap weight ≤15%.`;
    } else if (pnlPct <= -6 && !hasBullSignal) {
      const trimSh = Math.max(1, Math.floor(pos.qty * 0.5));
      action = "REDUCE";
      status = "Early Warning";
      execHint = `Trim 50% (${trimSh} sh, ~₹${fmtInt(trimSh * price)}) to cut risk before -10% SL.`;
    } else if (isLT && pos.daysHeld >= 365 && pnlPct < 0 && !hasBullSignal) {
      const trimSh = Math.max(1, Math.floor(pos.qty * 0.5));
      action = "REDUCE";
      status = "LT Dead Capital";
      execHint = `Trim 50% (${trimSh} sh) — negative >1Y with no bullish signal.`;
    } else if (!isLT && alloc.overInvestedRs > 0 && pos.daysHeld > 45 && pnlPct < 3 && !hasBullSignal) {
      const trimSh = Math.max(1, Math.floor(pos.qty * 0.5));
      action = "REDUCE";
      status = "Stalling / Over-Invested";
      execHint = `Trim 50% (${trimSh} sh) to raise cash for ${alloc.moodLabel} market.`;
    } else if (pnlPct >= 2 && weightPct < 12 && alloc.deployableCash >= 50000 && notStretchedForPyramid && !pulseAvoid && currentVal < 210000) {
      // Option C (max 2 pyramids / 3 buys total): Pilot ₹50K -> Add ₹50K-₹1L at +6%/+14% OR >=+2% on fresh Buy/Archetype signal
      let stageLabel = "";
      let targetAddRs = 0;
      if (currentVal < 95000 && ((pnlPct >= 6 && (hasBullSignal || pnlPct >= 10)) || (isFreshActionableSignal && pnlPct >= 2))) {
        stageLabel = "Pyramid #1";
        targetAddRs = (pnlPct >= 10 && pulseLeanIn) ? 100000 : ((pnlPct >= 8 || isArchetype) ? 75000 : 50000);
      } else if (currentVal >= 95000 && currentVal < 210000 && ((pnlPct >= 14 && (hasBullSignal || pnlPct >= 16)) || (isFreshActionableSignal && pnlPct >= 2))) {
        stageLabel = "Pyramid #2";
        targetAddRs = (pnlPct >= 18 && pulseLeanIn) ? 100000 : ((pnlPct >= 14 || isArchetype) ? 75000 : 50000);
      }
      if (targetAddRs > 0) {
        const roomRs = Math.min(targetAddRs, alloc.deployableCash, alloc.capital * 0.12 - currentVal);
        const addSh = Math.floor(roomRs / price);
        if (addSh >= 1 && addSh * price >= 25000) {
          const buyZoneTxt = rec && rec.EMA20_Price ? `near ₹${fmtInt(price)} (20EMA ₹${fmtInt(rec.EMA20_Price)})` : `at ₹${fmtInt(price)}`;
          action = "PYRAMID";
          status = stageLabel;
          execHint = `Add +${addSh} sh (~₹${fmtInt(addSh * price)}) ${buyZoneTxt}; keep Trail${trailPct} SL at ₹${fmtInt(trailStopPrice)}.`;
        }
      }
    }

    return {
      Symbol: pos.symbol,
      Mode: mode,
      HasLtp: true,
      Action: action,
      Status: status,
      Qty: Number(pos.qty.toFixed(2)),
      AvgBuy: pos.avgBuy,
      CurrentPrice: price,
      Invested: pos.invested,
      CurrentValue: currentVal,
      WeightPct: weightPct,
      PnlRs: pnlRs,
      PnlPct: pnlPct,
      Dividends: pos.dividends,
      DaysHeld: pos.daysHeld,
      FirstBuyDate: pos.firstBuyDate || "",
      LastBuyDate: pos.lastBuyDate || pos.firstBuyDate || "",
      BuyDate: pos.lastBuyDate || pos.firstBuyDate || "",
      HoldRemaining: holdRemaining,
      Target1: t1,
      StopLoss: sl,
      PeakPrice: peakPrice,
      ActiveSignal: rec ? `${rec["Signal Type"]} (${rec.Best_Horizon})` : "-",
      ExecHint: execHint,
      PossibleSplit: possibleSplit,
      IsClosed: false
    };
  }

  /* ==========================================================
     DOM & Tabulator Rendering
     ========================================================== */
  function _actionBadge(v) {
    const clsMap = {
      EXIT: "exit",
      "BOOK PROFIT": "book-profit",
      REDUCE: "reduce",
      PYRAMID: "strong-buy",
      ADD: "buy",
      HOLD: "hold",
      CLOSED: "avoid"
    };
    const labelMap = {
      EXIT: "Exit",
      "BOOK PROFIT": "Book Profit",
      REDUCE: "Reduce",
      PYRAMID: "Pyramid",
      ADD: "Add",
      HOLD: "Hold",
      CLOSED: "Sold"
    };
    return `<span class="action-badge action-${clsMap[v] || "hold"}">${labelMap[v] || v}</span>`;
  }

  function _statusPill(v) {
    let cls = "status-neutral";
    if (v.includes("Target") || v.includes("Pyramid") || v.includes("Add")) cls = "status-entry";
    else if (v.includes("Stop") || v.includes("Bearish")) cls = "status-stop";
    else if (v.includes("Warning") || v.includes("Overweight") || v.includes("Dead") || v.includes("Split")) cls = "status-warn";
    return `<span class="status-pill ${cls}">${v}</span>`;
  }

  function renderPortfolioView(cachedRecommendations = [], cachedPriceMap = {}, cachedMarketPulse = [], cachedPerfSummary = []) {
    let trades = getTrades();
    let dividends = getDividends();
    const meta = getMeta();

    // Auto-heal any stored ISIN symbols (e.g. INE736A01011 -> CDSL) once isinMap is available
    const hasRawIsin = trades.some(t => /^IN[A-Z0-9]{10}$/i.test(t.symbol)) || dividends.some(d => /^IN[A-Z0-9]{10}$/i.test(d.symbol));
    if (hasRawIsin) {
      if (Object.keys(isinMap).length > 0) {
        let changed = false;
        trades = trades.map(t => {
          const resolved = resolveSymbol(t.symbol, t.symbol);
          if (resolved !== t.symbol) { changed = true; return { ...t, symbol: resolved }; }
          return t;
        });
        dividends = dividends.map(d => {
          const resolved = resolveSymbol(d.symbol, d.symbol);
          if (resolved !== d.symbol) { changed = true; return { ...d, symbol: resolved }; }
          return d;
        });
        if (changed) {
          saveTrades(trades);
          saveDividends(dividends);
        }
      } else {
        loadIsinMap().then(() => {
          if (Object.keys(isinMap).length > 0 && global.refreshPortfolioTab) {
            global.refreshPortfolioTab();
          }
        });
      }
    }

    const statusEl = document.getElementById("portfolioStatus");
    const clearBtn = document.getElementById("clearPortfolioBtn");
    const emptyCard = document.getElementById("portfolioEmptyState");
    const tableWrap = document.getElementById("portfolioTableContainer");
    const cardsWrap = document.getElementById("portfolioCardsContainer");
    const kpiEl = document.getElementById("portfolioKpis");
    const tfBarEl = document.getElementById("portfolioTimeframeBar");
    const outlookEl = document.getElementById("portfolioOutlookPanel");
    const urgentEl = document.getElementById("portfolioUrgentStrip");
    const forensicsEl = document.getElementById("portfolioForensicsPanel");
    const unmatchedEl = document.getElementById("unmatchedSellsNotice");
    const capInput = document.getElementById("portfolioCapitalInput");

    if (capInput && document.activeElement !== capInput) {
      capInput.value = Math.round(meta.capital).toLocaleString("en-IN");
    }

    if (!trades.length) {
      if (statusEl) statusEl.textContent = "No CSV uploaded yet.";
      if (clearBtn) clearBtn.style.display = "none";
      if (emptyCard) emptyCard.style.display = "block";
      if (tableWrap) tableWrap.style.display = "none";
      if (cardsWrap) cardsWrap.style.display = "none";
      if (kpiEl) kpiEl.style.display = "none";
      if (tfBarEl) tfBarEl.style.display = "none";
      if (outlookEl) outlookEl.style.display = "none";
      if (urgentEl) urgentEl.style.display = "none";
      if (forensicsEl) forensicsEl.style.display = "none";
      if (unmatchedEl) unmatchedEl.style.display = "none";
      return;
    }

    if (tfBarEl) tfBarEl.style.display = "flex";
    const fifo = computePortfolioFIFO(trades, dividends, meta.overrides);
    const sliced = slicePortfolioByTimeframe(fifo, pState.timeframe);
    const recMap = {};
    let regime = "NEUTRAL";
    if (cachedRecommendations.length) {
      regime = cachedRecommendations[0].Market_Breadth_Regime || "NEUTRAL";
      cachedRecommendations.forEach(r => {
        if (!recMap[r.Symbol] || r.Score > recMap[r.Symbol].Score) recMap[r.Symbol] = r;
      });
    }

    // Resolve prices for all-time active (for capital deployment bar & peaks) and sliced active (for timeframe KPIs/tables)
    let allTotalInvested = 0;
    let peaksDirty = false;
    const resolvedPriceMap = {};
    const priceFor = sym => {
      const r = recMap[sym];
      return cachedPriceMap[sym] || (r ? Number(r["Current Price"]) : null);
    };

    fifo.active.forEach(pos => {
      const dbPrice = priceFor(pos.symbol);
      const csvFallback = meta.csvPrices && meta.csvPrices[pos.symbol] ? Number(meta.csvPrices[pos.symbol].price) : null;
      const cp = dbPrice || (csvFallback && csvFallback > 0 ? csvFallback : null);
      resolvedPriceMap[pos.symbol] = cp;
      allTotalInvested += pos.invested;
      if (cp !== null && cp > 0 && cp > (meta.peaks[pos.symbol] || 0)) {
        meta.peaks[pos.symbol] = cp;
        peaksDirty = true;
      }
    });
    if (peaksDirty) saveMeta(meta);

    let totalInvested = 0;
    let totalCurrent = 0;
    let pricedInvested = 0;
    let pricedCurrent = 0;
    let pricedCount = 0;
    let unpricedCount = 0;
    let csvFallbackCount = 0;
    sliced.active.forEach(pos => {
      const dbPrice = priceFor(pos.symbol);
      const csvFallback = meta.csvPrices && meta.csvPrices[pos.symbol] ? Number(meta.csvPrices[pos.symbol].price) : null;
      const cp = resolvedPriceMap[pos.symbol];
      totalInvested += pos.invested;
      if (cp !== null && cp > 0) {
        if (!dbPrice && csvFallback) csvFallbackCount++;
        pricedCount++;
        pricedInvested += pos.invested;
        pricedCurrent += pos.qty * cp;
        totalCurrent += pos.qty * cp;
      } else {
        unpricedCount++;
        totalCurrent += pos.invested;
      }
    });

    const alloc = computeCapitalAllocation(meta.capital, allTotalInvested, regime);
    const activeRows = sliced.active.map(pos => evaluateActivePosition(pos, resolvedPriceMap[pos.symbol], recMap[pos.symbol], alloc, meta, cachedMarketPulse));

    const closedRows = sliced.closed.map(c => {
      const cp = priceFor(c.symbol);
      const postExitPct = cp && c.avgExit > 0 ? ((cp / c.avgExit) - 1) * 100 : null;
      return {
        Symbol: c.symbol,
        Mode: "SOLD",
        Action: "CLOSED",
        Status: postExitPct !== null ? (postExitPct > 10 ? "Sold Early" : (postExitPct < -5 ? "Good Exit" : "Flat")) : "Closed",
        Qty: Number(c.qtySold.toFixed(2)),
        AvgBuy: c.avgBuy,
        CurrentPrice: cp || c.avgExit,
        ExitPrice: c.avgExit,
        Invested: c.qtySold * c.avgBuy,
        CurrentValue: c.qtySold * c.avgExit,
        WeightPct: 0,
        PnlRs: c.realizedPnl,
        PnlPct: c.realizedPct,
        Dividends: c.dividends,
        DaysHeld: c.holdDays,
        FirstBuyDate: c.firstBuyDate || "",
        LastBuyDate: c.exitDate || c.firstBuyDate || "",
        BuyDate: c.firstBuyDate || "",
        HoldRemaining: `${c.holdDays}d held`,
        Target1: null,
        StopLoss: null,
        ActiveSignal: "-",
        ExecHint: postExitPct !== null ? `Exited ₹${fmtInt(c.avgExit)} → Now ₹${fmtInt(cp)} (${fmtPct(postExitPct, true)})` : `Sold ${c.exitDate}`,
        IsClosed: true
      };
    });

    if (statusEl) statusEl.textContent = `• ${activeRows.length} active · ${closedRows.length} sold`;
    if (clearBtn) clearBtn.style.display = "inline-block";
    if (emptyCard) emptyCard.style.display = "none";

    // Collapsible Urgent Action Needed Today Strip
    const priorityOrder = { EXIT: 1, "BOOK PROFIT": 2, REDUCE: 3, PYRAMID: 4, ADD: 5 };
    const urgentRows = activeRows
      .filter(r => priorityOrder[r.Action])
      .sort((a, b) => priorityOrder[a.Action] - priorityOrder[b.Action]);

    if (urgentEl) {
      if (urgentRows.length) {
        urgentEl.style.display = "block";
        const counts = {};
        urgentRows.forEach(r => {
          const k = r.Action === "ADD" ? "PYRAMID" : r.Action;
          counts[k] = (counts[k] || 0) + 1;
        });
        const summaryParts = [
          counts.EXIT ? `${counts.EXIT} Exit` : "",
          counts["BOOK PROFIT"] ? `${counts["BOOK PROFIT"]} Book Profit` : "",
          counts.REDUCE ? `${counts.REDUCE} Reduce` : "",
          counts.PYRAMID ? `${counts.PYRAMID} Pyramid` : ""
        ].filter(Boolean).join(" · ");
        urgentEl.innerHTML = `
          <summary>⚡ Action Needed Today (${urgentRows.length}): <span style="font-weight:500;color:var(--text-secondary)">${summaryParts} — click to expand</span></summary>
          <div class="urgent-list" style="margin-top:8px;">
            ${urgentRows.slice(0, 12).map(r => `
              <div class="urgent-chip" onclick="window.openStockDrawer && window.openStockDrawer('${r.Symbol}')">
                ${_actionBadge(r.Action)} <strong>${r.Symbol}</strong>
                <span class="urgent-hint">${r.ExecHint}</span>
              </div>
            `).join("")}
          </div>
        `;
      } else {
        urgentEl.style.display = "none";
      }
    }

    // Scope-Aware KPI Cards (ACTIVE / SOLD / ALL)
    const unrealPnl = pricedCurrent - pricedInvested;
    const unrealPct = pricedInvested > 0 ? (unrealPnl / pricedInvested) * 100 : 0;
    const unrealSub = unpricedCount > 0
      ? `${pricedCount}/${activeRows.length} priced · ${unpricedCount} no LTP`
      : (csvFallbackCount > 0 ? `${activeRows.length} active (${csvFallbackCount} CSV LTP)` : `${activeRows.length} active`);
    const f = sliced.forensics;
    const fmtRs = v => "₹" + Math.round(v).toLocaleString("en-IN");
    const fmtSignedRs = v => `${v >= 0 ? "+" : "-"}₹${Math.abs(Math.round(v)).toLocaleString("en-IN")}`;
    const tfTag = sliced.isFiltered ? ` (${sliced.bounds.label})` : "";
    const allActiveSub = sliced.isFiltered ? ` · All active: ${fmtRs(f.allActiveInvested)}` : "";
    const netTotalPnl = unrealPnl + f.realizedPnl + f.totalDividends;
    const netTotalPct = f.totalInvestedAllTime > 0 ? (netTotalPnl / f.totalInvestedAllTime) * 100 : 0;

    if (kpiEl) {
      kpiEl.style.display = "grid";
      if (pState.scope === "SOLD") {
        kpiEl.innerHTML = `
          <div class="kpi-card"><div class="kpi-label">Sold Cost Basis${tfTag}</div><div class="kpi-val">${fmtRs(f.closedCost)}</div><div class="kpi-sub">Proceeds: ${fmtRs(f.closedProceeds)}</div></div>
          <div class="kpi-card"><div class="kpi-label">Realized P&amp;L${tfTag}</div><div class="kpi-val ${f.realizedPnl >= 0 ? "positive" : "negative"}">${fmtSignedRs(f.realizedPnl)} (${fmtPct(f.realizedPct, true)})</div><div class="kpi-sub">${f.closedCount} closed</div></div>
          <div class="kpi-card"><div class="kpi-label">Sold Win Rate${tfTag}</div><div class="kpi-val">${fmtPct(f.winRate)}</div><div class="kpi-sub">PF ${f.profitFactor}</div></div>
          <div class="kpi-card"><div class="kpi-label">${sliced.isFiltered ? `Period Invested${tfTag}` : "All-Time Invested"}</div><div class="kpi-val">${fmtRs(f.totalInvestedAllTime)}</div><div class="kpi-sub">Active + Sold${allActiveSub}</div></div>
          ${f.hasDividends ? `<div class="kpi-card"><div class="kpi-label">Dividends${tfTag}</div><div class="kpi-val positive">+${fmtRs(f.totalDividends)}</div></div>` : ""}
        `;
      } else if (pState.scope === "ALL") {
        kpiEl.innerHTML = `
          <div class="kpi-card"><div class="kpi-label">${sliced.isFiltered ? `Period Invested${tfTag}` : "All-Time Invested"}</div><div class="kpi-val">${fmtRs(f.totalInvestedAllTime)}</div><div class="kpi-sub">Active Val: ${fmtRs(totalCurrent)}${allActiveSub}</div></div>
          <div class="kpi-card"><div class="kpi-label">Unrealized P&amp;L${tfTag}</div><div class="kpi-val ${unrealPnl >= 0 ? "positive" : "negative"}">${fmtSignedRs(unrealPnl)} (${fmtPct(unrealPct, true)})</div><div class="kpi-sub">${unrealSub}</div></div>
          <div class="kpi-card"><div class="kpi-label">Realized P&amp;L${tfTag}</div><div class="kpi-val ${f.realizedPnl >= 0 ? "positive" : "negative"}">${fmtSignedRs(f.realizedPnl)} (${fmtPct(f.realizedPct, true)})</div><div class="kpi-sub">Sold (${closedRows.length})</div></div>
          <div class="kpi-card"><div class="kpi-label">Net Total P&amp;L${tfTag}</div><div class="kpi-val ${netTotalPnl >= 0 ? "positive" : "negative"}">${fmtSignedRs(netTotalPnl)} (${fmtPct(netTotalPct, true)})</div><div class="kpi-sub">Unreal + Real${f.hasDividends ? " + Div" : ""}</div></div>
          ${f.hasDividends ? `<div class="kpi-card"><div class="kpi-label">Dividends${tfTag}</div><div class="kpi-val positive">+${fmtRs(f.totalDividends)}</div><div class="kpi-sub">WR ${fmtPct(f.winRate)}</div></div>` : ""}
        `;
      } else {
        kpiEl.innerHTML = `
          <div class="kpi-card"><div class="kpi-label">Active Value${tfTag}</div><div class="kpi-val">${fmtRs(totalCurrent)}</div><div class="kpi-sub">Cost: ${fmtRs(totalInvested)}${allActiveSub}</div></div>
          <div class="kpi-card"><div class="kpi-label">Unrealized P&amp;L${tfTag}</div><div class="kpi-val ${unrealPnl >= 0 ? "positive" : "negative"}">${fmtSignedRs(unrealPnl)} (${fmtPct(unrealPct, true)})</div><div class="kpi-sub">${unrealSub}</div></div>
          <div class="kpi-card"><div class="kpi-label">Realized P&amp;L${tfTag}</div><div class="kpi-val ${f.realizedPnl >= 0 ? "positive" : "negative"}">${fmtSignedRs(f.realizedPnl)} (${fmtPct(f.realizedPct, true)})</div><div class="kpi-sub">WR ${fmtPct(f.winRate)} · PF ${f.profitFactor}</div></div>
          <div class="kpi-card"><div class="kpi-label">${sliced.isFiltered ? `Period Invested${tfTag}` : "All-Time Invested"}</div><div class="kpi-val">${fmtRs(f.totalInvestedAllTime)}</div><div class="kpi-sub">Active + Sold${allActiveSub}</div></div>
          ${f.hasDividends ? `<div class="kpi-card"><div class="kpi-label">Dividends${tfTag}</div><div class="kpi-val positive">+${fmtRs(f.totalDividends)}</div></div>` : ""}
        `;
      }
    }

    // Expected Portfolio Performance Forecast (1M / 3M / 6M Prediction)
    if (outlookEl) {
      if (activeRows.length && pricedCurrent > 0) {
        const n500 = (cachedMarketPulse || []).find(m => m.Index_Name === "Nifty 500") || (cachedMarketPulse || [])[0];
        const regimeMult = (n500 && n500.Verdict === "Avoid") || regime === "COLD"
          ? 0.55
          : ((n500 && n500.Verdict === "Lean In") || regime === "HOT" ? 1.15 : 0.90);

        const baseByH = { "1M": 1.2, "3M": 3.8, "6M": 8.5 };
        ["1M", "3M", "6M"].forEach(hk => {
          const match = (cachedPerfSummary || []).find(s => s.Signal_Type === "Steady Accumulation" && s.Horizon === hk);
          if (match && match.Net_Expectancy_Pct !== null && match.Net_Expectancy_Pct !== undefined) {
            baseByH[hk] = Number(match.Net_Expectancy_Pct);
          }
        });

        let sigBackedVal = 0;
        activeRows.forEach(r => {
          if (r.HasLtp && recMap[r.Symbol]) sigBackedVal += r.CurrentValue;
        });
        const coveragePct = pricedCurrent > 0 ? Math.round((sigBackedVal / pricedCurrent) * 100) : 0;

        const cardsHtml = ["1M", "3M", "6M"].map(hk => {
          let baseRs = 0;
          let bullRs = 0;
          let bearRs = 0;
          activeRows.forEach(r => {
            if (!r.HasLtp || r.CurrentValue <= 0) return;
            const rec = recMap[r.Symbol];
            const val = r.CurrentValue;
            const p = r.CurrentPrice;
            const expPctRaw = rec && rec[`Exp_Net_${hk}`] !== null && rec[`Exp_Net_${hk}`] !== undefined
              ? Number(rec[`Exp_Net_${hk}`])
              : baseByH[hk];
            const expPct = Math.max(-15, Math.min(35, expPctRaw * regimeMult));
            baseRs += val * (expPct / 100);

            const t1H = rec && rec[`Target1_${hk}`] ? Number(rec[`Target1_${hk}`]) : r.Target1;
            const slH = rec && rec[`SL_${hk}`] ? Number(rec[`SL_${hk}`]) : r.StopLoss;
            const bullPct = p > 0 && t1H > p ? Math.min(45, ((t1H / p) - 1) * 100) : (hk === "1M" ? 12 : (hk === "3M" ? 20 : 35));
            const bearPct = p > 0 && slH < p ? Math.max(-20, ((slH / p) - 1) * 100) : (hk === "1M" ? -7 : (hk === "3M" ? -11 : -15));
            bullRs += val * (bullPct / 100);
            bearRs += val * (bearPct / 100);
          });
          const basePct = (baseRs / pricedCurrent) * 100;
          const bullPctTot = (bullRs / pricedCurrent) * 100;
          const bearPctTot = (bearRs / pricedCurrent) * 100;
          return `
            <div class="outlook-card">
              <div class="outlook-card-title">
                <span>${hk} Forecast</span>
                <span>${regimeMult < 0.8 ? "Caution Adj." : (regimeMult > 1 ? "Bull Adj." : "Neutral Adj.")}</span>
              </div>
              <div class="outlook-card-val ${baseRs >= 0 ? "positive" : "negative"}">
                ${fmtSignedRs(baseRs)} (${fmtPct(basePct, true)})
              </div>
              <div style="font-size:11px;color:var(--text-secondary);">
                Bear <strong class="negative">${fmtSignedRs(bearRs)} (${fmtPct(bearPctTot, true)})</strong> ·
                Bull <strong class="positive">${fmtSignedRs(bullRs)} (${fmtPct(bullPctTot, true)})</strong>
              </div>
            </div>
          `;
        }).join("");

        outlookEl.style.display = "block";
        outlookEl.innerHTML = `
          <summary>🔮 Expected Portfolio Outlook (1M / 3M / 6M) — <span style="font-weight:500;color:var(--text-secondary);">${coveragePct}% value signal-backed · statistical estimate</span></summary>
          <div class="outlook-grid">${cardsHtml}</div>
        `;
      } else {
        outlookEl.style.display = "none";
      }
    }

    // Sold-Off Forensics Panel
    if (forensicsEl) {
      if (closedRows.length) {
        forensicsEl.style.display = "block";
        forensicsEl.innerHTML = `
          <summary>📊 Sold-Off Performance${tfTag} (${closedRows.length} closed trades)</summary>
          <div class="forensics-grid">
            <div><span class="kpi-label">Avg Winner</span><br><strong class="positive">${fmtPct(f.avgWinPct, true)}</strong> (${f.avgWinDays}d avg hold)</div>
            <div><span class="kpi-label">Avg Loser</span><br><strong class="negative">${fmtPct(f.avgLossPct, true)}</strong> (${f.avgLossDays}d avg hold)</div>
            <div><span class="kpi-label">Profit Factor</span><br><strong>${f.profitFactor}</strong></div>
            <div><span class="kpi-label">Execution Check</span><br><strong>${f.avgLossDays > f.avgWinDays ? "⚠️ Holding losers longer than winners" : "✅ Cutting losers faster than winners"}</strong></div>
          </div>
        `;
      } else {
        forensicsEl.style.display = "none";
      }
    }

    // Unmatched Sells Warning
    if (unmatchedEl) {
      if (fifo.unmatchedSells.length) {
        unmatchedEl.style.display = "block";
        const syms = [...new Set(fifo.unmatchedSells.map(u => u.symbol))].slice(0, 6).join(", ");
        unmatchedEl.innerHTML = `⚠️ <strong>${fifo.unmatchedSells.length} unmatched sell(s)</strong> (${syms}) had no prior buy in uploaded CSVs — excluded from Realized P&amp;L. Upload prior FY CSV for full history.`;
      } else {
        unmatchedEl.style.display = "none";
      }
    }

    // Apply Scope, Action & Search Filters
    let rows = pState.scope === "ACTIVE" ? activeRows : (pState.scope === "SOLD" ? closedRows : [...activeRows, ...closedRows]);

    const q = (pState.search || (document.getElementById("globalSearchInput")?.value || "")).trim().toLowerCase();
    if (q) rows = rows.filter(r => r.Symbol.toLowerCase().includes(q));

    if (pState.action !== "ALL") {
      if (pState.action === "PYRAMID") rows = rows.filter(r => r.Action === "PYRAMID" || r.Action === "ADD");
      else rows = rows.filter(r => r.Action === pState.action);
    }

    if (pState.sortBy === "NEWEST") {
      rows = [...rows].sort((a, b) => (b.LastBuyDate || b.BuyDate || "").localeCompare(a.LastBuyDate || a.BuyDate || ""));
    } else if (pState.sortBy === "OLDEST") {
      rows = [...rows].sort((a, b) => (a.FirstBuyDate || a.BuyDate || "9999-99-99").localeCompare(b.FirstBuyDate || b.BuyDate || "9999-99-99"));
    } else if (pState.sortBy === "PNL_PCT") {
      rows = [...rows].sort((a, b) => (b.PnlPct ?? -999999) - (a.PnlPct ?? -999999));
    } else if (pState.sortBy === "PNL_RS") {
      rows = [...rows].sort((a, b) => (b.PnlRs ?? -999999999) - (a.PnlRs ?? -999999999));
    }

    // Render Mobile Cards or Desktop Table
    const useCards = pState.viewMode === "CARDS" || (pState.viewMode === "AUTO" && typeof window !== "undefined" && window.innerWidth < 768);
    if (useCards) {
      if (tableWrap) tableWrap.style.display = "none";
      if (cardsWrap) {
        cardsWrap.style.display = "grid";
        cardsWrap.innerHTML = rows.length ? rows.map(r => `
          <div class="stock-card" onclick="window.openStockDrawer && window.openStockDrawer('${r.Symbol}')">
            <div class="card-top">
              <div class="card-sym">${r.Symbol} <span class="card-sub" style="margin:0">(${r.Qty} @ ₹${fmtInt(r.AvgBuy)})</span></div>
              ${_actionBadge(r.Action)}
            </div>
            <div class="card-metrics" style="margin-top:8px">
              <div><div class="card-metric-label">Now ₹</div><strong>${r.CurrentPrice !== null ? "₹" + fmtInt(r.CurrentPrice) : '<span style="color:var(--text-secondary)">No LTP</span>'}</strong></div>
              <div><div class="card-metric-label">P&amp;L ₹</div><strong class="${r.PnlRs === null ? "" : (r.PnlRs >= 0 ? "positive" : "negative")}">${r.PnlRs !== null ? `${r.PnlRs >= 0 ? "+" : "-"}₹${Math.abs(Math.round(r.PnlRs)).toLocaleString("en-IN")}` : "-"}</strong></div>
              <div><div class="card-metric-label">P&amp;L %</div><strong class="${r.PnlPct === null ? "" : (r.PnlPct >= 0 ? "positive" : "negative")}">${r.PnlPct !== null ? fmtPct(r.PnlPct, true) : "-"}</strong></div>
            </div>
            <div style="font-size:11.5px;color:var(--text-secondary);margin:4px 0">${_statusPill(r.Status)} • ${r.HoldRemaining} • Wt ${fmtPct(r.WeightPct)}${r.BuyDate ? ` • Bought ${_fmtShortDate(r.BuyDate)}` : ""}</div>
            <div style="font-size:11.5px;color:var(--text-primary);margin-top:4px">${r.ExecHint}</div>
          </div>
        `).join("") : `<div class="empty-portfolio-card">No holdings match your filter.</div>`;
      }
      return;
    }

    if (tableWrap) tableWrap.style.display = "block";
    if (cardsWrap) cardsWrap.style.display = "none";

    const columns = [
      { title: "Symbol", field: "Symbol", frozen: true, width: 115 },
      { title: "Action", field: "Action", width: 115, formatter: c => _actionBadge(c.getValue()) },
      { title: "Status", field: "Status", width: 145, formatter: c => _statusPill(c.getValue()) },
      { title: "Qty", field: "Qty", width: 70, hozAlign: "right" },
      { title: "Avg Buy ₹", field: "AvgBuy", width: 90, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
      {
        title: "Current ₹",
        field: "CurrentPrice",
        width: 90,
        hozAlign: "right",
        formatter: c => c.getValue() === null ? '<span style="color:var(--text-secondary)">No LTP</span>' : fmtInt(c.getValue())
      },
      {
        title: "P&L ₹",
        field: "PnlRs",
        width: 100,
        hozAlign: "right",
        formatter: c => {
          const raw = c.getValue();
          if (raw === null || raw === undefined) return '<span style="color:var(--text-secondary)">-</span>';
          const v = Math.round(raw);
          return `<span class="${v >= 0 ? "positive" : "negative"}">${v >= 0 ? "+" : "-"}₹${Math.abs(v).toLocaleString("en-IN")}</span>`;
        }
      },
      {
        title: "P&L %",
        field: "PnlPct",
        width: 80,
        hozAlign: "right",
        formatter: c => {
          const raw = c.getValue();
          if (raw === null || raw === undefined) return '<span style="color:var(--text-secondary)">-</span>';
          return `<span class="${raw >= 0 ? "positive" : "negative"}">${fmtPct(raw, true)}</span>`;
        }
      },
      { title: "Wt %", field: "WeightPct", width: 65, hozAlign: "right", formatter: c => fmtPct(c.getValue()) },
      { title: "Buy Date", field: "BuyDate", width: 105, hozAlign: "center", formatter: c => _fmtShortDate(c.getValue()) },
      { title: "Hold Left", field: "HoldRemaining", width: 105, hozAlign: "center" },
      { title: "Target 1 ₹", field: "Target1", width: 85, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
      { title: "Stop-Loss ₹", field: "StopLoss", width: 95, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
      { title: "Execution Plan", field: "ExecHint", width: 320 },
      {
        title: "",
        field: "Symbol",
        width: 65,
        hozAlign: "center",
        formatter: c => {
          const d = c.getRow().getData();
          return d.IsClosed ? "" : `<button class="link-btn" onclick="event.stopPropagation(); window.PortfolioEngine.openEditModal('${d.Symbol}')">Edit</button>`;
        }
      }
    ];

    if (f.hasDividends) {
      columns.splice(8, 0, {
        title: "Div ₹",
        field: "Dividends",
        width: 75,
        hozAlign: "right",
        formatter: c => `₹${fmtInt(c.getValue())}`
      });
    }

    if (portfolioTableInstance) {
      portfolioTableInstance.setColumns(columns);
      portfolioTableInstance.replaceData(rows);
      requestAnimationFrame(() => portfolioTableInstance.redraw(true));
    } else {
      portfolioTableInstance = new Tabulator("#portfolioTable", {
        data: rows,
        columns,
        layout: "fitData",
        height: "62vh",
        pagination: "local",
        paginationSize: 25
      });
      portfolioTableInstance.on("rowClick", (e, row) => {
        if (e.target && e.target.closest("button")) return;
        const sym = row.getData().Symbol;
        if (sym && global.openStockDrawer) global.openStockDrawer(sym);
      });
    }
  }

  /* ==========================================================
     CSV Mapper, Edit Holding Modal & JSON Backup
     ========================================================== */
  function openCsvMapper(matrix, headers, onDone) {
    pendingMapperData = { matrix, headers, onDone };
    const modal = document.getElementById("csvMapperModal");
    if (!modal) return;
    const opts = `<option value="-1">— None —</option>` + headers.map((h, i) => `<option value="${i}">${h}</option>`).join("");
    ["mapSym", "mapQty", "mapPrice", "mapType", "mapDate"].forEach(id => {
      const sel = document.getElementById(id);
      if (sel) sel.innerHTML = opts;
    });
    modal.classList.add("open");
  }

  function applyCsvMapper(onDoneOverride) {
    if (!pendingMapperData) return;
    const { matrix, onDone } = pendingMapperData;
    const symIdx = parseInt(document.getElementById("mapSym").value, 10);
    const qtyIdx = parseInt(document.getElementById("mapQty").value, 10);
    const priceIdx = parseInt(document.getElementById("mapPrice").value, 10);
    const typeIdx = parseInt(document.getElementById("mapType").value, 10);
    const dateIdx = parseInt(document.getElementById("mapDate").value, 10);
    if (symIdx < 0 || qtyIdx < 0 || priceIdx < 0) return;

    const trades = [];
    const tradeOcc = {};
    for (let i = 1; i < matrix.length; i++) {
      const cols = matrix[i];
      const sym = resolveSymbol(cols[symIdx], cols[symIdx]);
      const rawQty = parseNum(cols[qtyIdx]);
      const qty = Math.abs(rawQty);
      const price = parseNum(cols[priceIdx]);
      let tType = typeIdx >= 0 ? String(cols[typeIdx] || "buy").toLowerCase() : (rawQty < 0 ? "sell" : "buy");
      tType = tType.includes("sell") || tType.includes("redemption") || tType === "s" ? "sell" : "buy";
      const dt = dateIdx >= 0 ? normalizeDate(cols[dateIdx]) : "";
      if (sym && !isNaN(qty) && !isNaN(price) && qty > 0) {
        const base = `${sym}|${dt}|${tType}|${qty}|${price}`;
        tradeOcc[base] = (tradeOcc[base] || 0) + 1;
        trades.push({ id: `${base}|#${tradeOcc[base]}`, symbol: sym, date: dt, type: tType, qty, price });
      }
    }
    mergeTrades(trades);
    document.getElementById("csvMapperModal")?.classList.remove("open");
    pendingMapperData = null;
    const cb = onDoneOverride || onDone;
    if (cb) cb();
  }

  function openEditModal(symbol) {
    const meta = getMeta();
    const fifo = computePortfolioFIFO(getTrades(), getDividends(), meta.overrides);
    const pos = fifo.active.find(a => a.symbol === symbol);
    if (!pos) return;
    const ov = meta.overrides[symbol] || {};
    document.getElementById("editSymTitle").textContent = symbol;
    document.getElementById("editQtyInput").value = pos.qty;
    document.getElementById("editAvgInput").value = pos.avgBuy.toFixed(2);
    document.getElementById("editModeSelect").value = ov.mode || (pos.daysHeld > 180 ? "LT" : "SWING");
    document.getElementById("editHoldingModal").dataset.sym = symbol;
    document.getElementById("editHoldingModal").classList.add("open");
  }

  function saveEditModal(onDone) {
    const modal = document.getElementById("editHoldingModal");
    const sym = modal?.dataset?.sym;
    if (!sym) return;
    const meta = getMeta();
    meta.overrides[sym] = {
      customQty: parseFloat(document.getElementById("editQtyInput").value),
      customAvg: parseFloat(document.getElementById("editAvgInput").value),
      mode: document.getElementById("editModeSelect").value
    };
    saveMeta(meta);
    modal.classList.remove("open");
    const cb = onDoneOverride || onDone;
    if (cb) cb();
  }

  function exportBackupJSON() {
    const payload = {
      version: 2,
      exportedAt: new Date().toISOString(),
      trades: getTrades(),
      dividends: getDividends(),
      meta: getMeta(),
      watchlist: _getStorage("stock_signals_watchlist_v1", [])
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `stocksignals_portfolio_backup_${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
  }

  function importBackupJSON(jsonText, onDone) {
    const data = JSON.parse(jsonText);
    if (Array.isArray(data.trades)) saveTrades(data.trades);
    if (Array.isArray(data.dividends)) saveDividends(data.dividends);
    if (data.meta) saveMeta(data.meta);
    if (Array.isArray(data.watchlist)) _setStorage("stock_signals_watchlist_v1", data.watchlist);
    const cb = onDoneOverride || onDone;
    if (cb) cb();
  }

  function getActiveHoldingsSummary() {
    const meta = getMeta();
    const fifo = computePortfolioFIFO(getTrades(), getDividends(), meta.overrides);
    return fifo.active.map(a => ({ symbol: a.symbol, qty: a.qty, avgPrice: a.avgBuy, lastDate: a.firstBuyDate }));
  }

  function getSymbolSnapshot(symbol, cachedRecommendations = [], cachedPriceMap = {}) {
    const sym = cleanSymbol(symbol);
    const meta = getMeta();
    const trades = getTrades();
    const dividendsList = getDividends();
    const fifo = computePortfolioFIFO(trades, dividendsList, meta.overrides);

    const recMap = {};
    let regime = "NEUTRAL";
    if (cachedRecommendations.length) {
      regime = cachedRecommendations[0].Market_Breadth_Regime || "NEUTRAL";
      cachedRecommendations.forEach(r => {
        if (!recMap[r.Symbol] || r.Score > recMap[r.Symbol].Score) recMap[r.Symbol] = r;
      });
    }

    const resolveLtp = s => {
      const r = recMap[s];
      const dbP = cachedPriceMap[s] || (r ? Number(r["Current Price"]) : null);
      if (dbP && dbP > 0) return { price: Number(dbP), source: "DB" };
      const csvP = meta.csvPrices && meta.csvPrices[s] ? Number(meta.csvPrices[s].price) : null;
      if (csvP && csvP > 0) return { price: csvP, source: "CSV" };
      return { price: null, source: "NONE" };
    };

    let totalInvested = 0;
    fifo.active.forEach(pos => {
      totalInvested += pos.invested;
    });
    const alloc = computeCapitalAllocation(meta.capital, totalInvested, regime);

    const activePos = fifo.active.find(a => a.symbol === sym) || null;
    const ltpInfo = resolveLtp(sym);
    const active = activePos ? evaluateActivePosition(activePos, ltpInfo.price, recMap[sym], alloc, meta) : null;

    const closedRaw = fifo.closed.find(c => c.symbol === sym) || null;
    let closed = null;
    if (closedRaw) {
      const postExitPct = ltpInfo.price && closedRaw.avgExit > 0
        ? ((ltpInfo.price / closedRaw.avgExit) - 1) * 100
        : null;
      const postExitLabel = postExitPct !== null
        ? (postExitPct > 10 ? "Sold Early" : (postExitPct < -5 ? "Good Exit" : "Flat"))
        : "Closed";
      closed = { ...closedRaw, currentPrice: ltpInfo.price, postExitPct, postExitLabel };
    }

    const symDividends = dividendsList
      .filter(d => cleanSymbol(d.symbol) === sym)
      .reduce((s, d) => s + Number(d.amount || 0), 0);

    const unrealizedPnl = active && active.PnlRs !== null ? Number(active.PnlRs) : 0;
    const realizedPnl = closed ? Number(closed.realizedPnl || 0) : 0;
    const netPnl = unrealizedPnl + realizedPnl + symDividends;

    return {
      symbol: sym,
      active,
      closed,
      dividends: symDividends,
      unrealizedPnl,
      realizedPnl,
      netPnl,
      hasPosition: Boolean(active || closed || symDividends > 0),
      groupedTransactions: getGroupedTransactions(sym),
      capital: meta.capital,
      alloc,
      priceSource: ltpInfo.source
    };
  }

  const PortfolioEngine = {
    parseNormalizedCSV,
    cleanSymbol,
    loadIsinMap,
    setIsinMap,
    resolveSymbol,
    normalizeDate,
    getTrades,
    getGroupedTransactions,
    mergeTrades,
    mergeDividends,
    mergeCsvPrices,
    getMeta,
    saveMeta,
    computePortfolioFIFO,
    getTimeframeBounds,
    slicePortfolioByTimeframe,
    computeCapitalAllocation,
    evaluateActivePosition,
    getActiveHoldingsSummary,
    getSymbolSnapshot,
    renderPortfolioView,
    openCsvMapper,
    applyCsvMapper,
    openEditModal,
    saveEditModal,
    exportBackupJSON,
    importBackupJSON,
    clearAll: () => {
      if (typeof localStorage !== "undefined") {
        localStorage.removeItem(TRADES_STORAGE_KEY);
        localStorage.removeItem(DIVIDENDS_STORAGE_KEY);
        localStorage.removeItem(LEGACY_HOLDINGS_KEY);
      }
    },
    setScope: s => { pState.scope = s; },
    setAction: a => { pState.action = a; },
    setTimeframe: tf => { pState.timeframe = tf || "ALL"; },
    setSortBy: s => { pState.sortBy = s || "DEFAULT"; },
    setSearch: q => { pState.search = q; },
    setViewMode: v => { pState.viewMode = v || "AUTO"; },
    getTabulator: () => portfolioTableInstance
  };

  global.PortfolioEngine = PortfolioEngine;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = PortfolioEngine;
  }
})(typeof window !== "undefined" ? window : globalThis);
