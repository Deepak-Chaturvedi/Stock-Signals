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
    if (raw === null || raw === undefined || raw === "") return "";
    // JS Date object (from SheetJS cellDates: true)
    if (raw instanceof Date) {
      if (isNaN(raw.getTime())) return "";
      const y = raw.getFullYear();
      const m = String(raw.getMonth() + 1).padStart(2, "0");
      const d = String(raw.getDate()).padStart(2, "0");
      return `${y}-${m}-${d}`;
    }
    // Excel serial date number (e.g. 46380 or 46380.40434)
    if (typeof raw === "number" && isFinite(raw) && raw > 25000 && raw < 75000) {
      const dt = new Date(Math.round((raw - 25569) * 86400000));
      if (!isNaN(dt.getTime())) {
        const y = dt.getUTCFullYear();
        const m = String(dt.getUTCMonth() + 1).padStart(2, "0");
        const d = String(dt.getUTCDate()).padStart(2, "0");
        return `${y}-${m}-${d}`;
      }
    }
    const s = String(raw).trim();
    if (!s) return "";
    // Numeric string Excel serial date
    if (/^\d{5}(?:\.\d+)?$/.test(s)) {
      const serial = parseFloat(s);
      if (serial > 25000 && serial < 75000) return normalizeDate(serial);
    }
    // YYYY-MM-DD or YYYY/MM/DD with optional time (T09:33:55 or 09:33:55)
    const iso = s.match(/^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?:[T\s].*)?$/);
    if (iso) {
      return `${iso[1]}-${iso[2].padStart(2, "0")}-${iso[3].padStart(2, "0")}`;
    }
    // DD-MMM-YY or DD-MMM-YYYY or "24 Dec 2026, 09:42 AM"
    const dmyText = s.match(/^(\d{1,2})[-/\s,]+([A-Za-z]{3})[a-z]*[-/\s,]+(\d{2,4})(?:[\s,T].*)?$/);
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
    // MMM DD, YYYY with optional time (e.g. "Dec 24, 2026 09:42 AM")
    const mdyText = s.match(/^([A-Za-z]{3})[a-z]*[\s]+(\d{1,2})[\s,]+(\d{2,4})(?:[\s,T].*)?$/);
    if (mdyText) {
      const mm = MONTHS[mdyText[1].toLowerCase()];
      if (mm) {
        const dd = mdyText[2].padStart(2, "0");
        let yyyy = mdyText[3];
        if (yyyy.length === 2) {
          const yy = parseInt(yyyy, 10);
          yyyy = String(yy <= 79 ? 2000 + yy : 1900 + yy);
        }
        return `${yyyy}-${mm}-${dd}`;
      }
    }
    // DD/MM/YYYY, DD-MM-YYYY, DD.MM.YYYY or 2-digit year with optional time ("24-12-2026 09:42:15 AM")
    const dmyNum = s.match(/^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})(?:[\s,T].*)?$/);
    if (dmyNum) {
      const dd = dmyNum[1].padStart(2, "0");
      const mm = dmyNum[2].padStart(2, "0");
      let yyyy = dmyNum[3];
      if (yyyy.length === 2) {
        const yy = parseInt(yyyy, 10);
        yyyy = String(yy <= 79 ? 2000 + yy : 1900 + yy);
      }
      return `${yyyy}-${mm}-${dd}`;
    }
    return "";
  }

  const pState = {
    scope: "ACTIVE",   // ACTIVE | SOLD | ALL
    action: "ALL",     // ALL | EXIT | BOOK PROFIT | REDUCE | PYRAMID | HOLD
    timeframe: "ALL",  // ALL | CUR_FY | PREV_FY | 1Y | YTD | 6M | 3M | 1M
    sortBy: "NEWEST",  // DEFAULT | NEWEST | OLDEST | PNL_PCT | PNL_RS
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

  function _normalizeHeader(h) {
    return String(h ?? "").trim().toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
  }

  function findColIndex(headers, aliases) {
    const norm = headers.map(_normalizeHeader);
    for (const a of aliases) {
      const idx = norm.indexOf(a);
      if (idx !== -1) return idx;
    }
    return -1;
  }

  function parseNum(raw) {
    if (raw === null || raw === undefined || raw === "") return NaN;
    if (typeof raw === "number") return isFinite(raw) ? raw : NaN;
    const cleaned = String(raw).replace(/[₹,\s]/g, "");
    return parseFloat(cleaned);
  }

  const SYM_ALIASES = [
    "symbol", "trading_symbol", "tradingsymbol", "scrip", "scrip_name", "instrument",
    "stock_symbol", "stock", "stock_name", "company", "company_name", "security",
    "security_name", "ticker", "name"
  ];
  const ISIN_ALIASES = ["isin", "isin_no", "isin_number", "isin_code"];
  const QTY_ALIASES = [
    "quantity", "qty", "quantity_available", "net_qty", "net_quantity",
    "shares", "units", "avail_qty", "executed_qty", "traded_qty", "filled_qty"
  ];
  const PRICE_ALIASES = [
    "price", "avg_price", "average_price", "average_buy_price", "avg_buy_price",
    "avg_cost", "buy_avg", "buy_price", "rate", "execution_price", "trade_price",
    "executed_price", "unit_price", "cost_per_share"
  ];
  const VALUE_ALIASES = [
    "value", "trade_value", "order_value", "buy_value", "invested_value", "invested_amount",
    "total_value", "net_value", "amount", "total_amount", "net_amount", "consideration",
    "turnover", "cost"
  ];
  const TYPE_ALIASES = ["trade_type", "type", "buy_sell", "side", "action", "transaction_type", "order_type"];
  const STATUS_ALIASES = ["order_status", "status", "trade_status", "state"];
  const DATE_ALIASES = [
    "trade_date", "execution_date", "execution_date_and_time", "order_execution_time",
    "execution_time", "date", "date_time", "datetime", "buy_date", "timestamp",
    "transaction_date", "transaction_date_time", "order_date"
  ];
  const DIV_ALIASES = ["dividend", "net_dividend", "dividend_amount", "net_dividend_amount", "div_amount", "amount"];
  const DIV_DATE_ALIASES = ["ex_date", "date", "dividend_date", "payment_date", "trade_date"];
  const ID_ALIASES = ["trade_id", "exchange_order_id", "order_id", "trade_no", "id"];
  const LTP_ALIASES = ["ltp", "last_price", "close", "closing_price", "previous_closing_price", "current_price", "cmp", "market_price"];
  const MKT_VAL_ALIASES = ["market_value", "cur_val", "current_value", "present_value", "closing_value"];
  const BAL_QTY_ALIASES = ["balance_quantity", "bal_qty", "balance_qty", "quantity_available"];

  function findHeaderRowIndex(matrix, maxScan = 45) {
    if (!Array.isArray(matrix) || !matrix.length) return 0;
    const limit = Math.min(matrix.length, maxScan);
    let bestIdx = 0;
    let bestScore = -1;
    for (let i = 0; i < limit; i++) {
      const row = matrix[i];
      if (!Array.isArray(row)) continue;
      const nonEmpty = row.filter(c => String(c ?? "").trim() !== "").length;
      if (nonEmpty < 2) continue;
      let score = 0;
      const hasSym = findColIndex(row, SYM_ALIASES) !== -1;
      const hasIsin = findColIndex(row, ISIN_ALIASES) !== -1;
      const hasQty = findColIndex(row, QTY_ALIASES) !== -1;
      const hasPrice = findColIndex(row, PRICE_ALIASES) !== -1;
      const hasVal = findColIndex(row, VALUE_ALIASES) !== -1;
      const hasDate = findColIndex(row, DATE_ALIASES) !== -1 || findColIndex(row, DIV_DATE_ALIASES) !== -1;
      const hasType = findColIndex(row, TYPE_ALIASES) !== -1;
      const hasDiv = row.some(c => _normalizeHeader(c).includes("dividend"));
      if (hasSym) score += 3;
      if (hasIsin) score += 2;
      if (hasQty) score += 3;
      if (hasPrice) score += 3;
      else if (hasVal) score += 2;
      if (hasDate) score += 2;
      if (hasType) score += 2;
      if (hasDiv) score += 3;
      if (score > bestScore) {
        bestScore = score;
        bestIdx = i;
      }
    }
    return bestScore >= 5 ? bestIdx : 0;
  }

  function parseNormalizedMatrix(rawMatrix) {
    if (!Array.isArray(rawMatrix) || rawMatrix.length < 2) {
      return { kind: "INVALID", rows: [], headers: [] };
    }
    const headerIdx = findHeaderRowIndex(rawMatrix);
    const matrix = rawMatrix.slice(headerIdx).filter(r => Array.isArray(r) && r.some(c => String(c ?? "").trim() !== ""));
    if (matrix.length < 2) return { kind: "INVALID", rows: [], headers: [] };

    const headers = matrix[0].map(h => String(h ?? "").trim());
    const normHeaders = headers.map(_normalizeHeader);

    const symIdx = findColIndex(headers, SYM_ALIASES);
    const isinIdx = findColIndex(headers, ISIN_ALIASES);
    const divIdx = findColIndex(headers, DIV_ALIASES);
    const amountIdx = findColIndex(headers, VALUE_ALIASES);
    const isDividend = (symIdx !== -1 || isinIdx !== -1) && divIdx !== -1 && normHeaders.some(h => h.includes("dividend"));

    if (isDividend) {
      const dtIdx = findColIndex(headers, DIV_DATE_ALIASES);
      const divs = [];
      const divOcc = {};
      for (let i = 1; i < matrix.length; i++) {
        const cols = matrix[i];
        const rawSymVal = symIdx !== -1 ? String(cols[symIdx] ?? "").trim() : "";
        if (/^(total|grand\s+total|subtotal|summary)$/i.test(rawSymVal)) continue;
        const sym = resolveSymbol(rawSymVal, isinIdx !== -1 ? cols[isinIdx] : "");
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

    const qtyIdx = findColIndex(headers, QTY_ALIASES);
    const priceIdx = findColIndex(headers, PRICE_ALIASES);
    const valIdx = amountIdx;
    const typeIdx = findColIndex(headers, TYPE_ALIASES);
    const statusIdx = findColIndex(headers, STATUS_ALIASES);
    const dateIdx = findColIndex(headers, DATE_ALIASES);
    const idIdx = findColIndex(headers, ID_ALIASES);
    const ltpIdx = findColIndex(headers, LTP_ALIASES);
    const mktValIdx = findColIndex(headers, MKT_VAL_ALIASES);
    const balQtyIdx = findColIndex(headers, BAL_QTY_ALIASES);

    if ((symIdx === -1 && isinIdx === -1) || qtyIdx === -1 || (priceIdx === -1 && valIdx === -1)) {
      return { kind: "NEEDS_MAPPER", rows: matrix, headers };
    }

    const trades = [];
    const inlineDividends = [];
    const csvPrices = {};
    const tradeOcc = {};
    const divOcc = {};
    for (let i = 1; i < matrix.length; i++) {
      const cols = matrix[i];
      const maxReqIdx = Math.max(symIdx, isinIdx, qtyIdx, priceIdx !== -1 ? priceIdx : valIdx);
      if (cols.length <= maxReqIdx) continue;

      // Skip cancelled / rejected / pending orders (common in Groww & broker order books)
      if (statusIdx !== -1) {
        const rawStatus = String(cols[statusIdx] ?? "").trim();
        if (rawStatus && /cancel|reject|fail|expire|pending|open/i.test(rawStatus)) continue;
      }

      const rawSymVal = symIdx !== -1 ? String(cols[symIdx] ?? "").trim() : "";
      if (/^(total|grand\s+total|subtotal|summary)$/i.test(rawSymVal)) continue;

      const sym = resolveSymbol(rawSymVal, isinIdx !== -1 ? cols[isinIdx] : "");
      if (!sym) continue;

      const dt = dateIdx !== -1 ? normalizeDate(cols[dateIdx]) : "";

      const rawQty = parseNum(cols[qtyIdx]);
      const rawPrice = priceIdx !== -1 ? parseNum(cols[priceIdx]) : NaN;
      const rawVal = valIdx !== -1 ? parseNum(cols[valIdx]) : NaN;

      // Extract fallback LTP from LTP column or Market/Closing Value / Qty
      let impliedLtp = ltpIdx !== -1 ? parseNum(cols[ltpIdx]) : NaN;
      if ((isNaN(impliedLtp) || impliedLtp <= 0) && mktValIdx !== -1) {
        const mv = parseNum(cols[mktValIdx]);
        const bq = balQtyIdx !== -1 ? parseNum(cols[balQtyIdx]) : Math.abs(rawQty);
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

      const rawType = typeIdx !== -1 ? String(cols[typeIdx] ?? "").trim().toLowerCase() : "";

      if (rawType.includes("dividend")) {
        const amt = !isNaN(rawVal) ? Math.abs(rawVal) : (!isNaN(rawPrice) ? Math.abs(rawPrice) : NaN);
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
      if (!isNaN(qty) && qty > 0 && (isNaN(price) || price < 0)) {
        if (!isNaN(rawVal) && Math.abs(rawVal) > 0) {
          price = Number((Math.abs(rawVal) / qty).toFixed(4));
        } else {
          price = 0;
        }
      }
      const tid = idIdx !== -1 ? String(cols[idIdx] ?? "").trim() : "";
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

  function parseNormalizedCSV(csvText) {
    return parseNormalizedMatrix(parseCSVMatrix(csvText));
  }

  let sheetJsPromise = null;
  function loadSheetJS() {
    if (global.XLSX && typeof global.XLSX.read === "function") {
      return Promise.resolve(global.XLSX);
    }
    if (sheetJsPromise) return sheetJsPromise;
    if (typeof document === "undefined") {
      return Promise.reject(new Error("Excel parser requires a browser environment or XLSX library."));
    }
    const urls = [
      "https://cdn.sheetjs.com/xlsx-0.20.3/package/dist/xlsx.full.min.js",
      "https://unpkg.com/xlsx@0.18.5/dist/xlsx.full.min.js"
    ];
    const loadScript = url => new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = url;
      s.async = true;
      s.onload = () => (global.XLSX ? resolve(global.XLSX) : reject(new Error("XLSX global missing")));
      s.onerror = () => reject(new Error(`Failed to load ${url}`));
      document.head.appendChild(s);
    });
    sheetJsPromise = loadScript(urls[0])
      .catch(() => loadScript(urls[1]))
      .catch(err => {
        sheetJsPromise = null;
        throw err;
      });
    return sheetJsPromise;
  }

  function parseWorkbookArrayBuffer(arrayBuffer, xlsxLib) {
    const XLSX = xlsxLib || global.XLSX;
    if (!XLSX || typeof XLSX.read !== "function") {
      throw new Error("Excel parser not loaded.");
    }
    const wb = XLSX.read(arrayBuffer, { type: "array", cellDates: true, raw: true });
    const sheetNames = Array.isArray(wb.SheetNames) ? wb.SheetNames : [];
    const allTrades = [];
    const allDividends = [];
    const allCsvPrices = {};
    let bestMapper = null;
    let lastHeaders = [];

    for (const name of sheetNames) {
      const sheet = wb.Sheets[name];
      if (!sheet) continue;
      const matrix = XLSX.utils.sheet_to_json(sheet, { header: 1, defval: "", raw: true });
      if (!Array.isArray(matrix) || matrix.length < 2) continue;
      const parsed = parseNormalizedMatrix(matrix);
      if (parsed.kind === "TRADES" && (parsed.rows.length || (parsed.dividends && parsed.dividends.length))) {
        allTrades.push(...parsed.rows);
        if (Array.isArray(parsed.dividends)) allDividends.push(...parsed.dividends);
        if (parsed.csvPrices) Object.assign(allCsvPrices, parsed.csvPrices);
        lastHeaders = parsed.headers || lastHeaders;
      } else if (parsed.kind === "DIVIDEND" && parsed.rows.length) {
        allDividends.push(...parsed.rows);
        lastHeaders = parsed.headers || lastHeaders;
      } else if (parsed.kind === "NEEDS_MAPPER" && (!bestMapper || parsed.rows.length > bestMapper.rows.length)) {
        bestMapper = parsed;
      }
    }

    if (allTrades.length) {
      return { kind: "TRADES", rows: allTrades, dividends: allDividends, csvPrices: allCsvPrices, headers: lastHeaders };
    }
    if (allDividends.length) {
      return { kind: "DIVIDEND", rows: allDividends, headers: lastHeaders };
    }
    if (bestMapper) return bestMapper;
    return { kind: "INVALID", rows: [], headers: [] };
  }

  async function parseBrokerFile(file) {
    if (!file) return { kind: "INVALID", rows: [], headers: [] };
    const name = String(file.name || "").toLowerCase();
    const isExcel = /\.(xlsx|xls|xlsb|ods)$/i.test(name)
      || String(file.type || "").includes("spreadsheet")
      || String(file.type || "").includes("ms-excel");
    if (isExcel) {
      const XLSX = await loadSheetJS();
      const buf = await file.arrayBuffer();
      return parseWorkbookArrayBuffer(buf, XLSX);
    }
    const text = await file.text();
    return parseNormalizedCSV(text);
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
    if (global.UserState && typeof global.UserState.markModified === "function") global.UserState.markModified();
  }

  function getDividends() {
    return _getStorage(DIVIDENDS_STORAGE_KEY, []);
  }

  function saveDividends(divs) {
    _setStorage(DIVIDENDS_STORAGE_KEY, divs);
    if (global.UserState && typeof global.UserState.markModified === "function") global.UserState.markModified();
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
    if (global.UserState && typeof global.UserState.markModified === "function") global.UserState.markModified();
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
        closedEvents: fifo.closedEvents || [],
        dividendsList: fifo.dividendsList || [],
        forensics: { ...fifo.forensics, allActiveInvested: fifo.forensics.activeInvested },
        isFiltered: false
      };
    }

    const refDate = refDateStr || _isoDate(new Date());
    const inRange = dt => Boolean(dt && dt >= bounds.startDate && dt <= bounds.endDate);

    // Period dividends
    const divMap = {};
    const periodDividendsList = [];
    let totalDividends = 0;
    for (const d of (fifo.dividendsList || [])) {
      if (!inRange(d.date)) continue;
      periodDividendsList.push(d);
      divMap[d.symbol] = (divMap[d.symbol] || 0) + Number(d.amount || 0);
      totalDividends += Number(d.amount || 0);
    }

    // Period closed exits (re-aggregated per symbol from lot-level FIFO events)
    const closedAgg = {};
    const periodClosedEvents = [];
    for (const ev of (fifo.closedEvents || [])) {
      if (!inRange(ev.exitDate)) continue;
      periodClosedEvents.push(ev);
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
      closedEvents: periodClosedEvents,
      dividendsList: periodDividendsList,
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
      HOT: { minPct: 80, maxPct: 95, label: "Strong" },
      NEUTRAL: { minPct: 65, maxPct: 80, label: "Mixed" },
      COLD: { minPct: 45, maxPct: 60, label: "Weak" }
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
      moodLabel: b.label,
      maxPositions: 18,
      maxCoreWinners: 4,
      maxBuyWeightPct: 8,
      coreThresholdPct: 5,
      driftTrimAbovePct: 12,
      driftTrimToPct: 10,
      maxSectorWeightPct: 30
    };
  }

  function _buildPortfolioContext(activeList, resolvePriceFn, capital, sectorsMap = {}) {
    const cap = Math.max(1000, Number(capital) || 1000000);
    const coreSymbols = new Set();
    const sectorValues = {};
    const sectorWeights = {};
    activeList.forEach(pos => {
      const p = resolvePriceFn(pos.symbol);
      const val = (p && p > 0) ? pos.qty * Number(p) : pos.invested;
      const wt = (val / cap) * 100;
      if (wt > 5.0) coreSymbols.add(pos.symbol);
      const secPair = sectorsMap && sectorsMap[pos.symbol];
      const secIdx = secPair && secPair[1] ? secPair[1] : "";
      if (secIdx) {
        sectorValues[secIdx] = (sectorValues[secIdx] || 0) + val;
      }
    });
    let topSector = null;
    Object.keys(sectorValues).forEach(k => {
      const pct = (sectorValues[k] / cap) * 100;
      sectorWeights[k] = pct;
      if (!topSector || pct > topSector.pct) topSector = { name: k, pct };
    });
    return {
      activeCount: activeList.length,
      coreSymbols,
      sectorValues,
      sectorWeights,
      topSector,
      sectorsMap: sectorsMap || {}
    };
  }

  function evaluateActivePosition(pos, curPrice, rec, alloc, meta, marketPulse = [], portfolioCtx = null) {
    const ov = (meta.overrides || {})[pos.symbol] || {};
    const mode = ov.mode || (pos.daysHeld > 180 ? "LT" : "SWING");
    const isLT = mode === "LT";
    const hasLtp = curPrice !== null && curPrice !== undefined && !isNaN(Number(curPrice)) && Number(curPrice) > 0;
    const sl = rec && rec.Stop_Loss_Price
      ? Number(rec.Stop_Loss_Price)
      : pos.avgBuy * (isLT ? 0.85 : 0.88);
    const t1 = rec && rec.Target1_Price
      ? Number(rec.Target1_Price)
      : pos.avgBuy * (isLT ? 1.30 : 1.35);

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
      && (pctAboveEma20 === null || pctAboveEma20 <= 8)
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
    } else if (weightPct > 12) {
      const excessVal = currentVal - alloc.capital * 0.10;
      const trimSh = Math.max(1, Math.floor(excessVal / price));
      action = "REDUCE";
      status = "Overweight >12%";
      execHint = `Trim ${trimSh} sh (~₹${fmtInt(trimSh * price)}) to bring weight back to 10%.`;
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
    } else if (pnlPct >= 2 && weightPct < 7.5 && notStretchedForPyramid && !pulseAvoid) {
      // Dynamic equity-% pyramiding (max 2 adds, 8% hard buy cap, <=4 Core Winners >5%, <=30% sector cap)
      const maxBuyCapRs = alloc.capital * 0.08;
      const coreThreshRs = alloc.capital * 0.05;
      const addChunkRs = alloc.capital * 0.025;
      const minAddRs = Math.max(10000, alloc.capital * 0.005);
      const otherCoreCount = portfolioCtx
        ? [...portfolioCtx.coreSymbols].filter(s => s !== pos.symbol).length
        : 0;
      const secPair = portfolioCtx && portfolioCtx.sectorsMap ? portfolioCtx.sectorsMap[pos.symbol] : null;
      const secIdx = secPair && secPair[1] ? secPair[1] : "";
      const secRoomRs = (secIdx && portfolioCtx)
        ? Math.max(0, alloc.capital * 0.30 - (portfolioCtx.sectorValues[secIdx] || 0))
        : Infinity;
      const coreBlocked = (currentVal + addChunkRs > coreThreshRs) && otherCoreCount >= 4;

      if (!coreBlocked && alloc.deployableCash >= minAddRs && secRoomRs >= minAddRs) {
        let stageLabel = "";
        if (weightPct < 5.5 && ((pnlPct >= 6 && (hasBullSignal || pnlPct >= 10)) || (isFreshActionableSignal && pnlPct >= 2))) {
          stageLabel = "Pyramid #1";
        } else if (weightPct >= 5.5 && weightPct < 7.5 && ((pnlPct >= 14 && (hasBullSignal || pnlPct >= 16)) || (isFreshActionableSignal && pnlPct >= 2))) {
          stageLabel = "Pyramid #2";
        }
        if (stageLabel) {
          const roomRs = Math.min(addChunkRs, alloc.deployableCash, maxBuyCapRs - currentVal, secRoomRs);
          const addSh = Math.floor(roomRs / price);
          if (addSh >= 1 && addSh * price >= minAddRs) {
            const buyZoneTxt = rec && rec.EMA20_Price ? `near ₹${fmtInt(price)} (20EMA ₹${fmtInt(rec.EMA20_Price)})` : `at ₹${fmtInt(price)}`;
            action = "PYRAMID";
            status = stageLabel;
            execHint = `Add +${addSh} sh (~₹${fmtInt(addSh * price)}, +2.5% cap) ${buyZoneTxt}; cap 8%, Trail${trailPct} SL ₹${fmtInt(trailStopPrice)}.`;
          }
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

  /* ==========================================================
     XIRR & Cash-Flow-Matched Benchmark Comparison (PME)
     ========================================================== */
  function computeXIRR(cashflows) {
    if (!Array.isArray(cashflows) || cashflows.length < 2) {
      return { rate: null, tooShort: false, spanDays: 0 };
    }
    const valid = cashflows
      .filter(cf => cf && cf.date && isFinite(Number(cf.amount)) && Math.abs(Number(cf.amount)) > 1e-9)
      .map(cf => ({
        date: String(cf.date).slice(0, 10),
        ms: new Date(`${String(cf.date).slice(0, 10)}T00:00:00Z`).getTime(),
        amount: Number(cf.amount)
      }))
      .filter(cf => isFinite(cf.ms))
      .sort((a, b) => a.ms - b.ms);

    if (valid.length < 2) return { rate: null, tooShort: false, spanDays: 0 };
    const hasNeg = valid.some(cf => cf.amount < 0);
    const hasPos = valid.some(cf => cf.amount > 0);
    if (!hasNeg || !hasPos) return { rate: null, tooShort: false, spanDays: 0 };

    const t0 = valid[0].ms;
    const msPerYear = 365 * 24 * 3600 * 1000;
    const spanDays = Math.round((valid[valid.length - 1].ms - t0) / (24 * 3600 * 1000));
    if (spanDays < 15) return { rate: null, tooShort: true, spanDays };

    const pts = valid.map(cf => ({ t: (cf.ms - t0) / msPerYear, a: cf.amount }));
    const npv = r => {
      const base = 1 + r;
      if (base <= 0) return NaN;
      let s = 0;
      for (let i = 0; i < pts.length; i++) s += pts[i].a / Math.pow(base, pts[i].t);
      return s;
    };
    const dnpv = r => {
      const base = 1 + r;
      if (base <= 0) return NaN;
      let s = 0;
      for (let i = 0; i < pts.length; i++) {
        if (pts[i].t === 0) continue;
        s -= (pts[i].t * pts[i].a) / Math.pow(base, pts[i].t + 1);
      }
      return s;
    };

    // 1. Newton-Raphson from 15% guess
    let r = 0.15;
    for (let i = 0; i < 60; i++) {
      const f = npv(r);
      if (!isFinite(f)) break;
      if (Math.abs(f) < 1e-6) {
        return { rate: Number((r * 100).toFixed(2)), tooShort: false, spanDays };
      }
      const df = dnpv(r);
      if (!isFinite(df) || Math.abs(df) < 1e-12) break;
      let next = r - f / df;
      if (next <= -0.99) next = (r - 0.99) / 2;
      if (next > 50) next = 50;
      if (Math.abs(next - r) < 1e-9) {
        if (Math.abs(npv(next)) < 1e-2) {
          return { rate: Number((next * 100).toFixed(2)), tooShort: false, spanDays };
        }
        break;
      }
      r = next;
    }

    // 2. Bounded bisection fallback across sub-brackets in [-0.99, 50.0]
    const grid = [-0.99, -0.9, -0.75, -0.5, -0.25, -0.1, 0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0];
    for (let g = 0; g < grid.length - 1; g++) {
      let lo = grid[g];
      let hi = grid[g + 1];
      let flo = npv(lo);
      let fhi = npv(hi);
      if (!isFinite(flo) || !isFinite(fhi)) continue;
      if (Math.abs(flo) < 1e-6) return { rate: Number((lo * 100).toFixed(2)), tooShort: false, spanDays };
      if (flo * fhi > 0) continue;
      for (let i = 0; i < 100; i++) {
        const mid = (lo + hi) / 2;
        const fmid = npv(mid);
        if (!isFinite(fmid)) break;
        if (Math.abs(fmid) < 1e-6 || (hi - lo) < 1e-8) {
          return { rate: Number((mid * 100).toFixed(2)), tooShort: false, spanDays };
        }
        if (flo * fmid <= 0) {
          hi = mid;
          fhi = fmid;
        } else {
          lo = mid;
          flo = fmid;
        }
      }
    }

    return { rate: null, tooShort: false, spanDays };
  }

  function _lookupIndexClose(series, indexName, dateStr) {
    if (!series || !Array.isArray(series.dates) || !series.dates.length) return null;
    const arr = series[indexName];
    if (!Array.isArray(arr) || !arr.length || !dateStr) return null;
    const target = String(dateStr).slice(0, 10);
    const dates = series.dates;
    if (target < dates[0]) return null;

    let lo = 0;
    let hi = dates.length - 1;
    let best = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (dates[mid] <= target) {
        best = mid;
        lo = mid + 1;
      } else {
        hi = mid - 1;
      }
    }
    if (best < 0) return null;
    for (let i = best; i >= 0; i--) {
      const v = Number(arr[i]);
      if (isFinite(v) && v > 0) return v;
    }
    return null;
  }

  function computeBenchmarkComparison(sliced, resolvedPriceMap = {}, benchmarkSeries = null, asOfDate = null) {
    const todayStr = asOfDate || _isoDate(new Date());
    const portFlows = [];
    let totalDeployed = 0;
    let totalTerminalPlusProceeds = 0;
    let totalDividends = 0;
    let unpricedActiveCount = 0;
    let earliestDate = null;
    let weightedHoldNum = 0;
    let weightedHoldDen = 0;

    const noteDate = d => {
      if (d && (!earliestDate || d < earliestDate)) earliestDate = d;
    };

    const closedEvents = sliced && Array.isArray(sliced.closedEvents) ? sliced.closedEvents : [];
    const activePositions = sliced && Array.isArray(sliced.active) ? sliced.active : [];
    const dividendsList = sliced && Array.isArray(sliced.dividendsList) ? sliced.dividendsList : [];

    for (const ev of closedEvents) {
      const cost = Number(ev.cost || 0);
      const proc = Number(ev.proceeds || 0);
      if (cost <= 0 || !ev.buyDate || !ev.exitDate) continue;
      noteDate(ev.buyDate);
      portFlows.push({ date: ev.buyDate, amount: -cost });
      portFlows.push({ date: ev.exitDate, amount: proc });
      totalDeployed += cost;
      totalTerminalPlusProceeds += proc;
      weightedHoldNum += cost * Number(ev.holdDays || daysBetween(ev.buyDate, ev.exitDate));
      weightedHoldDen += cost;
    }

    for (const pos of activePositions) {
      const lots = Array.isArray(pos.lots) && pos.lots.length
        ? pos.lots
        : [{ qty: pos.qty, price: pos.avgBuy, cost: pos.invested, date: pos.firstBuyDate }];
      const cp = resolvedPriceMap && resolvedPriceMap[pos.symbol] !== undefined && resolvedPriceMap[pos.symbol] !== null
        ? Number(resolvedPriceMap[pos.symbol])
        : null;
      const hasLtp = cp !== null && isFinite(cp) && cp > 0;
      if (!hasLtp) unpricedActiveCount += 1;

      for (const lot of lots) {
        const lQty = Number(lot.qty || 0);
        const lCost = Number(lot.cost !== undefined ? lot.cost : lQty * Number(lot.price || 0));
        if (lQty <= 0 || lCost <= 0 || !lot.date) continue;
        noteDate(lot.date);
        portFlows.push({ date: lot.date, amount: -lCost });
        const termVal = hasLtp ? lQty * cp : lCost;
        portFlows.push({ date: todayStr, amount: termVal });
        totalDeployed += lCost;
        totalTerminalPlusProceeds += termVal;
        weightedHoldNum += lCost * daysBetween(lot.date, todayStr);
        weightedHoldDen += lCost;
      }
    }

    for (const d of dividendsList) {
      const amt = Number(d.amount || 0);
      if (!d.date || amt <= 0) continue;
      portFlows.push({ date: d.date, amount: amt });
      totalDividends += amt;
    }

    const portNetPnl = (totalTerminalPlusProceeds + totalDividends) - totalDeployed;
    const portAbsPct = totalDeployed > 0 ? (portNetPnl / totalDeployed) * 100 : 0;
    const portXirr = computeXIRR(portFlows);
    const weightedHoldDays = weightedHoldDen > 0 ? Math.round(weightedHoldNum / weightedHoldDen) : 0;

    const benchmarks = {};
    const benchStartDate = (benchmarkSeries && Array.isArray(benchmarkSeries.dates) && benchmarkSeries.dates.length)
      ? benchmarkSeries.dates[0]
      : null;

    if (benchmarkSeries && benchStartDate) {
      for (const name of ["Nifty 500", "Nifty 50"]) {
        const bFlows = [];
        const pCovFlows = [];
        let covCost = 0;
        let benchEndVal = 0;
        let portCovEndVal = 0;
        let skippedPreHistory = 0;

        for (const ev of closedEvents) {
          const cost = Number(ev.cost || 0);
          const proc = Number(ev.proceeds || 0);
          if (cost <= 0 || !ev.buyDate || !ev.exitDate) continue;
          const idxBuy = _lookupIndexClose(benchmarkSeries, name, ev.buyDate);
          const idxExit = _lookupIndexClose(benchmarkSeries, name, ev.exitDate);
          if (!idxBuy || !idxExit) {
            skippedPreHistory += 1;
            continue;
          }
          const bExit = cost * (idxExit / idxBuy);
          bFlows.push({ date: ev.buyDate, amount: -cost });
          bFlows.push({ date: ev.exitDate, amount: bExit });
          pCovFlows.push({ date: ev.buyDate, amount: -cost });
          pCovFlows.push({ date: ev.exitDate, amount: proc });
          covCost += cost;
          benchEndVal += bExit;
          portCovEndVal += proc;
        }

        for (const pos of activePositions) {
          const lots = Array.isArray(pos.lots) && pos.lots.length
            ? pos.lots
            : [{ qty: pos.qty, price: pos.avgBuy, cost: pos.invested, date: pos.firstBuyDate }];
          const cp = resolvedPriceMap && resolvedPriceMap[pos.symbol] !== undefined && resolvedPriceMap[pos.symbol] !== null
            ? Number(resolvedPriceMap[pos.symbol])
            : null;
          const hasLtp = cp !== null && isFinite(cp) && cp > 0;
          const idxNow = _lookupIndexClose(benchmarkSeries, name, todayStr);

          for (const lot of lots) {
            const lQty = Number(lot.qty || 0);
            const lCost = Number(lot.cost !== undefined ? lot.cost : lQty * Number(lot.price || 0));
            if (lQty <= 0 || lCost <= 0 || !lot.date) continue;
            const idxBuy = _lookupIndexClose(benchmarkSeries, name, lot.date);
            if (!idxBuy || !idxNow) {
              skippedPreHistory += 1;
              continue;
            }
            const bEnd = lCost * (idxNow / idxBuy);
            const pEnd = hasLtp ? lQty * cp : lCost;
            bFlows.push({ date: lot.date, amount: -lCost });
            bFlows.push({ date: todayStr, amount: bEnd });
            pCovFlows.push({ date: lot.date, amount: -lCost });
            pCovFlows.push({ date: todayStr, amount: pEnd });
            covCost += lCost;
            benchEndVal += bEnd;
            portCovEndVal += pEnd;
          }
        }

        for (const d of dividendsList) {
          const amt = Number(d.amount || 0);
          if (!d.date || amt <= 0 || d.date < benchStartDate) continue;
          pCovFlows.push({ date: d.date, amount: amt });
          portCovEndVal += amt;
        }

        const coveragePct = totalDeployed > 0 ? Math.round((covCost / totalDeployed) * 100) : 0;
        const benchPnlRs = benchEndVal - covCost;
        const portCovPnlRs = portCovEndVal - covCost;
        const benchAbsPct = covCost > 0 ? (benchPnlRs / covCost) * 100 : 0;
        const benchXirr = computeXIRR(bFlows);
        const portCovXirr = coveragePct < 100 ? computeXIRR(pCovFlows) : portXirr;

        const basePortRate = portCovXirr.rate !== null ? portCovXirr.rate : portXirr.rate;
        const xirrAlpha = (basePortRate !== null && benchXirr.rate !== null)
          ? Number((basePortRate - benchXirr.rate).toFixed(2))
          : null;
        const pnlAlphaRs = covCost > 0 ? (portCovPnlRs - benchPnlRs) : null;

        // Point-to-point index return for the selected timeframe (or earliest trade date for All Time)
        const periodStart = (sliced && sliced.bounds && sliced.bounds.startDate)
          ? sliced.bounds.startDate
          : earliestDate;
        const pStartIdx = periodStart ? _lookupIndexClose(benchmarkSeries, name, periodStart) : null;
        const pEndIdx = _lookupIndexClose(benchmarkSeries, name, todayStr);
        const periodReturnPct = (pStartIdx && pEndIdx) ? ((pEndIdx / pStartIdx) - 1) * 100 : null;

        benchmarks[name] = {
          name,
          available: covCost > 0,
          coveredCost: covCost,
          coveragePct,
          skippedPreHistory,
          benchStartDate,
          benchPnlRs,
          benchAbsPct,
          benchXirr,
          portCovXirr,
          portCovPnlRs,
          xirrAlpha,
          pnlAlphaRs,
          periodReturnPct
        };
      }
    }

    return {
      asOfDate: todayStr,
      totalDeployed,
      totalDividends,
      portNetPnl,
      portAbsPct,
      portXirr,
      weightedHoldDays,
      unpricedActiveCount,
      benchStartDate,
      benchmarks
    };
  }

  function fmtCompactRs(v) {
    const abs = Math.abs(Number(v) || 0);
    if (abs >= 1e7) return `₹${(abs / 1e7).toFixed(2)}Cr`;
    if (abs >= 1e5) return `₹${(abs / 1e5).toFixed(1)}L`;
    if (abs >= 1e3) return `₹${Math.round(abs / 1e3)}K`;
    return `₹${Math.round(abs)}`;
  }

  function fmtSignedCompactRs(v) {
    const n = Number(v) || 0;
    return `${n >= 0 ? "+" : "-"}${fmtCompactRs(Math.abs(n))}`;
  }

  function renderPortfolioView(cachedRecommendations = [], cachedPriceMap = {}, cachedMarketPulse = [], cachedPerfSummary = [], cachedBenchmarkSeries = null, lastUpdated = null, cachedSectors = {}) {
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
    const tfGroupEl = document.getElementById("portfolioTimeframeGroup");
    const insightsEl = document.getElementById("portfolioInsightsPanel");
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
      if (tfBarEl) tfBarEl.classList.add("is-empty");
      if (tfGroupEl) tfGroupEl.style.display = "none";
      if (insightsEl) insightsEl.style.display = "none";
      if (unmatchedEl) unmatchedEl.style.display = "none";
      return;
    }

    if (tfBarEl) tfBarEl.classList.remove("is-empty");
    if (tfGroupEl) tfGroupEl.style.display = "flex";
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
    const portfolioCtx = _buildPortfolioContext(fifo.active, sym => resolvedPriceMap[sym], meta.capital, cachedSectors);
    const activeRows = sliced.active.map(pos => evaluateActivePosition(pos, resolvedPriceMap[pos.symbol], recMap[pos.symbol], alloc, meta, cachedMarketPulse, portfolioCtx));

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

    // Prepare Action Needed Today section (rendered inside unified Portfolio Insights panel)
    const priorityOrder = { EXIT: 1, "BOOK PROFIT": 2, REDUCE: 3, PYRAMID: 4, ADD: 5 };
    const urgentRows = activeRows
      .filter(r => priorityOrder[r.Action])
      .sort((a, b) => priorityOrder[a.Action] - priorityOrder[b.Action]);

    let urgentSectionHtml = "";
    let urgentSummaryPart = "";
    if (urgentRows.length) {
      const bucketOrder = ["EXIT", "BOOK PROFIT", "REDUCE", "PYRAMID"];
      const bucketKey = r => (r.Action === "ADD" ? "PYRAMID" : r.Action);
      const buckets = { EXIT: [], "BOOK PROFIT": [], REDUCE: [], PYRAMID: [] };
      const counts = {};
      urgentRows.forEach(r => {
        const k = bucketKey(r);
        counts[k] = (counts[k] || 0) + 1;
        if (!buckets[k]) buckets[k] = [];
        buckets[k].push(r);
      });

      // Sort each bucket by highest impact first
      buckets.EXIT.sort((a, b) => (b.CurrentValue || b.Invested || 0) - (a.CurrentValue || a.Invested || 0));
      buckets.REDUCE.sort((a, b) => (b.CurrentValue || b.Invested || 0) - (a.CurrentValue || a.Invested || 0));
      buckets["BOOK PROFIT"].sort((a, b) => (b.PnlRs || 0) - (a.PnlRs || 0));
      buckets.PYRAMID.sort((a, b) => (b.PnlPct || 0) - (a.PnlPct || 0));

      // Guarantee at least 2 items per present bucket, then fill up to 10 in priority order
      const maxChips = 10;
      const picked = [];
      const leftovers = [];
      bucketOrder.forEach(k => {
        const list = buckets[k] || [];
        picked.push(...list.slice(0, 2));
        leftovers.push(...list.slice(2));
      });
      const displayUrgent = picked.concat(leftovers.slice(0, Math.max(0, maxChips - picked.length))).slice(0, maxChips);
      const bucketRank = k => {
        const i = bucketOrder.indexOf(k);
        return i === -1 ? 99 : i;
      };
      displayUrgent.sort((a, b) => {
        const d = bucketRank(bucketKey(a)) - bucketRank(bucketKey(b));
        if (d !== 0) return d;
        const k = bucketKey(a);
        if (k === "BOOK PROFIT") return (b.PnlRs || 0) - (a.PnlRs || 0);
        if (k === "PYRAMID") return (b.PnlPct || 0) - (a.PnlPct || 0);
        return (b.CurrentValue || b.Invested || 0) - (a.CurrentValue || a.Invested || 0);
      });

      const remainingUrgent = Math.max(0, urgentRows.length - displayUrgent.length);
      const summaryParts = [
        counts.EXIT ? `${counts.EXIT} Exit` : "",
        counts["BOOK PROFIT"] ? `${counts["BOOK PROFIT"]} Book Profit` : "",
        counts.REDUCE ? `${counts.REDUCE} Reduce` : "",
        counts.PYRAMID ? `${counts.PYRAMID} Pyramid` : ""
      ].filter(Boolean).join(" · ");
      urgentSummaryPart = `⚡ ${urgentRows.length} Actions (${summaryParts})`;
      urgentSectionHtml = `
        <div class="insights-subsection">
          <div class="insights-subhead">⚡ Action Needed Today (${urgentRows.length}) <span>${summaryParts}</span></div>
          <div class="urgent-list">
            ${displayUrgent.map(r => `
              <div class="urgent-chip" onclick="window.openStockDrawer && window.openStockDrawer('${r.Symbol}')" title="${String(r.ExecHint || "").replace(/"/g, "&quot;")}">
                ${_actionBadge(r.Action)} <strong>${r.Symbol}</strong>
              </div>
            `).join("")}
            ${remainingUrgent > 0 ? `<span class="urgent-hint" style="align-self:center;">+${remainingUrgent} more</span>` : ""}
          </div>
        </div>
      `;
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
      kpiEl.className = `kpi-grid ${f.hasDividends ? "kpi-cols-5" : "kpi-cols-4"}`;
      const privCountSub = `🔒 Private · ${activeRows.length} active · ${closedRows.length} sold${allActiveSub}`;
      const kCard = (dLabel, mLabel, dVal, mVal, dSub, mSub, valCls = "", exactTitle = "") => {
        const tAttr = exactTitle ? ` title="${exactTitle}"` : "";
        return `
          <div class="kpi-card"${tAttr}>
            <div class="kpi-label"><span class="kpi-desktop">${dLabel}</span><span class="kpi-mobile">${mLabel}</span></div>
            <div class="kpi-val ${valCls}"><span class="kpi-desktop">${dVal}</span><span class="kpi-mobile">${mVal}</span></div>
            ${(dSub || mSub) ? `<div class="kpi-sub"><span class="kpi-desktop">${dSub || ""}</span><span class="kpi-mobile">${mSub || ""}</span></div>` : ""}
          </div>
        `;
      };
      const invLabelD = sliced.isFiltered ? `Period Invested${tfTag}` : "All-Time Invested";
      if (pState.scope === "SOLD") {
        kpiEl.innerHTML = [
          kCard(`Sold Cost Basis${tfTag}`, "Sold Cost", fmtRs(f.closedCost), fmtCompactRs(f.closedCost), `Proceeds: ${fmtRs(f.closedProceeds)}`, `${f.closedCount} Sold`, "", `Sold Cost: ${fmtRs(f.closedCost)}`),
          kCard(`Realized P&amp;L${tfTag}`, "Realized", `${fmtSignedRs(f.realizedPnl)} (${fmtPct(f.realizedPct, true)})`, fmtSignedCompactRs(f.realizedPnl), `${f.closedCount} sold`, fmtPct(f.realizedPct, true), f.realizedPnl >= 0 ? "positive" : "negative", `Realized: ${fmtSignedRs(f.realizedPnl)}`),
          kCard(`Sold Win Rate${tfTag}`, "Win Rate", fmtPct(f.winRate), fmtPct(f.winRate), `PF ${f.profitFactor}`, `PF ${f.profitFactor}`),
          kCard(invLabelD, "Invested", fmtRs(f.totalInvestedAllTime), fmtCompactRs(f.totalInvestedAllTime), privCountSub, `${activeRows.length} Active`, "", `Invested: ${fmtRs(f.totalInvestedAllTime)}`),
          f.hasDividends ? kCard(`Dividends${tfTag}`, "Dividends", `+${fmtRs(f.totalDividends)}`, fmtSignedCompactRs(f.totalDividends), "", "Received", "positive", `Dividends: +${fmtRs(f.totalDividends)}`) : ""
        ].join("");
      } else if (pState.scope === "ALL") {
        kpiEl.innerHTML = [
          kCard(invLabelD, "Invested", fmtRs(f.totalInvestedAllTime), fmtCompactRs(f.totalInvestedAllTime), privCountSub, `${activeRows.length} Active`, "", `Invested: ${fmtRs(f.totalInvestedAllTime)}`),
          kCard(`Unrealized P&amp;L${tfTag}`, "Unrealized", `${fmtSignedRs(unrealPnl)} (${fmtPct(unrealPct, true)})`, fmtSignedCompactRs(unrealPnl), unrealSub, fmtPct(unrealPct, true), unrealPnl >= 0 ? "positive" : "negative", `Unrealized: ${fmtSignedRs(unrealPnl)}`),
          kCard(`Realized P&amp;L${tfTag}`, "Realized", `${fmtSignedRs(f.realizedPnl)} (${fmtPct(f.realizedPct, true)})`, fmtSignedCompactRs(f.realizedPnl), `${closedRows.length} sold · WR ${fmtPct(f.winRate)}`, `${closedRows.length} Sold`, f.realizedPnl >= 0 ? "positive" : "negative", `Realized: ${fmtSignedRs(f.realizedPnl)}`),
          kCard(`Net Total P&amp;L${tfTag}`, "Net P&amp;L", `${fmtSignedRs(netTotalPnl)} (${fmtPct(netTotalPct, true)})`, fmtSignedCompactRs(netTotalPnl), `Unreal + Real${f.hasDividends ? " + Div" : ""}`, fmtPct(netTotalPct, true), netTotalPnl >= 0 ? "positive" : "negative", `Net P&L: ${fmtSignedRs(netTotalPnl)}`),
          f.hasDividends ? kCard(`Dividends${tfTag}`, "Dividends", `+${fmtRs(f.totalDividends)}`, fmtSignedCompactRs(f.totalDividends), `PF ${f.profitFactor}`, `WR ${fmtPct(f.winRate)}`, "positive", `Dividends: +${fmtRs(f.totalDividends)}`) : ""
        ].join("");
      } else {
        kpiEl.innerHTML = [
          kCard(`Active Value${tfTag}`, "Active", fmtRs(totalCurrent), fmtCompactRs(totalCurrent), `Cost: ${fmtRs(totalInvested)}${allActiveSub}`, `${activeRows.length} Active`, "", `Active Value: ${fmtRs(totalCurrent)}`),
          kCard(`Unrealized P&amp;L${tfTag}`, "Unrealized", `${fmtSignedRs(unrealPnl)} (${fmtPct(unrealPct, true)})`, fmtSignedCompactRs(unrealPnl), unrealSub, fmtPct(unrealPct, true), unrealPnl >= 0 ? "positive" : "negative", `Unrealized: ${fmtSignedRs(unrealPnl)}`),
          kCard(`Realized P&amp;L${tfTag}`, "Realized", `${fmtSignedRs(f.realizedPnl)} (${fmtPct(f.realizedPct, true)})`, fmtSignedCompactRs(f.realizedPnl), `${closedRows.length} sold · WR ${fmtPct(f.winRate)} · PF ${f.profitFactor}`, `${closedRows.length} Sold`, f.realizedPnl >= 0 ? "positive" : "negative", `Realized: ${fmtSignedRs(f.realizedPnl)}`),
          kCard(invLabelD, "Invested", fmtRs(f.totalInvestedAllTime), fmtCompactRs(f.totalInvestedAllTime), privCountSub, `Cost ${fmtCompactRs(totalInvested)}`, "", `Invested: ${fmtRs(f.totalInvestedAllTime)}`),
          f.hasDividends ? kCard(`Dividends${tfTag}`, "Dividends", `+${fmtRs(f.totalDividends)}`, fmtSignedCompactRs(f.totalDividends), "", `WR ${fmtPct(f.winRate)}`, "positive", `Dividends: +${fmtRs(f.totalDividends)}`) : ""
        ].join("");
      }
    }

    // Combined Collapsible Portfolio Insights Window (Action Needed + Benchmark + Outlook + Sold-Off)
    let benchSectionHtml = "";
    let benchSummaryPart = "";
    const asOfDate = lastUpdated ? String(lastUpdated).slice(0, 10) : _isoDate(new Date());
    const cmp = computeBenchmarkComparison(sliced, resolvedPriceMap, cachedBenchmarkSeries, asOfDate);
    if (cmp.totalDeployed > 0) {
      const fmtXirr = xr => {
        if (!xr) return "—";
        if (xr.tooShort) return `<span style="color:var(--text-secondary);font-size:13px;">Too short (&lt;15d)</span>`;
        if (xr.rate === null) return "—";
        return `${xr.rate >= 0 ? "+" : ""}${xr.rate.toFixed(1)}%`;
      };
      const fmtAlphaPill = alpha => {
        if (alpha === null || alpha === undefined || !isFinite(alpha)) return "";
        const cls = alpha >= 0 ? "alpha-pos" : "alpha-neg";
        return `<span class="alpha-badge ${cls}">Alpha ${alpha >= 0 ? "+" : ""}${alpha.toFixed(1)}%</span>`;
      };
      const n500 = cmp.benchmarks["Nifty 500"];
      const n50 = cmp.benchmarks["Nifty 50"];
      const bSum = [];
      if (cmp.portXirr.rate !== null) bSum.push(`XIRR ${cmp.portXirr.rate >= 0 ? "+" : ""}${cmp.portXirr.rate.toFixed(1)}%`);
      else if (cmp.portXirr.tooShort) bSum.push(`${fmtPct(cmp.portAbsPct, true)} abs`);
      if (n500 && n500.benchXirr.rate !== null) bSum.push(`vs Nifty 500 ${n500.benchXirr.rate >= 0 ? "+" : ""}${n500.benchXirr.rate.toFixed(1)}%`);
      if (n500 && n500.xirrAlpha !== null) bSum.push(`(Alpha ${n500.xirrAlpha >= 0 ? "+" : ""}${n500.xirrAlpha.toFixed(1)}%)`);
      benchSummaryPart = bSum.join(" ");

      const renderBenchCard = (b, fallbackLabel) => {
        if (!b || !b.available) {
          return `
            <div class="benchmark-card">
              <div class="benchmark-card-title"><span>vs. ${fallbackLabel}</span></div>
              <div style="font-size:12px;color:var(--text-secondary);margin-top:6px;">Benchmark index history unavailable.</div>
            </div>
          `;
        }
        const bCls = b.benchXirr.rate !== null
          ? (b.benchXirr.rate >= 0 ? "positive" : "negative")
          : (b.benchAbsPct >= 0 ? "positive" : "negative");
        const pAlphaCls = b.pnlAlphaRs !== null && b.pnlAlphaRs >= 0 ? "positive" : "negative";
        return `
          <div class="benchmark-card">
            <div class="benchmark-card-title">
              <span>vs. ${b.name} <span style="font-weight:500;">(Same Dates)</span></span>
              ${fmtAlphaPill(b.xirrAlpha)}
            </div>
            <div class="benchmark-card-val ${bCls}">${fmtXirr(b.benchXirr)} <span class="benchmark-unit">XIRR</span></div>
            <div class="benchmark-meta">
              Hypo P&amp;L: <strong class="${b.benchPnlRs >= 0 ? "positive" : "negative"}">${fmtSignedRs(b.benchPnlRs)}</strong> (${fmtPct(b.benchAbsPct, true)})
              ${b.pnlAlphaRs !== null ? ` · ₹ Alpha: <strong class="${pAlphaCls}">${fmtSignedRs(b.pnlAlphaRs)}</strong>` : ""}
            </div>
            <div class="benchmark-sub">
              ${b.periodReturnPct !== null ? `Period Index: <strong>${fmtPct(b.periodReturnPct, true)}</strong>` : ""}
              ${b.coveragePct < 100 ? ` · Cov: <strong>${b.coveragePct}%</strong> (since ${b.benchStartDate.slice(0, 7)})` : ""}
            </div>
          </div>
        `;
      };

      const noteParts = [];
      if (n500 && n500.coveragePct < 100) noteParts.push(`Benchmark history starts ${n500.benchStartDate.slice(0, 7)} — ${n500.coveragePct}% of capital covered`);
      if (cmp.unpricedActiveCount > 0) noteParts.push(`${cmp.unpricedActiveCount} holding(s) valued at cost (no LTP)`);

      const ICON_BAR_CHART = `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>`;
      const ICON_INFO = `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>`;
      benchSectionHtml = `
        <div class="insights-subsection">
          <div class="insights-subhead">${ICON_BAR_CHART}<span>Performance vs. Benchmark${tfTag}</span></div>
          <div class="benchmark-grid">
            <div class="benchmark-card benchmark-card-port">
              <div class="benchmark-card-title">
                <span>Your Portfolio${tfTag}</span>
                <span class="alpha-badge alpha-neutral">Avg ${cmp.weightedHoldDays}d hold</span>
              </div>
              <div class="benchmark-card-val ${(cmp.portXirr.rate !== null ? cmp.portXirr.rate : cmp.portAbsPct) >= 0 ? "positive" : "negative"}">
                ${fmtXirr(cmp.portXirr)} ${cmp.portXirr.rate !== null ? `<span class="benchmark-unit">XIRR</span>` : ""}
              </div>
              <div class="benchmark-meta">
                Net P&amp;L: <strong class="${cmp.portNetPnl >= 0 ? "positive" : "negative"}">${fmtSignedRs(cmp.portNetPnl)}</strong> (${fmtPct(cmp.portAbsPct, true)} abs)
              </div>
              <div class="benchmark-sub">
                Deployed: <strong>${fmtRs(cmp.totalDeployed)}</strong>${cmp.totalDividends > 0 ? ` · Div: <strong>+${fmtRs(cmp.totalDividends)}</strong>` : ""}
              </div>
            </div>
            ${renderBenchCard(n500, "Nifty 500")}
            ${renderBenchCard(n50, "Nifty 50")}
          </div>
          ${noteParts.length ? `<div class="benchmark-note">${ICON_INFO}<span>${noteParts.join(" · ")}</span></div>` : ""}
        </div>
      `;
    }

    let outlookSectionHtml = "";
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

      const ICON_COMPASS = `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>`;
      outlookSectionHtml = `
        <div class="insights-subsection">
          <div class="insights-subhead">${ICON_COMPASS}<span>Expected Portfolio Outlook (1M / 3M / 6M)</span> <span class="insights-submeta">${coveragePct}% value signal-backed · statistical estimate</span></div>
          <div class="outlook-grid">${cardsHtml}</div>
        </div>
      `;
    }

    let forensicsSectionHtml = "";
    let forensicsSummaryPart = "";
    if (closedRows.length) {
      forensicsSummaryPart = `${closedRows.length} closed`;
      const ICON_TREND_DOWN = `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="23 18 13.5 8.5 8.5 13.5 1 6"/><polyline points="17 18 23 18 23 12"/></svg>`;
      const ICON_WARN = `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`;
      const ICON_CHECK_CIRCLE = `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>`;
      const execCheckHtml = f.avgLossDays > f.avgWinDays
        ? `<span class="exec-check-label exec-warn">${ICON_WARN}<span>Holding losers longer than winners</span></span>`
        : `<span class="exec-check-label exec-ok">${ICON_CHECK_CIRCLE}<span>Cutting losers faster than winners</span></span>`;
      forensicsSectionHtml = `
        <div class="insights-subsection">
          <div class="insights-subhead">${ICON_TREND_DOWN}<span>Sold-Off Performance${tfTag} (${closedRows.length} closed trades)</span></div>
          <div class="forensics-grid">
            <div><span class="kpi-label">Avg Winner</span><br><strong class="positive">${fmtPct(f.avgWinPct, true)}</strong> (${f.avgWinDays}d avg hold)</div>
            <div><span class="kpi-label">Avg Loser</span><br><strong class="negative">${fmtPct(f.avgLossPct, true)}</strong> (${f.avgLossDays}d avg hold)</div>
            <div><span class="kpi-label">Profit Factor</span><br><strong>${f.profitFactor}</strong></div>
            <div><span class="kpi-label">Execution Check</span><br><strong>${execCheckHtml}</strong></div>
          </div>
        </div>
      `;
    }

    // Holdings in the News (72H) strip inside Insights panel
    let newsSectionHtml = "";
    let newsSummaryPart = "";
    const heldNewsList = global.getPortfolioNewsSummary
      ? global.getPortfolioNewsSummary(activeRows.map(r => r.Symbol))
      : [];
    if (heldNewsList.length) {
      newsSummaryPart = `${heldNewsList.length} in News`;
      newsSectionHtml = `
        <div class="insights-subsection holdings-news-row">
          <span class="holdings-news-label">Holdings in the News</span>
          <div class="holdings-news-chips">
            ${heldNewsList.slice(0, 10).map(n => `
              <div class="urgent-chip" onclick="window.openStockDrawer && window.openStockDrawer('${n.symbol}', { expandNews: true })" title="${String((n.label ? n.label + " — " : "") + (n.headline || "")).replace(/"/g, "&quot;")}">
                <span class="inline-news-icon ${n.cls}">${n.icon}</span> <strong>${n.symbol}</strong>
              </div>
            `).join("")}
          </div>
          <a href="#news" class="portfolio-news-link" onclick="event.preventDefault(); window.openPortfolioNews && window.openPortfolioNews()" title="View all Portfolio news"><svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 22h16a2 2 0 0 0 2-2V4a2 2 0 0 0-2-2H8a2 2 0 0 0-2 2v16a2 2 0 0 1-2 2Zm0 0a2 2 0 0 1-2-2v-9c0-1.1.9-2 2-2h2"/><path d="M18 14h-8"/><path d="M15 18h-5"/><path d="M10 6h8v4h-8V6Z"/></svg><span>News</span></a>
        </div>
      `;
    }

    if (insightsEl) {
      const combinedBody = [urgentSectionHtml, newsSectionHtml, benchSectionHtml, outlookSectionHtml, forensicsSectionHtml].filter(Boolean).join("");
      if (combinedBody) {
        const wasOpen = insightsEl.hasAttribute("open");
        const topSummaryParts = [urgentSummaryPart, newsSummaryPart, benchSummaryPart, forensicsSummaryPart].filter(Boolean).join(" · ");
        insightsEl.style.display = "block";
        const topSecTxt = portfolioCtx.topSector
          ? `${portfolioCtx.topSector.name.replace("Nifty ", "")} <strong class="${portfolioCtx.topSector.pct > 30 ? "negative" : ""}">${portfolioCtx.topSector.pct.toFixed(1)}%</strong> (≤30%)`
          : "—";
        const guardrailsHtml = `
          <div class="insights-subsection" style="display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:var(--text-secondary);">
            <span>Holdings: <strong class="${portfolioCtx.activeCount > 18 ? "negative" : ""}">${portfolioCtx.activeCount} / 18</strong></span>
            <span>Core Winners (&gt;5%): <strong class="${portfolioCtx.coreSymbols.size > 4 ? "negative" : ""}">${portfolioCtx.coreSymbols.size} / 4</strong></span>
            <span>Buy Cap: <strong>8%</strong> (${fmtCompactRs(meta.capital * 0.08)})</span>
            <span>Top Sector: ${topSecTxt}</span>
          </div>
        `;
        const ICON_INSIGHTS = `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>`;
        insightsEl.innerHTML = `
          <summary>${ICON_INSIGHTS}<span>Portfolio Insights &amp; Actions${tfTag}</span>${topSummaryParts ? ` — <span style="font-weight:500;color:var(--text-secondary);">${topSummaryParts}</span>` : ""}</summary>
          <div class="insights-body">${guardrailsHtml}${combinedBody}</div>
        `;
        if (wasOpen) insightsEl.setAttribute("open", "");
        else insightsEl.removeAttribute("open");
      } else {
        insightsEl.style.display = "none";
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
    if (q) {
      rows = rows.filter(r =>
        r.Symbol.toLowerCase().includes(q) ||
        Boolean(global.UserState && global.UserState.matchesNoteQuery(r.Symbol, q))
      );
    }

    if (pState.action !== "ALL") {
      if (pState.action === "PYRAMID") rows = rows.filter(r => r.Action === "PYRAMID" || r.Action === "ADD");
      else rows = rows.filter(r => r.Action === pState.action);
    }

    if (pState.sortBy === "NEWEST") {
      rows = [...rows].sort((a, b) => (b.BuyDate || b.LastBuyDate || "").localeCompare(a.BuyDate || a.LastBuyDate || ""));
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
              <div class="card-sym">${r.Symbol} ${r.IsClosed ? PORTFOLIO_BADGE_SOLD_HTML : PORTFOLIO_BADGE_ACTIVE_HTML} ${!r.IsClosed && global.getStockGuardrailBadgesHtml ? global.getStockGuardrailBadgesHtml(r.Symbol) : ""}${global.getNewsBadgeHtml ? global.getNewsBadgeHtml(r.Symbol) : ""}${global.UserState ? global.UserState.getInlineBadgesHtml(r.Symbol) : ""} <span class="card-sub" style="margin:0">(${r.Qty} @ ₹${fmtInt(r.AvgBuy)})</span></div>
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

    const isMobile = typeof window !== "undefined" && window.innerWidth < 768;
    const columns = [
      {
        title: "Symbol",
        field: "Symbol",
        frozen: true,
        minWidth: isMobile ? 128 : 170,
        formatter: c => {
          const sym = c.getValue();
          const row = c.getRow().getData();
          const pb = row && row.IsClosed ? PORTFOLIO_BADGE_SOLD_HTML : PORTFOLIO_BADGE_ACTIVE_HTML;
          const gb = row && !row.IsClosed && global.getStockGuardrailBadgesHtml ? global.getStockGuardrailBadgesHtml(sym) : "";
          const nb = global.getNewsBadgeHtml ? ` ${global.getNewsBadgeHtml(sym)}` : "";
          const ub = global.UserState ? global.UserState.getInlineBadgesHtml(sym) : "";
          return `${sym} ${pb}${gb}${nb}${ub}`;
        }
      },
      { title: "Action", field: "Action", minWidth: 112, formatter: c => _actionBadge(c.getValue()) },
      { title: "Status", field: "Status", minWidth: 148, formatter: c => _statusPill(c.getValue()) },
      { title: "Qty", field: "Qty", minWidth: 68, hozAlign: "right" },
      { title: "Avg Buy ₹", field: "AvgBuy", minWidth: 98, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
      {
        title: "Current ₹",
        field: "CurrentPrice",
        minWidth: 96,
        hozAlign: "right",
        formatter: c => c.getValue() === null ? '<span style="color:var(--text-secondary)">No LTP</span>' : fmtInt(c.getValue())
      },
      {
        title: "P&L ₹",
        field: "PnlRs",
        minWidth: 104,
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
        minWidth: 86,
        hozAlign: "right",
        formatter: c => {
          const raw = c.getValue();
          if (raw === null || raw === undefined) return '<span style="color:var(--text-secondary)">-</span>';
          return `<span class="${raw >= 0 ? "positive" : "negative"}">${fmtPct(raw, true)}</span>`;
        }
      },
      { title: "Wt %", field: "WeightPct", minWidth: 74, hozAlign: "right", formatter: c => fmtPct(c.getValue()) },
      { title: "Buy Date", field: "BuyDate", minWidth: 106, hozAlign: "center", sorter: "string", formatter: c => _fmtShortDate(c.getValue()) },
      { title: "Hold Left", field: "HoldRemaining", minWidth: 108, hozAlign: "center" },
      { title: "Target 1 ₹", field: "Target1", minWidth: 98, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
      { title: "Stop-Loss ₹", field: "StopLoss", minWidth: 106, hozAlign: "right", formatter: c => fmtInt(c.getValue()) },
      { title: "Execution Plan", field: "ExecHint", minWidth: 260 },
      {
        title: "",
        field: "Symbol",
        minWidth: 64,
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
        minWidth: 82,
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
        layout: "fitDataStretch",
        maxHeight: "62vh",
        pagination: "local",
        paginationSize: 25,
        initialSort: [{ column: "BuyDate", dir: "desc" }]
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
    const opts = `<option value="-1">— None —</option>` + headers.map((h, i) => `<option value="${i}">${h || `Col ${i + 1}`}</option>`).join("");
    ["mapSym", "mapQty", "mapPrice", "mapValue", "mapType", "mapDate"].forEach(id => {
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
    const valEl = document.getElementById("mapValue");
    const valIdx = valEl ? parseInt(valEl.value, 10) : -1;
    const typeIdx = parseInt(document.getElementById("mapType").value, 10);
    const dateIdx = parseInt(document.getElementById("mapDate").value, 10);
    if (symIdx < 0 || qtyIdx < 0 || (priceIdx < 0 && valIdx < 0)) return;

    const trades = [];
    const tradeOcc = {};
    for (let i = 1; i < matrix.length; i++) {
      const cols = matrix[i];
      const sym = resolveSymbol(cols[symIdx], cols[symIdx]);
      const rawQty = parseNum(cols[qtyIdx]);
      const qty = Math.abs(rawQty);
      let price = priceIdx >= 0 ? parseNum(cols[priceIdx]) : NaN;
      if ((isNaN(price) || price < 0) && valIdx >= 0 && qty > 0) {
        const v = parseNum(cols[valIdx]);
        if (!isNaN(v) && Math.abs(v) > 0) price = Number((Math.abs(v) / qty).toFixed(4));
      }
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
    if (typeof onDone === "function") onDone();
  }

  function _getIstParts(nowMs) {
    const baseMs = typeof nowMs === "number" ? nowMs : Date.now();
    const ist = new Date(baseMs + 5.5 * 3600000);
    return {
      y: ist.getUTCFullYear(),
      m: String(ist.getUTCMonth() + 1).padStart(2, "0"),
      d: String(ist.getUTCDate()).padStart(2, "0"),
      hh: String(ist.getUTCHours()).padStart(2, "0"),
      mm: String(ist.getUTCMinutes()).padStart(2, "0"),
      ss: String(ist.getUTCSeconds()).padStart(2, "0")
    };
  }

  function getIstTimestampIso(nowMs) {
    const p = _getIstParts(nowMs);
    return `${p.y}-${p.m}-${p.d}T${p.hh}:${p.mm}:${p.ss}+05:30`;
  }

  function getBackupFilename(nowMs) {
    const p = _getIstParts(nowMs);
    return `StockSignals_backup_${p.y}${p.m}${p.d}_${p.hh}${p.mm}.json`;
  }

  function _readRawStorage(key, fallback = null) {
    try {
      if (typeof localStorage === "undefined") return fallback;
      const v = localStorage.getItem(key);
      return v !== null ? v : fallback;
    } catch {
      return fallback;
    }
  }

  function _writeRawStorage(key, val) {
    try {
      if (typeof localStorage === "undefined" || val === null || val === undefined) return;
      localStorage.setItem(key, String(val));
    } catch {}
  }

  function buildBackupPayload() {
    const trades = getTrades();
    const dividends = getDividends();
    const meta = getMeta();
    const watchlist = _getStorage("stock_signals_watchlist_v1", []);
    const userState = global.UserState && typeof global.UserState.exportState === "function"
      ? global.UserState.exportState()
      : null;
    const appPrefs = {
      theme: _readRawStorage("stock_signals_theme_v1", "dark"),
      activeTab: _readRawStorage("stock_signals_active_tab_v1", "recommendations"),
      newsLastSeen: _readRawStorage("stock_signals_news_last_seen_v1", null),
      newsRead: _getStorage("stock_signals_news_read_v1", {})
    };
    const notesCount = userState && userState.notes ? Object.keys(userState.notes).length : 0;
    const alertsCount = userState && Array.isArray(userState.alerts) ? userState.alerts.length : 0;
    return {
      app: "StockSignals",
      version: 3,
      exportedAt: getIstTimestampIso(),
      trades,
      dividends,
      meta,
      watchlist: Array.isArray(watchlist) ? watchlist : [],
      userState,
      appPrefs,
      summary: {
        trades: trades.length,
        dividends: dividends.length,
        watchlist: Array.isArray(watchlist) ? watchlist.length : 0,
        notes: notesCount,
        alerts: alertsCount
      }
    };
  }

  function parseBackupJSON(jsonText) {
    let data;
    try {
      data = JSON.parse(jsonText);
    } catch {
      throw new Error("Invalid JSON file — please select a StockSignals backup file.");
    }
    if (!data || typeof data !== "object" || Array.isArray(data)) {
      throw new Error("Backup file format not recognized.");
    }
    const recognized = ["trades", "dividends", "meta", "watchlist", "userState", "appPrefs"];
    if (!recognized.some(k => Object.prototype.hasOwnProperty.call(data, k))) {
      throw new Error("This JSON file does not contain StockSignals backup data.");
    }
    const uState = data.userState && typeof data.userState === "object" ? data.userState : {};
    const summary = {
      trades: Array.isArray(data.trades) ? data.trades.length : 0,
      dividends: Array.isArray(data.dividends) ? data.dividends.length : 0,
      watchlist: Array.isArray(data.watchlist) ? data.watchlist.length : 0,
      notes: uState.notes && typeof uState.notes === "object" ? Object.keys(uState.notes).length : 0,
      alerts: Array.isArray(uState.alerts) ? uState.alerts.length : 0
    };
    return {
      data,
      summary,
      exportedAt: data.exportedAt || null,
      version: Number(data.version || 1)
    };
  }

  function exportBackupJSON() {
    const payload = buildBackupPayload();
    const filename = getBackupFilename();
    const json = JSON.stringify(payload, null, 2);
    if (typeof document !== "undefined") {
      const blob = new Blob([json], { type: "application/json" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = filename;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1500);
    }
    if (global.UserState && typeof global.UserState.markBackedUp === "function") {
      global.UserState.markBackedUp();
    }
    return { filename, payload };
  }

  function canShareBackupFile() {
    try {
      if (
        typeof navigator === "undefined"
        || !/Android|iPhone|iPad|iPod/i.test(navigator.userAgent || "")
        || typeof navigator.share !== "function"
        || typeof navigator.canShare !== "function"
        || typeof File === "undefined"
      ) {
        return false;
      }
      const probe = new File(["{}"], "StockSignals_backup.json", { type: "application/json" });
      return Boolean(navigator.canShare({ files: [probe] }));
    } catch {
      return false;
    }
  }

  async function shareBackupJSON() {
    if (!canShareBackupFile()) {
      const out = exportBackupJSON();
      return { ...out, fallbackDownloaded: true };
    }
    const payload = buildBackupPayload();
    const filename = getBackupFilename();
    const file = new File([JSON.stringify(payload, null, 2)], filename, { type: "application/json" });
    try {
      await navigator.share({
        files: [file],
        title: "StockSignals Backup",
        text: `StockSignals full backup (${filename})`
      });
      if (global.UserState && typeof global.UserState.markBackedUp === "function") {
        global.UserState.markBackedUp();
      }
      return { filename, payload, fallbackDownloaded: false };
    } catch (err) {
      if (err && err.name === "AbortError") throw err;
      const out = exportBackupJSON();
      return { ...out, fallbackDownloaded: true };
    }
  }

  function importBackupJSON(jsonText, onDone, opts = {}) {
    const mode = String((opts && opts.mode) || "REPLACE").toUpperCase() === "MERGE" ? "MERGE" : "REPLACE";
    const parsed = parseBackupJSON(jsonText);
    const data = parsed.data;

    if (mode === "MERGE") {
      if (Array.isArray(data.trades) && data.trades.length) mergeTrades(data.trades);
      if (Array.isArray(data.dividends) && data.dividends.length) mergeDividends(data.dividends);
      if (data.meta && typeof data.meta === "object") {
        const curMeta = getMeta();
        const mergedMeta = {
          ...curMeta,
          capital: (curMeta.capital && curMeta.capital !== 5000000) ? curMeta.capital : (Number(data.meta.capital) > 0 ? Number(data.meta.capital) : curMeta.capital),
          overrides: { ...(data.meta.overrides || {}), ...(curMeta.overrides || {}) },
          peaks: { ...(data.meta.peaks || {}), ...(curMeta.peaks || {}) },
          csvPrices: { ...(data.meta.csvPrices || {}), ...(curMeta.csvPrices || {}) }
        };
        saveMeta(mergedMeta);
      }
      if (Array.isArray(data.watchlist)) {
        const curWl = _getStorage("stock_signals_watchlist_v1", []);
        const union = [...new Set([...(Array.isArray(curWl) ? curWl : []), ...data.watchlist])];
        _setStorage("stock_signals_watchlist_v1", union);
      }
      if (data.userState && global.UserState && typeof global.UserState.mergeState === "function") {
        global.UserState.mergeState(data.userState);
      }
      if (data.appPrefs && typeof data.appPrefs === "object") {
        if (data.appPrefs.theme && !_readRawStorage("stock_signals_theme_v1", null)) {
          _writeRawStorage("stock_signals_theme_v1", data.appPrefs.theme);
        }
        if (data.appPrefs.newsLastSeen) {
          const curSeen = parseInt(_readRawStorage("stock_signals_news_last_seen_v1", "0"), 10) || 0;
          const incSeen = parseInt(data.appPrefs.newsLastSeen, 10) || 0;
          if (incSeen > curSeen) _writeRawStorage("stock_signals_news_last_seen_v1", String(incSeen));
        }
        if (data.appPrefs.newsRead && typeof data.appPrefs.newsRead === "object" && !Array.isArray(data.appPrefs.newsRead)) {
          const curRead = _getStorage("stock_signals_news_read_v1", {});
          const mergedRead = (curRead && typeof curRead === "object" && !Array.isArray(curRead)) ? { ...curRead } : {};
          Object.entries(data.appPrefs.newsRead).forEach(([k, v]) => {
            const ts = Number(v) || 0;
            if (k && ts > (Number(mergedRead[k]) || 0)) mergedRead[k] = ts;
          });
          _setStorage("stock_signals_news_read_v1", mergedRead);
          if (typeof global.reloadReadNewsCache === "function") global.reloadReadNewsCache();
        }
      }
    } else {
      if (Array.isArray(data.trades)) saveTrades(data.trades);
      if (Array.isArray(data.dividends)) saveDividends(data.dividends);
      if (data.meta && typeof data.meta === "object") saveMeta(data.meta);
      if (Array.isArray(data.watchlist)) _setStorage("stock_signals_watchlist_v1", data.watchlist);
      if (data.userState && global.UserState && typeof global.UserState.importState === "function") {
        global.UserState.importState(data.userState);
      }
      if (data.appPrefs && typeof data.appPrefs === "object") {
        if (data.appPrefs.theme) _writeRawStorage("stock_signals_theme_v1", data.appPrefs.theme);
        if (data.appPrefs.activeTab) _writeRawStorage("stock_signals_active_tab_v1", data.appPrefs.activeTab);
        if (data.appPrefs.newsLastSeen) _writeRawStorage("stock_signals_news_last_seen_v1", data.appPrefs.newsLastSeen);
        if (data.appPrefs.newsRead && typeof data.appPrefs.newsRead === "object" && !Array.isArray(data.appPrefs.newsRead)) {
          _setStorage("stock_signals_news_read_v1", data.appPrefs.newsRead);
          if (typeof global.reloadReadNewsCache === "function") global.reloadReadNewsCache();
        }
      }
    }

    if (global.UserState && typeof global.UserState.markBackedUp === "function") {
      global.UserState.markBackedUp();
    }
    if (typeof onDone === "function") onDone(parsed, mode);
    return parsed;
  }

  const PORTFOLIO_BADGE_ACTIVE_HTML = `<span class="held-tag held-icon-only" title="In Your Portfolio" aria-label="In Your Portfolio"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="7" width="20" height="14" rx="2" ry="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/></svg></span>`;
  const PORTFOLIO_BADGE_SOLD_HTML = `<span class="held-tag held-icon-only held-sold-off" title="Previously Held (Sold Off)" aria-label="Previously Held (Sold Off)"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="7" width="20" height="14" rx="2" ry="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/></svg></span>`;

  function getActiveHoldingsSummary() {
    const meta = getMeta();
    const fifo = computePortfolioFIFO(getTrades(), getDividends(), meta.overrides);
    return fifo.active.map(a => ({ symbol: a.symbol, qty: a.qty, avgPrice: a.avgBuy, lastDate: a.firstBuyDate }));
  }

  function getEvaluatedActiveSummary(cachedRecommendations = [], cachedPriceMap = {}, cachedSectors = {}, cachedMarketPulse = []) {
    const meta = getMeta();
    const fifo = computePortfolioFIFO(getTrades(), getDividends(), meta.overrides);
    if (!fifo.active.length) return [];
    const recMap = {};
    let regime = "NEUTRAL";
    if (Array.isArray(cachedRecommendations) && cachedRecommendations.length) {
      regime = cachedRecommendations[0].Market_Breadth_Regime || "NEUTRAL";
      cachedRecommendations.forEach(r => {
        if (!recMap[r.Symbol] || r.Score > recMap[r.Symbol].Score) recMap[r.Symbol] = r;
      });
    }
    const resolveLtp = s => {
      const r = recMap[s];
      const dbP = cachedPriceMap[s] || (r ? Number(r["Current Price"]) : null);
      if (dbP && dbP > 0) return Number(dbP);
      const csvP = meta.csvPrices && meta.csvPrices[s] ? Number(meta.csvPrices[s].price) : null;
      return (csvP && csvP > 0) ? csvP : null;
    };
    const resolvedMap = {};
    let totalInvested = 0;
    fifo.active.forEach(pos => {
      totalInvested += pos.invested;
      resolvedMap[pos.symbol] = resolveLtp(pos.symbol);
    });
    const alloc = computeCapitalAllocation(meta.capital, totalInvested, regime);
    const ctx = _buildPortfolioContext(fifo.active, s => resolvedMap[s], meta.capital, cachedSectors);
    return fifo.active.map(pos => evaluateActivePosition(pos, resolvedMap[pos.symbol], recMap[pos.symbol], alloc, meta, cachedMarketPulse, ctx));
  }

  function getClosedHoldingsSummary() {
    const meta = getMeta();
    const fifo = computePortfolioFIFO(getTrades(), getDividends(), meta.overrides);
    return fifo.closed.map(c => ({ symbol: c.symbol, qtySold: c.qtySold, avgBuy: c.avgBuy, avgExit: c.avgExit, exitDate: c.exitDate }));
  }

  function getPortfolioSymbolStatus() {
    const meta = getMeta();
    const fifo = computePortfolioFIFO(getTrades(), getDividends(), meta.overrides);
    const active = new Set();
    fifo.active.forEach(a => {
      const sym = cleanSymbol(a.symbol);
      if (sym) active.add(sym);
    });
    const soldOff = new Set();
    fifo.closed.forEach(c => {
      const sym = cleanSymbol(c.symbol);
      if (sym && !active.has(sym)) soldOff.add(sym);
    });
    return { active, soldOff };
  }

  function getPortfolioBadgeHtml(symbol, statusOverride) {
    const sym = cleanSymbol(symbol);
    if (!sym) return "";
    const status = statusOverride || getPortfolioSymbolStatus();
    if (status.active && status.active.has(sym)) return PORTFOLIO_BADGE_ACTIVE_HTML;
    if (status.soldOff && status.soldOff.has(sym)) return PORTFOLIO_BADGE_SOLD_HTML;
    return "";
  }

  function getSymbolSnapshot(symbol, cachedRecommendations = [], cachedPriceMap = {}, cachedSectors = {}) {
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
    const portfolioCtx = _buildPortfolioContext(fifo.active, s => resolveLtp(s).price, meta.capital, cachedSectors);

    const activePos = fifo.active.find(a => a.symbol === sym) || null;
    const ltpInfo = resolveLtp(sym);
    const active = activePos ? evaluateActivePosition(activePos, ltpInfo.price, recMap[sym], alloc, meta, [], portfolioCtx) : null;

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
    parseNormalizedMatrix,
    parseWorkbookArrayBuffer,
    parseBrokerFile,
    findHeaderRowIndex,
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
    fmtCompactRs,
    fmtSignedCompactRs,
    computeXIRR,
    computeBenchmarkComparison,
    computeCapitalAllocation,
    evaluateActivePosition,
    PORTFOLIO_BADGE_ACTIVE_HTML,
    PORTFOLIO_BADGE_SOLD_HTML,
    getActiveHoldingsSummary,
    getEvaluatedActiveSummary,
    getClosedHoldingsSummary,
    getPortfolioSymbolStatus,
    getPortfolioBadgeHtml,
    getSymbolSnapshot,
    renderPortfolioView,
    openCsvMapper,
    applyCsvMapper,
    openEditModal,
    saveEditModal,
    getBackupFilename,
    buildBackupPayload,
    parseBackupJSON,
    canShareBackupFile,
    shareBackupJSON,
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
    setSortBy: s => { pState.sortBy = s || "NEWEST"; },
    setSearch: q => { pState.search = q; },
    setViewMode: v => { pState.viewMode = v || "AUTO"; },
    getTabulator: () => portfolioTableInstance
  };

  global.PortfolioEngine = PortfolioEngine;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = PortfolioEngine;
  }
})(typeof window !== "undefined" ? window : globalThis);
