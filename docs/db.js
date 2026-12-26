// db.js — JSON-First Loader with IndexedDB Cache, Lazy Signals & SQLite Fallback

(function (global) {
  const IDB_NAME = "stock_signals_db_cache_v1";
  const IDB_STORE = "blobs";
  const SQL_JS_CDN = "https://cdnjs.cloudflare.com/ajax/libs/sql.js/1.8.0/";

  let loadPromise = null;
  let cachedDb = null;
  let corePromise = null;
  let cachedCore = null;
  let signalsPromise = null;
  let cachedSignals = null;
  let newsPromise = null;
  let cachedNews = null;
  let cachedLastUpdated = null;
  let cachedLastUpdatedAt = null;
  let resolvedSourceLabel = "";

  function openIDB() {
    return new Promise((resolve, reject) => {
      if (!global.indexedDB) return reject(new Error("IndexedDB unavailable"));
      const req = global.indexedDB.open(IDB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(IDB_STORE)) {
          db.createObjectStore(IDB_STORE);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }

  async function idbGet(key) {
    try {
      const idb = await openIDB();
      return await new Promise((resolve, reject) => {
        const tx = idb.transaction(IDB_STORE, "readonly");
        const req = tx.objectStore(IDB_STORE).get(key);
        req.onsuccess = () => resolve(req.result || null);
        req.onerror = () => reject(req.error);
      });
    } catch {
      return null;
    }
  }

  async function idbSet(key, val) {
    try {
      const idb = await openIDB();
      await new Promise((resolve, reject) => {
        const tx = idb.transaction(IDB_STORE, "readwrite");
        const req = tx.objectStore(IDB_STORE).put(val, key);
        req.onsuccess = () => resolve();
        req.onerror = () => reject(req.error);
      });
    } catch {
      // Ignore cache write errors (e.g., private browsing quota)
    }
  }

  function unpackTable(tbl) {
    if (!tbl || !Array.isArray(tbl.cols) || !Array.isArray(tbl.rows)) return [];
    const cols = tbl.cols;
    return tbl.rows.map(r => {
      const obj = {};
      for (let i = 0; i < cols.length; i++) {
        obj[cols[i]] = r[i];
      }
      return obj;
    });
  }

  function sanitizeBranchParam(raw) {
    const val = String(raw || "").trim();
    if (!val || val.length > 120) return "";
    if (!/^[A-Za-z0-9._\/-]+$/.test(val)) return "";
    if (val.includes("..") || val.startsWith("/") || val.endsWith("/")) return "";
    return val;
  }

  async function fetchJsonWithFallback(relPath) {
    const urlBranch = sanitizeBranchParam(new URLSearchParams(global.location.search).get("branch"));
    if (urlBranch) {
      const safeBranch = encodeURIComponent(urlBranch).replace(/%2F/g, "/");
      const url = `https://raw.githubusercontent.com/Deepak-Chaturvedi/Stock-Signals/${safeBranch}/docs/${relPath}`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`Failed to fetch ${relPath} from branch ${urlBranch}`);
      resolvedSourceLabel = `branch: ${urlBranch}`;
      return await res.json();
    }

    const localUrl = `./${relPath}`;
    const cacheKey = `json:${relPath}`;
    const cached = await idbGet(cacheKey);

    try {
      const res = await fetch(localUrl, { cache: "no-cache" });
      if (res.ok) {
        const data = await res.json();
        await idbSet(cacheKey, { data, savedAt: Date.now() });
        resolvedSourceLabel = "";
        return data;
      }
    } catch (err) {
      if (cached && cached.data) {
        resolvedSourceLabel = "offline cache";
        return cached.data;
      }
      throw err;
    }

    if (cached && cached.data) {
      resolvedSourceLabel = "offline cache";
      return cached.data;
    }
    throw new Error(`Could not load ${relPath}`);
  }

  function ensureSqlJsLoaded() {
    if (typeof global.initSqlJs === "function") return Promise.resolve();
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = `${SQL_JS_CDN}sql-wasm.js`;
      s.onload = () => resolve();
      s.onerror = () => reject(new Error("Failed to load sql-wasm.js"));
      document.head.appendChild(s);
    });
  }

  async function fetchDbBuffer() {
    const urlBranch = sanitizeBranchParam(new URLSearchParams(global.location.search).get("branch"));
    const isLocal =
      global.location.hostname === "localhost" ||
      global.location.hostname === "127.0.0.1";

    if (urlBranch) {
      const safeBranch = encodeURIComponent(urlBranch).replace(/%2F/g, "/");
      const url = `https://raw.githubusercontent.com/Deepak-Chaturvedi/Stock-Signals/${safeBranch}/data/stocks.db`;
      const res = await fetch(url);
      if (!res.ok) throw new Error(`Failed to fetch DB from branch ${urlBranch}`);
      resolvedSourceLabel = `branch: ${urlBranch}`;
      return await res.arrayBuffer();
    }

    if (isLocal) {
      try {
        const res = await fetch("../data/stocks.db", { cache: "no-store" });
        if (res.ok) {
          resolvedSourceLabel = "local DB";
          return await res.arrayBuffer();
        }
      } catch (e) {
        console.warn("Local DB fetch failed, falling back to main:", e);
      }
    }

    const prodUrl =
      "https://raw.githubusercontent.com/Deepak-Chaturvedi/Stock-Signals/main/data/stocks.db";
    const cacheKey = prodUrl;
    const cached = await idbGet(cacheKey);

    try {
      const headers = {};
      if (cached && cached.etag) headers["If-None-Match"] = cached.etag;
      const res = await fetch(prodUrl, { headers });
      if (res.status === 304 && cached && cached.buffer) {
        resolvedSourceLabel = "cached";
        return cached.buffer;
      }
      if (res.ok) {
        const buf = await res.arrayBuffer();
        const etag = res.headers.get("ETag") || res.headers.get("Last-Modified") || "";
        await idbSet(cacheKey, { buffer: buf, etag, savedAt: Date.now() });
        resolvedSourceLabel = "";
        return buf;
      }
    } catch (err) {
      if (cached && cached.buffer) {
        resolvedSourceLabel = "offline cache";
        return cached.buffer;
      }
      throw err;
    }

    if (cached && cached.buffer) {
      resolvedSourceLabel = "offline cache";
      return cached.buffer;
    }
    throw new Error("Could not load stocks.db");
  }

  async function load() {
    if (cachedDb) return cachedDb;
    if (!loadPromise) {
      loadPromise = (async () => {
        await ensureSqlJsLoaded();
        const SQL = await global.initSqlJs({
          locateFile: file => `${SQL_JS_CDN}${file}`,
        });
        const buf = await fetchDbBuffer();
        cachedDb = new SQL.Database(new Uint8Array(buf));
        return cachedDb;
      })();
    }
    return loadPromise;
  }

  function queryObjects(db, sql) {
    try {
      const res = db.exec(sql);
      if (!res.length || !res[0].values.length) return [];
      const cols = res[0].columns;
      return res[0].values.map(r => {
        const obj = {};
        cols.forEach((c, i) => {
          obj[c] = r[i];
        });
        return obj;
      });
    } catch (err) {
      console.warn("SQL query skipped:", err);
      return [];
    }
  }

  function getPriceMap(db) {
    const map = {};
    try {
      const res = db.exec("SELECT UPPER(SYMBOL) AS Symbol, Close FROM STOCK_PRICES;");
      if (res.length && res[0].values.length) {
        res[0].values.forEach(([sym, close]) => {
          if (close !== null && !isNaN(Number(close))) {
            map[sym] = Number(close);
          }
        });
      }
    } catch (err) {
      console.warn("Could not load STOCK_PRICES:", err);
    }
    return map;
  }

  function getLastUpdated(db) {
    try {
      let res = db.exec("SELECT MAX(DATE(Date)) FROM STOCK_PRICES;");
      let val = res?.[0]?.values?.[0]?.[0];
      if (!val) {
        res = db.exec("SELECT MAX(DATE(Signal_Date)) FROM SIGNAL_RECOMMENDATIONS;");
        val = res?.[0]?.values?.[0]?.[0];
      }
      return val || null;
    } catch {
      return null;
    }
  }

  function loadBenchmarkSeriesFromDb(db) {
    try {
      const res = db.exec(
        "SELECT DATE(Date) AS dt, Index_Name, Close FROM MARKET_INDEX_HISTORY " +
        "WHERE Index_Name IN ('Nifty 50', 'Nifty 500') AND Close IS NOT NULL ORDER BY dt ASC;"
      );
      if (!res.length || !res[0].values.length) return null;
      const byDate = {};
      for (const [dt, name, close] of res[0].values) {
        if (!dt || close === null || isNaN(Number(close))) continue;
        if (!byDate[dt]) byDate[dt] = {};
        byDate[dt][name] = Math.round(Number(close) * 10) / 10;
      }
      const dates = Object.keys(byDate).sort();
      const n50 = [];
      const n500 = [];
      let last50 = null;
      let last500 = null;
      for (const d of dates) {
        if (byDate[d]["Nifty 50"] !== undefined) last50 = byDate[d]["Nifty 50"];
        if (byDate[d]["Nifty 500"] !== undefined) last500 = byDate[d]["Nifty 500"];
        n50.push(last50);
        n500.push(last500);
      }
      return { dates, "Nifty 50": n50, "Nifty 500": n500 };
    } catch {
      return null;
    }
  }

  function loadSectorsMapFromDb(db) {
    try {
      const info = db.exec("PRAGMA table_info(STOCK_DETAILS);");
      const cols = new Set((info?.[0]?.values || []).map(r => r[1]));
      if (!cols.has("SECTOR")) return {};
      const piExpr = cols.has("PULSE_INDEX") ? "PULSE_INDEX" : "NULL";
      const res = db.exec(
        `SELECT UPPER(TRIM(SYMBOL)) AS sym, MAX(SECTOR) AS sec, MAX(${piExpr}) AS pi ` +
        `FROM STOCK_DETAILS WHERE SECTOR IS NOT NULL AND SECTOR != '' GROUP BY UPPER(TRIM(SYMBOL));`
      );
      const map = {};
      if (res.length && res[0].values.length) {
        res[0].values.forEach(([sym, sec, pi]) => {
          if (sym) map[sym] = [sec || "", pi || ""];
        });
      }
      return map;
    } catch {
      return {};
    }
  }

  function loadFundamentalsMapFromDb(db) {
    try {
      const info = db.exec("PRAGMA table_info(STOCK_DETAILS);");
      const cols = new Set((info && info[0] && info[0].values ? info[0].values : []).map(r => r[1]));
      if (!cols.has("MCap") && !cols.has("Capitalization") && !cols.has("PE") && !cols.has("PB") && !cols.has("debtToEquity")) return {};
      const capExpr = cols.has("Capitalization") ? "Capitalization" : "NULL";
      const mcapExpr = cols.has("MCap") ? "MCap" : "NULL";
      const peExpr = cols.has("PE") ? "PE" : "NULL";
      const pbExpr = cols.has("PB") ? "PB" : "NULL";
      const deExpr = cols.has("debtToEquity") ? "debtToEquity" : "NULL";
      const res = db.exec(`
        SELECT sym, cap, mcap, pe, pb, de FROM (
          SELECT UPPER(TRIM(SYMBOL)) AS sym,
                 ${capExpr} AS cap,
                 ${mcapExpr} AS mcap,
                 ${peExpr} AS pe,
                 ${pbExpr} AS pb,
                 ${deExpr} AS de,
                 ROW_NUMBER() OVER (
                   PARTITION BY UPPER(TRIM(SYMBOL))
                   ORDER BY CASE WHEN ${mcapExpr} IS NOT NULL THEN 0 ELSE 1 END ASC,
                            UPDATE_DATE DESC,
                            CASE UPPER(TRIM(EXCHANGE)) WHEN 'BOTH' THEN 0 WHEN 'NSE' THEN 1 ELSE 2 END ASC
                 ) AS rn
          FROM STOCK_DETAILS
          WHERE SYMBOL IS NOT NULL AND TRIM(SYMBOL) != ''
        )
        WHERE rn = 1 AND (cap IS NOT NULL OR mcap IS NOT NULL OR pe IS NOT NULL OR pb IS NOT NULL OR de IS NOT NULL);
      `);
      const map = {};
      if (res && res[0] && res[0].values) {
        res[0].values.forEach(([sym, cap, mcap, pe, pb, de]) => {
          if (!sym) return;
          const capS = cap ? String(cap).trim() : "";
          const mcapV = (mcap != null && Number.isFinite(Number(mcap)) && Number(mcap) > 0) ? Math.round(Number(mcap) * 10) / 10 : null;
          const peV = (pe != null && Number.isFinite(Number(pe)) && Number(pe) > 0) ? Math.round(Number(pe)) : null;
          const pbV = (pb != null && Number.isFinite(Number(pb)) && Number(pb) > 0) ? Math.round(Number(pb) * 10) / 10 : null;
          const debtPctV = (de != null && Number.isFinite(Number(de)) && Number(de) >= 0) ? Math.round(Number(de) * 100) : null;
          if (capS || mcapV !== null || peV !== null || pbV !== null || debtPctV !== null) {
            map[String(sym)] = [capS, mcapV, peV, pbV, debtPctV];
          }
        });
      }
      return map;
    } catch {
      return {};
    }
  }

  function loadGuardrailsMapFromDb(db) {
    try {
      const info = db.exec("PRAGMA table_info(STOCK_DETAILS);");
      const cols = new Set((info && info[0] && info[0].values ? info[0].values : []).map(r => r[1]));
      if (!cols.has("SURVEILLANCE") && !cols.has("PRICE_BAND")) return {};
      const survExpr = cols.has("SURVEILLANCE") ? "SURVEILLANCE" : "NULL";
      const bandExpr = cols.has("PRICE_BAND") ? "PRICE_BAND" : "NULL";
      const res = db.exec(`
        SELECT sym, surv, band FROM (
          SELECT UPPER(TRIM(SYMBOL)) AS sym,
                 ${survExpr} AS surv,
                 ${bandExpr} AS band,
                 ROW_NUMBER() OVER (
                   PARTITION BY UPPER(TRIM(SYMBOL))
                   ORDER BY UPDATE_DATE DESC
                 ) AS rn
          FROM STOCK_DETAILS
          WHERE SYMBOL IS NOT NULL AND TRIM(SYMBOL) != ''
        )
        WHERE rn = 1 AND ((surv IS NOT NULL AND TRIM(surv) != '') OR (band IS NOT NULL AND CAST(band AS INTEGER) <= 5));
      `);
      const map = {};
      if (res && res[0] && res[0].values) {
        res[0].values.forEach(([sym, surv, band]) => {
          if (!sym) return;
          const s = surv && String(surv).trim() ? String(surv).trim() : null;
          const b = band != null && Number.isFinite(Number(band)) ? Math.round(Number(band)) : null;
          if (s || (b !== null && b <= 5)) map[String(sym)] = [s, b];
        });
      }
      return map;
    } catch {
      return {};
    }
  }

  function formatLastUpdated(val) {
    if (!val) return "";
    const raw = String(val);
    if (raw.includes("T")) {
      const d = new Date(raw);
      if (isNaN(d.getTime())) return raw;
      const datePart = d.toLocaleDateString("en-IN", {
        day: "numeric",
        month: "short",
        timeZone: "Asia/Kolkata",
      });
      const timePart = d.toLocaleTimeString("en-IN", {
        hour: "numeric",
        minute: "2-digit",
        hour12: true,
        timeZone: "Asia/Kolkata",
      }).toUpperCase();
      return `${datePart}, ${timePart}`;
    }
    const d = new Date(raw);
    if (isNaN(d.getTime())) return raw;
    return d.toLocaleDateString("en-IN", {
      day: "numeric",
      month: "short",
    });
  }

  async function loadCore() {
    if (cachedCore) return cachedCore;
    if (!corePromise) {
      corePromise = (async () => {
        try {
          const json = await fetchJsonWithFallback("data/web_core.json");
          cachedLastUpdated = json.lastUpdated || null;
          cachedLastUpdatedAt = json.lastUpdatedAt || null;
          cachedCore = {
            lastUpdated: cachedLastUpdated,
            lastUpdatedAt: cachedLastUpdatedAt,
            prices: json.prices || {},
            kiteTokens: json.kiteTokens || {},
            sectors: json.sectors || {},
            fundamentals: json.fundamentals || {},
            guardrails: json.guardrails || {},
            technicals: json.technicals || {},
            recommendations: unpackTable(json.recommendations),
            perfSummary: unpackTable(json.perfSummary),
            modelAudit: unpackTable(json.modelAudit),
            marketPulse: unpackTable(json.marketPulse),
            benchmarkSeries: json.benchmarkSeries || null,
          };
          return cachedCore;
        } catch (err) {
          console.warn("web_core.json unavailable, falling back to stocks.db:", err);
          const db = await load();
          const kiteTokens = {};
          queryObjects(db, "SELECT UPPER(Symbol) AS Symbol, Instrument_Token FROM KITE_TOKENS;").forEach(r => {
            if (r.Symbol && r.Instrument_Token) kiteTokens[r.Symbol] = r.Instrument_Token;
          });
          cachedLastUpdated = getLastUpdated(db);
          cachedLastUpdatedAt = cachedLastUpdated ? `${String(cachedLastUpdated).slice(0, 10)}T15:30:00+05:30` : null;
          cachedCore = {
            lastUpdated: cachedLastUpdated,
            lastUpdatedAt: cachedLastUpdatedAt,
            prices: getPriceMap(db),
            kiteTokens,
            sectors: loadSectorsMapFromDb(db),
            fundamentals: loadFundamentalsMapFromDb(db),
            guardrails: loadGuardrailsMapFromDb(db),
            technicals: {},
            recommendations: queryObjects(db, global.QUERY_RECOMMENDATIONS),
            perfSummary: queryObjects(db, global.QUERY_SIGNAL_PERFORMANCE_SUMMARY),
            modelAudit: queryObjects(db, global.QUERY_MODEL_PERFORMANCE_LOG),
            marketPulse: global.QUERY_MARKET_PULSE ? queryObjects(db, global.QUERY_MARKET_PULSE) : [],
            benchmarkSeries: loadBenchmarkSeriesFromDb(db),
          };
          return cachedCore;
        }
      })();
    }
    return corePromise;
  }

  async function loadSignals() {
    if (cachedSignals) return cachedSignals;
    if (!signalsPromise) {
      signalsPromise = (async () => {
        try {
          const json = await fetchJsonWithFallback("data/web_signals.json");
          if (json.lastUpdated && !cachedLastUpdated) {
            cachedLastUpdated = json.lastUpdated;
          }
          if (json.lastUpdatedAt && !cachedLastUpdatedAt) {
            cachedLastUpdatedAt = json.lastUpdatedAt;
          }
          cachedSignals = unpackTable(json.signals);
          return cachedSignals;
        } catch (err) {
          console.warn("web_signals.json unavailable, falling back to stocks.db:", err);
          const db = await load();
          const baseSql = global.QUERY_SIGNAL_ACCUMULATION || "";
          const sql2025 = baseSql.includes("ORDER BY DATE(A.Signal_date) DESC")
            ? baseSql.replace(
                "ORDER BY DATE(A.Signal_date) DESC",
                "WHERE DATE(A.Signal_date) >= '2025-01-01'\n  ORDER BY DATE(A.Signal_date) DESC"
              )
            : baseSql;
          cachedSignals = queryObjects(db, sql2025);
          return cachedSignals;
        }
      })();
    }
    return signalsPromise;
  }

  async function loadNews(forceRefresh = false) {
    if (forceRefresh) {
      cachedNews = null;
      newsPromise = null;
    }
    if (cachedNews) return cachedNews;
    if (!newsPromise) {
      newsPromise = (async () => {
        try {
          const json = await fetchJsonWithFallback("data/web_news.json");
          cachedNews = json && typeof json === "object"
            ? {
                updatedAt: json.updatedAt || null,
                total: Number(json.total) || (Array.isArray(json.items) ? json.items.length : 0),
                trending: Array.isArray(json.trending) ? json.trending : [],
                items: Array.isArray(json.items) ? json.items : [],
              }
            : { updatedAt: null, total: 0, trending: [], items: [] };
          return cachedNews;
        } catch (err) {
          console.warn("web_news.json unavailable:", err);
          newsPromise = null;
          throw err;
        }
      })();
    }
    return newsPromise;
  }

  function reloadNews() {
    return loadNews(true);
  }

  function reloadAll() {
    cachedCore = null;
    corePromise = null;
    cachedSignals = null;
    signalsPromise = null;
    cachedNews = null;
    newsPromise = null;
    return loadCore();
  }

  global.StockDB = {
    load,
    loadCore,
    loadSignals,
    loadNews,
    reloadNews,
    reloadAll,
    queryObjects,
    getPriceMap,
    getLastUpdated,
    getLastUpdatedValue: () => cachedLastUpdated,
    getLastUpdatedAtValue: () => cachedLastUpdatedAt,
    formatLastUpdated,
    getSourceLabel: () => resolvedSourceLabel,
  };
})(window);
