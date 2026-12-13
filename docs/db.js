// db.js — Shared Single SQLite DB Loader with IndexedDB Cache & Dynamic Branch Support

(function (global) {
  const IDB_NAME = "stock_signals_db_cache_v1";
  const IDB_STORE = "blobs";

  let loadPromise = null;
  let cachedDb = null;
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

  async function fetchDbBuffer() {
    const urlBranch = new URLSearchParams(global.location.search).get("branch");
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
        const SQL = await initSqlJs({
          locateFile: file =>
            `https://cdnjs.cloudflare.com/ajax/libs/sql.js/1.8.0/${file}`,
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

  global.StockDB = {
    load,
    queryObjects,
    getPriceMap,
    getLastUpdated,
    getSourceLabel: () => resolvedSourceLabel,
  };
})(window);
