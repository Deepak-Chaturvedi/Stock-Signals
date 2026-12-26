// news.js — Zerodha-Pulse-Style Market News & NSE Corporate Filings View

(function (global) {
  const WATCHLIST_KEY = "stock_signals_watchlist_v1";
  const NEWS_LAST_SEEN_KEY = "stock_signals_news_last_seen_v1";
  const NEWS_READ_KEY = "stock_signals_news_read_v1";
  const NEWS_READ_MAX_AGE_MS = 95 * 86400000;
  const NEWS_READ_MAX_ITEMS = 3500;
  const PAGE_SIZE = 50;
  let sessionPrevSeenMs = null;
  let readNewsCache = null;

  const UI_ICONS = {
    picks: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>`,
    signals: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>`,
    portfolio: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="7" width="20" height="14" rx="2" ry="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/></svg>`,
    filings: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="3" y1="22" x2="21" y2="22"/><line x1="6" y1="18" x2="6" y2="11"/><line x1="10" y1="18" x2="10" y2="11"/><line x1="14" y1="18" x2="14" y2="11"/><line x1="18" y1="18" x2="18" y2="11"/><polygon points="12 2 20 7 4 7"/></svg>`,
    flame: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"/></svg>`,
    results: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>`,
    order: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="8" r="6"/><path d="M15.477 12.89 17 22l-5-3-5 3 1.523-9.11"/></svg>`,
    dividend: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M14.5 9.5c-.5-1-1.5-1.5-2.5-1.5-1.5 0-2.5.8-2.5 2s1 1.7 2.5 2 2.5.8 2.5 2-1 2-2.5 2c-1.1 0-2.1-.5-2.6-1.5"/><path d="M12 6.5v11"/></svg>`,
    deal: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 22V4a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v18Z"/><path d="M6 12H4a2 2 0 0 0-2 2v6a2 2 0 0 0 2 2h2"/><path d="M18 9h2a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2h-2"/><path d="M10 6h4"/><path d="M10 10h4"/><path d="M10 14h4"/><path d="M10 18h4"/></svg>`,
    risk: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`,
    smartMoney: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>`,
    news: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 22h16a2 2 0 0 0 2-2V4a2 2 0 0 0-2-2H8a2 2 0 0 0-2 2v16a2 2 0 0 1-2 2Zm0 0a2 2 0 0 1-2-2v-9c0-1.1.9-2 2-2h2"/><path d="M18 14h-8"/><path d="M15 18h-5"/><path d="M10 6h8v4h-8V6Z"/></svg>`,
    watch: `<svg class="ui-icon watch-badge-icon" viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"/></svg>`,
    check: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>`,
    checkAll: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 6 7 17l-5-5"/><path d="m22 10-7.5 7.5L13 16"/></svg>`,
    eye: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>`,
    eyeOff: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9.88 9.88a3 3 0 1 0 4.24 4.24"/><path d="M10.73 5.08A10.43 10.43 0 0 1 12 5c7 0 10 7 10 7a13.16 13.16 0 0 1-1.67 2.68"/><path d="M6.61 6.61A13.526 13.526 0 0 0 2 12s3 7 10 7a9.74 9.74 0 0 0 5.39-1.61"/><line x1="2" y1="2" x2="22" y2="22"/></svg>`,
    tonePos: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/></svg>`,
    toneNeg: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="23 18 13.5 8.5 8.5 13.5 1 6"/><polyline points="17 18 23 18 23 12"/></svg>`,
  };

  const CATALYST_META = {
    SMART_MONEY: { label: "Smart Money", icon: UI_ICONS.smartMoney, cls: "cat-smart" },
    RESULTS: { label: "Results", icon: UI_ICONS.results, cls: "cat-results" },
    ORDER: { label: "Order Win", icon: UI_ICONS.order, cls: "cat-order" },
    DIVIDEND: { label: "Div/Split", icon: UI_ICONS.dividend, cls: "cat-dividend" },
    DEAL: { label: "Deal/Stake", icon: UI_ICONS.deal, cls: "cat-deal" },
    RISK: { label: "Risk", icon: UI_ICONS.risk, cls: "cat-risk" },
  };

  function renderCatalystBadgesHtml(cats, side) {
    return (Array.isArray(cats) ? cats : [])
      .filter(c => CATALYST_META[c])
      .map(c => {
        const m = CATALYST_META[c];
        if (c === "SMART_MONEY") {
          const s = String(side || "").toUpperCase();
          if (s === "BUY") {
            return `<span class="news-cat-badge cat-smart-buy">${m.icon} Smart Money · BUY</span>`;
          }
          if (s === "SELL") {
            return `<span class="news-cat-badge cat-smart-sell">${m.icon} Smart Money · SELL</span>`;
          }
        }
        return `<span class="news-cat-badge ${m.cls}">${m.icon} ${escapeHtml(m.label)}</span>`;
      })
      .join("");
  }

  let newsLoaded = false;
  let newsLoading = false;
  let newsPayload = { updatedAt: null, total: 0, trending: [], upcomingResults: {}, items: [] };
  let symbolNewsIndex = {};
  let sectorPulseStatus = {};
  let coreCtx = {
    recSymbols: new Set(),
    recMeta: {},
    signalSymbols: new Set(),
    signalsLoaded: false,
    companyNames: {},
    sectors: {},
  };
  let controlsBound = false;

  const NEWS_INDEX_WINDOW_MS = 7 * 24 * 3600 * 1000;
  const CAT_PRIORITY = {
    RISK: 6,
    SMART_MONEY: 5,
    RESULTS: 4,
    ORDER: 3,
    DIVIDEND: 2,
    DEAL: 1,
  };
  const CAT_SHORT_LABEL = {
    RISK: "Risk",
    SMART_MONEY: "Smart $",
    RESULTS: "Results",
    ORDER: "Order",
    DIVIDEND: "Div/Split",
    DEAL: "Deal",
  };

  const newsState = {
    scopes: new Set(),    // Empty = ALL; multi-select: RECOMMENDED | SIGNALS | PORTFOLIO | WATCHLIST | SMART_MONEY | FILINGS | CATALYSTS | TRENDING
    sector: "ALL",        // ALL | <sector name>
    rangeDays: "7",       // 1 | 7 | 30 | ALL
    catalysts: new Set(), // Empty = ALL; multi-select: RESULTS | ORDER | DIVIDEND | DEAL | RISK
    showRead: false,      // Hide read stories by default; user can toggle Show Read anytime
    visibleCount: PAGE_SIZE,
  };

  function getStoryId(it) {
    return String((it && (it.id || it.u)) || "").trim();
  }

  function loadReadNewsMap(forceReload = false) {
    if (readNewsCache && !forceReload) return readNewsCache;
    let map = {};
    try {
      if (typeof localStorage !== "undefined") {
        const raw = localStorage.getItem(NEWS_READ_KEY);
        const parsed = raw ? JSON.parse(raw) : {};
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          const cutoff = Date.now() - NEWS_READ_MAX_AGE_MS;
          const entries = Object.entries(parsed)
            .filter(([k, v]) => k && Number(v) > cutoff)
            .sort((a, b) => Number(b[1]) - Number(a[1]))
            .slice(0, NEWS_READ_MAX_ITEMS);
          entries.forEach(([k, v]) => { map[k] = Number(v); });
        }
      }
    } catch {
      map = {};
    }
    readNewsCache = map;
    return readNewsCache;
  }

  function saveReadNewsMap(map) {
    const cutoff = Date.now() - NEWS_READ_MAX_AGE_MS;
    const pruned = {};
    Object.entries(map || {})
      .filter(([k, v]) => k && Number(v) > cutoff)
      .sort((a, b) => Number(b[1]) - Number(a[1]))
      .slice(0, NEWS_READ_MAX_ITEMS)
      .forEach(([k, v]) => { pruned[k] = Number(v); });
    readNewsCache = pruned;
    try {
      if (typeof localStorage !== "undefined") {
        localStorage.setItem(NEWS_READ_KEY, JSON.stringify(pruned));
      }
    } catch (err) {
      console.warn("Could not save read news state:", err);
    }
    if (global.UserState && typeof global.UserState.markModified === "function") {
      global.UserState.markModified();
    }
  }

  function isStoryRead(id) {
    if (!id) return false;
    const map = loadReadNewsMap();
    return Boolean(map[id]);
  }

  function markNewsRead(id, rerender = true) {
    const key = String(id || "").trim();
    if (!key) return;
    const map = loadReadNewsMap();
    if (!map[key]) {
      map[key] = Date.now();
      saveReadNewsMap(map);
      updateNewsNavUnreadDot(Boolean(typeof document !== "undefined" && document.getElementById("newsView")?.style.display !== "none"));
      if (rerender) renderNewsView();
    }
  }

  function toggleNewsRead(id, evt) {
    if (evt) {
      evt.stopPropagation();
      evt.preventDefault();
    }
    const key = String(id || "").trim();
    if (!key) return;
    const map = loadReadNewsMap();
    if (map[key]) {
      delete map[key];
    } else {
      map[key] = Date.now();
    }
    saveReadNewsMap(map);
    updateNewsNavUnreadDot(Boolean(typeof document !== "undefined" && document.getElementById("newsView")?.style.display !== "none"));
    renderNewsView();
  }

  function toggleShowReadNews() {
    newsState.showRead = !newsState.showRead;
    newsState.visibleCount = PAGE_SIZE;
    renderNewsView();
  }

  function markAllNewsRead() {
    const { unreadItems } = computeFilteredNews();
    if (!unreadItems.length) return;
    const map = loadReadNewsMap();
    const now = Date.now();
    unreadItems.forEach(it => {
      const sid = getStoryId(it);
      if (sid) map[sid] = now;
    });
    saveReadNewsMap(map);
    updateNewsNavUnreadDot(true);
    renderNewsView();
  }

  function syncScopeButtons() {
    const grp = document.getElementById("newsScopeSelector");
    if (!grp) return;
    grp.querySelectorAll("button").forEach(b => {
      const val = b.getAttribute("data-nscope");
      const active = val === "ALL" ? newsState.scopes.size === 0 : newsState.scopes.has(val);
      b.classList.toggle("active", active);
    });
  }

  function syncCatalystSubbar() {
    const subbar = document.getElementById("newsCatalystSubbar");
    if (!subbar) return;
    const isCat = newsState.scopes.has("CATALYSTS");
    subbar.style.display = isCat ? "flex" : "none";
    if (!isCat) {
      newsState.catalysts.clear();
    }
    subbar.querySelectorAll("button").forEach(b => {
      const val = b.getAttribute("data-ncat");
      const active = val === "ALL" ? newsState.catalysts.size === 0 : newsState.catalysts.has(val);
      b.classList.toggle("active", active);
    });
  }

  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeUrl(url) {
    const s = String(url || "").trim();
    if (/^https?:\/\//i.test(s)) return s;
    return "#";
  }

  function getPortfolioSymbolStatus() {
    try {
      if (global.PortfolioEngine && typeof global.PortfolioEngine.getPortfolioSymbolStatus === "function") {
        return global.PortfolioEngine.getPortfolioSymbolStatus();
      }
    } catch (err) {
      console.warn("Could not read portfolio symbol status for news badges:", err);
    }
    return { active: getPortfolioSymbolSet(), soldOff: new Set() };
  }

  function getPortfolioSymbolSet() {
    const set = new Set();
    try {
      if (global.PortfolioEngine && typeof global.PortfolioEngine.getActiveHoldingsSummary === "function") {
        const list = global.PortfolioEngine.getActiveHoldingsSummary() || [];
        list.forEach(item => {
          const sym = String(item.symbol || item.Symbol || "").trim().toUpperCase();
          if (sym) set.add(sym);
        });
      }
    } catch (err) {
      console.warn("Could not read portfolio symbols for news filter:", err);
    }
    return set;
  }

  function getWatchlistSymbolSet() {
    try {
      const raw = localStorage.getItem(WATCHLIST_KEY);
      const arr = raw ? JSON.parse(raw) : [];
      return new Set(arr.map(s => String(s || "").trim().toUpperCase()).filter(Boolean));
    } catch {
      return new Set();
    }
  }

  function formatRelativeTime(isoStr) {
    if (!isoStr) return "";
    const dt = new Date(isoStr);
    if (isNaN(dt.getTime())) return "";
    const diffMs = Date.now() - dt.getTime();
    const diffMin = Math.floor(diffMs / 60000);
    if (diffMin < 1) return "Just now";
    if (diffMin < 60) return `${diffMin}m ago`;
    const diffHr = Math.floor(diffMin / 60);
    if (diffHr < 24) return `${diffHr}h ago`;
    const diffDay = Math.floor(diffHr / 24);
    if (diffDay < 7) return `${diffDay}d ago`;
    return dt.toLocaleDateString("en-IN", { day: "numeric", month: "short", timeZone: "Asia/Kolkata" });
  }

  function formatIstTimestamp(isoStr) {
    if (!isoStr) return "—";
    const dt = new Date(isoStr);
    if (isNaN(dt.getTime())) return "—";
    const d = dt.toLocaleDateString("en-IN", { day: "numeric", month: "short", timeZone: "Asia/Kolkata" });
    const t = dt.toLocaleTimeString("en-IN", {
      hour: "numeric",
      minute: "2-digit",
      hour12: true,
      timeZone: "Asia/Kolkata",
    }).toUpperCase();
    return `${d}, ${t}`;
  }

  function buildSectorPulseStatus(marketPulse, sectorsMap) {
    const idxStatus = {};
    (Array.isArray(marketPulse) ? marketPulse : []).forEach(row => {
      const name = String(row.Index_Name || "").trim();
      const posture = String(row.Verdict || row.Posture || "").trim();
      if (name && posture) idxStatus[name] = posture;
    });
    const out = {};
    Object.values(sectorsMap || {}).forEach(pair => {
      if (!Array.isArray(pair) || pair.length < 2) return;
      const secName = String(pair[0] || "").trim();
      const pulseIdx = String(pair[1] || "").trim();
      if (secName && pulseIdx && idxStatus[pulseIdx] && !out[secName]) {
        out[secName] = idxStatus[pulseIdx];
      }
    });
    return out;
  }

  function rebuildSymbolNewsIndex() {
    const idx = {};
    const cutoff = Date.now() - NEWS_INDEX_WINDOW_MS;
    (newsPayload.items || []).forEach(it => {
      if (!it || !it.p) return;
      const ts = new Date(it.p).getTime();
      if (isNaN(ts) || ts < cutoff) return;
      const syms = Array.isArray(it.syms) ? it.syms : [];
      if (!syms.length) return;
      const cats = Array.isArray(it.cat) ? it.cat : [];
      let bestCat = "";
      let bestPrio = it.k === "filing" ? 0.5 : 0.1;
      cats.forEach(c => {
        const p = CAT_PRIORITY[c] || 0;
        if (p > bestPrio) {
          bestPrio = p;
          bestCat = c;
        }
      });
      syms.forEach(sym => {
        const su = String(sym || "").toUpperCase();
        if (!su) return;
        const cur = idx[su];
        if (!cur) {
          idx[su] = {
            count: 1,
            prio: bestPrio,
            topCat: bestCat,
            side: it.side || "",
            isFiling: it.k === "filing",
            headline: it.t || "",
            source: it.s || "",
          };
        } else {
          cur.count += 1;
          if (bestPrio > cur.prio) {
            cur.prio = bestPrio;
            cur.topCat = bestCat;
            cur.side = it.side || "";
            cur.isFiling = it.k === "filing";
            cur.headline = it.t || "";
            cur.source = it.s || "";
          }
        }
      });
    });
    symbolNewsIndex = idx;
  }

  function updateNewsNavUnreadDot(forceClear = false) {
    if (typeof document === "undefined") return;
    const dBtn = document.getElementById("tabNews");
    const mBtn = document.getElementById("mTabNews");
    if (forceClear) {
      dBtn?.classList.remove("has-unread");
      mBtn?.classList.remove("has-unread");
      return;
    }
    let lastSeen = 0;
    try {
      lastSeen = parseInt(localStorage.getItem(NEWS_LAST_SEEN_KEY) || "0", 10) || 0;
    } catch {
      lastSeen = 0;
    }
    const cutoff = lastSeen > 0 ? lastSeen : Date.now() - 24 * 3600 * 1000;
    const portfolioSyms = getPortfolioSymbolSet();
    const watchlistSyms = getWatchlistSymbolSet();
    const readMap = loadReadNewsMap();
    const hasUnread = (newsPayload.items || []).some(it => {
      if (!it || !it.p) return false;
      const sid = getStoryId(it);
      if (sid && readMap[sid]) return false;
      const ts = new Date(it.p).getTime();
      if (isNaN(ts) || ts <= cutoff) return false;
      const syms = Array.isArray(it.syms) ? it.syms : [];
      return syms.some(s => portfolioSyms.has(s) || watchlistSyms.has(s) || coreCtx.recSymbols.has(s));
    });
    dBtn?.classList.toggle("has-unread", hasUnread);
    mBtn?.classList.toggle("has-unread", hasUnread);
  }

  async function ensureNewsDataLoaded(force = false) {
    if (newsLoaded && !force) return;
    if (newsLoading) return;
    newsLoading = true;
    const container = document.getElementById("newsFeedContainer");
    const newsView = document.getElementById("newsView");
    if (container && newsView && newsView.style.display !== "none" && (!newsLoaded || force)) {
      container.innerHTML = `<div class="news-empty-card">Loading market news &amp; NSE filings…</div>`;
    }
    try {
      const [payload, core] = await Promise.all([
        force && global.StockDB.reloadNews ? global.StockDB.reloadNews() : global.StockDB.loadNews(),
        global.StockDB.loadCore ? global.StockDB.loadCore().catch(() => null) : Promise.resolve(null),
      ]);
      newsPayload = payload || { updatedAt: null, total: 0, trending: [], items: [] };
      const recSymbols = new Set();
      const recMeta = {};
      const signalSymbols = new Set(coreCtx.signalSymbols);
      const companyNames = {};
      const sectors = (core && core.sectors) || {};
      if (core && Array.isArray(core.recommendations)) {
        core.recommendations.forEach(r => {
          const sym = String(r.Symbol || "").trim().toUpperCase();
          if (!sym) return;
          signalSymbols.add(sym);
          if (r["Company Name"]) companyNames[sym] = String(r["Company Name"]);
          const act = String(r.Action || "").toUpperCase();
          const score = r.Score != null ? r.Score : r._Score;
          if (!recMeta[sym] || (score != null && Number(score) > Number(recMeta[sym].score || 0))) {
            recMeta[sym] = { action: act, score };
          }
          if (act === "STRONG BUY" || act === "BUY") recSymbols.add(sym);
        });
      }
      sectorPulseStatus = buildSectorPulseStatus(core && core.marketPulse, sectors);
      coreCtx = {
        recSymbols,
        recMeta,
        signalSymbols,
        signalsLoaded: coreCtx.signalsLoaded,
        companyNames,
        sectors,
      };
      newsLoaded = true;
      rebuildSymbolNewsIndex();
      populateSectorSelect();
      updateNewsNavUnreadDot(Boolean(newsView && newsView.style.display !== "none"));
    } catch (err) {
      if (container && newsView && newsView.style.display !== "none") {
        container.innerHTML = `<div class="news-empty-card">Unable to load <code>data/web_news.json</code> right now. Try refreshing in a moment.</div>`;
      }
      console.error("News load failed:", err);
    } finally {
      newsLoading = false;
    }
  }

  function populateSectorSelect() {
    const sel = document.getElementById("newsSectorSelect");
    if (!sel) return;
    const counts = {};
    (newsPayload.items || []).forEach(it => {
      (it.secs || []).forEach(sec => {
        if (!sec) return;
        counts[sec] = (counts[sec] || 0) + 1;
      });
    });
    const sorted = Object.keys(counts).sort((a, b) => counts[b] - counts[a] || a.localeCompare(b));
    const current = newsState.sector;
    sel.innerHTML =
      `<option value="ALL">All Sectors</option>` +
      sorted.map(sec => {
        const posture = sectorPulseStatus[sec];
        const label = posture ? `${sec} · ${posture} (${counts[sec]})` : `${sec} (${counts[sec]})`;
        return `<option value="${escapeHtml(sec)}">${escapeHtml(label)}</option>`;
      }).join("");
    sel.value = sorted.includes(current) ? current : "ALL";
    if (sel.value !== current) newsState.sector = "ALL";
  }

  function computeFilteredNews() {
    const q = (typeof document !== "undefined" ? (document.getElementById("globalSearchInput")?.value || "") : "").trim().toLowerCase();
    const portfolioSyms = getPortfolioSymbolSet();
    const watchlistSyms = getWatchlistSymbolSet();
    const nowMs = Date.now();
    const maxAgeMs = newsState.rangeDays === "ALL" ? Infinity : parseInt(newsState.rangeDays, 10) * 86400000;

    const baseItems = (newsPayload.items || []).filter(it => {
      const syms = Array.isArray(it.syms) ? it.syms : [];
      const secs = Array.isArray(it.secs) ? it.secs : [];
      const cats = Array.isArray(it.cat) ? it.cat : [];

      if (maxAgeMs < Infinity && it.p) {
        const ts = new Date(it.p).getTime();
        if (!isNaN(ts) && nowMs - ts > maxAgeMs) return false;
      }

      const entitySets = [];
      if (newsState.scopes.has("PORTFOLIO")) entitySets.push(portfolioSyms);
      if (newsState.scopes.has("WATCHLIST")) entitySets.push(watchlistSyms);
      if (newsState.scopes.has("SIGNALS")) entitySets.push(coreCtx.signalSymbols);
      if (newsState.scopes.has("RECOMMENDED")) entitySets.push(coreCtx.recSymbols);
      if (entitySets.length > 0) {
        if (!syms.some(s => entitySets.every(set => set.has(s)))) return false;
      }

      if (newsState.scopes.has("SMART_MONEY") && !cats.includes("SMART_MONEY")) return false;
      if (newsState.scopes.has("FILINGS") && it.k !== "filing") return false;
      if (newsState.scopes.has("TRENDING") && !(it.tr === 1 || Number(it.sc || 1) >= 2)) return false;
      if (newsState.scopes.has("CATALYSTS")) {
        if (!cats.length) return false;
        if (newsState.catalysts.size > 0 && !cats.some(c => newsState.catalysts.has(c))) return false;
      }

      if (newsState.sector !== "ALL") {
        if (!secs.includes(newsState.sector)) return false;
      }

      if (q) {
        const inSym = syms.some(s => s.toLowerCase().includes(q));
        const inCompany = syms.some(s => (coreCtx.companyNames[s] || "").toLowerCase().includes(q));
        const inSec = secs.some(s => s.toLowerCase().includes(q));
        const inText =
          String(it.t || "").toLowerCase().includes(q) ||
          String(it.d || "").toLowerCase().includes(q) ||
          String(it.s || "").toLowerCase().includes(q);
        if (!inSym && !inCompany && !inSec && !inText) return false;
      }

      return true;
    });

    const readMap = loadReadNewsMap();
    const unreadItems = baseItems.filter(it => {
      const sid = getStoryId(it);
      return !(sid && readMap[sid]);
    });
    const readHiddenCount = baseItems.length - unreadItems.length;
    const items = newsState.showRead ? baseItems : unreadItems;
    return { baseItems, unreadItems, items, readHiddenCount };
  }

  function getFilteredNews() {
    return computeFilteredNews().items;
  }

  function syncHeaderUpdatedForNews() {
    const newsView = document.getElementById("newsView");
    if (!newsView || newsView.style.display === "none") return;
    const el = document.getElementById("lastUpdated");
    if (!el) return;
    if (!newsPayload.updatedAt) {
      el.textContent = "Updated: —";
      return;
    }
    const src = global.StockDB && global.StockDB.getSourceLabel ? global.StockDB.getSourceLabel() : "";
    const ts = formatIstTimestamp(newsPayload.updatedAt);
    el.textContent = src ? `${ts} (${src})` : `Updated: ${ts}`;
  }

  function ensureSessionLastSeen() {
    if (sessionPrevSeenMs !== null) return;
    try {
      const prev = parseInt(localStorage.getItem(NEWS_LAST_SEEN_KEY) || "0", 10);
      sessionPrevSeenMs = isNaN(prev) ? 0 : prev;
      localStorage.setItem(NEWS_LAST_SEEN_KEY, String(Date.now()));
    } catch {
      sessionPrevSeenMs = 0;
    }
  }

  function isNewSinceLastVisit(isoStr) {
    if (!sessionPrevSeenMs || !isoStr) return false;
    const ts = new Date(isoStr).getTime();
    return !isNaN(ts) && ts > sessionPrevSeenMs;
  }

  function renderMetaAndTrending(filterResult) {
    const filteredItems = Array.isArray(filterResult) ? filterResult : (filterResult?.items || []);
    const unreadItems = Array.isArray(filterResult) ? filteredItems : (filterResult?.unreadItems || []);
    const readHiddenCount = Array.isArray(filterResult) ? 0 : (filterResult?.readHiddenCount || 0);

    syncHeaderUpdatedForNews();
    const metaEl = document.getElementById("newsMetaStrip");
    const { active: portfolioSyms, soldOff: soldOffSyms } = getPortfolioSymbolStatus();
    if (metaEl) {
      const total = (newsPayload.items || []).length;
      const filteredCount = filteredItems.length;
      const filingCount = filteredItems.reduce((n, it) => n + (it.k === "filing" ? 1 : 0), 0);
      const newCount = filteredItems.reduce((n, it) => n + (isNewSinceLastVisit(it.p) ? 1 : 0), 0);
      const parts = [newsState.showRead ? `${filteredCount} of ${total} stories` : `${filteredCount} unread of ${total} stories`];
      if (filingCount > 0) parts.push(`${filingCount} filings`);
      if (newCount > 0) parts.push(`${newCount} new`);
      if (newsState.showRead && readHiddenCount > 0) parts.push(`${readHiddenCount} read`);
      const countText = parts.join(" · ");
      const watchlistSymsMeta = getWatchlistSymbolSet();
      const scopeHint =
        newsState.scopes.has("PORTFOLIO") && portfolioSyms.size === 0
          ? `<span class="news-hint">No portfolio uploaded yet — import CSV in Portfolio tab</span>`
          : newsState.scopes.has("WATCHLIST") && watchlistSymsMeta.size === 0
            ? `<span class="news-hint">No stocks bookmarked yet — tap the bookmark icon on any stock</span>`
            : "";
      const toggleReadLabel = newsState.showRead
        ? `${UI_ICONS.eyeOff}<span>Hide Read${readHiddenCount > 0 ? ` (${readHiddenCount})` : ""}</span>`
        : `${UI_ICONS.eye}<span>Show Read${readHiddenCount > 0 ? ` (${readHiddenCount})` : ""}</span>`;
      const markAllBtn = unreadItems.length > 0
        ? `<button type="button" id="newsMarkAllReadBtn" class="news-meta-btn" onclick="window.markAllNewsRead()" title="Mark all matching unread stories as read">${UI_ICONS.checkAll}<span>Mark all read</span></button>`
        : "";
      metaEl.innerHTML =
        `<span class="news-meta-pill">${escapeHtml(countText)}</span>` +
        `${scopeHint}` +
        `<span class="news-meta-actions">` +
          `<button type="button" id="newsToggleReadBtn" class="news-meta-btn ${newsState.showRead ? "active" : ""}" onclick="window.toggleShowReadNews()" title="${newsState.showRead ? "Hide read stories" : "Include read stories"}">${toggleReadLabel}</button>` +
          `${markAllBtn}` +
        `</span>`;
    }

    const trendEl = document.getElementById("newsTrendingStrip");
    if (trendEl) {
      const trending = Array.isArray(newsPayload.trending) ? newsPayload.trending : [];
      if (!trending.length) {
        trendEl.style.display = "none";
        return;
      }
      trendEl.style.display = "flex";
      const q = (document.getElementById("globalSearchInput")?.value || "").trim().toUpperCase();
      const watchlistSyms = getWatchlistSymbolSet();
      const activeBadge = (global.PortfolioEngine && global.PortfolioEngine.PORTFOLIO_BADGE_ACTIVE_HTML) || UI_ICONS.portfolio;
      const soldBadge = (global.PortfolioEngine && global.PortfolioEngine.PORTFOLIO_BADGE_SOLD_HTML) || UI_ICONS.portfolio;
      trendEl.innerHTML =
        `<span class="news-trending-label">${UI_ICONS.flame}<span>Trending</span></span>` +
        trending.map(tr => {
          const sym = String(tr.sym || "").toUpperCase();
          const active = q === sym ? "active" : "";
          const isHeld = portfolioSyms.has(sym);
          const isSoldOff = !isHeld && soldOffSyms.has(sym);
          const isWatch = watchlistSyms.has(sym);
          const badge = isHeld ? activeBadge : isSoldOff ? soldBadge : coreCtx.recSymbols.has(sym) ? UI_ICONS.picks : "";
          const watchIcon = isWatch ? UI_ICONS.watch : "";
          const titleParts = [tr.sec || ("Filter by " + sym)];
          if (isHeld) titleParts.push("In Your Portfolio");
          else if (isSoldOff) titleParts.push("Previously Held (Sold Off)");
          else if (coreCtx.recSymbols.has(sym)) titleParts.push("In Picks");
          if (isWatch) titleParts.push("In Watchlist");
          return `<button type="button" class="news-trend-chip ${active}" onclick="window.filterNewsBySymbol('${escapeHtml(sym)}')" title="${escapeHtml(titleParts.join(" · "))}">${badge}${watchIcon}<span>${escapeHtml(sym)}</span><span class="cnt">${Number(tr.count) || 0}</span></button>`;
        }).join("");
    }
  }

  function renderNewsCard(it, portfolioSyms, watchlistSyms, soldOffSyms) {
    const isFiling = it.k === "filing";
    const syms = Array.isArray(it.syms) ? it.syms : [];
    const secs = Array.isArray(it.secs) ? it.secs : [];
    const cats = Array.isArray(it.cat) ? it.cat : [];
    const also = Array.isArray(it.also) ? it.also : [];
    const rel = formatRelativeTime(it.p);
    const fullTs = formatIstTimestamp(it.p);

    const catBadges = renderCatalystBadgesHtml(cats, it.side);
    const activeBadge = (global.PortfolioEngine && global.PortfolioEngine.PORTFOLIO_BADGE_ACTIVE_HTML) || UI_ICONS.portfolio;
    const soldBadge = (global.PortfolioEngine && global.PortfolioEngine.PORTFOLIO_BADGE_SOLD_HTML) || UI_ICONS.portfolio;

    const symChips = syms.slice(0, 5).map(sym => {
      const isHeld = portfolioSyms.has(sym);
      const isSoldOff = !isHeld && soldOffSyms && soldOffSyms.has(sym);
      const isRec = coreCtx.recSymbols.has(sym);
      const isWatch = watchlistSyms.has(sym);
      const rm = coreCtx.recMeta[sym];
      const isStrong = rm && rm.action === "STRONG BUY";
      const primaryIcon = isHeld ? activeBadge : isSoldOff ? soldBadge : isRec ? UI_ICONS.picks : "";
      const watchIcon = isWatch ? UI_ICONS.watch : "";
      const prefix = primaryIcon + watchIcon;
      const cls = isHeld ? "held" : isSoldOff ? "sold-off" : isStrong ? "rec strong-rec" : isRec ? "rec" : "";
      const tipParts = [sym];
      if (isHeld) tipParts.push("In Portfolio");
      else if (isSoldOff) tipParts.push("Previously Held (Sold Off)");
      if (isWatch) tipParts.push("In Watchlist");
      if (rm && rm.action) tipParts.push(`${rm.action}${rm.score != null ? ` (Score ${rm.score})` : ""}`);
      const uNote = global.UserState && typeof global.UserState.getNote === "function" ? global.UserState.getNote(sym) : null;
      const uAlerts = global.UserState && typeof global.UserState.getAlerts === "function"
        ? global.UserState.getAlerts(sym).filter(a => a.status !== "DONE")
        : [];
      const trigAlert = uAlerts.find(a => a.status === "TRIGGERED");
      const activeAlert = uAlerts.find(a => a.status === "ACTIVE");
      let userDot = "";
      if (trigAlert) {
        tipParts.push(`Alert triggered`);
        userDot = `<span class="news-chip-dot alert-trig" aria-hidden="true"></span>`;
      } else if (activeAlert) {
        tipParts.push(`Alert armed`);
        userDot = `<span class="news-chip-dot alert" aria-hidden="true"></span>`;
      } else if (uNote) {
        tipParts.push(uNote.tag ? `Note (${uNote.tag})` : "Has Note");
        userDot = `<span class="news-chip-dot note" aria-hidden="true"></span>`;
      }
      tipParts.push("Open drawer");
      return `<button type="button" class="news-sym-chip ${cls}" onclick="window.openStockDrawer && window.openStockDrawer('${escapeHtml(sym)}')" title="${escapeHtml(tipParts.join(" · "))}">${prefix}<span>${escapeHtml(sym)}</span>${userDot}</button>`;
    }).join("");

    const secChip = secs.length
      ? `<button type="button" class="news-sec-chip" onclick="window.filterNewsBySector('${escapeHtml(secs[0])}')" title="Filter by ${escapeHtml(secs[0])}">${escapeHtml(secs[0])}</button>`
      : "";

    const sid = getStoryId(it);
    const sidEsc = escapeHtml(sid);
    const isRead = isStoryRead(sid);

    const alsoHtml = also.length
      ? `<span class="news-also-links">${also.map(a => `<a href="${safeUrl(a.u)}" target="_blank" rel="noopener noreferrer" onclick="window.markNewsRead && window.markNewsRead('${sidEsc}')">${escapeHtml(a.s)}</a>`).join(" · ")}</span>`
      : "";

    const isRisk = cats.includes("RISK");
    const isNew = !isRead && isNewSinceLastVisit(it.p);
    const isTrending = it.tr === 1 || Number(it.sc || 1) >= 2;
    const trendBadge = isTrending
      ? `<span class="news-trending-badge" title="Trending">${UI_ICONS.flame}<span>Trending</span></span>`
      : "";
    const toneBadge = it.sent === 1
      ? `<span class="news-tone-icon tone-pos" title="Positive tone" aria-label="Positive tone">${UI_ICONS.tonePos}</span>`
      : (it.sent === -1 ? `<span class="news-tone-icon tone-neg" title="Negative tone" aria-label="Negative tone">${UI_ICONS.toneNeg}</span>` : "");
    return `
      <article class="news-card ${isFiling ? "is-filing" : ""} ${isRisk ? "has-risk" : ""} ${isRead ? "is-read" : ""}">
        <div class="news-card-top">
          ${isNew ? `<span class="news-new-dot" title="New since last visit" aria-label="New"></span>` : ""}
          <span class="news-source-badge ${isFiling ? "filing" : ""}">${isFiling ? `${UI_ICONS.filings}<span>${escapeHtml(it.s || "NSE Filing")}</span>` : escapeHtml(it.s || "News")}</span>
          <span class="news-time" title="${escapeHtml(fullTs)}">${escapeHtml(rel)}</span>
          ${trendBadge}${toneBadge}${catBadges}
          <button type="button" class="news-read-btn ${isRead ? "active" : ""}" onclick="window.toggleNewsRead('${sidEsc}', event)" title="${isRead ? "Mark as unread" : "Mark as read"}" aria-label="${isRead ? "Mark as unread" : "Mark as read"}">${UI_ICONS.check}</button>
        </div>
        <h3 class="news-headline">
          <a href="${safeUrl(it.u)}" target="_blank" rel="noopener noreferrer" onclick="window.markNewsRead && window.markNewsRead('${sidEsc}')">${escapeHtml(it.t)}<span class="news-ext-arrow" aria-hidden="true">↗</span></a>
        </h3>
        ${it.d ? `<p class="news-summary">${escapeHtml(it.d)}</p>` : ""}
        <div class="news-card-footer">
          <div class="news-tags">${symChips}${secChip}</div>
          ${alsoHtml ? `<div class="news-also-wrap">+${also.length} more: ${alsoHtml}</div>` : ""}
        </div>
      </article>
    `;
  }

  function renderNewsView() {
    if (typeof document === "undefined") return;
    const container = document.getElementById("newsFeedContainer");
    const moreWrap = document.getElementById("newsLoadMoreWrap");
    if (!container) return;

    const filterResult = computeFilteredNews();
    const filtered = filterResult.items;
    renderMetaAndTrending(filterResult);

    const { active: portfolioSyms, soldOff: soldOffSyms } = getPortfolioSymbolStatus();
    const watchlistSyms = getWatchlistSymbolSet();
    if (!filtered.length) {
      if (!newsState.showRead && filterResult.readHiddenCount > 0) {
        const cnt = filterResult.readHiddenCount;
        container.innerHTML = `<div class="news-empty-card">All ${cnt} matching ${cnt === 1 ? "story is" : "stories are"} marked as read.<button type="button" class="news-meta-btn active" style="margin-left:8px;" onclick="window.toggleShowReadNews()">${UI_ICONS.eye}<span>Show Read (${cnt})</span></button></div>`;
      } else {
        const msg =
          newsState.scopes.has("PORTFOLIO") && portfolioSyms.size === 0
            ? "Upload your portfolio CSV in the Portfolio tab to filter news strictly for your holdings (100% browser-local)."
            : newsState.scopes.has("WATCHLIST") && watchlistSyms.size === 0
              ? "No stocks in your Watchlist yet — tap the bookmark icon on any stock in Picks, Signals, or the Stock Drawer."
              : "No matching news or NSE filings for the selected filters.";
        container.innerHTML = `<div class="news-empty-card">${escapeHtml(msg)}</div>`;
      }
      if (moreWrap) moreWrap.innerHTML = "";
      return;
    }

    const slice = filtered.slice(0, newsState.visibleCount);
    container.innerHTML = slice.map(it => renderNewsCard(it, portfolioSyms, watchlistSyms, soldOffSyms)).join("");

    if (moreWrap) {
      const remaining = filtered.length - slice.length;
      if (remaining > 0) {
        moreWrap.innerHTML = `<button type="button" class="icon-btn news-load-more-btn" id="newsLoadMoreBtn">Load ${Math.min(PAGE_SIZE, remaining)} More (${remaining} remaining)</button>`;
        document.getElementById("newsLoadMoreBtn")?.addEventListener("click", () => {
          newsState.visibleCount += PAGE_SIZE;
          renderNewsView();
        });
      } else {
        moreWrap.innerHTML = "";
      }
    }
  }

  function bindNewsControls() {
    if (controlsBound) return;
    controlsBound = true;

    const bindGroup = (id, attr, cb) => {
      const grp = document.getElementById(id);
      if (!grp) return;
      grp.addEventListener("click", evt => {
        const btn = evt.target.closest("button");
        if (!btn || !btn.hasAttribute(attr)) return;
        grp.querySelectorAll("button").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        cb(btn.getAttribute(attr));
      });
    };

    const scopeGrp = document.getElementById("newsScopeSelector");
    if (scopeGrp) {
      scopeGrp.addEventListener("click", async evt => {
        const btn = evt.target.closest("button");
        if (!btn || !btn.hasAttribute("data-nscope")) return;
        const val = btn.getAttribute("data-nscope");
        if (val === "ALL") {
          newsState.scopes.clear();
        } else if (newsState.scopes.has(val)) {
          newsState.scopes.delete(val);
        } else {
          newsState.scopes.add(val);
        }
        newsState.visibleCount = PAGE_SIZE;
        syncScopeButtons();
        syncCatalystSubbar();
        if (newsState.scopes.has("SIGNALS") && !coreCtx.signalsLoaded && global.StockDB && typeof global.StockDB.loadSignals === "function") {
          try {
            const sigRows = await global.StockDB.loadSignals();
            if (Array.isArray(sigRows)) {
              sigRows.forEach(r => {
                const sym = String(r.Symbol || "").trim().toUpperCase();
                if (sym) coreCtx.signalSymbols.add(sym);
              });
            }
            coreCtx.signalsLoaded = true;
          } catch (err) {
            console.warn("Could not load full signals universe for news filter:", err);
          }
        }
        renderNewsView();
      });
    }

    bindGroup("newsRangeSelector", "data-nrange", val => {
      newsState.rangeDays = val;
      newsState.visibleCount = PAGE_SIZE;
      renderNewsView();
    });

    const catGrp = document.getElementById("newsCatalystSubbar");
    if (catGrp) {
      catGrp.addEventListener("click", evt => {
        const btn = evt.target.closest("button");
        if (!btn || !btn.hasAttribute("data-ncat")) return;
        const val = btn.getAttribute("data-ncat") || "ALL";
        if (val === "ALL") {
          newsState.catalysts.clear();
        } else if (newsState.catalysts.has(val)) {
          newsState.catalysts.delete(val);
        } else {
          newsState.catalysts.add(val);
        }
        newsState.visibleCount = PAGE_SIZE;
        syncCatalystSubbar();
        renderNewsView();
      });
    }

    document.getElementById("newsSectorSelect")?.addEventListener("change", e => {
      newsState.sector = e.target.value || "ALL";
      newsState.visibleCount = PAGE_SIZE;
      renderNewsView();
    });
  }

  async function refreshNewsView() {
    ensureSessionLastSeen();
    updateNewsNavUnreadDot(true);
    bindNewsControls();
    if (!newsLoaded) {
      await ensureNewsDataLoaded(false);
    }
    newsState.visibleCount = PAGE_SIZE;
    renderNewsView();
  }

  function renderDrawerNewsHtml(symbol, items, forceOpen = false) {
    const sym = String(symbol || "").trim().toUpperCase();
    const list = Array.isArray(items) ? items : [];
    const matched = list
      .filter(it => Array.isArray(it.syms) && it.syms.includes(sym))
      .slice(0, 5);
    const openAttr = forceOpen ? " open" : "";

    let bodyHtml = "";
    if (!matched.length) {
      const gnUrl = `https://news.google.com/search?q=${encodeURIComponent(sym + " NSE stock")}&hl=en-IN&gl=IN&ceid=IN:en`;
      const nseUrl = `https://www.nseindia.com/get-quotes/equity?symbol=${encodeURIComponent(sym)}`;
      bodyHtml = `<div class="drawer-news-empty">No recent tagged stories. <a href="${gnUrl}" target="_blank" rel="noopener noreferrer">Google News ↗</a> · <a href="${nseUrl}" target="_blank" rel="noopener noreferrer">NSE Filings ↗</a></div>`;
    } else {
      const rows = matched.map(it => {
        const isFiling = it.k === "filing";
        const rel = formatRelativeTime(it.p);
        const catBadges = renderCatalystBadgesHtml(it.cat, it.side);
        return `
          <div class="drawer-news-item ${isFiling ? "is-filing" : ""}">
            <div class="drawer-news-meta">
              <span class="news-source-badge ${isFiling ? "filing" : ""}">${isFiling ? `${UI_ICONS.filings}<span>${escapeHtml(it.s || "NSE Filing")}</span>` : escapeHtml(it.s || "News")}</span>
              <span class="news-time">${escapeHtml(rel)}</span>
              ${catBadges}
            </div>
            <a class="drawer-news-link" href="${safeUrl(it.u)}" target="_blank" rel="noopener noreferrer">${escapeHtml(it.t)}<span class="news-ext-arrow" aria-hidden="true">↗</span></a>
          </div>`;
      }).join("");
      bodyHtml =
        `<div class="drawer-news-list">${rows}</div>` +
        `<button type="button" class="link-btn drawer-news-more" onclick="window.openNewsForSymbol('${escapeHtml(sym)}')">View all in News tab →</button>`;
    }

    return `
      <details class="drawer-section"${openAttr}>
        <summary style="cursor:pointer;font-size:12.5px;font-weight:700;color:var(--text-secondary);">Recent News &amp; Filings (${matched.length})</summary>
        ${bodyHtml}
      </details>`;
  }

  function openNewsForSymbol(symbol) {
    const sym = String(symbol || "").trim().toUpperCase();
    if (global.closeStockDrawer) global.closeStockDrawer();
    const input = document.getElementById("globalSearchInput");
    if (input) input.value = sym;
    newsState.scopes.clear();
    newsState.rangeDays = "ALL";
    newsState.sector = "ALL";
    newsState.catalysts.clear();
    syncScopeButtons();
    document.querySelectorAll("#newsRangeSelector button").forEach(b => {
      b.classList.toggle("active", b.getAttribute("data-nrange") === "ALL");
    });
    const secSel = document.getElementById("newsSectorSelect");
    if (secSel) secSel.value = "ALL";
    syncCatalystSubbar();
    if (global.switchView) global.switchView("news");
  }

  function filterNewsBySymbol(sym) {
    const input = document.getElementById("globalSearchInput");
    if (!input) return;
    const next = input.value.trim().toUpperCase() === sym ? "" : sym;
    input.value = next;
    newsState.visibleCount = PAGE_SIZE;
    renderNewsView();
  }

  function filterNewsBySector(sec) {
    const sel = document.getElementById("newsSectorSelect");
    const next = newsState.sector === sec ? "ALL" : sec;
    newsState.sector = next;
    if (sel) sel.value = next;
    newsState.visibleCount = PAGE_SIZE;
    renderNewsView();
  }

  function exportNewsCSV() {
    const rows = getFilteredNews();
    if (!rows.length) return;
    const esc = v => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const header = ["Published_IST", "Type", "Source", "Headline", "Symbols", "Sectors", "Catalysts", "URL"];
    const lines = [header.join(",")];
    rows.forEach(r => {
      lines.push([
        esc(formatIstTimestamp(r.p)),
        esc(r.k === "filing" ? "NSE Filing" : "News"),
        esc(r.s),
        esc(r.t),
        esc((r.syms || []).join(" ")),
        esc((r.secs || []).join(" ")),
        esc((r.cat || []).join(" ")),
        esc(r.u),
      ].join(","));
    });
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "stock_news.csv";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(a.href);
  }

  let warmedOnce = false;
  async function warmNewsIndex() {
    if (warmedOnce) return;
    warmedOnce = true;
    await ensureNewsDataLoaded(false);
    if (global.UserState && typeof global.UserState.refreshAlertsUI === "function") {
      global.UserState.refreshAlertsUI();
    }
    if (Object.keys(symbolNewsIndex).length > 0) {
      if (document.getElementById("recommendationsView")?.style.display !== "none" && global.renderRecommendations) {
        global.renderRecommendations();
      } else if (document.getElementById("signalsView")?.style.display !== "none" && global.refreshAllSignalsView) {
        global.refreshAllSignalsView();
      } else if (document.getElementById("portfolioView")?.style.display !== "none" && global.refreshPortfolioTab) {
        global.refreshPortfolioTab();
      }
    }
  }

  function _newsBadgeMeta(entry) {
    if (!entry) return { cls: "np-news", label: "News", icon: UI_ICONS.news };
    if (entry.topCat === "RISK" || (entry.topCat === "SMART_MONEY" && entry.side === "SELL")) {
      return {
        cls: "np-risk",
        label: entry.topCat === "RISK" ? "Risk" : "Smart $ Sell",
        icon: entry.topCat === "RISK" ? UI_ICONS.risk : UI_ICONS.smartMoney,
      };
    }
    if (entry.topCat === "SMART_MONEY") {
      return { cls: "np-buy", label: entry.side === "BUY" ? "Smart $ Buy" : "Smart $", icon: UI_ICONS.smartMoney };
    }
    if (entry.topCat === "ORDER") {
      return { cls: "np-buy", label: "Order", icon: UI_ICONS.order };
    }
    if (entry.topCat === "DIVIDEND") {
      return { cls: "np-dividend", label: "Div/Split", icon: UI_ICONS.dividend };
    }
    if (entry.topCat === "DEAL") {
      return { cls: "np-deal", label: "Deal", icon: UI_ICONS.deal };
    }
    if (entry.topCat === "RESULTS") {
      return { cls: "np-info", label: "Results", icon: UI_ICONS.results };
    }
    if (entry.isFiling) {
      return { cls: "np-info", label: "Filing", icon: UI_ICONS.filings };
    }
    return { cls: "np-news", label: "News", icon: UI_ICONS.news };
  }

  function getNewsBadgeHtml(symbol) {
    const sym = String(symbol || "").trim().toUpperCase();
    const entry = symbolNewsIndex[sym];
    if (!entry) return "";
    const meta = _newsBadgeMeta(entry);
    const tip = `${meta.label} · ${entry.count} item${entry.count > 1 ? "s" : ""} — ${entry.headline}`;
    return `<span class="inline-news-icon ${meta.cls}" onclick="event.stopPropagation(); window.openStockDrawer && window.openStockDrawer('${escapeHtml(sym)}', { expandNews: true })" title="${escapeHtml(tip)}" aria-label="${escapeHtml(meta.label)}">${meta.icon}</span>`;
  }

  function getPortfolioNewsSummary(activeSymbols) {
    const list = [];
    const seen = new Set();
    (Array.isArray(activeSymbols) ? activeSymbols : []).forEach(s => {
      const sym = String(s || "").trim().toUpperCase();
      if (!sym || seen.has(sym)) return;
      const entry = symbolNewsIndex[sym];
      if (!entry) return;
      seen.add(sym);
      const meta = _newsBadgeMeta(entry);
      list.push({
        symbol: sym,
        cls: meta.cls,
        label: meta.label,
        icon: meta.icon,
        count: entry.count,
        headline: entry.headline,
      });
    });
    return list;
  }

  function openPortfolioNews() {
    const input = document.getElementById("globalSearchInput");
    if (input) input.value = "";
    newsState.scopes.clear();
    newsState.scopes.add("PORTFOLIO");
    newsState.catalysts.clear();
    newsState.rangeDays = "7";
    newsState.sector = "ALL";
    syncScopeButtons();
    document.querySelectorAll("#newsRangeSelector button").forEach(b => {
      b.classList.toggle("active", b.getAttribute("data-nrange") === "7");
    });
    const secSel = document.getElementById("newsSectorSelect");
    if (secSel) secSel.value = "ALL";
    syncCatalystSubbar();
    if (global.switchView) global.switchView("news");
  }

  function getUpcomingResult(symbol) {
    const sym = String(symbol || "").trim().toUpperCase();
    const map = newsPayload && newsPayload.upcomingResults ? newsPayload.upcomingResults : null;
    if (!sym || !map || !map[sym]) return null;
    const dateStr = String(map[sym]).slice(0, 10);
    const targetMs = Date.parse(`${dateStr}T00:00:00+05:30`);
    if (isNaN(targetMs)) return null;
    // Current IST midnight
    const nowIstStr = new Date().toLocaleDateString("en-CA", { timeZone: "Asia/Kolkata" });
    const todayMs = Date.parse(`${nowIstStr}T00:00:00+05:30`);
    const daysAway = Math.round((targetMs - todayMs) / 86400000);
    if (daysAway < 0) return null;
    return { date: dateStr, daysAway };
  }

  global.refreshNewsView = refreshNewsView;
  global.exportNewsCSV = exportNewsCSV;
  global.filterNewsBySymbol = filterNewsBySymbol;
  global.filterNewsBySector = filterNewsBySector;
  global.renderDrawerNewsHtml = renderDrawerNewsHtml;
  global.openNewsForSymbol = openNewsForSymbol;
  global.warmNewsIndex = warmNewsIndex;
  global.getNewsBadgeHtml = getNewsBadgeHtml;
  global.getUpcomingResult = getUpcomingResult;
  global.getPortfolioNewsSummary = getPortfolioNewsSummary;
  global.openPortfolioNews = openPortfolioNews;
  global.markNewsRead = markNewsRead;
  global.toggleNewsRead = toggleNewsRead;
  global.toggleShowReadNews = toggleShowReadNews;
  global.markAllNewsRead = markAllNewsRead;
  global.reloadReadNewsCache = () => loadReadNewsMap(true);
  global.getCachedNewsItems = () => (newsPayload && Array.isArray(newsPayload.items) ? newsPayload.items : []);
})(window);
