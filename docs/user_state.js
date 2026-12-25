// user_state.js — Per-Stock Notes, Price Alerts + Snooze & Sync-Ready State Engine
// Phase 1: 100% browser-local (localStorage + Backup JSON), cleanly structured for Phase 2 Cloud Sync & FCM Push.

(function (global) {
  const NOTES_KEY = "stock_signals_notes_v1";
  const ALERTS_KEY = "stock_signals_alerts_v1";
  const AUTO_SNOOZES_KEY = "stock_signals_auto_snoozes_v1";
  const ALERT_PREFS_KEY = "stock_signals_alert_prefs_v1";
  const LAST_MODIFIED_KEY = "stock_signals_last_modified_v1";
  const LAST_BACKUP_KEY = "stock_signals_last_backup_v1";

  const DEFAULT_PREFS = {
    holdingsRiskExit: true,
    holdingsNewsRisk: true,
    watchlistEntry: true
  };

  const NOTE_TAGS = ["Watching", "Planned", "Holding", "Avoid", "Mistake"];
  const RECROSS_HYSTERESIS = 0.015; // 1.5% pullback required before re-arming RECROSS alerts
  const NEWS_RISK_WINDOW_MS = 72 * 3600 * 1000;

  const ICONS = {
    note: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>`,
    bell: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg>`,
    bellRing: `<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/><path d="M2 8c0-2.2.7-4.3 2-6"/><path d="M22 8a10 10 0 0 0-2-6"/></svg>`
  };

  let listeners = [];
  let contextProvider = null;
  let lastEvalResult = null;
  let adjustOpenAlertId = null;
  let alertsModalTab = "ALERTS";      // "ALERTS" | "NOTES"
  let notesModalTagFilter = "ALL";    // "ALL" | Watching | Planned | Holding | Avoid | Mistake

  function _getStorage(key, fallback) {
    try {
      if (typeof localStorage === "undefined") return fallback;
      const raw = localStorage.getItem(key);
      if (!raw) return fallback;
      const parsed = JSON.parse(raw);
      return parsed !== null && parsed !== undefined ? parsed : fallback;
    } catch {
      return fallback;
    }
  }

  function _setStorage(key, value) {
    try {
      if (typeof localStorage === "undefined") return;
      localStorage.setItem(key, JSON.stringify(value));
    } catch (err) {
      console.warn("UserState localStorage write failed:", err);
    }
  }

  function _cleanSym(symbol) {
    return String(symbol || "").trim().toUpperCase().replace(/[^A-Z0-9&.-]/g, "");
  }

  function _escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function _fmtRs(num) {
    const n = Number(num);
    if (!isFinite(n)) return "-";
    return "₹" + Math.round(n).toLocaleString("en-IN");
  }

  function _fmtPrice(num) {
    const n = Number(num);
    if (!isFinite(n)) return "-";
    return "₹" + (n >= 100 ? n.toLocaleString("en-IN", { maximumFractionDigits: 2 }) : n.toFixed(2));
  }

  function _fmtShortIst(iso) {
    if (!iso) return "";
    const dt = new Date(iso);
    if (isNaN(dt.getTime())) return "";
    return dt.toLocaleDateString("en-IN", { day: "numeric", month: "short", timeZone: "Asia/Kolkata" });
  }

  function _computeSnoozeUntil(mode, nowMs) {
    const baseMs = typeof nowMs === "number" ? nowMs : Date.now();
    if (mode === "3D") return new Date(baseMs + 3 * 86400000).toISOString();
    if (mode === "1W") return new Date(baseMs + 7 * 86400000).toISOString();
    // "1D": Next trading day 09:15 IST (skip Saturday & Sunday)
    const istOffsetMs = 5.5 * 3600000;
    const istNow = new Date(baseMs + istOffsetMs);
    const next = new Date(Date.UTC(istNow.getUTCFullYear(), istNow.getUTCMonth(), istNow.getUTCDate() + 1, 9, 15, 0));
    while (next.getUTCDay() === 0 || next.getUTCDay() === 6) {
      next.setUTCDate(next.getUTCDate() + 1);
    }
    return new Date(next.getTime() - istOffsetMs).toISOString();
  }

  function markModified(iso) {
    const stamp = iso || new Date().toISOString();
    _setStorage(LAST_MODIFIED_KEY, stamp);
    updateBackupDirtyIndicator();
    return stamp;
  }

  function markBackedUp(iso) {
    const nowMs = Date.now();
    const parsedMs = iso ? Date.parse(iso) : NaN;
    const modRaw = _getStorage(LAST_MODIFIED_KEY, null);
    const modMs = modRaw ? Date.parse(modRaw) : 0;
    const useNow = isNaN(parsedMs) || (nowMs - parsedMs >= 0 && nowMs - parsedMs < 2000) || (modMs > parsedMs && modMs - parsedMs < 2000);
    const stamp = useNow ? new Date(Math.max(nowMs, modMs)).toISOString() : iso;
    _setStorage(LAST_BACKUP_KEY, stamp);
    updateBackupDirtyIndicator();
    return stamp;
  }

  function getBackupStatus() {
    const lastBackupAt = _getStorage(LAST_BACKUP_KEY, null);
    const lastModifiedAt = _getStorage(LAST_MODIFIED_KEY, null);
    const modMs = lastModifiedAt ? Date.parse(lastModifiedAt) : 0;
    const bakMs = lastBackupAt ? Date.parse(lastBackupAt) : 0;
    const hasUnsavedChanges = Boolean(modMs && (!bakMs || modMs > bakMs));
    return { lastBackupAt, lastModifiedAt, hasUnsavedChanges };
  }

  function updateBackupDirtyIndicator() {
    if (typeof document === "undefined") return;
    const dot = document.getElementById("backupDirtyDot");
    if (!dot) return;
    const { hasUnsavedChanges } = getBackupStatus();
    dot.style.display = hasUnsavedChanges ? "inline-block" : "none";
  }

  function _notify() {
    updateBackupDirtyIndicator();
    listeners.forEach(fn => {
      try {
        fn();
      } catch (err) {
        console.warn("UserState subscriber error:", err);
      }
    });
  }

  function subscribe(fn) {
    if (typeof fn === "function" && !listeners.includes(fn)) {
      listeners.push(fn);
    }
    return () => {
      listeners = listeners.filter(l => l !== fn);
    };
  }

  function setContextProvider(fn) {
    contextProvider = typeof fn === "function" ? fn : null;
  }

  function _getContext() {
    try {
      return contextProvider ? (contextProvider() || {}) : {};
    } catch (err) {
      console.warn("UserState context provider error:", err);
      return {};
    }
  }

  /* ==========================================================
     Notes API
     ========================================================== */
  function getAllNotes() {
    const map = _getStorage(NOTES_KEY, {});
    return map && typeof map === "object" && !Array.isArray(map) ? map : {};
  }

  function getNote(symbol) {
    const sym = _cleanSym(symbol);
    if (!sym) return null;
    const notes = getAllNotes();
    const entry = notes[sym];
    if (!entry || (!entry.text && !entry.tag)) return null;
    return entry;
  }

  function hasNote(symbol) {
    return Boolean(getNote(symbol));
  }

  function matchesNoteQuery(symbol, query) {
    const q = String(query || "").trim().toLowerCase();
    if (!q) return false;
    const note = getNote(symbol);
    if (!note) return false;
    return String(note.tag || "").toLowerCase().includes(q)
      || String(note.text || "").toLowerCase().includes(q);
  }

  function saveNote(symbol, text, tag) {
    const sym = _cleanSym(symbol);
    if (!sym) return null;
    const cleanText = String(text || "").trim();
    const cleanTag = NOTE_TAGS.includes(tag) ? tag : "";
    const notes = getAllNotes();
    if (!cleanText && !cleanTag) {
      delete notes[sym];
      _setStorage(NOTES_KEY, notes);
      markModified();
      _notify();
      return null;
    }
    const entry = {
      text: cleanText,
      tag: cleanTag,
      updatedAt: new Date().toISOString()
    };
    notes[sym] = entry;
    _setStorage(NOTES_KEY, notes);
    markModified(entry.updatedAt);
    _notify();
    return entry;
  }

  function deleteNote(symbol) {
    const sym = _cleanSym(symbol);
    if (!sym) return;
    const notes = getAllNotes();
    if (notes[sym]) {
      delete notes[sym];
      _setStorage(NOTES_KEY, notes);
      markModified();
      _notify();
    }
  }

  /* ==========================================================
     Alerts & Auto-Snoozes API
     ========================================================== */
  function getAlerts(symbol) {
    const list = _getStorage(ALERTS_KEY, []);
    const arr = Array.isArray(list) ? list : [];
    if (!symbol) return arr;
    const sym = _cleanSym(symbol);
    return arr.filter(a => _cleanSym(a.symbol) === sym);
  }

  function _saveAlerts(list) {
    _setStorage(ALERTS_KEY, Array.isArray(list) ? list : []);
  }

  function getAutoSnoozes() {
    const map = _getStorage(AUTO_SNOOZES_KEY, {});
    return map && typeof map === "object" && !Array.isArray(map) ? map : {};
  }

  function getAlertPrefs() {
    const saved = _getStorage(ALERT_PREFS_KEY, {});
    return { ...DEFAULT_PREFS, ...(saved && typeof saved === "object" ? saved : {}) };
  }

  function saveAlertPrefs(prefs) {
    const next = { ...DEFAULT_PREFS, ...(prefs && typeof prefs === "object" ? prefs : {}) };
    _setStorage(ALERT_PREFS_KEY, next);
    markModified();
    refreshAlertsUI();
    _notify();
    return next;
  }

  function _genId() {
    return "al_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 7);
  }

  function addAlert({ symbol, condition, price, note = "", repeat = "ONCE" }) {
    const sym = _cleanSym(symbol);
    const cond = String(condition || "ABOVE").toUpperCase() === "BELOW" ? "BELOW" : "ABOVE";
    const px = Number(price);
    if (!sym || !isFinite(px) || px <= 0) return null;
    const rep = String(repeat || "ONCE").toUpperCase() === "RECROSS" ? "RECROSS" : "ONCE";
    const nowIso = new Date().toISOString();
    const alert = {
      id: _genId(),
      symbol: sym,
      condition: cond,
      price: Number(px.toFixed(2)),
      note: String(note || "").trim().slice(0, 180),
      repeat: rep,
      status: "ACTIVE",
      armed: true,
      snoozedUntil: null,
      triggeredAt: null,
      triggeredPrice: null,
      createdAt: nowIso,
      updatedAt: nowIso
    };
    const list = getAlerts();
    list.unshift(alert);
    _saveAlerts(list);
    markModified(nowIso);
    refreshAlertsUI();
    _notify();
    return alert;
  }

  function updateAlertPrice(id, newPrice, newNote) {
    const px = Number(newPrice);
    if (!isFinite(px) || px <= 0) return null;
    const list = getAlerts();
    const idx = list.findIndex(a => a.id === id);
    if (idx === -1) return null;
    const a = { ...list[idx] };
    a.price = Number(px.toFixed(2));
    if (newNote !== undefined) a.note = String(newNote || "").trim().slice(0, 180);
    a.status = "ACTIVE";
    a.armed = true;
    a.snoozedUntil = null;
    a.triggeredAt = null;
    a.triggeredPrice = null;
    a.updatedAt = new Date().toISOString();
    list[idx] = a;
    _saveAlerts(list);
    adjustOpenAlertId = null;
    markModified(a.updatedAt);
    refreshAlertsUI();
    _notify();
    return a;
  }

  function snoozeAlert(id, mode, nowMs) {
    const list = getAlerts();
    const idx = list.findIndex(a => a.id === id);
    if (idx === -1) return null;
    const a = { ...list[idx] };
    const nowIso = new Date(typeof nowMs === "number" ? nowMs : Date.now()).toISOString();
    if (mode === "RECROSS") {
      a.repeat = "RECROSS";
      a.armed = false;
      a.status = "ACTIVE";
      a.snoozedUntil = null;
    } else {
      a.status = "SNOOZED";
      a.snoozedUntil = _computeSnoozeUntil(mode || "1D", nowMs);
    }
    a.updatedAt = nowIso;
    list[idx] = a;
    _saveAlerts(list);
    markModified(nowIso);
    refreshAlertsUI();
    _notify();
    return a;
  }

  function wakeAlert(id) {
    const list = getAlerts();
    const idx = list.findIndex(a => a.id === id);
    if (idx === -1) return null;
    const a = { ...list[idx] };
    a.status = "ACTIVE";
    a.armed = true;
    a.snoozedUntil = null;
    a.updatedAt = new Date().toISOString();
    list[idx] = a;
    _saveAlerts(list);
    markModified(a.updatedAt);
    refreshAlertsUI();
    _notify();
    return a;
  }

  function dismissAlert(id, logToNote = false) {
    const list = getAlerts();
    const idx = list.findIndex(a => a.id === id);
    if (idx === -1) return null;
    const a = { ...list[idx] };
    a.status = "DONE";
    a.snoozedUntil = null;
    a.updatedAt = new Date().toISOString();
    list[idx] = a;
    _saveAlerts(list);
    markModified(a.updatedAt);

    if (logToNote) {
      const existing = getNote(a.symbol);
      const stamp = _fmtShortIst(a.updatedAt) || new Date().toISOString().slice(0, 10);
      const dir = a.condition === "BELOW" ? "≤" : "≥";
      const line = `[${stamp}] Alert done: ${dir} ${_fmtPrice(a.price)}${a.note ? ` — ${a.note}` : ""}`;
      const nextText = existing && existing.text ? `${existing.text}\n${line}` : line;
      saveNote(a.symbol, nextText, existing ? existing.tag : "");
    } else {
      _notify();
    }
    refreshAlertsUI();
    return a;
  }

  function deleteAlert(id) {
    const list = getAlerts();
    const next = list.filter(a => a.id !== id);
    if (next.length !== list.length) {
      _saveAlerts(next);
      markModified();
      refreshAlertsUI();
      _notify();
    }
  }

  function snoozeAutoAlert(autoKey, mode, nowMs) {
    if (!autoKey) return;
    const map = getAutoSnoozes();
    const nowIso = new Date(typeof nowMs === "number" ? nowMs : Date.now()).toISOString();
    if (mode === "DISMISS") {
      map[autoKey] = { snoozedUntil: null, dismissed: true, updatedAt: nowIso };
    } else {
      map[autoKey] = { snoozedUntil: _computeSnoozeUntil(mode || "1D", nowMs), dismissed: false, updatedAt: nowIso };
    }
    _setStorage(AUTO_SNOOZES_KEY, map);
    markModified(nowIso);
    refreshAlertsUI();
    _notify();
  }

  function wakeAutoAlert(autoKey) {
    if (!autoKey) return;
    const map = getAutoSnoozes();
    if (map[autoKey]) {
      delete map[autoKey];
      _setStorage(AUTO_SNOOZES_KEY, map);
      markModified();
      refreshAlertsUI();
      _notify();
    }
  }

  /* ==========================================================
     Evaluation Engine (Custom + Smart Auto-Alerts + Hysteresis)
     ========================================================== */
  function _buildPriceResolver(ctx) {
    const priceMap = ctx.priceMap || {};
    const recPrice = {};
    (Array.isArray(ctx.recommendations) ? ctx.recommendations : []).forEach(r => {
      const s = _cleanSym(r.Symbol);
      const px = Number(r["Current Price"]);
      if (s && isFinite(px) && px > 0 && !recPrice[s]) recPrice[s] = px;
    });
    const portPrice = {};
    (Array.isArray(ctx.portfolioActiveRows) ? ctx.portfolioActiveRows : []).forEach(r => {
      const s = _cleanSym(r.Symbol);
      const px = Number(r.CurrentPrice);
      if (s && isFinite(px) && px > 0) portPrice[s] = px;
    });
    return sym => {
      const s = _cleanSym(sym);
      const p1 = Number(priceMap[s]);
      if (isFinite(p1) && p1 > 0) return p1;
      if (portPrice[s]) return portPrice[s];
      if (recPrice[s]) return recPrice[s];
      return null;
    };
  }

  function evaluateAllAlerts(ctxInput, nowMs) {
    const ctx = ctxInput || _getContext();
    const refNow = typeof nowMs === "number" ? nowMs : Date.now();
    const nowIso = new Date(refNow).toISOString();
    const prefs = getAlertPrefs();
    const resolvePrice = _buildPriceResolver(ctx);

    const list = getAlerts();
    let changed = false;

    const evaluatedCustom = list.map(raw => {
      const a = { ...raw };
      const curPrice = resolvePrice(a.symbol);

      // 1. Auto-wake expired snoozes
      if (a.status === "SNOOZED" && a.snoozedUntil) {
        const untilMs = Date.parse(a.snoozedUntil);
        if (!isNaN(untilMs) && refNow >= untilMs) {
          a.status = "ACTIVE";
          a.armed = true;
          a.snoozedUntil = null;
          a.updatedAt = nowIso;
          changed = true;
        }
      }

      // 2. Hysteresis re-arm for RECROSS alerts
      if (a.status === "ACTIVE" && a.repeat === "RECROSS" && a.armed === false && curPrice !== null) {
        const rearmThreshold = a.condition === "ABOVE"
          ? a.price * (1 - RECROSS_HYSTERESIS)
          : a.price * (1 + RECROSS_HYSTERESIS);
        const pulledBack = a.condition === "ABOVE"
          ? curPrice <= rearmThreshold
          : curPrice >= rearmThreshold;
        if (pulledBack) {
          a.armed = true;
          a.updatedAt = nowIso;
          changed = true;
        }
      }

      // 3. Evaluate trigger condition for ACTIVE & armed alerts
      if (a.status === "ACTIVE" && a.armed !== false && curPrice !== null) {
        const hit = a.condition === "ABOVE" ? curPrice >= a.price : curPrice <= a.price;
        if (hit) {
          a.status = "TRIGGERED";
          a.triggeredAt = nowIso;
          a.triggeredPrice = curPrice;
          a.updatedAt = nowIso;
          changed = true;
        }
      }

      return { ...a, currentPrice: curPrice };
    });

    if (changed) {
      _saveAlerts(evaluatedCustom.map(({ currentPrice, ...rest }) => rest));
    }

    // Smart Auto-Alerts
    const autoSnoozes = getAutoSnoozes();
    let autoSnoozesChanged = false;
    Object.keys(autoSnoozes).forEach(k => {
      const s = autoSnoozes[k];
      if (s && !s.dismissed && s.snoozedUntil) {
        const untilMs = Date.parse(s.snoozedUntil);
        if (!isNaN(untilMs) && refNow >= untilMs) {
          delete autoSnoozes[k];
          autoSnoozesChanged = true;
        }
      }
    });
    if (autoSnoozesChanged) _setStorage(AUTO_SNOOZES_KEY, autoSnoozes);

    const activeAutoHoldings = [];
    const activeAutoWatchlist = [];
    const snoozedAuto = [];

    const pushAuto = (bucket, item) => {
      const state = autoSnoozes[item.key];
      if (state && state.dismissed) return;
      if (state && state.snoozedUntil && Date.parse(state.snoozedUntil) > refNow) {
        snoozedAuto.push({ ...item, snoozedUntil: state.snoozedUntil });
        return;
      }
      bucket.push(item);
    };

    const activeHoldings = Array.isArray(ctx.portfolioActiveRows) ? ctx.portfolioActiveRows : [];
    const heldSet = new Set(activeHoldings.map(r => _cleanSym(r.Symbol)).filter(Boolean));

    // Auto 1: Holdings Exit / Book Profit / Stop / Trail
    if (prefs.holdingsRiskExit) {
      activeHoldings.forEach(r => {
        const sym = _cleanSym(r.Symbol);
        const act = String(r.Action || "").toUpperCase();
        const st = String(r.Status || "").toUpperCase();
        if (act === "EXIT" || act === "BOOK PROFIT" || st.includes("STOP HIT") || st.includes("TRAIL STOP")) {
          const kind = act === "BOOK PROFIT" ? "BOOK_PROFIT" : "EXIT";
          pushAuto(activeAutoHoldings, {
            key: `AUTO:${sym}:${kind}`,
            symbol: sym,
            kind,
            severity: kind === "BOOK_PROFIT" ? "warn" : "risk",
            title: kind === "BOOK_PROFIT" ? "Target 1 Hit — Book Profit" : "Exit / Stop-Loss Alert",
            detail: `${r.Status || act}${r.CurrentPrice ? ` · Now ${_fmtPrice(r.CurrentPrice)}` : ""}`,
            currentPrice: r.CurrentPrice || null
          });
        }
      });
    }

    // Auto 2: Holdings RISK or Smart Money SELL news in last 72h
    if (prefs.holdingsNewsRisk && heldSet.size > 0 && Array.isArray(ctx.newsItems)) {
      const seenNewsKeys = new Set();
      ctx.newsItems.forEach(it => {
        if (!it || !it.p) return;
        const ts = Date.parse(it.p);
        if (isNaN(ts) || refNow - ts > NEWS_RISK_WINDOW_MS) return;
        const cats = Array.isArray(it.cat) ? it.cat : [];
        const isRisk = cats.includes("RISK");
        const isSmartSell = cats.includes("SMART_MONEY") && String(it.side || "").toUpperCase() === "SELL";
        if (!isRisk && !isSmartSell) return;
        (Array.isArray(it.syms) ? it.syms : []).forEach(rawS => {
          const sym = _cleanSym(rawS);
          if (!heldSet.has(sym)) return;
          const tag = isRisk ? "RISK_NEWS" : "SMART_SELL";
          const key = `AUTO:${sym}:${tag}:${it.id || it.t.slice(0, 24)}`;
          if (seenNewsKeys.has(key)) return;
          seenNewsKeys.add(key);
          pushAuto(activeAutoHoldings, {
            key,
            symbol: sym,
            kind: tag,
            severity: "risk",
            title: isRisk ? "Risk Filing / News on Holding" : "Smart Money SELL on Holding",
            detail: it.t || "",
            currentPrice: resolvePrice(sym),
            url: it.u || ""
          });
        });
      });
    }

    // Auto 3: Watchlist Entry Zone (non-held starred BUY / STRONG BUY)
    if (prefs.watchlistEntry && ctx.watchlist) {
      const watchSet = ctx.watchlist instanceof Set
        ? ctx.watchlist
        : new Set(Array.isArray(ctx.watchlist) ? ctx.watchlist.map(_cleanSym) : []);
      const seenWatch = new Set();
      (Array.isArray(ctx.recommendations) ? ctx.recommendations : []).forEach(r => {
        const sym = _cleanSym(r.Symbol);
        if (!sym || !watchSet.has(sym) || heldSet.has(sym) || seenWatch.has(sym)) return;
        const act = String(r.Action || "").toUpperCase();
        const st = String(r.Live_Status || r.Status || "").toUpperCase();
        if ((act === "STRONG BUY" || act === "BUY") && st.includes("ENTRY ZONE")) {
          seenWatch.add(sym);
          pushAuto(activeAutoWatchlist, {
            key: `AUTO:${sym}:ENTRY_ZONE`,
            symbol: sym,
            kind: "ENTRY_ZONE",
            severity: "buy",
            title: `${act === "STRONG BUY" ? "Strong Buy" : "Buy"} in Entry Zone`,
            detail: `${r["Current Price"] ? `Now ${_fmtPrice(r["Current Price"])}` : ""}${r.Score != null ? ` · Score ${r.Score}` : ""}`,
            currentPrice: resolvePrice(sym)
          });
        }
      });
    }

    const triggeredCustom = evaluatedCustom.filter(a => a.status === "TRIGGERED");
    const activeCustom = evaluatedCustom.filter(a => a.status === "ACTIVE");
    const snoozed = evaluatedCustom.filter(a => a.status === "SNOOZED");
    const done = evaluatedCustom.filter(a => a.status === "DONE").slice(0, 15);
    const unreadCount = triggeredCustom.length + activeAutoHoldings.length + activeAutoWatchlist.length;

    const result = {
      triggeredCustom,
      autoHoldings: activeAutoHoldings,
      autoWatchlist: activeAutoWatchlist,
      activeCustom,
      snoozed,
      snoozedAuto,
      done,
      unreadCount
    };
    lastEvalResult = result;
    return result;
  }

  /* ==========================================================
     Inline Micro-Badges & Header Bell
     ========================================================== */
  function getInlineBadgesHtml(symbol) {
    const sym = _cleanSym(symbol);
    if (!sym) return "";
    const parts = [];
    const note = getNote(sym);
    if (note) {
      const tip = note.tag
        ? `Note (${note.tag}): ${(note.text || "").slice(0, 90)}`
        : `Note: ${(note.text || "").slice(0, 100)}`;
      parts.push(
        `<span class="inline-note-icon" onclick="event.stopPropagation(); window.openStockDrawer && window.openStockDrawer('${_escapeHtml(sym)}', { expandNotes: true })" title="${_escapeHtml(tip)}" aria-label="View note">${ICONS.note}</span>`
      );
    }
    const symAlerts = getAlerts(sym).filter(a => a.status !== "DONE");
    const triggered = symAlerts.find(a => a.status === "TRIGGERED");
    const active = symAlerts.find(a => a.status === "ACTIVE");
    if (triggered) {
      const dir = triggered.condition === "BELOW" ? "≤" : "≥";
      const tip = `Alert triggered: ${dir} ${_fmtPrice(triggered.price)}${triggered.note ? ` — ${triggered.note}` : ""}`;
      parts.push(
        `<span class="inline-alert-icon triggered" onclick="event.stopPropagation(); window.openStockDrawer && window.openStockDrawer('${_escapeHtml(sym)}', { expandNotes: true })" title="${_escapeHtml(tip)}" aria-label="Alert triggered">${ICONS.bellRing}</span>`
      );
    } else if (active) {
      const dir = active.condition === "BELOW" ? "≤" : "≥";
      const tip = `Alert armed: ${dir} ${_fmtPrice(active.price)}${active.note ? ` — ${active.note}` : ""}`;
      parts.push(
        `<span class="inline-alert-icon armed" onclick="event.stopPropagation(); window.openStockDrawer && window.openStockDrawer('${_escapeHtml(sym)}', { expandNotes: true })" title="${_escapeHtml(tip)}" aria-label="Alert armed">${ICONS.bell}</span>`
      );
    }
    return parts.join("");
  }

  function updateHeaderBell(evalResult) {
    if (typeof document === "undefined") return;
    const res = evalResult || lastEvalResult || evaluateAllAlerts();
    const btn = document.getElementById("alertsBellBtn");
    const badge = document.getElementById("alertsBellCount");
    if (!btn || !badge) return;
    const cnt = res.unreadCount || 0;
    btn.classList.toggle("has-alerts", cnt > 0);
    badge.style.display = cnt > 0 ? "inline-flex" : "none";
    badge.textContent = cnt > 99 ? "99+" : String(cnt);
    btn.title = cnt > 0 ? `${cnt} active alert${cnt > 1 ? "s" : ""}` : "Price Alerts & Notes";
  }

  /* ==========================================================
     Stock 360° Drawer Section: Notes & Price Alerts
     ========================================================== */
  function _renderAlertCardHtml(a, showSymbol = false) {
    const dir = a.condition === "BELOW" ? "Drops ≤" : "Rises ≥";
    const statusCls = a.status === "TRIGGERED" ? "al-triggered" : (a.status === "SNOOZED" ? "al-snoozed" : (a.status === "DONE" ? "al-done" : "al-active"));
    const statusLabel = a.status === "TRIGGERED"
      ? "TRIGGERED"
      : (a.status === "SNOOZED"
        ? `Snoozed until ${_fmtShortIst(a.snoozedUntil)}`
        : (a.status === "ACTIVE" && a.repeat === "RECROSS" && a.armed === false ? "Waiting re-cross" : a.status));
    const isAdjustOpen = adjustOpenAlertId === a.id;
    const symHead = showSymbol
      ? `<button type="button" class="link-btn alert-sym-link" data-al-open="${_escapeHtml(a.symbol)}">${_escapeHtml(a.symbol)}</button> `
      : "";

    let actionsHtml = "";
    if (a.status === "TRIGGERED") {
      actionsHtml = `
        <div class="alert-snooze-row">
          <span class="alert-snooze-lbl">Snooze:</span>
          <button type="button" class="alert-mini-btn" data-al-snooze="${_escapeHtml(a.id)}" data-mode="1D">1D</button>
          <button type="button" class="alert-mini-btn" data-al-snooze="${_escapeHtml(a.id)}" data-mode="3D">3D</button>
          <button type="button" class="alert-mini-btn" data-al-snooze="${_escapeHtml(a.id)}" data-mode="1W">1W</button>
          <button type="button" class="alert-mini-btn" data-al-snooze="${_escapeHtml(a.id)}" data-mode="RECROSS" title="Re-arm after 1.5% pullback">Re-Cross</button>
          <button type="button" class="alert-mini-btn" data-al-adjust-toggle="${_escapeHtml(a.id)}">Adjust</button>
          <button type="button" class="alert-mini-btn al-btn-done" data-al-done="${_escapeHtml(a.id)}" title="Mark done & log to note">Done</button>
        </div>`;
    } else if (a.status === "SNOOZED") {
      actionsHtml = `
        <div class="alert-snooze-row">
          <button type="button" class="alert-mini-btn" data-al-wake="${_escapeHtml(a.id)}">Wake</button>
          <button type="button" class="alert-mini-btn" data-al-adjust-toggle="${_escapeHtml(a.id)}">Adjust</button>
          <button type="button" class="alert-mini-btn" data-al-del="${_escapeHtml(a.id)}">Delete</button>
        </div>`;
    } else if (a.status === "ACTIVE") {
      actionsHtml = `
        <div class="alert-snooze-row">
          <button type="button" class="alert-mini-btn" data-al-adjust-toggle="${_escapeHtml(a.id)}">Adjust</button>
          <button type="button" class="alert-mini-btn" data-al-snooze="${_escapeHtml(a.id)}" data-mode="1D">Snooze 1D</button>
          <button type="button" class="alert-mini-btn" data-al-del="${_escapeHtml(a.id)}">Delete</button>
        </div>`;
    } else {
      actionsHtml = `
        <div class="alert-snooze-row">
          <button type="button" class="alert-mini-btn" data-al-wake="${_escapeHtml(a.id)}">Re-arm</button>
          <button type="button" class="alert-mini-btn" data-al-del="${_escapeHtml(a.id)}">Delete</button>
        </div>`;
    }

    const adjustHtml = isAdjustOpen ? `
      <div class="alert-inline-adjust" data-al-adjust-box="${_escapeHtml(a.id)}">
        <input type="number" step="0.05" min="0.05" class="alert-price-input" value="${_escapeHtml(a.price)}" data-al-new-price />
        <input type="text" class="alert-note-input" value="${_escapeHtml(a.note || "")}" placeholder="Action note" data-al-new-note />
        <button type="button" class="alert-mini-btn al-btn-save" data-al-save-adjust="${_escapeHtml(a.id)}">Save</button>
      </div>` : "";

    return `
      <div class="alert-row-card ${statusCls}">
        <div class="alert-row-top">
          <div class="alert-row-title">${symHead}<strong>${dir} ${_fmtPrice(a.price)}</strong>${a.currentPrice != null ? ` <span class="alert-now-px">Now ${_fmtPrice(a.currentPrice)}</span>` : ""}</div>
          <span class="alert-status-pill ${statusCls}">${_escapeHtml(statusLabel)}</span>
        </div>
        ${a.note ? `<div class="alert-row-note">${_escapeHtml(a.note)}</div>` : ""}
        ${actionsHtml}
        ${adjustHtml}
      </div>`;
  }

  function renderDrawerNotesAlertsHtml(symbol, curPrice, presets = {}, forceOpen = false) {
    const sym = _cleanSym(symbol);
    const note = getNote(sym);
    const curTag = note ? note.tag || "" : "";
    const curText = note ? note.text || "" : "";
    const evalRes = evaluateAllAlerts();
    const symAlerts = getAlerts(sym).filter(a => a.status !== "DONE").map(a => {
      const m = evalRes.triggeredCustom.find(x => x.id === a.id)
        || evalRes.activeCustom.find(x => x.id === a.id)
        || evalRes.snoozed.find(x => x.id === a.id);
      return m || a;
    });

    const hasOpenTrigger = symAlerts.some(a => a.status === "TRIGGERED");
    const openAttr = (forceOpen || hasOpenTrigger || Boolean(note) || symAlerts.length > 0) ? " open" : "";
    const summaryCount = [];
    if (note) summaryCount.push(note.tag ? `Note · ${note.tag}` : "Note");
    if (symAlerts.length) summaryCount.push(`${symAlerts.length} Alert${symAlerts.length > 1 ? "s" : ""}`);
    const summarySuffix = summaryCount.length ? ` (${summaryCount.join(" · ")})` : "";

    const tagButtons = NOTE_TAGS.map(t =>
      `<button type="button" class="note-tag-pill ${curTag === t ? "active" : ""}" data-note-tag="${_escapeHtml(t)}">${_escapeHtml(t)}</button>`
    ).join("");

    const presetButtons = [];
    if (presets.sl > 0) {
      presetButtons.push(`<button type="button" class="alert-preset-btn" data-al-preset-cond="BELOW" data-al-preset-price="${Number(presets.sl).toFixed(2)}" data-al-preset-note="Stop-loss check">SL ${_fmtPrice(presets.sl)}</button>`);
    }
    if (presets.entry > 0) {
      presetButtons.push(`<button type="button" class="alert-preset-btn" data-al-preset-cond="BELOW" data-al-preset-price="${Number(presets.entry).toFixed(2)}" data-al-preset-note="Entry zone check">Entry ${_fmtPrice(presets.entry)}</button>`);
    }
    if (presets.t1 > 0) {
      presetButtons.push(`<button type="button" class="alert-preset-btn" data-al-preset-cond="ABOVE" data-al-preset-price="${Number(presets.t1).toFixed(2)}" data-al-preset-note="Target 1 — book 40%">T1 ${_fmtPrice(presets.t1)}</button>`);
    }

    const defaultPrice = curPrice > 0 ? (Number(curPrice) * 1.05).toFixed(2) : "";
    const noteStamp = note && note.updatedAt ? `Saved ${_fmtShortIst(note.updatedAt)}` : "";

    return `
      <details class="drawer-section"${openAttr}>
        <summary style="cursor:pointer;font-size:12.5px;font-weight:700;color:var(--text-secondary);">Notes &amp; Price Alerts${summarySuffix}</summary>
        <div class="drawer-notes-wrap">
          <div class="notes-tags-row" data-note-tags>${tagButtons}</div>
          <textarea id="drawerNoteInput" class="drawer-note-textarea" rows="3" placeholder="Write thesis, entry reason, invalidation rule, or earnings date…">${_escapeHtml(curText)}</textarea>
          <div class="drawer-note-actions">
            <span id="drawerNoteStatus" class="note-saved-hint">${_escapeHtml(noteStamp)}</span>
            <div style="display:flex;gap:6px;">
              ${note ? `<button type="button" class="alert-mini-btn" id="drawerNoteClearBtn">Clear</button>` : ""}
              <button type="button" class="alert-mini-btn al-btn-save" id="drawerNoteSaveBtn">Save Note</button>
            </div>
          </div>
        </div>

        <div class="drawer-alerts-wrap">
          <div class="alerts-section-head">Price Alerts</div>
          ${symAlerts.length ? symAlerts.map(a => _renderAlertCardHtml(a, false)).join("") : `<div class="alerts-empty-hint">No active alerts for ${_escapeHtml(sym)}.</div>`}
          ${presetButtons.length ? `<div class="alert-preset-row"><span class="alert-snooze-lbl">Quick fill:</span>${presetButtons.join("")}</div>` : ""}
          <div class="alert-add-form">
            <select id="drawerAlertCond" class="alert-cond-select" aria-label="Condition">
              <option value="ABOVE">Above ≥</option>
              <option value="BELOW">Below ≤</option>
            </select>
            <input id="drawerAlertPrice" type="number" step="0.05" min="0.05" class="alert-price-input" placeholder="Price ₹" value="${_escapeHtml(defaultPrice)}" />
            <select id="drawerAlertRepeat" class="alert-cond-select" aria-label="Repeat">
              <option value="ONCE">Once</option>
              <option value="RECROSS">Re-Cross</option>
            </select>
            <input id="drawerAlertNote" type="text" class="alert-note-input" placeholder="Action note (e.g. Book 40%)" />
            <button type="button" id="drawerAlertAddBtn" class="alert-mini-btn al-btn-save">+ Add</button>
          </div>
        </div>
      </details>`;
  }

  function _bindAlertActions(container, onMutate) {
    if (!container) return;

    container.querySelectorAll("[data-al-open]").forEach(btn => {
      btn.addEventListener("click", () => {
        const sym = btn.getAttribute("data-al-open");
        closeAlertsModal();
        if (global.openStockDrawer && sym) global.openStockDrawer(sym, { expandNotes: true });
      });
    });

    container.querySelectorAll("[data-al-snooze]").forEach(btn => {
      btn.addEventListener("click", () => {
        snoozeAlert(btn.getAttribute("data-al-snooze"), btn.getAttribute("data-mode"));
        if (onMutate) onMutate();
      });
    });

    container.querySelectorAll("[data-al-wake]").forEach(btn => {
      btn.addEventListener("click", () => {
        wakeAlert(btn.getAttribute("data-al-wake"));
        if (onMutate) onMutate();
      });
    });

    container.querySelectorAll("[data-al-done]").forEach(btn => {
      btn.addEventListener("click", () => {
        dismissAlert(btn.getAttribute("data-al-done"), true);
        if (onMutate) onMutate();
      });
    });

    container.querySelectorAll("[data-al-del]").forEach(btn => {
      btn.addEventListener("click", () => {
        deleteAlert(btn.getAttribute("data-al-del"));
        if (onMutate) onMutate();
      });
    });

    container.querySelectorAll("[data-al-adjust-toggle]").forEach(btn => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-al-adjust-toggle");
        adjustOpenAlertId = adjustOpenAlertId === id ? null : id;
        if (onMutate) onMutate();
      });
    });

    container.querySelectorAll("[data-al-save-adjust]").forEach(btn => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-al-save-adjust");
        const box = container.querySelector(`[data-al-adjust-box="${id}"]`);
        if (!box) return;
        const px = box.querySelector("[data-al-new-price]")?.value;
        const note = box.querySelector("[data-al-new-note]")?.value;
        if (updateAlertPrice(id, px, note) && onMutate) onMutate();
      });
    });

    container.querySelectorAll("[data-auto-snooze]").forEach(btn => {
      btn.addEventListener("click", () => {
        snoozeAutoAlert(btn.getAttribute("data-auto-snooze"), btn.getAttribute("data-mode"));
        if (onMutate) onMutate();
      });
    });

    container.querySelectorAll("[data-auto-wake]").forEach(btn => {
      btn.addEventListener("click", () => {
        wakeAutoAlert(btn.getAttribute("data-auto-wake"));
        if (onMutate) onMutate();
      });
    });
  }

  function bindDrawerNotesAlerts(container, symbol, onMutate) {
    if (!container) return;
    const sym = _cleanSym(symbol);
    let selectedTag = (getNote(sym) || {}).tag || "";

    container.querySelectorAll("[data-note-tag]").forEach(btn => {
      btn.addEventListener("click", () => {
        const t = btn.getAttribute("data-note-tag");
        selectedTag = selectedTag === t ? "" : t;
        container.querySelectorAll("[data-note-tag]").forEach(b => {
          b.classList.toggle("active", b.getAttribute("data-note-tag") === selectedTag);
        });
      });
    });

    container.querySelector("#drawerNoteSaveBtn")?.addEventListener("click", () => {
      const text = container.querySelector("#drawerNoteInput")?.value || "";
      saveNote(sym, text, selectedTag);
      const st = container.querySelector("#drawerNoteStatus");
      if (st) st.textContent = "Saved";
      if (onMutate) onMutate();
    });

    container.querySelector("#drawerNoteClearBtn")?.addEventListener("click", () => {
      deleteNote(sym);
      if (onMutate) onMutate();
    });

    container.querySelectorAll("[data-al-preset-price]").forEach(btn => {
      btn.addEventListener("click", () => {
        const condEl = container.querySelector("#drawerAlertCond");
        const pxEl = container.querySelector("#drawerAlertPrice");
        const noteEl = container.querySelector("#drawerAlertNote");
        if (condEl) condEl.value = btn.getAttribute("data-al-preset-cond") || "ABOVE";
        if (pxEl) pxEl.value = btn.getAttribute("data-al-preset-price") || "";
        if (noteEl) noteEl.value = btn.getAttribute("data-al-preset-note") || "";
      });
    });

    container.querySelector("#drawerAlertAddBtn")?.addEventListener("click", () => {
      const cond = container.querySelector("#drawerAlertCond")?.value || "ABOVE";
      const px = container.querySelector("#drawerAlertPrice")?.value;
      const rep = container.querySelector("#drawerAlertRepeat")?.value || "ONCE";
      const note = container.querySelector("#drawerAlertNote")?.value || "";
      if (addAlert({ symbol: sym, condition: cond, price: px, repeat: rep, note })) {
        if (onMutate) onMutate();
      }
    });

    _bindAlertActions(container, onMutate);
  }

  /* ==========================================================
     Header Alerts Center Modal
     ========================================================== */
  function _renderAutoAlertCardHtml(item) {
    const sevCls = item.severity === "risk" ? "al-triggered" : (item.severity === "warn" ? "al-warn" : "al-buy");
    return `
      <div class="alert-row-card ${sevCls}">
        <div class="alert-row-top">
          <div class="alert-row-title">
            <button type="button" class="link-btn alert-sym-link" data-al-open="${_escapeHtml(item.symbol)}">${_escapeHtml(item.symbol)}</button>
            <strong>${_escapeHtml(item.title)}</strong>
          </div>
          <span class="alert-status-pill ${sevCls}">${item.severity === "buy" ? "ENTRY" : (item.severity === "warn" ? "ACTION" : "ALERT")}</span>
        </div>
        ${item.detail ? `<div class="alert-row-note">${_escapeHtml(item.detail)}</div>` : ""}
        <div class="alert-snooze-row">
          <span class="alert-snooze-lbl">Snooze:</span>
          <button type="button" class="alert-mini-btn" data-auto-snooze="${_escapeHtml(item.key)}" data-mode="1D">1D</button>
          <button type="button" class="alert-mini-btn" data-auto-snooze="${_escapeHtml(item.key)}" data-mode="3D">3D</button>
          <button type="button" class="alert-mini-btn" data-auto-snooze="${_escapeHtml(item.key)}" data-mode="1W">1W</button>
          <button type="button" class="alert-mini-btn" data-auto-snooze="${_escapeHtml(item.key)}" data-mode="DISMISS">Dismiss</button>
        </div>
      </div>`;
  }

  function renderAlertsModal(evalResult) {
    if (typeof document === "undefined") return;
    const body = document.getElementById("alertsModalBody");
    if (!body) return;
    const res = evalResult || evaluateAllAlerts();
    const prefs = getAlertPrefs();
    const totalSnoozed = res.snoozed.length + res.snoozedAuto.length;
    const allNotesMap = getAllNotes();
    const noteEntries = Object.entries(allNotesMap)
      .filter(([, v]) => v && (v.text || v.tag))
      .sort((a, b) => _tsMs(b[1]) - _tsMs(a[1]));

    const tabBarHtml = `
      <div class="pill-group" style="margin-bottom:12px;">
        <button type="button" class="${alertsModalTab === "ALERTS" ? "active" : ""}" data-modal-tab="ALERTS">Alerts (${res.unreadCount})</button>
        <button type="button" class="${alertsModalTab === "NOTES" ? "active" : ""}" data-modal-tab="NOTES">Notes (${noteEntries.length})</button>
      </div>`;

    if (alertsModalTab === "NOTES") {
      const filteredNotes = notesModalTagFilter === "ALL"
        ? noteEntries
        : noteEntries.filter(([, v]) => v.tag === notesModalTagFilter);
      const tagFilterHtml = [
        `<button type="button" class="note-tag-pill ${notesModalTagFilter === "ALL" ? "active" : ""}" data-notes-filter="ALL">All (${noteEntries.length})</button>`,
        ...NOTE_TAGS.map(t => {
          const c = noteEntries.filter(([, v]) => v.tag === t).length;
          return `<button type="button" class="note-tag-pill ${notesModalTagFilter === t ? "active" : ""}" data-notes-filter="${_escapeHtml(t)}">${_escapeHtml(t)}${c ? ` (${c})` : ""}</button>`;
        })
      ].join("");

      const notesListHtml = filteredNotes.length
        ? filteredNotes.map(([sym, n]) => `
          <div class="notes-modal-card">
            <div class="alert-row-top">
              <div class="alert-row-title">
                <button type="button" class="link-btn alert-sym-link" data-al-open="${_escapeHtml(sym)}">${_escapeHtml(sym)}</button>
                ${n.tag ? `<span class="alert-status-pill">${_escapeHtml(n.tag)}</span>` : ""}
              </div>
              <span class="note-saved-hint">${_escapeHtml(_fmtShortIst(n.updatedAt))}</span>
            </div>
            ${n.text ? `<div class="notes-modal-body">${_escapeHtml(n.text)}</div>` : ""}
            <div class="alert-snooze-row">
              <button type="button" class="alert-mini-btn" data-al-open="${_escapeHtml(sym)}">Open Drawer</button>
              <button type="button" class="alert-mini-btn" data-note-del="${_escapeHtml(sym)}">Delete</button>
            </div>
          </div>`).join("")
        : `<div class="alerts-empty-hint">No saved notes${notesModalTagFilter !== "ALL" ? ` tagged "${_escapeHtml(notesModalTagFilter)}"` : ""}. Open any stock's drawer to add thesis notes.</div>`;

      body.innerHTML = `
        ${tabBarHtml}
        <div class="notes-tags-row" style="margin-bottom:10px;">${tagFilterHtml}</div>
        ${notesListHtml}
        <div class="alerts-footer-hint">Tip: You can also search note tags or keywords in the top search bar.</div>
      `;

      body.querySelectorAll("[data-modal-tab]").forEach(btn => {
        btn.addEventListener("click", () => {
          alertsModalTab = btn.getAttribute("data-modal-tab") || "ALERTS";
          renderAlertsModal(res);
        });
      });
      body.querySelectorAll("[data-notes-filter]").forEach(btn => {
        btn.addEventListener("click", () => {
          notesModalTagFilter = btn.getAttribute("data-notes-filter") || "ALL";
          renderAlertsModal(res);
        });
      });
      body.querySelectorAll("[data-note-del]").forEach(btn => {
        btn.addEventListener("click", () => {
          deleteNote(btn.getAttribute("data-note-del"));
          renderAlertsModal();
        });
      });
      _bindAlertActions(body, () => renderAlertsModal());
      return;
    }

    const triggeredHtml = res.triggeredCustom.length
      ? res.triggeredCustom.map(a => _renderAlertCardHtml(a, true)).join("")
      : `<div class="alerts-empty-hint">No triggered custom alerts right now.</div>`;

    const autoHoldHtml = res.autoHoldings.length
      ? res.autoHoldings.map(_renderAutoAlertCardHtml).join("")
      : "";

    const autoWatchHtml = res.autoWatchlist.length
      ? res.autoWatchlist.map(_renderAutoAlertCardHtml).join("")
      : "";

    const armedHtml = res.activeCustom.length
      ? res.activeCustom.map(a => _renderAlertCardHtml(a, true)).join("")
      : `<div class="alerts-empty-hint">No armed alerts yet. Add one below or inside any stock's drawer.</div>`;

    const snoozedHtml = [
      ...res.snoozed.map(a => _renderAlertCardHtml(a, true)),
      ...res.snoozedAuto.map(s => `
        <div class="alert-row-card al-snoozed">
          <div class="alert-row-top">
            <div class="alert-row-title"><strong>${_escapeHtml(s.symbol)}</strong> ${_escapeHtml(s.title)}</div>
            <span class="alert-status-pill al-snoozed">Snoozed until ${_fmtShortIst(s.snoozedUntil)}</span>
          </div>
          <div class="alert-snooze-row">
            <button type="button" class="alert-mini-btn" data-auto-wake="${_escapeHtml(s.key)}">Wake</button>
          </div>
        </div>`)
    ].join("");

    body.innerHTML = `
      ${tabBarHtml}
      <div class="alerts-pref-bar">
        <label class="alert-pref-chk"><input type="checkbox" id="prefHoldingsExit" ${prefs.holdingsRiskExit ? "checked" : ""} /> Holdings SL/T1</label>
        <label class="alert-pref-chk"><input type="checkbox" id="prefHoldingsNews" ${prefs.holdingsNewsRisk ? "checked" : ""} /> Holdings Risk News</label>
        <label class="alert-pref-chk"><input type="checkbox" id="prefWatchlistEntry" ${prefs.watchlistEntry ? "checked" : ""} /> Watchlist Entry Zone</label>
      </div>

      <div class="alerts-section-head">Triggered Price Alerts (${res.triggeredCustom.length})</div>
      ${triggeredHtml}

      ${autoHoldHtml ? `<div class="alerts-section-head" style="margin-top:12px;">Holdings Auto-Alerts (${res.autoHoldings.length})</div>${autoHoldHtml}` : ""}
      ${autoWatchHtml ? `<div class="alerts-section-head" style="margin-top:12px;">Watchlist Entry Alerts (${res.autoWatchlist.length})</div>${autoWatchHtml}` : ""}

      <details class="alerts-collapsible" style="margin-top:12px;"${res.triggeredCustom.length === 0 && !autoHoldHtml ? " open" : ""}>
        <summary>Armed Alerts (${res.activeCustom.length})</summary>
        <div style="margin-top:8px;">${armedHtml}</div>
      </details>

      ${totalSnoozed ? `
      <details class="alerts-collapsible" style="margin-top:10px;">
        <summary>Snoozed (${totalSnoozed})</summary>
        <div style="margin-top:8px;">${snoozedHtml}</div>
      </details>` : ""}

      <div class="alerts-section-head" style="margin-top:14px;">Quick Add Alert</div>
      <div class="alert-add-form">
        <input id="modalAlertSym" type="text" class="alert-sym-input" placeholder="SYMBOL" autocomplete="off" />
        <select id="modalAlertCond" class="alert-cond-select" aria-label="Condition">
          <option value="ABOVE">Above ≥</option>
          <option value="BELOW">Below ≤</option>
        </select>
        <input id="modalAlertPrice" type="number" step="0.05" min="0.05" class="alert-price-input" placeholder="Price ₹" />
        <select id="modalAlertRepeat" class="alert-cond-select" aria-label="Repeat">
          <option value="ONCE">Once</option>
          <option value="RECROSS">Re-Cross</option>
        </select>
        <input id="modalAlertNote" type="text" class="alert-note-input" placeholder="Action note" />
        <button type="button" id="modalAlertAddBtn" class="alert-mini-btn al-btn-save">+ Add</button>
      </div>
      <div class="alerts-footer-hint">Stored locally in your browser &amp; included in Portfolio Backup JSON.</div>
    `;

    body.querySelectorAll("[data-modal-tab]").forEach(btn => {
      btn.addEventListener("click", () => {
        alertsModalTab = btn.getAttribute("data-modal-tab") || "ALERTS";
        renderAlertsModal(res);
      });
    });

    body.querySelector("#prefHoldingsExit")?.addEventListener("change", e => saveAlertPrefs({ ...getAlertPrefs(), holdingsRiskExit: e.target.checked }));
    body.querySelector("#prefHoldingsNews")?.addEventListener("change", e => saveAlertPrefs({ ...getAlertPrefs(), holdingsNewsRisk: e.target.checked }));
    body.querySelector("#prefWatchlistEntry")?.addEventListener("change", e => saveAlertPrefs({ ...getAlertPrefs(), watchlistEntry: e.target.checked }));

    body.querySelector("#modalAlertAddBtn")?.addEventListener("click", () => {
      const sym = body.querySelector("#modalAlertSym")?.value;
      const cond = body.querySelector("#modalAlertCond")?.value || "ABOVE";
      const px = body.querySelector("#modalAlertPrice")?.value;
      const rep = body.querySelector("#modalAlertRepeat")?.value || "ONCE";
      const note = body.querySelector("#modalAlertNote")?.value || "";
      if (addAlert({ symbol: sym, condition: cond, price: px, repeat: rep, note })) {
        renderAlertsModal();
      }
    });

    _bindAlertActions(body, () => renderAlertsModal());
  }

  function openAlertsModal() {
    if (typeof document === "undefined") return;
    const modal = document.getElementById("alertsModal");
    if (!modal) return;
    renderAlertsModal(evaluateAllAlerts());
    modal.classList.add("open");
  }

  function closeAlertsModal() {
    adjustOpenAlertId = null;
    if (typeof document === "undefined") return;
    document.getElementById("alertsModal")?.classList.remove("open");
  }

  function refreshAlertsUI() {
    const res = evaluateAllAlerts();
    updateHeaderBell(res);
    if (typeof document !== "undefined" && document.getElementById("alertsModal")?.classList.contains("open")) {
      renderAlertsModal(res);
    }
    return res;
  }

  /* ==========================================================
     Sync-Ready Backup / Restore API
     ========================================================== */
  function exportState() {
    return {
      notes: getAllNotes(),
      alerts: getAlerts(),
      autoSnoozes: getAutoSnoozes(),
      prefs: getAlertPrefs()
    };
  }

  function importState(data) {
    if (!data || typeof data !== "object") return;
    if (data.notes && typeof data.notes === "object" && !Array.isArray(data.notes)) {
      _setStorage(NOTES_KEY, data.notes);
    }
    if (Array.isArray(data.alerts)) {
      _saveAlerts(data.alerts);
    }
    if (data.autoSnoozes && typeof data.autoSnoozes === "object" && !Array.isArray(data.autoSnoozes)) {
      _setStorage(AUTO_SNOOZES_KEY, data.autoSnoozes);
    }
    if (data.prefs && typeof data.prefs === "object") {
      _setStorage(ALERT_PREFS_KEY, { ...DEFAULT_PREFS, ...data.prefs });
    }
    refreshAlertsUI();
    _notify();
  }

  function _tsMs(obj) {
    const t = obj && obj.updatedAt ? Date.parse(obj.updatedAt) : 0;
    return isNaN(t) ? 0 : t;
  }

  function mergeState(data) {
    if (!data || typeof data !== "object") return;
    if (data.notes && typeof data.notes === "object" && !Array.isArray(data.notes)) {
      const mergedNotes = { ...getAllNotes() };
      Object.entries(data.notes).forEach(([rawSym, inc]) => {
        const sym = _cleanSym(rawSym);
        if (!sym || !inc || typeof inc !== "object") return;
        const cur = mergedNotes[sym];
        if (!cur || _tsMs(inc) >= _tsMs(cur)) {
          mergedNotes[sym] = inc;
        }
      });
      _setStorage(NOTES_KEY, mergedNotes);
    }
    if (Array.isArray(data.alerts)) {
      const byKey = new Map();
      const putAlert = a => {
        if (!a || !a.symbol) return;
        const key = a.id || `${_cleanSym(a.symbol)}|${a.condition}|${Number(a.price).toFixed(2)}`;
        const cur = byKey.get(key);
        if (!cur || _tsMs(a) >= _tsMs(cur)) {
          byKey.set(key, a);
        }
      };
      getAlerts().forEach(putAlert);
      data.alerts.forEach(putAlert);
      const mergedAlerts = [...byKey.values()].sort((a, b) => _tsMs(b) - _tsMs(a));
      _saveAlerts(mergedAlerts);
    }
    if (data.autoSnoozes && typeof data.autoSnoozes === "object" && !Array.isArray(data.autoSnoozes)) {
      const mergedSnoozes = { ...getAutoSnoozes() };
      Object.entries(data.autoSnoozes).forEach(([k, inc]) => {
        if (!k || !inc || typeof inc !== "object") return;
        const cur = mergedSnoozes[k];
        if (!cur || _tsMs(inc) >= _tsMs(cur)) {
          mergedSnoozes[k] = inc;
        }
      });
      _setStorage(AUTO_SNOOZES_KEY, mergedSnoozes);
    }
    if (data.prefs && typeof data.prefs === "object") {
      _setStorage(ALERT_PREFS_KEY, { ...getAlertPrefs(), ...data.prefs });
    }
    refreshAlertsUI();
    _notify();
  }

  const UserState = {
    NOTE_TAGS,
    getAllNotes,
    getNote,
    hasNote,
    matchesNoteQuery,
    saveNote,
    deleteNote,
    getAlerts,
    addAlert,
    updateAlertPrice,
    snoozeAlert,
    wakeAlert,
    dismissAlert,
    deleteAlert,
    getAutoSnoozes,
    snoozeAutoAlert,
    wakeAutoAlert,
    getAlertPrefs,
    saveAlertPrefs,
    evaluateAllAlerts,
    getInlineBadgesHtml,
    updateHeaderBell,
    renderDrawerNotesAlertsHtml,
    bindDrawerNotesAlerts,
    renderAlertsModal,
    openAlertsModal,
    closeAlertsModal,
    refreshAlertsUI,
    setContextProvider,
    subscribe,
    markModified,
    markBackedUp,
    getBackupStatus,
    updateBackupDirtyIndicator,
    exportState,
    importState,
    mergeState
  };

  global.UserState = UserState;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = UserState;
  }
})(typeof window !== "undefined" ? window : globalThis);
