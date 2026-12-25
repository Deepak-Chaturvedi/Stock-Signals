// sw.js — Network-First Service Worker for StockSignals PWA (UI + Tabulator CDN)

const CACHE_NAME = "stock-signals-ui-v89";
const CDN_CACHE_NAME = "stock-signals-cdn-v1";
const STATIC_ASSETS = [
  "./",
  "./index.html",
  "./style.css",
  "./db.js",
  "./queries.js",
  "./portfolio.js",
  "./user_state.js",
  "./script.js",
  "./news.js",
  "./recommendations.js",
  "./manifest.json",
  "./icon.svg",
  "./icons/icon-192.png",
  "./icons/icon-512.png",
  "./icons/apple-touch-icon.png"
];

self.addEventListener("install", event => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(cache => cache.addAll(STATIC_ASSETS)).catch(() => {})
  );
});

self.addEventListener("message", event => {
  if (event.data && event.data.type === "SKIP_WAITING") {
    self.skipWaiting();
  }
});

self.addEventListener("activate", event => {
  event.waitUntil(
    caches.keys().then(keys =>
      Promise.all(
        keys
          .filter(k => k !== CACHE_NAME && k !== CDN_CACHE_NAME)
          .map(k => caches.delete(k))
      )
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", event => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = req.url;

  // Never intercept stocks.db
  if (url.includes("stocks.db")) {
    return;
  }

  // Cache-first for Tabulator & SheetJS CDN assets so Signals & Excel import work offline
  if (
    url.startsWith("https://unpkg.com/tabulator-tables@")
    || url.startsWith("https://cdn.sheetjs.com/")
    || url.startsWith("https://unpkg.com/xlsx@")
  ) {
    event.respondWith(
      caches.open(CDN_CACHE_NAME).then(async cache => {
        const cached = await cache.match(req);
        const networkFetch = fetch(req)
          .then(res => {
            if (res && (res.status === 200 || res.type === "opaque")) {
              cache.put(req, res.clone()).catch(() => {});
            }
            return res;
          })
          .catch(() => null);
        return cached || (await networkFetch);
      })
    );
    return;
  }

  // Ignore other third-party origins (TradingView, favicons, etc.)
  if (!url.startsWith(self.location.origin)) {
    return;
  }

  // Network-first for same-origin assets with ignoreSearch fallback for versioned URLs
  event.respondWith(
    fetch(req)
      .then(res => {
        if (res && res.status === 200) {
          const clone = res.clone();
          caches.open(CACHE_NAME).then(c => c.put(req, clone)).catch(() => {});
        }
        return res;
      })
      .catch(async () => {
        const exact = await caches.match(req);
        if (exact) return exact;
        return caches.match(req, { ignoreSearch: true });
      })
  );
});
