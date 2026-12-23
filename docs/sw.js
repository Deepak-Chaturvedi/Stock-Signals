// sw.js — Lightweight Network-First Service Worker for Static UI Assets

const CACHE_NAME = "stock-signals-ui-v62";
const STATIC_ASSETS = [
  "./",
  "./index.html",
  "./style.css",
  "./db.js",
  "./queries.js",
  "./portfolio.js",
  "./script.js",
  "./news.js",
  "./recommendations.js",
  "./manifest.json",
  "./icon.svg"
];

self.addEventListener("install", event => {
  event.waitUntil(
    caches.open(CACHE_NAME).then(cache => cache.addAll(STATIC_ASSETS)).catch(() => {})
  );
  self.skipWaiting();
});

self.addEventListener("activate", event => {
  event.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(k => k !== CACHE_NAME).map(k => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", event => {
  const req = event.request;
  if (req.method !== "GET") return;
  const url = req.url;

  // Never intercept stocks.db or external CDN calls
  if (url.includes("stocks.db") || !url.startsWith(self.location.origin)) {
    return;
  }

  event.respondWith(
    fetch(req)
      .then(res => {
        if (res && res.status === 200) {
          const clone = res.clone();
          caches.open(CACHE_NAME).then(c => c.put(req, clone)).catch(() => {});
        }
        return res;
      })
      .catch(() => caches.match(req))
  );
});
