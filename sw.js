const CACHE_NAME = 'neuralese-observatory-pwa-v6.6.2';
const CORE_ASSETS = [
  './',
  './index.html',
  './manifest.webmanifest',
  './icon.svg',
  './academy/',
  './academy/index.html',
  './academy/app.mjs',
  './academy/content.mjs',
  './academy/runtime.mjs',
  './academy/experiments.mjs',
  './academy/styles.css',
  './academy/lab.html',
  './academy/manifest.webmanifest',
  './academy/icon-192.png',
  './academy/icon-512.png',
  './academy/appendix.html',
  './academy/appendix.mjs',
  './academy/reference.html',
  './academy/reference.mjs',
  './academy/claims-data.mjs'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(CORE_ASSETS)).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin) return;
  event.respondWith(
    caches.match(event.request).then((cached) => {
      const net = fetch(event.request).then((resp) => {
        if (resp && resp.status === 200) {
          const clone = resp.clone();
          caches.open(CACHE_NAME).then((c) => c.put(event.request, clone));
        }
        return resp;
      }).catch(() => cached);
      return cached || net;
    })
  );
});
