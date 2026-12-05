// Service worker : fonctionnement hors-ligne une fois l'appli ouverte une première fois.
// - fichiers de l'appli : réseau d'abord (mises à jour immédiates), cache en secours ;
// - modèles ONNX et bibliothèques CDN (versions figées) : cache d'abord.
const VERSION = 'webrecord-v3';
const SHELL = [
  './', 'index.html', 'css/app.css', 'manifest.webmanifest', 'icons/icon.svg',
  'js/app.js', 'js/geo.js', 'js/location-sources.js', 'js/frame-sources.js',
  'js/detector.js', 'js/blur.js', 'js/exif.js', 'js/storage.js',
];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(VERSION).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys()
    .then((keys) => Promise.all(keys.filter((k) => k !== VERSION).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});

self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  const immutable = url.hostname === 'cdn.jsdelivr.net' || url.pathname.endsWith('.onnx');
  e.respondWith(immutable ? cacheFirst(req) : networkFirst(req));
});

async function cacheFirst(req) {
  const hit = await caches.match(req);
  if (hit) return hit;
  const res = await fetch(req);
  if (res.ok) (await caches.open(VERSION)).put(req, res.clone());
  return res;
}

async function networkFirst(req) {
  try {
    const res = await fetch(req);
    if (res.ok && new URL(req.url).origin === location.origin) (await caches.open(VERSION)).put(req, res.clone());
    return res;
  } catch {
    const hit = await caches.match(req);
    if (hit) return hit;
    throw new Error('Hors-ligne');
  }
}
