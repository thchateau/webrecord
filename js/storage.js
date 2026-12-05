// Stockage local des captures (IndexedDB) et export ZIP.
/* global JSZip */

const DB_NAME = 'webrecord';
const STORE = 'captures';

function openDb() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const s = req.result.createObjectStore(STORE, { keyPath: 'filename' });
      s.createIndex('t', 'meta.t');
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

let dbPromise;
const db = () => (dbPromise ??= openDb());

function tx(mode, fn) {
  return db().then((d) => new Promise((resolve, reject) => {
    const t = d.transaction(STORE, mode);
    const r = fn(t.objectStore(STORE));
    t.oncomplete = () => resolve(r?.result);
    t.onerror = () => reject(t.error);
    t.onabort = () => reject(t.error || new Error('Transaction annulée (quota dépassé ?)'));
  }));
}

export async function requestPersistence() {
  try { return await navigator.storage?.persist?.(); } catch { return false; }
}

export const saveCapture = (rec) => tx('readwrite', (s) => s.put(rec));
export const countCaptures = () => tx('readonly', (s) => s.count());
export const clearCaptures = () => tx('readwrite', (s) => s.clear());
export const allCaptures = () => tx('readonly', (s) => s.index('t').getAll());

export async function storageEstimate() {
  try {
    const e = await navigator.storage.estimate();
    return { usage: e.usage, quota: e.quota };
  } catch { return null; }
}

const CSV_COLS = ['filename', 'time_iso', 'lat', 'lon', 'alt', 'accuracy_m', 'speed_mps', 'heading_deg',
  'fix_age_ms', 'extrapolated', 'odometer_m', 'n_persons', 'n_vehicles', 'n_boxes', 'n_ignored', 'infer_ms', 'width', 'height', 'anonymized'];

function csvCell(v) {
  if (v == null) return '';
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : v.toFixed(v > 1000 || v < -1000 ? 3 : 7).replace(/0+$/, '').replace(/\.$/, '');
  const s = String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

function rowOf(r) {
  const m = r.meta;
  return [r.filename, new Date(m.t).toISOString(), m.lat, m.lon, m.alt, m.accuracy, m.speed, m.heading,
    Math.round(m.fixAge), m.extrapolated, Math.round(m.odometer * 10) / 10, m.nPersons, m.nVehicles, m.nBoxes, m.nIgnored ?? 0,
    Math.round(m.inferMs), m.width, m.height, m.anonymized];
}

function featureOf(r) {
  const { lat, lon, alt, ...props } = r.meta;
  return {
    type: 'Feature',
    geometry: { type: 'Point', coordinates: alt != null ? [lon, lat, alt] : [lon, lat] },
    properties: { filename: `images/${r.filename}`, time: new Date(r.meta.t).toISOString(), ...props },
  };
}

// Octets qu'ajoute une image au ZIP (sans compression) : l'image, ses en-têtes ZIP
// (local + répertoire central, ~ 2 × (46 + nom)) et ses lignes CSV et GeoJSON.
const sizeInZip = (r) => r.blob.size + 2 * (46 + 7 + r.filename.length) + 2 * JSON.stringify(r.meta).length + 400;

/**
 * Découpe les captures (ordre chronologique) en parts d'au plus `maxBytes` octets
 * (0 : une seule part). Chaque part contient ses images, son CSV et son GeoJSON :
 * elle se lit seule. Ne lit pas les images (les Blob IndexedDB sont des références).
 */
export async function planExport(maxBytes = 0) {
  const recs = await allCaptures();
  if (!recs.length) throw new Error('Aucune image à exporter');
  const parts = [];
  let cur = [];
  let size = 0;
  for (const r of recs) {
    const n = sizeInZip(r);
    if (maxBytes > 0 && cur.length && size + n > maxBytes) { parts.push(cur); cur = []; size = 0; }
    cur.push(r);
    size += n;
  }
  parts.push(cur);
  const stamp = new Date(recs[0].meta.t).toISOString().slice(0, 19).replace(/[:T]/g, '-');
  return { parts, stamp, count: recs.length };
}

/** Construit le ZIP de la part `i` du plan : images/, captures.csv, captures.geojson. */
export async function buildZipPart(plan, i, onProgress) {
  const recs = plan.parts[i];
  const zip = new JSZip();
  const img = zip.folder('images');
  const lines = [CSV_COLS.join(',')];
  const features = [];
  for (const r of recs) {
    img.file(r.filename, r.blob);
    lines.push(rowOf(r).map(csvCell).join(','));
    features.push(featureOf(r));
  }
  zip.file('captures.csv', lines.join('\n') + '\n');
  zip.file('captures.geojson', JSON.stringify({ type: 'FeatureCollection', features }, null, 1));
  const blob = await zip.generateAsync({ type: 'blob', compression: 'STORE' },
    (m) => onProgress?.(m.percent));
  const n = plan.parts.length;
  const pad = (k) => String(k).padStart(String(n).length, '0');
  const part = n > 1 ? `_part${pad(i + 1)}de${n}` : '';
  return { blob, name: `webrecord_${plan.stamp}${part}_${recs.length}img.zip`, count: recs.length };
}

/** Un seul ZIP avec toutes les captures. */
export async function buildZip(onProgress) {
  return buildZipPart(await planExport(0), 0, onProgress);
}
