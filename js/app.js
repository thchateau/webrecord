// WebRecord : orchestration (réglages, boucle de déclenchement, pipeline de capture).
import { PositionEstimator, DistanceTrigger } from './geo.js';
import {
  DeviceGpsSource, SyntheticSource, GpxReplaySource, parseGpx,
  realClock, scaledClock, videoClock,
} from './location-sources.js';
import { CameraSource, VideoFileSource, SyntheticFrameSource } from './frame-sources.js';
import { YoloxDetector, COCO_LABELS } from './detector.js';
import { anonymize } from './blur.js';
import { encodeJpegWithGps } from './exif.js';
import {
  saveCapture, countCaptures, clearCaptures, planExport, buildZipPart, storageEstimate, requestPersistence,
} from './storage.js';

const $ = (id) => document.getElementById(id);
const VEHICLES = new Set([1, 2, 3, 5, 7]);
const MAX_QUEUE = 3;
const TICK_MS = 100;

// ---------------------------------------------------------------- journal / état
function log(msg) {
  const line = `${new Date().toLocaleTimeString()}  ${msg}`;
  console.log('[WebRecord]', msg);
  const el = $('log');
  el.textContent = (line + '\n' + el.textContent).slice(0, 20000);
}
function setStatus(text, on = false) {
  $('status').textContent = text;
  $('status').classList.toggle('on', on);
}

// ---------------------------------------------------------------- réglages
const CFG_IDS = ['cfgInterval', 'cfgMaxAcc', 'cfgModel', 'cfgScore', 'cfgBlurMode', 'cfgBlurStrength',
  'cfgMaxBox', 'cfgMargin', 'cfgQuality', 'cfgLocSrc', 'cfgFrameSrc', 'cfgOffset', 'cfgReplaySpeed', 'cfgSynthSpeed', 'cfgZipMB'];
const LS_KEY = 'webrecord.settings';

function loadSettings() {
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(LS_KEY) || '{}'); } catch { /* stockage indisponible */ }
  for (const id of CFG_IDS) if (saved[id] != null) $(id).value = saved[id];
  if (saved.classes) {
    document.querySelectorAll('[data-cls]').forEach((c) => { c.checked = saved.classes.includes(+c.dataset.cls); });
  }
}
function saveSettings() {
  const s = Object.fromEntries(CFG_IDS.map((id) => [id, $(id).value]));
  s.classes = [...document.querySelectorAll('[data-cls]:checked')].map((c) => +c.dataset.cls);
  try { localStorage.setItem(LS_KEY, JSON.stringify(s)); } catch { /* ignore */ }
}
function readConfig() {
  const [model, size] = $('cfgModel').value.split('|');
  return {
    interval: Math.max(1, +$('cfgInterval').value || 20),
    maxAcc: +$('cfgMaxAcc').value || 30,
    model, inputSize: +size,
    score: +$('cfgScore').value || 0.25,
    blurMode: $('cfgBlurMode').value,
    blurStrength: +$('cfgBlurStrength').value || 6,
    margin: (+$('cfgMargin').value || 0) / 100,
    maxBoxW: Math.min(1, (+$('cfgMaxBox').value || 60) / 100),
    quality: +$('cfgQuality').value || 0.9,
    locSrc: $('cfgLocSrc').value,
    frameSrc: $('cfgFrameSrc').value,
    offsetS: +$('cfgOffset').value || 0,
    replaySpeed: +$('cfgReplaySpeed').value || 1,
    synthSpeed: +$('cfgSynthSpeed').value || 50,
    noAI: $('cfgNoAI').checked,
    classes: new Set([...document.querySelectorAll('[data-cls]:checked')].map((c) => +c.dataset.cls)),
  };
}

// ---------------------------------------------------------------- détecteur
let detector = null;
async function ensureDetector(cfg) {
  const url = `models/${cfg.model}.onnx`;
  if (detector && detector.modelUrl === url) return detector;
  detector = null;
  setStatus('Chargement du modèle…');
  const d = new YoloxDetector({ modelUrl: url, inputSize: cfg.inputSize });
  await d.load(log);
  detector = d;
  return d;
}

// ---------------------------------------------------------------- session
let session = null;

async function start() {
  saveSettings();
  const cfg = readConfig();
  $('btnStart').disabled = true;
  let frames, loc;
  try {
    // 1. Modèle (obligatoire, sauf mode debug explicite)
    if (!cfg.noAI) {
      try {
        await ensureDetector(cfg);
      } catch (e) {
        throw new Error(`${e.message}\n→ Placez le fichier dans models/ (voir README) ou cochez le mode debug.`);
      }
    } else {
      log('⚠ Mode debug : les images NE SONT PAS floutées.');
    }

    // 2. Source d'images
    if (cfg.frameSrc === 'camera') frames = new CameraSource($('video'));
    else if (cfg.frameSrc === 'video') {
      const f = $('fileVideo').files[0];
      if (!f) throw new Error('Choisissez un fichier vidéo');
      frames = new VideoFileSource($('video'), f, cfg.replaySpeed);
    } else frames = new SyntheticFrameSource($('synthCanvas'), $('video'));
    await frames.start();
    log(`Images : ${frames.label}`);

    // 3. Source de position + horloge commune
    let clock;
    const useVideoClock = cfg.frameSrc === 'video';
    if (cfg.locSrc === 'gps') {
      if (useVideoClock) log('⚠ GPS réel + vidéo : positions non synchronisées avec la vidéo.');
      loc = new DeviceGpsSource();
      clock = realClock;
    } else if (cfg.locSrc === 'gpx') {
      const f = $('fileGpx').files[0];
      if (!f) throw new Error('Choisissez une trace GPX');
      const pts = parseGpx(await f.text());
      loc = new GpxReplaySource(pts);
      const t0 = loc.startTime + cfg.offsetS * 1000;
      clock = useVideoClock ? videoClock($('video'), t0) : scaledClock(t0, cfg.replaySpeed);
      log(`GPX : ${pts.length} points, ${new Date(loc.startTime).toISOString()} → ${((loc.endTime - loc.startTime) / 1000).toFixed(0)} s`);
    } else {
      const t0 = Date.now();
      clock = useVideoClock ? videoClock($('video'), t0) : scaledClock(t0, cfg.replaySpeed);
      loc = new SyntheticSource({ speedKmh: cfg.synthSpeed, t0 });
    }
    log(`Position : ${loc.label} (horloge ${clock.label})`);

    const estimator = new PositionEstimator({ maxAccuracy: cfg.maxAcc });
    const trigger = new DistanceTrigger(cfg.interval);
    session = {
      cfg, frames, loc, clock, estimator, trigger,
      queue: [], busy: false, count: 0, skipped: 0, lastEst: null,
      seq: (await countCaptures()) + 1,
    };

    loc.start(
      (fix) => { if (!estimator.addFix(fix)) log(`Position rejetée (±${Math.round(fix.accuracy)} m)`); },
      (err) => log(`GPS : ${err.message} (code ${err.code})`),
    );

    await acquireWakeLock();
    requestPersistence().then((p) => p && log('Stockage persistant accordé'));
    session.timer = setInterval(tick, TICK_MS);

    $('hudInterval').textContent = cfg.interval;
    $('btnStart').hidden = true;
    $('btnStop').hidden = false;
    setStatus(cfg.noAI ? '● REC (sans IA)' : '● REC', true);
    log(`Démarré : une image tous les ${cfg.interval} m${detector ? ` — YOLOX ${detector.backend}` : ''}`);
  } catch (e) {
    log(`Erreur : ${e.message}`);
    alert(e.message);
    if (!session) { loc?.stop(); frames?.stop(); }
    await stop(true);
  } finally {
    $('btnStart').disabled = false;
  }
}

async function stop(silent = false) {
  const s = session;
  session = null;
  if (s) {
    clearInterval(s.timer);
    s.loc?.stop();
    s.frames?.stop();
    if (!silent) log(`Arrêté : ${s.count} images, ${Math.round(s.trigger.odometer)} m parcourus, ${s.skipped} déclenchements perdus`);
  }
  releaseWakeLock();
  $('btnStart').hidden = false;
  $('btnStop').hidden = true;
  setStatus('Prêt');
  refreshStoreInfo();
}

function tick() {
  const s = session;
  if (!s) return;
  if (s.frames.ended) { log('Fin de la vidéo'); stop(); return; }
  const t = s.clock.now();
  s.loc.poll(t);
  const est = s.estimator.predict(t);
  s.lastEst = est;
  updateHud(s, est);

  if (!s.trigger.update(est)) return;
  if (s.queue.length >= MAX_QUEUE) {
    s.skipped++;
    s.trigger.consumed();
    log('⚠ Traitement trop lent : image sautée');
    return;
  }
  // Copie immédiate de l'image : la position correspond à cet instant.
  const frame = s.frames.grab();
  s.queue.push({ frame, est: { ...est }, odometer: s.trigger.odometer, seq: s.seq++ });
  s.trigger.consumed();
  processQueue(s);
}

async function processQueue(s) {
  if (s.busy) return;
  s.busy = true;
  try {
    while (s.queue.length) {
      const item = s.queue.shift();
      try {
        await processOne(s, item);
      } catch (e) {
        if (isQuotaError(e)) {
          log('⛔ Stockage plein : enregistrement arrêté. Exporter puis effacer les images pour continuer.');
          s.queue.length = 0;
          await stop();
          alert('Stockage du navigateur plein : enregistrement arrêté.\n' +
            'Exporter les images (ZIP) puis les effacer pour libérer de la place.');
          return;
        }
        log(`Erreur de traitement : ${e.message}`);
      } finally {
        item.frame.width = item.frame.height = 0; // libère l'image non floutée
      }
    }
  } finally {
    s.busy = false;
  }
}

async function processOne(s, { frame, est, odometer, seq }) {
  const { cfg } = s;
  let boxes = [];
  let ignored = [];
  let inferMs = 0;
  if (!cfg.noAI) {
    const t0 = performance.now();
    const all = await detector.detect(frame, { scoreThr: cfg.score, classes: cfg.classes });
    inferMs = performance.now() - t0;
    // Zones trop larges : en général le capot / tableau de bord du véhicule porteur
    // ou un faux positif couvrant toute la scène. On ne les floute pas.
    const maxW = cfg.maxBoxW * frame.width;
    for (const b of all) (b.x2 - b.x1 > maxW ? ignored : boxes).push(b);
    if (ignored.length) {
      log(`${ignored.length} zone(s) ignorée(s) car trop larges : ` + ignored.map((b) =>
        `${COCO_LABELS[b.cls] ?? b.cls} ${Math.round((b.x2 - b.x1) / frame.width * 100)} % (score ${b.score.toFixed(2)})`).join(', '));
    }
    anonymize(frame, boxes, { mode: cfg.blurMode, strength: cfg.blurStrength, margin: cfg.margin });
  }
  const nPersons = boxes.filter((b) => b.cls === 0).length;
  const nVehicles = boxes.filter((b) => VEHICLES.has(b.cls)).length;
  const blob = encodeJpegWithGps(frame, est, {
    quality: cfg.quality,
    description: cfg.noAI ? 'WebRecord NON ANONYMISEE' : `WebRecord anonymisee: ${boxes.length} zones`,
  });
  const stamp = new Date(est.t).toISOString().replace(/[-:]/g, '').replace('T', '_').slice(0, 15);
  const filename = `IMG_${stamp}_${String(seq).padStart(5, '0')}.jpg`;
  const meta = {
    t: est.t, lat: est.lat, lon: est.lon, alt: est.alt, accuracy: est.accuracy,
    speed: est.speed, heading: est.heading, fixAge: est.fixAge, extrapolated: est.extrapolated,
    odometer, nPersons, nVehicles, nBoxes: boxes.length, nIgnored: ignored.length, inferMs,
    width: frame.width, height: frame.height, anonymized: !cfg.noAI,
    boxes: boxes.map(boxMeta),
    ignoredBoxes: ignored.map(boxMeta),
  };
  await saveCapture({ filename, blob, meta });
  s.count++;
  showLast(blob, filename, meta);
}

function isQuotaError(e) {
  return e?.name === 'QuotaExceededError' || /quota/i.test(e?.message ?? '');
}

function boxMeta(b) {
  return { cls: COCO_LABELS[b.cls] ?? b.cls, score: +b.score.toFixed(3), box: [b.x1, b.y1, b.x2, b.y2].map(Math.round) };
}

// ---------------------------------------------------------------- affichage
function updateHud(s, est) {
  $('hudCount').textContent = s.count;
  $('hudDist').textContent = Math.round(s.trigger.acc);
  $('hudSpeed').textContent = est ? Math.round(est.speed * 3.6) : '–';
  $('hudAcc').textContent = est?.accuracy != null ? Math.round(est.accuracy) : '–';
  if (!est) setStatus('● REC – attente GPS', true);
  else if (est.stale) setStatus('● REC – GPS perdu', true);
  else setStatus(s.cfg.noAI ? '● REC (sans IA)' : '● REC', true);
}

let lastUrl;
function showLast(blob, filename, m) {
  if (lastUrl) URL.revokeObjectURL(lastUrl);
  lastUrl = URL.createObjectURL(blob);
  $('lastImg').src = lastUrl;
  $('lastMeta').textContent = [
    filename,
    `${m.lat.toFixed(6)}, ${m.lon.toFixed(6)}  ±${m.accuracy != null ? Math.round(m.accuracy) : '?'} m`,
    `${(m.speed * 3.6).toFixed(0)} km/h, cap ${m.heading != null ? Math.round(m.heading) + '°' : '–'}`,
    `${m.extrapolated ? 'extrapolée' : 'mesurée'} (mesure il y a ${Math.round(m.fixAge)} ms)`,
    `odomètre ${Math.round(m.odometer)} m`,
    m.anonymized
      ? `${m.nPersons} personne(s), ${m.nVehicles} véhicule(s) floutés — ${Math.round(m.inferMs)} ms` +
        (m.nIgnored ? `\n${m.nIgnored} zone(s) trop large(s) ignorée(s)` : '')
      : '⚠ NON floutée (mode debug)',
    `${m.width}×${m.height}, ${(blob.size / 1024).toFixed(0)} Ko`,
  ].join('\n');
}

async function refreshStoreInfo() {
  try {
    const n = await countCaptures();
    const e = await storageEstimate();
    $('storeInfo').textContent = `${n} image(s) en mémoire` +
      (e ? ` — ${(e.usage / 1e6).toFixed(1)} Mo utilisés sur ~${(e.quota / 1e9).toFixed(1)} Go` : '');
  } catch (err) {
    $('storeInfo').textContent = `Stockage indisponible : ${err.message}`;
  }
}

// ---------------------------------------------------------------- export
// Export en parts d'au plus cfgZipMB Mo : chaque ZIP est construit en mémoire puis
// libéré avant le suivant, ce qui permet d'exporter des sessions de plusieurs Go.
let exporting = false;

/** Attend un appui sur « Partie suivante » (le partage exige un geste de l'utilisateur). */
function waitNextPart(label) {
  $('btnNextPart').textContent = label;
  $('partRow').hidden = false;
  return new Promise((resolve) => {
    const done = (ok) => () => {
      $('partRow').hidden = true;
      $('btnNextPart').onclick = $('btnCancelParts').onclick = null;
      resolve(ok);
    };
    $('btnNextPart').onclick = done(true);
    $('btnCancelParts').onclick = done(false);
  });
}

function download(file) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(file);
  a.download = file.name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  // Le téléchargement a démarré : on libère vite la part pour ne pas cumuler la mémoire.
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}

async function exportZip(share = false) {
  if (exporting) return;
  exporting = true;
  $('btnExport').disabled = $('btnShare').disabled = true;
  let done = 0;
  try {
    setStatus('Préparation du ZIP…');
    const maxMB = Math.max(0, +$('cfgZipMB').value || 0);
    const plan = await planExport(maxMB * 1e6);
    const n = plan.parts.length;
    if (n > 1) log(`Export en ${n} parties de ${maxMB} Mo max (${plan.count} images)`);
    if (share && !navigator.canShare?.({ files: [new File([''], 'test.zip', { type: 'application/zip' })] })) {
      throw new Error('Partage de fichiers non supporté par ce navigateur');
    }
    for (let i = 0; i < n; i++) {
      // Partage : chaque partie après la première demande un appui (geste utilisateur).
      if (share && i > 0 && !(await waitNextPart(`Partager la partie ${i + 1}/${n}`))) {
        log(`Export interrompu après ${done}/${n} parties`);
        break;
      }
      const tag = n > 1 ? ` ${i + 1}/${n}` : '';
      const { blob, name, count } = await buildZipPart(plan, i,
        (p) => setStatus(`ZIP${tag} ${Math.round(p)} %`));
      const file = new File([blob], name, { type: 'application/zip' });
      if (share) await navigator.share({ files: [file], title: name });
      else {
        download(file);
        if (i < n - 1) await new Promise((r) => setTimeout(r, 1500));
      }
      done++;
      log(`Export : ${name} (${count} images, ${(blob.size / 1e6).toFixed(1)} Mo)`);
    }
  } catch (e) {
    if (e.name !== 'AbortError') { log(`Export : ${e.message}`); alert(e.message); }
    else if (done) log(`Partage annulé après ${done} partie(s)`);
  } finally {
    $('partRow').hidden = true;
    exporting = false;
    $('btnExport').disabled = $('btnShare').disabled = false;
    setStatus(session ? '● REC' : 'Prêt', !!session);
  }
}

// ---------------------------------------------------------------- écran allumé
let wakeLock = null;
async function acquireWakeLock() {
  try {
    wakeLock = await navigator.wakeLock?.request('screen');
  } catch (e) { log(`Wake Lock indisponible : ${e.message}`); }
}
function releaseWakeLock() { wakeLock?.release().catch(() => {}); wakeLock = null; }

document.addEventListener('visibilitychange', () => {
  if (!session) return;
  if (document.hidden) log('⚠ Application en arrière-plan : capture et GPS suspendus par le navigateur');
  else { log('Retour au premier plan'); acquireWakeLock(); }
});

// ---------------------------------------------------------------- init
loadSettings();
document.querySelectorAll('input, select').forEach((el) => {
  if (el.type !== 'file' && el.id !== 'cfgNoAI') el.addEventListener('change', saveSettings);
});
$('cfgModel').addEventListener('change', () => { detector = null; });
$('btnStart').addEventListener('click', start);
$('btnStop').addEventListener('click', () => stop());
$('btnExport').addEventListener('click', () => exportZip(false));
$('btnShare').addEventListener('click', () => exportZip(true));
$('btnClear').addEventListener('click', async () => {
  const n = await countCaptures();
  if (!n || !confirm(`Effacer définitivement ${n} image(s) stockée(s) dans le navigateur ?`)) return;
  await clearCaptures();
  log(`${n} image(s) effacée(s)`);
  refreshStoreInfo();
});
$('hudInterval').textContent = $('cfgInterval').value;
refreshStoreInfo();
log(`Prêt. WebGPU : ${'gpu' in navigator ? 'oui' : 'non'} — contexte sécurisé : ${isSecureContext ? 'oui' : 'non (caméra/GPS bloqués)'}`);

if ('serviceWorker' in navigator && !['localhost', '127.0.0.1'].includes(location.hostname)) {
  navigator.serviceWorker.register('sw.js').catch((e) => log(`Service worker : ${e.message}`));
}
