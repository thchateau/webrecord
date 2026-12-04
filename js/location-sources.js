// Sources de position : GPS réel, rejeu GPX, trajet synthétique.
// Toutes émettent des mesures {lat, lon, alt, accuracy, speed, heading, t}
// via le callback onFix. Les sources de rejeu échantillonnent à 1 Hz pour
// reproduire le comportement d'un vrai GPS de téléphone.
import { offset, haversine, bearing } from './geo.js';

/** GPS de l'appareil (navigator.geolocation). Horloge : Date.now(). */
export class DeviceGpsSource {
  constructor() { this.watchId = null; this.label = 'GPS appareil'; }

  start(onFix, onError) {
    if (!('geolocation' in navigator)) throw new Error('Géolocalisation non disponible');
    this.watchId = navigator.geolocation.watchPosition(
      (p) => onFix({
        lat: p.coords.latitude,
        lon: p.coords.longitude,
        alt: p.coords.altitude,
        accuracy: p.coords.accuracy,
        speed: p.coords.speed,
        heading: p.coords.heading,
        t: p.timestamp,
      }),
      (e) => onError?.(e),
      { enableHighAccuracy: true, maximumAge: 0, timeout: 15000 },
    );
  }

  poll() { /* événementiel */ }

  stop() {
    if (this.watchId != null) navigator.geolocation.clearWatch(this.watchId);
    this.watchId = null;
  }
}

/** Base des sources rejouées : émet une mesure par seconde de temps « trajet ». */
class SampledSource {
  constructor(periodMs = 1000) { this.periodMs = periodMs; this.lastEmit = -Infinity; }
  start(onFix) { this.onFix = onFix; this.lastEmit = -Infinity; }
  poll(t) {
    if (t - this.lastEmit < this.periodMs) return;
    const fix = this.sample(t);
    if (fix) { this.lastEmit = t; this.onFix(fix); }
  }
  stop() { this.onFix = null; }
}

/** Trajet synthétique : cercle de 300 m autour d'un point, vitesse constante. */
export class SyntheticSource extends SampledSource {
  constructor({ center = { lat: 45.7772, lon: 3.0819 }, radius = 300, speedKmh = 50, t0 = Date.now() } = {}) {
    super();
    this.center = center; this.radius = radius; this.speed = speedKmh / 3.6; this.t0 = t0;
    this.label = `Synthétique ${speedKmh} km/h`;
  }
  sample(t) {
    const ang = (this.speed * (t - this.t0) / 1000) / this.radius; // radians parcourus
    const brg = (ang * 180 / Math.PI) % 360;                     // position angulaire sur le cercle
    const p = offset(this.center, this.radius, brg);
    // Bruit GPS réaliste (~3 m)
    const noise = offset(p, Math.random() * 3, Math.random() * 360);
    return { ...noise, alt: 400, accuracy: 4 + Math.random() * 2, speed: this.speed, heading: (brg + 90) % 360, t };
  }
}

/** Analyse un fichier GPX : renvoie [{lat, lon, alt, t}] trié par temps. */
export function parseGpx(text) {
  const doc = new DOMParser().parseFromString(text, 'application/xml');
  if (doc.querySelector('parsererror')) throw new Error('GPX illisible');
  const pts = [...doc.getElementsByTagName('trkpt'), ...doc.getElementsByTagName('rtept')];
  const out = [];
  for (const el of pts) {
    const time = el.getElementsByTagName('time')[0]?.textContent;
    const ele = el.getElementsByTagName('ele')[0]?.textContent;
    const t = time ? Date.parse(time) : NaN;
    if (Number.isNaN(t)) continue;
    out.push({ lat: +el.getAttribute('lat'), lon: +el.getAttribute('lon'), alt: ele != null ? +ele : null, t });
  }
  if (out.length < 2) throw new Error('Le GPX doit contenir au moins 2 points horodatés');
  out.sort((a, b) => a.t - b.t);
  return out;
}

/** Rejeu d'une trace GPX, interpolée linéairement au temps demandé. */
export class GpxReplaySource extends SampledSource {
  constructor(points) {
    super();
    this.pts = points; this.i = 0;
    this.label = `GPX (${points.length} pts)`;
  }
  get startTime() { return this.pts[0].t; }
  get endTime() { return this.pts[this.pts.length - 1].t; }

  sample(t) {
    const p = this.pts;
    if (t < p[0].t || t > p[p.length - 1].t) return null;
    if (this.i >= p.length - 1 || p[this.i].t > t) this.i = 0;
    while (this.i < p.length - 2 && p[this.i + 1].t < t) this.i++;
    const a = p[this.i], b = p[this.i + 1];
    const k = b.t > a.t ? (t - a.t) / (b.t - a.t) : 0;
    const d = haversine(a, b), dt = (b.t - a.t) / 1000;
    return {
      lat: a.lat + (b.lat - a.lat) * k,
      lon: a.lon + (b.lon - a.lon) * k,
      alt: a.alt != null && b.alt != null ? a.alt + (b.alt - a.alt) * k : a.alt,
      accuracy: 5,
      speed: dt > 0 ? d / dt : 0,
      heading: d > 0.2 ? bearing(a, b) : null,
      t,
    };
  }
}

// ---- Horloges : « temps trajet » en ms, partagé par la position et les images ----

export const realClock = { now: () => Date.now(), label: 'temps réel' };

/** Temps accéléré (rejeu sans vidéo). */
export function scaledClock(t0, speed) {
  const p0 = performance.now();
  return { now: () => t0 + (performance.now() - p0) * speed, label: `rejeu ×${speed}` };
}

/** Horloge pilotée par la lecture d'une vidéo. */
export function videoClock(video, t0) {
  return { now: () => t0 + video.currentTime * 1000, label: 'temps vidéo' };
}
