// Outils géographiques : distances, déplacements locaux, estimation de position.

const R = 6371008.8; // rayon terrestre moyen (m)
const toRad = (d) => (d * Math.PI) / 180;
const toDeg = (r) => (r * 180) / Math.PI;

/** Distance haversine en mètres. */
export function haversine(a, b) {
  const dLat = toRad(b.lat - a.lat);
  const dLon = toRad(b.lon - a.lon);
  const s = Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(a.lat)) * Math.cos(toRad(b.lat)) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(s)));
}

/** Cap (degrés, 0 = nord, sens horaire) de a vers b. */
export function bearing(a, b) {
  const y = Math.sin(toRad(b.lon - a.lon)) * Math.cos(toRad(b.lat));
  const x = Math.cos(toRad(a.lat)) * Math.sin(toRad(b.lat)) -
    Math.sin(toRad(a.lat)) * Math.cos(toRad(b.lat)) * Math.cos(toRad(b.lon - a.lon));
  return (toDeg(Math.atan2(y, x)) + 360) % 360;
}

/** Déplace un point de `dist` mètres selon `headingDeg` (approximation plane locale). */
export function offset(p, dist, headingDeg) {
  const h = toRad(headingDeg);
  const dN = dist * Math.cos(h);
  const dE = dist * Math.sin(h);
  return {
    lat: p.lat + toDeg(dN / R),
    lon: p.lon + toDeg(dE / (R * Math.cos(toRad(p.lat)))),
  };
}

/**
 * Estime la position courante entre deux mesures GPS (~1 Hz) par extrapolation
 * à vitesse et cap constants. Indispensable à vitesse élevée : à 90 km/h, deux
 * mesures sont espacées de 25 m, plus que l'intervalle de capture.
 */
export class PositionEstimator {
  constructor({ maxAccuracy = 30, maxExtrapolationMs = 2000 } = {}) {
    this.maxAccuracy = maxAccuracy;
    this.maxExtrapolationMs = maxExtrapolationMs;
    this.last = null;
    this.prev = null;
    this.rejected = 0;
  }

  /** Ajoute une mesure {lat, lon, alt, accuracy, speed, heading, t}. Renvoie false si rejetée. */
  addFix(fix) {
    if (fix.accuracy != null && fix.accuracy > this.maxAccuracy) {
      this.rejected++;
      return false;
    }
    if (this.last && fix.t <= this.last.t) return false;
    const f = { ...fix };
    // Vitesse/cap absents (navigateur de bureau, certains GPS) : on les déduit des deux dernières mesures.
    if (this.last && (f.speed == null || Number.isNaN(f.speed))) {
      const dt = (f.t - this.last.t) / 1000;
      const d = haversine(this.last, f);
      f.speed = dt > 0 ? d / dt : 0;
      f.speedDerived = true;
    }
    if (this.last && (f.heading == null || Number.isNaN(f.heading))) {
      f.heading = haversine(this.last, f) > 0.5 ? bearing(this.last, f) : (this.last.heading ?? 0);
    }
    this.prev = this.last;
    this.last = f;
    return true;
  }

  /** Position estimée à l'instant t (ms, même horloge que les mesures). */
  predict(t) {
    const f = this.last;
    if (!f) return null;
    const age = t - f.t;
    const dtMs = Math.max(0, Math.min(age, this.maxExtrapolationMs));
    const speed = f.speed ?? 0;
    let pos = { lat: f.lat, lon: f.lon };
    if (speed > 0.3 && f.heading != null && dtMs > 0) {
      pos = offset(f, speed * dtMs / 1000, f.heading);
    }
    return {
      ...pos,
      alt: f.alt ?? null,
      accuracy: f.accuracy ?? null,
      speed,
      heading: f.heading ?? null,
      t,
      fixT: f.t,
      fixAge: age,
      extrapolated: dtMs > 0 && speed > 0.3,
      stale: age > this.maxExtrapolationMs,
    };
  }
}

/**
 * Déclencheur à la distance : cumule la distance parcourue entre estimations
 * successives et déclenche tous les `interval` mètres.
 */
export class DistanceTrigger {
  constructor(interval = 20, { minSpeed = 0.7 } = {}) {
    this.interval = interval;
    this.minSpeed = minSpeed;
    this.reset();
  }

  reset() {
    this.acc = 0;        // distance depuis la dernière capture
    this.odometer = 0;   // distance totale
    this.lastPos = null;
    this.armedFirst = true; // première image dès la première position valide
  }

  /** Met à jour avec une estimation ; renvoie true s'il faut capturer. */
  update(est) {
    if (!est || est.stale) return false;
    if (this.lastPos) {
      // On intègre la vitesse plutôt que les écarts de position : le bruit GPS
      // (± quelques mètres à chaque mesure) gonflerait la distance à basse vitesse.
      // La vitesse Doppler du GPS est bien plus stable. dt borné pour les trous.
      const dt = Math.min(1, Math.max(0, (est.t - this.lastPos.t) / 1000));
      // Immobilité ignorée ; vitesses aberrantes (> 250 km/h) ignorées.
      if (est.speed >= this.minSpeed && est.speed < 70) {
        const d = est.speed * dt;
        this.acc += d;
        this.odometer += d;
      }
    }
    this.lastPos = { lat: est.lat, lon: est.lon, t: est.t };
    if (this.armedFirst) {
      this.armedFirst = false;
      return true;
    }
    return this.acc >= this.interval;
  }

  /** À appeler après une capture effective. */
  consumed() {
    // On garde le reliquat pour ne pas dériver, sauf si on a pris beaucoup de retard.
    this.acc = this.acc >= 2 * this.interval ? 0 : Math.max(0, this.acc - this.interval);
  }
}
