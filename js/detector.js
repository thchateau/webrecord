// Détecteur YOLOX (export ONNX officiel) avec ONNX Runtime Web.
//
// Prétraitement identique à YOLOX/demo/ONNXRuntime : redimensionnement en
// conservant le ratio, image collée en haut à gauche, remplissage à 114,
// canaux BGR, valeurs 0–255 (pas de normalisation), format NCHW.
// Sortie : [1, N, 85] = (cx, cy, w, h, objectness, 80 scores de classes).
// Les ONNX officiels sont exportés sans décodage : on applique la grille
// (strides 8/16/32) nous-mêmes. Un export avec --decode_in_inference est
// détecté automatiquement.

/* global ort */

const ORT_VERSION = '1.20.1';
const STRIDES = [8, 16, 32];

export const COCO_LABELS = {
  0: 'personne', 1: 'vélo', 2: 'voiture', 3: 'moto', 5: 'bus', 7: 'camion',
};

export class YoloxDetector {
  constructor({ modelUrl, inputSize = 416 }) {
    this.modelUrl = modelUrl;
    this.size = inputSize;
    this.session = null;
    this.backend = null;
    this.decoded = null; // null = auto-détection au premier passage
    this.canvas = document.createElement('canvas');
    this.canvas.width = this.canvas.height = inputSize;
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    this.grid = buildGrid(inputSize);
  }

  async load(log = () => {}) {
    if (typeof ort === 'undefined') throw new Error('ONNX Runtime Web non chargé (hors-ligne ?)');
    ort.env.wasm.wasmPaths = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
    // Le multi-thread WASM exige l'isolation cross-origin, impossible sur GitHub Pages.
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

    const res = await fetch(this.modelUrl);
    if (!res.ok) throw new Error(`Modèle introuvable : ${this.modelUrl} (HTTP ${res.status})`);
    const bytes = new Uint8Array(await res.arrayBuffer());

    const candidates = [];
    if ('gpu' in navigator) candidates.push('webgpu');
    candidates.push('wasm');
    let lastErr;
    for (const ep of candidates) {
      try {
        this.session = await ort.InferenceSession.create(bytes, {
          executionProviders: [ep],
          graphOptimizationLevel: 'all',
        });
        this.backend = ep;
        break;
      } catch (e) {
        lastErr = e;
        log(`Backend ${ep} indisponible : ${e.message}`);
      }
    }
    if (!this.session) throw lastErr;
    this.inputName = this.session.inputNames[0];
    this.outputName = this.session.outputNames[0];
    // Préchauffage (compilation des shaders WebGPU)
    const t0 = performance.now();
    await this.run(new Float32Array(3 * this.size * this.size));
    log(`Modèle chargé (${this.backend}, ${(bytes.length / 1e6).toFixed(1)} Mo, préchauffage ${Math.round(performance.now() - t0)} ms)`);
  }

  async run(data) {
    const input = new ort.Tensor('float32', data, [1, 3, this.size, this.size]);
    const out = await this.session.run({ [this.inputName]: input });
    const t = out[this.outputName];
    const res = { data: t.data, dims: t.dims };
    input.dispose?.();
    t.dispose?.();
    return res;
  }

  /**
   * Détecte dans un canvas source. Renvoie des boîtes en pixels de la source :
   * [{x1, y1, x2, y2, score, cls}]
   */
  async detect(src, { scoreThr = 0.25, nmsThr = 0.45, classes = null } = {}) {
    const S = this.size;
    const W = src.width, H = src.height;
    const r = Math.min(S / W, S / H);
    const nw = Math.round(W * r), nh = Math.round(H * r);
    const ctx = this.ctx;
    ctx.fillStyle = 'rgb(114,114,114)';
    ctx.fillRect(0, 0, S, S);
    ctx.drawImage(src, 0, 0, nw, nh);
    const px = ctx.getImageData(0, 0, S, S).data;

    const plane = S * S;
    const input = new Float32Array(3 * plane);
    for (let i = 0, j = 0; i < plane; i++, j += 4) {
      input[i] = px[j + 2];             // B
      input[i + plane] = px[j + 1];     // G
      input[i + 2 * plane] = px[j];     // R
    }

    const { data, dims } = await this.run(input);
    const n = dims[1], k = dims[2];
    const nc = k - 5;
    if (this.decoded === null) this.decoded = looksDecoded(data, n, k);
    if (!this.decoded && n !== this.grid.length) {
      throw new Error(`Sortie inattendue (${n} ancres, ${this.grid.length} attendues) : vérifier la taille d'entrée du modèle`);
    }

    const boxes = [];
    for (let i = 0; i < n; i++) {
      const o = i * k;
      const obj = data[o + 4];
      if (obj < scoreThr) continue;
      let best = 0, cls = -1;
      for (let c = 0; c < nc; c++) {
        if (classes && !classes.has(c)) continue;
        const s = data[o + 5 + c];
        if (s > best) { best = s; cls = c; }
      }
      const score = obj * best;
      if (cls < 0 || score < scoreThr) continue;

      let cx = data[o], cy = data[o + 1], w = data[o + 2], h = data[o + 3];
      if (!this.decoded) {
        const g = this.grid[i];
        cx = (cx + g.x) * g.s; cy = (cy + g.y) * g.s;
        w = Math.exp(w) * g.s; h = Math.exp(h) * g.s;
      }
      boxes.push({
        x1: clamp((cx - w / 2) / r, 0, W), y1: clamp((cy - h / 2) / r, 0, H),
        x2: clamp((cx + w / 2) / r, 0, W), y2: clamp((cy + h / 2) / r, 0, H),
        score, cls,
      });
    }
    return nms(boxes, nmsThr);
  }
}

function buildGrid(size) {
  const g = [];
  for (const s of STRIDES) {
    const n = Math.floor(size / s);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) g.push({ x, y, s });
  }
  return g;
}

/** Sortie brute : w,h en log (valeurs ~[-3, 4]) ; décodée : pixels (≥ quelques unités). */
function looksDecoded(data, n, k) {
  const ws = [];
  const step = Math.max(1, Math.floor(n / 500));
  for (let i = 0; i < n; i += step) ws.push(data[i * k + 2]);
  ws.sort((a, b) => a - b);
  return ws[ws.length >> 1] > 6;
}

function clamp(v, a, b) { return Math.max(a, Math.min(b, v)); }

function iou(a, b) {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  const ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return ua > 0 ? inter / ua : 0;
}

/** NMS par classe. */
function nms(boxes, thr) {
  boxes.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const b of boxes) {
    if (keep.every((k) => k.cls !== b.cls || iou(k, b) < thr)) keep.push(b);
  }
  return keep;
}
