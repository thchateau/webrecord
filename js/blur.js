// Anonymisation des zones détectées, directement dans le canvas de l'image.
// Le flou est obtenu par réduction puis agrandissement lissé (fonctionne sur
// tous les navigateurs, y compris Safari, sans ctx.filter). L'information
// d'origine est détruite : l'opération n'est pas réversible.

export function anonymize(canvas, boxes, { mode = 'blur', strength = 6, margin = 0.1 } = {}) {
  const ctx = canvas.getContext('2d');
  const W = canvas.width, H = canvas.height;
  const tmp = document.createElement('canvas');
  const tctx = tmp.getContext('2d');

  for (const b of boxes) {
    const bw = b.x2 - b.x1, bh = b.y2 - b.y1;
    const x = Math.max(0, Math.floor(b.x1 - bw * margin));
    const y = Math.max(0, Math.floor(b.y1 - bh * margin));
    const w = Math.min(W, Math.ceil(b.x2 + bw * margin)) - x;
    const h = Math.min(H, Math.ceil(b.y2 + bh * margin)) - y;
    if (w < 2 || h < 2) continue;

    if (mode === 'fill') {
      ctx.fillStyle = '#808080';
      ctx.fillRect(x, y, w, h);
      continue;
    }

    // Taille de bloc proportionnelle à l'objet : un piéton lointain est aussi bien masqué qu'un proche.
    const factor = 4 + strength * 3;                     // 7 … 34
    const block = Math.max(4, Math.min(w, h) / factor * (mode === 'pixelate' ? 1.5 : 1));
    const sw = Math.max(1, Math.round(w / block));
    const sh = Math.max(1, Math.round(h / block));
    tmp.width = sw; tmp.height = sh;
    tctx.imageSmoothingEnabled = true;
    tctx.imageSmoothingQuality = 'high';
    tctx.drawImage(canvas, x, y, w, h, 0, 0, sw, sh);

    ctx.save();
    ctx.imageSmoothingEnabled = mode !== 'pixelate';
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(tmp, 0, 0, sw, sh, x, y, w, h);
    ctx.restore();
  }
}
