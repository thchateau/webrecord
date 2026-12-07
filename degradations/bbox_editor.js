// Éditeur de boîtes englobantes pour view_dataset.py (composant Streamlit v2).
//
// data = {rev, ctx, title, src, W, H, names: [..], colors: ["#rrggbb", ..],
//         allowed: [classes proposées, dans l'ordre des touches 1–9],
//         boxes: [[classe, cx, cy, w, h], ..]            (YOLO, relatif 0–1)
//         preds: [[classe | -1, x1, y1, x2, y2, score, nom], ..]   (relatif 0–1)}
// Déclenche "save" = {rev, ctx, nav (-1, 0, 1), auto, boxes: [[classe, cx, cy, w, h], ..]}.
// ctx (image éditée) est renvoyé tel quel : Python enregistre la bonne image.
//
// Le composant reste monté d'une image à l'autre (clé fixe) : l'état est gardé
// sur l'élément racine et remis à zéro quand data.rev change (autre image,
// ou fichier réenregistré). Si les boîtes de l'image quittée avaient changé,
// elles sont envoyées d'abord (auto: true) : changer d'image enregistre.
//
// Plein écran (bouton ⛶ ou touche F, Échap pour sortir) : l'éditeur couvre la
// fenêtre (classe « full », position fixe), l'image ajustée ; il y reste d'une
// image à l'autre. Le plein écran du navigateur est demandé en plus, s'il est permis.

const HANDLES = { nw: "nwse", se: "nwse", ne: "nesw", sw: "nesw", n: "ns", s: "ns", e: "ew", w: "ew" };
const MIN_PX = 3;                       // côté minimal d'une boîte, en pixels de l'image affichée

export default function (component) {
  const { data, parentElement, setTriggerValue } = component;
  let root = parentElement.querySelector(".bbe");
  if (!root) root = build(parentElement);
  const S = root.__s;
  S.send = setTriggerValue;
  S.data = data;
  if (S.rev !== data.rev) {
    if (S.rev !== null && JSON.stringify(S.boxes) !== S.orig) S.save(0, true);
    S.rev = data.rev;
    S.ctx = data.ctx;
    S.title.textContent = data.title ?? "";
    S.boxes = (data.boxes || []).map(([c, cx, cy, w, h]) => ({ c, x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2 }));
    S.orig = JSON.stringify(S.boxes);
    S.undo = [];
    S.sel = -1;
    S.drag = null;
    S.img.setAttribute("href", data.src);
    for (const el of [S.img]) { el.setAttribute("width", data.W); el.setAttribute("height", data.H); }
    S.svg.setAttribute("viewBox", `0 0 ${data.W} ${data.H}`);
    S.allowed = data.allowed ?? data.names.map((n, i) => i);
    S.selCls.innerHTML = S.allowed.map((c, i) => `<option value="${c}">${i + 1} · ${esc(data.names[c] ?? c)}</option>`).join("");
    if (!S.allowed.includes(S.cls)) S.cls = S.allowed[0] ?? 0;
  }
  render(S);
}

function esc(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

function build(parent) {
  const root = document.createElement("div");
  root.className = "bbe";
  root.tabIndex = 0;
  root.innerHTML = `
    <div class="bar">
      <label>Classe <select class="cls"></select></label>
      <button data-a="del" title="Suppr">Supprimer la boîte</button>
      <button data-a="undo" title="Ctrl+Z">Annuler</button>
      <button data-a="reset">Revenir au fichier</button>
      <span class="st"></span>
      <span class="sp"></span>
      <span class="ti"></span>
      <button data-a="full" title="F : plein écran">⛶</button>
      <button data-a="prev" title="← : enregistrer et image précédente">◀</button>
      <button data-a="next" title="→ : enregistrer et image suivante">▶</button>
      <button data-a="save" class="pri">Enregistrer</button>
      <button data-a="savenext" class="pri" title="Entrée">Enregistrer ▶</button>
    </div>
    <svg class="cv" xmlns="http://www.w3.org/2000/svg">
      <image class="im" x="0" y="0" preserveAspectRatio="none"></image>
      <g class="pr"></g><g class="bx"></g>
    </svg>
    <div class="help">Glisser sur le fond : nouvelle boîte · glisser une boîte : la déplacer ·
      poignées : redimensionner · clic sur un pointillé du modèle : l'ajouter comme boîte ·
      Suppr : supprimer · 1–9 : classe · Ctrl+Z : annuler · Échap : désélectionner, puis quitter le plein écran ·
      ← → ou Entrée : changer d'image (les modifications sont enregistrées d'office) · F : plein écran</div>`;
  parent.appendChild(root);
  const S = {
    root, svg: root.querySelector("svg"), img: root.querySelector("image"),
    gp: root.querySelector("g.pr"), gb: root.querySelector("g.bx"),
    selCls: root.querySelector("select.cls"), status: root.querySelector(".st"), title: root.querySelector(".ti"),
    boxes: [], undo: [], sel: -1, cls: 0, drag: null, rev: null, ctx: null, allowed: [],
  };
  root.__s = S;

  const snapshot = () => JSON.stringify(S.boxes);
  const push = (snap) => { S.undo.push(snap ?? snapshot()); if (S.undo.length > 200) S.undo.shift(); };
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  // L'image remplit le SVG en largeur, mais en plein écran elle est centrée (viewBox, « meet ») :
  // coordonnées par la matrice écran → SVG, et px = pixels écran par unité relative.
  const pt = (e) => {
    const m = S.svg.getScreenCTM();
    const q = new DOMPoint(e.clientX, e.clientY).matrixTransform(m.inverse());
    const { W, H } = S.data;
    return { x: clamp(q.x / W), y: clamp(q.y / H), px: { w: W * m.a, h: H * m.d } };
  };
  const tiny = (b, px) => Math.abs(b.x2 - b.x1) * px.w < MIN_PX || Math.abs(b.y2 - b.y1) * px.h < MIN_PX;

  // nav : -1 / 1 = passer à l'image précédente / suivante après l'enregistrement
  S.save = (nav = 0, auto = false) => {
    S.send("save", {
      rev: S.rev, ctx: S.ctx, nav, auto,
      boxes: S.boxes.map((b) => {
        const x1 = clamp(Math.min(b.x1, b.x2)), x2 = clamp(Math.max(b.x1, b.x2));
        const y1 = clamp(Math.min(b.y1, b.y2)), y2 = clamp(Math.max(b.y1, b.y2));
        return [b.c, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1];
      }),
    });
    S.orig = snapshot();                                    // envoyé : plus rien à enregistrer d'office
  };
  const act = {
    del() { if (S.sel >= 0) { push(); S.boxes.splice(S.sel, 1); S.sel = -1; } },
    undo() { if (S.undo.length) { S.boxes = JSON.parse(S.undo.pop()); S.sel = -1; } },
    reset() { if (snapshot() !== S.orig) { push(); S.boxes = JSON.parse(S.orig); S.sel = -1; } },
    save() { S.save(0); },
    savenext() { S.save(1); },
    next() { S.save(1); },
    prev() { S.save(-1); },
    full(on = !root.classList.contains("full")) {
      root.classList.toggle("full", on);
      if (on && !document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {});
      if (!on && document.fullscreenElement) document.exitFullscreen().catch(() => {});
    },
  };
  root.querySelector(".bar").addEventListener("click", (e) => {
    const a = e.target.closest("button")?.dataset.a;
    if (a) { act[a](); render(S); root.focus({ preventScroll: true }); }
  });
  S.selCls.addEventListener("change", () => {
    S.cls = +S.selCls.value;
    if (S.sel >= 0 && S.boxes[S.sel].c !== S.cls) { push(); S.boxes[S.sel].c = S.cls; }
    render(S);
  });

  S.svg.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    root.focus({ preventScroll: true });
    const p = pt(e), t = e.target, role = t.dataset?.role, snap = snapshot();
    S.svg.setPointerCapture(e.pointerId);
    if (role === "h") {
      S.drag = { k: "resize", i: +t.dataset.i, h: t.dataset.h, snap };
    } else if (role === "b") {
      S.sel = +t.dataset.i;
      S.cls = S.boxes[S.sel].c;
      S.drag = { k: "move", i: S.sel, p0: p, b0: { ...S.boxes[S.sel] }, snap };
    } else if (role === "p") {
      const [c, x1, y1, x2, y2] = S.data.preds[+t.dataset.j];
      push(snap);
      S.boxes.push({ c: S.allowed.includes(c) ? c : S.cls, x1, y1, x2, y2 });   // classe non annotée par la source : classe courante
      S.sel = S.boxes.length - 1;
      S.cls = S.boxes[S.sel].c;
      S.drag = null;
    } else {
      S.sel = -1;
      S.drag = { k: "new", p0: p, snap };
    }
    render(S);
  });
  S.svg.addEventListener("pointermove", (e) => {
    const d = S.drag;
    if (!d) return;
    const p = pt(e);
    if (d.k === "new") {
      if (!d.moved) {
        if (Math.hypot((p.x - d.p0.x) * p.px.w, (p.y - d.p0.y) * p.px.h) < 4) return;
        S.boxes.push({ c: S.cls, x1: d.p0.x, y1: d.p0.y, x2: p.x, y2: p.y });
        d.i = S.sel = S.boxes.length - 1;
      }
      Object.assign(S.boxes[d.i], { x2: p.x, y2: p.y });
    } else if (d.k === "move") {
      const b0 = d.b0;
      const dx = clamp(p.x - d.p0.x, -Math.min(b0.x1, b0.x2), 1 - Math.max(b0.x1, b0.x2));
      const dy = clamp(p.y - d.p0.y, -Math.min(b0.y1, b0.y2), 1 - Math.max(b0.y1, b0.y2));
      if (!d.moved && dx === 0 && dy === 0) return;
      Object.assign(S.boxes[d.i], { x1: b0.x1 + dx, x2: b0.x2 + dx, y1: b0.y1 + dy, y2: b0.y2 + dy });
    } else {
      const b = S.boxes[d.i];
      if (d.h.includes("w")) b.x1 = p.x;
      if (d.h.includes("e")) b.x2 = p.x;
      if (d.h.includes("n")) b.y1 = p.y;
      if (d.h.includes("s")) b.y2 = p.y;
    }
    d.moved = true;
    render(S);
  });
  const end = (e) => {
    const d = S.drag;
    S.drag = null;
    if (!d || !d.moved) { render(S); return; }
    const b = S.boxes[d.i];
    [b.x1, b.x2] = [Math.min(b.x1, b.x2), Math.max(b.x1, b.x2)];
    [b.y1, b.y2] = [Math.min(b.y1, b.y2), Math.max(b.y1, b.y2)];
    if (tiny(b, pt(e).px)) {          // boîte dégénérée : on annule le geste
      S.boxes = JSON.parse(d.snap);
      S.sel = -1;
    } else {
      push(d.snap);
    }
    render(S);
  };
  S.svg.addEventListener("pointerup", end);
  S.svg.addEventListener("pointercancel", end);

  root.addEventListener("keydown", (e) => {
    if (e.target.tagName === "SELECT") return;
    e.stopPropagation();                                    // pas de raccourcis Streamlit (r, c…) pendant l'édition
    const k = e.key;
    if (k === "Delete" || k === "Backspace") act.del();
    else if ((e.ctrlKey || e.metaKey) && k.toLowerCase() === "z") act.undo();
    else if (k === "Escape") { if (S.sel >= 0) S.sel = -1; else act.full(false); }
    else if (k === "Enter" || k === "ArrowRight") act.next();
    else if (k === "ArrowLeft") act.prev();
    else if (k === "f" || k === "F") act.full();
    else if (/^[1-9]$/.test(k) && +k <= S.allowed.length) {
      S.cls = S.allowed[+k - 1];
      if (S.sel >= 0 && S.boxes[S.sel].c !== S.cls) { push(); S.boxes[S.sel].c = S.cls; }
    } else return;
    e.preventDefault();
    render(S);
  });
  new ResizeObserver(() => S.data && render(S)).observe(S.svg);
  // sortie du plein écran du navigateur (Échap) : on quitte aussi le mode « full »
  document.addEventListener("fullscreenchange", () => {
    if (!document.fullscreenElement && root.classList.contains("full")) root.classList.remove("full");
    root.focus({ preventScroll: true });
    render(S);
  });
  return root;
}

function render(S) {
  const { W, H, names, colors, preds } = S.data;
  const m = S.svg.getScreenCTM();
  const k = m && m.a ? 1 / m.a : 1;                         // unités image par pixel écran
  const fs = 13 * k, hs = 9 * k;
  const col = (c) => colors[c] ?? "#ffffff";

  S.gp.innerHTML = (preds || []).map(([c, x1, y1, x2, y2, score, name], j) => `
    <rect x="${x1 * W}" y="${y1 * H}" width="${(x2 - x1) * W}" height="${(y2 - y1) * H}"
      fill="none" stroke="${c >= 0 ? col(c) : "#ffffff"}" stroke-width="2.5" stroke-dasharray="${6 * k} ${5 * k}"
      vector-effect="non-scaling-stroke" pointer-events="none"/>
    <rect data-role="p" data-j="${j}" x="${x1 * W}" y="${y1 * H}" width="${(x2 - x1) * W}" height="${(y2 - y1) * H}"
      fill="none" stroke="#000" stroke-opacity="0" stroke-width="12" vector-effect="non-scaling-stroke"
      pointer-events="stroke" class="pred"><title>${esc(name)} ${score.toFixed(2)} : cliquer pour l'ajouter</title></rect>
    <text x="${x1 * W + 3 * k}" y="${y2 * H - 4 * k}" font-size="${fs}" fill="${c >= 0 ? col(c) : "#fff"}"
      stroke="#000" stroke-width="${2.5 * k}" paint-order="stroke" pointer-events="none">${esc(name)} ${score.toFixed(2)}</text>`).join("");

  // les grandes boîtes d'abord, pour que les petites restent cliquables ; la sélection au-dessus
  const order = S.boxes.map((b, i) => i)
    .sort((a, b) => area(S.boxes[b]) - area(S.boxes[a]))
    .filter((i) => i !== S.sel);
  if (S.sel >= 0) order.push(S.sel);
  let out = "";
  for (const i of order) {
    const b = S.boxes[i], c = col(b.c), sel = i === S.sel;
    const x1 = Math.min(b.x1, b.x2) * W, x2 = Math.max(b.x1, b.x2) * W;
    const y1 = Math.min(b.y1, b.y2) * H, y2 = Math.max(b.y1, b.y2) * H;
    out += `<rect data-role="b" data-i="${i}" x="${x1}" y="${y1}" width="${x2 - x1}" height="${y2 - y1}"
      fill="${c}" fill-opacity="${sel ? 0.18 : 0}" stroke="${c}" stroke-width="${sel ? 3 : 2}" vector-effect="non-scaling-stroke"/>`;
    const label = `${i + 1}. ${names[b.c] ?? b.c}`;
    const tw = label.length * fs * 0.58 + 6 * k, th = fs + 4 * k, ty = Math.max(0, y1 - th);
    out += `<rect x="${x1}" y="${ty}" width="${tw}" height="${th}" fill="${c}" pointer-events="none"/>
      <text x="${x1 + 3 * k}" y="${ty + fs}" font-size="${fs}" fill="#000" pointer-events="none">${esc(label)}</text>`;
    if (sel) {
      const xm = (x1 + x2) / 2, ym = (y1 + y2) / 2;
      const pos = { nw: [x1, y1], n: [xm, y1], ne: [x2, y1], e: [x2, ym], se: [x2, y2], s: [xm, y2], sw: [x1, y2], w: [x1, ym] };
      for (const [h, [hx, hy]] of Object.entries(pos)) {
        out += `<rect data-role="h" data-i="${i}" data-h="${h}" x="${hx - hs / 2}" y="${hy - hs / 2}" width="${hs}" height="${hs}"
          fill="#fff" stroke="#000" stroke-width="1" vector-effect="non-scaling-stroke" style="cursor:${HANDLES[h]}-resize"/>`;
      }
    }
  }
  S.gb.innerHTML = out;

  if (S.sel >= 0) S.selCls.value = String(S.boxes[S.sel].c);
  else S.selCls.value = String(S.cls);
  const dirty = JSON.stringify(S.boxes) !== S.orig;
  S.status.className = "st" + (dirty ? " dirty" : "");
  S.status.textContent = `${S.boxes.length} boîte${S.boxes.length > 1 ? "s" : ""}`
    + (dirty ? " · modifications non enregistrées" : "");
}

function area(b) {
  return Math.abs((b.x2 - b.x1) * (b.y2 - b.y1));
}
