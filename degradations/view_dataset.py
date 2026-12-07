"""Visualiseur d'un dataset YOLO détection, pour en vérifier la qualité.

    ../recalage/.venv/bin/streamlit run view_dataset.py
    ../recalage/.venv/bin/streamlit run view_dataset.py -- --data data/rdd_yolo/rdd.yaml
    ../recalage/.venv/bin/streamlit run view_dataset.py -- --data data/merged_yolo/merged.yaml

Onglets :
- Statistiques : images, images vides, boîtes par classe, tailles des boîtes ;
- Galerie : vignettes avec les boîtes, filtrées par classe, nombre de boîtes,
  boîtes suspectes (très petites ou très grandes) ;
- Image : une image en grand, la liste de ses boîtes et, au choix, les
  détections d'un modèle de ../recalage/models/ (pointillés), pour repérer les
  dégradations non annotées ou les annotations douteuses. Les boîtes s'y
  modifient à la souris (ajout, suppression, déplacement, redimensionnement,
  classe) ; voir save_labels pour ce qui est écrit. Elles sont enregistrées
  avec « Enregistrer », et d'office quand on change d'image. Bouton ⛶ (ou F) :
  l'éditeur en plein écran, la navigation entre images y reste possible.

Dataset regroupé (merge_datasets.py, avec un sources.json) : toutes les
images de chaque split, filtrables par provenance (ext, rdd) ; l'éditeur ne
propose que les classes annotées par la source de l'image, et une correction
est écrite dans le dataset regroupé et dans le dataset source (classes
reconverties), pour qu'un nouveau regroupement la garde.

Lancer avec l'environnement de recalage (Streamlit, ONNX Runtime) : rien à
installer dans celui de degradations.
"""
from __future__ import annotations

import argparse
import base64
import colorsys
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RECALAGE = HERE.parent / "recalage"
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SMALL, LARGE = 0.0005, 0.5          # boîte suspecte : < 0,05 % ou > 50 % de l'image

ap = argparse.ArgumentParser()
ap.add_argument("--data", type=Path, default=HERE / "data" / "extend_yolo" / "extend.yaml")
args, _ = ap.parse_known_args()


# ---------------------------------------------------------------- données
def read_yaml(path: Path) -> tuple[Path, dict[str, str], dict[int, str], dict[int, list[int]]]:
    """Lecture minimale du yaml Ultralytics : path, splits, names (sans dépendance).

    Les étiquettes `ambiguous` (ex. 9: [0, 8], fissure d'orientation inconnue)
    sont ajoutées aux noms : « fissure_? »."""
    root, splits, names, block, amb = path.parent, {}, {}, None, {}
    for line in path.read_text().splitlines():
        s = line.split("#")[0].rstrip()
        if not s:
            continue
        if block and line.startswith((" ", "\t")):
            k, v = s.strip().split(":", 1)
            if block == "names":
                names[int(k)] = v.strip().strip("'\"")
            else:
                amb[int(k)] = [int(c) for c in v.strip().strip("[]").split(",")]
            continue
        block = None
        k, _, v = s.partition(":")
        k, v = k.strip(), v.strip()
        if k == "path":
            root = Path(v) if Path(v).is_absolute() else path.parent / v
        elif k in ("train", "val", "test") and v:
            splits[k] = v
        elif k in ("names", "ambiguous"):
            block = None if v else k
            if k == "names" and v.startswith("["):
                names = {i: n.strip().strip("'\"") for i, n in enumerate(v.strip("[]").split(","))}
    for k, cands in amb.items():
        cn = [names.get(c, str(c)) for c in cands]
        pre = os.path.commonprefix(cn)
        names[k] = f"{pre}?" if len(pre) >= 3 else "/".join(cn)
    return root, splits, names, amb


def source_of(name: str) -> str | None:
    """Provenance d'une image d'un dataset regroupé : `rdd__x.jpg` → rdd."""
    return name.split("__", 1)[0] if "__" in name else None


def read_sources(root: Path) -> dict[str, dict] | None:
    """Sources d'un dataset regroupé (sources.json de merge_datasets.py) :
    {préfixe: {root, annotated, to_merged (classe source → regroupée, ou None : identique)}}."""
    f = root / "sources.json"
    if not f.exists():
        return None
    j = json.loads(f.read_text())
    if "roots" not in j:                                    # ancien sources.json : relancer merge_datasets.py
        return None
    return {p: {"root": Path(j["roots"][p]), "annotated": set(ann),
                "to_merged": {int(k): v for k, v in m.items()} if (m := j["to_merged"].get(p)) else None}
            for p, ann in j["annotated"].items()}


def allowed_classes(names: dict, amb: dict, sources: dict | None, src: str | None, split: str) -> list[int]:
    """Classes proposées à l'édition : celles que la source de l'image annote ; les étiquettes
    ambiguës en train seulement (prepare_extend.py les écarte de val/test), et pas pour une
    source dont les classes sont converties (RDD n'a pas d'étiquette « fissure d'orientation inconnue »)."""
    cls = [k for k in sorted(names) if k not in amb]
    amb_ok = split == "train"
    if sources and src in sources:
        cls = [k for k in cls if k in sources[src]["annotated"]]
        amb_ok = amb_ok and sources[src]["to_merged"] is None
    return cls + (sorted(amb) if amb_ok else [])


def label_path(img: Path) -> Path:
    """Règle Ultralytics : …/images/…/x.jpg → …/labels/…/x.txt."""
    parts = list(img.parts)
    if "images" in parts:
        parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_labels(lab: Path) -> list[tuple[int, float, float, float, float]]:
    rows = []
    for line in (lab.read_text().splitlines() if lab.exists() else []):
        p = line.split()
        if len(p) >= 5:
            rows.append((int(p[0]), *map(float, p[1:5])))
    return rows


def boxes_frame(rows: list[tuple]) -> pd.DataFrame:
    boxes = pd.DataFrame(rows, columns=["image", "cls", "cx", "cy", "w", "h"])
    boxes["area"] = boxes.w * boxes.h
    boxes["suspect"] = np.where(boxes.area < SMALL, "très petite",
                                np.where(boxes.area > LARGE, "très grande", ""))
    return boxes


@st.cache_data(show_spinner="Lecture des étiquettes…")
def load_split(root: str, spec: str, stamp: float = 0.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(images, boîtes) d'un split : dossier d'images ou liste .txt (chemins relatifs à la liste).
    Boîtes en coordonnées relatives (cx, cy, w, h). `stamp` (date du yaml, réécrit par
    prepare_extend.py et merge_datasets.py) fait relire les étiquettes régénérées."""
    src = Path(root) / spec
    if src.suffix == ".txt":
        files = [Path(os.path.normpath(src.parent / l.strip())) for l in src.read_text().splitlines() if l.strip()]
    else:
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    imgs, rows = [], []
    for f in files:
        lab = label_path(f)
        r = read_labels(lab)
        rows += [(f.name, *b) for b in r]
        imgs.append((f.name, str(f), lab.exists(), len(r)))
    return pd.DataFrame(imgs, columns=["image", "path", "has_label", "n_boxes"]), boxes_frame(rows)


def apply_edits(images: pd.DataFrame, boxes: pd.DataFrame, edits: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reporte les étiquettes enregistrées depuis le chargement (sans relire tout le split)."""
    if not edits:
        return images, boxes
    boxes = pd.concat([boxes[~boxes.image.isin(edits)],
                       boxes_frame([(im, *b) for im, bs in edits.items() for b in bs])], ignore_index=True)
    images = images.copy()
    m = images.image.isin(edits)
    images.loc[m, "n_boxes"] = images.loc[m, "image"].map(lambda i: len(edits[i]))
    images.loc[m, "has_label"] = True
    return images, boxes


def write_labels(lab: Path, rows: list) -> None:
    """Écriture atomique (fichier temporaire puis renommage), et suppression du cache Ultralytics
    `labels/<split>.cache` : il n'est invalidé que si la taille totale des fichiers change, ce qu'un
    simple redimensionnement peut ne pas faire."""
    lab.parent.mkdir(parents=True, exist_ok=True)
    tmp = lab.with_name(lab.name + ".tmp")
    tmp.write_text("".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in rows))
    os.replace(tmp, lab)
    lab.parent.with_suffix(".cache").unlink(missing_ok=True)


def save_labels(root: Path, yaml_path: Path, split: str, img: Path, boxes: list,
                sources: dict | None = None) -> list | None:
    """Réécrit l'étiquette YOLO de `img`. Renvoie les boîtes écrites, ou None si rien n'a changé.

    Dataset regroupé : l'étiquette est aussi réécrite dans le dataset source
    (`<root source>/labels/<split>/<nom sans préfixe>.txt`), classes reconverties
    (RDD : 0 → D00, 8 → D10…) ; les lignes source d'une classe non reprise dans
    le regroupement sont gardées telles quelles.

    Journal `corrections.jsonl` à la racine du dataset source (celle du dataset
    regroupé est effacée à chaque regroupement) : une ligne par enregistrement,
    avec les étiquettes avant et après (la première ligne d'une image garde donc
    l'original)."""
    lab = label_path(img)
    rows = [(int(c), *(round(min(1.0, max(0.0, v)), 6) for v in (cx, cy, w, h))) for c, cx, cy, w, h in boxes]
    rows = [r for r in rows if r[3] > 0 and r[4] > 0]
    before = read_labels(lab)
    if lab.exists() and len(before) == len(rows) and all(
            a[0] == b[0] and np.allclose(a[1:], b[1:], atol=1e-6) for a, b in zip(before, rows)):
        return None
    entry = {"date": time.strftime("%Y-%m-%dT%H:%M:%S"), "dataset": str(yaml_path), "split": split,
             "image": str(img), "label": str(lab), "before": before if lab.exists() else None, "after": rows}
    journal = root
    src = source_of(img.name)
    if sources and src in sources:
        s = sources[src]
        src_lab = s["root"] / "labels" / split / f"{Path(img.name.split('__', 1)[1]).stem}.txt"
        src_before = read_labels(src_lab)
        to_m = s["to_merged"]
        if to_m is None:
            src_rows = rows
        else:
            inv = {v: k for k, v in to_m.items()}
            bad = sorted({r[0] for r in rows if r[0] not in inv})
            if bad:
                raise ValueError(f"classe(s) {bad} absente(s) de la source {src} : rien n'est enregistré")
            src_rows = [r for r in src_before if r[0] not in to_m] + [(inv[r[0]], *r[1:]) for r in rows]
        write_labels(src_lab, src_rows)
        entry.update(source=src, source_label=str(src_lab),
                     source_before=src_before if src_lab.exists() else None, source_after=src_rows)
        journal = s["root"]
    write_labels(lab, rows)
    with open(journal / "corrections.jsonl", "a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return rows


def palette(names: dict[int, str]) -> dict[int, tuple[int, int, int]]:
    """Couleurs du recalage pour les classes connues, sinon teintes réparties."""
    colors = {}
    try:
        sys.path.insert(0, str(RECALAGE))
        from wrmatch.damage import KNOWN_CLASSES
    except Exception:
        KNOWN_CLASSES = {}
    for i, (k, n) in enumerate(sorted(names.items())):
        if n in KNOWN_CLASSES:
            colors[k] = KNOWN_CLASSES[n].color
        else:
            r, g, b = colorsys.hsv_to_rgb(i / max(1, len(names)), 0.85, 0.95)
            colors[k] = (int(r * 255), int(g * 255), int(b * 255))
    return colors


# ---------------------------------------------------------------- dessin
def font(size: int):
    for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def open_image(path: str, max_side: int | None = None) -> Image.Image:
    img = Image.open(path)
    if max_side and img.format == "JPEG":
        img.draft("RGB", (max_side, max_side))          # décodage réduit, bien plus rapide
    img = img.convert("RGB")
    if max_side:
        img.thumbnail((max_side, max_side))
    return img


def draw(img: Image.Image, boxes: pd.DataFrame, names, colors, labels=True, only: set | None = None,
         preds: np.ndarray | None = None, pred_names: dict | None = None, scale: float = 1.0) -> Image.Image:
    img = img.copy()
    d = ImageDraw.Draw(img)
    W, H = img.size
    lw = max(2, round(max(W, H) / 400))
    fnt = font(max(11, round(max(W, H) / 70)))
    for b in boxes.itertuples():
        if only and b.cls not in only:
            continue
        col = colors.get(b.cls, (255, 255, 255))
        x1, y1, x2, y2 = (b.cx - b.w / 2) * W, (b.cy - b.h / 2) * H, (b.cx + b.w / 2) * W, (b.cy + b.h / 2) * H
        d.rectangle([x1, y1, x2, y2], outline=col, width=lw)
        if labels:
            t = names.get(b.cls, str(b.cls))
            tw, th = d.textbbox((0, 0), t, font=fnt)[2:]
            ty = max(0, y1 - th - 2 * lw)
            d.rectangle([x1, ty, x1 + tw + 2 * lw, ty + th + 2 * lw], fill=col)
            d.text((x1 + lw, ty + lw), t, fill=(0, 0, 0), font=fnt)
    if preds is not None:                                   # détections du modèle : pointillés
        for x1, y1, x2, y2, score, c in preds:
            x1, y1, x2, y2 = x1 * scale, y1 * scale, x2 * scale, y2 * scale
            name = (pred_names or {}).get(int(c), str(int(c)))
            k = next((i for i, n in names.items() if n == name), None)
            col = colors.get(k, (255, 255, 255))
            dash = 4 * lw
            for a, bb, horiz in ((y1, x1, True), (y2, x1, True), (x1, y1, False), (x2, y1, False)):
                end = x2 if horiz else y2
                p = bb
                while p < end:
                    q = min(p + dash, end)
                    d.line([(p, a), (q, a)] if horiz else [(a, p), (a, q)], fill=col, width=lw)
                    p += 2 * dash
            t = f"{name} {score:.2f}"
            d.text((x1 + lw, y2 - fnt.size - 2 * lw), t, fill=col, font=fnt, stroke_width=2, stroke_fill=(0, 0, 0))
    return img


@st.cache_data(max_entries=400, show_spinner=False)
def thumb(path: str, side: int) -> Image.Image:
    return open_image(path, side)


@st.cache_data(max_entries=50, show_spinner=False)
def data_url(path: str, side: int) -> tuple[str, int, int]:
    img = open_image(path, side)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(), img.width, img.height


@st.cache_resource
def _bbox_editor(js_mtime: float):
    """Composant d'édition des boîtes (bbox_editor.js), réenregistré seulement si le fichier change."""
    css = """
    .bbe { outline: none; font-family: var(--st-font, sans-serif); color: var(--st-text-color, inherit); }
    .bbe:focus .cv { outline: 2px solid var(--st-primary-color, #ff4b4b); }
    .bar { display: flex; gap: .5rem; align-items: center; flex-wrap: wrap; margin-bottom: .4rem; font-size: .9rem; }
    .bar button, .bar select { font: inherit; padding: .25rem .6rem; border-radius: .4rem; cursor: pointer;
      border: 1px solid rgba(128,128,128,.4); background: var(--st-secondary-background-color, #f0f2f6); color: inherit; }
    .bar .pri { background: var(--st-primary-color, #ff4b4b); color: #fff; border-color: transparent; }
    .sp { flex: 1; }
    .st { opacity: .75; } .st.dirty { color: #e67e22; opacity: 1; font-weight: 600; }
    .cv { width: 100%; height: auto; display: block; cursor: crosshair; user-select: none; touch-action: none; }
    [data-role=b] { cursor: move; } .pred { cursor: copy; }
    .help { font-size: .78rem; opacity: .65; margin-top: .3rem; }
    .ti { font-size: .85rem; opacity: .8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 40ch; }
    .bbe:not(.full) .ti { display: none; }
    /* plein écran : l'éditeur couvre la fenêtre, l'image ajustée (viewBox « meet ») sous la barre */
    .bbe.full { position: fixed; inset: 0; z-index: 1000000; display: flex; flex-direction: column;
      box-sizing: border-box; padding: .5rem; background: var(--st-background-color, #fff); }
    .bbe.full .cv { flex: 1; min-height: 0; height: 100%; }
    .bbe.full .help { display: none; }
    """
    return st.components.v2.component("bbox_editor", css=css, js=(HERE / "bbox_editor.js").read_text())


def bbox_editor():
    return _bbox_editor((HERE / "bbox_editor.js").stat().st_mtime)


@st.cache_resource(show_spinner="Chargement du modèle…")
def detector(path: str):
    sys.path.insert(0, str(RECALAGE))
    from wrmatch.damage import DamageDetector
    return DamageDetector(path)


# ---------------------------------------------------------------- interface
st.set_page_config(page_title="Dataset YOLO – contrôle qualité", layout="wide")
yaml_path = Path(st.sidebar.text_input("Fichier dataset (.yaml)", str(args.data)))
if not yaml_path.exists():
    st.error(f"Introuvable : {yaml_path}")
    st.stop()
root, splits, names, amb = read_yaml(yaml_path)
sources = read_sources(root)
colors = palette(names)
split = st.sidebar.radio("Split", list(splits), horizontal=True, index=list(splits).index("val") if "val" in splits else 0)


def edits_of(sp: str) -> dict:
    return st.session_state.setdefault("edits", {}).setdefault(f"{yaml_path.resolve()}|{sp}", {})


edits = edits_of(split)
# dataset regroupé : toutes les images du split (le yaml ne valide que sur extend_model)
spec = f"images/{split}" if sources and (root / "images" / split).is_dir() else splits[split]
images, boxes = apply_edits(*load_split(str(root), spec, yaml_path.stat().st_mtime), edits)
images["source"] = images.image.map(source_of)

st.sidebar.markdown("**Filtres**")
SRC_LABEL = {"ext": "extend_model", "rdd": "RDD2022"}
src_sel = (st.sidebar.multiselect("Provenance", list(sources), format_func=lambda p: SRC_LABEL.get(p, p),
                                  help="vide : toutes") if sources else [])
cls_sel = st.sidebar.multiselect("Images contenant", list(names), format_func=names.get,
                                 help="vide : toutes les images")
contenu = st.sidebar.radio("Contenu", ["toutes", "avec boîtes", "sans boîte", "boîtes suspectes"],
                           help=f"suspecte : moins de {SMALL:.2%} ou plus de {LARGE:.0%} de l'image")
nmin, nmax = st.sidebar.slider("Nombre de boîtes", 0, int(max(1, images.n_boxes.max())), (0, int(max(1, images.n_boxes.max()))))
only_sel = st.sidebar.checkbox("Ne dessiner que les classes filtrées", value=False, disabled=not cls_sel)
show_labels = st.sidebar.checkbox("Noms des classes sur les boîtes", value=True)
order = st.sidebar.selectbox("Ordre", ["nom", "aléatoire", "plus de boîtes d'abord"])
seed = st.sidebar.number_input("Graine (ordre aléatoire)", 0, 10_000, 0) if order == "aléatoire" else 0

sel = images[(images.n_boxes >= nmin) & (images.n_boxes <= nmax)]
if src_sel:
    sel = sel[sel.source.isin(src_sel)]
if cls_sel:
    sel = sel[sel.image.isin(boxes.loc[boxes.cls.isin(cls_sel), "image"])]
if contenu == "avec boîtes":
    sel = sel[sel.n_boxes > 0]
elif contenu == "sans boîte":
    sel = sel[sel.n_boxes == 0]
elif contenu == "boîtes suspectes":
    sus = boxes[boxes.suspect != ""]
    if cls_sel:
        sus = sus[sus.cls.isin(cls_sel)]
    sel = sel[sel.image.isin(sus.image)]
if order == "aléatoire":
    sel = sel.sample(frac=1, random_state=int(seed))
elif order == "plus de boîtes d'abord":
    sel = sel.sort_values("n_boxes", ascending=False, kind="stable")
sel = sel.reset_index(drop=True)
only = set(cls_sel) if only_sel and cls_sel else None

st.title(f"{yaml_path.stem} – {split}")
st.caption(f"{root} · {len(images)} images, {len(boxes)} boîtes · sélection : **{len(sel)} images**")
tab_stats, tab_gal, tab_img = st.tabs(["Statistiques", "Galerie", "Image"])

with tab_stats:
    sb = boxes[boxes.image.isin(sel.image)]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("images", len(sel))
    c2.metric("sans boîte", int((sel.n_boxes == 0).sum()))
    c3.metric("boîtes", len(sb))
    c4.metric("boîtes / image annotée", f"{len(sb) / max(1, (sel.n_boxes > 0).sum()):.2f}")
    if len(sb):
        g = sb.groupby("cls")
        tab = pd.DataFrame({
            "classe": [names.get(k, str(k)) for k in g.size().index],
            "boîtes": g.size().values,
            "images": g.image.nunique().values,
            "aire médiane (% image)": (g.area.median() * 100).round(2).values,
            "largeur médiane (%)": (g.w.median() * 100).round(1).values,
            "hauteur médiane (%)": (g.h.median() * 100).round(1).values,
            "très petites": g.suspect.apply(lambda s: (s == "très petite").sum()).values,
            "très grandes": g.suspect.apply(lambda s: (s == "très grande").sum()).values,
        })
        st.dataframe(tab, hide_index=True, width="stretch")
        a, b = st.columns(2)
        a.markdown("**Boîtes par classe**")
        a.bar_chart(tab.set_index("classe")["boîtes"])
        b.markdown("**Taille des boîtes** (aire en % de l'image, échelle log)")
        bins = np.logspace(-3, 2, 26)
        h = pd.DataFrame({names.get(k, str(k)): np.histogram(sb.loc[sb.cls == k, "area"] * 100, bins)[0]
                          for k in sorted(sb.cls.unique())}, index=[f"{x:.3g}" for x in bins[:-1]])
        b.bar_chart(h, stack=True)
        st.markdown("**Nombre de boîtes par image**")
        st.bar_chart(sel.n_boxes.clip(upper=30).value_counts().sort_index())

with tab_gal:
    a, b, c = st.columns(3)
    ncols = a.select_slider("Colonnes", [2, 3, 4, 5, 6], value=4)
    per_page = b.select_slider("Images par page", [12, 24, 48, 96], value=24)
    pages = max(1, -(-len(sel) // per_page))
    page = c.number_input(f"Page (sur {pages})", 1, pages, 1)
    chunk = sel.iloc[(page - 1) * per_page: page * per_page]
    side = {2: 900, 3: 640, 4: 480, 5: 400, 6: 320}[ncols]
    cols = st.columns(ncols)
    for i, r in enumerate(chunk.itertuples()):
        im = draw(thumb(r.path, side), boxes[boxes.image == r.image], names, colors, show_labels, only)
        with cols[i % ncols]:
            st.image(im, width="stretch")
            cnt = boxes[boxes.image == r.image].cls.value_counts()
            st.caption(f"#{(page - 1) * per_page + i} · `{r.image}` · "
                       + (", ".join(f"{n} {names.get(k, k)}" for k, n in cnt.items()) or "aucune boîte"))

with tab_img:
    if not len(sel):
        st.info("Aucune image dans la sélection.")
    else:
        if "idx" not in st.session_state:
            st.session_state.idx = 0
        if (done := st.session_state.pop("advance_from", None)) is not None:   # « Enregistrer ▶ », →
            pos = np.flatnonzero(sel.image.to_numpy() == done)
            # l'image est encore dans la sélection : la suivante ; sinon la suivante a pris sa place
            if len(pos):
                st.session_state.idx = int(pos[0]) + 1
        st.session_state.idx = min(st.session_state.idx, len(sel) - 1)
        a, b, c, d = st.columns([1, 1, 3, 3])
        if a.button("◀ précédente"):
            st.session_state.idx = max(0, st.session_state.idx - 1)
        if b.button("suivante ▶"):
            st.session_state.idx = min(len(sel) - 1, st.session_state.idx + 1)
        st.session_state.idx = c.number_input(f"Image n° (0 – {len(sel) - 1})", 0, len(sel) - 1,
                                              st.session_state.idx)
        models = sorted((RECALAGE / "models").glob("*.onnx"))
        model = d.selectbox("Comparer avec un modèle", [None, *models],
                            format_func=lambda p: "aucun" if p is None else p.stem)
        r = sel.iloc[st.session_state.idx]
        img = open_image(r.path, 1600)
        full = Image.open(r.path).size
        preds = pred_names = None
        if model is not None:
            conf = st.slider("Seuil de confiance du modèle", 0.05, 0.9, 0.25, 0.05)
            det = detector(str(model))
            preds, _ = det.detect(Image.open(r.path), conf=conf)
            pred_names = det.codes
        bx = boxes[boxes.image == r.image]
        if st.toggle("Éditer les boîtes", value=True,
                     help="à la souris ; « Enregistrer » réécrit le fichier d'étiquettes (journal corrections.jsonl)"):
            src, w_, h_ = data_url(r.path, 1600)
            hexcol = ["#%02x%02x%02x" % colors.get(k, (255, 255, 255)) for k in range(max(names) + 1)]
            cls_of = {n: k for k, n in names.items()}
            pr = [[cls_of.get((pred_names or {}).get(int(c), ""), -1),       # types Python : données JSON
                   *(float(v) for v in (x1 / full[0], y1 / full[1], x2 / full[0], y2 / full[1], s)),
                   (pred_names or {}).get(int(c), str(int(c)))]
                  for x1, y1, x2, y2, s, c in (preds if preds is not None else [])]
            src_img = source_of(r.image)
            allowed = allowed_classes(names, amb, sources, src_img, split)
            ctx = {"yaml": str(yaml_path), "split": split, "img": r.path}
            rev = f"{yaml_path}|{split}|{r.image}|{st.session_state.get('n_saves', 0)}"
            title = (f"{st.session_state.idx + 1} / {len(sel)} · {r.image}"
                     + (f" · {SRC_LABEL.get(src_img, src_img)}" if sources else ""))
            res = bbox_editor()(
                key="bbox_editor", on_save_change=lambda: None,
                data={"rev": rev, "ctx": ctx, "title": title, "src": src, "W": w_, "H": h_, "preds": pr, "allowed": allowed,
                      "names": [names.get(k, str(k)) for k in range(max(names) + 1)], "colors": hexcol,
                      "boxes": bx[["cls", "cx", "cy", "w", "h"]].astype(float).values.tolist()})
            ev = res.get("save") if hasattr(res, "get") else getattr(res, "save", None)
            # ev["ctx"] : l'image éditée, qui n'est plus forcément celle affichée (enregistrement
            # d'office quand on change d'image par les boutons ou le numéro)
            if ev and ev.get("ctx", {}).get("yaml") == str(yaml_path):
                ec = ev["ctx"]
                ep = Path(ec["img"])
                try:
                    written = save_labels(root, yaml_path, ec["split"], ep, ev["boxes"], sources)
                except ValueError as e:
                    written = None
                    st.error(f"{ep.name} : {e}")
                if written is not None:
                    edits_of(ec["split"])[ep.name] = [tuple(b) for b in written]
                    st.session_state.n_saves = st.session_state.get("n_saves", 0) + 1
                    st.toast(f"{ep.name} : {len(written)} boîte(s) enregistrée(s)"
                             + (f" (aussi dans {SRC_LABEL.get(source_of(ep.name), '')})"
                                if sources and source_of(ep.name) in sources else ""))
                elif not ev.get("nav") and not ev.get("auto"):
                    st.toast(f"{ep.name} : aucune modification")
                nav = ev.get("nav", 0)
                if nav > 0:
                    st.session_state.advance_from = ep.name
                elif nav < 0:
                    st.session_state.idx = max(0, st.session_state.idx - 1)
                if written is not None or nav:
                    st.rerun()
            if sources:
                st.caption(f"Provenance : **{SRC_LABEL.get(src_img, src_img)}** · classes proposées : "
                           + ", ".join(names[k] for k in allowed))
            st.caption(f"{r.image} · {full[0]}×{full[1]} · traits pleins : annotations"
                       + (" · pointillés : modèle" if preds is not None else ""))
        else:
            st.image(draw(img, bx, names, colors, show_labels, only, preds, pred_names, img.width / full[0]),
                     caption=f"{r.image} · {full[0]}×{full[1]} · traits pleins : annotations"
                             + (" · pointillés : modèle" if preds is not None else ""),
                     width="stretch")
        if len(bx):
            zb = st.selectbox("Zoom sur une boîte", [None, *range(len(bx))],
                              format_func=lambda i: "aucune" if i is None else
                              f"#{i} {names.get(bx.cls.iloc[i], bx.cls.iloc[i])} ({bx.area.iloc[i] * 100:.2f} % de l'image)")
            if zb is not None:                              # recadrage en pleine résolution, avec marge
                b = bx.iloc[zb]
                W, H = full
                m = max(b.w * W, b.h * H, 0.05 * W)
                x1, y1 = max(0, b.cx * W - b.w * W / 2 - m), max(0, b.cy * H - b.h * H / 2 - m)
                x2, y2 = min(W, b.cx * W + b.w * W / 2 + m), min(H, b.cy * H + b.h * H / 2 + m)
                crop = open_image(r.path).crop((int(x1), int(y1), int(x2), int(y2)))
                native = crop.size
                k = 800 / max(crop.size)
                if k > 1:                                   # agrandi pour l'affichage (pixels visibles)
                    crop = crop.resize((round(crop.width * k), round(crop.height * k)), Image.NEAREST)
                cb = bx.iloc[[zb]].copy()
                cb["cx"], cb["cy"] = (b.cx * W - x1) / native[0], (b.cy * H - y1) / native[1]
                cb["w"], cb["h"] = b.w * W / native[0], b.h * H / native[1]
                st.image(draw(crop, cb, names, colors, show_labels),
                         caption=f"zoom : {native[0]}×{native[1]} px autour de la boîte #{zb}")
            st.dataframe(pd.DataFrame({
                "classe": [names.get(k, k) for k in bx.cls],
                "x1": ((bx.cx - bx.w / 2) * full[0]).round().astype(int),
                "y1": ((bx.cy - bx.h / 2) * full[1]).round().astype(int),
                "largeur": (bx.w * full[0]).round().astype(int),
                "hauteur": (bx.h * full[1]).round().astype(int),
                "aire (% image)": (bx.area * 100).round(2),
                "suspecte": bx.suspect,
            }), hide_index=True, width="stretch")
        if preds is not None:
            st.caption(f"Modèle : {len(preds)} détections ; annotations : {len(bx)} boîtes.")
