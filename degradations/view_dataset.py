"""Visualiseur d'un dataset YOLO détection, pour en vérifier la qualité.

    ../recalage/.venv/bin/streamlit run view_dataset.py
    ../recalage/.venv/bin/streamlit run view_dataset.py -- --data data/rdd_yolo/rdd.yaml

Onglets :
- Statistiques : images, images vides, boîtes par classe, tailles des boîtes ;
- Galerie : vignettes avec les boîtes, filtrées par classe, nombre de boîtes,
  boîtes suspectes (très petites ou très grandes) ;
- Image : une image en grand, la liste de ses boîtes et, au choix, les
  détections d'un modèle de ../recalage/models/ (pointillés), pour repérer les
  dégradations non annotées ou les annotations douteuses.

Lancer avec l'environnement de recalage (Streamlit, ONNX Runtime) : rien à
installer dans celui de degradations.
"""
from __future__ import annotations

import argparse
import colorsys
import random
import sys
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
ap.add_argument("--data", type=Path, default=HERE / "data" / "logiroad_yolo" / "logiroad.yaml")
args, _ = ap.parse_known_args()


# ---------------------------------------------------------------- données
def read_yaml(path: Path) -> tuple[Path, dict[str, str], dict[int, str]]:
    """Lecture minimale du yaml Ultralytics : path, splits, names (sans dépendance)."""
    root, splits, names, in_names = path.parent, {}, {}, False
    for line in path.read_text().splitlines():
        s = line.split("#")[0].rstrip()
        if not s:
            continue
        if in_names and line.startswith((" ", "\t")):
            k, v = s.strip().split(":", 1)
            names[int(k)] = v.strip().strip("'\"")
            continue
        in_names = False
        k, _, v = s.partition(":")
        k, v = k.strip(), v.strip()
        if k == "path":
            root = Path(v) if Path(v).is_absolute() else path.parent / v
        elif k in ("train", "val", "test") and v:
            splits[k] = v
        elif k == "names":
            in_names = not v
            if v.startswith("["):
                names = {i: n.strip().strip("'\"") for i, n in enumerate(v.strip("[]").split(","))}
    return root, splits, names


@st.cache_data(show_spinner="Lecture des étiquettes…")
def load_split(root: str, images_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(images, boîtes) d'un split. Boîtes en coordonnées relatives (cx, cy, w, h)."""
    idir = Path(root) / images_dir
    parts = list(idir.parts)                       # règle Ultralytics : …/images/… → …/labels/…
    if "images" in parts:
        parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
    ldir = Path(*parts)
    imgs, rows = [], []
    for f in sorted(p for p in idir.iterdir() if p.suffix.lower() in IMG_EXT):
        lab = ldir / f"{f.stem}.txt"
        n = 0
        if lab.exists():
            for line in lab.read_text().splitlines():
                parts = line.split()
                if len(parts) >= 5:
                    c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:5])
                    rows.append((f.name, c, cx, cy, w, h))
                    n += 1
        imgs.append((f.name, str(f), lab.exists(), n))
    images = pd.DataFrame(imgs, columns=["image", "path", "has_label", "n_boxes"])
    boxes = pd.DataFrame(rows, columns=["image", "cls", "cx", "cy", "w", "h"])
    boxes["area"] = boxes.w * boxes.h
    boxes["suspect"] = np.where(boxes.area < SMALL, "très petite",
                                np.where(boxes.area > LARGE, "très grande", ""))
    return images, boxes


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
root, splits, names = read_yaml(yaml_path)
colors = palette(names)
split = st.sidebar.radio("Split", list(splits), horizontal=True, index=list(splits).index("val") if "val" in splits else 0)
images, boxes = load_split(str(root), splits[split])

st.sidebar.markdown("**Filtres**")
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
                cb["cx"], cb["cy"] = (b.cx * W - x1) / crop.width, (b.cy * H - y1) / crop.height
                cb["w"], cb["h"] = b.w * W / crop.width, b.h * H / crop.height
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
