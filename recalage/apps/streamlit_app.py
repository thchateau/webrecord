"""Interface Streamlit de recalage des images WebRecord sur les rues OSM.

Lancement :  streamlit run apps/streamlit_app.py
Toute la logique est dans le paquet `wrmatch` ; ce fichier ne fait que l'affichage.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wrmatch import export  # noqa: E402
from wrmatch.damage import class_of, detect_dataset, draw_boxes, list_models, make_detector  # noqa: E402
from wrmatch.io import load_bytes, load_path, merge  # noqa: E402
from wrmatch.matching import DEFAULT_CLASSES, MatchParams  # noqa: E402
from wrmatch.osm import load_osm_file  # noqa: E402
from wrmatch.pipeline import get_network, run_matching  # noqa: E402
from wrmatch.segments import CONDITIONS, NOT_COVERED, condition_of  # noqa: E402

st.set_page_config(page_title="WebRecord – recalage OSM", page_icon="🗺️", layout="wide")

PALETTE = [
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189),
    (140, 86, 75), (227, 119, 194), (23, 190, 207), (188, 189, 34), (127, 127, 127),
]


def street_color(name) -> list[int]:
    if not isinstance(name, str):
        return [120, 120, 120]
    h = int(hashlib.md5(name.encode()).hexdigest(), 16)
    return list(PALETTE[h % len(PALETTE)])


# --------------------------------------------------------------------- barre latérale
with st.sidebar:
    st.header("1. Données")
    ups = st.file_uploader("Export WebRecord (ZIP), captures.csv ou .geojson",
                           type=["zip", "csv", "geojson", "json"], accept_multiple_files=True,
                           help="Un export découpé (…_part01de12_….zip, …) : sélectionner toutes les parties.")
    local_path = st.text_input("… ou chemin local (fichier ou dossier d'images)",
                               help="Pour les gros exports ou un dossier de JPEG géotagués sur cette machine.")
    osm_up = st.file_uploader("Fichier .osm local (optionnel, sinon Overpass)", type=["osm", "xml"])

    st.header("2. Paramètres")
    max_d = st.slider("Distance max à la rue (m)", 5, 100, 30, 5)
    hw = st.slider("Poids du cap (m)", 0, 40, 10, 1,
                   help="Pénalité ajoutée à une rue perpendiculaire au déplacement. 0 = rue la plus proche uniquement.")
    unnamed = st.slider("Pénalité voie sans nom (m)", 0, 20, 5, 1,
                        help="Évite de recaler sur les allées de parking ou accès privés.")
    classes = st.multiselect("Types de voies OSM", sorted(set(DEFAULT_CLASSES) | {"footway", "cycleway", "path", "track", "steps"}),
                             default=DEFAULT_CLASSES)

    st.header("3. Dégradations")
    models = list_models()
    model = None
    if models:
        damage_on = st.toggle("Détecter les dégradations de chaussée", value=True)
        by_path = {str(m.path): m for m in models}
        model = by_path[st.selectbox("Modèle", list(by_path), format_func=lambda p: by_path[p].title,
                                     disabled=not damage_on, key="model",
                                     help="Modèles ONNX du dossier recalage/models (voir degradations/README.md).")]
        st.caption(({"segmentation": "Segmentation (zones colorées), environ 2 s par image. ",
                     "panoptic": "Panoptique : objets comptés un par un, zones colorées ; plusieurs secondes par image. "}
                    .get(model.task, ""))
                   + "Classes : " + ", ".join(c.label for c in model.classes))
    else:
        damage_on = False
        st.caption("Aucun modèle dans recalage/models : voir degradations/README.md.")
    conf = st.slider("Seuil de confiance", 0.10, 0.90, 0.25, 0.05, disabled=not damage_on,
                     help="Plus haut : moins de fausses détections, mais des dégradations manquées. "
                          "Segmentation : probabilité moyenne de la zone (les pixels sont retenus à 0,5).")
    show_boxes = st.toggle("Dégradations sur l'image", value=True, disabled=not damage_on,
                           help="Boîtes ; avec un modèle de segmentation, zones colorées et boîtes fines.")
    color_by = st.radio("Couleur des points sur la carte", ["rue", "dégradation"], horizontal=True,
                        index=1 if damage_on else 0, disabled=not damage_on,
                        help="Sans effet quand les segments colorés sont affichés (points blancs).")

    st.header("4. Segments")
    seg_len = st.slider("Longueur d'un segment (m)", 50, 300, 100, 25,
                        help="Chaque rue parcourue est coupée en parts égales d'environ cette longueur.")
    show_segments = st.toggle("Segments colorés par état sur la carte", value=True, disabled=not damage_on)
    min_images = st.slider("Images min. pour un score fiable", 1, 10, 3, 1,
                           help="En dessous, le segment est dessiné pâle et fin, et classé « peu fiable ».")
    with st.expander("Poids des dégradations (score)"):
        st.caption("score = 100 / (1 + Σ poids × nombre de boîtes / nombre d'images)")
        weights = {c.code: st.number_input(c.label.capitalize(), 0.0, 10.0, c.weight, 0.5, key=f"w_{c.code}",
                                           disabled=not damage_on)
                   for c in (model.classes if model else [])}

    has_input = bool(ups) or bool(local_path.strip())
    go_label = "Recalage et calcul des dégradations" if damage_on else "Recalage"
    go = st.button(go_label, type="primary", width="stretch", disabled=not has_input)

st.title("Recalage des images sur les rues OSM")

if not has_input:
    st.info("Chargez un export WebRecord (ZIP) dans la barre latérale. "
            "Chaque image sera recalée sur la rue OpenStreetMap la plus proche.")
    st.stop()


# --------------------------------------------------------------------- chargement
@st.cache_resource(show_spinner="Lecture des données…")
def load_dataset(data: bytes, name: str):
    return load_bytes(data, name)


@st.cache_resource(show_spinner="Lecture des données…")
def load_dataset_path(path: str, mtime: float):
    return load_path(path)


try:
    if ups:
        ups = sorted(ups, key=lambda u: u.name)
        ds = merge([load_dataset(u.getvalue(), u.name) for u in ups])
        src_id = "|".join(u.file_id for u in ups)
        # Nom des exports : celui de la 1re partie, sans « _part01de12 » ni le nombre d'images.
        src_name = ups[0].name if len(ups) == 1 else re.sub(r"_part\d+de\d+(_\d+img)?", "", ups[0].name)
    else:
        p = Path(local_path.strip()).expanduser()
        if not p.exists():
            st.error(f"Chemin introuvable : {p}")
            st.stop()
        ds = load_dataset_path(str(p), p.stat().st_mtime)
        src_id, src_name = f"{p}:{p.stat().st_mtime}", p.name
except Exception as exc:  # noqa: BLE001
    st.error(f"Lecture impossible : {exc}")
    st.stop()

params = MatchParams(max_distance_m=max_d, heading_weight_m=hw, unnamed_penalty_m=unnamed,
                     highway_classes=classes or None)
key = (src_id, osm_up.file_id if osm_up else None)

if go:
    try:
        if osm_up:
            net = load_osm_file(osm_up.getvalue())
        else:
            bar = st.progress(0.0, "Téléchargement des rues OSM…")
            net = get_network(ds, params, progress=lambda i, n: bar.progress(i / n, f"Tuiles OSM {i}/{n}"))
            bar.empty()
        st.session_state["net"] = (key, net)
    except Exception as exc:  # noqa: BLE001
        st.error(str(exc))
        st.stop()

if "net" not in st.session_state or st.session_state["net"][0] != key:
    st.write(f"**{len(ds)} images** chargées depuis `{ds.source}`"
             + ("" if ds.has_images else " (sans les fichiers images)") + f". Cliquez sur **{go_label}**.")
    st.map(ds.df, latitude="lat", longitude="lon", size=3)
    st.stop()

# Le réseau est mis en cache : changer un paramètre relance seulement le recalage (instantané).
res = run_matching(ds, params, network=st.session_state["net"][1])


@st.cache_resource(show_spinner="Chargement du modèle de dégradations…")
def get_detector(path: str, mtime: float):
    return make_detector(Path(path))


# Détection faite une fois par jeu de données et par modèle, à seuil bas (0,1) ; le curseur filtre ensuite.
# Segmentation : masques compacts gardés à côté (affichage et ZIP des images annotées).
seg_masks, seg_codes = None, None
if damage_on and ds.has_images:
    cache = st.session_state.setdefault("detections", {})
    mcache = st.session_state.setdefault("seg_masks", {})
    det = get_detector(str(model.path), model.path.stat().st_mtime)
    dkey = (src_id, str(model.path), model.path.stat().st_mtime)
    if dkey not in cache:
        bar = st.progress(0.0, f"Détection des dégradations ({model.title})…")
        masks = {} if model.task in ("segmentation", "panoptic") else None
        cache[dkey] = detect_dataset(ds, det, conf=0.1, masks=masks,
                                     progress=lambda i, n: bar.progress(i / n, f"Dégradations : image {i}/{n}"))
        if masks is not None:
            mcache[dkey] = masks
        bar.empty()
    if model.task in ("segmentation", "panoptic"):
        seg_masks, seg_codes = mcache.get(dkey), [det.codes[k] for k in sorted(det.codes)]
    res = res.with_damage(cache[dkey], conf=conf, classes=det.classes)
elif damage_on:
    st.warning("Les images ne sont pas dans les données chargées : détection des dégradations impossible.")
res = res.with_segments(seg_len, weights, min_images)
segs = res.by_segment()
t = res.table

# --------------------------------------------------------------------- synthèse
s = res.stats()
c = st.columns(len(s))
for col, (k, v) in zip(c, s.items()):
    col.metric(k, v if v is not None else "–")
st.caption(f"Réseau : {len(res.network)} voies ({res.network.source}). Données © contributeurs OpenStreetMap (ODbL).")

# --------------------------------------------------------------------- carte
streets = [{**s_, "filename": s_["name"], "street_txt": s_["highway"], "dist_txt": "", "dmg_txt": ""} for s_ in res.streets_for_map()]
def damage_color(row) -> list[int]:
    """Couleur du type de dégradation le plus fréquent sur l'image, gris si aucune."""
    counts = [(row[c.column], c.color) for c in res.classes]
    n, color = max(counts, key=lambda x: x[0])
    return list(color) if n > 0 else [175, 175, 175]


seg_layer = res.has_damage and show_segments
# Segments affichés : petits points blancs pour laisser voir la couleur des segments.
by_damage = res.has_damage and color_by == "dégradation" and not seg_layer
pts = t.assign(
    color=[[255, 255, 255]] * len(t) if seg_layer else
    (t.apply(damage_color, axis=1) if by_damage else t["street"].map(street_color)),
    radius=1.2 if seg_layer else (t["n_degradations"].map(lambda n: 3.2 if n else 1.8) if by_damage else 2.2),
    street_txt=t["street"].fillna("— aucune rue —"),
    dist_txt=t["snap_dist_m"].map(lambda v: "" if pd.isna(v) else f"{v:.1f} m"),
    dmg_txt=(t["degradations"].replace("", "aucune dégradation") if res.has_damage else ""),
)
snapped = pts.dropna(subset=["snap_lat"])
links = snapped[["lon", "lat", "snap_lon", "snap_lat"]].to_dict("records")
pts_records = pts[["filename", "lat", "lon", "street_txt", "dist_txt", "match_status", "dmg_txt"]].to_dict("records")
snap_records = snapped[["filename", "snap_lat", "snap_lon", "street_txt", "dist_txt", "match_status", "color",
                        "radius", "dmg_txt"]].to_dict("records")

seg_records = []
if seg_layer:
    for r in segs.to_dict("records"):
        cond = condition_of(r["score"]) if r["n_images"] else NOT_COVERED
        weak = 0 < r["n_images"] and not r["fiable"]
        seg_records.append({
            "path": r["path"], "segment_id": r["segment_id"], "filename": r["segment"],
            "street_txt": (f"score {r['score']:.0f} – {cond.label}" + (" (peu fiable)" if weak else ""))
            if r["n_images"] else cond.label,
            "dist_txt": f"· {r['n_images']} image(s)",
            "dmg_txt": r["degradations"] or "aucune degradation",
            # Peu fiable : même couleur, mais pâle et fin.
            "color": [*cond.color, 90 if weak else 230], "weak": weak,
        })

layers = [
    pdk.Layer("PathLayer", streets, id="streets", get_path="path", get_color=[90, 90, 90, 110],
              width_min_pixels=2, get_width=3, pickable=True),
    # Deux couches : largeur fixe en pixels (fins pour les segments peu fiables).
    *([pdk.Layer("PathLayer", [r for r in seg_records if r["weak"] == weak], id=lid, get_path="path",
                 get_color="color", get_width=1, width_min_pixels=px, width_max_pixels=px, pickable=True)
       for lid, weak, px in (("segments", False, 7), ("segments_weak", True, 3))] if seg_layer else []),
    # Avec les segments, on masque positions GPS et traits de recalage pour la lisibilité.
    *([] if seg_layer else [
        pdk.Layer("LineLayer", links, id="links", get_source_position=["lon", "lat"],
                  get_target_position=["snap_lon", "snap_lat"], get_color=[220, 50, 50, 200], get_width=1.5),
        pdk.Layer("ScatterplotLayer", pts_records, id="gps", get_position=["lon", "lat"],
                  get_fill_color=[230, 80, 60, 160], get_radius=1.8, radius_min_pixels=3, pickable=True),
    ]),
    pdk.Layer("ScatterplotLayer", snap_records, id="snapped", get_position=["snap_lon", "snap_lat"],
              get_fill_color="color", get_radius="radius", radius_min_pixels=2 if seg_layer else 4, stroked=True,
              get_line_color=[60, 60, 60] if seg_layer else [255, 255, 255], line_width_min_pixels=1,
              pickable=True),
]
view = pdk.data_utils.compute_view(t[["lon", "lat"]].values.tolist(), view_proportion=1)
view.zoom = min(18, max(3, view.zoom - 0.3))
tooltip = {"html": "<b>{filename}</b><br/>{street_txt} {dist_txt}" + ("<br/>{dmg_txt}" if res.has_damage else ""),
           "style": {"fontSize": "12px"}}

# Panneau image fixe à l'écran pendant qu'on parcourt la carte et le tableau.
st.markdown("<style>[data-testid=stLayoutWrapper]:has(> .st-key-image_panel)"
            "{position:sticky;top:3.75rem;z-index:1}</style>", unsafe_allow_html=True)
left, right = st.columns([3, 2])
with left:
    st.subheader("Carte")
    if seg_layer:
        st.caption(f"Segments de ~{seg_len} m colorés par score : " + " · ".join(
            f"<span style='color:rgb{c.color}'>▬</span> {c.label} (≥ {c.min_score})" if c.min_score > 0
            else f"<span style='color:rgb{c.color}'>▬</span> {c.label}" for c in [*CONDITIONS, NOT_COVERED])
            + f". Trait pâle et fin : moins de {min_images} images (peu fiable). Points blancs : images. "
            "Cliquer un segment filtre le tableau des images.", unsafe_allow_html=True)
    elif by_damage:
        legend = " · ".join(f"<span style='color:rgb{c.color}'>●</span> {c.label}" for c in res.classes)
        st.caption("Position recalée colorée par dégradation principale (gros point) : " + legend
                   + " · <span style='color:#aaa'>●</span> aucune · rouge pâle : position GPS.",
                   unsafe_allow_html=True)
    else:
        st.caption("Rouge : position GPS · couleur : position recalée (une couleur par rue) · trait : déplacement.")
    sel = st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, tooltip=tooltip, map_style=None),
                          on_select="rerun", selection_mode="single-object", key="map", height=560)

# Image sélectionnée : clic sur la carte ou sur une ligne du tableau.
selected = None
objs = (sel.selection.objects if sel and sel.selection else {}) or {}
for layer_id in ("snapped", "gps"):
    if objs.get(layer_id):
        selected = objs[layer_id][0].get("filename")
        break
sel_segment = next((objs[k][0].get("segment_id") for k in ("segments", "segments_weak") if objs.get(k)), None)

with left:
    st.subheader("Images et rues")
    view_cols = ["filename", "street", "segment", "degradations", "match_status", "snap_dist_m", "highway", "alt_street", "time"]
    filters = ["toutes", "ambigu", "aucune rue"] + (["dégradées"] if res.has_damage else [])
    status_filter = st.segmented_control("Afficher", filters, default="toutes")
    if status_filter in (None, "toutes"):
        tv = t
    elif status_filter == "dégradées":
        tv = t[t["n_degradations"] > 0]
    else:
        tv = t[t["match_status"] == status_filter]
    if sel_segment is not None:
        tv = tv[tv["segment_id"] == sel_segment]
        st.caption(f"Segment sélectionné sur la carte : **{segs.set_index('segment_id').loc[sel_segment, 'segment']}** "
                   "(cliquer ailleurs sur la carte pour tout afficher).")
    shown = tv[[c for c in view_cols if c in tv.columns]].copy()
    shown["alt_street"] = shown["alt_street"].fillna("")
    shown["street"] = shown["street"].fillna("— aucune rue —")
    ev = st.dataframe(
        shown, hide_index=True, width="stretch",
        on_select="rerun", selection_mode="single-row", key="table", height=360,
        column_config={
            "filename": "Image", "street": "Rue", "segment": "Segment", "match_status": "Statut",
            "degradations": "Dégradations",
            "snap_dist_m": st.column_config.NumberColumn("Distance (m)", format="%.1f"),
            "highway": "Type OSM", "alt_street": "Autre rue possible",
            "time": st.column_config.DatetimeColumn("Heure", format="DD/MM HH:mm:ss"),
        },
    )
    if ev.selection.rows:
        selected = tv.iloc[ev.selection.rows[0]]["filename"]

def segment_text(seg_id) -> str:
    if seg_id is None or pd.isna(seg_id):
        return ""
    r = segs.set_index("segment_id").loc[int(seg_id)]
    if "score" in r and pd.notna(r["score"]):
        weak = "" if r["fiable"] else ", peu fiable"
        return f"{r['segment']} — score {r['score']:.0f} ({r['etat']}, {r['n_images']} images{weak})"
    return str(r["segment"])


def show_image(fn: str, overlay: bool | None = None) -> None:
    """Image (avec boîtes si demandé), dégradations et position. Panneau et zoom.
    `overlay` : afficher les résultats de l'IA sur l'image (par défaut : interrupteur de la barre latérale)."""
    overlay = show_boxes if overlay is None else overlay
    row = t[t["filename"] == fn].iloc[0]
    img = ds.image_bytes(fn)
    boxes = res.detections[res.detections["filename"] == fn] if res.has_damage else None
    if img:
        if boxes is not None and overlay and len(boxes):
            mask = seg_masks.get(fn) if seg_masks else None
            st.image(draw_boxes(img, boxes, mask=mask, codes=seg_codes), caption=fn, width="stretch")
        else:
            st.image(img, caption=fn, width="stretch")
    else:
        st.caption(f"{fn} (image non disponible dans les données chargées)")
    if boxes is not None:
        if len(boxes):
            st.markdown("**Dégradations :** " + " · ".join(
                f"<span style='color:rgb{class_of(b.code).color}'>■</span> {b.label} ({b.score:.2f})"
                for b in boxes.sort_values("score", ascending=False).itertuples()), unsafe_allow_html=True)
        else:
            st.markdown(f"**Dégradations :** aucune au seuil {res.damage_conf:.2f}")
    st.markdown(
        f"**Rue :** {row['street'] if pd.notna(row['street']) else '—'}  \n"
        + (f"**Segment :** {seg_txt}  \n" if (seg_txt := segment_text(row.get("segment_id"))) else "")
        + f"**Statut :** {row['match_status']}"
        + (f" (autre possibilité : {row['alt_street']})" if pd.notna(row.get('alt_street')) else "") + "  \n"
        f"**GPS :** {row['lat']:.6f}, {row['lon']:.6f}  \n"
        + (f"**Recalé :** {row['snap_lat']:.6f}, {row['snap_lon']:.6f} ({row['snap_dist_m']:.1f} m)  \n"
           if pd.notna(row['snap_lat']) else "")
        + (f"**Cap :** {row['heading_deg']:.0f}°" if pd.notna(row.get('heading_deg')) else "")
    )


def _zoom_step(delta: int) -> None:
    st.session_state["zoom_idx"] += delta


def _zoom_toggle_ai() -> None:
    st.session_state["zoom_ai"] = not st.session_state.get("zoom_ai", True)


@st.dialog("Image", width="large")
def zoom_dialog(files: list[str]) -> None:
    """Grande image avec image précédente / suivante dans la liste affichée (flèches ← → du clavier)."""
    # L'image tient dans la fenêtre (sinon il faut faire défiler pour voir le bas et les infos).
    st.markdown("<style>[role=dialog] [data-testid=stImage] img{max-height:68vh;width:auto!important;"
                "max-width:100%;margin:auto;display:block;object-fit:contain}</style>", unsafe_allow_html=True)
    i = min(max(st.session_state.get("zoom_idx", 0), 0), len(files) - 1)
    st.session_state["zoom_idx"] = i
    ai = st.session_state.get("zoom_ai", True)
    c1, c2, c3, c4 = st.columns([1, 1, 1.2, 1], vertical_alignment="center")
    c1.button("◀ Précédente", on_click=_zoom_step, args=(-1,), disabled=i == 0,
              shortcut="Left", width="stretch")
    c2.markdown(f"<div style='text-align:center'>{i + 1} / {len(files)}</div>", unsafe_allow_html=True)
    c3.button("🙈 Masquer l'IA" if ai else "👁 Afficher l'IA", on_click=_zoom_toggle_ai, shortcut="A",
              width="stretch", disabled=not res.has_damage,
              help="Affiche ou masque les dégradations détectées sur l'image (touche A).")
    c4.button("Suivante ▶", on_click=_zoom_step, args=(1,), disabled=i == len(files) - 1,
              shortcut="Right", width="stretch")
    show_image(files[i], overlay=ai)


with right, st.container(key="image_panel"):
    st.subheader("Image")
    if selected is None:
        st.info("Cliquez sur un point de la carte ou une ligne du tableau.")
    else:
        # Liste parcourue en zoom : le tableau tel qu'affiché (filtre et segment compris).
        files = tv["filename"].tolist()
        if selected not in files:
            files = t["filename"].tolist()
        if st.button("🔍 Agrandir (◀ ▶ pour parcourir la liste)", width="stretch"):
            st.session_state["zoom_idx"] = files.index(selected)
            st.session_state["zoom_ai"] = show_boxes     # au départ, comme l'interrupteur de la barre latérale
            zoom_dialog(files)
        show_image(selected)

SCORE_CFG = {
    "score": st.column_config.ProgressColumn("Score", format="%d", min_value=0, max_value=100,
                                             help="100 = aucune dégradation"),
    "etat": "État",
    "indice": st.column_config.NumberColumn("Indice", format="%.2f",
                                            help="Somme pondérée des dégradations par image"),
}
st.subheader("Synthèse par rue")
bs = res.by_street()
street_cfg = {
    "street": "Rue", "n_images": "Images", "first_image": "Première image",
    "last_image": "Dernière image", "mean_dist_m": st.column_config.NumberColumn("Distance moy. (m)", format="%.1f"),
}
if res.has_damage:
    st.caption(f"Dégradations détectées au seuil {res.damage_conf:.2f} (nombre de boîtes par type). "
               "Rues triées de la plus dégradée (score le plus bas) à la meilleure.")
    bs = bs[["street", "score", "etat", "indice", "n_images", "n_images_degradees", "part_degradee_pct",
             *res.damage_columns, "mean_dist_m", "first_image", "last_image"]]
    street_cfg |= {
        **SCORE_CFG,
        "n_images_degradees": "Images dégradées",
        "part_degradee_pct": st.column_config.ProgressColumn("Part dégradée", format="%d %%", min_value=0,
                                                              max_value=100),
        **{c.column: st.column_config.NumberColumn(c.label.capitalize()) for c in res.classes},
    }
st.dataframe(bs, hide_index=True, width="stretch", column_config=street_cfg)

st.subheader(f"Synthèse par segment (~{seg_len} m)")
seg_cols = ["segment", "n_images", "first_image"]
seg_cfg = {"segment": "Segment", "n_images": "Images", "first_image": "Première image",
           "length_m": st.column_config.NumberColumn("Longueur (m)", format="%.0f")}
if res.has_damage:
    w_txt = ", ".join(f"{class_of(k).label} {v:g}" for k, v in res.effective_weights.items())
    st.caption(f"Score = 100 / (1 + indice), indice = somme pondérée des dégradations par image ({w_txt}). "
               f"Segments fiables (au moins {min_images} images) du plus dégradé au meilleur, puis peu fiables ; "
               "« non couvert » : aucune image sur ce segment.")
    seg_cols = ["segment", "score", "etat", "fiable", "indice", "n_images", "n_images_degradees", *res.damage_columns,
                "length_m", "first_image"]
    seg_cfg |= {**SCORE_CFG, "n_images_degradees": "Images dégradées",
                "fiable": st.column_config.CheckboxColumn("Fiable", help=f"Au moins {min_images} images"),
                **{c.column: st.column_config.NumberColumn(c.label.capitalize()) for c in res.classes}}
st.dataframe(segs[seg_cols].assign(etat=segs["etat"].fillna("non couvert")) if "etat" in seg_cols else segs[seg_cols],
             hide_index=True, width="stretch", column_config=seg_cfg, height=320)

st.subheader("Exports")
base = Path(src_name).stem
d1, d2, d3, d4, d5 = st.columns(5)
d1.download_button("CSV (images → rue)", export.to_csv(res), f"{base}_rues.csv", "text/csv", width="stretch")
d2.download_button("Excel (images + synthèse)", export.to_excel(res), f"{base}_rues.xlsx",
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
d3.download_button("GeoJSON (points recalés)", export.to_geojson(res), f"{base}_recale.geojson",
                   "application/geo+json", width="stretch")
if res.has_damage:
    d4.download_button("CSV dégradations (boîtes)", export.detections_to_csv(res), f"{base}_degradations.csv",
                       "text/csv", width="stretch")
d5.download_button("GeoJSON (segments)", export.segments_to_geojson(res), f"{base}_segments.geojson",
                   "application/geo+json", width="stretch")
if res.has_damage and ds.has_images:
    z1, z2 = st.columns([1, 2], vertical_alignment="center")
    only_damaged = z2.checkbox("Seulement les images avec dégradations", value=True, key="zip_only_damaged")
    n_zip = res.detections["filename"].nunique() if only_damaged else len(res.table)
    # Construit au clic (sur un autre fil) : rien n'est calculé tant qu'on ne télécharge pas.
    z1.download_button(f"ZIP images annotées ({n_zip} images)",
                       lambda: export.annotated_images_zip(res, ds, only_damaged=only_damaged, masks=seg_masks,
                                                           codes=seg_codes),
                       f"{base}_images_annotees.zip", "application/zip", width="stretch", disabled=n_zip == 0,
                       help=f"Boîtes dessinées au seuil {res.damage_conf:.2f}, avec le CSV des boîtes. "
                            "La préparation peut prendre un moment pour beaucoup d'images.")
