"""Interface Streamlit de recalage des images WebRecord sur les rues OSM.

Lancement :  streamlit run apps/streamlit_app.py
Toute la logique est dans le paquet `wrmatch` ; ce fichier ne fait que l'affichage.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wrmatch import export  # noqa: E402
from wrmatch.io import load_bytes, load_path  # noqa: E402
from wrmatch.matching import DEFAULT_CLASSES, MatchParams  # noqa: E402
from wrmatch.osm import load_osm_file  # noqa: E402
from wrmatch.pipeline import get_network, run_matching  # noqa: E402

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
    up = st.file_uploader("Export WebRecord (ZIP), captures.csv ou .geojson",
                          type=["zip", "csv", "geojson", "json"])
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
    has_input = up is not None or bool(local_path.strip())
    go = st.button("Recaler", type="primary", width="stretch", disabled=not has_input)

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
    if up is not None:
        ds = load_dataset(up.getvalue(), up.name)
        src_id, src_name = up.file_id, up.name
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
             + ("" if ds.has_images else " (sans les fichiers images)") + ". Cliquez sur **Recaler**.")
    st.map(ds.df, latitude="lat", longitude="lon", size=3)
    st.stop()

# Le réseau est mis en cache : changer un paramètre relance seulement le recalage (instantané).
res = run_matching(ds, params, network=st.session_state["net"][1])
t = res.table

# --------------------------------------------------------------------- synthèse
s = res.stats()
c = st.columns(6)
for col, (k, v) in zip(c, s.items()):
    col.metric(k, v if v is not None else "–")
st.caption(f"Réseau : {len(res.network)} voies ({res.network.source}). Données © contributeurs OpenStreetMap (ODbL).")

# --------------------------------------------------------------------- carte
streets = [{**s_, "filename": s_["name"], "street_txt": s_["highway"], "dist_txt": ""} for s_ in res.streets_for_map()]
pts = t.assign(
    color=t["street"].map(street_color),
    street_txt=t["street"].fillna("— aucune rue —"),
    dist_txt=t["snap_dist_m"].map(lambda v: "" if pd.isna(v) else f"{v:.1f} m"),
)
snapped = pts.dropna(subset=["snap_lat"])
links = snapped[["lon", "lat", "snap_lon", "snap_lat"]].to_dict("records")
pts_records = pts[["filename", "lat", "lon", "street_txt", "dist_txt", "match_status"]].to_dict("records")
snap_records = snapped[["filename", "snap_lat", "snap_lon", "street_txt", "dist_txt", "match_status", "color"]].to_dict("records")

layers = [
    pdk.Layer("PathLayer", streets, id="streets", get_path="path", get_color=[90, 90, 90, 110],
              width_min_pixels=2, get_width=3, pickable=True),
    pdk.Layer("LineLayer", links, id="links", get_source_position=["lon", "lat"],
              get_target_position=["snap_lon", "snap_lat"], get_color=[220, 50, 50, 200], get_width=1.5),
    pdk.Layer("ScatterplotLayer", pts_records, id="gps", get_position=["lon", "lat"],
              get_fill_color=[230, 80, 60, 160], get_radius=1.8, radius_min_pixels=3, pickable=True),
    pdk.Layer("ScatterplotLayer", snap_records, id="snapped", get_position=["snap_lon", "snap_lat"],
              get_fill_color="color", get_radius=2.2, radius_min_pixels=4, stroked=True,
              get_line_color=[255, 255, 255], line_width_min_pixels=1, pickable=True),
]
view = pdk.data_utils.compute_view(t[["lon", "lat"]].values.tolist(), view_proportion=1)
view.zoom = min(18, max(3, view.zoom - 0.3))
tooltip = {"html": "<b>{filename}</b><br/>{street_txt} {dist_txt}",
           "style": {"fontSize": "12px"}}

# Panneau image fixe à l'écran pendant qu'on parcourt la carte et le tableau.
st.markdown("<style>[data-testid=stLayoutWrapper]:has(> .st-key-image_panel)"
            "{position:sticky;top:3.75rem;z-index:1}</style>", unsafe_allow_html=True)
left, right = st.columns([3, 2])
with left:
    st.subheader("Carte")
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

with left:
    st.subheader("Images et rues")
    view_cols = ["filename", "street", "match_status", "snap_dist_m", "highway", "alt_street", "time"]
    status_filter = st.segmented_control("Afficher", ["toutes", "ambigu", "aucune rue"], default="toutes")
    tv = t if status_filter in (None, "toutes") else t[t["match_status"] == status_filter]
    shown = tv[[c for c in view_cols if c in tv.columns]].copy()
    shown["alt_street"] = shown["alt_street"].fillna("")
    shown["street"] = shown["street"].fillna("— aucune rue —")
    ev = st.dataframe(
        shown, hide_index=True, width="stretch",
        on_select="rerun", selection_mode="single-row", key="table", height=360,
        column_config={
            "filename": "Image", "street": "Rue", "match_status": "Statut",
            "snap_dist_m": st.column_config.NumberColumn("Distance (m)", format="%.1f"),
            "highway": "Type OSM", "alt_street": "Autre rue possible",
            "time": st.column_config.DatetimeColumn("Heure", format="DD/MM HH:mm:ss"),
        },
    )
    if ev.selection.rows:
        selected = tv.iloc[ev.selection.rows[0]]["filename"]

with right, st.container(key="image_panel"):
    st.subheader("Image")
    if selected is None:
        st.info("Cliquez sur un point de la carte ou une ligne du tableau.")
    else:
        row = t[t["filename"] == selected].iloc[0]
        img = ds.image_bytes(selected)
        if img:
            st.image(img, caption=selected, width="stretch")
        else:
            st.caption(f"{selected} (image non disponible dans les données chargées)")
        st.markdown(
            f"**Rue :** {row['street'] if pd.notna(row['street']) else '—'}  \n"
            f"**Statut :** {row['match_status']}"
            + (f" (autre possibilité : {row['alt_street']})" if pd.notna(row.get('alt_street')) else "") + "  \n"
            f"**GPS :** {row['lat']:.6f}, {row['lon']:.6f}  \n"
            + (f"**Recalé :** {row['snap_lat']:.6f}, {row['snap_lon']:.6f} ({row['snap_dist_m']:.1f} m)  \n"
               if pd.notna(row['snap_lat']) else "")
            + (f"**Cap :** {row['heading_deg']:.0f}°" if pd.notna(row.get('heading_deg')) else "")
        )

st.subheader("Synthèse par rue")
st.dataframe(res.by_street(), hide_index=True, width="stretch", column_config={
    "street": "Rue", "n_images": "Images", "first_image": "Première image",
    "last_image": "Dernière image", "mean_dist_m": st.column_config.NumberColumn("Distance moy. (m)", format="%.1f"),
})

st.subheader("Exports")
base = Path(src_name).stem
d1, d2, d3 = st.columns(3)
d1.download_button("CSV (images → rue)", export.to_csv(res), f"{base}_rues.csv", "text/csv", width="stretch")
d2.download_button("Excel (images + synthèse)", export.to_excel(res), f"{base}_rues.xlsx",
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
d3.download_button("GeoJSON (points recalés)", export.to_geojson(res), f"{base}_recale.geojson",
                   "application/geo+json", width="stretch")
