# Recalage OSM des images WebRecord

Importe un export WebRecord (ZIP), recale chaque position GPS sur la **rue
OpenStreetMap la plus proche**, et produit le tableau **image → nom de rue**
(CSV, Excel, GeoJSON). Interface Streamlit, logique dans un paquet Python
indépendant de l'interface.

## Installation

```bash
cd recalage
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Utilisation

**Interface web (Streamlit)**

```bash
.venv/bin/streamlit run apps/streamlit_app.py
```

1. Charger l'export WebRecord (`webrecord_….zip`) ; `captures.csv`,
   `captures.geojson` ou un ZIP de JPEG géotagués marchent aussi.
2. **Recaler** : les rues OSM sont téléchargées autour des points (Overpass,
   tuiles d'environ 1 km mises en cache dans `~/.cache/wrmatch/`).
3. Carte (GPS en rouge, position recalée colorée par rue), tableau
   image → rue, synthèse par rue, exports. Cliquer un point ou une ligne
   affiche l'image.

Les réglages (distance max, poids du cap…) se modifient après coup :
seul le recalage est relancé, sans retélécharger OSM.

**Ligne de commande**

```bash
.venv/bin/python -m wrmatch webrecord_export.zip -o rues.xlsx
.venv/bin/python -m wrmatch webrecord_export.zip -o rues.csv --osm zone.osm   # sans Internet
```

## Méthode

Pour chaque image, les tronçons OSM (`highway=*`) à moins de *d_max* sont
candidats ; on retient celui de coût minimal :

```
coût = distance au tronçon
     + poids_cap × |sin(écart entre le cap GPS et la direction de la rue)|
     + pénalité si la voie n'a pas de nom
```

- Le **cap** (enregistré par WebRecord) départage les rues proches aux
  carrefours : une rue perpendiculaire au déplacement coûte `poids_cap`
  mètres de plus. Il est ignoré à l'arrêt.
- La **pénalité « sans nom »** évite de recaler sur les allées de parking et
  accès privés (`highway=service` sans `name`).
- Statut `ambigu` quand une autre rue (nom différent) a un coût à moins de
  2 m du meilleur ; elle est indiquée dans la colonne `alt_street`.
- Statut `aucune rue` au-delà de *d_max*.

La position recalée est la projection orthogonale sur le tronçon, calculée en
UTM (mètres).

### Colonnes du tableau

| Colonne | Contenu |
|---|---|
| `filename` | nom de l'image |
| `street` | nom de la rue (`name`, sinon `ref`, sinon « (sans nom – type) ») |
| `match_status` | `ok`, `ambigu`, `aucune rue` |
| `snap_dist_m` | distance GPS → rue (m) |
| `highway` | type de voie OSM |
| `alt_street` | autre rue plausible (si ambigu) |
| `snap_lat`, `snap_lon` | position recalée |
| `osm_way_id` | identifiant du tronçon OSM |

## Architecture

```
wrmatch/            ← logique, sans dépendance à l'interface
  io.py             import ZIP / CSV / GeoJSON / EXIF
  osm.py            rues OSM : Overpass (tuiles + cache + repli) ou fichier .osm
  matching.py       recalage (STRtree shapely, UTM pyproj)
  pipeline.py       API publique : run_matching() → MatchResult
  export.py         CSV, Excel, GeoJSON
  __main__.py       CLI
apps/
  streamlit_app.py  interface Streamlit (affichage uniquement)
tests/              tests hors-ligne (réseau synthétique)
tools/make_demo.py  faux export le long de rues réelles, avec vérité terrain
```

Pour changer de frontend (FastAPI + carte MapLibre, application de bureau…),
il suffit d'appeler `wrmatch.pipeline.run_matching()` et les fonctions de
`wrmatch.export` ; aucune logique n'est dans `apps/`.

## Limites

- **Point par point** : pas de cohérence de trajet (un point isolé peut être
  recalé sur une rue transversale à un carrefour). Évolution possible :
  map-matching HMM (type Newson & Krumm / Valhalla Meili).
- **Serveurs Overpass publics** parfois saturés : l'outil essaie plusieurs
  serveurs avec attente progressive. Pour un usage intensif, utiliser un
  fichier `.osm` local (extrait Geofabrik converti avec `osmium`) ou une
  instance Overpass privée.
- Données © contributeurs OpenStreetMap, licence ODbL.
