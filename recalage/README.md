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
   `captures.geojson` ou un ZIP de JPEG géotagués marchent aussi. Un export
   découpé en parties (`…_part01de12_….zip`, …) : sélectionner toutes les
   parties d'un coup, elles sont réunies.
2. **Recalage et calcul des dégradations** (**Recalage** si la détection
   est désactivée) : les rues OSM sont téléchargées autour des points (Overpass,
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
.venv/bin/python -m wrmatch webrecord_*_part*.zip -o rues.xlsx               # export découpé
```

## Dégradations de chaussée

Si un modèle est présent dans `models/`, chaque image est analysée par un
détecteur YOLO26 (voir `../degradations/`). Par défaut, c'est
`road_damage_yolo26s.onnx`, entraîné sur RDD2022 : fissures longitudinales,
fissures transversales, faïençage, nids de poule. Le choix du modèle est
décrit plus bas.

- **Tableau image → rue** : colonne `degradations` (« 2 fissures
  longitudinales, 1 nid de poule ») et un compte par type.
- **Synthèse par rue** : nombre et part d'images dégradées, nombre de
  dégradations de chaque type ; rues triées des plus dégradées aux moins
  dégradées.
- **Image** : boîtes englobantes dessinées (une couleur par type, avec le
  score).
- **Carte** : points colorés par dégradation principale (option « rue » pour
  revenir aux couleurs par rue).
- **Exports** : colonnes ajoutées au CSV, onglet « degradations » dans
  l'Excel (une ligne par boîte), CSV des boîtes, et en option un ZIP des
  images avec les boîtes dessinées au seuil choisi (« ZIP images annotées »,
  avec le CSV des boîtes ; par défaut seulement les images avec dégradations).

Le modèle tourne une seule fois par jeu de données (environ 20 ms par image
sur un Mac M4 Pro) ; le curseur « Seuil de confiance » filtre ensuite les
détections sans relancer le modèle.

En ligne de commande : `--damage` (et `--conf 0.3` pour changer le seuil),
`--images-zip` pour le ZIP des images annotées (`--images-zip-all` pour y
mettre aussi les images sans dégradation).

```bash
.venv/bin/python -m wrmatch webrecord_export.zip -o rues.xlsx --damage
.venv/bin/python -m wrmatch webrecord_export.zip -o rues.xlsx --damage --images-zip images_annotees.zip
```

### Choix du modèle

Chaque fichier `.onnx` posé dans `models/` est proposé dans la liste
« Modèle » de la barre latérale. Le titre affiché et les classes sont lus dans
le `.json` voisin écrit par `degradations/export_onnx.py` :

| Modèle | Données | Classes (poids par défaut) |
|---|---|---|
| `road_damage_yolo26s` (défaut) | RDD2022, routes étrangères | fissure longitudinale 1, fissure transversale 1, faïençage 2, nid de poule 3 |
| `extend_model` | road-surface-inspection, routes françaises | fissure 1, réparation 0,5, faïençage 2, arrachement 1,5, pontage 0,5, glaçage / ressuage 1, dégradation de rive 1,5, nid de poule 3 |

| `extend_model_seg` | segmentation SegFormer-B5 (extend_model + RDD2022) | 9 classes : fissures longitudinale / transversale, réparation, faïençage, arrachement, pontage, glaçage / ressuage, dégradation de rive, nid de poule |
| `extend_model_seg_nid` | même modèle, entraîné avec les nids de poule renforcés | mêmes 9 classes ; nids de poule deux fois mieux segmentés (IoU 0,335 contre 0,162) |
| `extend_model_pano` | segmentation panoptique EoMT-L (extend_model + RDD2022) | mêmes 9 classes ; réparations et nids de poule séparés un par un |

**Modèle de segmentation** (`"task": "segmentation"` dans le `.json`, écrit par
`degradations/export_semseg_onnx.py`) : il donne une probabilité par pixel et
par classe. Les pixels au-dessus de 0,5 forment des zones ; chaque zone connexe
(les morceaux distants de moins de quelques pixels sont réunis, pour ne pas
couper une fissure en dix) devient une « boîte » dont le score est la
probabilité moyenne et qui porte sa surface (`area_px` dans le CSV des
dégradations). Comptages, score d'état, curseur de confiance et exports
fonctionnent donc comme avec YOLO ; l'image et le ZIP des images annotées
montrent en plus les zones colorées. Compter environ 2 s par image sur CPU
(1536 px de large), contre 0,1 s pour YOLO.

**Modèle panoptique** (`"task": "panoptic"`, écrit par
`degradations/export_eomt_onnx.py`) : les classes « objet » du `.json`
(`things` : réparation, nid de poule) sont séparées une à une, même collées :
chaque objet est une ligne, avec sa surface et le score de sa classe. Les
autres classes sont des zones, traitées comme ci-dessus. Le modèle (ViT-L,
1,3 Go, image réduite à 1280 px de grand côté) demande environ 8 s par image
sur CPU.

Les colonnes du tableau, la légende et les poids du score suivent les classes
du modèle choisi. Une classe inconnue reçoit le poids 1 et une couleur
automatique. Changer de modèle relance la détection une fois ; les résultats
de chaque modèle restent en cache.

En ligne de commande :

```bash
.venv/bin/python -m wrmatch --list-models
.venv/bin/python -m wrmatch export.zip -o rues.xlsx --damage extend_model --weights reparation=0,pontage=0
.venv/bin/python -m wrmatch export.zip -o rues.xlsx --damage chemin/modele.onnx
```

## Segments de rue et score d'état

Chaque rue parcourue est découpée en segments d'environ 100 m (réglage
« Longueur d'un segment ») : les tronçons OSM d'une même rue sont raccordés,
puis chaque ligne continue est coupée en parts égales (230 m → 2 × 115 m).
Chaque image est rattachée au segment qui contient son point recalé.

Pour chaque segment (et chaque rue) :

```
indice = Σ poids × nombre de boîtes / nombre d'images
score  = 100 / (1 + indice)
```

| Dégradation | Poids par défaut | Pourquoi |
|---|---|---|
| fissure (longitudinale, transversale) | 1 | premier stade, sans danger immédiat |
| faïençage | 2 | fatigue de la structure, évolue en nid de poule |
| nid de poule | 3 | danger pour l'usager, réparation urgente |
| arrachement, dégradation de rive | 1,5 | perte de matériau (extend_model) |
| glaçage / ressuage | 1 | perte d'adhérence (extend_model) |
| réparation, pontage | 0,5 | chaussée déjà traitée (extend_model) |

Les poids se règlent dans la barre latérale (« Poids des dégradations »).
Diviser par le nombre d'images rend comparables des segments plus ou moins
photographiés. Score 100 : aucune dégradation ; 50 : en moyenne une
dégradation de poids 1 par image.

| État | Score | Indice |
|---|---|---|
| bon (vert) | ≥ 80 | ≤ 0,25 |
| moyen (jaune) | 50 – 80 | ≤ 1 |
| degrade (orange) | 25 – 50 | ≤ 3 |
| tres degrade (rouge) | < 25 | > 3 |
| non couvert (gris) | – | aucune image sur le segment |

Un score calculé sur une ou deux images est très incertain : en dessous de
3 images (réglage « Images min. pour un score fiable », `--min-images`), le
segment est marqué **peu fiable** (colonne `fiable`), dessiné pâle et fin sur
la carte, et classé après les segments fiables dans la synthèse.

Sur la carte, les segments sont colorés par état ; un clic sur un segment
filtre le tableau des images. Tableau « Synthèse par segment » trié du plus
dégradé au meilleur, onglet « par segment » dans l'Excel, export GeoJSON des
segments (lignes, pour QGIS). En ligne de commande :

```bash
.venv/bin/python -m wrmatch export.zip -o rues.csv --damage --segment 100 --min-images 3 --weights D00=1,D10=1,D20=2,D40=3
# → rues.csv, rues_segments.csv, rues_degradations.csv
```

Le modèle a été entraîné sur des photos de route japonaises, indiennes,
tchèques, américaines et chinoises ; sa précision sur des routes françaises
n'a pas été mesurée.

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

## Images Panoramax

`tools/panoramax_collect.py` récupère les photos de rue
[Panoramax](https://panoramax.fr) (licence ouverte, visages et plaques
floutés) d'une commune et les écrit au format WebRecord : mêmes ZIP
(`images/`, `captures.csv`, `captures.geojson`, découpés en parts de 200 Mo),
qui passent tels quels dans l'application.

```bash
.venv/bin/python tools/panoramax_collect.py --commune Combronde --dry-run   # comptage seul
.venv/bin/python tools/panoramax_collect.py --commune Combronde -o exports/
.venv/bin/python tools/panoramax_collect.py --commune Combronde --since 2024-01-01 --no-360 -o exports/
```

- Zone : contour officiel de la commune (geo.api.gouv.fr ; `--dep 63` si le
  nom est ambigu) ou `--bbox lon1,lat1,lon2,lat2` ;
- API Panoramax (STAC, sans clé) ; une image tous les 5 m au plus par
  séquence (`--min-dist`) ;
- panoramas 360° reprojetés en vue avant (90° de champ, horizontale,
  dans le cap de la prise de vue), ou écartés avec `--no-360` ;
- images réduites à 1920 px de large, position, date et cap dans l'EXIF et
  dans `captures.csv` ; vitesse et odomètre calculés le long de chaque
  séquence ;
- **licence** : `panoramax_credits.csv` (dans chaque ZIP) liste l'auteur, la
  licence et le lien de chaque image, à citer (CC BY-SA : partage à
  l'identique des images redistribuées).

## Architecture

```
wrmatch/            ← logique, sans dépendance à l'interface
  io.py             import ZIP / CSV / GeoJSON / EXIF
  osm.py            rues OSM : Overpass (tuiles + cache + repli) ou fichier .osm
  matching.py       recalage (STRtree shapely, UTM pyproj)
  pipeline.py       API publique : run_matching() → MatchResult
  export.py         CSV, Excel, GeoJSON, ZIP des images annotées
  __main__.py       CLI
  damage.py         détection des dégradations (ONNX Runtime) et dessin des boîtes
  segments.py       découpage des rues en segments, indice pondéré et score
apps/
  streamlit_app.py  interface Streamlit (affichage uniquement)
models/             modèle ONNX des dégradations
tests/              tests hors-ligne (réseau synthétique)
tools/make_demo.py  faux export le long de rues réelles, avec vérité terrain
                    (--photos DIR : vraies photos de route au lieu de vignettes)
tools/panoramax_collect.py  images Panoramax d'une commune → export WebRecord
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
