# WebRecord

Webapp (PWA) qui enregistre une image **tous les N mètres** (20 m par défaut),
**floute personnes et véhicules** avec YOLOX directement dans le navigateur,
et **géolocalise** chaque image (EXIF GPS + CSV/GeoJSON).

Aucune image non floutée n'est écrite : la détection et le floutage se font en
mémoire avant l'encodage JPEG. Rien n'est envoyé à un serveur ; les images
restent dans le navigateur (IndexedDB) jusqu'à l'export ZIP.

## Chaîne de traitement

```
GPS (~1 Hz) ──► estimateur (extrapolation vitesse/cap, ~10 Hz) ──► déclencheur à la distance
                                                                     │
caméra / vidéo ──► copie de l'image ◄────────────────────────────────┘
                     │
                     ▼
     YOLOX (ONNX Runtime Web, WebGPU ou WASM) ──► floutage des boîtes
                     │
                     ▼
        JPEG + EXIF GPS ──► IndexedDB ──► export ZIP (images/, captures.csv, captures.geojson)
```

| Fichier | Rôle |
|---|---|
| `js/geo.js` | haversine, estimateur de position, déclencheur à la distance |
| `js/location-sources.js` | GPS de l'appareil, rejeu GPX, trajet synthétique, horloges |
| `js/frame-sources.js` | caméra, fichier vidéo, mire synthétique |
| `js/detector.js` | prétraitement, inférence et décodage YOLOX, NMS |
| `js/blur.js` | floutage / pixellisation / masque |
| `js/exif.js` | JPEG + tags GPS (piexifjs) |
| `js/storage.js` | IndexedDB, export ZIP (JSZip) |
| `sw.js` | cache hors-ligne (appli, bibliothèques, modèle) |

## Modèles

Modèles officiels YOLOX (Megvii, **Apache-2.0**), entraînés sur COCO :

```bash
scripts/get_models.sh nano        # 3,6 Mo, entrée 416 — recommandé sur téléphone
scripts/get_models.sh nano tiny   # + YOLOX-Tiny (20 Mo, plus précis)
```

Les fichiers vont dans `models/yolox_<nom>.onnx`. Classes floutées par défaut :
personne, vélo, voiture, moto, bus, camion.

Pour un export personnalisé (autre taille d'entrée, modèle réentraîné sur
visages/plaques) : `python tools/export_onnx.py -n yolox-nano -c yolox_nano.pth
--output-name yolox_nano.onnx` depuis le dépôt YOLOX ; le décodage de la
sortie (avec ou sans `--decode_in_inference`) est détecté automatiquement.

## Tester sur le Mac (sans GPS)

```bash
python3 -m http.server 8000
```

puis ouvrir <http://localhost:8000>. Dans **Sources (test / rejeu)** :

- **Position** : *Trajet synthétique* (cercle de 300 m à la vitesse choisie) ou
  *Rejeu d'une trace GPX* (horodatée).
- **Images** : *Caméra* (webcam), *Fichier vidéo* ou *Mire synthétique*.

Le plus réaliste : une vidéo de dashcam/GoPro **et** sa trace GPX. L'horloge
est alors celle de la vidéo : position = début GPX + décalage + temps vidéo.
Réglez le décalage si la vidéo et la trace ne démarrent pas ensemble.
(Pour extraire le GPX d'une vidéo GoPro : `gopro2gpx`, ou l'outil
*GoPro Telemetry Extractor*.)

## Tester sur le téléphone

**Par USB** (sans HTTPS) : activer le débogage USB sur le téléphone, ouvrir
`chrome://inspect` sur le Mac, *Port forwarding* `8000 → localhost:8000`, puis
ouvrir `http://localhost:8000` dans Chrome sur le téléphone.

**Sur GitHub Pages** (HTTPS, nécessaire pour la caméra et le GPS) :

```bash
git init && git add . && git commit -m "WebRecord"
gh repo create webrecord --public --source=. --push
gh api -X POST repos/{owner}/webrecord/pages -f "source[branch]=main" -f "source[path]=/"
```

L'appli est alors sur `https://<compte>.github.io/webrecord/`. Dans Chrome
Android : menu ⋮ → *Ajouter à l'écran d'accueil*. Les modèles `.onnx` doivent
être commités (ils sont servis comme fichiers statiques).

## Limites connues

- **L'écran doit rester allumé, appli au premier plan** : le navigateur
  suspend caméra et GPS en arrière-plan. L'appli demande un *Wake Lock*.
- **GPS ~1 Hz** : entre deux mesures la position est extrapolée (vitesse et
  cap constants, 2 s max). Le CSV indique `extrapolated` et `fix_age_ms`.
- **Résolution** = celle du flux vidéo (1080p demandé), pas celle du capteur photo.
- **Détection à 416 px** sur l'image entière : les petits objets lointains
  peuvent être manqués. Augmenter avec YOLOX-S (640) ou un découpage en tuiles.
- **Zones trop larges ignorées** (réglage « Largeur max d'une zone », 60 % par
  défaut) : élimine le capot / tableau de bord du véhicule porteur et les faux
  positifs couvrant toute la scène. Contrepartie : un véhicule ou un piéton
  *très* proche n'est pas flouté. Les zones ignorées sont listées dans le
  journal et comptées dans `captures.csv` (`n_ignored`).
- **Longues sessions** : les images s'accumulent dans le stockage du navigateur
  (comptez 300 à 500 Ko par image, soit 1,5 à 2,5 Go pour 100 km à 20 m).
  L'export est découpé en ZIP d'au plus 200 Mo (réglage « Taille max d'un
  ZIP », 0 = un seul fichier) : `webrecord_<date>_part01de12_…zip`, chacun
  avec ses images, son `captures.csv` et son `captures.geojson`. Un ZIP unique
  de plusieurs Go ferait planter l'onglet sur téléphone. En partage, chaque
  partie demande un appui (« Partager la partie 2/12 »). Si le stockage est
  plein, l'enregistrement s'arrête avec une alerte : exporter puis effacer.
- **Pas de détecteur visages/plaques** dédié : le floutage porte sur la boîte
  entière de la personne ou du véhicule.
- WASM mono-thread sur GitHub Pages (pas d'en-têtes COOP/COEP) : préférer un
  navigateur avec WebGPU (Chrome Android récent, Safari iOS 26+).
