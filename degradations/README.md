# Détection des dégradations de chaussée (YOLO26, RDD2022)

Entraîne un détecteur YOLO sur la base **RDD2022** (Crowdsensing-based Road
Damage Detection Challenge 2022, la base utilisée par
[oracl4/RoadDamageDetection](https://github.com/oracl4/RoadDamageDetection)),
sur le GPU d'un Mac (PyTorch, backend `mps`), puis l'exporte en **ONNX** pour
l'inférence sur les images WebRecord.

| Classe | Code RDD | Dégradation |
|---|---|---|
| 0 | D00 | fissure longitudinale |
| 1 | D10 | fissure transversale |
| 2 | D20 | faïençage (fissures en peau de crocodile) |
| 3 | D40 | nid de poule |

## Installation

```bash
cd degradations
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 1. Télécharger la base

```bash
.venv/bin/python download_rdd2022.py
```

Archive FigShare de 13,3 Go (les liens S3 du dépôt sekilab renvoient 403),
reprise automatique en cas de coupure. Seule la partie `train` des pays
choisis est extraite dans `data/RDD2022/`. Par défaut : Japan, India, Czech,
United_States, China_MotorBike (caméras embarquées). Norway (images
panoramiques 3650×2035, 9,9 Go) et China_Drone (vue aérienne) sont exclus ;
`--countries all` les ajoute.

## 2. Préparer train / val

```bash
.venv/bin/python prepare_dataset.py
```

RDD2022 n'annote que `train` (le `test` du challenge n'a pas d'étiquettes) :
le script convertit les XML Pascal VOC en YOLO, garde les 4 classes ci-dessus,
limite les images sans dégradation à 10 % et tire **10 % de validation par
pays** (graine fixe). Les images sont des liens symboliques. Sortie :
`data/rdd_yolo/rdd.yaml`.

## 3. Entraîner

```bash
.venv/bin/python train.py                         # YOLO26s, 120 époques max, mps
.venv/bin/python train.py --model yolo26n.pt      # plus léger (téléphone, web)
.venv/bin/python train.py --fraction 0.05 --epochs 2 --name essai   # essai rapide
.venv/bin/python train.py --resume runs/rdd/yolo26s/weights/last.pt
```

Modèle : **YOLO26** (Ultralytics, 2026), pré-entraîné sur COCO.
`--model yolo11s.pt` reste possible.

Résultats dans `runs/rdd/<nom>/` : courbes, matrice de confusion,
`weights/best.pt`. À la fin, le script affiche la mAP par classe et exporte
en ONNX.

### Augmentations (`hyp.yaml`)

Pensées pour des images de route prises depuis un véhicule :

| Réglage | Valeur | Pourquoi |
|---|---|---|
| `fliplr` | 0,5 | une fissure longitudinale reste longitudinale |
| `flipud`, `degrees`, `shear`, `perspective` | 0 | la perspective de la route est fixe ; une rotation élargit les boîtes des fissures fines et mélange D00 et D10 |
| `hsv_s`, `hsv_v` | 0,6 / 0,45 | soleil, ombres, chaussée mouillée, capteurs différents |
| `scale`, `translate` | 0,5 / 0,1 | caméras et résolutions variées (512 à 720 px) |
| `mosaic` | 1, coupée les 15 dernières époques | plus de contexte et de petits nids de poule par lot, puis fin sur des images réelles |
| `mixup`, `cutmix` | 0 | superposer deux routes crée de fausses fissures |

### Résultat (YOLO26s, arrêté à l'époque 80, meilleur modèle : époque 74)

Validation, 2 107 images :

| | mAP50 | mAP50-95 |
|---|---|---|
| Toutes classes (validation Ultralytics, lots rectangulaires) | 0,672 | 0,352 |
| Toutes classes (entrée fixe 640×640, comme l'ONNX) | 0,652 | 0,332 |
| D00 fissure longitudinale | 0,720 | 0,423 |
| D10 fissure transversale | 0,660 | 0,324 |
| D20 faïençage | 0,723 | 0,393 |
| D40 nid de poule | 0,586 | 0,268 |

## 4. Exporter en ONNX

`train.py` le fait à la fin ; à la main :

```bash
.venv/bin/python export_onnx.py runs/rdd/yolo26s/weights/best.pt
```

Produit `best.onnx` et `best.json` (classes, format d'entrée et de sortie) :

- entrée `images` `[1, 3, 640, 640]`, RGB, valeurs 0–1, image redimensionnée
  en gardant les proportions et centrée sur fond gris 114 ;
- sortie `[1, 8, 8400]` : pour chacune des 8400 positions, `cx cy w h` en
  pixels de l'entrée puis un score par classe (4) ; garder le meilleur score
  au-dessus du seuil, puis une **NMS par classe** (IoU 0,7).

`--e2e` exporte à la place la tête « NMS-free » de YOLO26 (sortie
`[1, 300, 6]` : `x1 y1 x2 y2 score classe`, sans NMS). Plus simple à
utiliser, mais moins précise sur ce modèle : mAP50 0,626 contre 0,652.

Le script vérifie que l'ONNX donne les mêmes détections que PyTorch. La classe
`OnnxDetector` d'`export_onnx.py` est une inférence de référence en NumPy et
ONNX Runtime, sans PyTorch :

```python
from PIL import Image
from export_onnx import OnnxDetector
det = OnnxDetector("best.onnx")
for x1, y1, x2, y2, score, cls in det(Image.open("photo.jpg"), conf=0.3):
    print(det.names[int(cls)], round(score, 2))
```

## Modèle extend_model (dataset road-surface-inspection)

Export CVAT↔HF du projet CVAT 152 : routes françaises, masques de
segmentation (COCO RLE) dans des fichiers Parquet. `prepare_extend.py` le
convertit en **YOLO détection** : chaque masque devient la boîte qui
l'englobe. Les boîtes obtenues sont identiques au pixel près aux `bbox`
enregistrées par CVAT.

```bash
.venv/bin/python prepare_extend.py --src ".../road-surface-inspection-dataset"
.venv/bin/python train.py --data data/extend_yolo/extend.yaml --project runs/extend_model --epochs 50
.venv/bin/python export_onnx.py runs/extend_model/yolo26s/weights/best.pt \
    --check-images data/extend_yolo/images/val \
    --title "extend_model – 8 classes (YOLO26s)" --install extend_model
```

`--install` copie le modèle dans `recalage/models/`, où l'application de
recalage le propose dans sa liste « Modèle ».

Quelques images sont stockées en AVIF ou WebP alors qu'elles sont déclarées
JPEG ; OpenCV ne lit pas l'AVIF. Le script les réencode en JPEG (qualité 95).

| Classe | Nom | Classes CVAT d'origine |
|---|---|---|
| 0 | fissure_longitudinale | Fissure, attribut `Orientation` = Longitudinale |
| 1 | reparation | Autre réparation + Découpe |
| 2 | faiencage | Faïençage |
| 3 | arrachement | Arrachement superficiel + Arrachement profond |
| 4 | pontage | Pontage |
| 5 | glacage_ressuage | Glaçage ou Ressuage |
| 6 | degradation_rive | Dégradation de rive |
| 7 | nid_de_poule | Nid de poule |
| 8 | fissure_transversale | Fissure, attribut `Orientation` = Transversale |

Orientation des fissures : l'attribut CVAT `Orientation` est rempli pour 92 %
des fissures du train (19 788 longitudinales, 9 601 transversales en tout).
Les autres (« Non renseigné », « Diverse », « Non orienté » : 2 064 boîtes
du train) reçoivent l'étiquette 9, déclarée dans le yaml :

```yaml
ambiguous:
  9: [0, 8]  # fissure_longitudinale ou fissure_transversale
```

`merged_training.py` (importé par `train.py`) apprend ces boîtes comme des
fissures, sans pénaliser le choix entre longitudinale et transversale. En
validation, les 38 fissures d'orientation inconnue sont retirées : les
métriques d'Ultralytics ne connaissent que les classes 0–8. Le visualiseur
affiche l'étiquette 9 comme `fissure_?`.

Pour réécrire seulement les étiquettes, sans réextraire les 40 Go d'images
(≈ 5 min, les attributs sont dans les parquet `data/training`) :

```bash
.venv/bin/python prepare_extend.py --labels-only --src ".../road-surface-inspection-dataset"
```

Les modèles extend_model entraînés avant ce découpage (YOLO26s 640 px,
YOLO26x 1024 px sur hpc2) ont 8 classes avec une seule classe `fissure` ;
les étiquettes d'avant sont gardées dans `data/extend_yolo_labels_v1/`.

Objets retirés : Emergence, Zone d'émergence dégradée, Orniérage très
marqué, Pavés dégradés, Reflet météo.

Images gardées :

- toutes les images annotées en segmentation. Si tous leurs objets sont
  retirés, le fichier d'étiquettes est vide ;
- les images taguées « Route saine » sans objet, comme exemples négatifs.

Images exclues :

- celles taguées « Ne pas utiliser » ;
- celles qui n'ont que des tags de classification : leurs dégradations n'ont
  pas été dessinées.

Le découpage train / val / test est celui du dataset. Les JPEG sont copiés
sans recompression dans `data/extend_yolo/`.

### Contrôler la qualité du dataset

`view_dataset.py` est un visualiseur Streamlit de n'importe quel dataset YOLO
détection. Il se lance avec l'environnement de `recalage` (Streamlit, ONNX
Runtime déjà installés) :

```bash
../recalage/.venv/bin/streamlit run view_dataset.py                                # extend_model
../recalage/.venv/bin/streamlit run view_dataset.py -- --data data/rdd_yolo/rdd.yaml
```

- **Statistiques** : images, images sans boîte, boîtes par classe, taille
  médiane des boîtes, histogramme des tailles, boîtes par image.
- **Galerie** : vignettes avec les boîtes.
- **Image** : une image en grand, avec la liste de ses boîtes et un zoom sur
  une boîte. On peut y superposer en pointillés les détections d'un modèle de
  `../recalage/models/`, pour repérer les dégradations non annotées et les
  annotations douteuses.

Filtres : split, classes présentes, images sans boîte, nombre de boîtes,
boîtes suspectes.

Une boîte est suspecte si elle couvre moins de 0,05 % ou plus de 50 % de
l'image. Par exemple, en validation, la moitié des 37 nids de poule sont des
boîtes de quelques dizaines de pixels.

#### Corriger les boîtes

Dans l'onglet **Image**, l'interrupteur « Éditer les boîtes » (activé par
défaut) permet de modifier les annotations à la souris :

| Geste | Effet |
|---|---|
| glisser sur le fond | nouvelle boîte, de la classe choisie |
| glisser une boîte | la déplacer |
| glisser une poignée | redimensionner la boîte sélectionnée |
| clic sur un pointillé du modèle | l'ajouter comme boîte, avec la classe prédite |
| Suppr | supprimer la boîte sélectionnée |
| 1 à 9, ou la liste « Classe » | changer la classe (parmi celles proposées) |
| Ctrl+Z, Échap | annuler, désélectionner (Échap sans sélection : quitter le plein écran) |
| ⛶ ou F | plein écran : l'éditeur couvre la fenêtre, on y passe d'une image à l'autre |
| → ou Entrée, ← (ou ◀ ▶) | enregistrer, puis image suivante / précédente |

Les modifications sont enregistrées avec « Enregistrer », et d'office quand
on change d'image (◀ ▶, flèches, boutons « précédente / suivante », numéro de
l'image). Elles sont perdues si l'on quitte l'éditeur (interrupteur, autre
split, page rechargée) sans changer d'image ; la barre d'outils signale
celles en attente.

L'enregistrement :

- réécrit le fichier d'étiquettes YOLO de l'image ;
- ajoute une ligne à `corrections.jsonl`, à la racine du dataset, avec les
  boîtes avant et après. La première ligne d'une image garde donc l'original ;
- supprime le cache `labels/<split>.cache` d'Ultralytics. Celui-ci n'est
  invalidé que si la taille totale des fichiers change, ce qu'un simple
  redimensionnement peut ne pas faire.

Les corrections ne portent que sur les fichiers YOLO :

- relancer `prepare_extend.py` les écrase. Pour beaucoup de corrections,
  mieux vaut les faire dans CVAT, qui reste la référence ;
- sur hpc2, l'entraînement lit `~/data/extend_yolo` et `~/data/rdd_yolo` :
  y recopier les étiquettes corrigées (`rsync -a data/extend_yolo/labels/
  hpc2:data/extend_yolo/labels/`, de même pour rdd_yolo).

#### Corriger le dataset regroupé

```bash
../recalage/.venv/bin/streamlit run view_dataset.py -- --data data/merged_yolo/merged.yaml
```

- chaque split montre toutes ses images (extend_model et RDD ; le yaml, lui,
  ne valide que sur extend_model), avec un filtre « Provenance » ;
- l'éditeur ne propose que les classes annotées par la source de l'image :
  les 9 pour extend_model, plus `fissure_?` en train ; les 4 communes pour
  RDD (fissures longitudinale et transversale, faiencage, nid_de_poule) ;
- une correction est écrite dans `merged_yolo` **et** dans le dataset source
  (`extend_yolo` ou `rdd_yolo`, classes reconverties : nid_de_poule → D40…),
  journal `corrections.jsonl` à la racine de la source. Un nouveau
  regroupement redonne donc les mêmes étiquettes.

Les dossiers sources sont lus dans `sources.json` (`roots`, `to_merged`),
écrit par `merge_datasets.py` depuis cette version : relancer le regroupement
si le visualiseur ne propose pas le filtre « Provenance ».

Le visualiseur lit aussi les splits donnés par une liste d'images (`.txt`),
comme `merged.yaml`.

## Regrouper extend_model et RDD2022

Les deux datasets ont 4 classes communes, fusionnées. Les 5 autres ne sont
annotées que dans extend_model :

| Classe | extend_model | RDD2022 | Boîtes (train) |
|---|---|---|---|
| fissure_longitudinale | Orientation = Longitudinale | D00 | 12 633 + 14 470 |
| fissure_transversale | Orientation = Transversale | D10 | 7 013 + 8 007 |
| (étiquette 9) | orientation inconnue | — | 2 064 |
| faiencage | faiencage | D20 | 11 335 + 8 885 |
| nid_de_poule | nid_de_poule | D40 | 721 + 5 348 |
| reparation, arrachement, pontage, glacage_ressuage, degradation_rive | oui | non annotées | extend_model seul |

```bash
.venv/bin/python merge_datasets.py            # → data/merged_yolo/ (≈ 40 s)
.venv/bin/python train.py --data data/merged_yolo/merged.yaml --project runs/merged --epochs 50
```

Les images ne sont pas copiées. Ce sont des liens physiques, sans espace
disque en plus, préfixés par leur source (`ext__…`, `rdd__…`).

`sources.json` donne les classes annotées par chaque source. Sur une image
RDD, une réparation visible n'est pas dessinée : elle ne doit pas être
apprise comme du fond. `merged_training.py`, importé par `train.py`, adapte
donc Ultralytics pour les datasets qui ont un `sources.json` :

- **perte de classification** : sur une image RDD, les erreurs des 5 classes
  propres à extend_model sont ignorées (poids 0). Les boîtes restent apprises.
  Ces 5 classes ne sont donc apprises que sur les images extend_model ;
- **mosaïque** : les 4 images d'une mosaïque viennent de la même source.
  Sans ce correctif, 8 mosaïques sur 10 mélangeraient les deux datasets.

Validation :

- `merged.yaml` valide sur les images extend_model seulement : c'est la
  cible (routes françaises) et toutes les classes y sont annotées. Le
  meilleur modèle est choisi sur ce score, directement comparable à celui
  d'extend_model ;
- à la fin, `train.py` valide aussi sur `merged_val_rdd.yaml`, qui mesure
  les 4 classes communes sur RDD.

Une époque compte environ 51 000 images, soit environ 35 min sur le Mac.

## Segmentation sémantique (masques extend_model + boîtes RDD2022)

```bash
.venv/bin/python prepare_semseg.py --src ".../road-surface-inspection-dataset"
.venv/bin/python prepare_semseg.py --src ... --limit 30 --out /tmp/essai   # essai rapide
```

`prepare_semseg.py` lit les masques RLE du dataset source (seuls les parquet
de `data/training/` servent : les images viennent de `data/extend_yolo` et
`data/rdd_yolo`, en liens physiques). Sortie `data/semseg/` :

| Dossier | Contenu |
|---|---|
| `images/{split}/` | `ext__…`, `rdd__…` (mêmes noms que `merged_yolo`) |
| `masks/{split}/` | PNG en mode palette : affichage en couleurs, valeurs lues avec `np.array(Image.open(m))` |
| `boxes/{split}/` | boîtes YOLO, classes de `merged.yaml` (pour une perte guidée par la boîte) |
| `semseg.json` | valeurs, couleurs, priorité, classes annotées par source |

Valeurs des masques : 0 fond, 1–9 les classes de `merged.yaml` (classe + 1),
10 fissure d'orientation inconnue, 255 inconnu.

- **extend_model** : chaque masque est peint avec sa classe. Quand des
  masques se recouvrent (0,4 % des pixels, 3,7 % des pixels dégradés), la classe la plus
  localisée l'emporte : réparation, glaçage, rive, faïençage, arrachement,
  fissures, pontage, nid de poule. Un objet sans masque (boîte CVAT seule)
  devient « inconnu » dans sa boîte ;
- **RDD2022** : fond hors des boîtes, inconnu dans les boîtes. Ce fond ne
  vaut que pour les 4 classes que RDD annote (`annotated` de `semseg.json`) ;
  pour les 5 autres, un pixel RDD n'est jamais du fond connu.

Les boîtes extend viennent de `data/extend_yolo/labels` (corrections du
visualiseur comprises), mais les masques du dataset source : une boîte
supprimée dans le visualiseur garde son masque.

### Entraîner SegFormer (`train_semseg.py`)

SegFormer-B5 (poids Cityscapes 1024, Hugging Face `transformers` < 5 : torch
2.5 sur hpc2), une sortie sigmoïde par classe. Chaque pixel n'est appris que
pour les classes où il est connu :

- extend_model : masque complet ; fissure d'orientation inconnue : seul
  max(longitudinale, transversale) = 1 est demandé ;
- RDD2022 : fond hors des boîtes pour ses 4 classes, rien pour les 5 autres ;
  dans une boîte, perte de projection (BoxInst) : le masque de la classe doit
  toucher chaque ligne et chaque colonne de la boîte.

Perte BCE + Dice + projection. Images redimensionnées à 1536 px de large,
découpes de 768 px. Validation : IoU par classe (seuil 0,5) sur 1 500 images
extend_model à chaque époque, toutes à la fin (`val_best.json`), plus une IoU
« fissure » toutes orientations confondues.

#### Nids de poule (classe rare)

Ils ne représentent que 0,01 % des pixels extend_model (491 images de train,
31 de validation) ; RDD2022 en a 7 fois plus, mais en boîtes. Par défaut
(`--focus nid_de_poule`) :

- **pseudo-masques SAM 2** des 5 348 boîtes RDD de train
  (`sam_pseudo_masks.py`, SAM 2.1 large guidé par la boîte, environ 0,7 s
  par image sur le Mac) : masque gardé si le score de SAM est ≥ 0,75 et s'il
  couvre de 15 à 95 % de la boîte ; le reste de la boîte reste inconnu.
  Masques bruts et scores dans `data/semseg/pseudo/` ;
- **suréchantillonnage** : leurs images sont tirées 4 fois plus souvent
  (`--repeat`), et une découpe sur deux est centrée sur un nid de poule
  (`--focus-crop`) ;
- **poids 3** de leurs pixels positifs dans la BCE (`--pos-weight`) ;
- **validation** : les 31 images de validation extend_model sont toujours
  incluses, plus une mesure par objet (rappel des boîtes couvertes à 10 %
  au moins, fausses alarmes par image) sur les images de validation
  extend_model et RDD qui en contiennent. `best_nid_de_poule.pt` garde le
  meilleur modèle pour cette classe, `best.pt` le meilleur mIoU.

```bash
.venv/bin/python sam_pseudo_masks.py --data data/semseg              # avant rsync vers hpc2
.venv/bin/python sam_pseudo_masks.py --limit 20 --dry-run --overlay /tmp/sam   # essai, superpositions
.venv/bin/python train_semseg.py --out /tmp/essai --limit 300 --epochs 1 --batch 4 --crop 384 --width 768 --device mps --pretrained ''
```

Sur hpc2 (`~/data/semseg`, voir plus haut ; reprise automatique depuis `last.pt`) :

```bash
# poids convertis en safetensors sur le Mac (torch 2.5 refuse les .bin)
.venv/bin/python -c "from transformers import SegformerForSemanticSegmentation as S; S.from_pretrained('nvidia/segformer-b5-finetuned-cityscapes-1024-1024').save_pretrained('pretrained/segformer-b5-cityscapes')"
rsync -a train_semseg.py pretrained hpc2 hpc2:degradations/
ssh hpc2 'cd ~/degradations && sbatch hpc2/train_semseg.slurm'   # → ~/runs/semseg/segformer_b5
```

Résultat (`segformer_b5`, 30 époques, meilleur : époque 29, validation complète
de 7 560 images, IoU) : faïençage 0,644, pontage 0,553, réparation 0,414,
fissure longitudinale 0,299, fissure transversale 0,271, arrachement 0,229,
glaçage 0,191, nid de poule 0,162, dégradation de rive 0,134 ; mIoU 0,322,
fissures toutes orientations 0,363.

Avec les nids de poule renforcés (`segformer_b5_nid`, voir plus haut ; meilleur :
époque 22, validation complète) : nid de poule **0,335** (×2), fissure
transversale 0,287, faïençage 0,645, pontage 0,550, réparation 0,410, fissure
longitudinale 0,293, arrachement 0,188, glaçage 0,186, dégradation de rive
0,101 ; mIoU 0,333. Par objet : 81 % des 649 nids de poule RDD trouvés
(1,7 fausse alarme par image), 41 % des 37 nids de poule extend_model
(0,13 fausse alarme par image).

#### Exporter pour le recalage (`export_semseg_onnx.py`)

Le graphe ONNX inclut la normalisation et la sigmoïde (entrée RGB 0–255, largeur
multiple de 32, sortie au quart de la résolution). La vérification compare
PyTorch et ONNX pixel à pixel (100 % identiques sur les images testées) :

```bash
scp hpc2:runs/semseg/segformer_b5/best.pt runs/semseg/segformer_b5.pt
.venv/bin/python export_semseg_onnx.py runs/semseg/segformer_b5.pt --check-images data/semseg/images/val \
    --title "extend_model – segmentation SegFormer-B5 (9 classes)" --install extend_model_seg
scp hpc2:runs/semseg/segformer_b5_nid/best.pt runs/semseg/segformer_b5_nid.pt
scp hpc2:runs/semseg/segformer_b5_nid/val_best.json runs/semseg/nid/
.venv/bin/python export_semseg_onnx.py runs/semseg/segformer_b5_nid.pt --val runs/semseg/nid/val_best.json \
    --title "extend_model – segmentation SegFormer-B5, nids de poule renforcés (9 classes)" --install extend_model_seg_nid
```

Les poids SegFormer de NVIDIA sont sous licence NVIDIA Source Code License
(usage non commercial).

## Segmentation panoptique (EoMT)

La segmentation panoptique sépare deux familles de classes :

- **objets**, comptés un par un : `reparation`, `nid_de_poule` ;
- **zones**, une région par classe et par image : fissures longitudinales et
  transversales, faïençage, arrachement, pontage, glaçage / ressuage,
  dégradation de rive.

Modèle : **EoMT** (Encoder-only Mask Transformer, CVPR 2025), un ViT-L
DINOv2 qui prédit directement 200 masques et leur classe, initialisé avec les
poids panoptiques COCO 1280 px (`tue-mps/coco_panoptic_eomt_large_1280`,
licence MIT). La variante DINOv3 demande `transformers` 5 et PyTorch ≥ 2.6,
indisponibles sur hpc2 (CentOS 7).

### Données (`prepare_panoptic.py`)

Ajoute à `data/semseg` une carte d'instances par image
(`inst/{split}/*.png`, 16 bits) :

- extend_model : chaque objet CVAT « réparation » ou « nid de poule » avec
  masque devient une instance (30 216 réparations, 776 nids de poule) ;
- RDD2022 : une instance par nid de poule détouré par SAM 2 (2 019). Seules
  les 1 536 images dont **tous** les nids de poule ont un masque sont gardées
  (`train_rdd_pano.txt`) : ailleurs, un nid de poule sans masque serait
  appris comme « pas d'objet ».

```bash
.venv/bin/python prepare_panoptic.py --src ".../road-surface-inspection-dataset"
```

### Entraînement (`train_eomt.py`)

- perte d'EoMT / Mask2Former : appariement hongrois, entropie croisée des
  classes (« pas d'objet » pondéré 0,1), BCE + Dice sur 12 544 points par
  masque (75 % parmi les plus incertains), sur la sortie finale et les 4
  sorties intermédiaires ;
- **étiquettes partielles** : seuls les pixels connus comptent (inconnu 255,
  fissure d'orientation inconnue, objet sans instance sont ignorés) ; sur les
  images RDD, seule la classe nid de poule est annotée, les autres sont
  masquées dans la classification (ni cible, ni « pas d'objet » imposé) ;
- entrée carrée de 1280 px : image redimensionnée (grand côté 1280 × 0,8 à
  1,25), découpe 1280 × 1280 complétée si besoin, miroir, contraste et
  luminosité ; nids de poule suréchantillonnés ×4, une découpe sur deux
  centrée sur l'un d'eux ;
- AdamW, lr 1e-4, décroissance 0,8 par couche du ViT, weight decay 0,05,
  échauffement de 1 000 itérations puis décroissance polynomiale ; bfloat16 ;
  batch 8 ; 12 époques ;
- l'attention masquée d'EoMT n'est pas utilisée : le modèle COCO a fini son
  recuit, on l'affine sans ;
- validation (images extend_model) : **PQ** par classe (qualité panoptique),
  PQ objets et zones, rappel et précision des objets, IoU par classe de la
  carte de classes (comparable à SegFormer). 1 500 images par époque (avec
  toutes celles qui ont un nid de poule), les 7 560 à la fin.

```bash
.venv/bin/python train_eomt.py --out /tmp/eomt --tiny --limit 30 --epochs 1 --batch 2 --device cpu   # essai
rsync -a train_eomt.py hpc2:degradations/ ; rsync -a hpc2/train_eomt.slurm hpc2:degradations/hpc2/
rsync -a pretrained/eomt-large-1280-coco-panoptic hpc2:degradations/pretrained/
rsync -a data/semseg/inst data/semseg/panoptic.json data/semseg/train_rdd_pano.txt hpc2:data/semseg/
ssh hpc2 'cd ~/degradations && sbatch hpc2/train_eomt.slurm'   # → ~/runs/panoptic/eomt_l_1280
```

Sur le Mac, le modèle 1280 px ne tient en mémoire qu'avec `--grad-ckpt`
(environ 0,1 image/s) : il sert seulement à vérifier le chargement.

Export pour le recalage (`export_eomt_onnx.py`) : le graphe contient la
normalisation, la softmax des classes et la sigmoïde des masques ; l'entrée est
fixe (1280 × 1280, image complétée par la couleur moyenne). Le regroupement des
requêtes en objets et zones se fait dans l'application (`PanopticDetector`),
avec les règles de la validation. ONNX et PyTorch donnent les mêmes segments
(100 % des pixels sur les images testées), environ 8 s par image sur CPU.

```bash
rsync -a hpc2:runs/panoptic/eomt_l_1280/{best.pt,config.json,history.json,val_best.json} runs/panoptic/eomt/
.venv/bin/python export_eomt_onnx.py runs/panoptic/eomt/best.pt --val runs/panoptic/eomt/val_best.json \
    --check-images data/semseg/images/val \
    --title "extend_model – panoptique EoMT-L (réparations et nids de poule comptés)" --install extend_model_pano
```

Résultats détaillés : `MODELES.md` (`extend_model_pano`).

## Entraîner sur le cluster HPC2 (Mésocentre UCA)

Le modèle extend_model a été entraîné sur le Mac en YOLO26s à 640 px.
`hpc2/` contient de quoi entraîner un modèle plus gros et plus précis,
**YOLO26x à 1024 px**, sur une carte GPU d'au moins 32 Go, via Slurm.

| Élément sur hpc2 | Emplacement |
|---|---|
| dataset | `~/data/extend_yolo` (copie de `data/extend_yolo`) |
| code | `~/degradations` (`train.py`, `hyp.yaml`, `export_onnx.py`, `merged_training.py`, `hpc2/`) |
| environnement Python | `~/envs/yolo` : conda, Python 3.12, PyTorch 2.5.1 CUDA 12.4, Ultralytics 8.4.227 |
| résultats | `~/runs/extend_model/<nom>/` ; journaux des jobs dans `~/degradations/hpc2/logs/` |

Les nœuds de hpc2 sont sous CentOS 7 (glibc 2.17). Beaucoup de paquets
récents n'y ont plus de binaires : PyTorch s'arrête à 2.5.1, et il n'y a pas
d'ONNX Runtime pour Python 3.12. L'environnement a été installé ainsi :

```bash
~/miniconda3/bin/conda create -y -p ~/envs/yolo python=3.12
E=~/envs/yolo/bin
$E/pip install numpy==2.2.6 pillow==11.3.0
$E/pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
$E/pip install --only-binary=:all: ultralytics==8.4.227 opencv-python==4.10.0.84 numpy==2.2.6 pandas onnx onnxslim pyyaml
```

`--only-binary=:all:` oblige pip à choisir des versions qui ont un binaire
pour ce système, au lieu de tenter une compilation qui échoue.
Les poids `yolo26x.pt` et `yolo26n.pt` (test AMP d'Ultralytics) et les
polices sont téléchargés d'avance depuis le nœud de connexion.

Envoyer le dataset et le code depuis le Mac (`rsync` reprend après une
coupure ; l'alias `hpc2` passe par le bastion, voir la documentation du
Mésocentre) :

```bash
rsync -a --partial --exclude '*.cache' data/extend_yolo hpc2:data/
rsync -a train.py hyp.yaml export_onnx.py merged_training.py hpc2 hpc2:degradations/
```

Sur hpc2, depuis `~/degradations` :

```bash
sbatch hpc2/probe.slurm                     # mémoire GPU selon le batch (≈ 1 h)
sbatch hpc2/train.slurm                     # entraînement
sbatch --export=ALL,BATCH=10 hpc2/train.slurm
squeue -u $USER                             # état des jobs
tail -f hpc2/logs/extend-yolo26x-<job>.out
```

- **GPU** : les jobs demandent une carte A100 ou H100 sur les partitions
  `pascal` (A100, 7 jours) ou `gpu` (3 jours), la première libre.
- **Batch** : `probe.slurm` fait quelques dizaines d'itérations réelles par
  taille de batch, mémoire plafonnée à 32 Go, et affiche le pic de mémoire et
  le débit. `train.slurm` utilise le batch retenu (`BATCH`, par défaut 8).
  Ultralytics accumule les gradients jusqu'à 64 images : un petit batch ne
  change pas le pas d'apprentissage effectif.
- **Données** : au début du job, le dataset est copié sur le disque local du
  nœud (`/storage/scratch/$USER`), plus rapide que le home en NFS. Cette
  copie est supprimée à la fin de l'entraînement.
- **Reprise** : la partition `gpu` limite un job à 3 jours. S'il existe déjà
  un `last.pt`, relancer `sbatch hpc2/train.slurm` reprend l'entraînement.
  Pour enchaîner d'avance :
  `j=$(sbatch --parsable hpc2/train.slurm); sbatch --dependency=afterany:$j hpc2/train.slurm`.
- **Fin** : validation par classe, comme sur le Mac. L'export ONNX se fait
  sur le Mac (pas d'ONNX Runtime sur hpc2 pour le vérifier). Récupérer le
  modèle et l'installer pour le recalage :

  ```bash
  scp hpc2:runs/extend_model/yolo26x_1024/weights/best.pt runs/extend_model/yolo26x_1024.pt
  .venv/bin/python export_onnx.py runs/extend_model/yolo26x_1024.pt --imgsz 1024 \
      --check-images data/extend_yolo/images/val --title "extend_model – YOLO26x 1024" --install extend_model_x
  ```

## Licences

- RDD2022 : aucune licence n'est indiquée sur FigShare ; les auteurs
  demandent de citer Arya et al., *RDD2022: A multi-national image dataset
  for automatic road damage detection*, Geoscience Data Journal 11(4), 2024.
- Ultralytics YOLO : AGPL-3.0. Un modèle entraîné avec et distribué dans une
  application en relève aussi, sauf licence commerciale Ultralytics.
