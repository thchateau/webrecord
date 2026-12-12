# Modèles de dégradations de chaussée : fichiers et entraînement

Ce document décrit les sept modèles utilisables dans l'application de recalage
WebRecord : leurs données, leur préparation, leurs réglages d'entraînement,
la machine utilisée et leurs résultats. Tous les chiffres viennent des
journaux et des fichiers de configuration des entraînements.

| Dossier | Modèle | Tâche | Données | Classes | Machine |
|---|---|---|---|---|---|
| `road_damage_yolo26s` | YOLO26s, 640 px | détection (boîtes) | RDD2022 | 4 | Mac M4 Pro |
| `extend_model` | YOLO26s, 640 px | détection | extend_model | 8 | Mac M4 Pro |
| `extend_model_x` | YOLO26x, 1024 px | détection | extend_model | 8 | hpc2, H100 NVL |
| `extend_model_x9` | YOLO26x, 1024 px | détection | extend_model + RDD2022 | 9 | hpc2, H100 NVL |
| `extend_model_seg` | SegFormer-B5 | segmentation sémantique | extend_model + RDD2022 | 9 | hpc2, H100 NVL |
| `extend_model_seg_nid` | SegFormer-B5 | segmentation sémantique, nids de poule renforcés | extend_model + RDD2022 + pseudo-masques SAM 2 | 9 | hpc2, H100 NVL |
| `extend_model_pano` | EoMT ViT-L (DINOv2), 1280 px | segmentation panoptique (objets séparés) | extend_model + RDD2022 + pseudo-masques SAM 2 | 9 | hpc2, H100 NVL |

## Contenu de chaque dossier

| Fichier | Rôle |
|---|---|
| `<nom>.onnx` | modèle pour l'inférence (ONNX Runtime), à poser dans `recalage/models/` |
| `<nom>.json` | titre, classes, format d'entrée et de sortie ; pour la segmentation et le panoptique, seuils et scores de validation (et classes « objet » pour le panoptique) |
| `*.pt` | poids PyTorch (Ultralytics, checkpoint de `train_semseg.py` ou de `train_eomt.py`), pour réexporter ou affiner |
| `args.yaml`, `results.csv` | YOLO : tous les réglages Ultralytics, et les métriques à chaque époque |
| `config.json`, `history.json`, `val_best.json` | SegFormer et EoMT : arguments de l'entraînement, métriques à chaque époque, validation complète du meilleur modèle |

Pour utiliser un modèle dans le recalage, copier `<nom>.onnx` et `<nom>.json`
dans `recalage/models/` : il apparaît dans la liste « Modèle » de
l'application (`python -m wrmatch --list-models` en ligne de commande).

Le code des entraînements est dans le dépôt, dossier `degradations/` :
`train.py`, `hyp.yaml`, `merged_training.py` (YOLO), `prepare_semseg.py`,
`sam_pseudo_masks.py`, `train_semseg.py` (SegFormer), `prepare_panoptic.py`,
`train_eomt.py` (EoMT), `export_onnx.py`, `export_semseg_onnx.py`,
`export_eomt_onnx.py`, et les scripts Slurm de `degradations/hpc2/`.

---

## Données

### RDD2022

Base publique de dégradations routières (Arya et al., *RDD2022: A
multi-national image dataset for automatic road damage detection*,
Geoscience Data Journal 11(4), 2024), téléchargée depuis FigShare
(`download_rdd2022.py`, archive de 13,3 Go).

- **Pays retenus** : Japon, Inde, République tchèque, États-Unis,
  China_MotorBike, soit les caméras embarquées. Norvège (panoramiques
  3650×2035) et China_Drone (vue aérienne) sont exclus.
- **Annotations** : boîtes englobantes seulement (XML Pascal VOC), 4 classes
  gardées : D00 fissure longitudinale, D10 fissure transversale, D20
  faïençage, D40 nid de poule.
- **Préparation** (`prepare_dataset.py`) : conversion en YOLO, images sans
  dégradation limitées à 10 %, **10 % de validation tirés par pays** (graine
  fixe). La partie `test` du challenge n'a pas d'étiquettes et n'est pas
  utilisée.
- **Taille** : 18 972 images d'entraînement, 2 107 de validation.

### extend_model (dataset road-surface-inspection)

Export CVAT vers Hugging Face du projet CVAT 152 : images de routes
françaises, objets annotés en **masques de segmentation** (COCO RLE) dans
des fichiers Parquet.

- **Préparation en détection** (`prepare_extend.py`) : chaque masque devient
  la boîte qui l'englobe (identique au pixel près à la `bbox` CVAT). Les
  images AVIF ou WebP déclarées JPEG sont réencodées en JPEG (qualité 95).
- **Classes** :

  | Classe | Classes CVAT d'origine |
  |---|---|
  | fissure_longitudinale | Fissure, attribut `Orientation` = Longitudinale |
  | fissure_transversale | Fissure, attribut `Orientation` = Transversale |
  | reparation | Autre réparation + Découpe |
  | faiencage | Faïençage |
  | arrachement | Arrachement superficiel + Arrachement profond |
  | pontage | Pontage |
  | glacage_ressuage | Glaçage ou Ressuage |
  | degradation_rive | Dégradation de rive |
  | nid_de_poule | Nid de poule |

  Les modèles à 8 classes (`extend_model`, `extend_model_x`) ont été
  entraînés avant la séparation des fissures : ils ont une seule classe
  `fissure`. Les fissures sans orientation renseignée (8 % du train : « Non
  renseigné », « Diverse », « Non orienté ») reçoivent dans les modèles à
  9 classes une étiquette « fissure d'orientation inconnue », apprise comme
  une fissure sans imposer l'orientation.
- **Objets retirés** : Émergence, Zone d'émergence dégradée, Orniérage très
  marqué, Pavés dégradés, Reflet météo.
- **Images gardées** : toutes les images annotées en segmentation, et les
  images taguées « Route saine » comme exemples négatifs. **Exclues** :
  celles taguées « Ne pas utiliser », et celles qui n'ont que des tags de
  classification (dégradations non dessinées).
- **Découpage** : celui du dataset, soit 32 205 images d'entraînement,
  7 560 de validation et 65 de test.
- **Boîtes d'entraînement** : fissures longitudinales 12 633, transversales
  7 013, orientation inconnue 2 064, réparation 25 247, faïençage 11 335,
  arrachement 17 505, pontage 4 448, glaçage / ressuage 3 916, dégradation
  de rive 987, nid de poule 721.
- **Validation** : la classe nid de poule n'y compte que 37 objets sur 31
  images ; ses scores varient donc beaucoup d'un modèle à l'autre.

### Regroupement extend_model + RDD2022 (`merge_datasets.py`)

Les 4 classes RDD2022 sont fusionnées avec les classes communes
d'extend_model (D00 → fissure_longitudinale, D10 → fissure_transversale,
D20 → faiencage, D40 → nid_de_poule). Les 5 autres classes n'existent que
dans extend_model. Total : 51 177 images d'entraînement.

Sur une image RDD, une réparation visible n'est pas dessinée : elle ne doit
pas être apprise comme du fond. Chaque image porte donc sa source
(`sources.json`), et les entraînements ignorent sur les images RDD les
erreurs des 5 classes qu'elles n'annotent pas.

---

## Modèles de détection (YOLO26, Ultralytics)

Réglages communs aux quatre modèles :

- **Architecture** : YOLO26 (Ultralytics 8.4), pré-entraîné sur COCO ;
- **Optimiseur** : choix automatique d'Ultralytics, lr0 0,01, lrf 0,01,
  décroissance en cosinus, échauffement de 3 époques, momentum 0,937,
  weight decay 0,0005, gradients accumulés jusqu'à 64 images (nbs 64),
  précision mixte, graine 1337 ;
- **Arrêt** : patience de 30 époques sans progrès de la validation ;
  `best.pt` est le meilleur modèle selon Ultralytics (0,1 × mAP50 +
  0,9 × mAP50-95) ;
- **Augmentations** (`hyp.yaml`), pensées pour des images prises depuis un
  véhicule :

  | Réglage | Valeur | Raison |
  |---|---|---|
  | `fliplr` | 0,5 | une fissure longitudinale le reste en miroir |
  | `flipud`, `degrees`, `shear`, `perspective` | 0 | la perspective de la route est fixe ; une rotation élargirait les boîtes des fissures fines et mélangerait longitudinale et transversale |
  | `hsv_h`, `hsv_s`, `hsv_v` | 0,015 / 0,6 / 0,45 | soleil, ombres, chaussée mouillée, capteurs différents |
  | `scale`, `translate` | 0,5 / 0,1 | caméras et résolutions variées |
  | `mosaic` | 1, coupée les 15 dernières époques | plus de contexte et de petits objets par lot, puis fin sur des images réelles |
  | `mixup`, `cutmix`, `copy_paste` | 0 | superposer deux routes crée de fausses fissures |

- **Export ONNX** (`export_onnx.py`) : entrée `images` `[1, 3, S, S]` RGB
  0–1, image redimensionnée sans déformation et centrée sur fond gris 114 ;
  sortie `[1, 4 + nc, N]` (cx cy w h puis un score par classe), NMS par
  classe à faire ensuite (IoU 0,7). Le script vérifie que l'ONNX donne les
  mêmes détections que PyTorch.

Les mAP de ce document sont celles de la validation Ultralytics, au seuil
de confiance 0,001.

### `road_damage_yolo26s` : RDD2022, 4 classes

- **Données** : RDD2022 seul (18 972 / 2 107 images).
- **Réglages** : YOLO26s, 640 px, batch 16, 120 époques au maximum.
- **Machine** : Mac M4 Pro (GPU Apple, PyTorch `mps`).
- **Déroulement** : arrêté à l'époque 80, meilleur modèle à l'époque 74.
- **Résultat** (validation RDD, 2 107 images) :

  | | mAP50 | mAP50-95 |
  |---|---|---|
  | toutes classes | 0,672 | 0,352 |
  | toutes classes, entrée fixe 640×640 comme l'ONNX | 0,652 | 0,332 |
  | D00 fissure longitudinale | 0,720 | 0,423 |
  | D10 fissure transversale | 0,660 | 0,324 |
  | D20 faïençage | 0,723 | 0,393 |
  | D40 nid de poule | 0,586 | 0,268 |

- **Limite** : entraîné sur des routes étrangères (Japon, Inde, etc.) ; sur
  les routes françaises, préférer les modèles extend_model.

### `extend_model` : YOLO26s, 8 classes

- **Données** : extend_model en détection, 8 classes (une seule classe
  `fissure`).
- **Réglages** : YOLO26s, 640 px, batch 16, 50 époques.
- **Machine** : Mac M4 Pro (`mps`), 18,6 h.
- **Déroulement** : 50 époques, meilleur modèle à l'époque 36.
- **Résultat** (validation extend_model, 7 560 images) : mAP50 **0,241**,
  mAP50-95 0,140.

  | Classe | mAP50 | mAP50-95 |
  |---|---|---|
  | fissure | 0,284 | 0,159 |
  | reparation | 0,412 | 0,271 |
  | faiencage | 0,423 | 0,257 |
  | arrachement | 0,157 | 0,088 |
  | pontage | 0,291 | 0,172 |
  | glacage_ressuage | 0,104 | 0,057 |
  | degradation_rive | 0,086 | 0,049 |
  | nid_de_poule | 0,174 | 0,072 |

- **Usage** : le plus rapide des modèles extend_model (environ 0,1 s par
  image sur CPU).

### `extend_model_x` : YOLO26x 1024 px, 8 classes

- **Données** : les mêmes que `extend_model` (8 classes).
- **Réglages** : YOLO26x, **1024 px**, batch 10 (choisi avec
  `hpc2/probe.slurm`), 100 époques au maximum.
- **Machine** : cluster hpc2 du Mésocentre UCA, nœud hpcgpu02, GPU NVIDIA
  H100 NVL (94 Go) ; job Slurm 11999141, 7 h 41. Le dataset est copié sur le
  disque local du nœud au début du job.
- **Déroulement** : arrêt anticipé à l'époque 50, meilleur modèle à
  l'époque 20 (en 7,5 h d'entraînement).
- **Résultat** (validation extend_model, 7 560 images) : mAP50 **0,325**,
  mAP50-95 0,196.

  | Classe | mAP50 | mAP50-95 |
  |---|---|---|
  | fissure | 0,383 | 0,222 |
  | reparation | 0,488 | 0,334 |
  | faiencage | 0,497 | 0,313 |
  | arrachement | 0,246 | 0,142 |
  | pontage | 0,385 | 0,242 |
  | glacage_ressuage | 0,123 | 0,070 |
  | degradation_rive | 0,165 | 0,093 |
  | nid_de_poule | 0,313 | 0,149 |

- **Usage** : le meilleur détecteur sur les routes françaises, plus lent
  que YOLO26s.

### `extend_model_x9` : YOLO26x 1024 px, 9 classes, extend_model + RDD2022

- **Données** : regroupement extend_model + RDD2022 (51 177 images
  d'entraînement), fissures séparées en longitudinales et transversales.
- **Particularités** (`merged_training.py`) :
  - sur les images RDD, la perte de classification des 5 classes propres à
    extend_model est ignorée ;
  - les 4 images d'une mosaïque viennent de la même source ;
  - les fissures d'orientation inconnue sont apprises comme « fissure »,
    sans pénaliser le choix de l'orientation ;
  - le meilleur modèle est choisi sur la validation extend_model (routes
    françaises, toutes classes annotées).
- **Réglages** : YOLO26x, 1024 px, batch 10, 100 époques au maximum.
- **Machine** : hpc2, nœud hpcgpu03, H100 NVL ; job 11999788, 12 h 58.
- **Déroulement** : arrêt anticipé à l'époque 55, meilleur modèle à
  l'époque 25.
- **Résultat sur extend_model** (7 560 images) : mAP50 **0,305**,
  mAP50-95 0,185.

  | Classe | mAP50 | mAP50-95 |
  |---|---|---|
  | fissure_longitudinale | 0,332 | 0,205 |
  | fissure_transversale | 0,262 | 0,137 |
  | reparation | 0,479 | 0,329 |
  | faiencage | 0,510 | 0,326 |
  | arrachement | 0,250 | 0,145 |
  | pontage | 0,395 | 0,250 |
  | glacage_ressuage | 0,123 | 0,069 |
  | degradation_rive | 0,115 | 0,064 |
  | nid_de_poule | 0,275 | 0,139 |

- **Résultat sur RDD2022** (2 107 images, 4 classes communes) : mAP50
  **0,675**, mAP50-95 0,353 (fissure longitudinale 0,710, transversale
  0,653, faïençage 0,717, nid de poule 0,618).
- **Comparaison avec `extend_model_x`** : en regroupant les deux classes de
  fissures pour comparer à classes égales, 0,317 contre 0,325 en mAP50 sur
  extend_model. RDD2022 n'améliore donc pas les routes françaises, mais ce
  modèle fonctionne aussi bien que `road_damage_yolo26s` sur RDD et sépare
  les orientations de fissures.

---

## Modèles de segmentation sémantique (SegFormer-B5)

Ces modèles colorent chaque pixel au lieu de tracer des boîtes, ce qui
donne la forme et la surface des dégradations.

### Préparation des masques (`prepare_semseg.py`)

À partir des masques RLE d'extend_model et des boîtes RDD2022, mêmes images
et même découpage que le regroupement : 51 177 images d'entraînement
(32 205 extend_model, 18 972 RDD), 7 560 + 2 107 de validation.

Valeurs des masques : 0 fond, 1 à 9 les classes, 10 fissure d'orientation
inconnue, 255 inconnu.

- **extend_model** : chaque masque est peint avec sa classe. Quand des
  masques se recouvrent (0,4 % des pixels, 3,7 % des pixels dégradés), la
  classe la plus localisée l'emporte, dans cet ordre : réparation, glaçage,
  rive, faïençage, arrachement, fissures, pontage, nid de poule. Un objet
  sans masque devient « inconnu » dans sa boîte.
- **RDD2022** : fond hors des boîtes, inconnu dans les boîtes. Ce fond ne
  vaut que pour les 4 classes que RDD annote ; pour les 5 autres, un pixel
  RDD n'est jamais considéré comme du fond.

### Réglages communs

- **Architecture** : SegFormer-B5 (Hugging Face `transformers` 4.57),
  initialisé avec les poids NVIDIA Cityscapes
  `nvidia/segformer-b5-finetuned-cityscapes-1024-1024` (tête remplacée).
  **Une sortie sigmoïde indépendante par classe**, pas de softmax : une
  classe inconnue sur une image n'oblige pas à choisir entre les autres.
- **Perte**, calculée seulement sur les pixels connus pour chaque classe :
  - BCE + Dice ;
  - fissure d'orientation inconnue : seul « longitudinale ou transversale »
    est demandé (maximum des deux sorties égal à 1) ;
  - boîtes RDD : perte de projection (type BoxInst) : le masque de la classe
    doit toucher chaque ligne et chaque colonne de la boîte.
- **Images** : redimensionnées à 1536 px de large (facteur aléatoire
  0,75–1,25), découpes aléatoires de 768 × 768 px, miroir gauche-droite
  (p 0,5), contraste ×0,8–1,2 et luminosité ±20.
- **Optimisation** : AdamW, lr 6e-5 pour l'encodeur et 6e-4 pour la tête,
  weight decay 0,01 ; échauffement linéaire de 1 500 itérations puis
  décroissance linéaire jusqu'à 0 ; gradients plafonnés à 1 ; bfloat16 ;
  batch 8 ; 30 époques de 6 397 itérations.
- **Validation** : IoU par classe au seuil 0,5, sur 1 500 images extend_model
  à chaque époque (les seules avec de vrais masques) ; le meilleur modèle
  (`best.pt`, meilleur mIoU) est ensuite mesuré sur les **7 560 images**
  (`val_best.json`). Les scores ci-dessous sont ceux de cette validation
  complète.
- **Machine** : hpc2, GPU H100 NVL, environ 38 min par époque (24 images/s,
  44 Go de mémoire GPU).
- **Export ONNX** (`export_semseg_onnx.py`) : normalisation et sigmoïde dans
  le graphe ; entrée `image` RGB 0–255, hauteur et largeur multiples de 32
  (1536 px de large conseillé) ; sortie `probs` `[1, 9, H/4, W/4]`. PyTorch
  et ONNX donnent les mêmes pixels (100 % sur les images testées). Environ
  2 s par image sur CPU.
- **Dans le recalage** : chaque zone connexe au-dessus de 0,5 devient une
  « boîte » avec un score (probabilité moyenne) et une surface en pixels ;
  les zones sont affichées en couleur sur les images.

### `extend_model_seg` : segmentation de référence

- **Données** : masques extend_model + boîtes RDD2022, sans traitement
  particulier des nids de poule.
- **Machine** : hpc2, nœud hpcgpu03 ; job 12011588, 18 h 22.
- **Déroulement** : 30 époques, meilleur modèle à l'époque 29.
- **Résultat** (validation complète, 7 560 images, IoU) :

  | Classe | IoU |
  |---|---|
  | faiencage | 0,644 |
  | pontage | 0,553 |
  | reparation | 0,414 |
  | fissure_longitudinale | 0,299 |
  | fissure_transversale | 0,271 |
  | arrachement | 0,229 |
  | glacage_ressuage | 0,191 |
  | nid_de_poule | 0,162 |
  | degradation_rive | 0,134 |
  | **mIoU** | **0,322** |
  | fissures, toutes orientations | 0,363 |

### `extend_model_seg_nid` : nids de poule renforcés

Les nids de poule ne représentent que 0,01 % des pixels extend_model
(491 images d'entraînement, 31 de validation). Quatre changements par
rapport à `extend_model_seg` :

1. **Pseudo-masques SAM 2** (`sam_pseudo_masks.py`) : SAM 2.1 large
   (`facebook/sam2.1-hiera-large`), guidé par chacune des 5 348 boîtes de
   nid de poule RDD de l'entraînement. Un masque est gardé si le score de
   SAM est au moins 0,75 et s'il couvre 15 à 95 % de sa boîte ; dans ce
   masque, les pixels inconnus deviennent « nid de poule ». Le reste de la
   boîte reste inconnu, avec la perte de projection. **3 039 boîtes sur
   5 348 (57 %)** ont reçu un masque, soit environ 5 fois plus de nids de
   poule détourés qu'extend_model seul (721).
2. **Suréchantillonnage** : les 3 509 images d'entraînement qui contiennent
   un nid de poule sont tirées **4 fois plus souvent**, et une découpe sur
   deux est centrée sur un nid de poule (décalage aléatoire de ±1/4 de la
   découpe).
3. **Poids 3** des pixels positifs « nid de poule » dans la BCE.
4. **Validation par époque** : les 31 images extend_model avec nid de poule
   sont toujours incluses, plus une **mesure par objet** sur les images de
   validation qui en contiennent (31 extend_model, 336 RDD) : rappel (une
   boîte est trouvée si le masque prédit en couvre au moins 10 %) et
   fausses alarmes par image (zones de plus de 100 pixels qui ne touchent
   aucune boîte).

- **Machine** : hpc2, nœud simatlabgpu02, H100 NVL ; job 12014333, 19 h 47.
- **Déroulement** : 30 époques, meilleur mIoU à l'époque 22 (modèle livré).
  `best_nid_de_poule.pt` (époque 12, meilleure IoU nid de poule sur la
  validation par époque) n'a pas été mesuré sur la validation complète et
  n'est pas livré.
- **Résultat** (validation complète, 7 560 images, IoU) :

  | Classe | `extend_model_seg` | **`extend_model_seg_nid`** |
  |---|---|---|
  | **nid_de_poule** | 0,162 | **0,335** |
  | faiencage | 0,644 | 0,645 |
  | pontage | 0,553 | 0,550 |
  | reparation | 0,414 | 0,410 |
  | fissure_longitudinale | 0,299 | 0,293 |
  | fissure_transversale | 0,271 | 0,287 |
  | arrachement | 0,229 | 0,188 |
  | glacage_ressuage | 0,191 | 0,186 |
  | degradation_rive | 0,134 | 0,101 |
  | **mIoU** | 0,322 | **0,333** |
  | fissures, toutes orientations | 0,363 | 0,356 |

- **Mesure par objet (nids de poule)** :

  | | Objets | Rappel | Fausses alarmes / image |
  |---|---|---|---|
  | validation RDD2022 | 649 | 81 % | 1,7 |
  | validation extend_model | 37 | 41 % | 0,13 |

- **Bilan** : l'IoU des nids de poule double sans pénaliser les autres
  classes (mIoU en hausse ; seuls arrachement et dégradation de rive
  perdent 3 à 4 points). Sur les routes françaises, le modèle reste prudent :
  peu de fausses alarmes, mais moins d'un nid de poule sur deux trouvé, faute
  d'exemples (31 images de validation).

## Modèle de segmentation panoptique (EoMT)

### `extend_model_pano` : réparations et nids de poule comptés un par un

- **Principe** : segmentation panoptique. Deux classes sont des **objets**
  (`reparation`, `nid_de_poule`) : chaque instance est un segment séparé,
  même collée à une autre. Les sept autres sont des **zones** (une région par
  classe et par image).
- **Modèle** : EoMT (Encoder-only Mask Transformer, Kerssies et al.,
  CVPR 2025), ViT-L DINOv2, 200 requêtes, entrée carrée 1280 px, masques au
  1/4. Initialisation : `tue-mps/coco_panoptic_eomt_large_1280` (COCO
  panoptique, licence MIT) ; la couche de classes (134 → 9 + « pas
  d'objet ») est réinitialisée. L'attention masquée d'EoMT n'est pas utilisée.
- **Données** (`prepare_panoptic.py`) :
  - extend_model : chaque objet CVAT « réparation » ou « nid de poule » qui a
    un masque devient une instance (30 216 réparations, 776 nids de poule) ;
  - RDD2022 : une instance par nid de poule détouré par SAM 2 (pseudo-masques
    de `extend_model_seg_nid`), 2 019 instances. Seules les **1 536 images
    dont tous les nids de poule ont un masque** sont gardées : ailleurs, un
    nid de poule sans masque serait appris comme « pas d'objet » ;
  - entraînement : 33 741 images (dont 1 536 RDD) ; validation : les 7 560
    images extend_model de `extend_model_seg`.
- **Perte** (EoMT / Mask2Former) : appariement hongrois requêtes ↔ segments,
  entropie croisée des classes (poids 2, « pas d'objet » pondéré 0,1), BCE
  (poids 5) et Dice (poids 5) sur 12 544 points par masque, dont 75 % parmi
  les plus incertains ; sur la sortie finale et les 4 sorties
  intermédiaires. Seuls les pixels connus comptent (inconnu, fissure
  d'orientation inconnue, objet sans instance et complément sont ignorés). Sur
  les images RDD, seule la classe nid de poule est annotée : les logits des
  autres classes sont neutralisés (ni cible, ni « pas d'objet » imposé).
- **Augmentations** : grand côté = 1280 × U(0,8 ; 1,25), découpe 1280 × 1280
  complétée par la couleur moyenne, miroir horizontal, contraste et
  luminosité ±20 %. Images avec nid de poule tirées 4 fois plus souvent, une
  découpe sur deux centrée sur un nid de poule.
- **Optimisation** : AdamW, lr 1e-4, décroissance 0,8 par couche du ViT,
  weight decay 0,05, échauffement 1 000 itérations puis décroissance
  polynomiale (0,9) ; bfloat16, gradient checkpointing, gradients écrêtés à
  1 ; batch 8, 12 époques (4 217 itérations chacune).
- **Validation par époque** : 1 523 images (dont toutes celles avec nid de
  poule). Post-traitement : requêtes de score > 0,5, chaque pixel à la
  requête de plus grand score × probabilité, segment écarté s'il garde moins
  de 80 % de son masque, zones d'une même classe fusionnées. **PQ**
  (qualité panoptique, Kirillov et al.) par classe ; meilleur modèle choisi
  sur la PQ.
- **Machine** : hpc2, nœud hpcgpu02, H100 NVL ; job 12021967, 24 h 49
  (4,7 images/s, 69 Go). Un premier essai sans gradient checkpointing
  (job 12021586) a manqué de mémoire.
- **Déroulement** : PQ 0,195 après l'époque 1, 0,293 à l'époque 10
  (meilleure, modèle livré), 0,284 à l'époque 12.
- **Résultat** (validation complète, 7 560 images) :

  | Classe | PQ | IoU | IoU `extend_model_seg_nid` |
  |---|---|---|---|
  | reparation (objet) | 0,422 | 0,423 | 0,410 |
  | nid_de_poule (objet) | 0,174 | 0,113 | 0,335 |
  | faiencage | 0,474 | 0,649 | 0,645 |
  | pontage | 0,408 | 0,557 | 0,550 |
  | fissure_longitudinale | 0,220 | 0,328 | 0,293 |
  | fissure_transversale | 0,221 | 0,305 | 0,287 |
  | arrachement | 0,217 | 0,230 | 0,188 |
  | glacage_ressuage | 0,189 | 0,192 | 0,186 |
  | degradation_rive | 0,123 | 0,124 | 0,101 |
  | **moyenne** | **0,272** (objets 0,298, zones 0,265) | **0,325** | 0,333 |

  Objets (un segment prédit est juste s'il recouvre la vérité avec une IoU
  > 0,5) : réparations, rappel 59 %, précision 47 % ; nids de poule, rappel
  43 % (16 sur 37), précision 18 %.
- **Export** (`export_eomt_onnx.py`) : ONNX de 1,3 Go, entrée fixe
  1280 × 1280 (image réduite, complétée par la couleur moyenne), sorties
  « scores » [200, 9] et « masks » [200, 320, 320] ; le regroupement en objets
  et zones est fait par l'application (`PanopticDetector`). Mêmes segments
  qu'avec PyTorch (100 % des pixels sur 3 images de validation). Environ
  8 s par image avec ONNX Runtime sur le processeur du Mac M4 Pro.
- **Essai sur 50 images Panoramax** (Combronde, Puy-de-Dôme) : 51
  réparations sur 22 images, bien séparées ; mais 11 « nids de poule » sur
  10 images, dont ceux examinés sont de fausses alarmes, avec des scores de
  0,9 à 0,99 que le seuil de confiance n'écarte pas.
- **Bilan** : zones et fissures au niveau de SegFormer (fissures un peu
  meilleures) ; c'est le seul modèle qui sépare et compte les réparations.
  Les nids de poule restent mieux délimités par `extend_model_seg_nid`.

---

## Licences

- **RDD2022** : aucune licence indiquée sur FigShare ; les auteurs demandent
  de citer Arya et al. (2024).
- **Ultralytics YOLO** : AGPL-3.0. Un modèle entraîné avec et distribué dans
  une application en relève aussi, sauf licence commerciale Ultralytics.
- **SegFormer** (poids NVIDIA) : NVIDIA Source Code License, usage non
  commercial.
- **SAM 2** (Meta) : Apache 2.0.
- **EoMT** (poids TU Eindhoven, `tue-mps`) : MIT. DINOv2 (Meta) : Apache 2.0.
