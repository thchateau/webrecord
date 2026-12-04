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

Modèle : **YOLO26** (Ultralytics, 2026), pré-entraîné sur COCO. Sa tête
« NMS-free » sort directement les détections finales, ce qui simplifie
l'inférence ONNX. `--model yolo11s.pt` reste possible.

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

## 4. Exporter en ONNX

`train.py` le fait à la fin ; à la main :

```bash
.venv/bin/python export_onnx.py runs/rdd/yolo26s/weights/best.pt
```

Produit `best.onnx` et `best.json` (classes, format d'entrée et de sortie) :

- entrée `images` `[1, 3, 640, 640]`, RGB, valeurs 0–1, image redimensionnée
  en gardant les proportions et centrée sur fond gris 114 ;
- sortie `[1, 300, 6]` : `x1 y1 x2 y2 score classe` en pixels de l'entrée,
  **sans NMS à faire** ; garder les lignes avec `score ≥ seuil`.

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

## Licences

- RDD2022 : aucune licence n'est indiquée sur FigShare ; les auteurs
  demandent de citer Arya et al., *RDD2022: A multi-national image dataset
  for automatic road damage detection*, Geoscience Data Journal 11(4), 2024.
- Ultralytics YOLO : AGPL-3.0. Un modèle entraîné avec et distribué dans une
  application en relève aussi, sauf licence commerciale Ultralytics.
