"""Prépare un dataset de segmentation sémantique : masques extend_model + boîtes RDD2022.

extend_model : les masques COCO RLE du dataset CVAT↔HF « road-surface-inspection »
(les mêmes objets que prepare_extend.py, mêmes regroupements de classes) sont
peints dans une carte de classes par image.

RDD2022 n'a que des boîtes : le masque vaut 0 (fond) hors des boîtes et 255
(inconnu) dans les boîtes ; les boîtes elles-mêmes sont gardées dans boxes/
pour une perte guidée par la boîte. Le fond RDD ne vaut que pour les classes
que RDD annote (fissures, faïençage, nid de poule, voir `annotated` dans
semseg.json) : pour les 5 autres, tout pixel RDD est inconnu.

Valeurs des masques (PNG en mode palette : l'image s'affiche en couleurs, et
np.array(Image.open(m)) donne directement les valeurs) :

      0  fond
    1–9  classes 0–8 de merged.yaml (valeur = classe + 1)
     10  fissure d'orientation inconnue (longitudinale ou transversale)
    255  inconnu (dans une boîte RDD, ou objet extend sans masque)

Quand des masques se recouvrent, la classe peinte en dernier l'emporte
(PRIORITY, de la plus étendue à la plus localisée) ; le nombre de pixels
concernés est affiché à la fin.

Sortie (data/semseg) :
    images/{split}/ext__….jpg, rdd__….jpg   liens physiques (aucun espace en plus)
    masks/{split}/<même nom>.png
    boxes/{split}/<même nom>.txt            boîtes YOLO, classes de merged.yaml (9 = orientation inconnue)
    {split}_{ext,rdd}.txt                   listes d'images par source
    semseg.json                             classes, valeurs, couleurs, classes annotées par source

    python prepare_semseg.py --src ".../road-surface-inspection-dataset"
    python prepare_semseg.py --src ... --limit 50        # essai rapide
    python prepare_semseg.py --src ... --sources ext     # sans RDD

Les boîtes extend viennent de data/extend_yolo/labels (corrections du
visualiseur comprises) ; les masques viennent toujours du dataset source : une
boîte supprimée dans le visualiseur garde son masque.
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from merge_datasets import NAMES, RDD_TO_MERGED, link
from prepare_extend import CLASS_OF, DROPPED, FISSURE_OF, SPLITS, rle_counts

HERE = Path(__file__).resolve().parent
AMBIGUOUS_VALUE = 10                     # fissure longitudinale ou transversale
IGNORE = 255
# Ordre de peinture (classes de NAMES ; 9 = fissure d'orientation inconnue) : la dernière l'emporte.
PRIORITY = [1, 5, 6, 2, 3, 0, 8, 9, 4, 7]
RANK = {c: i for i, c in enumerate(PRIORITY)}
COLORS = {                               # valeur → RGB
    0: (0, 0, 0),
    1: (230, 25, 75),                    # fissure_longitudinale
    2: (60, 180, 75),                    # reparation
    3: (255, 225, 25),                   # faiencage
    4: (245, 130, 48),                   # arrachement
    5: (0, 130, 200),                    # pontage
    6: (145, 30, 180),                   # glacage_ressuage
    7: (70, 240, 240),                   # degradation_rive
    8: (240, 50, 230),                   # nid_de_poule
    9: (255, 120, 120),                  # fissure_transversale
    AMBIGUOUS_VALUE: (170, 110, 40),     # fissure d'orientation inconnue
    IGNORE: (128, 128, 128),
}
PALETTE = [v for i in range(256) for v in COLORS.get(i, (0, 0, 0))]


def rle_mask(s: str, h: int, w: int) -> np.ndarray | None:
    """Masque booléen (h, w) du RLE COCO compressé (ordre colonne) ; None si la taille ne correspond pas."""
    cnts = rle_counts(s)
    if cnts.sum() != h * w:
        return None
    flat = np.repeat((np.arange(len(cnts)) % 2).astype(bool), cnts)
    return flat.reshape(w, h).T


def save_mask(arr: np.ndarray, path: Path) -> None:
    im = Image.fromarray(arr, mode="P")
    im.putpalette(PALETTE)
    im.save(path, optimize=False, compress_level=6)


def ext_class(name: str, attr: str | None) -> int | None:
    cls = CLASS_OF.get(name)
    if name == "Fissure":
        ori = (json.loads(attr) if attr else {}).get("Orientation", "absent")
        cls = FISSURE_OF.get(ori, 9)
    return cls


def ext_mask(objs: dict | None, w: int, h: int, counts: Counter) -> np.ndarray:
    arr = np.zeros((h, w), np.uint8)
    if not objs:
        return arr
    attrs = objs.get("attributes") or [None] * len(objs["source_label_names"])
    painted, boxes_only = [], []
    for name, has_mask, mask, bbox, attr in zip(objs["source_label_names"], objs["has_supported_segmentation_geometry"],
                                                objs["masks"], objs["bbox"], attrs):
        if name in DROPPED:
            continue
        cls = ext_class(name, attr)
        if cls is None:
            counts[f"inconnu:{name}"] += 1
            continue
        m = rle_mask(mask, h, w) if has_mask and mask else None
        if m is None:
            if has_mask and mask:
                counts["masque de taille différente de l'image"] += 1
            if bbox:
                bx, by, bw, bh = json.loads(bbox) if isinstance(bbox, str) else bbox
                boxes_only.append((bx, by, bx + bw, by + bh))
                counts["objet sans masque (boîte → inconnu)"] += 1
            continue
        painted.append((RANK[cls], cls, m))
    for _, cls, m in sorted(painted, key=lambda p: p[0]):
        v = AMBIGUOUS_VALUE if cls == 9 else cls + 1
        over = m & (arr != 0) & (arr != v)
        if over.any():
            counts["pixels recouverts par une autre classe"] += int(over.sum())
        arr[m] = v
        counts[f"masques:{'fissure (orientation inconnue)' if cls == 9 else NAMES[cls]}"] += 1
    for x1, y1, x2, y2 in boxes_only:
        sl = arr[max(0, int(y1)):min(h, int(np.ceil(y2))), max(0, int(x1)):min(w, int(np.ceil(x2)))]
        sl[sl == 0] = IGNORE
    return arr


def yolo_boxes(lines: list[str], mapping: dict | None) -> list[tuple[int, float, float, float, float]]:
    out = []
    for line in lines:
        p = line.split()
        if len(p) < 5:
            continue
        c = int(p[0]) if mapping is None else mapping.get(int(p[0]))
        if c is not None:
            out.append((c, *map(float, p[1:5])))
    return out


def process(out: str, jobs: list[tuple]) -> Counter:
    """jobs : (source, split, image, étiquettes YOLO, objets extend ou None)."""
    counts = Counter()
    out = Path(out)
    for src, split, img, lab, objs in jobs:
        img = Path(img)
        name = f"{src}__{img.name}"
        with Image.open(img) as im:
            w, h = im.size
        lines = Path(lab).read_text().splitlines() if lab and Path(lab).exists() else []
        boxes = yolo_boxes(lines, None if src == "ext" else RDD_TO_MERGED)
        if src == "ext":
            arr = ext_mask(objs, w, h, counts)
        else:
            arr = np.zeros((h, w), np.uint8)
            for _, cx, cy, bw, bh in boxes:
                x1, x2 = int((cx - bw / 2) * w), int(np.ceil((cx + bw / 2) * w))
                y1, y2 = int((cy - bh / 2) * h), int(np.ceil((cy + bh / 2) * h))
                arr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)] = IGNORE
        save_mask(arr, out / "masks" / split / f"{Path(name).stem}.png")
        link(img, out / "images" / split / name)
        (out / "boxes" / split / f"{Path(name).stem}.txt").write_text(
            "".join(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for c, cx, cy, bw, bh in boxes))
        vals, n = np.unique(arr, return_counts=True)
        for v, k in zip(vals.tolist(), n.tolist()):
            counts[f"px:{src}:{v}"] += k
        counts[f"images:{src}:{split}"] += 1
    return counts


def ext_objects(src: Path) -> dict[tuple[str, str], dict | None]:
    """(split, nom de fichier sans extension) → objets du dataset source (None : image négative)."""
    objs = {}
    for src_split, split in SPLITS.items():
        for f in sorted((src / "data" / "training" / src_split).glob("*.parquet")):
            for r in pq.read_table(f, columns=["sample_id", "objects"]).to_pylist():
                objs[(split, r["sample_id"].replace(":", "_"))] = r["objects"]
    return objs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, help="dossier road-surface-inspection-dataset (masques extend_model)")
    ap.add_argument("--ext", type=Path, default=HERE / "data" / "extend_yolo", help="sortie de prepare_extend.py")
    ap.add_argument("--rdd", type=Path, default=HERE / "data" / "rdd_yolo", help="sortie de download_rdd2022.py")
    ap.add_argument("--out", type=Path, default=HERE / "data" / "semseg")
    ap.add_argument("--sources", default="ext,rdd", help="sources à inclure (ext, rdd)")
    ap.add_argument("--limit", type=int, help="essai : nombre max d'images par source et par split")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    sources = a.sources.split(",")
    if "ext" in sources and not a.src:
        ap.error("--src est nécessaire pour les masques extend_model (ou --sources rdd)")

    if a.out.exists():
        shutil.rmtree(a.out)
    objs = ext_objects(a.src) if "ext" in sources else {}
    jobs, lists, missing = [], {}, Counter()
    for src, root in (("ext", a.ext), ("rdd", a.rdd)):
        if src not in sources:
            continue
        for split in SPLITS.values():
            idir = root / "images" / split
            if not idir.is_dir():
                continue
            for d in ("images", "masks", "boxes"):
                (a.out / d / split).mkdir(parents=True, exist_ok=True)
            imgs = sorted(p for p in idir.iterdir() if not p.name.startswith("."))[:a.limit]
            for img in imgs:
                o = None
                if src == "ext":
                    if (split, img.stem) not in objs:
                        missing[split] += 1
                        continue
                    o = objs[(split, img.stem)]
                jobs.append((src, split, str(img), str(root / "labels" / split / f"{img.stem}.txt"), o))
                lists.setdefault((split, src), []).append(f"./images/{split}/{src}__{img.name}")
    if missing:
        print(f"Images extend absentes du dataset source (ignorées) : {dict(missing)}")

    total = Counter()
    chunks = [jobs[i:i + 200] for i in range(0, len(jobs), 200)]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(process, str(a.out), c) for c in chunks]
        for i, fu in enumerate(as_completed(futs), 1):
            total += fu.result()
            if i % 20 == 0 or i == len(futs):
                print(f"  {sum(v for k, v in total.items() if k.startswith('images:'))}/{len(jobs)} images", flush=True)

    for (split, src), files in lists.items():
        (a.out / f"{split}_{src}.txt").write_text("\n".join(files) + "\n")
    meta = {
        "names": NAMES,
        "values": {"0": "fond", **{str(i + 1): n for i, n in enumerate(NAMES)},
                   str(AMBIGUOUS_VALUE): "fissure (orientation inconnue)", str(IGNORE): "inconnu"},
        "ambiguous": {str(AMBIGUOUS_VALUE): [NAMES.index("fissure_longitudinale") + 1,
                                             NAMES.index("fissure_transversale") + 1]},
        "ignore": IGNORE,
        "annotated": {"ext": [i + 1 for i in range(len(NAMES))],
                      "rdd": sorted(c + 1 for c in RDD_TO_MERGED.values())},
        "priority": [AMBIGUOUS_VALUE if c == 9 else c + 1 for c in PRIORITY],
        "colors": {str(k): v for k, v in COLORS.items()},
        "boxes": "boxes/{split}/<nom>.txt : YOLO normalisé, classes de names (9 = orientation inconnue)",
    }
    (a.out / "semseg.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    print("\nImages :", {k[7:]: v for k, v in sorted(total.items()) if k.startswith("images:")})
    print("Masques extend :", {k[8:]: v for k, v in sorted(total.items()) if k.startswith("masques:")})
    for src in sources:
        px = {int(k.split(":")[2]): v for k, v in total.items() if k.startswith(f"px:{src}:")}
        tot = sum(px.values()) or 1
        print(f"Pixels {src} :", {meta["values"][str(v)]: f"{100 * n / tot:.3f} %" for v, n in sorted(px.items())})
    print("Divers :", {k: v for k, v in sorted(total.items()) if not k.startswith(("images:", "masques:", "px:"))})
    print(f"Sortie : {a.out}")


if __name__ == "__main__":
    main()
