"""Ajoute au dataset sémantique (prepare_semseg.py) les instances des classes « objet » (segmentation panoptique).

Classes objet (comptées une par une) : reparation et nid_de_poule ; toutes les
autres classes sont des zones (une seule région par classe et par image).

Les masques sémantiques de data/semseg restent la référence des classes ; ce
script ajoute seulement, pour chaque image, une carte d'instances :

    data/semseg/inst/{split}/<nom>.png    PNG 16 bits : 0 = aucune instance, k = k-ième objet de l'image
    data/semseg/panoptic.json             classes objet / zone, listes d'images RDD retenues
    data/semseg/train_rdd_pano.txt        images RDD retenues pour l'entraînement panoptique

extend_model : chaque objet CVAT « réparation » ou « nid de poule » qui a un
masque devient une instance, sur les pixels où le masque sémantique porte
encore sa classe (après la priorité de peinture de prepare_semseg.py).

RDD2022 : seuls les nids de poule détourés par SAM 2 (sam_pseudo_masks.py) ont
un masque ; une instance par boîte gardée. Ne sont retenues que les images dont
toutes les boîtes de nid de poule ont un masque : ailleurs, un nid de poule
sans masque serait appris comme « pas d'objet ».

    python prepare_panoptic.py --src ".../road-surface-inspection-dataset"
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

from merge_datasets import NAMES
from prepare_extend import DROPPED
from prepare_semseg import ext_class, ext_objects, rle_mask

HERE = Path(__file__).resolve().parent
THINGS = ["reparation", "nid_de_poule"]


def save_inst(arr: np.ndarray, path: Path) -> None:
    Image.fromarray(arr.astype(np.uint16)).save(path)


def ext_inst(sem: np.ndarray, objs: dict | None, counts: Counter) -> np.ndarray:
    h, w = sem.shape
    inst = np.zeros((h, w), np.uint16)
    if not objs:
        return inst
    attrs = objs.get("attributes") or [None] * len(objs["source_label_names"])
    k = 0
    for name, has_mask, mask, attr in zip(objs["source_label_names"], objs["has_supported_segmentation_geometry"],
                                          objs["masks"], attrs):
        if name in DROPPED:
            continue
        cls = ext_class(name, attr)
        if cls is None or cls >= len(NAMES) or NAMES[cls] not in THINGS:   # 9 : fissure d'orientation inconnue
            continue
        m = rle_mask(mask, h, w) if has_mask and mask else None
        if m is None:
            continue
        m &= sem == cls + 1
        if m.sum() < 16:
            counts["objet masqué par une autre classe"] += 1
            continue
        k += 1
        inst[m] = k
        counts[f"instances:ext:{NAMES[cls]}"] += 1
    return inst


def process(root: str, jobs: list[tuple]) -> Counter:
    """jobs : (split, nom de l'image, objets extend | boîtes RDD gardées)."""
    root, counts = Path(root), Counter()
    nid = NAMES.index("nid_de_poule") + 1
    for split, name, data in jobs:
        stem = Path(name).stem
        sem = np.array(Image.open(root / "masks" / split / f"{stem}.png"))
        if name.startswith("ext__"):
            inst = ext_inst(sem, data, counts)
        else:
            inst = np.zeros(sem.shape, np.uint16)
            k = 0
            for x1, y1, x2, y2 in data:
                sl = (slice(max(0, int(y1)), int(np.ceil(y2))), slice(max(0, int(x1)), int(np.ceil(x2))))
                m = (sem[sl] == nid) & (inst[sl] == 0)
                if m.any():
                    k += 1
                    inst[sl][m] = k
                    counts["instances:rdd:nid_de_poule"] += 1
        save_inst(inst, root / "inst" / split / f"{stem}.png")
        counts[f"images:{split}"] += 1
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="dossier road-surface-inspection-dataset")
    ap.add_argument("--data", type=Path, default=HERE / "data" / "semseg")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="essai : images max par liste")
    a = ap.parse_args()

    objs = ext_objects(a.src)
    pseudo = json.loads((a.data / "pseudo" / "pseudo_nid_de_poule_train.json").read_text())
    jobs, rdd_keep = [], []
    for lst in sorted(a.data.glob("*_*.txt")):
        split, src = lst.stem.split("_", 1)
        if src not in ("ext", "rdd"):
            continue
        names = [Path(p).name for p in lst.read_text().split()][:a.limit]
        (a.data / "inst" / split).mkdir(parents=True, exist_ok=True)
        for n in names:
            if src == "ext":
                key = (split, Path(n[5:]).stem)
                jobs.append((split, n, objs.get(key)))
            elif split == "train":
                boxes = pseudo.get(n)
                if boxes and all(b["kept"] for b in boxes):
                    rdd_keep.append(f"./images/{split}/{n}")
                    jobs.append((split, n, [b["box"] for b in boxes]))
            else:   # validation RDD : pas de masques de nids de poule, instances vides
                jobs.append((split, n, []))

    total = Counter()
    chunks = [jobs[i:i + 200] for i in range(0, len(jobs), 200)]
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(process, str(a.data), c) for c in chunks]
        for i, fu in enumerate(as_completed(futs), 1):
            total += fu.result()
            if i % 20 == 0 or i == len(futs):
                print(f"  {sum(v for k, v in total.items() if k.startswith('images:'))}/{len(jobs)} images", flush=True)

    (a.data / "train_rdd_pano.txt").write_text("\n".join(rdd_keep) + "\n")
    meta = {
        "things": [NAMES.index(t) for t in THINGS],
        "stuff": [i for i, n in enumerate(NAMES) if n not in THINGS],
        "names": NAMES,
        "inst": "inst/{split}/<nom>.png : PNG 16 bits, 0 = aucune instance",
        "rdd_train_list": "train_rdd_pano.txt",
        "rdd_annotated": [NAMES.index("nid_de_poule")],
    }
    (a.data / "panoptic.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print({k: v for k, v in sorted(total.items())})
    print(f"Images RDD retenues (tous leurs nids de poule détourés) : {len(rdd_keep)}")


if __name__ == "__main__":
    main()
