"""Regroupe les datasets extend_model (8 classes) et RDD2022 (4 classes) en un seul dataset YOLO.

Classes : les 8 d'extend_model. Les 3 classes communes sont fusionnées :

    fissure        ← extend fissure + RDD D00 (longitudinale) + RDD D10 (transversale)
    faiencage      ← extend faiencage + RDD D20
    nid_de_poule   ← extend nid_de_poule + RDD D40

Les 5 autres (reparation, arrachement, pontage, glacage_ressuage,
degradation_rive) ne sont annotées que dans extend_model. Sur les images RDD,
elles sont visibles mais jamais dessinées : elles ne doivent pas y être
apprises comme du fond. `sources.json` indique donc les classes annotées par
chaque source, et `merged_training.py` (importé par train.py) :

- ignore, sur une image RDD, l'erreur de classification de ces 5 classes ;
- ne compose les mosaïques qu'avec des images de la même source.

Les images ne sont pas copiées : liens physiques (même disque, aucun espace en
plus), préfixées par leur source (`ext__…`, `rdd__…`).

    python merge_datasets.py
    python train.py --data data/merged_yolo/merged.yaml --project runs/merged --epochs 50

Validation : `merged.yaml` valide sur les images extend_model seulement (la
cible : routes françaises, toutes les classes annotées) ; `merged_val_rdd.yaml`
mesure les 3 classes communes sur RDD.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ["fissure", "reparation", "faiencage", "arrachement", "pontage",
         "glacage_ressuage", "degradation_rive", "nid_de_poule"]
RDD_TO_MERGED = {0: 0, 1: 0, 2: 2, 3: 7}          # D00, D10 → fissure ; D20 → faiencage ; D40 → nid_de_poule
SOURCES = {                                        # préfixe : (dossier, conversion des classes, classes annotées)
    "ext": (HERE / "data" / "extend_yolo", None, list(range(len(NAMES)))),
    "rdd": (HERE / "data" / "rdd_yolo", RDD_TO_MERGED, sorted(set(RDD_TO_MERGED.values()))),
}
SPLITS = ("train", "val", "test")


def link(src: Path, dst: Path) -> None:
    """Lien physique vers le vrai fichier (les images RDD sont elles-mêmes des liens symboliques)."""
    real = src.resolve()
    try:
        os.link(real, dst)
    except OSError:                                # autre disque : copie
        shutil.copy2(real, dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "data" / "merged_yolo")
    a = ap.parse_args()

    if a.out.exists():
        shutil.rmtree(a.out)
    counts = Counter()
    lists: dict[tuple[str, str], list[str]] = {}
    for prefix, (root, mapping, _) in SOURCES.items():
        for split in SPLITS:
            idir = root / "images" / split
            if not idir.is_dir():
                continue
            (a.out / "images" / split).mkdir(parents=True, exist_ok=True)
            (a.out / "labels" / split).mkdir(parents=True, exist_ok=True)
            for img in sorted(idir.iterdir()):
                if img.name.startswith("."):
                    continue
                name = f"{prefix}__{img.name}"
                dst = a.out / "images" / split / name
                link(img, dst)
                lines = []
                lab = root / "labels" / split / f"{img.stem}.txt"
                for line in (lab.read_text().splitlines() if lab.exists() else []):
                    p = line.split()
                    if len(p) < 5:
                        continue
                    c = int(p[0]) if mapping is None else mapping.get(int(p[0]))
                    if c is None:
                        counts[f"{prefix}:classe ignorée {p[0]}"] += 1
                        continue
                    lines.append(" ".join([str(c), *p[1:5]]))
                    counts[f"{prefix}:{split}:{NAMES[c]}"] += 1
                (a.out / "labels" / split / f"{Path(name).stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""))
                counts[f"{prefix}:{split}:images"] += 1
                lists.setdefault((prefix, split), []).append(f"./images/{split}/{name}")
            print(f"  {prefix} {split} : {counts[f'{prefix}:{split}:images']} images", flush=True)

    for (prefix, split), files in lists.items():
        (a.out / f"{split}_{prefix}.txt").write_text("\n".join(files) + "\n")
    (a.out / "sources.json").write_text(json.dumps(
        {"names": NAMES, "annotated": {p: s[2] for p, s in SOURCES.items()}}, indent=2, ensure_ascii=False))

    names = "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
    head = "# extend_model + RDD2022 (classes communes fusionnées), voir merge_datasets.py\n"
    (a.out / "merged.yaml").write_text(
        f"{head}path: {a.out.resolve()}\ntrain: images/train\nval: val_ext.txt\ntest: test_ext.txt\n{names}")
    (a.out / "merged_val_rdd.yaml").write_text(
        f"{head}# validation RDD : seules fissure, faiencage et nid_de_poule y sont annotées\n"
        f"path: {a.out.resolve()}\ntrain: images/train\nval: val_rdd.txt\n{names}")

    print("\nBoîtes (train) :")
    for c in NAMES:
        e, r = counts[f"ext:train:{c}"], counts[f"rdd:train:{c}"]
        print(f"  {c:18s} extend {e:6d} + RDD {r:6d} = {e + r:6d}")
    print({k: v for k, v in counts.items() if "ignorée" in k} or "")
    print(f"Configuration : {a.out / 'merged.yaml'} (validation RDD : merged_val_rdd.yaml)")


if __name__ == "__main__":
    main()
