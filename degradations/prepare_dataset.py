"""Convertit RDD2022 (Pascal VOC) au format YOLO et crée le découpage train/val.

RDD2022 ne publie d'annotations que pour `train` (le `test` du challenge n'a pas
d'étiquettes) : la validation est donc prise dans `train`, 10 % par pays, avec
une graine fixe (même méthode que oracl4/RoadDamageDetection).

    python prepare_dataset.py                    # pays extraits dans data/RDD2022
    python prepare_dataset.py --countries Japan India --val 0.15

Sortie : data/rdd_yolo/{images,labels}/{train,val}/ (images en liens symboliques)
et data/rdd_yolo/rdd.yaml pour Ultralytics.
"""
from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent

# Les 4 classes principales de CRDDC'2022 ; les autres codes (D01, D11, D43, D44,
# D50, Repair…) sont rares ou ne sont pas des dégradations et sont ignorés.
CLASSES = {
    "D00": "fissure longitudinale",
    "D10": "fissure transversale",
    "D20": "faiencage",
    "D40": "nid de poule",
}
CLASS_IDS = {code: i for i, code in enumerate(CLASSES)}
IMG_EXT = {".jpg", ".jpeg", ".png"}


def voc_to_yolo(xml_path: Path, img_path: Path) -> tuple[list[str], Counter]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    try:
        w, h = float(size.findtext("width")), float(size.findtext("height"))
        assert w > 0 and h > 0
    except (AttributeError, TypeError, ValueError, AssertionError):
        with Image.open(img_path) as im:
            w, h = im.size
    lines, counts = [], Counter()
    for obj in root.iter("object"):
        code = (obj.findtext("name") or "").strip()
        if code not in CLASS_IDS:
            counts[f"ignoré:{code}"] += 1
            continue
        bb = obj.find("bndbox")
        x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = sorted((max(0.0, min(w, x1)), max(0.0, min(w, x2))))
        y1, y2 = sorted((max(0.0, min(h, y1)), max(0.0, min(h, y2))))
        if x2 - x1 < 2 or y2 - y1 < 2:
            counts["ignoré:boîte dégénérée"] += 1
            continue
        lines.append(f"{CLASS_IDS[code]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                     f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        counts[code] += 1
    return lines, counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=HERE / "data" / "RDD2022")
    ap.add_argument("--out", type=Path, default=HERE / "data" / "rdd_yolo")
    ap.add_argument("--countries", nargs="*", help="par défaut : tous les pays extraits")
    ap.add_argument("--val", type=float, default=0.10, help="part de validation par pays")
    ap.add_argument("--background", type=float, default=0.10,
                    help="images sans dégradation gardées, en part des images du pays")
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()

    countries = a.countries or sorted(p.name for p in a.src.iterdir() if (p / "train").is_dir())
    if a.out.exists():
        shutil.rmtree(a.out)
    rng = random.Random(a.seed)
    total, per_split = Counter(), Counter()

    for country in countries:
        train_dir = next((a.src / country).rglob("train"), None)
        if train_dir is None:
            print(f"{country} : dossier train introuvable, ignoré")
            continue
        imgs = {p.stem: p for p in (train_dir / "images").iterdir() if p.suffix.lower() in IMG_EXT}
        xml_dir = train_dir / "annotations" / "xmls"
        samples, backgrounds = [], []
        counts = Counter()
        for stem, img in sorted(imgs.items()):
            xml = xml_dir / f"{stem}.xml"
            if not xml.exists():
                continue
            lines, c = voc_to_yolo(xml, img)
            counts += c
            (samples if lines else backgrounds).append((img, lines))
        rng.shuffle(backgrounds)
        n_bg = min(len(backgrounds), int(a.background * len(imgs)))
        items = samples + backgrounds[:n_bg]
        rng.shuffle(items)
        n_val = round(a.val * len(items))
        for split, part in (("val", items[:n_val]), ("train", items[n_val:])):
            idir, ldir = a.out / "images" / split, a.out / "labels" / split
            idir.mkdir(parents=True, exist_ok=True)
            ldir.mkdir(parents=True, exist_ok=True)
            for img, lines in part:
                name = f"{country}_{img.stem}"
                (idir / f"{name}{img.suffix.lower()}").symlink_to(img.resolve())
                (ldir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            per_split[split] += len(part)
        total += counts
        kept = {k: v for k, v in counts.items() if k in CLASS_IDS}
        print(f"{country:16s} {len(imgs):6d} images · {len(samples)} annotées + {n_bg} fond "
              f"→ {len(items) - n_val} train / {n_val} val · {kept}")

    yaml = a.out / "rdd.yaml"
    yaml.write_text(
        f"# RDD2022 (CRDDC'2022), pays : {', '.join(countries)}\n"
        f"path: {a.out.resolve()}\ntrain: images/train\nval: images/val\n"
        "names:\n" + "".join(f"  {i}: {code}  # {label}\n" for i, (code, label) in enumerate(CLASSES.items()))
    )
    print(f"\nTotal : {per_split['train']} train, {per_split['val']} val")
    print("Boîtes :", {k: total[k] for k in CLASSES})
    ign = {k: v for k, v in total.items() if k.startswith("ignoré")}
    print("Ignorées :", ign)
    print(f"Configuration : {yaml}")


if __name__ == "__main__":
    main()
