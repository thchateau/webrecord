"""Convertit le dataset CVAT↔HF « road-surface-inspection » en YOLO détection.

Le dataset (contrat cvat-hf-v2) contient des masques de segmentation (COCO RLE
compressé) ; chaque masque devient la boîte qui l'englobe, calculée directement
sur le RLE (sans décoder le masque).

Classes gardées et regroupements :

    0 fissure_longitudinale   Fissure, attribut Orientation = Longitudinale
    1 reparation         Autre réparation + Découpe
    2 faiencage          Faïençage
    3 arrachement        Arrachement superficiel + Arrachement profond
    4 pontage            Pontage
    5 glacage_ressuage   Glaçage ou Ressuage
    6 degradation_rive   Dégradation de rive
    7 nid_de_poule       Nid de poule
    8 fissure_transversale    Fissure, attribut Orientation = Transversale

Fissures d'orientation inconnue (Orientation : Non renseigné, Diverse, Non
orienté ; ~9 % du train) : étiquette 9, déclarée dans le yaml
(`ambiguous: {9: [0, 8]}`) ; merged_training.py (importé par train.py) garde
la boîte et ignore l'erreur entre longitudinale et transversale. En validation
et test (une cinquantaine de boîtes), elles sont retirées : les métriques
d'Ultralytics ne connaissent que les classes 0–8.

Supprimées : Emergence, Zone d'émergence dégradée, Orniérage très marqué,
Pavés dégradés, Reflet météo (les objets sont retirés, l'image est gardée).

Images gardées :
- images annotées en segmentation (au moins un masque), même si tous leurs
  objets appartiennent à des classes supprimées (fichier d'étiquettes vide) ;
- images taguées « Route saine » sans objet (exemples négatifs) ;
- jamais les images taguées « Ne pas utiliser ».
Les images qui n'ont que des tags (classification) ne sont pas gardées : leurs
dégradations n'ont pas été dessinées.

Découpage train / validation / test : celui du dataset.

    python prepare_extend.py --src ".../road-surface-inspection-dataset"
    python prepare_extend.py --src ... --limit 200      # essai rapide
    python prepare_extend.py --src ... --labels-only    # réécrit les étiquettes seules (images déjà extraites)

Sortie : data/extend_yolo/{images,labels}/{train,val,test}/ (JPEG d'origine,
non recompressés) et data/extend_yolo/extend.yaml pour Ultralytics.
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

HERE = Path(__file__).resolve().parent

NAMES = ["fissure_longitudinale", "reparation", "faiencage", "arrachement", "pontage",
         "glacage_ressuage", "degradation_rive", "nid_de_poule", "fissure_transversale"]
FISSURE_OF = {"Longitudinale": 0, "Transversale": 8}   # attribut Orientation des fissures
AMBIGUOUS = {9: [0, 8]}                              # étiquette 9 : fissure longitudinale ou transversale
CLASS_OF = {
    "Fissure": 0,                                    # précisé par FISSURE_OF
    "Autre réparation": 1, "Découpe": 1,
    "Faïençage": 2,
    "Arrachement superficiel": 3, "Arrachement profond": 3,
    "Pontage": 4,
    "Glaçage ou Ressuage": 5,
    "Dégradation de rive": 6,
    "Nid de poule": 7,
}
DROPPED = {"Emergence", "Zone d'émergence dégradée", "Orniérage très marqué", "Pavés dégradés", "Reflet météo"}
SPLITS = {"train": "train", "validation": "val", "test": "test"}


def rle_counts(s: str) -> np.ndarray:
    """Décode la chaîne COCO RLE compressée (pycocotools rleFrString) en longueurs de plages."""
    cnts: list[int] = []
    p = 0
    while p < len(s):
        x = k = 0
        more = True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if len(cnts) > 2:
            x += cnts[-2]
        cnts.append(x)
    return np.asarray(cnts, dtype=np.int64)


def rle_bbox(s: str, h: int) -> tuple[float, float, float, float] | None:
    """Boîte (x1, y1, x2, y2), bornes exclusives, du masque RLE (ordre colonne, hauteur h)."""
    cnts = rle_counts(s)
    ends = np.cumsum(cnts)
    starts = ends - cnts
    fg = (np.arange(len(cnts)) % 2 == 1) & (cnts > 0)     # plages impaires = pixels du masque
    if not fg.any():
        return None
    s0, e0 = starts[fg], ends[fg] - 1
    x0, x1 = s0 // h, e0 // h
    same = x0 == x1
    y0 = np.where(same, s0 % h, 0)
    y1 = np.where(same, e0 % h, h - 1)
    return float(x0.min()), float(y0.min()), float(x1.max() + 1), float(y1.max() + 1)


def frame_labels(objs: dict, w: int, h: int, counts: Counter, split: str) -> list[str]:
    lines = []
    attrs = objs.get("attributes") or [None] * len(objs["source_label_names"])
    for name, has_mask, mask, bbox, attr in zip(objs["source_label_names"], objs["has_supported_segmentation_geometry"],
                                                objs["masks"], objs["bbox"], attrs):
        if name in DROPPED:
            counts[f"supprimé:{name}"] += 1
            continue
        cls = CLASS_OF.get(name)
        if cls is None:
            counts[f"inconnu:{name}"] += 1
            continue
        if name == "Fissure":
            ori = (json.loads(attr) if attr else {}).get("Orientation", "absent")
            cls = FISSURE_OF.get(ori, 9)
            if cls == 9 and split != "train":
                counts[f"ignoré:fissure d'orientation inconnue ({split})"] += 1
                continue
        box = rle_bbox(mask, h) if has_mask and mask else None
        if box is None:                                    # pas de masque : boîte CVAT
            if not bbox:
                counts["ignoré:sans géométrie"] += 1
                continue
            bx, by, bw, bh = json.loads(bbox) if isinstance(bbox, str) else bbox
            box = (bx, by, bx + bw, by + bh)
            counts["boîte CVAT (sans masque)"] += 1
        x1, y1, x2, y2 = (max(0.0, min(w, box[0])), max(0.0, min(h, box[1])),
                          max(0.0, min(w, box[2])), max(0.0, min(h, box[3])))
        if x2 - x1 < 2 or y2 - y1 < 2:
            counts["ignoré:boîte < 2 px"] += 1
            continue
        lines.append(f"{cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        counts[NAMES[cls] if cls < len(NAMES) else "fissure (orientation inconnue)"] += 1
    return lines


def image_file(data: bytes, content_type: str | None) -> tuple[bytes, str]:
    """(octets, extension) lisibles par OpenCV : JPEG et PNG tels quels, le reste (AVIF, WebP… parfois
    déclarés image/jpeg) réencodé en JPEG."""
    if data[:3] == b"\xff\xd8\xff":
        return data, ".jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return data, ".png"
    buf = io.BytesIO()
    Image.open(io.BytesIO(data)).convert("RGB").save(buf, "JPEG", quality=95)
    return buf.getvalue(), ".jpg"


def process_shard(src: str, out: str, shard: str, frames: list[tuple[int, str, str, dict | None]]) -> Counter:
    """Écrit images et étiquettes des `frames` (row, split, nom, objets) d'un shard média."""
    counts = Counter()
    rows = sorted({f[0] for f in frames})
    tab = pq.read_table(Path(src) / shard, columns=["width", "height", "original_content_type", "image"]).take(rows)
    by_row = dict(zip(rows, tab.to_pylist()))
    for row, split, name, objs in frames:
        m = by_row[row]
        w, h = int(m["width"]), int(m["height"])
        lines = frame_labels(objs, w, h, counts, split) if objs is not None else []
        data, ext = image_file(m["image"]["bytes"], m["original_content_type"])
        if data is not m["image"]["bytes"]:
            counts["images réencodées en JPEG"] += 1
        (Path(out) / "images" / split / f"{name}{ext}").write_bytes(data)
        (Path(out) / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[f"images:{split}"] += 1
        counts[f"images vides:{split}"] += not lines
    return counts


def relabel(out: Path, frames: list[tuple[int, str, str, dict | None]]) -> Counter:
    """Réécrit les étiquettes des `frames` ; la taille vient de l'image déjà extraite (en-tête seul)."""
    counts = Counter()
    files = {(split, f.stem): f for split in SPLITS.values() for f in (out / "images" / split).iterdir()}
    for i, (_, split, name, objs) in enumerate(frames, 1):
        img = files.get((split, name))
        if img is None:
            counts[f"image absente:{split}"] += 1
            continue
        with Image.open(img) as im:
            w, h = im.size
        lines = frame_labels(objs, w, h, counts, split) if objs is not None else []
        (out / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[f"images:{split}"] += 1
        counts[f"images vides:{split}"] += not lines
        if i % 10000 == 0:
            print(f"  {i}/{len(frames)} images", flush=True)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="dossier road-surface-inspection-dataset")
    ap.add_argument("--out", type=Path, default=HERE / "data" / "extend_yolo")
    ap.add_argument("--limit", type=int, help="essai : nombre max d'images par split")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--labels-only", action="store_true",
                    help="garder les images déjà extraites dans --out, réécrire seulement les étiquettes")
    a = ap.parse_args()

    if a.labels_only:
        if not (a.out / "images").is_dir():
            raise SystemExit(f"{a.out / 'images'} introuvable : lancer d'abord sans --labels-only")
        for c in a.out.glob("labels/*.cache"):
            c.unlink()
    else:
        if a.out.exists():
            shutil.rmtree(a.out)
        for split in SPLITS.values():
            (a.out / "images" / split).mkdir(parents=True)
            (a.out / "labels" / split).mkdir(parents=True)

    jobs: dict[str, list] = {}
    sel = Counter()
    for src_split, split in SPLITS.items():
        n = 0
        for f in sorted((a.src / "data" / "training" / src_split).glob("*.parquet")):
            for r in pq.read_table(f).to_pylist():
                tags = set(r["cvat_frame_tags"] or [])
                objs = r["objects"]
                has_objs = bool(objs and objs["source_label_names"])
                if "Ne pas utiliser" in tags:
                    sel[f"exclue (Ne pas utiliser):{split}"] += 1
                    continue
                if r["has_supported_segmentation_geometry"]:
                    pass
                elif "Route saine" in tags and not has_objs:
                    objs = None
                    sel[f"négative (Route saine):{split}"] += 1
                else:
                    sel[f"exclue (tags seuls / sans masque):{split}"] += 1
                    continue
                if a.limit and n >= a.limit:
                    continue
                n += 1
                name = r["sample_id"].replace(":", "_")
                shard = r["media_shard_path"]
                shard = shard if (a.src / shard).exists() else f"data/{shard}"
                jobs.setdefault(shard, []).append((int(r["media_row_index"]), split, name, objs))

    total = Counter()
    if a.labels_only:
        total = relabel(a.out, [f for fr in jobs.values() for f in fr])
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(process_shard, str(a.src), str(a.out), s, fr) for s, fr in jobs.items()]
            for i, fu in enumerate(as_completed(futs), 1):
                total += fu.result()
                if i % 10 == 0 or i == len(futs):
                    print(f"  {i}/{len(futs)} shards, {sum(v for k, v in total.items() if k.startswith('images:'))} images",
                          flush=True)

    yaml = a.out / "extend.yaml"
    yaml.write_text(
        "# road-surface-inspection (CVAT projet 152), masques → boîtes englobantes\n"
        f"path: {a.out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
        + "# étiquettes au-delà des classes : l'une des classes listées (train.py → merged_training.py)\n"
        "ambiguous:\n" + "".join(f"  {k}: {v}  # {' ou '.join(NAMES[c] for c in v)}\n" for k, v in AMBIGUOUS.items())
    )
    print("\nSélection :", dict(sorted(sel.items())))
    print("Images :", {k: v for k, v in sorted(total.items()) if k.startswith("images")})
    print("Boîtes :", {n: total[n] for n in [*NAMES, "fissure (orientation inconnue)"]})
    print("Retirés / ignorés :", {k: v for k, v in sorted(total.items())
                                  if k.split(":")[0] in ("supprimé", "inconnu", "ignoré") or k.startswith(("boîte CVAT", "images réencodées"))})
    print(f"Configuration : {yaml}")


if __name__ == "__main__":
    main()
