"""Pseudo-masques des nids de poule RDD2022 (boîtes seules) avec SAM 2, ajoutés à data/semseg.

Pour chaque boîte « nid de poule » d'une image RDD, SAM 2.1 (guidé par la boîte)
propose un masque. Il n'est gardé que s'il est plausible :
- score de qualité prédit par SAM ≥ --min-score ;
- part de la boîte couverte entre --min-fill et --max-fill (un nid de poule est
  compact : ni un trait, ni toute la boîte).
Les pixels gardés passent de 255 (inconnu) à la valeur nid de poule ; le reste
de la boîte reste inconnu (confiance partielle) et la perte de projection des
boîtes s'applique toujours. Les autres pixels du masque ne changent pas.

Les masques SAM bruts sont aussi écrits dans <data>/pseudo/nid_de_poule/{split}/
avec pseudo_nid_de_poule.json (score et taux de remplissage par boîte).
Relancer le script ne change rien de plus (les pixels déjà marqués restent).
Pour revenir aux masques sans pseudo-étiquettes : prepare_semseg.py.

    python sam_pseudo_masks.py --data data/semseg                   # train RDD
    python sam_pseudo_masks.py --data data/semseg --limit 20 --dry-run --overlay /tmp/sam   # essai
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

MODEL = "facebook/sam2.1-hiera-large"
CLASS = "nid_de_poule"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/semseg"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--min-score", type=float, default=0.75)
    ap.add_argument("--min-fill", type=float, default=0.15)
    ap.add_argument("--max-fill", type=float, default=0.95)
    ap.add_argument("--limit", type=int, help="essai : nombre d'images")
    ap.add_argument("--dry-run", action="store_true", help="ne pas modifier les masques de semseg")
    ap.add_argument("--overlay", type=Path, help="dossier où écrire des superpositions de contrôle")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda")
    a = ap.parse_args()

    from transformers import Sam2Model, Sam2Processor

    meta = json.loads((a.data / "semseg.json").read_text())
    cls = meta["names"].index(CLASS)
    value, ignore = cls + 1, meta["ignore"]
    lst = (a.data / f"{a.split}_rdd.txt").read_text().split()
    todo = []
    for name in (Path(l).name for l in lst):
        stem = Path(name).stem
        rows = [l.split() for l in (a.data / "boxes" / a.split / f"{stem}.txt").read_text().splitlines()]
        boxes = [list(map(float, r[1:])) for r in rows if int(r[0]) == cls]
        if boxes:
            todo.append((name, boxes))
    todo = todo[:a.limit]
    print(f"{len(todo)} images RDD ({a.split}) avec {sum(len(b) for _, b in todo)} nids de poule", flush=True)

    proc = Sam2Processor.from_pretrained(MODEL)
    model = Sam2Model.from_pretrained(MODEL).to(a.device).eval()
    pdir = a.data / "pseudo" / CLASS / a.split
    pdir.mkdir(parents=True, exist_ok=True)
    if a.overlay:
        a.overlay.mkdir(parents=True, exist_ok=True)
    report, kept, t0 = {}, 0, time.time()
    for i, (name, boxes) in enumerate(todo, 1):
        stem = Path(name).stem
        img = Image.open(a.data / "images" / a.split / name).convert("RGB")
        w, h = img.size
        xyxy = [[(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h] for cx, cy, bw, bh in boxes]
        inputs = proc(images=img, input_boxes=[xyxy], return_tensors="pt").to(a.device)
        with torch.no_grad():
            out = model(**inputs, multimask_output=False)
        masks = proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0][:, 0].numpy() > 0
        scores = out.iou_scores.cpu().numpy().reshape(-1)
        mpath = a.data / "masks" / a.split / f"{stem}.png"
        mim = Image.open(mpath)
        arr = np.array(mim)
        union = np.zeros((h, w), bool)
        info = []
        for (x1, y1, x2, y2), m, s in zip(xyxy, masks, scores):
            bx = np.zeros((h, w), bool)
            bx[max(0, int(y1)):min(h, int(np.ceil(y2))), max(0, int(x1)):min(w, int(np.ceil(x2)))] = True
            m = m & bx
            fill = m.sum() / max(1, bx.sum())
            ok = bool(s >= a.min_score and a.min_fill <= fill <= a.max_fill)
            info.append({"box": [round(v, 1) for v in (x1, y1, x2, y2)], "score": round(float(s), 3),
                         "fill": round(float(fill), 3), "kept": ok})
            if ok:
                union |= m
                kept += 1
        report[name] = info
        Image.fromarray((union * 255).astype(np.uint8)).save(pdir / f"{stem}.png")
        if not a.dry_run and union.any():
            arr[union & (arr == ignore)] = value
            new = Image.fromarray(arr, mode="P")
            new.putpalette(mim.getpalette())
            new.save(mpath)
        if a.overlay and i <= 60:
            ov = np.array(img).copy()
            allm = masks.any(0)
            ov[allm] = (0.5 * ov[allm] + 0.5 * np.array([240, 50, 230])).astype(np.uint8)
            ov[union] = (0.4 * ov[union] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
            o = Image.fromarray(ov)
            d = ImageDraw.Draw(o)
            for b, inf in zip(xyxy, info):
                d.rectangle(b, outline=(0, 255, 0) if inf["kept"] else (255, 0, 0), width=3)
                d.text((b[0] + 4, b[1] + 4), f"{inf['score']:.2f} / {inf['fill']:.2f}", fill=(255, 255, 255))
            o.save(a.overlay / f"{stem}.jpg", quality=85)
        if i % 200 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)} images · {kept} masques gardés · {(time.time() - t0) / i:.2f} s/image", flush=True)
    (a.data / "pseudo" / f"pseudo_{CLASS}_{a.split}.json").write_text(json.dumps(report, indent=1))
    n = sum(len(v) for v in report.values())
    print(f"gardés : {kept}/{n} ({100 * kept / max(1, n):.0f} %)" + (" (essai, masques non modifiés)" if a.dry_run else ""))


if __name__ == "__main__":
    main()
