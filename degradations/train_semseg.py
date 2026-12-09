"""Entraîne SegFormer en segmentation sémantique sur data/semseg (prepare_semseg.py).

Une sortie sigmoïde par classe (9 classes de merged.yaml) ; chaque pixel n'est
appris que pour les classes où il est connu :

- extend_model : masque complet. Fissure d'orientation inconnue (valeur 10) :
  ni longitudinale ni transversale imposée, mais max(longitudinale,
  transversale) doit valoir 1 ;
- RDD2022 : hors des boîtes, fond pour les 4 classes que RDD annote, inconnu
  pour les 5 autres ; dans une boîte, inconnu, mais la perte de projection
  (BoxInst) demande que le masque de la classe touche les 4 côtés de la boîte.

Perte = BCE + Dice (pixels connus) + projection des boîtes RDD.
Validation : IoU par classe sur les images extend_model (les seuls vrais masques).

    python train_semseg.py --data data/semseg --out runs/semseg/segformer_b5
    python train_semseg.py --data data/semseg --out /tmp/essai --limit 40 --epochs 1 --device mps   # essai
Reprise automatique si --out contient last.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

cv2.setNumThreads(0)
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
PRETRAINED = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"


class SemSeg(Dataset):
    def __init__(self, root: Path, split: str, sources: list[str], train: bool, width: int, crop: int,
                 limit: int | None = None, subset: int | None = None, seed: int = 0):
        self.root, self.split, self.train, self.width, self.crop = root, split, train, width, crop
        self.items = []
        for s in sources:
            lst = root / f"{split}_{s}.txt"
            if lst.exists():
                names = [Path(l).name for l in lst.read_text().split()][:limit]
                self.items += [(n, s) for n in names]
        if subset and subset < len(self.items):
            self.items = random.Random(seed).sample(self.items, subset)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        name, src = self.items[i]
        stem = Path(name).stem
        img = cv2.cvtColor(cv2.imread(str(self.root / "images" / self.split / name)), cv2.COLOR_BGR2RGB)
        mask = np.array(Image.open(self.root / "masks" / self.split / f"{stem}.png"))
        h, w = mask.shape
        boxes = []
        if src == "rdd":
            for line in (self.root / "boxes" / self.split / f"{stem}.txt").read_text().splitlines():
                c, cx, cy, bw, bh = line.split()
                cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                boxes.append([int(c), cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])
        boxes = np.array(boxes, np.float32).reshape(-1, 5)

        scale = self.width / w * (random.uniform(0.75, 1.25) if self.train else 1.0)
        nw, nh = round(w * scale), round(h * scale)
        if not self.train:                       # multiple de 32 pour l'encodeur
            nw, nh = max(32, round(nw / 32) * 32), max(32, round(nh / 32) * 32)
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        boxes[:, [1, 3]] *= nw / w
        boxes[:, [2, 4]] *= nh / h

        if self.train:
            c = self.crop
            ph, pw = max(0, c - nh), max(0, c - nw)
            if ph or pw:
                img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
                mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=255)
            y0 = random.randint(0, img.shape[0] - c)
            x0 = random.randint(0, img.shape[1] - c)
            img, mask = img[y0:y0 + c, x0:x0 + c], mask[y0:y0 + c, x0:x0 + c]
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]] - x0, 0, c)
            boxes[:, [2, 4]] = np.clip(boxes[:, [2, 4]] - y0, 0, c)
            if random.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
                boxes[:, [1, 3]] = c - boxes[:, [3, 1]]
            img = img.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-20, 20)   # contraste, luminosité
            keep = (boxes[:, 3] - boxes[:, 1] >= 4) & (boxes[:, 4] - boxes[:, 2] >= 4)
            boxes = boxes[keep]
        img = (np.clip(img, 0, 255).astype(np.float32) - MEAN) / STD
        return (torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(mask)), int(src == "rdd"), torch.from_numpy(boxes))


def collate(batch):
    imgs, masks, rdd, boxes = zip(*batch)
    return torch.stack(imgs), torch.stack(masks), torch.tensor(rdd), list(boxes)


class Criterion:
    def __init__(self, meta: dict, device):
        self.nc = len(meta["names"])
        self.ignore = meta["ignore"]
        self.amb = int(next(iter(meta["ambiguous"])))
        self.amb_cls = [v - 1 for v in meta["ambiguous"][str(self.amb)]]
        rdd = torch.zeros(self.nc, dtype=torch.bool)
        rdd[[v - 1 for v in meta["annotated"]["rdd"]]] = True
        self.rdd_known = rdd.to(device)

    def targets(self, masks, rdd):
        m = masks.long()
        cls = torch.arange(1, self.nc + 1, device=m.device).view(1, -1, 1, 1)
        t = (m.unsqueeze(1) == cls).float()
        valid = (m != self.ignore).unsqueeze(1).expand(-1, self.nc, -1, -1).clone()
        amb = m == self.amb
        for c in self.amb_cls:
            valid[:, c] &= ~amb
        valid &= (~rdd.bool().view(-1, 1, 1, 1)) | self.rdd_known.view(1, -1, 1, 1)
        return t, valid, amb

    def __call__(self, logits, masks, rdd, boxes):
        t, valid, amb = self.targets(masks, rdd)
        v = valid.float()
        bce = F.binary_cross_entropy_with_logits(logits, t, reduction="none")
        l_bce = (bce * v).sum() / v.sum().clamp(min=1)
        p = torch.sigmoid(logits) * v
        inter = (p * t).sum((0, 2, 3))
        denom = p.sum((0, 2, 3)) + (t * v).sum((0, 2, 3))
        has = (t * v).sum((0, 2, 3)) > 0
        dice = 1 - (2 * inter + 1) / (denom + 1)
        l_dice = dice[has].mean() if has.any() else logits.sum() * 0
        l_amb = logits.sum() * 0
        if amb.any():
            either = torch.maximum(logits[:, self.amb_cls[0]], logits[:, self.amb_cls[1]])[amb]
            l_amb = F.binary_cross_entropy_with_logits(either, torch.ones_like(either))
        terms = []
        for b, bx in enumerate(boxes):
            for c, x1, y1, x2, y2 in bx.tolist():
                x1, y1, x2, y2 = int(x1), int(y1), math.ceil(x2), math.ceil(y2)
                pb = torch.sigmoid(logits[b, int(c), y1:y2, x1:x2])
                if pb.numel() == 0:
                    continue
                for proj in (pb.amax(0), pb.amax(1)):        # le masque doit toucher chaque colonne et chaque ligne
                    terms.append(1 - (2 * proj.sum() + 1) / (proj.pow(2).sum() + proj.numel() + 1))
        l_box = torch.stack(terms).mean() if terms else logits.sum() * 0
        return l_bce + l_dice + l_amb + l_box, {"bce": l_bce.item(), "dice": l_dice.item(), "amb": l_amb.item(),
                                                 "box": l_box.item()}


def build_model(nc: int, pretrained: str | None):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    if pretrained:
        return SegformerForSemanticSegmentation.from_pretrained(pretrained, num_labels=nc, ignore_mismatched_sizes=True)
    return SegformerForSemanticSegmentation(SegformerConfig.from_pretrained(PRETRAINED, num_labels=nc))


def forward(model, imgs):
    out = model(pixel_values=imgs).logits
    return F.interpolate(out, size=imgs.shape[-2:], mode="bilinear", align_corners=False)


@torch.no_grad()
def evaluate(model, loader, meta, device, amp_dtype) -> dict:
    """IoU par classe (seuil 0,5) ; « fissure » : longitudinale ∪ transversale ∪ orientation inconnue."""
    model.eval()
    names, nc, ign = meta["names"], len(meta["names"]), meta["ignore"]
    amb = int(next(iter(meta["ambiguous"])))
    lon, tra = [v - 1 for v in meta["ambiguous"][str(amb)]]
    inter, union = torch.zeros(nc + 1, dtype=torch.float64), torch.zeros(nc + 1, dtype=torch.float64)
    for imgs, masks, _, _ in loader:
        imgs, m = imgs.to(device), masks.to(device).long()
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = forward(model, imgs).float().sigmoid() > 0.5
        known = m != ign
        for c in range(nc):
            gt = m == c + 1
            ok = known & ~(m == amb) if c in (lon, tra) else known
            inter[c] += (pred[:, c] & gt & ok).sum().item()
            union[c] += ((pred[:, c] | gt) & ok).sum().item()
        gt = (m == lon + 1) | (m == tra + 1) | (m == amb)
        pf = pred[:, lon] | pred[:, tra]
        inter[nc] += (pf & gt & known).sum().item()
        union[nc] += ((pf | gt) & known).sum().item()
    iou = (inter / union.clamp(min=1)).tolist()
    res = {n: iou[i] for i, n in enumerate(names)}
    res["mIoU"] = float(np.mean(iou[:nc]))
    res["fissure (toutes orientations)"] = iou[nc]
    model.train()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/semseg"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sources", default="ext,rdd")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--width", type=int, default=1536, help="largeur de l'image avant découpe (validation : telle quelle)")
    ap.add_argument("--crop", type=int, default=768, help="taille des découpes d'entraînement")
    ap.add_argument("--lr", type=float, default=6e-5, help="encodeur ; tête : ×10")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-n", type=int, default=1500, help="images de validation par époque (toutes à la fin)")
    ap.add_argument("--limit", type=int, help="essai : images max par source")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pretrained", default=PRETRAINED, help="'' : poids aléatoires")
    a = ap.parse_args()

    device = torch.device(a.device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    meta = json.loads((a.data / "semseg.json").read_text())
    nc = len(meta["names"])
    a.out.mkdir(parents=True, exist_ok=True)
    sources = a.sources.split(",")
    train_ds = SemSeg(a.data, "train", sources, True, a.width, a.crop, a.limit)
    val_ds = SemSeg(a.data, "val", ["ext"], False, a.width, a.crop, a.limit, subset=a.val_n)
    full_val = SemSeg(a.data, "val", ["ext"], False, a.width, a.crop, a.limit)
    kw = dict(num_workers=a.workers, collate_fn=collate, pin_memory=device.type == "cuda",
              persistent_workers=a.workers > 0)
    train_dl = DataLoader(train_ds, a.batch, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, 1, **kw)
    print(f"train : {len(train_ds)} images ({', '.join(sources)}), val : {len(val_ds)} / {len(full_val)}", flush=True)

    model = build_model(nc, a.pretrained or None).to(device)
    head = [p for n, p in model.named_parameters() if n.startswith("decode_head")]
    enc = [p for n, p in model.named_parameters() if not n.startswith("decode_head")]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr}, {"params": head, "lr": a.lr * 10}], weight_decay=0.01)
    total = a.epochs * len(train_dl)
    warm = min(1500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, 1 - (s - warm) / max(1, total - warm)) ** 1.0)
    crit = Criterion(meta, device)
    start, best, hist = 0, -1.0, []
    last = a.out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best, hist = ck["epoch"] + 1, ck["best"], ck["hist"]
        print(f"reprise à l'époque {start + 1}, meilleur mIoU {best:.4f}", flush=True)
    cfg = {**{k: str(v) for k, v in vars(a).items()}, "names": meta["names"], "mean": MEAN.tolist(), "std": STD.tolist()}
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    model.train()
    for ep in range(start, a.epochs):
        t0, run = time.time(), {}
        for it, (imgs, masks, rdd, boxes) in enumerate(train_dl, 1):
            imgs, masks, rdd = imgs.to(device, non_blocking=True), masks.to(device), rdd.to(device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = forward(model, imgs)
            loss, parts = crit(logits.float(), masks, rdd, boxes)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in parts.items():
                run[k] = run.get(k, 0) + v
            if it % 50 == 0 or it == len(train_dl):
                mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
                print(f"ép {ep + 1}/{a.epochs} it {it}/{len(train_dl)} "
                      + " ".join(f"{k} {v / it:.4f}" for k, v in run.items())
                      + f" · {it * a.batch / (time.time() - t0):.1f} img/s · {mem:.1f} Go", flush=True)
        res = evaluate(model, val_dl, meta, device, amp_dtype)
        hist.append({"epoch": ep + 1, **{k: v / len(train_dl) for k, v in run.items()}, **res})
        print(f"ép {ep + 1} val : mIoU {res['mIoU']:.4f} · fissure {res['fissure (toutes orientations)']:.4f} · "
              + " ".join(f"{n} {res[n]:.3f}" for n in meta["names"])
              + f" · {(time.time() - t0) / 60:.1f} min", flush=True)
        if res["mIoU"] > best:
            best = res["mIoU"]
            torch.save({"model": model.state_dict(), "epoch": ep + 1, "val": res, "config": cfg}, a.out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best, "hist": hist}, a.out / "last.pt.tmp")
        (a.out / "last.pt.tmp").replace(last)
        (a.out / "history.json").write_text(json.dumps(hist, indent=1, ensure_ascii=False))

    ck = torch.load(a.out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    res = evaluate(model, DataLoader(full_val, 1, **kw), meta, device, amp_dtype)
    (a.out / "val_best.json").write_text(json.dumps({"epoch": ck["epoch"], **res}, indent=1, ensure_ascii=False))
    print(f"meilleur (époque {ck['epoch']}), validation complète ({len(full_val)} images) : "
          + " ".join(f"{k} {v:.3f}" for k, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
