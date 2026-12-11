"""Entraîne EoMT (ViT-L DINOv2, poids panoptiques COCO) en segmentation panoptique des dégradations.

Données : data/semseg (prepare_semseg.py) + cartes d'instances (prepare_panoptic.py).

- Classes « objet » (une instance par objet) : reparation, nid_de_poule ;
  classes « zone » (une région par classe et par image) : toutes les autres.
- extend_model : toutes les classes sont annotées. Pixels ignorés : inconnu
  (255), fissure d'orientation inconnue (10), pixels d'une classe objet sans
  instance.
- RDD2022 : seules les images dont tous les nids de poule ont un pseudo-masque
  SAM 2 (train_rdd_pano.txt) ; seule la classe nid_de_poule y est annotée.
  Les autres classes y sont masquées dans la classification (ni cible, ni
  « pas d'objet » imposé) ; les boîtes des fissures et du faïençage restent
  des pixels ignorés.

Perte : celle d'EoMT / Mask2Former (appariement hongrois, entropie croisée des
classes avec « pas d'objet » à 0,1, BCE + Dice sur des points tirés au sort,
dont 75 % parmi les plus incertains), sur la sortie finale et les 4 sorties
intermédiaires, en ne comptant que les pixels connus.

L'attention masquée d'EoMT n'est pas utilisée : le modèle COCO a déjà fini son
recuit (masques désactivés à l'inférence), on l'affine sans.

Entrée : carré de --size px (1280, taille du modèle pré-entraîné). Entraînement :
image redimensionnée (grand côté = size × [0,8 ; 1,25]), découpe size × size,
complétée si besoin (pixels ignorés). Inférence : grand côté = size, complété.

Validation (images extend_model) : PQ (qualité panoptique) par classe, PQ objets
/ zones, et IoU par classe de la carte de classes déduite (comparable à
train_semseg.py).

    python train_eomt.py --data data/semseg --out runs/panoptic/eomt_l
    python train_eomt.py --out /tmp/eomt --limit 20 --epochs 1 --batch 1 --device mps --tiny   # essai
Reprise automatique si --out contient last.pt.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset

cv2.setNumThreads(0)
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
PRETRAINED = "pretrained/eomt-large-1280-coco-panoptic"
IGNORE, AMBIGUOUS = 255, 10


# ----------------------------------------------------------------------------- données
class Pano(Dataset):
    def __init__(self, root: Path, split: str, sources: list[str], train: bool, size: int,
                 limit: int | None = None, subset: int | None = None, seed: int = 0,
                 focus: int | None = None, focus_crop: float = 0.0, keep_focus: bool = False):
        self.root, self.split, self.train, self.size = root, split, train, size
        self.focus, self.focus_crop = focus, focus_crop
        items = []
        for src in sources:
            lst = root / ("train_rdd_pano.txt" if (src == "rdd" and split == "train") else f"{split}_{src}.txt")
            if src == "rdd" and split != "train":
                continue        # pas de masques RDD en validation
            if lst.exists():
                items += [(src, Path(p).name) for p in lst.read_text().split()][:limit]
        self.has_focus = set()
        if focus is not None:
            for i, (src, n) in enumerate(items):
                b = root / "boxes" / split / f"{Path(n).stem}.txt"
                if b.exists() and any(line.split()[0] == str(focus) for line in b.read_text().splitlines() if line):
                    self.has_focus.add(i)
        if subset and subset < len(items):
            rng = random.Random(seed)
            keep = set(rng.sample(range(len(items)), subset))
            if keep_focus:
                keep |= self.has_focus
            idx = sorted(keep)
            self.has_focus = {j for j, i in enumerate(idx) if i in self.has_focus}
            items = [items[i] for i in idx]
        self.items = items

    def weights(self, repeat: float) -> list[float]:
        return [repeat if i in self.has_focus else 1.0 for i in range(len(self.items))]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        src, name = self.items[i]
        stem = Path(name).stem
        img = cv2.cvtColor(cv2.imread(str(self.root / "images" / self.split / name)), cv2.COLOR_BGR2RGB)
        sem = np.array(Image.open(self.root / "masks" / self.split / f"{stem}.png"))
        inst = np.array(Image.open(self.root / "inst" / self.split / f"{stem}.png")).astype(np.int32)
        h, w = sem.shape
        s = self.size / max(h, w) * (random.uniform(0.8, 1.25) if self.train else 1.0)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        sem = cv2.resize(sem, (nw, nh), interpolation=cv2.INTER_NEAREST)
        inst = cv2.resize(inst.astype(np.float32), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(np.int32)
        c = self.size
        y0 = x0 = 0
        if self.train and (nh > c or nw > c):
            y0, x0 = random.randint(0, max(0, nh - c)), random.randint(0, max(0, nw - c))
            if self.focus is not None and random.random() < self.focus_crop:
                ys, xs = np.nonzero(sem == self.focus + 1)
                if len(ys):
                    k = random.randrange(len(ys))
                    j = c // 4
                    y0 = int(np.clip(ys[k] - c / 2 + random.uniform(-j, j), 0, max(0, nh - c)))
                    x0 = int(np.clip(xs[k] - c / 2 + random.uniform(-j, j), 0, max(0, nw - c)))
        img, sem, inst = img[y0:y0 + c, x0:x0 + c], sem[y0:y0 + c, x0:x0 + c], inst[y0:y0 + c, x0:x0 + c]
        if self.train:
            if random.random() < 0.5:
                img, sem, inst = img[:, ::-1], sem[:, ::-1], inst[:, ::-1]
            img = img.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-20, 20)
        img = (np.clip(img, 0, 255).astype(np.float32) - MEAN) / STD
        ph, pw = img.shape[:2]
        out_img = np.zeros((c, c, 3), np.float32)       # complément : 0 après normalisation (couleur moyenne)
        out_sem = np.full((c, c), IGNORE, np.uint8)
        out_inst = np.zeros((c, c), np.int32)
        out_img[:ph, :pw], out_sem[:ph, :pw], out_inst[:ph, :pw] = img, sem, inst
        return (torch.from_numpy(out_img.transpose(2, 0, 1).copy()), torch.from_numpy(out_sem),
                torch.from_numpy(out_inst), int(src == "rdd"), (ph, pw))


def collate(batch):
    imgs, sems, insts, rdd, sizes = zip(*batch)
    return torch.stack(imgs), torch.stack(sems), torch.stack(insts), torch.tensor(rdd), list(sizes)


def targets_of(sem: torch.Tensor, inst: torch.Tensor, things: list[int], nc: int):
    """Segments d'une image : (classes [N], masques [N, H, W] float, pixels connus [H, W] bool)."""
    sem = sem.long()
    valid = (sem != IGNORE) & (sem != AMBIGUOUS)
    cls, masks = [], []
    for c in range(nc):
        m = sem == c + 1
        if c in things:
            valid &= ~(m & (inst == 0))          # objet sans instance : inconnu
            for k in torch.unique(inst[m]).tolist():
                if k > 0:
                    cls.append(c)
                    masks.append(m & (inst == k))
        elif m.any():
            cls.append(c)
            masks.append(m)
    if masks:
        return torch.tensor(cls, device=sem.device), torch.stack(masks).float(), valid
    return torch.zeros(0, dtype=torch.long, device=sem.device), sem.new_zeros((0, *sem.shape), dtype=torch.float), valid


# ----------------------------------------------------------------------------- modèle
def build_model(nc: int, pretrained: str | None, tiny: bool = False):
    from transformers import EomtConfig, EomtForUniversalSegmentation

    if tiny:   # essai de la mécanique (Mac), poids aléatoires
        cfg = EomtConfig(hidden_size=64, num_hidden_layers=4, num_attention_heads=4, image_size=256, patch_size=16,
                         num_queries=20, num_blocks=2, num_labels=nc)
        return EomtForUniversalSegmentation(cfg)
    names = {i: str(i) for i in range(nc)}
    model = EomtForUniversalSegmentation.from_pretrained(pretrained, num_labels=nc, id2label=names,
                                                         label2id={v: k for k, v in names.items()},
                                                         ignore_mismatched_sizes=True)
    model.attn_mask_probs.zero_()
    return model


def run(model, x, aux: bool = True):
    """Passe avant sans attention masquée ; prédictions (masques [B, Q, h, w], classes [B, Q, C+1])
    des blocs de requêtes (si aux) puis de la sortie finale."""
    cfg = model.config
    L, nb = cfg.num_hidden_layers, cfg.num_blocks
    h = model.embeddings(x)
    outs = []
    for i, layer in enumerate(model.layers):
        if i == L - nb:
            q = model.query.weight[None].expand(h.shape[0], -1, -1).to(h.dtype)
            h = torch.cat((q, h), 1)
        if aux and i >= L - nb:
            outs.append(model.predict(model.layernorm(h)))
        if model.training and getattr(model, "grad_ckpt", False):
            h = torch.utils.checkpoint.checkpoint(layer, h, None, use_reentrant=False)
        else:
            h = layer(h, None)
    outs.append(model.predict(model.layernorm(h)))
    return outs


def sample(t: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """t [N, 1, H, W], pts [N, K, 2] dans [0, 1] → [N, K]."""
    return F.grid_sample(t, 2 * pts[:, :, None] - 1, align_corners=False)[:, 0, :, 0]


class Criterion:
    def __init__(self, nc: int, device, n_points: int = 12544, eos: float = 0.1, w_cls=2.0, w_mask=5.0, w_dice=5.0):
        self.nc, self.k = nc, n_points
        self.empty = torch.ones(nc + 1, device=device)
        self.empty[-1] = eos
        self.w = (w_cls, w_mask, w_dice)

    def masked_logits(self, logits, cls_ok):
        """Classes non annotées par la source de l'image : logits très bas (ni cible ni « pas d'objet »)."""
        lg = logits.float().clone()
        bad = ~cls_ok                                        # [B, C]
        lg[..., :self.nc] = lg[..., :self.nc].masked_fill(bad[:, None, :], -1e4)
        return lg

    @torch.no_grad()
    def match(self, masks, logits, tgts):
        idx = []
        for b, (tc, tm, valid) in enumerate(tgts):
            if len(tc) == 0:
                idx.append((np.zeros(0, int), np.zeros(0, int)))
                continue
            pts = torch.rand(1, self.k, 2, device=masks.device)
            v = sample(valid[None, None].float(), pts)[0] > 0.5
            pts = pts[:, v]
            if pts.shape[1] == 0:
                idx.append((np.zeros(0, int), np.zeros(0, int)))
                continue
            pm = sample(masks[b][:, None].float(), pts.expand(masks.shape[1], -1, -1))      # [Q, K]
            gm = sample(tm[:, None], pts.expand(len(tc), -1, -1))                          # [N, K]
            kk = pm.shape[1]
            pos = F.binary_cross_entropy_with_logits(pm, torch.ones_like(pm), reduction="none")
            neg = F.binary_cross_entropy_with_logits(pm, torch.zeros_like(pm), reduction="none")
            c_mask = (pos @ gm.T + neg @ (1 - gm).T) / kk
            sp = pm.sigmoid()
            c_dice = 1 - (2 * sp @ gm.T + 1) / (sp.sum(-1)[:, None] + gm.sum(-1)[None] + 1)
            c_cls = -logits[b].softmax(-1)[:, tc]
            cost = (self.w[1] * c_mask + self.w[2] * c_dice + self.w[0] * c_cls).nan_to_num(1e4).clamp(-1e4, 1e4)
            r, c = linear_sum_assignment(cost.cpu().numpy())
            idx.append((r, c))
        return idx

    def __call__(self, masks, logits, tgts, cls_ok):
        logits = self.masked_logits(logits, cls_ok)
        idx = self.match(masks, logits, tgts)
        B, Q = logits.shape[:2]
        target = torch.full((B, Q), self.nc, dtype=torch.long, device=logits.device)
        for b, (r, c) in enumerate(idx):
            if len(r):
                target[b, torch.as_tensor(r, device=logits.device)] = tgts[b][0][torch.as_tensor(c, device=logits.device)]
        l_cls = F.cross_entropy(logits.transpose(1, 2), target, weight=self.empty)
        pm, gm, vm = [], [], []
        for b, (r, c) in enumerate(idx):
            if len(r):
                pm.append(masks[b][torch.as_tensor(r, device=masks.device)])
                gm.append(tgts[b][1][torch.as_tensor(c, device=masks.device)])
                vm.append(tgts[b][2][None].expand(len(r), -1, -1))
        if not pm:
            zero = masks.sum() * 0
            return self.w[0] * l_cls + zero, {"cls": l_cls.item(), "bce": 0.0, "dice": 0.0}
        pm, gm, vm = torch.cat(pm)[:, None].float(), torch.cat(gm)[:, None], torch.cat(vm)[:, None].float()
        n = pm.shape[0]
        with torch.no_grad():     # points : 75 % parmi les plus incertains (|logit| petit), 25 % au hasard
            cand = torch.rand(n, 3 * self.k, 2, device=pm.device)
            unc = -sample(pm, cand).abs()
            top = unc.topk(int(0.75 * self.k), dim=1).indices
            pts = torch.cat([torch.gather(cand, 1, top[..., None].expand(-1, -1, 2)),
                             torch.rand(n, self.k - top.shape[1], 2, device=pm.device)], 1)
            lab = sample(gm, pts)
            v = (sample(vm, pts) > 0.5).float()
        lo = sample(pm, pts)
        den = v.sum(1).clamp(min=1)
        l_bce = ((F.binary_cross_entropy_with_logits(lo, lab, reduction="none") * v).sum(1) / den).mean()
        sp = lo.sigmoid() * v
        l_dice = (1 - (2 * (sp * lab).sum(1) + 1) / (sp.sum(1) + (lab * v).sum(1) + 1)).mean()
        loss = self.w[0] * l_cls + self.w[1] * l_bce + self.w[2] * l_dice
        return loss, {"cls": l_cls.item(), "bce": l_bce.item(), "dice": l_dice.item()}


# ----------------------------------------------------------------------------- inférence et évaluation
@torch.no_grad()
def panoptic(masks, logits, nc: int, things: list[int], thr: float = 0.5, overlap: float = 0.8, min_area: int = 16):
    """Une image : masques [Q, h, w] (logits), classes [Q, C+1] → (carte de segments [h, w] int, liste de
    (classe, score)) ; segment 0 = rien. Zones : une seule par classe (requêtes fusionnées)."""
    prob = logits.float().softmax(-1)[:, :nc]
    score, label = prob.max(-1)
    keep = score > thr
    seg = torch.zeros(masks.shape[-2:], dtype=torch.long, device=masks.device)
    segs = []
    if keep.sum() == 0:
        return seg, segs
    mp, sc, lb = masks[keep].float().sigmoid(), score[keep], label[keep]
    owner = (sc[:, None, None] * mp).argmax(0)
    stuff_id = {}
    for q in torch.argsort(sc, descending=True).tolist():
        c = int(lb[q])
        m = (owner == q) & (mp[q] >= 0.5)
        area, orig = int(m.sum()), int((mp[q] >= 0.5).sum())
        if area < min_area or orig == 0 or area / orig < overlap:
            continue
        if c not in things and c in stuff_id:
            seg[m] = stuff_id[c]
            continue
        segs.append((c, float(sc[q])))
        seg[m] = len(segs)
        if c not in things:
            stuff_id[c] = len(segs)
    return seg, segs


class PQ:
    """Qualité panoptique (Kirillov et al.) par classe, et IoU par classe de la carte de classes."""

    def __init__(self, nc: int):
        self.nc = nc
        self.iou_sum, self.tp, self.fp, self.fn = (np.zeros(nc) for _ in range(4))
        self.inter, self.union = np.zeros(nc), np.zeros(nc)

    def add(self, pred_seg, pred_cls, sem, inst, things):
        """pred_seg, sem, inst : tableaux numpy [H, W] à la même taille ; pred_cls : classe de chaque segment (1…)."""
        void = (sem == IGNORE) | (sem == AMBIGUOUS)
        # vérité terrain : identifiant = classe × 10000 + instance (0 pour une zone)
        gt = np.zeros(sem.shape, np.int64)
        for c in range(self.nc):
            m = sem == c + 1
            if c in things:
                m &= inst > 0
                gt[m] = (c + 1) * 10000 + inst[m]
            else:
                gt[m] = (c + 1) * 10000
        pc = np.concatenate([[0], np.asarray(pred_cls, np.int64)])
        pred_class_map = pc[pred_seg]                       # classe + 1, 0 = rien
        # IoU par classe (carte de classes), pixels connus
        k = ~void
        gcls = np.where(sem <= self.nc, sem, 0)
        for c in range(self.nc):
            p, g = (pred_class_map == c + 1) & k, (gcls == c + 1) & k
            self.inter[c] += (p & g).sum()
            self.union[c] += (p | g).sum()
        # PQ
        areas_g = dict(zip(*np.unique(gt[gt > 0], return_counts=True)))
        areas_p = dict(zip(*np.unique(pred_seg[pred_seg > 0], return_counts=True)))
        void_p = dict(zip(*np.unique(pred_seg[(pred_seg > 0) & void], return_counts=True)))
        both = (gt > 0) & (pred_seg > 0)
        pairs = dict(zip(*np.unique(gt[both] * 1000 + pred_seg[both], return_counts=True)))
        matched_g, matched_p = set(), set()
        for key, inter in pairs.items():
            g, p = divmod(int(key), 1000)
            if g // 10000 != pc[p]:
                continue
            union = areas_g[g] + areas_p[p] - inter - void_p.get(p, 0)
            iou = inter / union if union else 0
            if iou > 0.5:
                c = g // 10000 - 1
                self.iou_sum[c] += iou
                self.tp[c] += 1
                matched_g.add(g)
                matched_p.add(p)
        for g in areas_g:
            if g not in matched_g:
                self.fn[g // 10000 - 1] += 1
        for p, a in areas_p.items():
            if p not in matched_p and void_p.get(p, 0) / a <= 0.5:
                self.fp[pc[p] - 1] += 1

    def result(self, names, things) -> dict:
        n = self.tp + 0.5 * self.fp + 0.5 * self.fn
        pq = np.where(n > 0, self.iou_sum / np.maximum(n, 1e-9), np.nan)
        has = (self.tp + self.fn) > 0
        res = {f"PQ {nm}": float(pq[i]) for i, nm in enumerate(names) if has[i]}
        th = [i for i in things if has[i]]
        st = [i for i in range(self.nc) if i not in things and has[i]]
        res["PQ"] = float(np.nanmean(pq[has])) if has.any() else 0.0
        res["PQ objets"] = float(np.nanmean(pq[th])) if th else 0.0
        res["PQ zones"] = float(np.nanmean(pq[st])) if st else 0.0
        for i in things:
            res[f"rappel {names[i]}"] = float(self.tp[i] / max(1, self.tp[i] + self.fn[i]))
            res[f"précision {names[i]}"] = float(self.tp[i] / max(1, self.tp[i] + self.fp[i]))
        iou = self.inter / np.maximum(self.union, 1)
        res.update({f"IoU {nm}": float(iou[i]) for i, nm in enumerate(names)})
        res["mIoU"] = float(iou[self.union > 0].mean()) if (self.union > 0).any() else 0.0   # classes présentes
        return res


@torch.no_grad()
def evaluate(model, loader, names, things, device, amp_dtype) -> dict:
    model.eval()
    nc = len(names)
    pq = PQ(nc)
    for imgs, sems, insts, _, sizes in loader:
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            masks, logits = run(model, imgs.to(device), aux=False)[-1]
        masks = F.interpolate(masks.float(), size=imgs.shape[-2:], mode="bilinear", align_corners=False)
        for b in range(imgs.shape[0]):
            ph, pw = sizes[b]
            seg, segs = panoptic(masks[b, :, :ph, :pw], logits[b], nc, things)
            pq.add(seg.cpu().numpy(), [c + 1 for c, _ in segs], sems[b, :ph, :pw].numpy(),
                   insts[b, :ph, :pw].numpy(), things)
    model.train()
    return pq.result(names, things)


# ----------------------------------------------------------------------------- entraînement
def param_groups(model, lr: float, llrd: float, wd: float):
    """Taux d'apprentissage décroissant vers l'entrée du ViT (llrd par couche) ; tête et requêtes à lr."""
    L = model.config.num_hidden_layers
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("embeddings"):
            depth = 0
        elif n.startswith("layers."):
            depth = int(n.split(".")[1]) + 1
        else:
            depth = L + 1
        scale = llrd ** (L + 1 - depth)
        no_wd = p.ndim == 1 or n.endswith(("position_embeddings.weight", "cls_token", "register_tokens")) \
            or n.startswith("query")
        key = (depth, no_wd)
        groups.setdefault(key, {"params": [], "lr": lr * scale, "weight_decay": 0.0 if no_wd else wd})
        groups[key]["params"].append(p)
    for g in groups.values():
        g["base_lr"] = g["lr"]
    return list(groups.values())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/semseg"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sources", default="ext,rdd")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--size", type=int, default=1280, help="côté de l'entrée (celui du modèle pré-entraîné)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--llrd", type=float, default=0.8, help="décroissance du lr par couche du ViT")
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000, help="itérations d'échauffement")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--val-n", type=int, default=1500, help="images de validation par époque (toutes à la fin)")
    ap.add_argument("--limit", type=int, help="essai : images max par source")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--pretrained", default=PRETRAINED)
    ap.add_argument("--grad-ckpt", action="store_true", help="recalcul des activations (moins de mémoire, plus lent)")
    ap.add_argument("--focus", default="nid_de_poule", help="classe à privilégier ('' : aucune)")
    ap.add_argument("--repeat", type=float, default=4.0)
    ap.add_argument("--focus-crop", type=float, default=0.5)
    ap.add_argument("--tiny", action="store_true", help="essai : petit modèle aléatoire (entrée 256 px)")
    a = ap.parse_args()

    device = torch.device(a.device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    meta = json.loads((a.data / "semseg.json").read_text())
    pmeta = json.loads((a.data / "panoptic.json").read_text())
    names, things = meta["names"], pmeta["things"]
    nc = len(names)
    cls_ok = {"ext": torch.ones(nc, dtype=torch.bool), "rdd": torch.zeros(nc, dtype=torch.bool)}
    cls_ok["rdd"][pmeta["rdd_annotated"]] = True
    if a.tiny:
        a.size = 256
    a.out.mkdir(parents=True, exist_ok=True)
    sources = a.sources.split(",")
    focus = names.index(a.focus) if a.focus else None
    train_ds = Pano(a.data, "train", sources, True, a.size, a.limit, focus=focus, focus_crop=a.focus_crop)
    val_ds = Pano(a.data, "val", ["ext"], False, a.size, a.limit, subset=a.val_n, focus=focus, keep_focus=True)
    full_val = Pano(a.data, "val", ["ext"], False, a.size, a.limit)
    kw = dict(num_workers=a.workers, collate_fn=collate, pin_memory=device.type == "cuda",
              persistent_workers=a.workers > 0)
    if focus is not None and a.repeat != 1:
        sampler = torch.utils.data.WeightedRandomSampler(train_ds.weights(a.repeat), len(train_ds), replacement=True)
        train_dl = DataLoader(train_ds, a.batch, sampler=sampler, drop_last=True, **kw)
    else:
        train_dl = DataLoader(train_ds, a.batch, shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(val_ds, 2, **kw)
    n_rdd = sum(s == "rdd" for s, _ in train_ds.items)
    print(f"train : {len(train_ds)} images (dont RDD {n_rdd}), {len(train_ds.has_focus)} avec {a.focus} "
          f"(×{a.repeat:g}) · val : {len(val_ds)} / {len(full_val)} · objets : "
          + ", ".join(names[i] for i in things), flush=True)

    model = build_model(nc, a.pretrained, a.tiny).to(device)
    model.grad_ckpt = a.grad_ckpt
    opt = torch.optim.AdamW(param_groups(model, a.lr, a.llrd, a.wd), betas=(0.9, 0.999))
    total = a.epochs * len(train_dl)
    warm = min(a.warmup, max(1, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, 1 - (s - warm) / max(1, total - warm)) ** 0.9)
    crit = Criterion(nc, device, n_points=12544 if not a.tiny else 1024)
    start, best, hist = 0, -1.0, []
    last = a.out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best, hist = ck["epoch"] + 1, ck["best"], ck["hist"]
        print(f"reprise à l'époque {start + 1}, meilleure PQ {best:.4f}", flush=True)
    cfg = {**{k: str(v) for k, v in vars(a).items()}, "names": names, "things": things,
           "mean": MEAN.tolist(), "std": STD.tolist()}
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    model.train()
    for ep in range(start, a.epochs):
        t0, run_l = time.time(), {}
        for it, (imgs, sems, insts, rdd, _) in enumerate(train_dl, 1):
            imgs, sems, insts = imgs.to(device, non_blocking=True), sems.to(device), insts.to(device)
            tgts = [targets_of(sems[b], insts[b], things, nc) for b in range(imgs.shape[0])]
            ok = torch.stack([cls_ok["rdd" if r else "ext"] for r in rdd.tolist()]).to(device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                outs = run(model, imgs)
            loss, parts = 0.0, {}
            for masks, logits in outs:
                l, p = crit(masks, logits, tgts, ok)
                loss = loss + l
                for k, v in p.items():
                    parts[k] = parts.get(k, 0) + v / len(outs)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for k, v in parts.items():
                run_l[k] = run_l.get(k, 0) + v
            if it % 50 == 0 or it == len(train_dl):
                mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0
                print(f"ép {ep + 1}/{a.epochs} it {it}/{len(train_dl)} "
                      + " ".join(f"{k} {v / it:.4f}" for k, v in run_l.items())
                      + f" · {it * a.batch / (time.time() - t0):.1f} img/s · {mem:.1f} Go", flush=True)
        res = evaluate(model, val_dl, names, things, device, amp_dtype)
        hist.append({"epoch": ep + 1, **{k: v / len(train_dl) for k, v in run_l.items()}, **res})
        print(f"ép {ep + 1} val : PQ {res['PQ']:.4f} · objets {res['PQ objets']:.4f} · zones {res['PQ zones']:.4f} · "
              f"mIoU {res['mIoU']:.4f} · " + " ".join(f"{k} {v:.3f}" for k, v in res.items()
                                                    if k.startswith(("PQ ", "rappel", "précision"))
                                                    and k not in ("PQ objets", "PQ zones"))
              + f" · {(time.time() - t0) / 60:.1f} min", flush=True)
        if res["PQ"] > best:
            best = res["PQ"]
            torch.save({"model": model.state_dict(), "epoch": ep + 1, "val": res, "config": cfg}, a.out / "best.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best, "hist": hist}, a.out / "last.pt.tmp")
        (a.out / "last.pt.tmp").replace(last)
        (a.out / "history.json").write_text(json.dumps(hist, indent=1, ensure_ascii=False))

    ck = torch.load(a.out / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    res = evaluate(model, DataLoader(full_val, 2, **kw), names, things, device, amp_dtype)
    (a.out / "val_best.json").write_text(json.dumps({"epoch": ck["epoch"], **res}, indent=1, ensure_ascii=False))
    print(f"meilleur (époque {ck['epoch']}), validation complète ({len(full_val)} images) : "
          + " ".join(f"{k} {v:.3f}" for k, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
