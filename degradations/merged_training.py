"""Entraînement avec des annotations incomplètes : classes non annotées par une source, classe ambiguë.

Activé à l'import (train.py l'importe), sans effet sur un dataset ordinaire :
il ne s'applique qu'aux images nommées `<source>__…` dont le dataset a un
`sources.json` (écrit par merge_datasets.py) :

    {"names": [...], "annotated": {"ext": [0, 1, …, 8], "rdd": [0, 2, 7, 8]}}

1. Perte de classification : sur une image d'une source, l'erreur des classes
   que cette source n'annote pas est ignorée (poids 0). Une réparation visible
   sur une image RDD n'est donc ni apprise comme réparation ni comme fond ; les
   boîtes (perte de position) restent apprises normalement.
2. Mosaïque : les 4 images d'une mosaïque viennent de la même source, sinon une
   image RDD collée dans une mosaïque extend y apporterait des réparations non
   annotées.

3. Étiquettes ambiguës : le yaml du dataset peut déclarer des étiquettes
   au-delà des classes, chacune valant « l'une de ces classes » :

       ambiguous:
         9: [0, 8]   # fissure longitudinale ou transversale (orientation non renseignée)

   La boîte est apprise normalement (position, et « ce n'est aucune des autres
   classes »), mais l'erreur entre les classes candidates est ignorée sur les
   ancres qui lui sont affectées. Sans `ambiguous`, rien ne change.

Les correctifs portent sur des classes d'Ultralytics (v8DetectionLoss, Mosaic) :
ils sont appliqués au niveau du module, donc aussi dans les processus des
workers du chargement des images.
"""
from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path

import torch
from ultralytics.data.augment import Mosaic
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils.loss import v8DetectionLoss

AMBIGUOUS: dict[int, list[int]] = {}      # étiquette → classes candidates, lu dans le yaml du dataset


def source_of(path: str | None) -> str | None:
    name = Path(path).name if path else ""
    return name.split("__", 1)[0] if "__" in name else None


@lru_cache(maxsize=16)
def _sources(images_dir: str) -> dict[str, list[int]] | None:
    """Classes annotées par source, lues dans le sources.json du dataset (dossier parent de images/)."""
    for d in list(Path(images_dir).parents)[:3]:            # …/merged_yolo/images/train → …/merged_yolo
        f = d / "sources.json"
        if f.exists():
            return {k: list(v) for k, v in json.loads(f.read_text())["annotated"].items()}
    return None


@lru_cache(maxsize=64)
def _mask_row(images_dir: str, source: str | None, nc: int) -> tuple[float, ...] | None:
    ann = _sources(images_dir)
    if not ann or source not in ann or len(ann[source]) == nc:
        return None
    keep = set(ann[source])
    return tuple(1.0 if c in keep else 0.0 for c in range(nc))


def class_mask(im_files: list[str], nc: int, device) -> torch.Tensor | None:
    """Poids (batch, 1, nc) : 0 pour les classes non annotées par la source de chaque image ; None si inutile."""
    rows = [_mask_row(str(Path(f).parent), source_of(f), nc) for f in im_files]
    if all(r is None for r in rows):
        return None
    m = torch.tensor([r or (1.0,) * nc for r in rows], device=device)
    return m.view(len(rows), 1, nc)


# ---------------------------------------------------------------- 3. étiquettes ambiguës (dataset)
_orig_get_labels = YOLODataset.get_labels
_orig_verify_args = YOLODataset.verify_args


def _ambiguous_of(data: dict) -> dict[int, list[int]]:
    return {int(k): [int(c) for c in v] for k, v in (data.get("ambiguous") or {}).items()}


def _get_labels(self):
    """Mémorise les étiquettes ambiguës du dataset (processus principal, avant l'entraînement)."""
    AMBIGUOUS.update(_ambiguous_of(self.data))
    return _orig_get_labels(self)


def _verify_args(self):
    """Accepte les étiquettes ambiguës (> nc) à la vérification des fichiers d'étiquettes."""
    func, args = _orig_verify_args(self)
    amb = _ambiguous_of(self.data)
    if not amb:
        return func, args
    n = max(len(self.data["names"]), max(amb) + 1)
    return func, ((*a[:4], n, *a[5:]) for a in args)


def ambiguous_targets(self, batch: dict):
    """(batch avec les étiquettes ambiguës remplacées par leur 1re candidate, poids par cible complétés
    comme gt_labels (bs, n_max, nc)) ; (batch, None) s'il n'y en a pas."""
    cls = batch["cls"].view(-1)
    if not AMBIGUOUS or not len(cls) or cls.max() < self.nc:
        return batch, None
    rows = torch.ones(len(cls) + 1, self.nc, device=self.device)        # ligne 0 : remplissage
    new = cls.clone()
    for code, cands in AMBIGUOUS.items():
        sel = (cls == code).nonzero().view(-1)
        if len(sel):
            new[sel] = cands[0]
            rows[(sel + 1).view(-1, 1).to(self.device), torch.tensor(cands, device=self.device)] = 0.0
    idx = torch.arange(1, len(cls) + 1, device=self.device, dtype=torch.float32)
    t = torch.cat((batch["batch_idx"].view(-1, 1).to(self.device), idx.view(-1, 1),
                   torch.zeros(len(cls), 4, device=self.device)), 1)
    padded = self.preprocess(t, len(batch["img"]), scale_tensor=torch.ones(4, device=self.device))
    gt_rows = rows[padded[..., 0].long()]                                 # (bs, n_max, nc)
    return {**batch, "cls": new.view(batch["cls"].shape)}, gt_rows


# ---------------------------------------------------------------- 1 et 3. perte
_orig_loss = v8DetectionLoss.loss


def _masked_loss(self, preds, batch):
    files = batch.get("im_file")
    mask = class_mask(list(files), self.nc, self.device) if files is not None else None
    batch, gt_rows = ambiguous_targets(self, batch)
    if mask is None and gt_rows is None:
        return _orig_loss(self, preds, batch)
    base = self.class_weights
    weights = base if mask is None else mask if base is None else mask * base   # (bs | 1, 1, nc) ou None
    self.class_weights = weights               # appliqué par Ultralytics à la BCE (bs, ancres, nc)
    assigner = self.assigner
    if gt_rows is not None:
        def assign(*args, **kw):
            out = assigner(*args, **kw)                                   # (…, fg_mask, target_gt_idx)
            fg, gt_idx = out[3], out[4]
            rows = gt_rows.gather(1, gt_idx.unsqueeze(-1).expand(-1, -1, self.nc))
            w = torch.where(fg.unsqueeze(-1).bool(), rows, torch.ones_like(rows))
            self.class_weights = w if weights is None else w * weights
            return out
        self.assigner = assign
    try:
        return _orig_loss(self, preds, batch)
    finally:
        self.class_weights = base
        self.assigner = assigner


# ---------------------------------------------------------------- 2. mosaïque
_orig_get_params = Mosaic.get_params
_orig_get_indexes = Mosaic.get_indexes


def _get_params(self, labels):
    self._mix_source = source_of(labels.get("im_file"))
    return _orig_get_params(self, labels)


def _same_source_indexes(self):
    src = getattr(self, "_mix_source", None)
    files = getattr(self.dataset, "im_files", None)
    if src is None or not files or _sources(str(Path(files[0]).parent)) is None:
        return _orig_get_indexes(self)
    if self.buffer_enabled:
        pool = [i for i in self.dataset.buffer if source_of(files[i]) == src]
        if pool:
            return random.choices(pool, k=self.n - 1)
    by_src = getattr(self.dataset, "_by_source", None)
    if by_src is None:
        by_src = {}
        for i, f in enumerate(files):
            by_src.setdefault(source_of(f), []).append(i)
        self.dataset._by_source = by_src
    return random.choices(by_src[src], k=self.n - 1)


v8DetectionLoss.loss = _masked_loss
YOLODataset.get_labels = _get_labels
YOLODataset.verify_args = _verify_args
Mosaic.get_params = _get_params
Mosaic.get_indexes = _same_source_indexes
