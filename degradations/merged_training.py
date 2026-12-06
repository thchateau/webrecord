"""Entraînement sur un dataset regroupé dont les sources n'annotent pas toutes les classes.

Activé à l'import (train.py l'importe), sans effet sur un dataset ordinaire :
il ne s'applique qu'aux images nommées `<source>__…` dont le dataset a un
`sources.json` (écrit par merge_datasets.py) :

    {"names": [...], "annotated": {"ext": [0, 1, …, 7], "rdd": [0, 2, 7]}}

1. Perte de classification : sur une image d'une source, l'erreur des classes
   que cette source n'annote pas est ignorée (poids 0). Une réparation visible
   sur une image RDD n'est donc ni apprise comme réparation ni comme fond ; les
   boîtes (perte de position) restent apprises normalement.
2. Mosaïque : les 4 images d'une mosaïque viennent de la même source, sinon une
   image RDD collée dans une mosaïque extend y apporterait des réparations non
   annotées.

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
from ultralytics.utils.loss import v8DetectionLoss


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


# ---------------------------------------------------------------- 1. perte
_orig_loss = v8DetectionLoss.loss


def _masked_loss(self, preds, batch):
    files = batch.get("im_file")
    mask = class_mask(list(files), self.nc, self.device) if files is not None else None
    if mask is None:
        return _orig_loss(self, preds, batch)
    base = self.class_weights
    self.class_weights = mask if base is None else mask * base   # appliqué par Ultralytics à la BCE (bs, ancres, nc)
    try:
        return _orig_loss(self, preds, batch)
    finally:
        self.class_weights = base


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
Mosaic.get_params = _get_params
Mosaic.get_indexes = _same_source_indexes
