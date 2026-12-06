"""Découpage des rues en segments (~100 m) et score d'état de chaussée par segment.

Découpage : les tronçons OSM d'une même rue sont raccordés en lignes continues
(shapely.linemerge), puis chaque ligne est coupée en parts égales d'environ
`length_m` (une ligne de 230 m donne 2 segments de 115 m, pas 100 + 100 + 30).
Seules les lignes où passe au moins une image sont gardées ; leurs segments
sans image sont marqués « non couvert ».

Chaque image recalée est rattachée au segment qui contient son point recalé.

Score d'un segment (ou d'une rue) :

    indice = Σ_classes poids × nombre de boîtes / nombre d'images
    score  = 100 / (1 + indice)

100 : aucune dégradation ; 50 : une dégradation de poids 1 par image en
moyenne ; il tend vers 0 quand les dégradations s'accumulent. Diviser par le
nombre d'images rend comparables des segments plus ou moins photographiés.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import LineString
from shapely.ops import linemerge, substring

from .damage import CLASSES, DamageClass
from .matching import utm_epsg
from .osm import StreetNetwork

# Poids par type de dégradation : ceux des classes (wrmatch.damage.KNOWN_CLASSES).
# Pour le modèle RDD2022 : fissures 1, faïençage 2, nid de poule 3.
DEFAULT_WEIGHTS = {code: c.weight for code, c in CLASSES.items()}


@dataclass(frozen=True)
class Condition:
    label: str
    min_score: float
    color: tuple[int, int, int]


# Classes d'état, de la meilleure à la pire (seuil bas inclus).
CONDITIONS = [
    Condition("bon", 80, (22, 163, 74)),          # indice ≤ 0,25
    Condition("moyen", 50, (234, 179, 8)),        # indice ≤ 1
    Condition("degrade", 25, (249, 115, 22)),     # indice ≤ 3
    Condition("tres degrade", 0, (220, 38, 38)),
]
NOT_COVERED = Condition("non couvert", -1, (160, 160, 160))


def condition_of(score: float | None) -> Condition:
    if score is None or pd.isna(score):
        return NOT_COVERED
    return next(c for c in CONDITIONS if score >= c.min_score)


def damage_index(counts: pd.DataFrame, n_images: pd.Series, weights: dict[str, float] | None = None,
                 classes: list[DamageClass] | None = None) -> pd.Series:
    """Somme pondérée des dégradations par image. `counts` a une colonne par classe (DamageClass.column).

    `weights` (par code) remplace le poids par défaut de chaque classe.
    """
    classes = classes if classes is not None else list(CLASSES.values())
    w = weights or {}
    total = sum((counts[c.column] * w.get(c.code, c.weight) for c in classes if c.column in counts),
                pd.Series(0.0, index=counts.index))
    return (total / n_images.where(n_images > 0)).astype(float)


def score_of(index: pd.Series) -> pd.Series:
    return (100 / (1 + index)).round(0)


def build_segments(table: pd.DataFrame, network: StreetNetwork, highway_classes: list[str] | None,
                   length_m: float = 100.0) -> tuple[pd.DataFrame, pd.Series]:
    """Découpe les rues parcourues en segments et rattache chaque image à son segment.

    Renvoie (segments, segment_id par image) ; segments a les colonnes
    segment_id, street, segment (libellé), start_m, end_m, length_m, path (lon, lat).
    """
    cols = ["segment_id", "street", "segment", "start_m", "end_m", "length_m", "path"]
    img_seg = pd.Series(pd.NA, index=table.index, dtype="Int64", name="segment_id")
    snapped = table.dropna(subset=["street", "snap_lat"])
    if snapped.empty:
        return pd.DataFrame(columns=cols), img_seg

    lat0, lon0 = float(table["lat"].mean()), float(table["lon"].mean())
    epsg = utm_epsg(lat0, lon0)
    fwd = Transformer.from_crs(4326, epsg, always_xy=True)
    inv = Transformer.from_crs(epsg, 4326, always_xy=True)
    classes = set(highway_classes) if highway_classes else None

    by_label: dict[str, list[LineString]] = {}
    wanted = set(snapped["street"])
    for w in network.ways:
        if w.label in wanted and (classes is None or w.highway in classes):
            xs, ys = fwd.transform([c[0] for c in w.coords], [c[1] for c in w.coords])
            by_label.setdefault(w.label, []).append(LineString(list(zip(xs, ys))))

    rows = []
    for street, grp in snapped.groupby("street", sort=False):
        lines = by_label.get(street)
        if not lines:
            continue
        merged = linemerge(lines)
        chains = list(merged.geoms) if merged.geom_type == "MultiLineString" else [merged]
        px, py = fwd.transform(grp["snap_lon"].to_numpy(), grp["snap_lat"].to_numpy())
        pts = shapely.points(px, py)
        # Ligne la plus proche de chaque point recalé, puis abscisse le long de cette ligne.
        dist = np.array([[ch.distance(pt) for ch in chains] for pt in pts])
        nearest = dist.argmin(axis=1)
        used = sorted(set(nearest.tolist()))
        multi = len(used) > 1
        for k_chain, ci in enumerate(used):
            ch = chains[ci]
            n = max(1, round(ch.length / length_m))
            step = ch.length / n
            first_id = len(rows)
            for k in range(n):
                piece = substring(ch, k * step, (k + 1) * step)
                lon, lat = inv.transform(*piece.xy)
                prefix = f"{street} [{k_chain + 1}]" if multi else street
                rows.append((len(rows), street, f"{prefix} {k * step:.0f}–{(k + 1) * step:.0f} m",
                             round(k * step, 1), round((k + 1) * step, 1), round(step, 1),
                             [[round(a, 7), round(b, 7)] for a, b in zip(lon, lat)]))
            mask = nearest == ci
            pos = np.array([ch.project(pt) for pt in pts[mask]])
            k_img = np.minimum((pos // step).astype(int), n - 1)
            img_seg.loc[grp.index[mask]] = first_id + k_img
    return pd.DataFrame(rows, columns=cols), img_seg
