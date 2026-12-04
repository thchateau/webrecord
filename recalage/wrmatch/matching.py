"""Recalage de chaque position sur la rue la plus proche.

Pour chaque image, on cherche les tronçons OSM à moins de `max_distance_m`,
et on retient celui de coût minimal :

    coût = distance au tronçon
         + heading_weight_m × |sin(écart entre le cap du véhicule et la rue)|
         + unnamed_penalty_m si la voie n'a pas de nom

Le terme de cap départage les rues proches aux carrefours : une rue
perpendiculaire au déplacement est pénalisée de `heading_weight_m` mètres.
Il n'est appliqué que si le cap est connu et la vitesse suffisante.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

from .osm import StreetNetwork, Way

# Voies carrossables + piétonnes (images prises à pied).
DEFAULT_CLASSES = [
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
    "residential", "living_street", "service", "pedestrian", "road", "busway",
]


@dataclass
class MatchParams:
    max_distance_m: float = 30.0
    heading_weight_m: float = 10.0
    min_speed_for_heading: float = 1.0
    unnamed_penalty_m: float = 5.0
    ambiguity_margin_m: float = 2.0
    highway_classes: list[str] | None = field(default_factory=lambda: list(DEFAULT_CLASSES))


def utm_epsg(lat: float, lon: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def _bearing_xy(dx: float, dy: float) -> float:
    return math.degrees(math.atan2(dx, dy)) % 360


def _axis_diff(a: float, b: float) -> float:
    """Écart angulaire entre deux directions non orientées (0–90°)."""
    d = abs(a - b) % 180
    return min(d, 180 - d)


def match_points(df: pd.DataFrame, network: StreetNetwork, params: MatchParams) -> pd.DataFrame:
    """Renvoie une copie de df enrichie des colonnes de recalage."""
    out = df.copy().reset_index(drop=True)
    cols = {
        "street": None, "osm_way_id": None, "highway": None,
        "snap_lat": np.nan, "snap_lon": np.nan, "snap_dist_m": np.nan,
        "heading_diff_deg": np.nan, "n_candidates": 0, "alt_street": None, "match_status": "aucune rue",
    }
    for c, v in cols.items():
        out[c] = v
    out["street"] = out["street"].astype(object)
    out["alt_street"] = out["alt_street"].astype(object)
    out["highway"] = out["highway"].astype(object)
    out["osm_way_id"] = out["osm_way_id"].astype(object)
    out["match_status"] = out["match_status"].astype(object)
    if out.empty:
        return out

    classes = set(params.highway_classes) if params.highway_classes else None
    ways: list[Way] = [w for w in network.ways if classes is None or w.highway in classes]
    if not ways:
        return out

    lat0, lon0 = float(out["lat"].mean()), float(out["lon"].mean())
    epsg = utm_epsg(lat0, lon0)
    fwd = Transformer.from_crs(4326, epsg, always_xy=True)
    inv = Transformer.from_crs(epsg, 4326, always_xy=True)

    lines = []
    for w in ways:
        xs, ys = fwd.transform([c[0] for c in w.coords], [c[1] for c in w.coords])
        lines.append(LineString(list(zip(xs, ys))))
    tree = STRtree(lines)

    px, py = fwd.transform(out["lon"].to_numpy(), out["lat"].to_numpy())
    pts = shapely.points(px, py)
    pidx, lidx = tree.query(pts, predicate="dwithin", distance=params.max_distance_m)

    cands: dict[int, list[int]] = {}
    for p, l in zip(pidx.tolist(), lidx.tolist()):
        cands.setdefault(p, []).append(l)

    heading = out["heading_deg"].to_numpy(dtype=float)
    speed = out["speed_mps"].to_numpy(dtype=float)

    for i, pt in enumerate(pts):
        lst = cands.get(i)
        if not lst:
            continue
        use_heading = (
            params.heading_weight_m > 0 and not math.isnan(heading[i])
            and (math.isnan(speed[i]) or speed[i] >= params.min_speed_for_heading)
        )
        scored = []
        for li in lst:
            line, way = lines[li], ways[li]
            d = line.distance(pt)
            s = line.project(pt)
            a = line.interpolate(max(0.0, s - 3))
            b = line.interpolate(min(line.length, s + 3))
            road_brg = _bearing_xy(b.x - a.x, b.y - a.y)
            diff = _axis_diff(heading[i], road_brg) if use_heading else float("nan")
            cost = d
            if use_heading:
                cost += params.heading_weight_m * math.sin(math.radians(diff))
            if not way.name:
                cost += params.unnamed_penalty_m
            scored.append((cost, d, s, diff, li))
        scored.sort()
        cost, d, s, diff, li = scored[0]
        way = ways[li]
        snap = lines[li].interpolate(s)
        slon, slat = inv.transform(snap.x, snap.y)

        # Ambiguïté : une autre rue (autre nom) presque aussi plausible.
        alt = next((c for c in scored[1:] if ways[c[4]].label != way.label), None)
        status = "ok"
        if alt and alt[0] - cost < params.ambiguity_margin_m:
            status = "ambigu"

        out.at[i, "street"] = way.label
        out.at[i, "osm_way_id"] = way.id
        out.at[i, "highway"] = way.highway
        out.at[i, "snap_lat"] = slat
        out.at[i, "snap_lon"] = slon
        out.at[i, "snap_dist_m"] = round(d, 2)
        out.at[i, "heading_diff_deg"] = None if math.isnan(diff) else round(diff, 1)
        out.at[i, "n_candidates"] = len(lst)
        out.at[i, "alt_street"] = ways[alt[4]].label if alt else None
        out.at[i, "match_status"] = status
    return out


def street_geometries(network: StreetNetwork, params: MatchParams) -> list[dict]:
    """Tronçons utilisés pour le recalage, pour l'affichage cartographique."""
    classes = set(params.highway_classes) if params.highway_classes else None
    return [
        {"path": [list(c) for c in w.coords], "name": w.label, "highway": w.highway, "osm_way_id": w.id}
        for w in network.ways if classes is None or w.highway in classes
    ]
