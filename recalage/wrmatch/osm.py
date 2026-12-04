"""Réseau de rues OpenStreetMap : téléchargement Overpass (par tuiles, avec
cache disque et repli sur plusieurs serveurs) ou lecture d'un fichier .osm local.

Données © contributeurs OpenStreetMap, licence ODbL.
"""
from __future__ import annotations

import json
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import requests

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
USER_AGENT = "wrmatch/0.1 (recalage d'images sur OSM)"
TILE_DEG = 0.01  # ~1,1 km en latitude

# Voies récupérées : tout ce qui porte highway=*, sauf ce qui n'est pas une voie réelle.
_EXCLUDED = "proposed|construction|abandoned|razed|platform|elevator|corridor|bus_stop|services|rest_area|raceway|emergency_bay"
_QUERY = '[out:json][timeout:60];way["highway"]["highway"!~"^({ex})$"]({s},{w},{n},{e});out geom tags;'


@dataclass
class Way:
    id: int
    coords: list[tuple[float, float]]  # (lon, lat)
    highway: str
    name: str | None = None
    ref: str | None = None
    oneway: bool = False
    tags: dict = field(default_factory=dict, repr=False)

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        if self.ref:
            return self.ref
        return f"(sans nom – {self.highway})"


@dataclass
class StreetNetwork:
    ways: list[Way]
    source: str = ""

    def __len__(self) -> int:
        return len(self.ways)

    def highway_classes(self) -> list[str]:
        return sorted({w.highway for w in self.ways})


# --------------------------------------------------------------------- Overpass

def _tiles_for_points(lats: Iterable[float], lons: Iterable[float], margin_m: float) -> set[tuple[int, int]]:
    tiles = set()
    for lat, lon in zip(lats, lons):
        dlat = margin_m / 111_320
        dlon = margin_m / (111_320 * max(0.1, math.cos(math.radians(lat))))
        for la in (lat - dlat, lat + dlat):
            for lo in (lon - dlon, lon + dlon):
                tiles.add((math.floor(la / TILE_DEG), math.floor(lo / TILE_DEG)))
    return tiles


def _query_overpass(bbox: tuple[float, float, float, float], endpoints: list[str], retries: int = 3) -> dict:
    s, w, n, e = bbox
    q = _QUERY.format(ex=_EXCLUDED, s=s, w=w, n=n, e=e)
    last = None
    for attempt in range(retries):
        for url in endpoints:
            try:
                r = requests.post(url, data={"data": q}, headers={"User-Agent": USER_AGENT}, timeout=90)
                if r.status_code == 200 and r.headers.get("content-type", "").startswith("application/json"):
                    return r.json()
                last = f"{url} → HTTP {r.status_code}"
            except requests.RequestException as exc:
                last = f"{url} → {exc}"
        time.sleep(2 ** attempt * 2)
    raise RuntimeError(f"Overpass indisponible ({last}). Réessayez plus tard ou chargez un fichier .osm.")


def fetch_network(
    lats: Iterable[float],
    lons: Iterable[float],
    margin_m: float = 60,
    cache_dir: str | Path | None = None,
    endpoints: list[str] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> StreetNetwork:
    """Télécharge les rues autour des points (tuiles de ~1 km, mises en cache)."""
    lats, lons = list(lats), list(lons)
    tiles = sorted(_tiles_for_points(lats, lons, margin_m))
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    endpoints = endpoints or OVERPASS_ENDPOINTS

    ways: dict[int, Way] = {}
    for i, (ty, tx) in enumerate(tiles):
        f = cache / f"tile_{ty}_{tx}.json" if cache else None
        if f and f.exists():
            data = json.loads(f.read_text())
        else:
            bbox = (ty * TILE_DEG, tx * TILE_DEG, (ty + 1) * TILE_DEG, (tx + 1) * TILE_DEG)
            data = _query_overpass(tuple(round(v, 6) for v in bbox), endpoints)
            if f:
                f.write_text(json.dumps(data))
            time.sleep(1)  # politesse envers les serveurs publics
        for w in _ways_from_overpass(data):
            ways.setdefault(w.id, w)
        if progress:
            progress(i + 1, len(tiles))
    return StreetNetwork(list(ways.values()), source=f"Overpass ({len(tiles)} tuiles)")


def _ways_from_overpass(data: dict) -> Iterable[Way]:
    for el in data.get("elements", []):
        if el.get("type") != "way" or "geometry" not in el:
            continue
        coords = [(p["lon"], p["lat"]) for p in el["geometry"] if p]
        if len(coords) >= 2:
            yield _make_way(el["id"], coords, el.get("tags", {}))


def _make_way(wid: int, coords, tags: dict) -> Way:
    return Way(
        id=int(wid), coords=coords, highway=tags.get("highway", "?"),
        name=tags.get("name"), ref=tags.get("ref"),
        oneway=tags.get("oneway") in ("yes", "1", "true", "-1"), tags=tags,
    )


# --------------------------------------------------------------------- fichier local

def load_osm_file(path_or_bytes: str | Path | bytes) -> StreetNetwork:
    """Lit un fichier OSM XML (export JOSM, overpass-turbo, osmium cat -f osm)."""
    if isinstance(path_or_bytes, (str, Path)):
        root = ET.parse(path_or_bytes).getroot()
        src = str(path_or_bytes)
    else:
        root = ET.fromstring(path_or_bytes)
        src = "fichier .osm"
    nodes = {n.get("id"): (float(n.get("lon")), float(n.get("lat"))) for n in root.iter("node")}
    ways = []
    for w in root.iter("way"):
        tags = {t.get("k"): t.get("v") for t in w.iter("tag")}
        if "highway" not in tags:
            continue
        coords = [nodes[nd.get("ref")] for nd in w.iter("nd") if nd.get("ref") in nodes]
        if len(coords) >= 2:
            ways.append(_make_way(w.get("id"), coords, tags))
    return StreetNetwork(ways, source=src)
