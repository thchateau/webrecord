"""Ligne de commande : python -m wrmatch export.zip -o resultat.csv"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import export
from .io import load_path
from .matching import MatchParams
from .osm import load_osm_file
from .pipeline import DEFAULT_CACHE, run_matching


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wrmatch", description="Recale les images WebRecord sur la rue OSM la plus proche.")
    ap.add_argument("input", help="ZIP WebRecord, captures.csv/.geojson ou dossier d'images géotaguées")
    ap.add_argument("-o", "--output", default="recalage.csv", help="fichier de sortie (.csv, .xlsx ou .geojson)")
    ap.add_argument("--osm", help="fichier .osm local au lieu d'Overpass")
    ap.add_argument("--max-dist", type=float, default=30, help="distance max à la rue (m)")
    ap.add_argument("--heading-weight", type=float, default=10, help="pénalité (m) pour une rue perpendiculaire au cap")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE), help="dossier de cache des tuiles OSM")
    a = ap.parse_args(argv)

    ds = load_path(a.input)
    print(f"{len(ds)} images chargées depuis {ds.source}", file=sys.stderr)
    params = MatchParams(max_distance_m=a.max_dist, heading_weight_m=a.heading_weight)
    net = load_osm_file(a.osm) if a.osm else None
    res = run_matching(ds, params, network=net, cache_dir=a.cache,
                       progress=lambda i, n: print(f"\rtuiles OSM {i}/{n}", end="", file=sys.stderr))
    print(file=sys.stderr)
    for k, v in res.stats().items():
        print(f"  {k} : {v}", file=sys.stderr)

    out = Path(a.output)
    data = {".xlsx": export.to_excel, ".geojson": export.to_geojson}.get(out.suffix.lower(), export.to_csv)(res)
    out.write_bytes(data)
    print(f"→ {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
