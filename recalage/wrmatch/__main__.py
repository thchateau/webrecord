"""Ligne de commande : python -m wrmatch export.zip -o resultat.csv"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import export
from .io import load_path, merge
from .matching import MatchParams
from .osm import load_osm_file
from .pipeline import DEFAULT_CACHE, run_matching


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wrmatch", description="Recale les images WebRecord sur la rue OSM la plus proche.")
    ap.add_argument("input", nargs="+",
                    help="ZIP WebRecord (ou toutes ses parties), captures.csv/.geojson ou dossier d'images géotaguées")
    ap.add_argument("-o", "--output", default="recalage.csv", help="fichier de sortie (.csv, .xlsx ou .geojson)")
    ap.add_argument("--osm", help="fichier .osm local au lieu d'Overpass")
    ap.add_argument("--max-dist", type=float, default=30, help="distance max à la rue (m)")
    ap.add_argument("--heading-weight", type=float, default=10, help="pénalité (m) pour une rue perpendiculaire au cap")
    ap.add_argument("--cache", default=str(DEFAULT_CACHE), help="dossier de cache des tuiles OSM")
    ap.add_argument("--damage", nargs="?", const="default", metavar="MODELE",
                    help="détecter les dégradations de chaussée : nom d'un modèle de models/ (voir --list-models) "
                         "ou chemin d'un .onnx ; défaut : road_damage_yolo26s")
    ap.add_argument("--list-models", action="store_true", help="lister les modèles de dégradations et quitter")
    ap.add_argument("--conf", type=float, default=0.25, help="seuil de confiance des dégradations")
    ap.add_argument("--segment", type=float, default=100, metavar="M",
                    help="longueur des segments de rue (m) pour la synthèse et le score par segment")
    ap.add_argument("--min-images", type=int, default=3, metavar="N",
                    help="nombre d'images en dessous duquel un segment est marqué peu fiable")
    ap.add_argument("--images-zip", metavar="ZIP",
                    help="avec --damage : écrire aussi un ZIP des images avec les boîtes dessinées")
    ap.add_argument("--images-zip-all", action="store_true",
                    help="mettre dans --images-zip aussi les images sans dégradation (non annotées)")
    ap.add_argument("--weights", metavar="D00=1,D10=1,D20=2,D40=3",
                    help="poids des dégradations dans le score, par classe du modèle "
                         "(défaut : poids de chaque classe, voir --list-models)")
    if "--list-models" in (sys.argv[1:] if argv is None else argv):
        from .damage import list_models

        for m in list_models():
            print(f"{m.path.stem}  ({m.title})")
            print("    " + ", ".join(f"{c.code}={c.weight:g}" for c in m.classes))
        return 0
    a = ap.parse_args(argv)
    if a.images_zip and not a.damage:
        ap.error("--images-zip demande --damage")

    ds = merge([load_path(i) for i in a.input])
    print(f"{len(ds)} images chargées depuis {ds.source}", file=sys.stderr)
    params = MatchParams(max_distance_m=a.max_dist, heading_weight_m=a.heading_weight)
    net = load_osm_file(a.osm) if a.osm else None
    res = run_matching(ds, params, network=net, cache_dir=a.cache,
                       progress=lambda i, n: print(f"\rtuiles OSM {i}/{n}", end="", file=sys.stderr))
    print(file=sys.stderr)
    seg_masks, seg_codes = None, None
    if a.damage:
        from .damage import SegmentationDetector, detect_dataset, make_detector, resolve_model

        det = make_detector(resolve_model(a.damage))
        if isinstance(det, SegmentationDetector):
            seg_masks, seg_codes = {}, [det.codes[k] for k in sorted(det.codes)]
        print(f"modèle : {det.path.name} ({', '.join(c.code for c in det.classes)})", file=sys.stderr)
        boxes = detect_dataset(ds, det, conf=min(a.conf, 0.1), masks=seg_masks,
                               progress=lambda i, n: print(f"\rdégradations {i}/{n}", end="", file=sys.stderr))
        print(file=sys.stderr)
        res = res.with_damage(boxes, conf=a.conf, classes=det.classes)
    weights = {k.strip(): float(v) for k, v in (kv.split("=") for kv in a.weights.split(","))} if a.weights else None
    if weights and res.has_damage and (unknown := set(weights) - {c.code for c in res.classes}):
        ap.error(f"--weights : classes inconnues pour ce modèle : {', '.join(sorted(unknown))} "
                 f"(classes : {', '.join(c.code for c in res.classes)})")
    res = res.with_segments(a.segment, weights, a.min_images)
    for k, v in res.stats().items():
        print(f"  {k} : {v}", file=sys.stderr)

    out = Path(a.output)
    data = {".xlsx": export.to_excel, ".geojson": export.to_geojson}.get(out.suffix.lower(), export.to_csv)(res)
    out.write_bytes(data)
    print(f"→ {out}", file=sys.stderr)
    if out.suffix.lower() == ".csv":
        seg_out = out.with_name(out.stem + "_segments.csv")
        seg_out.write_bytes(export.segments_to_csv(res))
        print(f"→ {seg_out} (une ligne par segment de ~{a.segment:g} m)", file=sys.stderr)
    elif out.suffix.lower() == ".geojson":
        seg_out = out.with_name(out.stem + "_segments.geojson")
        seg_out.write_bytes(export.segments_to_geojson(res))
        print(f"→ {seg_out}", file=sys.stderr)
    if res.has_damage and out.suffix.lower() == ".csv":
        boxes_out = out.with_name(out.stem + "_degradations.csv")
        boxes_out.write_bytes(export.detections_to_csv(res))
        print(f"→ {boxes_out} (une ligne par boîte)", file=sys.stderr)
    if a.images_zip:
        z = export.annotated_images_zip(res, ds, only_damaged=not a.images_zip_all, masks=seg_masks, codes=seg_codes,
                                        progress=lambda i, n: print(f"\rimages annotées {i}/{n}", end="",
                                                                    file=sys.stderr))
        Path(a.images_zip).write_bytes(z)
        print(f"\n→ {a.images_zip}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
