"""Collecte les images Panoramax d'une commune et les exporte au format WebRecord.

Panoramax (panoramax.fr) : photos de rue géolocalisées en licence ouverte
(CC BY-SA 4.0 ou Licence ouverte Etalab, indiquée image par image), visages et
plaques floutés. L'API publique (STAC, sans clé) est interrogée sur l'emprise
de la commune (contour officiel de geo.api.gouv.fr), puis seules les images
dans le contour sont gardées.

Sortie : un ou plusieurs ZIP identiques à ceux de WebRecord, lisibles par
l'application de recalage (`python -m wrmatch`, streamlit) :

    images/IMG_<date>_<n°>.jpg     JPEG avec position GPS et cap dans l'EXIF
    captures.csv                    mêmes colonnes que WebRecord
    captures.geojson
    panoramax_credits.csv           attribution exigée par la licence (id, auteur, licence, lien)

Les panoramas 360° sont reprojetés en vue avant (comme une caméra de tableau
de bord : 90° de champ, horizontale, dans le cap de la prise de vue) ;
--no-360 les écarte. Les images sont réduites à --width pixels de large.
Les séquences très denses sont éclaircies (--min-dist mètres entre deux images).

    .venv/bin/python tools/panoramax_collect.py --commune Combronde --dry-run    # comptage, sans téléchargement
    .venv/bin/python tools/panoramax_collect.py --commune Combronde -o exports/
    .venv/bin/python tools/panoramax_collect.py --commune Combronde --since 2023-01-01 --limit 200 -o exports/
    .venv/bin/python tools/panoramax_collect.py --bbox 3.04,45.96,3.12,46.01 -o exports/
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

API = "https://api.panoramax.xyz/api"
GEO_API = "https://geo.api.gouv.fr/communes"
UA = {"User-Agent": "wrmatch-panoramax-collect/1.0"}
MAX_LIMIT = 32767
CSV_COLS = ["filename", "time_iso", "lat", "lon", "alt", "accuracy_m", "speed_mps", "heading_deg",
            "fix_age_ms", "extrapolated", "odometer_m", "n_persons", "n_vehicles", "n_boxes", "n_ignored",
            "infer_ms", "width", "height", "anonymized"]


def get_json(url: str, params: dict | None = None, retries: int = 4) -> dict | list:
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
                return json.load(r)
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(2 ** k)


def get_bytes(url: str, retries: int = 4) -> bytes:
    for k in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
                return r.read()
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(2 ** k)


# ----------------------------------------------------------------------------- zone

def commune(name: str, dep: str | None) -> tuple[str, list[list[list[tuple[float, float]]]]]:
    """(nom officiel, polygones [anneaux [(lon, lat)]]) de la commune."""
    params = {"nom": name, "fields": "nom,code,codeDepartement,contour", "format": "json", "geometry": "contour"}
    if dep:
        params["codeDepartement"] = dep
    res = [c for c in get_json(GEO_API, params) if c["nom"].lower() == name.lower()] or get_json(GEO_API, params)
    if not res:
        raise SystemExit(f"commune introuvable : {name}")
    if len(res) > 1:
        raise SystemExit("plusieurs communes : " + ", ".join(f"{c['nom']} ({c['codeDepartement']})" for c in res)
                         + " ; préciser --dep")
    c = res[0]
    g = c["contour"]
    polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
    return f"{c['nom']} ({c['code']})", [[[tuple(p) for p in ring] for ring in poly] for poly in polys]


def in_ring(x: float, y: float, ring) -> bool:
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def in_polys(x: float, y: float, polys) -> bool:
    return any(in_ring(x, y, poly[0]) and not any(in_ring(x, y, h) for h in poly[1:]) for poly in polys)


def search(bbox: tuple[float, float, float, float], since: str | None) -> list[dict]:
    """Toutes les images de l'emprise ; découpe l'emprise si la réponse atteint la limite de l'API."""
    params = {"bbox": ",".join(f"{v:.6f}" for v in bbox), "limit": MAX_LIMIT}
    if since:
        params["datetime"] = f"{since}T00:00:00Z/.."
    feats = get_json(f"{API}/search", params)["features"]
    if len(feats) < MAX_LIMIT:
        return feats
    x1, y1, x2, y2 = bbox
    xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
    out = {}
    for b in ((x1, y1, xm, ym), (xm, y1, x2, ym), (x1, ym, xm, y2), (xm, ym, x2, y2)):
        out |= {f["id"]: f for f in search(b, since)}
    return list(out.values())


# ----------------------------------------------------------------------------- sélection

def haversine(lon1, lat1, lon2, lat2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def is_360(f: dict) -> bool:
    io_ = f["properties"].get("pers:interior_orientation") or {}
    fov = io_.get("field_of_view")
    if fov is not None:
        return fov >= 360
    w, h = (io_.get("sensor_array_dimensions") or [0, 0])[:2]
    return bool(w and h and abs(w / h - 2) < 0.05)


def select(feats: list[dict], polys, min_dist: float, keep_360: bool) -> list[dict]:
    """Images dans le contour, triées par séquence et rang, éclaircies à `min_dist` mètres."""
    feats = [f for f in feats if polys is None or in_polys(*f["geometry"]["coordinates"][:2], polys)]
    if not keep_360:
        feats = [f for f in feats if not is_360(f)]
    feats.sort(key=lambda f: (f["collection"], f["properties"].get("geovisio:rank_in_collection") or 0,
                              f["properties"]["datetime"]))
    kept, last = [], {}
    for f in feats:
        lon, lat = f["geometry"]["coordinates"][:2]
        prev = last.get(f["collection"])
        if prev is None or haversine(*prev, lon, lat) >= min_dist:
            kept.append(f)
            last[f["collection"]] = (lon, lat)
    return kept


# ----------------------------------------------------------------------------- images

def front_view(eq: np.ndarray, out_w: int, out_h: int, hfov: float, pitch: float) -> np.ndarray:
    """Vue perspective centrée sur le milieu du panorama équirectangulaire (le cap de la prise de vue)."""
    H, W = eq.shape[:2]
    f = out_w / 2 / math.tan(math.radians(hfov) / 2)
    u, v = np.meshgrid(np.arange(out_w) - out_w / 2 + 0.5, np.arange(out_h) - out_h / 2 + 0.5)
    x, y, z = u / f, v / f, np.ones_like(u)
    c, s = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))   # pitch > 0 : vers le bas
    y, z = y * c + z * s, -y * s + z * c
    lon = np.arctan2(x, z)
    lat = np.arctan2(-y, np.hypot(x, z))
    mx = ((lon / (2 * math.pi) + 0.5) * W).astype(np.float32)
    my = ((0.5 - lat / math.pi) * H).astype(np.float32)
    return cv2.remap(eq, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


def rational(v: float, den: int = 10000) -> IFDRational:
    fr = Fraction(v).limit_denominator(den)
    return IFDRational(fr.numerator, fr.denominator)


def dms(v: float):
    v = abs(v)
    d = int(v)
    m = int((v - d) * 60)
    return rational(d, 1), rational(m, 1), rational((v - d - m / 60) * 3600, 1000)


def exif_bytes(lat: float, lon: float, heading: float | None, when: datetime) -> bytes:
    ex = Image.Exif()
    gps = {0: b"\x02\x03\x00\x00", 1: "N" if lat >= 0 else "S", 2: dms(lat), 3: "E" if lon >= 0 else "W", 4: dms(lon),
           18: "WGS-84", 29: when.strftime("%Y:%m:%d"),
           7: (rational(when.hour, 1), rational(when.minute, 1), rational(when.second + when.microsecond / 1e6, 1000))}
    if heading is not None:
        gps[16], gps[17] = "T", rational(heading % 360, 100)
    ex[0x8825] = gps
    ex[0x0132] = when.strftime("%Y:%m:%d %H:%M:%S")
    return ex.tobytes()


def fetch_image(f: dict, size: str, width: int, hfov: float, pitch: float, quality: int):
    """(octets JPEG, largeur, hauteur) de l'image, panorama reprojeté, réduite à `width`."""
    url = f["assets"][size]["href"]
    data = np.frombuffer(get_bytes(url), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"image illisible : {url}")
    if is_360(f):
        img = front_view(img, width, round(width * 9 / 16), hfov, pitch)
    elif img.shape[1] > width:
        h = round(img.shape[0] * width / img.shape[1])
        img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    p = f["properties"]
    lon, lat = f["geometry"]["coordinates"][:2]
    when = datetime.fromisoformat(p["datetime"].replace("Z", "+00:00")).astimezone(timezone.utc)
    buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).save(
        buf, "JPEG", quality=quality, exif=exif_bytes(lat, lon, p.get("view:azimuth"), when))
    return buf.getvalue(), img.shape[1], img.shape[0]


# ----------------------------------------------------------------------------- export

def rows_of(feats: list[dict]) -> list[dict]:
    """Une ligne WebRecord par image, dans l'ordre chronologique ; vitesse et odomètre calculés par séquence."""
    out, odo, prev = [], 0.0, {}
    for f in sorted(feats, key=lambda f: f["properties"]["datetime"]):
        p = f["properties"]
        lon, lat = f["geometry"]["coordinates"][:2]
        when = datetime.fromisoformat(p["datetime"].replace("Z", "+00:00")).astimezone(timezone.utc)
        speed = None
        pv = prev.get(f["collection"])
        if pv:
            d = haversine(pv[0], pv[1], lon, lat)
            dt = (when - pv[2]).total_seconds()
            odo += d
            if 0 < dt < 60:
                speed = d / dt
        prev[f["collection"]] = (lon, lat, when)
        out.append({"feature": f, "time": when, "lat": lat, "lon": lon, "speed": speed, "odometer": odo,
                    "heading": p.get("view:azimuth"), "accuracy": p.get("quality:horizontal_accuracy")})
    return out


def cell(v) -> str:
    """Comme csvCell de WebRecord (js/storage.js)."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.7f}".rstrip("0").rstrip(".")
    s = str(v)
    return '"' + s.replace('"', '""') + '"' if any(ch in s for ch in ',"\n') else s


def write_zip(path: Path, items: list[tuple[dict, str, bytes, int, int]]) -> None:
    lines, feats, credits = [CSV_COLS], [], [["filename", "panoramax_id", "sequence", "auteur", "licence", "date", "url"]]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for r, name, data, w, h in items:
            zf.writestr(f"images/{name}", data)
            iso = r["time"].strftime("%Y-%m-%dT%H:%M:%S.") + f"{r['time'].microsecond // 1000:03d}Z"
            lines.append([name, iso, r["lat"], r["lon"], None, r["accuracy"], r["speed"], r["heading"], 0, False,
                          round(r["odometer"], 1), None, None, None, None, None, w, h, True])
            props = {"filename": f"images/{name}", "time": iso, "accuracy": r["accuracy"], "speed": r["speed"],
                     "heading": r["heading"], "width": w, "height": h, "anonymized": True,
                     "source": "panoramax", "panoramax_id": r["feature"]["id"]}
            feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
                          "properties": props})
            f = r["feature"]
            credits.append([name, f["id"], f["collection"], f["properties"].get("geovisio:producer", ""),
                            f["properties"].get("license", ""), iso,
                            f"https://api.panoramax.xyz/#focus=pic&pic={f['id']}"])
        zf.writestr("captures.csv", "".join(",".join(cell(v) for v in line) + "\n" for line in lines))
        zf.writestr("captures.geojson", json.dumps({"type": "FeatureCollection", "features": feats}, indent=1,
                                                   ensure_ascii=False))
        c = io.StringIO()
        csv.writer(c).writerows(credits)
        zf.writestr("panoramax_credits.csv", c.getvalue())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    zone = ap.add_mutually_exclusive_group(required=True)
    zone.add_argument("--commune", help="nom de la commune (contour officiel, geo.api.gouv.fr)")
    zone.add_argument("--bbox", help="emprise lon1,lat1,lon2,lat2")
    ap.add_argument("--dep", help="code du département si le nom est ambigu (ex. 63)")
    ap.add_argument("-o", "--out", type=Path, default=Path("."), help="dossier des ZIP")
    ap.add_argument("--since", help="seulement les images prises depuis cette date (AAAA-MM-JJ)")
    ap.add_argument("--min-dist", type=float, default=5.0, help="distance minimale entre deux images d'une séquence (m)")
    ap.add_argument("--no-360", action="store_true", help="écarter les panoramas 360° au lieu de les reprojeter")
    ap.add_argument("--hfov", type=float, default=90.0, help="champ horizontal de la vue avant tirée des 360° (°)")
    ap.add_argument("--pitch", type=float, default=0.0, help="inclinaison vers le bas de cette vue (°) ; 0 : horizontale, le capot des caméras de toit reste en bas")
    ap.add_argument("--width", type=int, default=1920, help="largeur maximale des images exportées")
    ap.add_argument("--size", choices=["hd", "sd"], default="hd", help="image Panoramax téléchargée")
    ap.add_argument("--quality", type=int, default=90, help="qualité JPEG")
    ap.add_argument("--zip-mb", type=float, default=200, help="taille max d'un ZIP (Mo, 0 : un seul) ; comme WebRecord")
    ap.add_argument("--limit", type=int, help="nombre max d'images (essai)")
    ap.add_argument("--workers", type=int, default=6, help="téléchargements simultanés")
    ap.add_argument("--dry-run", action="store_true", help="compter seulement, sans télécharger d'image")
    a = ap.parse_args()

    if a.commune:
        label, polys = commune(a.commune, a.dep)
        xs = [p[0] for poly in polys for p in poly[0]]
        ys = [p[1] for poly in polys for p in poly[0]]
        bbox = (min(xs), min(ys), max(xs), max(ys))
    else:
        bbox = tuple(map(float, a.bbox.split(",")))
        label, polys = f"emprise {a.bbox}", None
    feats = search(bbox, a.since)
    inside = [f for f in feats if polys is None or in_polys(*f["geometry"]["coordinates"][:2], polys)]
    sel = select(feats, polys, a.min_dist, not a.no_360)[:a.limit]
    n360 = sum(is_360(f) for f in sel)
    lic = {}
    for f in sel:
        lic[f["properties"].get("license")] = lic.get(f["properties"].get("license"), 0) + 1
    years = {}
    for f in sel:
        years[f["properties"]["datetime"][:4]] = years.get(f["properties"]["datetime"][:4], 0) + 1
    print(f"{label} : {len(feats)} images dans l'emprise, {len(inside)} dans la zone, "
          f"{len(sel)} retenues (≥ {a.min_dist:g} m entre deux images"
          + (", sans 360°" if a.no_360 else f", dont {n360} panoramas 360° reprojetés") + ")", file=sys.stderr)
    print(f"  séquences : {len({f['collection'] for f in sel})} · années : {dict(sorted(years.items()))} · "
          f"licences : {lic}", file=sys.stderr)
    if a.dry_run or not sel:
        return 0

    rows = rows_of(sel)
    stamp = rows[0]["time"].strftime("%Y-%m-%d-%H-%M-%S")
    a.out.mkdir(parents=True, exist_ok=True)
    done, failed, written, cur, size = 0, 0, [], [], 0
    max_bytes = a.zip_mb * 1e6
    tag = (a.commune or "zone").replace(" ", "-")

    def flush():                                   # ZIP écrit dès qu'il est plein (nom définitif à la fin)
        tmp = a.out / f".panoramax_part{len(written) + 1}.zip.tmp"
        write_zip(tmp, cur)
        written.append((tmp, len(cur)))

    def job(i_r):
        i, r = i_r
        try:
            return i, r, *fetch_image(r["feature"], a.size, a.width, a.hfov, a.pitch, a.quality)
        except Exception as e:                                         # image absente, réseau…
            return i, r, e, 0, 0

    with ThreadPoolExecutor(a.workers) as ex:
        for i, r, data, w, h in ex.map(job, enumerate(rows, 1)):      # ex.map garde l'ordre chronologique
            done += 1
            if isinstance(data, Exception):
                failed += 1
                print(f"\n  échec {r['feature']['id']} : {data}", file=sys.stderr)
                continue
            name = f"IMG_{r['time'].strftime('%Y%m%d-%H%M%S')}_{i:05d}.jpg"
            n = len(data) + 1000
            if max_bytes and cur and size + n > max_bytes:
                flush()
                cur, size = [], 0
            cur.append((r, name, data, w, h))
            size += n
            print(f"\r  images {done}/{len(rows)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    if cur:
        flush()
    for k, (tmp, n_items) in enumerate(written, 1):
        part = f"_part{k:0{len(str(len(written)))}d}de{len(written)}" if len(written) > 1 else ""
        path = a.out / f"webrecord_{stamp}{part}_{n_items}img_panoramax_{tag}.zip"
        tmp.replace(path)
        print(f"→ {path} ({path.stat().st_size / 1e6:.0f} Mo)", file=sys.stderr)
    if failed:
        print(f"{failed} image(s) non téléchargée(s)", file=sys.stderr)
    print("Licence : citer les auteurs listés dans panoramax_credits.csv (CC BY-SA : partage à l'identique).",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
