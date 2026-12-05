"""Génère un faux export WebRecord le long de rues OSM réelles, avec vérité terrain.

    python tools/make_demo.py --lat 45.7772 --lon 3.0819 -o demo.zip

Les points sont espacés de 20 m sur les N plus longues rues nommées de la zone,
avec un bruit GPS gaussien. La colonne `true_street` du CSV permet de mesurer
le taux de bon recalage.
"""
from __future__ import annotations

import argparse
import io
import math
import random
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw  # noqa: E402
from pyproj import Transformer  # noqa: E402
from shapely.geometry import LineString  # noqa: E402

from wrmatch.matching import utm_epsg  # noqa: E402
from wrmatch.osm import fetch_network  # noqa: E402
from wrmatch.pipeline import DEFAULT_CACHE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, default=45.7772)
    ap.add_argument("--lon", type=float, default=3.0819)
    ap.add_argument("--streets", type=int, default=8)
    ap.add_argument("--noise", type=float, default=5.0, help="écart-type du bruit GPS (m)")
    ap.add_argument("--step", type=float, default=20.0)
    ap.add_argument("-o", "--output", default="demo.zip")
    ap.add_argument("--photos", help="dossier de vraies photos de route à utiliser à la place des vignettes "
                                     "(ex. images de validation RDD2022), pour tester la détection de dégradations")
    a = ap.parse_args()
    rnd = random.Random(0)

    net = fetch_network([a.lat], [a.lon], margin_m=500, cache_dir=DEFAULT_CACHE)
    epsg = utm_epsg(a.lat, a.lon)
    fwd = Transformer.from_crs(4326, epsg, always_xy=True)
    inv = Transformer.from_crs(epsg, 4326, always_xy=True)

    named = {}
    for w in net.ways:
        if w.name and w.highway in ("primary", "secondary", "tertiary", "residential", "unclassified"):
            xs, ys = fwd.transform(*zip(*w.coords))
            named.setdefault(w.name, []).append(LineString(list(zip(xs, ys))))
    # Plus longue polyligne par rue, puis les N rues les plus longues
    best = sorted(((max(ls, key=lambda l: l.length), n) for n, ls in named.items()),
                  key=lambda t: -t[0].length)[: a.streets]

    photos = sorted(Path(a.photos).glob("*.jpg")) if a.photos else []
    if photos:
        rnd_ph = random.Random(1)
        rnd_ph.shuffle(photos)
    rows, images = [], []
    t0 = 1_764_842_400_000  # horodatage fictif
    i = 0
    for line, name in best:
        d = 0.0
        while d <= line.length:
            p = line.interpolate(d)
            q = line.interpolate(min(line.length, d + 2))
            o = line.interpolate(max(0, d - 2))
            heading = math.degrees(math.atan2(q.x - o.x, q.y - o.y)) % 360
            x = p.x + rnd.gauss(0, a.noise)
            y = p.y + rnd.gauss(0, a.noise)
            lon, lat = inv.transform(x, y)
            heading_noisy = (heading + rnd.gauss(0, 8)) % 360
            fn = f"IMG_DEMO_{i:05d}.jpg"
            if photos:
                ph = photos[i % len(photos)]
                data = ph.read_bytes()
                with Image.open(ph) as im:
                    w, h = im.size
            else:
                data, (w, h) = _thumb(fn, name), (320, 180)
            rows.append(f"{fn},{_iso(t0 + i * 1500)},{lat:.7f},{lon:.7f},400,{a.noise:.1f},13.9,{heading_noisy:.1f},"
                        f"0,false,{i * a.step:.1f},0,0,0,0,10,{w},{h},true,{name}")
            images.append((fn, data))
            d += a.step
            i += 1

    header = ("filename,time_iso,lat,lon,alt,accuracy_m,speed_mps,heading_deg,fix_age_ms,extrapolated,odometer_m,"
              "n_persons,n_vehicles,n_boxes,n_ignored,infer_ms,width,height,anonymized,true_street")
    with zipfile.ZipFile(a.output, "w") as z:
        z.writestr("captures.csv", header + "\n" + "\n".join(rows) + "\n")
        for fn, data in images:
            z.writestr(f"images/{fn}", data)
    print(f"{len(rows)} images sur {len(best)} rues → {a.output}")


def _iso(ms):
    from datetime import datetime, timezone
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _thumb(fn, name):
    im = Image.new("RGB", (320, 180), (70, 90, 110))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 110, 320, 180], fill=(80, 80, 85))
    d.text((10, 10), fn, fill="white")
    d.text((10, 30), f"(vérité : {name})", fill=(220, 220, 220))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=80)
    return b.getvalue()


if __name__ == "__main__":
    main()
