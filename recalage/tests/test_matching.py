"""Tests hors-ligne : réseau synthétique (carrefour en croix) et import ZIP."""
import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wrmatch import export  # noqa: E402
from wrmatch.io import load_bytes, load_path, merge  # noqa: E402
from wrmatch.matching import MatchParams, match_points  # noqa: E402
from wrmatch.osm import StreetNetwork, Way, load_osm_file  # noqa: E402
from wrmatch.pipeline import run_matching  # noqa: E402

LAT0, LON0 = 45.7772, 3.0819
M_LAT = 1 / 111_320
M_LON = 1 / (111_320 * 0.6977)  # cos(45.777°)


def p(east_m, north_m):
    return (LON0 + east_m * M_LON, LAT0 + north_m * M_LAT)


@pytest.fixture
def cross():
    """Rue A est-ouest, rue B nord-sud, croisement à l'origine ; allée sans nom à 8 m au nord de A."""
    return StreetNetwork([
        Way(1, [p(-300, 0), p(300, 0)], "residential", name="Rue A"),
        Way(2, [p(0, -300), p(0, 300)], "residential", name="Rue B"),
        Way(3, [p(50, 8), p(150, 8)], "service"),
    ])


def df_of(rows):
    return pd.DataFrame(rows, columns=["filename", "lat", "lon", "heading_deg", "speed_mps"])


def test_nearest_street(cross):
    df = df_of([
        ("a.jpg", *reversed(p(-100, 4)), 90, 10),
        ("b.jpg", *reversed(p(-5, 120)), 0, 10),
    ])
    out = match_points(df, cross, MatchParams())
    assert list(out["street"]) == ["Rue A", "Rue B"]
    assert out.loc[0, "snap_dist_m"] == pytest.approx(4, abs=0.2)
    # Le point recalé est bien sur la rue A (latitude du tronçon).
    assert out.loc[0, "snap_lat"] == pytest.approx(LAT0, abs=1e-6)


def test_heading_breaks_tie_at_intersection(cross):
    # 3 m à l'est et 4 m au nord du carrefour : B est la plus proche (3 m contre 4 m) mais on roule vers l'est.
    row = ("x.jpg", *reversed(p(3, 4)), 90, 12)
    assert match_points(df_of([row]), cross, MatchParams(heading_weight_m=0)).loc[0, "street"] == "Rue B"
    assert match_points(df_of([row]), cross, MatchParams(heading_weight_m=10)).loc[0, "street"] == "Rue A"


def test_unnamed_penalty(cross):
    # 13 m de la rue A, 5 m de l'allée sans nom → l'allée gagne sans pénalité.
    row = ("s.jpg", *reversed(p(100, 13)), 90, 5)
    assert match_points(df_of([row]), cross, MatchParams(unnamed_penalty_m=0)).loc[0, "highway"] == "service"
    assert match_points(df_of([row]), cross, MatchParams(unnamed_penalty_m=10)).loc[0, "street"] == "Rue A"


def test_too_far_and_class_filter(cross):
    row = ("far.jpg", *reversed(p(-200, 60)), 90, 10)
    out = match_points(df_of([row]), cross, MatchParams(max_distance_m=30))
    assert out.loc[0, "match_status"] == "aucune rue" and pd.isna(out.loc[0, "street"])
    row2 = ("a.jpg", *reversed(p(-100, 4)), 90, 10)
    out2 = match_points(df_of([row2]), cross, MatchParams(highway_classes=["primary"]))
    assert pd.isna(out2.loc[0, "street"])


def test_ambiguous_flag(cross):
    # Exactement sur la diagonale du carrefour, sans cap : A et B à égalité.
    row = ("amb.jpg", *reversed(p(3, 3)), float("nan"), float("nan"))
    out = match_points(df_of([row]), cross, MatchParams())
    assert out.loc[0, "match_status"] == "ambigu"
    assert {out.loc[0, "street"], out.loc[0, "alt_street"]} == {"Rue A", "Rue B"}


def webrecord_zip(rows, start=0):
    """ZIP au format d'export WebRecord, images JPEG minuscules."""
    from PIL import Image
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        lines = ["filename,time_iso,lat,lon,alt,accuracy_m,speed_mps,heading_deg,fix_age_ms,extrapolated,odometer_m,"
                 "n_persons,n_vehicles,n_boxes,n_ignored,infer_ms,width,height,anonymized"]
        for i, (fn, lat, lon, hd, sp) in enumerate(rows, start):
            lines.append(f"{fn},2026-12-04T10:00:{i:02d}.000Z,{lat},{lon},400,5,{sp},{hd},0,false,{i*20},0,0,0,0,10,16,9,true")
            im = io.BytesIO()
            Image.new("RGB", (16, 9), (i * 40 % 255, 90, 160)).save(im, "JPEG")
            z.writestr(f"images/{fn}", im.getvalue())
        z.writestr("captures.csv", "\n".join(lines) + "\n")
    return buf.getvalue()


def test_zip_roundtrip_and_exports(cross):
    rows = [(f"IMG_{i:05d}.jpg", *reversed(p(-200 + 20 * i, 3)), 90, 13.9) for i in range(10)]
    ds = load_bytes(webrecord_zip(rows), "export.zip")
    assert len(ds) == 10 and ds.has_images and ds.image_bytes("IMG_00003.jpg")[:2] == b"\xff\xd8"
    res = run_matching(ds, MatchParams(), network=cross)
    assert (res.table["street"] == "Rue A").all()
    assert res.by_street().iloc[0].tolist()[:2] == ["Rue A", 10]
    assert export.to_csv(res).startswith(b"\xef\xbb\xbffilename,street")  # BOM pour Excel
    assert export.to_excel(res)[:2] == b"PK"
    assert b'"FeatureCollection"' in export.to_geojson(res)


def test_merge_split_export(cross, tmp_path):
    """Export découpé en parties : réunies dans l'ordre chronologique, sans doublon."""
    rows = [(f"IMG_{i:05d}.jpg", *reversed(p(-200 + 20 * i, 3)), 90, 13.9) for i in range(10)]
    part1, part2 = webrecord_zip(rows[:6]), webrecord_zip(rows[5:], start=5)   # IMG_00005 dans les deux
    ds = merge([load_bytes(part2, "w_part2de2.zip"), load_bytes(part1, "w_part1de2.zip")])
    assert ds.df["filename"].tolist() == [r[0] for r in rows]
    assert ds.image_bytes("IMG_00001.jpg")[:2] == b"\xff\xd8" and ds.image_bytes("IMG_00009.jpg")[:2] == b"\xff\xd8"
    assert (run_matching(ds, MatchParams(), network=cross).table["street"] == "Rue A").all()
    # Parties décompressées dans un même dossier : tous les captures.csv sont lus.
    for k, data in enumerate((part1, part2), 1):
        zipfile.ZipFile(io.BytesIO(data)).extractall(tmp_path / f"part{k}")
    d = load_path(tmp_path)
    assert len(d) == 10 and d.image_bytes("IMG_00009.jpg")[:2] == b"\xff\xd8"


def test_osm_file():
    xml = f"""<?xml version='1.0'?><osm version='0.6'>
      <node id='1' lat='{LAT0}' lon='{LON0}'/><node id='2' lat='{LAT0}' lon='{LON0 + 0.003}'/>
      <node id='3' lat='{LAT0 + 0.001}' lon='{LON0}'/>
      <way id='10'><nd ref='1'/><nd ref='2'/><tag k='highway' v='primary'/><tag k='name' v='Avenue X'/></way>
      <way id='11'><nd ref='1'/><nd ref='3'/><tag k='building' v='yes'/></way>
    </osm>""".encode()
    net = load_osm_file(xml)
    assert len(net) == 1 and net.ways[0].label == "Avenue X"
