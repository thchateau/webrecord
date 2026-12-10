"""Tests hors-ligne des dégradations : agrégation par image et par rue, NMS, dessin, et modèle réel s'il est présent."""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wrmatch import export  # noqa: E402
from wrmatch.damage import DEFAULT_MODEL, DETECTION_COLUMNS, DamageDetector, _nms, draw_boxes  # noqa: E402
from wrmatch.matching import MatchParams  # noqa: E402
from wrmatch.osm import StreetNetwork  # noqa: E402
from wrmatch.osm import Way  # noqa: E402
from wrmatch.pipeline import MatchResult  # noqa: E402
from wrmatch.segments import condition_of  # noqa: E402


@pytest.fixture
def result():
    table = pd.DataFrame({
        "filename": ["a.jpg", "b.jpg", "c.jpg", "d.jpg"],
        "street": ["Rue A", "Rue A", "Rue B", None],
        "match_status": ["ok", "ok", "ok", "aucune rue"],
        "snap_dist_m": [2.0, 3.0, 4.0, None],
    })
    return MatchResult(table, StreetNetwork([]), MatchParams())


@pytest.fixture
def boxes():
    rows = [
        ("a.jpg", "D00", "fissure longitudinale", 0.80, 0, 0, 10, 10, 100, 100),
        ("a.jpg", "D00", "fissure longitudinale", 0.30, 20, 20, 30, 30, 100, 100),
        ("a.jpg", "D40", "nid de poule", 0.15, 40, 40, 50, 50, 100, 100),   # sous le seuil 0,25
        ("c.jpg", "D40", "nid de poule", 0.90, 5, 5, 15, 15, 100, 100),
        ("d.jpg", "D20", "faiencage", 0.50, 5, 5, 15, 15, 100, 100),
    ]
    return pd.DataFrame(rows, columns=DETECTION_COLUMNS)


def test_with_damage_counts_per_image(result, boxes):
    r = result.with_damage(boxes, conf=0.25)
    t = r.table.set_index("filename")
    assert t.loc["a.jpg", "fissure_longitudinale"] == 2
    assert t.loc["a.jpg", "nid_de_poule"] == 0          # filtré par le seuil
    assert t.loc["a.jpg", "degradations"] == "2 fissures longitudinales"
    assert t.loc["b.jpg", "n_degradations"] == 0 and t.loc["b.jpg", "degradations"] == ""
    assert len(r.detections) == 4 and r.detections["street"].tolist()[:2] == ["Rue A", "Rue A"]
    # Un seuil plus bas fait réapparaître le nid de poule, sans relancer le modèle.
    assert result.with_damage(boxes, conf=0.1).table.set_index("filename").loc["a.jpg", "nid_de_poule"] == 1


def test_by_street_damage_summary(result, boxes):
    bs = result.with_damage(boxes, conf=0.25).by_street().set_index("street")
    assert bs.loc["Rue A", "n_images"] == 2 and bs.loc["Rue A", "n_images_degradees"] == 1
    assert bs.loc["Rue A", "part_degradee_pct"] == 50
    assert bs.loc["Rue B", "nid_de_poule"] == 1 and bs.loc["Rue B", "degradations"] == "1 nid de poule"
    assert "d.jpg" not in bs["first_image"].tolist()   # image sans rue : hors synthèse par rue


def test_exports_include_damage(result, boxes):
    r = result.with_damage(boxes, conf=0.25)
    xl = pd.read_excel(io.BytesIO(export.to_excel(r)), sheet_name=None)
    assert set(xl) == {"images", "par rue", "degradations"}   # pas de segments demandés
    assert len(pd.read_csv(io.BytesIO(export.detections_to_csv(r)))) == 4
    assert "nid_de_poule" in pd.read_csv(io.BytesIO(export.to_csv(r))).columns


def test_annotated_images_zip(result, boxes):
    import zipfile

    from wrmatch.io import Dataset

    def jpeg(name):
        buf = io.BytesIO()
        Image.new("RGB", (100, 100), (90, 90, 90)).save(buf, "JPEG")
        return buf.getvalue()

    imgs = {f: jpeg(f) for f in ["a.jpg", "b.jpg", "c.jpg"]}   # d.jpg absente des données
    ds = Dataset(result.table[["filename"]], "test", imgs.get)
    r = result.with_damage(boxes, conf=0.25)
    with zipfile.ZipFile(io.BytesIO(export.annotated_images_zip(r, ds))) as zf:
        assert sorted(zf.namelist()) == ["a.jpg", "c.jpg", "degradations.csv"]
        assert zf.read("a.jpg") != imgs["a.jpg"]                    # boîtes dessinées
        assert Image.open(io.BytesIO(zf.read("c.jpg"))).size == (100, 100)
    with zipfile.ZipFile(io.BytesIO(export.annotated_images_zip(r, ds, only_damaged=False))) as zf:
        assert sorted(zf.namelist()) == ["a.jpg", "b.jpg", "c.jpg", "degradations.csv"]
        assert zf.read("b.jpg") == imgs["b.jpg"]                    # sans dégradation : telle quelle


def test_nms_per_class():
    det = np.array([
        [0, 0, 10, 10, 0.9, 0], [0.5, 0.5, 10.5, 10.5, 0.8, 0],   # doublon (IoU 0,82) de la même classe : supprimé
        [1, 1, 11, 11, 0.7, 1],                           # autre classe au même endroit : gardé
        [50, 50, 60, 60, 0.6, 0],
    ], dtype=np.float32)
    out = _nms(det, 0.7)
    assert sorted(round(float(s), 2) for s in out[:, 4]) == [0.6, 0.7, 0.9]


def test_draw_boxes_keeps_size(boxes):
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), (90, 90, 90)).save(buf, "JPEG")
    img = draw_boxes(buf.getvalue(), boxes[boxes["filename"] == "a.jpg"])
    assert img.size == (100, 100)


@pytest.mark.skipif(not DEFAULT_MODEL.exists(), reason="modèle ONNX absent")
def test_real_model_runs_on_landscape_image():
    det = DamageDetector()
    img = Image.new("RGB", (1920, 1080), (80, 80, 80))
    out, size = det.detect(img, conf=0.25)
    assert size == (1920, 1080) and out.shape[1] == 6
    if len(out):
        assert (out[:, [0, 2]] <= 1920).all() and (out[:, [1, 3]] <= 1080).all()


M_LAT, M_LON = 1 / 111_320, 1 / (111_320 * 0.6977)


def _p(east_m, north_m=0.0):
    return (3.0819 + east_m * M_LON, 45.7772 + north_m * M_LAT)


@pytest.fixture
def street_result():
    """Rue A de 450 m en deux tronçons OSM, rue B de 300 m ; 20 images tous les 20 m sur A."""
    from wrmatch.matching import match_points
    net = StreetNetwork([Way(1, [_p(-300), _p(0)], "residential", name="Rue A"),
                         Way(4, [_p(0), _p(150)], "residential", name="Rue A"),
                         Way(2, [_p(0, -150), _p(0, 150)], "residential", name="Rue B")])
    pts = [_p(-290 + 20 * i, 3) for i in range(20)]
    df = pd.DataFrame({"filename": [f"a{i:02d}.jpg" for i in range(20)], "lat": [q[1] for q in pts],
                       "lon": [q[0] for q in pts], "heading_deg": 90.0, "speed_mps": 10.0, "time": pd.NaT})
    return MatchResult(match_points(df, net, MatchParams()), net, MatchParams())


def test_segments_cut_and_assign(street_result):
    r = street_result.with_segments(100)
    segs = r.by_segment()
    # Les deux tronçons de la rue A sont raccordés (450 m) puis coupés en 5 × 90 m ; rue B non parcourue.
    assert len(segs) == 5 and set(segs["street"]) == {"Rue A"}
    assert segs["length_m"].round(0).eq(90).all()
    assert segs["n_images"].sum() == 20 and segs["n_images"].min() > 0
    first = r.table.set_index("filename")
    assert first.loc["a00.jpg", "segment"].startswith("Rue A 0–90")
    assert first.loc["a19.jpg", "segment_id"] == segs["segment_id"].max()


def test_segment_score_weights(street_result):
    boxes = pd.DataFrame([
        ("a00.jpg", "D40", "nid de poule", 0.9, 0, 0, 1, 1, 10, 10),
        ("a01.jpg", "D00", "fissure longitudinale", 0.9, 0, 0, 1, 1, 10, 10),
    ], columns=DETECTION_COLUMNS)
    r = street_result.with_damage(boxes).with_segments(100)
    seg = r.by_segment().iloc[0]                    # le plus dégradé en premier
    assert seg["n_images"] == 4                      # a00…a03 dans le premier segment
    assert seg["indice"] == pytest.approx((3 * 1 + 1 * 1) / 4)
    assert seg["score"] == 50 and seg["etat"] == "moyen"
    assert r.by_segment()["score"].iloc[1:].eq(100).all()
    # Poids du nid de poule à 0 : seul compte la fissure.
    r0 = street_result.with_damage(boxes).with_segments(100, weights={"D40": 0})
    assert r0.by_segment().iloc[0]["indice"] == pytest.approx(0.25)
    # Rue : 4 de poids / 20 images.
    assert r.by_street().set_index("street").loc["Rue A", "indice"] == pytest.approx(0.2)
    assert condition_of(None).label == "non couvert" and condition_of(24).label == "tres degrade"


def test_segment_exports(street_result):
    r = street_result.with_damage(pd.DataFrame(columns=DETECTION_COLUMNS)).with_segments(100)
    xl = pd.read_excel(io.BytesIO(export.to_excel(r)), sheet_name=None)
    assert "par segment" in xl and len(xl["par segment"]) == 5
    gj = __import__("json").loads(export.segments_to_geojson(r))
    assert len(gj["features"]) == 5 and gj["features"][0]["geometry"]["type"] == "LineString"
    assert len(pd.read_csv(io.BytesIO(export.segments_to_csv(r)))) == 5


def test_segment_reliability(street_result):
    boxes = pd.DataFrame([("a19.jpg", "D40", "nid de poule", 0.9, 0, 0, 1, 1, 10, 10)], columns=DETECTION_COLUMNS)
    r = street_result.with_damage(boxes).with_segments(100)      # dernier segment : a18, a19 → 2 images
    segs = r.by_segment()
    last = segs.set_index("segment")["fiable"]
    assert segs["fiable"].sum() == 4 and not segs.iloc[-1]["fiable"]
    # Le segment peu fiable (score 40 sur 2 images) est classé après les fiables, malgré son mauvais score.
    assert segs.iloc[-1]["score"] == 40 and segs.iloc[:-1]["fiable"].all()
    assert r.with_segments(100, min_images=1).by_segment()["fiable"].all()
    assert r.with_segments(100, min_images=1).by_segment().iloc[0]["score"] == 40
    assert len(last) == 5


def test_other_model_classes(street_result):
    """Modèle aux classes extend_model : colonnes, résumé et poids suivent les classes du modèle."""
    from wrmatch.damage import KNOWN_CLASSES
    codes = ["fissure", "reparation", "faiencage", "arrachement", "pontage", "glacage_ressuage",
             "degradation_rive", "nid_de_poule"]
    classes = [KNOWN_CLASSES[c] for c in codes]
    boxes = pd.DataFrame([
        ("a00.jpg", "nid_de_poule", "nid de poule", 0.9, 0, 0, 1, 1, 10, 10),
        ("a01.jpg", "reparation", "reparation", 0.9, 0, 0, 1, 1, 10, 10),
        ("a01.jpg", "reparation", "reparation", 0.8, 0, 0, 1, 1, 10, 10),
    ], columns=DETECTION_COLUMNS)
    r = street_result.with_damage(boxes, classes=classes).with_segments(100)
    assert r.damage_columns == codes and "fissure_longitudinale" not in r.table.columns
    row = r.table.set_index("filename").loc["a01.jpg"]
    assert row["reparation"] == 2 and row["degradations"] == "2 reparations"
    seg = r.by_segment().iloc[0]
    assert seg["indice"] == pytest.approx((3 + 2 * 0.5) / 4)       # nid de poule 3, réparation 0,5
    assert r.with_segments(100, weights={"reparation": 0}).by_segment().iloc[0]["indice"] == pytest.approx(0.75)
    # Changer de modèle remplace les colonnes de l'ancien.
    r2 = r.with_damage(boxes.iloc[:0], classes=[KNOWN_CLASSES[c] for c in ("D00", "D10", "D20", "D40")])
    assert "reparation" not in r2.table.columns and "fissure_longitudinale" in r2.table.columns


def test_list_and_resolve_models(tmp_path):
    from wrmatch.damage import class_of, list_models, model_info, resolve_model
    models = list_models()
    if DEFAULT_MODEL.exists():
        assert models[0].path == DEFAULT_MODEL and models[0].codes == ["D00", "D10", "D20", "D40"]
        assert resolve_model(None) == DEFAULT_MODEL == resolve_model(DEFAULT_MODEL.stem)
    with pytest.raises(FileNotFoundError):
        resolve_model("inexistant")
    # Le titre et les classes viennent du .json voisin.
    (tmp_path / "m.onnx").write_bytes(b"")
    (tmp_path / "m.json").write_text('{"title": "Essai", "names": {"0": "fissure", "1": "Truc bizarre"}}')
    m = model_info(tmp_path / "m.onnx")
    assert m.title == "Essai" and m.codes == ["fissure", "Truc bizarre"]
    unknown = class_of("Truc bizarre")
    assert unknown.column == "truc_bizarre" and unknown.weight == 1.0 and len(unknown.color) == 3


def test_segmentation_zones_and_masks():
    from wrmatch.damage import SegmentationDetector, draw_masks

    det = SegmentationDetector.__new__(SegmentationDetector)      # sans modèle ONNX
    det.codes, det.threshold, det.min_area, det.link = {0: "fissure_longitudinale", 1: "nid_de_poule"}, 0.5, 4, 1
    probs = np.zeros((2, 20, 40), np.float32)
    probs[0, 2:12, 5] = 0.9            # fissure coupée en deux morceaux proches : une seule zone
    probs[0, 13:18, 5] = 0.9
    probs[1, 10:14, 30:34] = 0.7       # nid de poule
    probs[1, 0, 0] = 0.9               # point isolé, trop petit
    z = det.zones(probs, (400, 200))   # image 10 × plus grande que la sortie
    assert sorted(z[:, 5].tolist()) == [0, 1]
    crack = z[z[:, 5] == 0][0]
    assert crack[:4].tolist() == [50, 20, 60, 180] and crack[6] == 15 * 100
    assert abs(z[z[:, 5] == 1][0, 4] - 0.7) < 1e-6
    bm = det.bitmask(probs)
    assert bm.dtype == np.uint16 and bm[3, 5] == 1 and bm[11, 31] == 2
    img = Image.new("RGB", (400, 200), (90, 90, 90))
    out = np.asarray(draw_masks(img, bm, list(det.codes.values())))
    assert out.shape == (200, 400, 3) and (out[115, 315] != 90).any() and (out[5, 200] == 90).all()
