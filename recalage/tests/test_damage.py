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
from wrmatch.pipeline import MatchResult  # noqa: E402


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
        ("d.jpg", "D20", "faïençage", 0.50, 5, 5, 15, 15, 100, 100),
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
    assert set(xl) == {"images", "par rue", "dégradations"}
    assert len(pd.read_csv(io.BytesIO(export.detections_to_csv(r)))) == 4
    assert "nid_de_poule" in pd.read_csv(io.BytesIO(export.to_csv(r))).columns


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
