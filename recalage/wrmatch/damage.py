"""Détection des dégradations de chaussée sur les images (modèle ONNX issu de degradations/).

Le modèle est un YOLO26 entraîné sur RDD2022, exporté par degradations/export_onnx.py :
entrée [1,3,640,640] RGB 0–1 (letterbox centré, gris 114), sortie brute [1, 4+nc, 8400]
(NMS ici) ou, avec --e2e, [1, 300, 6] déjà filtrée. Les deux sont gérées.
"""
from __future__ import annotations

import ast
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

try:  # même interpolation qu'à l'entraînement ; PIL en secours
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from .io import Dataset

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "road_damage_yolo26s.onnx"


@dataclass(frozen=True)
class DamageClass:
    code: str
    label: str      # libellé lisible, sans accents (polices et Excel/CSV sans souci d'encodage)
    plural: str
    column: str     # nom de colonne dans les tableaux
    color: tuple[int, int, int]


CLASSES = {
    "D00": DamageClass("D00", "fissure longitudinale", "fissures longitudinales", "fissure_longitudinale", (37, 99, 235)),
    "D10": DamageClass("D10", "fissure transversale", "fissures transversales", "fissure_transversale", (234, 88, 12)),
    "D20": DamageClass("D20", "faiencage", "faiencages", "faiencage", (147, 51, 234)),
    "D40": DamageClass("D40", "nid de poule", "nids de poule", "nid_de_poule", (220, 38, 38)),
}
DAMAGE_COLUMNS = [c.column for c in CLASSES.values()]
DETECTION_COLUMNS = ["filename", "code", "label", "score", "x1", "y1", "x2", "y2", "img_w", "img_h"]


class DamageDetector:
    """Inférence ONNX Runtime, sans PyTorch."""

    def __init__(self, onnx_path: str | Path = DEFAULT_MODEL, providers: list[str] | None = None):
        import onnxruntime as ort

        self.path = Path(onnx_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Modèle de dégradations introuvable : {self.path}")
        self.sess = ort.InferenceSession(str(self.path), providers=providers or ["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.h, self.w = int(inp.shape[2]), int(inp.shape[3])
        meta = self.sess.get_modelmeta().custom_metadata_map
        names = ast.literal_eval(meta["names"]) if "names" in meta else {}
        self.codes = {int(k): v for k, v in names.items()} or dict(enumerate(CLASSES))

    def _preprocess(self, img: Image.Image):
        r = min(self.w / img.width, self.h / img.height)
        nw, nh = round(img.width * r), round(img.height * r)
        left, top = round((self.w - nw) / 2 - 0.1), round((self.h - nh) / 2 - 0.1)
        arr = np.asarray(img)
        if (nw, nh) != img.size:
            arr = (cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_LINEAR) if cv2 is not None
                   else np.asarray(img.resize((nw, nh), Image.BILINEAR)))
        canvas = np.full((self.h, self.w, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = arr
        return canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0, r, left, top

    def detect(self, image: bytes | Image.Image, conf: float = 0.25, iou: float = 0.7
               ) -> tuple[np.ndarray, tuple[int, int]]:
        """Retourne ([K, 6] : x1 y1 x2 y2 score classe en pixels de l'image, (largeur, hauteur))."""
        img = Image.open(io.BytesIO(image)) if isinstance(image, (bytes, bytearray)) else image
        img = ImageOps.exif_transpose(img).convert("RGB")
        x, r, left, top = self._preprocess(img)
        out = self.sess.run(None, {self.input_name: x})[0][0]
        if out.shape[-1] == 6:  # export --e2e : déjà filtré
            det = out[out[:, 4] >= conf].copy()
        else:  # [4+nc, N] : cx cy w h + scores
            out = out.T
            scores, cls = out[:, 4:].max(1), out[:, 4:].argmax(1)
            keep = scores >= conf
            b = out[keep, :4]
            xyxy = np.c_[b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2]
            det = _nms(np.c_[xyxy, scores[keep], cls[keep]], iou)
        det[:, [0, 2]] = ((det[:, [0, 2]] - left) / r).clip(0, img.width)
        det[:, [1, 3]] = ((det[:, [1, 3]] - top) / r).clip(0, img.height)
        return det, img.size


def _nms(det: np.ndarray, iou: float) -> np.ndarray:
    """NMS par classe (comme Ultralytics)."""
    keep = []
    for c in np.unique(det[:, 5]):
        d = det[det[:, 5] == c]
        d = d[np.argsort(-d[:, 4])]
        while len(d):
            keep.append(d[0])
            rest = d[1:]
            xx1, yy1 = np.maximum(d[0, 0], rest[:, 0]), np.maximum(d[0, 1], rest[:, 1])
            xx2, yy2 = np.minimum(d[0, 2], rest[:, 2]), np.minimum(d[0, 3], rest[:, 3])
            inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
            a0 = (d[0, 2] - d[0, 0]) * (d[0, 3] - d[0, 1])
            ar = (rest[:, 2] - rest[:, 0]) * (rest[:, 3] - rest[:, 1])
            d = rest[inter / (a0 + ar - inter + 1e-9) < iou]
    return np.array(keep, dtype=np.float32).reshape(-1, 6)


def detect_dataset(
    dataset: Dataset,
    detector: DamageDetector | None = None,
    conf: float = 0.1,
    progress: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Détecte les dégradations sur toutes les images. Une ligne par boîte.

    Le seuil `conf` est volontairement bas : on filtre ensuite à l'affichage
    (MatchResult.with_damage) sans relancer le modèle.
    """
    if not dataset.has_images:
        raise ValueError("Ces données ne contiennent pas les images (charger le ZIP WebRecord).")
    detector = detector or DamageDetector()
    rows = []
    files = dataset.df["filename"].tolist()
    for i, fn in enumerate(files, 1):
        data = dataset.image_bytes(fn)
        if data:
            det, (w, h) = detector.detect(data, conf=conf)
            for x1, y1, x2, y2, s, c in det:
                code = detector.codes.get(int(c), str(int(c)))
                label = CLASSES[code].label if code in CLASSES else code
                rows.append((fn, code, label, round(float(s), 3),
                             *(round(float(v), 1) for v in (x1, y1, x2, y2)), w, h))
        if progress:
            progress(i, len(files))
    return pd.DataFrame(rows, columns=DETECTION_COLUMNS)


def draw_boxes(image: bytes | Image.Image, boxes: pd.DataFrame, width: int | None = None) -> Image.Image:
    """Dessine les boîtes (une couleur par classe, libellé et score) sur l'image."""
    from PIL import ImageDraw, ImageFont

    img = Image.open(io.BytesIO(image)) if isinstance(image, (bytes, bytearray)) else image
    img = ImageOps.exif_transpose(img).convert("RGB")
    lw = width or max(2, round(max(img.size) / 400))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=max(12, round(max(img.size) / 55)))
    except TypeError:  # Pillow ancien
        font = ImageFont.load_default()
    for b in boxes.sort_values("score").itertuples():
        color = CLASSES[b.code].color if b.code in CLASSES else (255, 255, 0)
        d.rectangle([b.x1, b.y1, b.x2, b.y2], outline=color, width=lw)
        text = f"{b.label} {b.score:.2f}"
        tb = d.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = b.y1 - th - 2 * lw if b.y1 - th - 2 * lw >= 0 else b.y1
        d.rectangle([b.x1, ty, b.x1 + tw + 2 * lw, ty + th + 2 * lw], fill=color)
        d.text((b.x1 + lw, ty + lw - tb[1]), text, fill="white", font=font)
    return img
