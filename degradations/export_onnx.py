"""Exporte un modèle entraîné en ONNX et vérifie qu'il donne les mêmes détections que PyTorch.

    python export_onnx.py runs/rdd/yolo26s/weights/best.pt
    python export_onnx.py best.pt --check-images data/rdd_yolo/images/val --n 20
    python export_onnx.py runs/extend_model/yolo26s/weights/best.pt --check-images data/extend_yolo/images/val \
        --title "extend_model – 8 classes (YOLO26s)" --install extend_model

Produit, à côté du .pt :
  best.onnx       entrée « images » [1,3,H,W] float32 RGB 0–1, letterbox centré (gris 114)
  best.json       classes, taille d'entrée, format de sortie (pour l'inférence web ou Python)

La fonction `OnnxDetector` ci-dessous sert d'implémentation de référence de l'inférence.
"""
from __future__ import annotations

import argparse
import ast
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RECALAGE_MODELS = HERE.parent / "recalage" / "models"


class OnnxDetector:
    """Inférence ONNX Runtime, sans PyTorch ni Ultralytics."""

    def __init__(self, onnx_path: str | Path, providers: list[str] | None = None):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(str(onnx_path), providers=providers or ["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name = inp.name
        self.h, self.w = inp.shape[2], inp.shape[3]
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.names = ast.literal_eval(meta["names"]) if "names" in meta else {}  # dict écrit par Ultralytics

    def preprocess(self, img: Image.Image):
        img = img.convert("RGB")
        r = min(self.w / img.width, self.h / img.height)
        nw, nh = round(img.width * r), round(img.height * r)
        px, py = (self.w - nw) / 2, (self.h - nh) / 2
        left, top = round(px - 0.1), round(py - 0.1)
        # Interpolation bilinéaire sans anti-crénelage, comme cv2.INTER_LINEAR à l'entraînement :
        # le rééchantillonnage de PIL (qui lisse en réduction) décale certains scores de ±0,03.
        arr = np.asarray(img)
        if (nw, nh) != img.size:
            arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.h, self.w, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = arr
        x = canvas.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        return x, r, left, top

    def __call__(self, img: Image.Image, conf: float = 0.25, iou: float = 0.7):
        x, r, left, top = self.preprocess(img)
        out = self.sess.run(None, {self.input_name: x})[0][0]
        if out.shape[-1] == 6:  # export --e2e (YOLO26) : [N, x1 y1 x2 y2 score classe], déjà filtré
            det = out[out[:, 4] >= conf]
        else:  # export par défaut : [4+nc, N] → NMS
            out = out.T
            scores, cls = out[:, 4:].max(1), out[:, 4:].argmax(1)
            keep = scores >= conf
            b, scores, cls = out[keep, :4], scores[keep], cls[keep]
            xyxy = np.c_[b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2]
            det = _nms(np.c_[xyxy, scores, cls], iou)
        det = det.copy()
        det[:, [0, 2]] = ((det[:, [0, 2]] - left) / r).clip(0, img.width)
        det[:, [1, 3]] = ((det[:, [1, 3]] - top) / r).clip(0, img.height)
        return det  # [K, 6] en pixels de l'image d'origine


def _nms(det: np.ndarray, iou: float) -> np.ndarray:
    keep = []
    for c in np.unique(det[:, 5]):
        d = det[det[:, 5] == c]
        d = d[np.argsort(-d[:, 4])]
        while len(d):
            keep.append(d[0])
            xx1, yy1 = np.maximum(d[0, 0], d[1:, 0]), np.maximum(d[0, 1], d[1:, 1])
            xx2, yy2 = np.minimum(d[0, 2], d[1:, 2]), np.minimum(d[0, 3], d[1:, 3])
            inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
            area = lambda a: (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])  # noqa: E731
            d = d[1:][inter / (area(d[0]) + area(d[1:]) - inter + 1e-9) < iou]
    return np.array(keep).reshape(-1, 6)


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    xx1, yy1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    xx2, yy2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (xx2 - xx1).clip(0) * (yy2 - yy1).clip(0)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def _match(ref: np.ndarray, got: np.ndarray, thr: float) -> int:
    if not len(ref) or not len(got):
        return 0
    m = _iou(ref[:, :4], got[:, :4])
    return int(((m.max(1) > thr) & (got[m.argmax(1), 5] == ref[:, 5])).sum())


def check(pt: Path, onnx_path: Path, images: list[Path], imgsz: int, conf: float = 0.25) -> None:
    """Deux contrôles :
    1. `OnnxDetector` ≡ Ultralytics sur le même .onnx (pré/post-traitement corrects) : IoU > 0,95 ;
    2. ONNX ≈ PyTorch (.pt). Ultralytics redimensionne le .pt au plus juste (640×480 au lieu de
       640×640), d'où de légers écarts : IoU > 0,7, à titre indicatif."""
    from ultralytics import YOLO

    pt_model, ul_onnx, det = YOLO(str(pt)), YOLO(str(onnx_path), task="detect"), OnnxDetector(onnx_path)
    tot = Counter()

    def boxes(r):
        b = r.boxes
        return np.c_[b.xyxy.numpy(), b.conf.numpy(), b.cls.numpy()]

    for p in images:
        img = Image.open(p)
        got = det(img, conf=conf)
        ref_onnx = boxes(ul_onnx.predict(img, imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0])
        ref_pt = boxes(pt_model.predict(img, imgsz=imgsz, conf=conf, device="cpu", verbose=False)[0])
        tot["onnx"] += len(ref_onnx)
        tot["onnx_ok"] += _match(ref_onnx, got, 0.95)
        tot["pt"] += len(ref_pt)
        tot["pt_ok"] += _match(ref_pt, got, 0.7)
    print(f"Vérification sur {len(images)} images :")
    print(f"  inférence de référence ONNX : {tot['onnx_ok']}/{tot['onnx']} détections identiques")
    print(f"  ONNX vs PyTorch            : {tot['pt_ok']}/{tot['pt']} détections retrouvées")
    if tot["onnx_ok"] < tot["onnx"]:
        print("Attention : OnnxDetector diffère d'Ultralytics sur le même modèle ONNX.")


def export_onnx(pt: Path, imgsz: int = 640, opset: int | None = None,
                check_images: Path | None = None, n_check: int = 10, e2e: bool = False,
                title: str | None = None, install: str | None = None) -> Path:
    """Exporte `pt` en ONNX (+ .json). `title` : nom affiché dans l'application de recalage ;
    `install` : copie aussi le modèle dans recalage/models/<install>.onnx (+ .json)."""
    from ultralytics import YOLO

    model = YOLO(str(pt))
    kw = {"opset": opset} if opset else {}
    # Par défaut : tête principale (one2many), sortie brute [1, 4+nc, 8400] + NMS à l'inférence.
    # e2e=True : tête « NMS-free » de YOLO26, sortie [1, 300, 6] sans NMS. Sur RDD2022 (YOLO26s,
    # 74 époques) elle perd ~3 points de mAP50 (0,626 contre 0,652 à entrée 640×640 fixe).
    opts = {"nms": False} if e2e else {}
    onnx_path = Path(model.export(format="onnx", imgsz=imgsz, simplify=True, dynamic=False, device="cpu",
                                  **opts, **kw))
    if title:                       # la description d'Ultralytics cite le yaml d'entraînement : la remplacer
        import onnx
        m = onnx.load(str(onnx_path))
        for p in m.metadata_props:
            if p.key == "description":
                p.value = title
        onnx.save(m, str(onnx_path))
    det = OnnxDetector(onnx_path)
    out = det.sess.get_outputs()[0]
    info = {
        **({"title": title} if title else {}),
        "model": pt.name, "onnx": onnx_path.name, "imgsz": [det.h, det.w],
        "names": {int(k): v for k, v in model.names.items()},
        "input": {"name": det.input_name, "layout": "NCHW", "color": "RGB", "scale": "0-1",
                  "letterbox": "centré, remplissage 114"},
        "output": {"name": out.name, "shape": out.shape,
                   "format": "[N, x1 y1 x2 y2 score classe] sans NMS" if out.shape[-1] == 6
                   else "[1, 4+nc, N] cx cy w h puis un score par classe, NMS à faire (IoU 0,7)"},
    }
    json_path = onnx_path.with_suffix(".json")
    json_path.write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"ONNX : {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} Mo), sortie {out.shape}\nMétadonnées : {json_path}")

    check_images = check_images or HERE / "data" / "rdd_yolo" / "images" / "val"
    if check_images.is_dir():
        imgs = sorted(p for p in check_images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        check(pt, onnx_path, imgs[:: max(1, len(imgs) // n_check)][:n_check], imgsz)
    if install:
        dest = RECALAGE_MODELS / f"{install}.onnx"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(onnx_path, dest)
        dest.with_suffix(".json").write_text(json.dumps({**info, "onnx": dest.name}, indent=2, ensure_ascii=False))
        print(f"Installé pour le recalage : {dest}")
    return onnx_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", type=Path, help="best.pt issu de train.py")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, help="version d'opset ONNX (défaut Ultralytics)")
    ap.add_argument("--check-images", type=Path, help="dossier d'images pour comparer PyTorch et ONNX")
    ap.add_argument("--n", type=int, default=10, help="nombre d'images de vérification")
    ap.add_argument("--e2e", action="store_true",
                    help="tête NMS-free de YOLO26, sortie [1,300,6] (plus simple, un peu moins précise)")
    ap.add_argument("--title", help="nom affiché dans l'application de recalage (écrit dans le .json)")
    ap.add_argument("--install", metavar="NOM",
                    help="copier aussi le modèle dans recalage/models/NOM.onnx (+ .json)")
    a = ap.parse_args()
    export_onnx(a.weights, a.imgsz, a.opset, a.check_images, a.n, a.e2e, a.title, a.install)


if __name__ == "__main__":
    main()
