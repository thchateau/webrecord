"""Exporte un modèle de segmentation (train_semseg.py) en ONNX pour l'application de recalage.

    python export_semseg_onnx.py runs/semseg/segformer_b5.pt --check-images data/semseg/images/val \
        --title "extend_model – segmentation SegFormer-B5" --install extend_model_seg

Le graphe ONNX contient la normalisation et la sigmoïde :
  entrée  « image »  [1, 3, H, W] float32, RGB 0–255, H et W multiples de 32 (dynamiques)
  sortie  « probs »  [1, nc, H/4, W/4] float32, probabilité de chaque classe (sorties indépendantes)
Largeur conseillée : celle de l'entraînement (--width de train_semseg.py, 1536 px), écrite dans le .json.

Produit, à côté du .pt : <nom>.onnx et <nom>.json (tâche, classes, largeur, seuil, scores de validation).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
RECALAGE_MODELS = HERE.parent / "recalage" / "models"


class Wrapped(torch.nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, image):
        return torch.sigmoid(self.model(pixel_values=(image - self.mean) / self.std).logits)


def load(pt: Path, config_dir: Path):
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    ck = torch.load(pt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = SegformerForSemanticSegmentation(SegformerConfig.from_pretrained(config_dir, num_labels=len(cfg["names"])))
    model.load_state_dict(ck["model"])
    return Wrapped(model.eval(), cfg["mean"], cfg["std"]).eval(), ck


def prepare(path: Path, width: int) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    h = max(32, round(img.height * width / img.width / 32) * 32)
    return np.asarray(img.resize((width, h), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", type=Path, help="best.pt de train_semseg.py")
    ap.add_argument("--config-dir", type=Path, default=HERE / "pretrained" / "segformer-b5-cityscapes",
                    help="dossier de config Hugging Face de l'architecture (celui de --pretrained à l'entraînement)")
    ap.add_argument("--width", type=int, help="largeur d'inférence (défaut : celle de l'entraînement)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--check-images", type=Path, help="dossier d'images pour comparer PyTorch et ONNX")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--val", type=Path, help="val_best.json de l'entraînement (scores de la validation complète), "
                    "écrit dans le .json à la place des scores de la validation de l'époque")
    ap.add_argument("--title")
    ap.add_argument("--install", metavar="NOM", help="copier aussi dans recalage/models/NOM.onnx (+ .json)")
    a = ap.parse_args()

    model, ck = load(a.weights, a.config_dir)
    cfg = ck["config"]
    width = a.width or int(cfg.get("width", 1536))
    out = a.weights.with_suffix(".onnx")
    dummy = torch.zeros(1, 3, round(width * 9 / 16 / 32) * 32, width)
    torch.onnx.export(model, (dummy,), str(out), input_names=["image"], output_names=["probs"], opset_version=a.opset,
                      dynamic_axes={"image": {2: "height", 3: "width"}, "probs": {2: "h4", 3: "w4"}}, dynamo=False)
    print(f"ONNX : {out} ({out.stat().st_size / 1e6:.1f} Mo)")

    info = {
        "title": a.title or f"segmentation {a.weights.stem}",
        "task": "segmentation",
        "model": a.weights.name,
        "onnx": out.name,
        "names": {str(i): n for i, n in enumerate(cfg["names"])},
        "input": {"name": "image", "layout": "NCHW", "color": "RGB", "scale": "0-255 (normalisation dans le graphe)",
                  "width": width, "multiple": 32},
        "output": {"name": "probs", "stride": 4, "activation": "sigmoid (une sortie indépendante par classe)"},
        "threshold": a.threshold,
        "epoch": ck.get("epoch"),
        "val": {k: round(v, 4) for k, v in (json.loads(a.val.read_text()) if a.val else ck.get("val") or {}).items()
                if isinstance(v, float)},
    }
    out.with_suffix(".json").write_text(json.dumps(info, indent=2, ensure_ascii=False))

    if a.check_images:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        files = sorted(p for p in a.check_images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:a.n]
        agree, dt = [], []
        for p in files:
            x = prepare(p, width)
            with torch.no_grad():
                ref = model(torch.from_numpy(x)).numpy()
            t0 = time.time()
            got = sess.run(None, {"image": x})[0]
            dt.append(time.time() - t0)
            agree.append(((ref > a.threshold) == (got > a.threshold)).mean())
            print(f"  {p.name} : écart max {np.abs(ref - got).max():.2e}, pixels identiques {100 * agree[-1]:.3f} %")
        print(f"Vérification sur {len(files)} images : {100 * np.mean(agree):.3f} % de pixels identiques ; "
              f"ONNX Runtime CPU {np.mean(dt[1:] or dt):.2f} s/image à {width} px")

    if a.install:
        RECALAGE_MODELS.mkdir(parents=True, exist_ok=True)
        dest = RECALAGE_MODELS / f"{a.install}.onnx"
        shutil.copyfile(out, dest)
        dest.with_suffix(".json").write_text(json.dumps({**info, "onnx": dest.name}, indent=2, ensure_ascii=False))
        print(f"Installé pour le recalage : {dest}")


if __name__ == "__main__":
    main()
