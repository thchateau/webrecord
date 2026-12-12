"""Exporte un modèle panoptique EoMT (train_eomt.py) en ONNX pour l'application de recalage.

    python export_eomt_onnx.py runs/panoptic/eomt/best.pt --val runs/panoptic/eomt/val_best.json \
        --check-images data/semseg/images/val --title "extend_model – panoptique EoMT-L" --install extend_model_pano

Le graphe ONNX contient la normalisation, la softmax des classes et la sigmoïde des masques :
  entrée  « image »   [1, 3, S, S] float32, RGB 0–255 ; S fixe (1280, plongements de position appris).
          L'image est réduite (grand côté S) puis complétée en bas et à droite par la couleur moyenne
          (0,485 ; 0,456 ; 0,406) × 255, comme à l'entraînement.
  sorties « scores »  [1, Q, nc] float32, probabilité de chaque classe pour chaque requête (sans « pas d'objet »)
          « masks »   [1, Q, S/4, S/4] float32, probabilité de chaque pixel d'appartenir au masque de la requête
Le post-traitement panoptique (requêtes → segments) est fait par l'application (wrmatch.damage.PanopticDetector),
avec les mêmes règles que la validation de train_eomt.py.

Produit, à côté du .pt : <nom>.onnx et <nom>.json (tâche « panoptic », classes, objets, taille, seuils, scores).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import train_eomt as te

HERE = Path(__file__).resolve().parent
RECALAGE_MODELS = HERE.parent / "recalage" / "models"


class Wrapped(torch.nn.Module):
    def __init__(self, model, nc: int):
        super().__init__()
        self.model, self.nc = model, nc
        self.register_buffer("mean", torch.tensor(te.MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(te.STD).view(1, 3, 1, 1))

    def forward(self, image):
        masks, logits = te.run(self.model, (image - self.mean) / self.std, aux=False)[-1]
        return logits.softmax(-1)[..., :self.nc], masks.sigmoid()


def load(pt: Path, config_dir: Path):
    from transformers import EomtConfig, EomtForUniversalSegmentation

    ck = torch.load(pt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    nc = len(cfg["names"])
    names = {i: str(i) for i in range(nc)}
    conf = EomtConfig.from_pretrained(config_dir, num_labels=nc, id2label=names,
                                      label2id={v: k for k, v in names.items()})
    model = EomtForUniversalSegmentation(conf)
    model.load_state_dict(ck["model"])
    model.attn_mask_probs.zero_()
    return Wrapped(model.eval(), nc).eval(), ck


def prepare(path: Path, size: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Image → entrée [1, 3, S, S] (0–255, complément couleur moyenne) et taille utile (h, w)."""
    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    s = size / max(img.shape[:2])
    nw, nh = round(img.shape[1] * s), round(img.shape[0] * s)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.empty((size, size, 3), np.float32)
    out[:] = te.MEAN
    out[:nh, :nw] = img
    return out.transpose(2, 0, 1)[None].copy(), (nh, nw)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", type=Path, help="best.pt de train_eomt.py")
    ap.add_argument("--config-dir", type=Path, default=HERE / "pretrained" / "eomt-large-1280-coco-panoptic",
                    help="dossier de config Hugging Face (celui de --pretrained à l'entraînement)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--check-images", type=Path, help="dossier d'images pour comparer PyTorch et ONNX")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--val", type=Path, help="val_best.json (scores de la validation complète)")
    ap.add_argument("--title")
    ap.add_argument("--install", metavar="NOM", help="copier aussi dans recalage/models/NOM.onnx (+ .json)")
    a = ap.parse_args()

    model, ck = load(a.weights, a.config_dir)
    cfg = ck["config"]
    size = int(model.model.config.image_size)
    out = a.weights.with_suffix(".onnx")
    with torch.no_grad():
        torch.onnx.export(model, (torch.zeros(1, 3, size, size),), str(out), input_names=["image"],
                          output_names=["scores", "masks"], opset_version=a.opset, dynamo=False)
    print(f"ONNX : {out} ({out.stat().st_size / 1e6:.1f} Mo)")

    val = json.loads(a.val.read_text()) if a.val else ck.get("val") or {}
    info = {
        "title": a.title or f"panoptique {a.weights.stem}",
        "task": "panoptic",
        "model": a.weights.name,
        "onnx": out.name,
        "names": {str(i): n for i, n in enumerate(cfg["names"])},
        "things": [int(c) for c in cfg["things"]],
        "input": {"name": "image", "layout": "NCHW", "color": "RGB", "scale": "0-255 (normalisation dans le graphe)",
                  "size": size, "resize": "grand côté = size, complément en bas et à droite",
                  "pad": [round(float(v), 3) for v in te.MEAN]},
        "output": {"scores": "[1, Q, nc] softmax sans « pas d'objet »", "masks": "[1, Q, size/4, size/4] sigmoïde",
                   "stride": 4},
        "threshold": 0.5, "overlap": 0.8, "mask_threshold": 0.5,
        "epoch": ck.get("epoch"),
        "val": {k: round(v, 4) for k, v in val.items() if isinstance(v, float)},
    }
    out.with_suffix(".json").write_text(json.dumps(info, indent=2, ensure_ascii=False))

    if a.check_images:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
        files = sorted(p for p in a.check_images.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:a.n]
        nc, things = len(cfg["names"]), info["things"]
        dt = []
        for p in files:
            x, (h, w) = prepare(p, size)
            with torch.no_grad():
                sc_ref, mk_ref = model(torch.from_numpy(x))
            t0 = time.time()
            sc, mk = sess.run(None, {"image": x})
            dt.append(time.time() - t0)
            # même post-traitement que la validation, sur les deux sorties
            segs = []
            for s_, m_ in ((sc_ref, mk_ref), (torch.from_numpy(sc), torch.from_numpy(mk))):
                lg = torch.cat((s_[0], (1 - s_[0].sum(-1, keepdim=True)).clamp_min(1e-6)), -1).log()
                ml = torch.logit(m_[0].clamp(1e-6, 1 - 1e-6))
                ml = F.interpolate(ml[None], size=(size, size), mode="bilinear", align_corners=False)[0]
                segs.append(te.panoptic(ml[:, :h, :w], lg, nc, things))
            same = (segs[0][0] == segs[1][0]).float().mean().item()
            print(f"  {p.name} : écart max scores {np.abs(sc_ref.numpy() - sc).max():.1e}, masques "
                  f"{np.abs(mk_ref.numpy() - mk).max():.1e} ; segments {len(segs[0][1])} / {len(segs[1][1])}, "
                  f"pixels identiques {100 * same:.2f} %")
        print(f"ONNX Runtime CPU : {np.mean(dt[1:] or dt):.1f} s/image à {size} px")

    if a.install:
        RECALAGE_MODELS.mkdir(parents=True, exist_ok=True)
        dest = RECALAGE_MODELS / f"{a.install}.onnx"
        shutil.copyfile(out, dest)
        dest.with_suffix(".json").write_text(json.dumps({**info, "onnx": dest.name}, indent=2, ensure_ascii=False))
        print(f"Installé pour le recalage : {dest}")


if __name__ == "__main__":
    main()
