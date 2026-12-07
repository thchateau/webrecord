"""Entraîne un détecteur YOLO (Ultralytics, PyTorch) de dégradations de chaussée sur RDD2022.

    python train.py                                  # YOLO26s, 120 époques, GPU Apple (mps)
    python train.py --model yolo26n.pt --batch 32
    python train.py --fraction 0.05 --epochs 2       # essai rapide
    python train.py --resume runs/rdd/yolo26s/weights/last.pt
    python train.py --model yolo26x.pt --imgsz 1024 --batch 8 --device 0   # GPU NVIDIA (hpc2/train.slurm)

Les augmentations sont dans hyp.yaml. À la fin, le meilleur modèle est exporté
en ONNX (voir export_onnx.py).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

# Quelques opérations n'ont pas d'implémentation MPS : repli CPU au lieu d'une erreur.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402
import yaml  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from export_onnx import export_onnx  # noqa: E402
import merged_training  # noqa: E402,F401  (datasets regroupés : classes non annotées par source)

HERE = Path(__file__).resolve().parent


def pick_device(requested: str) -> str:
    if requested == "mps" and not torch.backends.mps.is_available():
        print("MPS indisponible : entraînement sur CPU (très lent).")
        return "cpu"
    return requested


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo26s.pt",
                    help="poids pré-entraînés COCO : yolo26n/s/m/l/x.pt (ou yolo11*.pt)")
    ap.add_argument("--data", type=Path, default=HERE / "data" / "rdd_yolo" / "rdd.yaml")
    ap.add_argument("--hyp", type=Path, default=HERE / "hyp.yaml")
    ap.add_argument("--epochs", type=int, help="remplace la valeur de hyp.yaml")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fraction", type=float, default=1.0, help="part du train utilisée (essais)")
    ap.add_argument("--project", type=Path, default=HERE / "runs" / "rdd")
    ap.add_argument("--name", help="nom du run (défaut : nom du modèle)")
    ap.add_argument("--resume", type=Path, help="reprendre depuis un last.pt")
    ap.add_argument("--no-export", action="store_true", help="ne pas exporter en ONNX à la fin")
    a = ap.parse_args()

    device = pick_device(a.device)
    if a.resume:
        model = YOLO(str(a.resume))
        model.train(resume=True, device=device)
    else:
        hyp = yaml.safe_load(a.hyp.read_text())
        if a.epochs:
            hyp["epochs"] = a.epochs
        if not a.data.exists():
            raise SystemExit(f"{a.data} introuvable : lancer d'abord prepare_dataset.py")
        model = YOLO(a.model)
        if device == "mps" and a.workers > 0:
            # Ultralytics impose workers=0 sur mps : le décodage JPEG et la mosaïque se font
            # alors dans le processus principal et brident le GPU. On rétablit les workers.
            def restore_workers(trainer):
                trainer.args.workers = a.workers
            model.add_callback("on_pretrain_routine_start", restore_workers)
        model.train(
            data=str(a.data), imgsz=a.imgsz, batch=a.batch, device=device, workers=a.workers,
            fraction=a.fraction, project=str(a.project.resolve()), name=a.name or Path(a.model).stem,
            exist_ok=False, seed=1337, deterministic=False, amp=True, plots=True, **hyp,
        )

    best = Path(model.trainer.best)
    print(f"\nMeilleur modèle : {best}")
    metrics = YOLO(str(best)).val(data=str(a.data), imgsz=a.imgsz, batch=a.batch, device=device, plots=False)
    print(f"Validation : mAP50 = {metrics.box.map50:.3f} · mAP50-95 = {metrics.box.map:.3f}")
    for j, c in enumerate(metrics.box.ap_class_index):
        print(f"  {metrics.names[int(c)]}: AP50 = {metrics.box.ap50[j]:.3f}")
    for extra in sorted(a.data.parent.glob(f"{a.data.stem}_val_*.yaml")):   # ex. merged_val_rdd.yaml
        m = YOLO(str(best)).val(data=str(extra), imgsz=a.imgsz, batch=a.batch, device=device, plots=False)
        print(f"{extra.stem} : mAP50 = {m.box.map50:.3f} · mAP50-95 = {m.box.map:.3f}")
        for j, c in enumerate(m.box.ap_class_index):
            print(f"  {m.names[int(c)]}: AP50 = {m.box.ap50[j]:.3f}")
    if not a.no_export:
        export_onnx(best, imgsz=a.imgsz, check_images=a.data.parent / "images" / "val")


if __name__ == "__main__":
    main()
