"""Mesure la mémoire GPU d'un entraînement YOLO selon la taille du batch (job Slurm court).

    python hpc2/batch_probe.py --data ~/data/extend_yolo/extend.yaml --model yolo26x.pt \
        --imgsz 1024 --batches 4 6 8 10 12 --limit-gb 32

Chaque batch est essayé dans un processus séparé : quelques dizaines d'itérations
d'un vrai entraînement (mosaïque, augmentations de hyp.yaml, AMP), sans
validation. La mémoire utilisable est plafonnée à `--limit-gb`
(torch.cuda.set_per_process_memory_fraction) : sur une carte plus grosse
(A100 80 Go, H100 94 Go), on mesure ce qui tiendrait sur une carte de 32 Go.

Le pic dépend du nombre de boîtes par image (affectation des cibles) : garder
une marge de 15–20 % par rapport à la limite.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def one(a) -> None:
    import torch
    import yaml
    from ultralytics import YOLO

    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.limit_gb * 1e9 / total))
    peak, t0 = {"mem": 0, "n": 0}, {}

    def on_batch_end(_):
        if peak["n"] == 5:
            t0["t"] = time.time()
        peak["n"] += 1
        peak["mem"] = max(peak["mem"], torch.cuda.max_memory_reserved())

    hyp = yaml.safe_load((HERE / "hyp.yaml").read_text())
    hyp.update(epochs=1, close_mosaic=0, warmup_epochs=0)
    n_train = sum(1 for p in (Path(a.data).parent / "images" / "train").iterdir())
    m = YOLO(a.model)
    m.add_callback("on_train_batch_end", on_batch_end)
    res = {"batch": a.one, "gpu": torch.cuda.get_device_name(0), "gpu_total_gb": round(total / 1e9, 1)}
    try:
        m.train(data=a.data, imgsz=a.imgsz, batch=a.one, device=0, workers=a.workers,
                fraction=min(1.0, a.iters * a.one / n_train), val=False, plots=False, amp=True,
                project=str(Path(a.project).resolve()), name=f"probe_b{a.one}", exist_ok=True, verbose=False, **hyp)
        dt = time.time() - t0.get("t", time.time())
        res.update(ok=True, peak_reserved_gb=round(peak["mem"] / 1e9, 1), iters=peak["n"],
                   s_per_iter=round(dt / max(1, peak["n"] - 6), 3))
    except torch.OutOfMemoryError:
        res.update(ok=False, peak_reserved_gb=round(peak["mem"] / 1e9, 1), error="mémoire insuffisante")
    print("PROBE " + json.dumps(res), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo26x.pt")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batches", type=int, nargs="+", default=[4, 6, 8, 10, 12])
    ap.add_argument("--limit-gb", type=float, default=32)
    ap.add_argument("--iters", type=int, default=40, help="itérations par essai")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--project", default="runs/probe")
    ap.add_argument("--one", type=int, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        return one(a)
    rows = []
    for b in a.batches:
        out = subprocess.run([sys.executable, __file__, *sys.argv[1:], "--one", str(b)],
                             capture_output=True, text=True)
        line = next((l for l in out.stdout.splitlines() if l.startswith("PROBE ")), None)
        r = json.loads(line[6:]) if line else {"batch": b, "ok": False, "error": (out.stderr or "")[-400:]}
        rows.append(r)
        print(r, flush=True)
        if not r.get("ok"):
            break
    print(f"\n{'batch':>5}  {'pic (Go)':>8}  {'s/itér.':>7}  images/s")
    for r in rows:
        if r.get("ok"):
            print(f"{r['batch']:>5}  {r['peak_reserved_gb']:>8}  {r['s_per_iter']:>7}  {r['batch'] / r['s_per_iter']:.1f}")
        else:
            print(f"{r['batch']:>5}  {'—':>8}  {r.get('error', '')[:60]}")


if __name__ == "__main__":
    main()
