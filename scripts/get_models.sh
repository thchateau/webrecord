#!/usr/bin/env bash
# Télécharge les modèles YOLOX officiels (ONNX, licence Apache-2.0) dans models/.
# Usage : scripts/get_models.sh [nano] [tiny] [s]   (défaut : nano)
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0
mkdir -p models
for m in "${@:-nano}"; do
  f="models/yolox_${m}.onnx"
  if [[ -s "$f" ]]; then echo "déjà présent : $f"; continue; fi
  echo "téléchargement : $f"
  curl -fL --progress-bar -o "$f" "$BASE/yolox_${m}.onnx"
done
ls -lh models/*.onnx
