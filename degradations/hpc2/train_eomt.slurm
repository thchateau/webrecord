#!/bin/bash
# Segmentation panoptique : EoMT ViT-L (DINOv2, poids panoptiques COCO 1280 px), extend_model + nids de poule RDD (train_eomt.py).
#   cd ~/degradations && sbatch hpc2/train_eomt.slurm
#   sbatch --export=ALL,EPOCHS=16,BATCH=4,CKPT=1 hpc2/train_eomt.slurm
# Poids pré-entraînés : pretrained/eomt-large-1280-coco-panoptic (safetensors, copiés depuis le Mac).
# Données : ~/data/semseg avec inst/, panoptic.json, train_rdd_pano.txt (prepare_panoptic.py).
# Reprise : relancer le même sbatch, train_eomt.py repart de last.pt.
#SBATCH --job-name=panoptic-eomt
#SBATCH --partition=pascal,gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --output=hpc2/logs/%x-%j.out

set -euo pipefail
source hpc2/env.sh
BATCH=${BATCH:-8}
EPOCHS=${EPOCHS:-12}
CKPT=${CKPT:-0}
NAME=${NAME:-eomt_l_1280}
OUT=$HOME/runs/panoptic/$NAME
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

LOCAL=/storage/scratch/$USER/$NAME
mkdir -p "$LOCAL"
echo "$(date +%T) copie de semseg vers $LOCAL"
rsync -a --delete "$HOME/data/semseg/" "$LOCAL/semseg/"
echo "$(date +%T) données prêtes"

EXTRA=""
[ "$CKPT" = "1" ] && EXTRA="--grad-ckpt"
python train_eomt.py --data "$LOCAL/semseg" --out "$OUT" --pretrained pretrained/eomt-large-1280-coco-panoptic \
    --epochs "$EPOCHS" --batch "$BATCH" --workers 14 $EXTRA

rm -rf "$LOCAL"
echo "$(date +%T) terminé : $OUT/best.pt"
