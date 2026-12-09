#!/bin/bash
# Segmentation sémantique : SegFormer-B5 (poids Cityscapes), extend_model + RDD2022 (train_semseg.py).
#   cd ~/degradations && sbatch hpc2/train_semseg.slurm
#   sbatch --export=ALL,EPOCHS=40,BATCH=6 hpc2/train_semseg.slurm
# Poids pré-entraînés : pretrained/segformer-b5-cityscapes, convertis en safetensors sur le Mac (voir README).
# Reprise : relancer le même sbatch, train_semseg.py repart de last.pt.
#   j=$(sbatch --parsable hpc2/train_semseg.slurm); sbatch --dependency=afterany:$j hpc2/train_semseg.slurm
#SBATCH --job-name=semseg-segformer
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
EPOCHS=${EPOCHS:-30}
NAME=${NAME:-segformer_b5}
OUT=$HOME/runs/semseg/$NAME
export HF_HUB_OFFLINE=1           # poids en safetensors dans pretrained/ (torch 2.5 ne lit pas les .bin)
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# Données sur le disque local du nœud (images relues à chaque époque) ; chemin fixe par run.
LOCAL=/storage/scratch/$USER/$NAME
mkdir -p "$LOCAL"
echo "$(date +%T) copie de semseg vers $LOCAL"
rsync -a --delete "$HOME/data/semseg/" "$LOCAL/semseg/"
echo "$(date +%T) données prêtes"

python train_semseg.py --data "$LOCAL/semseg" --out "$OUT" --pretrained pretrained/segformer-b5-cityscapes --epochs "$EPOCHS" --batch "$BATCH" --workers 14

rm -rf "$LOCAL"
echo "$(date +%T) terminé : $OUT/best.pt"
