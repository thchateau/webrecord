#!/bin/bash
# Mesure de la mémoire GPU selon le batch (YOLO26x, 1024 px), plafonnée à 32 Go.
#   cd ~/degradations && sbatch hpc2/probe.slurm
#SBATCH --job-name=yolo-probe
#SBATCH --partition=pascal,gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=hpc2/logs/%x-%j.out

set -euo pipefail
source hpc2/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python hpc2/batch_probe.py --data "$DATA_HOME/extend.yaml" --model "$MODEL" --imgsz "$IMGSZ" \
    --batches 6 8 10 12 14 16 --limit-gb 32 --workers 14 --project "$RUNS/probe"
