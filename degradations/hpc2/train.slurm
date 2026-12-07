#!/bin/bash
# Entraînement YOLO26x à 1024 px, une carte GPU (≥ 32 Go).
#   cd ~/degradations && sbatch hpc2/train.slurm                       # extend_model seul
#   sbatch --export=ALL,DATASET=merged,NAME=yolo26x_1024_merged hpc2/train.slurm   # extend_model + RDD2022
#   sbatch --export=ALL,BATCH=8 hpc2/train.slurm       # autre batch
#
# Reprise : si le run a déjà un last.pt (limite de 3 jours de la partition gpu),
# le même sbatch reprend là où il s'était arrêté. Pour enchaîner d'avance :
#   j=$(sbatch --parsable hpc2/train.slurm); sbatch --dependency=afterany:$j hpc2/train.slurm
#SBATCH --job-name=extend-yolo26x
#SBATCH --partition=pascal,gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h100
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --output=hpc2/logs/%x-%j.out

set -euo pipefail
source hpc2/env.sh
BATCH=${BATCH:-10}                # probe.slurm sur H100 plafonné à 32 Go : b10 → pic 28,4 Go ; b12 dépasse
EPOCHS=${EPOCHS:-100}
NAME=${NAME:-yolo26x_1024}
DATASET=${DATASET:-extend}        # extend | merged (extend_model + RDD2022, merge_datasets.py)
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# Copie des données sur le disque local du nœud : l'entraînement relit les
# images à chaque époque, bien plus vite qu'à travers NFS. Un dossier par run
# (deux runs peuvent partager un nœud) ; chemin fixe : une reprise sur le même
# nœud ne recopie que les différences, et le yaml enregistré dans last.pt reste valable.
LOCAL=/storage/scratch/$USER/$NAME
mkdir -p "$LOCAL"
echo "$(date +%T) copie de extend_yolo vers $LOCAL"
rsync -a --delete --exclude '*.cache' --exclude corrections.jsonl "$DATA_HOME/" "$LOCAL/extend_yolo/"
if [ "$DATASET" = merged ]; then
    echo "$(date +%T) copie de rdd_yolo, puis regroupement"
    rsync -a --delete --exclude '*.cache' "$RDD_HOME/" "$LOCAL/rdd_yolo/"
    python merge_datasets.py --ext "$LOCAL/extend_yolo" --rdd "$LOCAL/rdd_yolo" --out "$LOCAL/merged_yolo" | tail -14
    DATA=$LOCAL/merged_yolo/merged.yaml
else
    sed "s#^path:.*#path: $LOCAL/extend_yolo#" "$DATA_HOME/extend.yaml" > "$LOCAL/extend_yolo/extend.yaml"
    DATA=$LOCAL/extend_yolo/extend.yaml
fi
echo "$(date +%T) données prêtes : $DATA"

LAST=$RUNS/$NAME/weights/last.pt
if [ -f "$LAST" ]; then
    echo "reprise depuis $LAST"
    python train.py --resume "$LAST" --device 0 --imgsz "$IMGSZ" --batch "$BATCH" --data "$DATA" --no-export
else
    python train.py --model "$MODEL" --data "$DATA" --imgsz "$IMGSZ" --batch "$BATCH" \
        --epochs "$EPOCHS" --device 0 --workers 14 --project "$RUNS" --name "$NAME" --no-export
fi

# Export ONNX : sur le Mac (pas d'onnxruntime pour CentOS 7 / Python 3.12), voir README.
# Entraînement terminé (une coupure arrête le script avant) : libérer le scratch partagé.
rm -rf "$LOCAL"
echo "$(date +%T) terminé : $RUNS/$NAME/weights/best.pt"
