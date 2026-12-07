# Réglages communs aux jobs (sourcé par les scripts .slurm, depuis ~/degradations).
export ENV=$HOME/envs/yolo                  # conda : python 3.12, torch 2.5.1 CUDA 12.4, ultralytics 8.4.227
export PATH=$ENV/bin:$PATH
export DATA_HOME=$HOME/data/extend_yolo     # dataset (NFS)
export RDD_HOME=$HOME/data/rdd_yolo          # RDD2022 (DATASET=merged)
export RUNS=$HOME/runs/extend_model         # résultats
export MODEL=yolo26x.pt                     # le plus gros YOLO26, poids COCO (téléchargés dans ~/degradations)
export IMGSZ=1024
export YOLO_CONFIG_DIR=$HOME/.config/Ultralytics
export PYTHONUNBUFFERED=1
mkdir -p hpc2/logs "$RUNS"
echo "nœud $(hostname) · GPU alloué : CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-?}"
