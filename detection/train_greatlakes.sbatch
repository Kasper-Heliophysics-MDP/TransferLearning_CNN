#!/bin/bash
# Great Lakes job for detection/train_yolo.py. One array task per seed, because
# sigma(AP@0.50) across seeds is 0.018-0.056 -- the same size as the effects
# being compared -- so a single run is not a result.
#
#   sbatch --export=ALL,DATA=yolo_single_assa detection/train_greatlakes.sbatch
#   sbatch --export=ALL,DATA=yolo_multi_assa  detection/train_greatlakes.sbatch
#
# Smoke test: --array=0-0 --export=ALL,MODEL=yolov8n.pt,EPOCHS=2,FROZEN=1
#
# WHY THE DATA IS STAGED TO /tmp: training straight off /scratch runs at
# 0.5-1.0 MB/s on these 9,605 x 200KB PNGs -- GPFS small-file metadata cost,
# not bandwidth (measured: 139 MB of val images took 244 s, and ultralytics'
# own probe on the compute node agreed at 1.0 MB/s). That made a 2-epoch
# yolov8n smoke test time out at 30 min, ~13 min/epoch, entirely I/O bound
# with the A40 idle. /tmp on a compute node is a 302 GB node-local SSD
# (/dev/mapper/arcts_ssd-slurm_tmp), so one sequential read of a single tar
# (fast on GPFS, it is one big file) buys every epoch after it at local-SSD
# speed: 13 min/epoch -> 32 s. Measured, not assumed.
#
#SBATCH --job-name=yolo
#SBATCH --partition=spgpu
#SBATCH --account=akhavant0
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=04:00:00
#SBATCH --array=0-2
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

SCRATCH=/scratch/engin_root/engin1/$USER/mdp
DATA=${DATA:-yolo_single_assa}
MODEL=${MODEL:-yolov8s.pt}
EPOCHS=${EPOCHS:-40}
FROZEN=${FROZEN:-10}
SEED=${SLURM_ARRAY_TASK_ID:-0}
NAME=${DATA}_s${SEED}
LOCAL=/tmp/mdp-${SLURM_JOB_ID:-$$}

module load python/3.11.5 cuda
source ~/venvs/yolo/bin/activate

cd ~/TransferLearning_CNN
mkdir -p logs

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "=== staging $DATA to $LOCAL (node-local SSD) ==="
mkdir -p "$LOCAL"
# trap, not plain rm at the end: a TIMEOUT or preemption would otherwise leave
# ~2 GB on the node's local disk for whoever lands on it next.
trap 'rm -rf "$LOCAL"' EXIT
time tar xf "$SCRATCH/datasets.tar" -C "$LOCAL"
# multi shares single's images (byte-identical, verified), but this must NOT be
# a symlink: ultralytics builds the labels path from the RESOLVED images path by
# substituting /images/ -> /labels/, so a symlinked images dir sent the 3-class
# run to yolo_single_assa/labels and it silently trained on 1-class labels --
# every prediction came back class 0. Hardlinks give a real directory tree at
# zero extra space, so the substitution stays inside this dataset.
rm -rf "$LOCAL/yolo_multi_assa/images"
cp -al "$LOCAL/yolo_single_assa/images" "$LOCAL/yolo_multi_assa/images"
sed -i "1s|^path:.*|path: $LOCAL/$DATA|" "$LOCAL/$DATA/data.yaml"
echo "staged: $(find "$LOCAL/$DATA/images" -name '*.png' | wc -l) images"

# Guard the failure above, which produced a full set of plausible-looking but
# meaningless results: assert the images dir resolves to ITSELF, so the
# images->labels substitution cannot escape into another dataset.
real_img=$(readlink -f "$LOCAL/$DATA/images")
if [ "$real_img" != "$LOCAL/$DATA/images" ]; then
    echo "FATAL: $DATA/images resolves to $real_img -- labels would be read from there"
    exit 1
fi
# and assert the label classes match nc, which is what 1-class labels under a
# 3-class data.yaml would violate
n_cls=$(find "$LOCAL/$DATA/labels/train" -name '*.txt' -size +0 -print0 \
        | xargs -0 cat | awk '{print $1}' | sort -u | wc -l)
n_names=$(grep -cE '^ +[0-9]+:' "$LOCAL/$DATA/data.yaml")
echo "label classes present: $n_cls, names in data.yaml: $n_names"
if [ "$n_cls" -ne "$n_names" ]; then
    echo "FATAL: $DATA has $n_cls class(es) in labels but $n_names in data.yaml"
    exit 1
fi
df -h /tmp | tail -1

python detection/train_yolo.py "$LOCAL/$DATA/data.yaml" \
    --name "$NAME" \
    --project "$SCRATCH/runs" \
    --model "$MODEL" \
    --optimizer AdamW \
    --freeze-epochs "$FROZEN" \
    --epochs "$EPOCHS" \
    --patience 10 \
    --save-period 5 \
    --seed "$SEED" \
    --batch 16 \
    --workers 8

# curves for this seed; overlay all seeds afterwards with the same script
python detection/plot_training.py "$SCRATCH/runs/${NAME}"* \
    -o "$SCRATCH/runs/${NAME}_curves.png"

echo "=== eval: $NAME ==="
python detection/evaluate.py "$SCRATCH/runs/$NAME/weights/best.pt" \
    "$LOCAL/$DATA/data.yaml" --imgsz 640 --conf 0.05 --maxconf \
    $( [ "$DATA" = yolo_single_assa ] && echo --class-agnostic || echo --confusion )

# class-agnostic too for a multi-class run: detection skill has to be read
# separately from typing skill, or a 3-class model looks worse at FINDING
# bursts than the 1-class model trained on the same boxes.
if [ "$DATA" != yolo_single_assa ]; then
    echo "=== eval (class-agnostic): $NAME ==="
    python detection/evaluate.py "$SCRATCH/runs/$NAME/weights/best.pt" \
        "$LOCAL/$DATA/data.yaml" --imgsz 640 --conf 0.05 --maxconf --class-agnostic
fi
