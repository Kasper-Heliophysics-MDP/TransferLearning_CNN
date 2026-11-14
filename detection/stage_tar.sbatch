#!/bin/bash
# One-time: pack the datasets on /scratch into a single tar, so every training
# job can stage them to its node's local SSD (/tmp) with one sequential read.
#
#   sbatch detection/stage_tar.sbatch
#
# Why this is a JOB and not a shell command: reading the 20,776 small files off
# GPFS runs at 0.5-1.0 MB/s (measured), so packing takes ~1 hour. Doing that
# over an interactive SSH session means any disconnect loses the work -- and a
# multiplexed VS Code control socket does drop. A batch job is detached from
# the login session and simply finishes.
#
# This is pure read-GPFS/write-GPFS, so it needs no GPU and belongs on standard.
#
#SBATCH --job-name=stage_tar
#SBATCH --partition=standard
#SBATCH --account=akhavant0
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4g
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

SCRATCH=/scratch/engin_root/engin1/$USER/mdp
cd "$SCRATCH/data"

echo "packing $(find yolo_single_assa yolo_multi_assa crops_assa -type f | wc -l) files"
# -h deliberately NOT used: yolo_multi_assa/images is a symlink to single's
# images and must stay a symlink, or the tar doubles to ~4 GB for no reason.
time tar cf "$SCRATCH/datasets.tar.partial" \
    yolo_single_assa yolo_multi_assa crops_assa

# atomic rename: a training job must never see a half-written tar
mv "$SCRATCH/datasets.tar.partial" "$SCRATCH/datasets.tar"
ls -lh "$SCRATCH/datasets.tar"
echo "entries: $(tar tf "$SCRATCH/datasets.tar" | wc -l)"
echo STAGE_TAR_OK
