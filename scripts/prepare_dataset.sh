#!/usr/bin/env bash
#SBATCH -A naiss2026-4-110
#SBATCH -p alvis
#SBATCH -N 1
#SBATCH --gpus-per-node=A100:1
#SBATCH -t 00:30:00
#SBATCH --output=logs/train/%j_prepare.log

#
# Dataset preparation script — converts json_full.json annotations to YOLO format.
#
# Usage:
#   sbatch scripts/prepare_dataset.sh
#   bash   scripts/prepare_dataset.sh            # (no GPU needed, can be run on login node)
#

PROJECT_DIR="/mimer/NOBACKUP/groups/studentessays/yolo-essays"
DATA_DIR="/mimer/NOBACKUP/groups/studentessays/200essays"
OUTPUT_DIR="${PROJECT_DIR}/data/yolo_dataset"

echo "=========================================="
echo "YOLO Dataset Preparation"
echo "=========================================="
echo "Project dir : $PROJECT_DIR"
echo "Data dir    : $DATA_DIR"
echo "Output dir  : $OUTPUT_DIR"
echo "=========================================="
echo

# Verify source data
if [ ! -f "${DATA_DIR}/json_full.json" ]; then
    echo "ERROR: Annotations not found: ${DATA_DIR}/json_full.json"
    exit 1
fi

module load poetry

mkdir -p "${PROJECT_DIR}/logs/train"

cd "$PROJECT_DIR"
poetry run python3 -m yolo_essays.data.prepare_dataset \
    --annotations_file "${DATA_DIR}/json_full.json" \
    --data_dir         "${DATA_DIR}" \
    --output_dir       "${OUTPUT_DIR}" \
    --project_dir      "${PROJECT_DIR}" \
    --val_ratio  0.1 \
    --test_ratio 0.1 \
    --seed       42

echo
echo "=========================================="
echo "Dataset preparation complete."
echo "Next step: sbatch scripts/train.sh"
echo "=========================================="
