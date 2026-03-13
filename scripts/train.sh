#!/usr/bin/env bash
#SBATCH -A naiss2026-4-110
#SBATCH -p alvis
#SBATCH -N 1
#SBATCH --gpus-per-node=A100:4
#SBATCH -t 0-12:00:00
#SBATCH --output=logs/train/%j.log

#
# YOLO training script for line segmentation.
#
# Usage:
#   sbatch scripts/train.sh                        # Full training (4 GPUs)
#   sbatch scripts/train.sh --gpus 1               # Single GPU
#   sbatch scripts/train.sh --debug                # Quick debug run
#   sbatch scripts/train.sh --model yolov26n.pt     # Use larger model
#   sbatch scripts/train.sh --resume               # Resume from last checkpoint
#

PROJECT_DIR="/mimer/NOBACKUP/groups/studentessays/yolo-essays"
DATA_YAML="${PROJECT_DIR}/configs/dataset.yaml"
OUTPUT_DIR="${PROJECT_DIR}/outputs"

# Defaults
MODEL="yolov8s.pt"
EPOCHS=100
BATCH_SIZE=8
IMG_SIZE=1280
NUM_GPUS=4
DEBUG=""
RESUME=""
RUN_NAME="yolo_line_seg"

# Parse arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --debug)
      DEBUG="--debug"
      shift
      ;;
    --resume)
      RESUME="--resume"
      shift
      ;;
    --model)
      MODEL="$2"
      shift 2
      ;;
    --epochs)
      EPOCHS="$2"
      shift 2
      ;;
    --gpus)
      NUM_GPUS="$2"
      shift 2
      ;;
    --batch_size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --img_size)
      IMG_SIZE="$2"
      shift 2
      ;;
    --run_name)
      RUN_NAME="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

echo "=========================================="
echo "YOLO Line Segmentation — Training"
echo "=========================================="
echo "Project dir : $PROJECT_DIR"
echo "Model       : $MODEL"
echo "Dataset     : $DATA_YAML"
echo "Epochs      : $EPOCHS"
echo "Batch size  : $BATCH_SIZE"
echo "Image size  : $IMG_SIZE"
echo "GPUs        : $NUM_GPUS"
echo "Run name    : $RUN_NAME"
echo "Debug mode  : ${DEBUG:-No}"
echo "Resume      : ${RESUME:-No}"
echo "=========================================="
echo

if [ ! -f "$DATA_YAML" ]; then
    echo "ERROR: dataset.yaml not found: $DATA_YAML"
    echo "Run scripts/prepare_dataset.sh first."
    exit 1
fi

module load poetry

mkdir -p "${PROJECT_DIR}/logs/train"

# Build device string (e.g. "0,1,2,3" for 4 GPUs)
if [ "$NUM_GPUS" -gt 1 ]; then
    DEVICE=$(python3 -c "print(','.join(str(i) for i in range($NUM_GPUS)))")
else
    DEVICE="0"
fi

cd "$PROJECT_DIR"
poetry run python3 -m yolo_essays.training.train \
    --data_yaml   "$DATA_YAML" \
    --model       "$MODEL" \
    --output_dir  "$OUTPUT_DIR" \
    --epochs      "$EPOCHS" \
    --batch_size  "$BATCH_SIZE" \
    --img_size    "$IMG_SIZE" \
    --device      "$DEVICE" \
    --run_name    "$RUN_NAME" \
    --workers     8 \
    --patience    20 \
    $DEBUG \
    $RESUME

echo
echo "=========================================="
echo "Training complete."
echo "Best model: ${OUTPUT_DIR}/${RUN_NAME}/weights/best.pt"
echo "=========================================="
