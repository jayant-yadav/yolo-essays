#!/usr/bin/env bash
#SBATCH -A naiss2026-4-110
#SBATCH -p alvis
#SBATCH -N 1
#SBATCH --gpus-per-node=A40:1
#SBATCH -t 00:30:00
#SBATCH --output=logs/predict/%j.log

#
# YOLO inference script for line segmentation.
#
# Usage:
#   sbatch scripts/predict.sh --image path/to/essay.png
#   sbatch scripts/predict.sh --image_dir path/to/images/ --visualize
#   bash   scripts/predict.sh --image path/to/essay.png   # run interactively
#
# The script outputs predictions.json in the output directory.
# Each entry lists detected line bounding boxes in Label Studio percentage format,
# sorted top-to-bottom (reading order), ready for the HTR model.
#

PROJECT_DIR="/mimer/NOBACKUP/groups/studentessays/yolo-essays"
DEFAULT_CHECKPOINT="${PROJECT_DIR}/outputs/yolo_line_seg/weights/best.pt"
OUTPUT_DIR="${PROJECT_DIR}/outputs/predictions"

CHECKPOINT="${DEFAULT_CHECKPOINT}"
VISUALIZE=""
EXTRA_ARGS=()

# Parse arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --checkpoint)
      CHECKPOINT="$2"
      shift 2
      ;;
    --image)
      EXTRA_ARGS+=("--image" "$2")
      shift 2
      ;;
    --image_dir)
      EXTRA_ARGS+=("--image_dir" "$2")
      shift 2
      ;;
    --output_dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --visualize)
      VISUALIZE="--visualize"
      shift
      ;;
    --conf)
      EXTRA_ARGS+=("--conf" "$2")
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

echo "=========================================="
echo "YOLO Line Segmentation — Inference"
echo "=========================================="
echo "Project dir  : $PROJECT_DIR"
echo "Checkpoint   : $CHECKPOINT"
echo "Output dir   : $OUTPUT_DIR"
echo "Visualize    : ${VISUALIZE:-No}"
echo "=========================================="
echo

if [ ! -f "$CHECKPOINT" ]; then
    echo "ERROR: Checkpoint not found: $CHECKPOINT"
    echo "Train the model first with: sbatch scripts/train.sh"
    exit 1
fi

module load poetry

mkdir -p "${PROJECT_DIR}/logs/predict"
mkdir -p "$OUTPUT_DIR"

cd "$PROJECT_DIR"
poetry run python3 -m yolo_essays.inference.predict \
    --checkpoint "$CHECKPOINT" \
    --output_dir "$OUTPUT_DIR" \
    --img_size   1280 \
    --device     "0" \
    $VISUALIZE \
    "${EXTRA_ARGS[@]}"

echo
echo "=========================================="
echo "Inference complete."
echo "Results: ${OUTPUT_DIR}/predictions.json"
echo "=========================================="
