"""
Dataset preparation for YOLO line segmentation.

Parses json_full.json (Label Studio export), finds corresponding PNG images,
converts bounding boxes to YOLO format, and writes train/val/test splits.

Label Studio bbox format:
    x, y: top-left corner as % of image width/height
    width, height: as % of image width/height

YOLO format (per line in .txt):
    class_id  center_x  center_y  width  height   (all normalized 0-1)
"""

import argparse
import json
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path

import yaml
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Map from year prefix in filename to dataset directory name
YEAR_MAP = {
    "00": "2000",
    "06": "2006",
    "12": "2012",
    "18": "2018",
}

# Single class: text line
CLASS_NAMES = ["text_line"]
CLASS_ID = 0


def extract_image_name(ocr_path: str) -> str:
    """
    Extract the clean filename from a Label Studio OCR path.

    Example:
        '/data/upload/1/30dba2af-06_33_1.png' -> '06_33_1.png'
    """
    basename = ocr_path.split("/")[-1]
    # Remove the leading hash prefix (e.g. '30dba2af-')
    match = re.match(r"^[a-f0-9]+-(.+)$", basename)
    return match.group(1) if match else basename


def find_png_path(image_name: str, data_dir: Path) -> Path | None:
    """Return the path to the PNG file, or None if not found."""
    year_prefix = image_name.split("_")[0]
    year_dir = YEAR_MAP.get(year_prefix)
    if year_dir is None:
        return None
    png_path = data_dir / year_dir / "png" / image_name
    return png_path if png_path.exists() else None


def label_studio_to_yolo(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
    """
    Convert Label Studio percentage bbox to YOLO normalized format.

    Label Studio: x, y = top-left corner (%), w, h = size (%)
    YOLO: center_x, center_y, width, height (all normalized 0-1)
    """
    cx = (x + w / 2.0) / 100.0
    cy = (y + h / 2.0) / 100.0
    nw = w / 100.0
    nh = h / 100.0
    # Clamp to [0, 1] to handle any minor annotation drift
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    nw = max(0.0, min(1.0, nw))
    nh = max(0.0, min(1.0, nh))
    return cx, cy, nw, nh


def parse_annotations(json_path: Path, data_dir: Path) -> list[dict]:
    """
    Parse json_full.json and return a list of dicts:
        {
            'image_path': Path,
            'image_name': str,       # stem without extension
            'bboxes': [(cx, cy, w, h), ...]
        }
    """
    with open(json_path) as f:
        raw = json.load(f)

    records = []
    skipped_missing = 0
    skipped_no_bbox = 0

    for entry in raw:
        ocr_path = entry.get("data", {}).get("ocr", "")
        if not ocr_path:
            continue

        image_name = extract_image_name(ocr_path)
        png_path = find_png_path(image_name, data_dir)

        if png_path is None:
            print(f"  [WARN] PNG not found for: {image_name} — skipping")
            skipped_missing += 1
            continue

        annotations = entry.get("annotations", [])
        if not annotations:
            skipped_no_bbox += 1
            continue

        # Collect all bbox results (type == "rectangle" / from_name == "bbox")
        bboxes = []
        for ann in annotations:
            for result in ann.get("result", []):
                if result.get("type") != "rectangle":
                    continue
                val = result.get("value", {})
                x = val.get("x")
                y = val.get("y")
                w = val.get("width")
                h = val.get("height")
                if None in (x, y, w, h):
                    continue
                bboxes.append(label_studio_to_yolo(x, y, w, h))

        if not bboxes:
            print(f"  [WARN] No valid bboxes for: {image_name} — skipping")
            skipped_no_bbox += 1
            continue

        records.append(
            {
                "image_path": png_path,
                "image_name": Path(image_name).stem,
                "bboxes": bboxes,
            }
        )

    print(f"\nParsed {len(records)} valid records")
    print(f"Skipped (missing PNG): {skipped_missing}")
    print(f"Skipped (no bboxes):   {skipped_no_bbox}")
    return records


def write_yolo_files(
    records: list[dict],
    output_dir: Path,
    split: str,
) -> None:
    """Copy images and write YOLO label files for the given split."""
    images_dir = output_dir / "images" / split
    labels_dir = output_dir / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    for rec in tqdm(records, desc=f"  Writing {split}", unit="img"):
        src_img = rec["image_path"]
        dst_img = images_dir / src_img.name
        dst_lbl = labels_dir / (rec["image_name"] + ".txt")

        # Copy image
        shutil.copy2(src_img, dst_img)

        # Write YOLO label file
        lines = []
        for cx, cy, w, h in rec["bboxes"]:
            lines.append(f"{CLASS_ID} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        dst_lbl.write_text("\n".join(lines) + "\n")


def write_dataset_yaml(output_dir: Path, project_dir: Path) -> Path:
    """Write the YOLO dataset.yaml config file."""
    config = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    yaml_path = project_dir / "configs" / "dataset.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    with open(yaml_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    return yaml_path


def prepare_dataset(
    annotations_file: Path,
    data_dir: Path,
    output_dir: Path,
    project_dir: Path,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> None:
    print("=" * 50)
    print("YOLO Dataset Preparation")
    print("=" * 50)
    print(f"Annotations : {annotations_file}")
    print(f"Data dir    : {data_dir}")
    print(f"Output dir  : {output_dir}")
    print()

    records = parse_annotations(annotations_file, data_dir)
    if not records:
        raise RuntimeError("No valid records found. Check data paths.")

    # Train / val / test split
    train_val, test = train_test_split(records, test_size=test_ratio, random_state=seed)
    val_adjusted = val_ratio / (1.0 - test_ratio)
    train, val = train_test_split(train_val, test_size=val_adjusted, random_state=seed)

    print(f"\nSplit sizes — train: {len(train)}, val: {len(val)}, test: {len(test)}")
    print()

    # Write YOLO files for each split
    write_yolo_files(train, output_dir, "train")
    write_yolo_files(val, output_dir, "val")
    write_yolo_files(test, output_dir, "test")

    # Write dataset.yaml
    yaml_path = write_dataset_yaml(output_dir, project_dir)

    print(f"\nDataset YAML written to: {yaml_path}")
    print("\nDataset preparation complete.")
    print(f"  images/train : {len(train)}")
    print(f"  images/val   : {len(val)}")
    print(f"  images/test  : {len(test)}")
    print()
    print("Next step: run scripts/train.sh")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare YOLO dataset from Label Studio annotations")
    parser.add_argument(
        "--annotations_file",
        type=Path,
        default=Path("/mimer/NOBACKUP/groups/studentessays/200essays/json_full.json"),
        help="Path to json_full.json",
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("/mimer/NOBACKUP/groups/studentessays/200essays"),
        help="Root directory of the 200essays dataset",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/mimer/NOBACKUP/groups/studentessays/yolo-essays/data/yolo_dataset"),
        help="Where to write images/ and labels/ directories",
    )
    parser.add_argument(
        "--project_dir",
        type=Path,
        default=Path("/mimer/NOBACKUP/groups/studentessays/yolo-essays"),
        help="Project root (configs/dataset.yaml will be written here)",
    )
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation set fraction")
    parser.add_argument("--test_ratio", type=float, default=0.1, help="Test set fraction")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splits")
    args = parser.parse_args()

    prepare_dataset(
        annotations_file=args.annotations_file,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        project_dir=args.project_dir,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
