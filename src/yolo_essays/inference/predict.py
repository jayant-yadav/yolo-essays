"""
YOLO inference for line segmentation.

Runs a trained YOLO model on one or more essay images, outputs bounding boxes
in a JSON file (compatible with the HTR pipeline input format), and optionally
produces visualizations.

Output JSON format per image:
    {
        "image_path": "/abs/path/to/image.png",
        "width": 4961,
        "height": 7016,
        "lines": [
            {
                "x": 13.78,       # top-left x  (% of width)
                "y": 9.16,        # top-left y  (% of height)
                "width": 64.87,   # bbox width  (% of image width)
                "height": 3.22,   # bbox height (% of image height)
                "confidence": 0.94
            },
            ...
        ]
    }
"""

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO line segmentation on essay images"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to trained YOLO weights (.pt file)",
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Single image to process")
    source.add_argument(
        "--image_dir", type=Path, help="Directory of images to process (*.png)"
    )

    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/mimer/NOBACKUP/groups/studentessays/yolo-essays/outputs/predictions"),
        help="Directory to write predictions JSON and visualizations",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for detections",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="NMS IoU threshold",
    )
    parser.add_argument(
        "--img_size",
        type=int,
        default=1280,
        help="Inference image size (should match training size)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device: '0', 'cpu', etc.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save annotated images alongside predictions",
    )
    return parser.parse_args()


def yolo_to_label_studio(
    cx: float, cy: float, w: float, h: float
) -> tuple[float, float, float, float]:
    """
    Convert YOLO normalized bbox to Label Studio percentage format.

    YOLO:          cx, cy = center (normalized), w, h = size (normalized)
    Label Studio:  x, y   = top-left (%), width, height (%)
    """
    x = (cx - w / 2.0) * 100.0
    y = (cy - h / 2.0) * 100.0
    width = w * 100.0
    height = h * 100.0
    return x, y, width, height


def run_inference(
    checkpoint: Path,
    image_paths: list[Path],
    output_dir: Path,
    conf: float,
    iou: float,
    img_size: int,
    device: str | None,
    visualize: bool,
) -> None:
    from ultralytics import YOLO

    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = output_dir / "visualizations"
    if visualize:
        vis_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model: {checkpoint}")
    model = YOLO(str(checkpoint))

    predict_kwargs = dict(
        conf=conf,
        iou=iou,
        imgsz=img_size,
        save=visualize,
        project=str(vis_dir) if visualize else None,
        name=".",
        exist_ok=True,
        verbose=False,
    )
    if device is not None:
        predict_kwargs["device"] = device

    all_results = []

    for img_path in image_paths:
        results = model.predict(source=str(img_path), **predict_kwargs)

        for res in results:
            orig_h, orig_w = res.orig_shape

            lines = []
            if res.boxes is not None:
                for box in res.boxes:
                    # box.xywhn: center_x, center_y, w, h (normalized)
                    cx, cy, w, h = box.xywhn[0].tolist()
                    conf_val = float(box.conf[0])
                    x_pct, y_pct, w_pct, h_pct = yolo_to_label_studio(cx, cy, w, h)
                    lines.append(
                        {
                            "x": round(x_pct, 4),
                            "y": round(y_pct, 4),
                            "width": round(w_pct, 4),
                            "height": round(h_pct, 4),
                            "confidence": round(conf_val, 4),
                        }
                    )

            # Sort lines top-to-bottom by y coordinate (reading order)
            lines.sort(key=lambda ln: ln["y"])

            all_results.append(
                {
                    "image_path": str(img_path.resolve()),
                    "width": orig_w,
                    "height": orig_h,
                    "num_lines": len(lines),
                    "lines": lines,
                }
            )

        print(f"  {img_path.name}: {len(lines)} lines detected")

    # Write JSON output
    out_json = output_dir / "predictions.json"
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\nPredictions written to: {out_json}")
    if visualize:
        print(f"Visualizations written to: {vis_dir}")
    print(f"Total images processed: {len(all_results)}")


def main() -> None:
    args = parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    # Collect image paths
    if args.image:
        image_paths = [args.image]
    else:
        image_paths = sorted(args.image_dir.glob("*.png"))
        if not image_paths:
            # Fallback to jpg
            image_paths = sorted(args.image_dir.glob("*.jpg"))
        if not image_paths:
            raise ValueError(f"No images found in: {args.image_dir}")

    print("=" * 50)
    print("YOLO Line Segmentation — Inference")
    print("=" * 50)
    print(f"Checkpoint  : {args.checkpoint}")
    print(f"Images      : {len(image_paths)}")
    print(f"Output dir  : {args.output_dir}")
    print(f"Conf thresh : {args.conf}")
    print(f"IoU thresh  : {args.iou}")
    print()

    run_inference(
        checkpoint=args.checkpoint,
        image_paths=image_paths,
        output_dir=args.output_dir,
        conf=args.conf,
        iou=args.iou,
        img_size=args.img_size,
        device=args.device,
        visualize=args.visualize,
    )


if __name__ == "__main__":
    main()
