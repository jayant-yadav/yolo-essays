"""
YOLO training entry point for line segmentation.

Uses the Ultralytics YOLO API to fine-tune a pretrained YOLOv8 model
on the handwritten essay line detection task.
"""

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO for line segmentation")
    parser.add_argument(
        "--data_yaml",
        type=Path,
        default=Path("/mimer/NOBACKUP/groups/studentessays/yolo-essays/configs/dataset.yaml"),
        help="Path to dataset.yaml",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8s.pt",
        help="Pretrained model weight (e.g. yolov8n.pt, yolov8s.pt, yolov8m.pt)",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/mimer/NOBACKUP/groups/studentessays/yolo-essays/outputs"),
        help="Root directory for training runs",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size (per GPU)")
    parser.add_argument(
        "--img_size",
        type=int,
        default=1280,
        help="Input image size (px). High-res essays benefit from 1280.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device string: '0', '0,1,2,3', 'cpu'. Defaults to all available GPUs.",
    )
    parser.add_argument("--workers", type=int, default=8, help="DataLoader worker threads")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience (epochs)")
    parser.add_argument(
        "--run_name",
        type=str,
        default="yolo_line_seg",
        help="Name of this training run (sub-dir under output_dir)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from last checkpoint",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run a minimal training loop (3 epochs) for quick sanity-checking.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Import here so that ultralytics is only required at runtime
    from ultralytics import YOLO

    if not args.data_yaml.exists():
        raise FileNotFoundError(
            f"dataset.yaml not found: {args.data_yaml}\n"
            "Run scripts/prepare_dataset.sh first."
        )

    # Override settings for debug mode
    epochs = 3 if args.debug else args.epochs

    if args.debug:
        # In DDP mode Ultralytics divides total batch by nproc_per_node.
        # Ensure at least 1 sample per GPU so batch_size never reaches 0.
        num_gpus = (
            len(args.device.split(","))
            if args.device and args.device != "cpu"
            else 1
        )
        batch = max(num_gpus, 2)
    else:
        batch = args.batch_size

    print("=" * 50)
    print("YOLO Line Segmentation — Training")
    print("=" * 50)
    print(f"Model       : {args.model}")
    print(f"Dataset     : {args.data_yaml}")
    print(f"Epochs      : {epochs}")
    print(f"Batch size  : {batch}")
    print(f"Image size  : {args.img_size}")
    print(f"Device      : {args.device or 'auto'}")
    print(f"Output dir  : {args.output_dir / args.run_name}")
    print(f"Debug mode  : {args.debug}")
    print()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.model)

    train_kwargs = dict(
        data=str(args.data_yaml),
        epochs=epochs,
        batch=batch,
        imgsz=args.img_size,
        workers=args.workers,
        patience=args.patience,
        project=str(args.output_dir),
        name=args.run_name,
        exist_ok=True,
        # Augmentation — useful for handwriting variation
        hsv_h=0.015,
        hsv_s=0.3,
        hsv_v=0.2,
        degrees=2.0,        # Small rotation; essays may be slightly skewed
        translate=0.05,
        scale=0.3,
        shear=1.0,
        flipud=0.0,         # Upside-down flip not meaningful for text
        fliplr=0.0,         # Horizontal flip not meaningful for text
        mosaic=0.5,
        # Regularisation
        dropout=0.0,
        weight_decay=0.0005,
        warmup_epochs=3,
        close_mosaic=10,
        # Logging
        plots=True,
        save=True,
        save_period=10,
        val=True,
    )

    if args.device is not None:
        train_kwargs["device"] = args.device

    if args.resume:
        last_ckpt = args.output_dir / args.run_name / "weights" / "last.pt"
        if last_ckpt.exists():
            print(f"Resuming from: {last_ckpt}")
            model = YOLO(str(last_ckpt))
            train_kwargs["resume"] = True
        else:
            print(f"[WARN] No checkpoint found at {last_ckpt}. Starting fresh.")

    results = model.train(**train_kwargs)

    best_ckpt = args.output_dir / args.run_name / "weights" / "best.pt"
    print()
    print("=" * 50)
    print("Training complete.")
    print(f"Best model : {best_ckpt}")
    print("=" * 50)


if __name__ == "__main__":
    main()
