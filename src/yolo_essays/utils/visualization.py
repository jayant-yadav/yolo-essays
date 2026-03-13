"""Visualization utilities for inspecting dataset and predictions."""

from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from PIL import Image


def visualize_labels(
    image_path: Path,
    label_path: Path,
    output_path: Path | None = None,
    title: str | None = None,
) -> None:
    """
    Visualize YOLO label boxes overlaid on an image.

    Args:
        image_path: Path to the image file.
        label_path: Path to the corresponding YOLO .txt label file.
        output_path: If given, save the figure here; otherwise display it.
        title: Optional plot title.
    """
    img = Image.open(image_path)
    w, h = img.size

    fig, ax = plt.subplots(1, 1, figsize=(12, 16))
    ax.imshow(img)

    with open(label_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            _, cx, cy, bw, bh = (float(p) for p in parts)
            x = (cx - bw / 2.0) * w
            y = (cy - bh / 2.0) * h
            rect = patches.Rectangle(
                (x, y),
                bw * w,
                bh * h,
                linewidth=1.5,
                edgecolor="red",
                facecolor="none",
            )
            ax.add_patch(rect)

    ax.set_title(title or image_path.name)
    ax.axis("off")
    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


def visualize_predictions(
    image_path: Path,
    predictions: list[dict],
    output_path: Path | None = None,
    title: str | None = None,
) -> None:
    """
    Visualize predicted line bboxes (Label Studio % format) on an image.

    Args:
        image_path: Path to the image file.
        predictions: List of dicts with keys x, y, width, height, confidence.
        output_path: If given, save the figure here.
        title: Optional plot title.
    """
    img = Image.open(image_path)
    w, h = img.size

    fig, ax = plt.subplots(1, 1, figsize=(12, 16))
    ax.imshow(img)

    for pred in predictions:
        x = pred["x"] / 100.0 * w
        y = pred["y"] / 100.0 * h
        bw = pred["width"] / 100.0 * w
        bh = pred["height"] / 100.0 * h
        conf = pred.get("confidence", 1.0)

        rect = patches.Rectangle(
            (x, y),
            bw,
            bh,
            linewidth=1.5,
            edgecolor="lime",
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(x, y - 2, f"{conf:.2f}", color="lime", fontsize=6, va="bottom")

    ax.set_title(title or image_path.name)
    ax.axis("off")
    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=100, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
