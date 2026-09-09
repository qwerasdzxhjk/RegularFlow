"""Image pairing and metric output shared by the command-line tools."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
METRIC_NAMES = ("IoU", "F1", "B-F1", "B-SSIM", "B-IoU")


def image_index(directory):
    root = Path(directory)
    index = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        key = path.relative_to(root).with_suffix("").as_posix()
        if key in index:
            raise ValueError(f"Duplicate image stem: {key} in {root}")
        index[key] = path
    if not index:
        raise FileNotFoundError(f"No supported images in {root}")
    return index


def read_mask(path):
    with Image.open(path) as image:
        return (np.asarray(image.convert("L")) > 0).astype(np.uint8)


def mean_metrics(rows):
    result = {"num_images": len(rows)}
    for name in METRIC_NAMES:
        values = np.asarray([row[name] for row in rows], dtype=np.float64)
        values = values[np.isfinite(values)]
        result[name] = float(values.mean()) if len(values) else None
        if name == "B-SSIM":
            result["B-SSIM_num_valid"] = len(values)
    return result


def write_metric_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["image", *METRIC_NAMES]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
