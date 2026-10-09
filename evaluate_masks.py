"""Evaluate paired binary masks without loading a model or requiring PyTorch."""

import argparse
import json
from pathlib import Path

from image_io import image_index, mean_metrics, read_mask, write_metric_rows
from metrics import boundary_f1, boundary_iou, boundary_ssim, f1, iou


def score_masks(label, prediction):
    if label.shape != prediction.shape:
        raise ValueError(f"Mask shape mismatch: label {label.shape}, prediction {prediction.shape}")
    return {
        "IoU": iou(label, prediction),
        "F1": f1(label, prediction),
        "B-F1": boundary_f1(label, prediction),
        "B-SSIM": boundary_ssim(label, prediction),
        "B-IoU": boundary_iou(label, prediction),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output", required=True, help="Summary JSON path")
    args = parser.parse_args()
    predictions, labels = image_index(args.predictions), image_index(args.labels)
    if predictions.keys() != labels.keys():
        missing_predictions = sorted(labels.keys() - predictions.keys())
        missing_labels = sorted(predictions.keys() - labels.keys())
        raise ValueError(f"Unpaired masks: {len(missing_predictions)} missing predictions "
                         f"{missing_predictions[:5]}, {len(missing_labels)} missing labels {missing_labels[:5]}")
    rows = [{"image": key, **score_masks(read_mask(labels[key]), read_mask(path))}
            for key, path in predictions.items()]
    summary = mean_metrics(rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_metric_rows(output.with_suffix(".csv"), rows)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
