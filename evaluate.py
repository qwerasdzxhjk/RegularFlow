"""Run RegularFlow inference and optional per-image evaluation."""

import argparse
import json
import logging
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from image_io import image_index, mean_metrics, read_mask, write_metric_rows
from metrics import boundary_f1, boundary_iou, boundary_ssim, f1, iou
from modeling.autoencoder import get_model
from modeling.loader import load_model
from modeling.solver import euler_sample


def load_image(path):
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"))
    array = (array / 127.5 - 1.0).astype(np.float32)
    return torch.from_numpy(array.transpose(2, 0, 1))


def split_tiles(images, tile_size):
    batch, channels, height, width = images.shape
    if height % tile_size or width % tile_size:
        raise ValueError(f"Image size {height}x{width} is not divisible by {tile_size}")
    grid_h, grid_w = height // tile_size, width // tile_size
    tiles = images.reshape(batch, channels, grid_h, tile_size, grid_w, tile_size)
    tiles = tiles.permute(0, 2, 4, 1, 3, 5).reshape(-1, channels, tile_size, tile_size)
    return tiles, grid_h, grid_w


def merge_tiles(tiles, batch, grid_h, grid_w):
    height, width = tiles.shape[-2:]
    return tiles.reshape(batch, grid_h, grid_w, height, width).permute(
        0, 1, 3, 2, 4
    ).reshape(batch, grid_h * height, grid_w * width)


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


@torch.no_grad()
def predict_scores(model, autoencoder, images, steps=10, guidance_scale=2.0,
                   tile_size=512, batch_size=4, protocol="legacy"):
    tiles, grid_h, grid_w = split_tiles(images, tile_size)
    decoded_batches = []
    for tile_batch in tiles.split(batch_size):
        with torch.cuda.amp.autocast(enabled=images.device.type == "cuda"):
            source_latent = autoencoder.encode(tile_batch, posterior="mode" if protocol == "paper" else "sample")
            generated = euler_sample(model, source_latent, steps, guidance_scale, protocol)
            decoded_batches.append(autoencoder.decode(generated).cpu())
    decoded = torch.cat(decoded_batches)
    scores = (0.5 * (decoded + 1.0)).clamp(0.0, 1.0).mean(dim=1)
    return merge_tiles(scores, images.shape[0], grid_h, grid_w)


def parse_steps(value):
    values = [int(item.strip()) for item in str(value).split(",") if item.strip()]
    if not values or any(item < 1 for item in values) or len(set(values)) != len(values):
        raise ValueError("--steps must contain distinct positive integers")
    return values


def adapter_identity(path):
    directory = Path(path)
    weights = directory / "adapter_model.safetensors"
    if not weights.is_file():
        weights = directory / "adapter_model.bin"
    digest = hashlib.sha256()
    with weights.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    metadata_path = directory / "model.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    return {"adapter_sha256": digest.hexdigest(), "training_seed": metadata.get("seed"),
            "dataset": metadata.get("dataset"), "weight_variant": metadata.get("variant")}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="JSON defaults; command-line options take precedence")
    parser.add_argument("--images", help="Input image directory")
    parser.add_argument("--labels", help="Optional label directory")
    parser.add_argument("--base-model", help="CrossFlow DiT checkpoint")
    parser.add_argument("--adapter", help="Directory containing a PEFT inference adapter")
    parser.add_argument("--x-embedder", help="Optional separately exported input projection weights")
    parser.add_argument("--vae", help="CrossFlow Stable Diffusion VAE checkpoint")
    parser.add_argument("--output", help="New output directory")
    parser.add_argument("--steps", default="10", help="Comma-separated Euler step counts")
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--protocol", choices=("paper", "legacy"), default="paper",
                        help="paper: deterministic VAE and Euler; legacy: original checkpoint evaluation")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--vae-scale-factor", type=float, default=0.23010)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-images", type=int, default=0, help="Limit input count; 0 evaluates all images")
    parser.add_argument("--save-soft", action="store_true", help="Also save continuous score maps as .npy")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    preliminary, _ = parser.parse_known_args()
    if preliminary.config:
        defaults = json.loads(Path(preliminary.config).read_text(encoding="utf-8"))
        known = {action.dest for action in parser._actions} - {"help", "config"}
        if not isinstance(defaults, dict) or set(defaults) - known:
            parser.error("Config must be an object containing recognized option names")
        parser.set_defaults(**defaults)
    args = parser.parse_args()
    for name in ("images", "base_model", "adapter", "vae", "output"):
        if not getattr(args, name):
            parser.error(f"--{name.replace('_', '-')} is required, directly or in --config")
    if args.tile_size != 512:
        parser.error("This checkpoint uses 512-pixel tiles (64-pixel VAE latents)")
    if args.protocol not in ("paper", "legacy"):
        parser.error("protocol must be paper or legacy")
    if args.batch_size < 1 or args.max_images < 0:
        parser.error("batch-size must be positive and max-images must be nonnegative")
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be in [0, 1]")
    return args


def main():
    args = arguments()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        if device.index is not None:
            torch.cuda.set_device(device)
    steps_list = parse_steps(args.steps)
    model_identity = adapter_identity(args.adapter)
    images = list(image_index(args.images).items())
    if args.max_images:
        images = images[:args.max_images]
    labels = image_index(args.labels) if args.labels else None
    if labels is not None:
        missing = [key for key, _ in images if key not in labels]
        if missing:
            raise ValueError(f"Missing labels for {len(missing)} images: {missing[:5]}")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    step_roots = {step: output / f"steps_{step:02d}" if len(steps_list) > 1 else output
                  for step in steps_list}
    torch.manual_seed(args.seed)
    model = load_model(args.base_model, args.adapter, args.x_embedder, device)
    autoencoder = get_model(args.vae, scale_factor=args.vae_scale_factor).to(device).eval()
    autoencoder.requires_grad_(False)
    torch.manual_seed(args.seed)
    rows = {step: [] for step in steps_list}
    logging.info("Evaluating %d images, steps=%s, batch size=%d", len(images), steps_list, args.batch_size)
    for start in range(0, len(images), args.batch_size):
        batch_items = images[start:start + args.batch_size]
        batch = [load_image(path) for _, path in batch_items]
        if len({tuple(image.shape) for image in batch}) != 1:
            raise ValueError("Images within a batch must have equal dimensions; use --batch-size 1")
        batch = torch.stack(batch).to(device)
        for step in steps_list:
            scores = predict_scores(model, autoencoder, batch, step, args.guidance_scale,
                                    args.tile_size, args.batch_size, args.protocol)
            predictions = (scores > args.threshold).numpy().astype(np.uint8)
            for index, (key, _) in enumerate(batch_items):
                destination = step_roots[step] / "pred_masks" / f"{key}.png"
                destination.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(predictions[index] * 255).save(destination)
                if args.save_soft:
                    soft_path = step_roots[step] / "soft_maps" / f"{key}.npy"
                    soft_path.parent.mkdir(parents=True, exist_ok=True)
                    np.save(soft_path, scores[index].float().numpy())
                if labels is not None:
                    row = {"image": key, **score_masks(read_mask(labels[key]), predictions[index])}
                    rows[step].append(row)
        logging.info("Processed %d/%d images", min(start + args.batch_size, len(images)), len(images))
    summary = {
        "num_images": len(images), "steps": steps_list,
        "model": model_identity,
        "test_keys_sha256": hashlib.sha256("\n".join(key for key, _ in images).encode("utf-8")).hexdigest(),
        "protocol": {
            "seed": args.seed, "batch_size": args.batch_size, "tile_size": args.tile_size,
            "threshold": args.threshold, "guidance_scale": args.guidance_scale if args.protocol == "legacy" else None,
            "vae_scale_factor": args.vae_scale_factor,
            "inference_protocol": args.protocol,
            "vae_encoding": "posterior_mode" if args.protocol == "paper" else "posterior_sample",
            "precision": "cuda_autocast_float16" if device.type == "cuda" else "float32",
            "rng_order": "image_batch_then_step_budget", "aggregation": "per_input_image_macro_mean",
        },
        "results": {},
    }
    for step in steps_list:
        if rows[step]:
            summary["results"][str(step)] = mean_metrics(rows[step])
            write_metric_rows(step_roots[step] / "per_image.csv", rows[step])
    summary_path = output / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    logging.info("Wrote %s", summary_path)


if __name__ == "__main__":
    main()
