"""
Extract VAE latents for I2I (image-to-image) training data.

RegularFlow training operates in the latent space of the frozen VAE, so source
images and target masks are encoded once and cached as one `.npz` file per
pair (keys: `source_latent`, `target_latent`). Source images and masks are
paired by file stem, so `tiles/img_001.jpg` matches `tiles/img_001.png`.

Example:
    python extract_features.py \
        --source-root data/DeepGlobe/train/images \
        --target-root data/DeepGlobe/train/masks \
        --save-dir data/DeepGlobe/train/i2i_features \
        --vae-path assets/stable-diffusion/autoencoder_kl.pth
"""

import argparse
import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

from glob import glob

import einops
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from modeling.autoencoder import get_model

# The CrossFlow VAE used by RegularFlow is rescaled with this factor.
VAE_SCALE_FACTOR = 0.23010

# Datasets ship different formats (e.g. DeepGlobe: .jpg images + .png masks,
# HaLo: .tif pairs), so pairing always goes through file stems.
IMAGE_EXTENSIONS = ('.tif', '.tiff', '.png', '.jpg', '.jpeg')


def list_files_by_stem(root):
    """Map every supported image file in `root` to its lower-case stem."""
    files = {}
    for ext in IMAGE_EXTENSIONS:
        for path in glob(os.path.join(root, f'*{ext}')):
            files.setdefault(os.path.splitext(os.path.basename(path))[0].lower(), path)
    return files


def extract_i2i_features(source_root, target_root, save_dir, vae_path,
                         batch_size=8, device='cuda'):
    """Encode source/target pairs with the frozen VAE and cache the moments."""
    source_files = list_files_by_stem(source_root)
    target_files = list_files_by_stem(target_root)
    common_stems = sorted(set(source_files).intersection(set(target_files)))

    print(f"Found {len(common_stems)} matching image pairs")
    if not common_stems:
        print(f"Source files: {len(source_files)}, target files: {len(target_files)}")
        print("Pairing is done by file stem; check that both folders use matching names.")
        return

    autoencoder = get_model(vae_path, scale_factor=VAE_SCALE_FACTOR)
    autoencoder.to(device)
    autoencoder.eval()

    os.makedirs(save_dir, exist_ok=True)

    for i in tqdm(range(0, len(common_stems), batch_size), desc="Extracting features"):
        batch_stems = common_stems[i:i + batch_size]
        batch_source_imgs, batch_target_imgs = [], []
        loaded_stems = []

        for stem in batch_stems:
            try:
                # Source processing matches ImagePairDataset in datasets.py.
                with Image.open(source_files[stem]) as source_pil:
                    source_img = np.array(source_pil.convert("RGB"))
                source_img = (source_img / 127.5 - 1.0).astype(np.float32)
                batch_source_imgs.append(einops.rearrange(source_img, 'h w c -> c h w'))

                # Target masks are binarized to 0/255 and replicated to 3 channels,
                # exactly like ImagePairDataset builds `target_images`.
                with Image.open(target_files[stem]) as target_pil:
                    target_mask_arr = np.array(target_pil.convert("L"))
                target_mask_arr = (target_mask_arr > 0).astype(np.uint8) * 255
                target_img = np.stack([target_mask_arr] * 3, axis=-1)
                target_img = (target_img / 127.5 - 1.0).astype(np.float32)
                batch_target_imgs.append(einops.rearrange(target_img, 'h w c -> c h w'))
                loaded_stems.append(stem)
            except Exception as e:
                print(f"Error processing {stem}: {e}")
                continue

        if not loaded_stems:
            continue

        batch_source_tensor = torch.tensor(np.stack(batch_source_imgs)).to(device)
        batch_target_tensor = torch.tensor(np.stack(batch_target_imgs)).to(device)

        with torch.no_grad():
            source_latents = autoencoder(batch_source_tensor, fn='encode_moments')
            target_latents = autoencoder(batch_target_tensor, fn='encode_moments')

        for stem, source_lat, target_lat in zip(loaded_stems, source_latents, target_latents):
            save_path = os.path.join(save_dir, f'{stem}.npz')
            data = {
                'source_latent': source_lat.cpu().numpy(),
                'target_latent': target_lat.cpu().numpy(),
                'source_name': stem,
                'target_name': stem,
            }
            np.savez(save_path, **data)

    print(f"Feature extraction completed. Saved to {save_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', required=True, help='Folder with training images.')
    parser.add_argument('--target-root', required=True, help='Folder with matching binary masks.')
    parser.add_argument('--save-dir', required=True, help='Output folder for cached latents (.npz).')
    parser.add_argument('--vae-path', required=True,
                        help='Path to the CrossFlow VAE checkpoint (autoencoder_kl.pth).')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    extract_i2i_features(
        source_root=args.source_root,
        target_root=args.target_root,
        save_dir=args.save_dir,
        vae_path=args.vae_path,
        batch_size=args.batch_size,
        device=args.device,
    )


if __name__ == "__main__":
    main()
