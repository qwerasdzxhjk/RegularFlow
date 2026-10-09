import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
import glob
import numpy as np
import einops

# Datasets ship different formats (e.g. DeepGlobe: .jpg images + .png masks,
# HaLo: .tif pairs), so pairing and mask lookups always go through stems.
IMAGE_EXTENSIONS = ('.tif', '.tiff', '.png', '.jpg', '.jpeg')


def _list_files_by_stem(root):
    """Map every supported image file in `root` to its lower-case stem."""
    files = {}
    for ext in IMAGE_EXTENSIONS:
        for path in glob.glob(os.path.join(root, f'*{ext}')):
            files.setdefault(os.path.splitext(os.path.basename(path))[0].lower(), path)
    return files


def _find_mask_path(target_root, stem):
    """Locate the mask file for a stem, trying the supported extensions."""
    for ext in IMAGE_EXTENSIONS:
        candidate = os.path.join(target_root, stem + ext)
        if os.path.exists(candidate):
            return candidate
    for ext in IMAGE_EXTENSIONS:
        candidate = os.path.join(target_root, stem + ext.upper())
        if os.path.exists(candidate):
            return candidate
    return None


def center_crop_arr(pil_image, image_size):
    """Center crop image to specified size."""
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size]


class ImagePairDataset(Dataset):
    """
    Dataset for image-to-image pairs.
    Loads source and target image pairs for training I2I flow matching.
    """

    def __init__(self,
                 source_root,
                 target_root,
                 image_size=256,
                 pair_file=None):
        """
        Args:
            source_root: Directory containing source images
            target_root: Directory containing target images
            image_size: Target image size for resizing/cropping
            pair_file: Optional file containing image pair mappings
        """
        self.source_root = source_root
        self.target_root = target_root
        self.image_size = image_size

        # Get image file mappings
        if pair_file:
            # Load predefined pairs from file
            with open(pair_file, 'r') as f:
                self.pairs = [line.strip().split(',') for line in f.readlines()]
        else:
            # Automatic pairing by file stem (independent of each side's extension)
            source_files = _list_files_by_stem(source_root)
            target_files = _list_files_by_stem(target_root)

            common_stems = sorted(set(source_files).intersection(set(target_files)))
            self.pairs = [(source_files[stem], target_files[stem]) for stem in common_stems]

            print(f"Found {len(self.pairs)} matching image pairs")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        source_path, target_path = self.pairs[idx]

        with Image.open(source_path) as source_image:
            source_image_arr = np.array(source_image.convert("RGB"))
        with Image.open(target_path) as target_image_pil:
            target_mask_arr = np.array(target_image_pil.convert("L"))

        # Normalize masks to a stable binary 0/255 representation.
        # This handles both 0/1 and 0/255 source masks without uint8 overflow.
        target_mask_arr = (target_mask_arr > 0).astype(np.uint8) * 255

        # --- Prepare target_images for flow matching ---
        # Replicate the single-channel mask into 3 channels to match the VAE input
        target_image_for_fm = np.stack([target_mask_arr] * 3, axis=-1)

        # Normalize images to [-1, 1]
        source_tensor = (source_image_arr / 127.5 - 1.0).astype(np.float32)
        target_tensor = (target_image_for_fm / 127.5 - 1.0).astype(np.float32)

        source_tensor = einops.rearrange(source_tensor, 'h w c -> c h w')
        target_tensor = einops.rearrange(target_tensor, 'h w c -> c h w')

        # --- Prepare target_masks for the segmentation loss ---
        # Normalize mask values from [0, 255] to [0.0, 1.0] and keep float32 dtype
        target_mask_tensor = (target_mask_arr / 255.0).astype(np.float32)
        # Add a channel dimension so the shape becomes [1, H, W]
        target_mask_tensor = einops.rearrange(target_mask_tensor, 'h w -> 1 h w')

        return {
            'source_images': torch.from_numpy(source_tensor),
            'target_images': torch.from_numpy(target_tensor),
            'target_masks': torch.from_numpy(target_mask_tensor),
            'source_names': os.path.basename(source_path),
            'target_names': os.path.basename(target_path)
        }


class PreprocessedImagePairDataset(Dataset):
    def __init__(self, latent_root, target_root):
        self.latent_root = latent_root
        self.target_root = target_root
        self.latent_files = sorted(glob.glob(os.path.join(latent_root, '*.npz')))
        print(f"Found {len(self.latent_files)} preprocessed latent pairs")

    def __len__(self):
        return len(self.latent_files)

    def __getitem__(self, idx):
        latent_path = self.latent_files[idx]

        # Read npz files with a context manager so file handles are always released
        with np.load(latent_path) as data:
            # clone() copies the data into memory and disconnects it from the backing file
            source_latent = torch.from_numpy(data['source_latent']).float().clone()
            target_latent = torch.from_numpy(data['target_latent']).float().clone()

        stem = os.path.splitext(os.path.basename(latent_path))[0]
        mask_path = _find_mask_path(self.target_root, stem)

        if mask_path is None:
            # If the corresponding mask is missing, create an all-black mask to avoid crashing.
            # The latent size defines the spatial shape of the missing mask.
            print(f"Warning: Mask not found for {stem}, using black mask.")
            mask_side = source_latent.shape[-1] * 8
            target_mask_tensor = torch.zeros((1, mask_side, mask_side), dtype=torch.float32)
        else:
            try:
                with Image.open(mask_path) as target_mask_pil:
                    target_mask_arr = np.array(target_mask_pil.convert("L"))
                target_mask_arr = (target_mask_arr > 0).astype(np.float32)
                target_mask_tensor = torch.from_numpy(target_mask_arr).float()
                target_mask_tensor = target_mask_tensor.unsqueeze(0)  # [H, W] -> [1, H, W]
            except Exception as e:
                print(f"Error reading mask {mask_path}: {e}")
                mask_side = source_latent.shape[-1] * 8
                target_mask_tensor = torch.zeros((1, mask_side, mask_side), dtype=torch.float32)

        return {
            'source_latent': source_latent,
            'target_latent': target_latent,
            'target_masks': target_mask_tensor,
            'filename': os.path.basename(latent_path)
        }

class Image2IDataFactory:
    def __init__(self, config):
        self.config = config
        self.image_size = config.dataset.image_size
        self.batch_size = config.train.batch_size
        self.num_workers = config.train.num_workers
        self.train_num_workers = int(config.train.get('train_num_workers', self.num_workers))
        default_val_workers = 0 if os.name == 'nt' else self.num_workers
        self.val_num_workers = int(config.train.get('val_num_workers', default_val_workers))
        self.pin_memory = bool(config.train.get('pin_memory', torch.cuda.is_available()))
        default_persistent_workers = self.train_num_workers > 0 and os.name != 'nt'
        self.persistent_workers = bool(
            config.train.get('persistent_workers', default_persistent_workers)
        )

    def create_train_dataloader(self, use_preprocessed=True):
        if use_preprocessed:
            dataset = PreprocessedImagePairDataset(
                latent_root=self.config.dataset.train_latent_root,
                target_root=self.config.dataset.train_target_root
            )
        else:
            dataset = ImagePairDataset(
                source_root=self.config.dataset.train_source_root,
                target_root=self.config.dataset.train_target_root,
                image_size=self.image_size
            )

        # Drop the final incomplete batch to keep downstream shapes consistent.
        drop_last = True

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            drop_last=drop_last
        )

    def create_val_dataloader(self):
        """Create the validation loader; it always reads raw image pairs."""
        dataset = ImagePairDataset(
            source_root=self.config.dataset.val_source_root,
            target_root=self.config.dataset.val_target_root,
            image_size=self.image_size
        )

        return DataLoader(
            dataset,
            batch_size=4,
            shuffle=False,
            num_workers=0,
            persistent_workers=False
        )

    def unpreprocess(self, v):
        """Convert normalized tensor back to [0, 1] range."""
        v = 0.5 * (v + 1.)
        v.clamp_(0., 1.)
        return v


def create_i2i_dataloaders(config):
    """Convenience function to create I2I data loaders."""
    factory = Image2IDataFactory(config)

    train_loader = factory.create_train_dataloader(use_preprocessed=config.use_preprocessed)
    # The validation loader uses raw images so samples can be visualized directly.
    val_loader = factory.create_val_dataloader()

    return train_loader, val_loader, factory
