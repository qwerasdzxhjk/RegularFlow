# RegularFlow training on the HaLo_L building subset.
#
# Paths are relative to the repository root. Adjust them to your local layout:
#   - data/HaLo_L/{train,val,test}/{images,masks}   prepared 512 x 512 tiles
#   - data/HaLo_L/train/i2i_features               VAE latents from extract_features.py
#   - assets/pretrained_models/t2i_512px_t5_dit.pth CrossFlow DiT backbone
#   - assets/stable-diffusion/autoencoder_kl.pth    frozen VAE
#
# The original HaLo images are 1024 x 1024; the prepared folders hold four
# non-overlapping 512 x 512 patches per original image.

import os

import ml_collections

from dataclasses import dataclass


@dataclass
class Args:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


model = Args(
    latent_size=64,
    channels=4,
)


def d(**kwargs):
    return ml_collections.ConfigDict(initial_dictionary=kwargs)


def get_config():
    config = ml_collections.ConfigDict()

    config.seed = 1234
    config.use_preprocessed = True

    config.workdir = 'workdirs/halo_l'
    config.ckpt_root = os.path.join(config.workdir, 'checkpoints')
    config.sample_dir = os.path.join(config.workdir, 'samples')

    config.swanlab_project = 'RegularFlow'
    config.swanlab_experiment = 'regularflow_halo_l'
    config.swanlab_description = 'RegularFlow training on HaLo_L'

    config.autoencoder = d(
        pretrained_path='assets/stable-diffusion/autoencoder_kl.pth',
        scale_factor=0.23010,
    )

    global model
    config.nnet = d(
        name='DiT-I2I-H/2',
        model_args=model,
    )

    config.dataset = d(
        name='HaLo_L',
        image_size=512,
        train_source_root='data/HaLo_L/train/images',
        train_target_root='data/HaLo_L/train/masks',
        val_source_root='data/HaLo_L/val/images',
        val_target_root='data/HaLo_L/val/masks',
        train_latent_root='data/HaLo_L/train/i2i_features',
        test_source_root='data/HaLo_L/test/images',
        test_target_root='data/HaLo_L/test/masks',
    )

    config.train = d(
        n_steps=200000,
        batch_size=4,
        num_workers=8,
        log_interval=1000,
        save_interval=10000,
        ema_rate=0.9999,
        max_checkpoints_to_keep=10,
        pretrained_ckpt_path='assets/pretrained_models/t2i_512px_t5_dit.pth',
        start_eval_step=90000,
        dvi_init_strategy='copy',
        # 50% exact source anchors, otherwise Uniform[0, 1).
        anchor_prob=0.5,
        # Perturbation intensity gamma.
        sigma_noise=2.0,
        grad_clip=1.0,
        aux_lr=5e-5,
        aux_weight_decay=0.001,
        aux_layer_idx=7,
        probe_hidden_dim=128,
        # Independent structural-loss weights (paper: L = L_flow + lambda_mask*L_mask + lambda_bnd*L_bnd).
        mask_loss_weight=0.10,
        boundary_loss_weight=0.20,
        boundary_kernel_size=3,
        boundary_target_threshold=0.05,
        time_weight_start=0.90,
        time_weight_end=1.20,
        time_weight_mode='low_t',
        use_spatial_norm=True,
        max_time_cond_scale=0.05,
        max_time_cond_shift=0.05,
        feature_clip=6.0,
        logit_clip=20.0,
        aux_loss_cap=4.0,
        aux_warmup_steps=15000,
    )

    config.lora = d(
        r=64,
        lora_alpha=128,
        lora_dropout=0.1,
        target_modules=['qkv', 'attn.proj'],
    )

    config.optimizer = d(
        name='adamw',
        lr=1e-4,
        weight_decay=0.001,
        betas=(0.9, 0.999),
    )

    config.lr_scheduler = d(
        name='customized',
        warmup_steps=5000,
    )

    config.sample = d(
        sample_steps=10,
        n_samples=16,
        mini_batch_size=4,
    )

    return config
