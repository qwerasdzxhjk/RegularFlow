# RegularFlow training on the DeepGlobe road extraction benchmark.
#
# Paths are relative to the repository root. Adjust them to your local layout:
#   - data/DeepGlobe/{train,val,test}/{images,masks}   prepared 512 x 512 tiles
#   - data/DeepGlobe/train/i2i_features                VAE latents from extract_features.py
#   - assets/pretrained_models/t2i_512px_t5_dit.pth    CrossFlow DiT backbone
#   - assets/stable-diffusion/autoencoder_kl.pth       frozen VAE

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

    config.workdir = 'workdirs/deepglobe'
    config.ckpt_root = os.path.join(config.workdir, 'checkpoints')
    config.sample_dir = os.path.join(config.workdir, 'samples')

    config.swanlab_project = 'RegularFlow'
    config.swanlab_experiment = 'regularflow_deepglobe'
    config.swanlab_description = 'RegularFlow with global-plus-boundary auxiliary supervision'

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
        image_size=512,
        train_source_root='data/DeepGlobe/train/images',
        train_target_root='data/DeepGlobe/train/masks',
        val_source_root='data/DeepGlobe/val/images',
        val_target_root='data/DeepGlobe/val/masks',
        train_latent_root='data/DeepGlobe/train/i2i_features',
        test_source_root='data/DeepGlobe/test/images',
        test_target_root='data/DeepGlobe/test/masks',
    )

    config.train = d(
        n_steps=200000,
        batch_size=4,
        num_workers=4,
        train_num_workers=4,
        val_num_workers=0,
        persistent_workers=False,
        pin_memory=True,
        log_interval=1000,
        save_interval=10000,
        ema_rate=0.9999,
        max_checkpoints_to_keep=10,
        pretrained_ckpt_path='assets/pretrained_models/t2i_512px_t5_dit.pth',
        dvi_init_strategy='copy',
        # 50% exact source anchors, otherwise Uniform[0, 1).
        anchor_prob=0.5,
        sigma_noise=2.0,
        resume_full_state=True,
        grad_clip=1.0,
        aux_lr=5e-5,
        aux_weight_decay=0.001,
        amp_init_scale=256.0,
        amp_growth_interval=2000,
        amp_backoff_factor=0.5,
        max_consecutive_skips=20,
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
        vis_interval=10000,
        threshold=0.5,
    )

    return config
