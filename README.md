<div align="center">
    <h2>
        RegularFlow: A Deterministic Flow-Matching Framework for Segmenting Regular Man-Made Objects in Remote Sensing Images
    </h2>
    <p>
        Taochang Liu, Ji Qi, Yibing Xiong, Hui Gong, Xinchang Zhang, and Zihan Jiang
    </p>
</div>

# RegularFlow

Official PyTorch implementation of **"RegularFlow: A Deterministic Flow-Matching Framework for Segmenting Regular Man-Made Objects in Remote Sensing Images"** (accepted by *IEEE Geoscience and Remote Sensing Letters*).

<div align="center">
    <img src="resource/222.png" width="900"/>
</div>

## Setup

Create and activate a Conda environment:

```bash
conda create -n regularflow python=3.10 -y
conda activate regularflow
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```
## Foundation Models

Download the CrossFlow foundation files:

* [CrossFlow DiT checkpoint (`t2i_512px_t5_dit.pth`)](https://huggingface.co/QHL067/CrossFlow/blob/main/pretrained_models/t2i_512px_t5_dit.pth)
* [CrossFlow VAE assets (`assets.tar`, provides `autoencoder_kl.pth`)](https://huggingface.co/QHL067/CrossFlow/blob/main/assets.tar)

Place them at `assets/pretrained_models/t2i_512px_t5_dit.pth` and
`assets/stable-diffusion/autoencoder_kl.pth` (or edit the paths in the
configurations). 

## Datasets

The paper evaluates on three benchmarks:

* [DeepGlobe Road Extraction](http://deepglobe.org/)
* [HaLoBuilding](https://github.com/AeroVILab-AHU/HaLoBuilding) — the HaLo_H and HaLo_L subsets

Prepare every split as paired folders:

```text
data/<Dataset>/
├── train/{images,masks}/
├── val/{images,masks}/
└── test/{images,masks}/
```

Source images and masks are paired by file stem, so `images/a.jpg` and
`masks/a.png` form a pair regardless of extension. Masks use zero for
background and positive values for foreground. 

### Caching VAE Latents

Training reads precomputed VAE moments instead of re-encoding images every
step. Extract them for the training split of each dataset:

```bash
python extract_features.py --source-root data/DeepGlobe/train/images --target-root data/DeepGlobe/train/masks --save-dir data/DeepGlobe/train/i2i_features --vae-path assets/stable-diffusion/autoencoder_kl.pth
```

## Training

**DeepGlobe**:

```bash
python train_deepglobe.py --config configs/deepglobe.py
```

**HaLo_H / HaLo_L**:

```bash
python train_halo.py --config configs/halo_h.py
python train_halo.py --config configs/halo_l.py
```

## Inference With The Standalone Package

An adapter directory produced by training plus the foundation models is all
`evaluate.py` needs. Images and masks are
paired by their relative path without the extension; duplicate stems, missing
labels, and unequal prediction/label dimensions cause an error.

Edit the paths in one of `configs/regularflow_deepglobe.json`,
`configs/regularflow_halo_h.json`, or `configs/regularflow_halo_l.json`, then run:

```bash
python evaluate.py --config configs/regularflow_deepglobe.json
```

Configuration paths are relative to the current working directory. Command-line
options override JSON defaults. For inference without labels, use `infer.py`
and omit `--labels` (or set `labels` to `null` in the configuration):

```bash
python infer.py --images data/test/images --base-model assets/pretrained_models/t2i_512px_t5_dit.pth --adapter weights/adapter --vae assets/stable-diffusion/autoencoder_kl.pth --output results/inference
```

Useful evaluation options:

```bash
python evaluate.py --config configs/regularflow_deepglobe.json --steps 1,5,10,20,30 --save-soft --output results/step_sweep
python evaluate.py --config configs/regularflow_deepglobe.json --max-images 4 --output results/smoke
```

Outputs are binary PNGs in `pred_masks/`, optional float32 `.npy` score maps in
`soft_maps/`, per-image metrics in `per_image.csv`, and aggregate metrics plus
inference settings in `metrics_summary.json`. Multiple solver budgets have
separate `steps_XX/` subdirectories. Use a new output directory for each run.

## Evaluation

`evaluate_masks.py` computes IoU, F1, B-F1, B-SSIM, and B-IoU for any set of
binary prediction and label folders; no model or GPU is required. Prediction
and label directories must contain exactly matching relative stems. It writes
aggregate metrics to `mask_metrics.json` and per-image scores to
`mask_metrics.csv`:

```bash
python evaluate_masks.py --predictions results/inference/pred_masks --labels data/test/masks --output results/mask_metrics.json
```

## Acknowledgement

This code builds on [CrossFlow](https://github.com/qihao067/CrossFlow),
[DiT](https://github.com/facebookresearch/DiT), and the frozen VAE from
[latent-diffusion](https://github.com/CompVis/latent-diffusion). We thank the
authors of these projects. Adapted portions retain their original license
terms:

- **CrossFlow**: MIT License, Copyright (c) 2024 Qihao Liu.
- **DiT**: Creative Commons Attribution-NonCommercial 4.0 International,
  https://creativecommons.org/licenses/by-nc/4.0/.
- **latent-diffusion**: MIT License, Copyright (c) 2022 Machine Vision and
  Learning Group, LMU Munich.
