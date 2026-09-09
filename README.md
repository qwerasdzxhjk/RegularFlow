<div align="center">
    <h2>
        RegularFlow: A Deterministic Flow-Matching Framework for Segmenting Regular Man-Made Objects in Remote Sensing Images
    </h2>
    <p>
        Taochang Liu, Ji Qi, Yibing Xiong, Hui Gong, Xinchang Zhang, and Zihan Jiang
    </p>
</div>

# RegularFlow

Code for **"RegularFlow: A Deterministic Flow-Matching Framework for Segmenting Regular Man-Made Objects in Remote Sensing Images"**.

<div align="center">
    <img src="resource/222.png" width="900"/>
</div>

## Setup

```bash
conda create -n regularflow-test python=3.10 -y
conda activate regularflow-test
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

`requirements.txt` also installs the metric dependencies used when labels are
supplied.

The reference GPU environment uses PyTorch 2.1.2 and CUDA 12.1.

## Datasets

The test configurations cover DeepGlobe road extraction and the HaLo_H and
HaLo_L building subsets:

* [DeepGlobe](http://deepglobe.org/)
* [HaLoBuilding](https://github.com/AeroVILab-AHU/HaLoBuilding)

Place prepared data at `data/<dataset>/test/{images,masks}/`.

## Foundation Models And Private Checkpoints

Download the CrossFlow foundation files separately:

* [CrossFlow DiT checkpoint](https://huggingface.co/QHL067/CrossFlow/blob/main/pretrained_models/t2i_512px_t5_dit.pth)
* [CrossFlow VAE assets](https://huggingface.co/QHL067/CrossFlow/blob/main/assets.tar)

Place them at `assets/pretrained_models/t2i_512px_t5_dit.pth` and
`assets/stable-diffusion/autoencoder_kl.pth`. The VAE scale factor is `0.23010`.

RegularFlow adapters are intentionally private and are not included in this
release. Supply your own adapter directory through `--adapter` or by editing a
configuration. A historical adapter can optionally provide a local
`x_embedder.pt` file through `--x-embedder`.

## Testing

For a locally trained manuscript-profile adapter:

```bash
python evaluate.py --config configs/regularflow_deepglobe.json
```

For inference without labels or a solver step sweep:

```bash
python evaluate.py --images data/DeepGlobe/test/images --base-model assets/pretrained_models/t2i_512px_t5_dit.pth --vae assets/stable-diffusion/autoencoder_kl.pth --adapter weights/my_private_adapter --output results/inference
python evaluate.py --config configs/regularflow_deepglobe.json --steps 1,5,10,20,30 --save-soft --output results/step_sweep
```

Outputs contain binary masks, optional score maps, per-image CSV, and
`metrics_summary.json`.

## Acknowledgement

This code builds on [CrossFlow](https://github.com/qihao067/CrossFlow),
[DiT](https://github.com/facebookresearch/DiT), and the frozen VAE from
[latent-diffusion](https://github.com/CompVis/latent-diffusion). We thank the
authors of these projects. Adapted portions retain their original license
terms:

- **CrossFlow** (`modeling/dit.py`, `modeling/autoencoder.py`): MIT License,
  Copyright (c) 2024 Qihao Liu.
- **DiT** (`modeling/dit.py`): Creative Commons Attribution-NonCommercial 4.0
  International, https://creativecommons.org/licenses/by-nc/4.0/.
- **latent-diffusion** (`modeling/autoencoder.py`): MIT License,
  Copyright (c) 2022 Machine Vision and Learning Group, LMU Munich.

The MIT license of this repository applies to the original RegularFlow
additions only and does not replace the upstream terms above. The complete
training edition is distributed separately after acceptance.
