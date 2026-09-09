"""Load the inference model without importing any training utilities."""

from dataclasses import dataclass

import torch
from peft import LoraConfig, get_peft_model
from peft.utils.save_and_load import get_peft_model_state_dict, set_peft_model_state_dict
from pathlib import Path
import json

from .dit import DiT_I2I_models


@dataclass
class ModelArgs:
    latent_size: int = 64
    channels: int = 4


def _unwrap_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "nnet"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    return checkpoint


def _load_base_weights(model, path, expand_input=False):
    state = _unwrap_state_dict(torch.load(path, map_location="cpu"))
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported base checkpoint format: {path}")
    mapped = {}
    shared = ("x_embedder.", "t_embedder.", "y_embedder.", "blocks.", "final_layer.")
    target_state = model.state_dict()
    for key, value in state.items():
        if key == "pos_embed" or key.startswith(shared):
            target_key = f"flow_model.{key}"
            # The image-to-image model expands x_embedder from 4 to 8 input
            # channels. Its trained 8-channel weights arrive with the LoRA
            # adapter, so the 4-channel foundation tensor is intentionally
            # skipped here.
            if target_key in target_state and target_state[target_key].shape == value.shape:
                mapped[target_key] = value
    if expand_input:
        weight = state.get("x_embedder.proj.weight")
        bias = state.get("x_embedder.proj.bias")
        if weight is None or bias is None or weight.shape[1] != 4:
            raise ValueError("Foundation checkpoint must have the original 4-channel input projection")
        mapped["flow_model.x_embedder.proj.weight"] = torch.cat([weight, weight], dim=1)
        mapped["flow_model.x_embedder.proj.bias"] = bias
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    if not mapped:
        raise ValueError(f"No DiT tensors found in base checkpoint: {path}")
    unsupported = [key for key in missing if not key.startswith("flow_model.x_embedder.")]
    if unsupported or unexpected:
        raise ValueError(f"Incompatible base checkpoint: missing={unsupported}, unexpected={unexpected}")


def adapter_config():
    return LoraConfig(r=64, lora_alpha=128, target_modules=["qkv", "attn.proj"],
                      lora_dropout=0.1, bias="none", modules_to_save=["flow_model.x_embedder"])


def read_adapter(path):
    path = Path(path)
    config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    if (config.get("r") != 64 or config.get("lora_alpha") != 128
            or config.get("bias", "none") != "none"
            or set(config.get("target_modules", [])) != {"qkv", "attn.proj"}):
        raise ValueError("Adapter configuration does not match RegularFlow r=64, alpha=128")
    if (path / "adapter_model.safetensors").is_file():
        from safetensors.torch import load_file
        return load_file(str(path / "adapter_model.safetensors"), device="cpu")
    return torch.load(path / "adapter_model.bin", map_location="cpu", weights_only=True)


def restore_adapter(model, state):
    expected = get_peft_model_state_dict(model)
    missing = set(expected) - set(state)
    extra = set(state) - set(expected)
    wrong = [key for key in expected.keys() & state.keys() if expected[key].shape != state[key].shape]
    if missing or extra or wrong:
        raise ValueError(f"Incompatible adapter: missing={sorted(missing)}, extra={sorted(extra)}, shapes={wrong}")
    set_peft_model_state_dict(model, state, adapter_name="default")


def load_model(base_model_path, adapter_path, x_embedder_path=None, device="cpu"):
    """Construct DiT-I2I-H/2 and load only inference weights.

    ``adapter_path`` must contain a PEFT adapter. ``x_embedder_path`` is an
    optional state dict extracted from the private training checkpoint; the
    public release never needs the original optimizer/training state file.
    """
    state = read_adapter(adapter_path)
    model = DiT_I2I_models["DiT-I2I-H/2"](ModelArgs())
    _load_base_weights(model, base_model_path)
    model = get_peft_model(model, adapter_config())
    restore_adapter(model, state)
    model.set_adapter("default")

    if x_embedder_path:
        state = torch.load(x_embedder_path, map_location="cpu")
        target = model.base_model.model.flow_model.x_embedder.modules_to_save["default"]
        target.load_state_dict(state, strict=True)

    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model
