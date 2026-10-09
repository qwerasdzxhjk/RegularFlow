"""Deterministic Euler integration used by the public inference package."""

import torch


@torch.no_grad()
def euler_sample(model, source_latent, steps):
    """Integrate the image-conditioned velocity field from the image latent.

    Deterministic protocol used by the reported experiments: the VAE encodes
    the source image at the posterior mean, the velocity model is evaluated
    once per step on the uniform time grid ``t_i = i/steps`` with no guidance,
    and the latent is updated with the fixed step size ``1/steps``.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    x = source_latent
    for index in range(steps):
        t = torch.full((x.shape[0],), index / steps, device=x.device, dtype=torch.float32)
        velocity = model(x, t=t, source_latent=source_latent, null_indicator=None)[-1]
        x = x + velocity / steps
    return x
