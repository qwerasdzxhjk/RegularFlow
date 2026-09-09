"""Deterministic Euler integration used by the public inference package."""

import torch


@torch.no_grad()
def euler_sample(model, source_latent, steps, guidance_scale=2.0, protocol="legacy"):
    """Integrate the image-conditioned velocity field from the image latent.

    This follows the solver schedule used by the reported experiments. The
    model is evaluated at a uniform time grid while the update uses the same
    sigma interval as the original evaluator.
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    if protocol not in ("paper", "legacy"):
        raise ValueError(f"Unknown inference protocol: {protocol}")
    x = source_latent
    if protocol == "paper":
        for index in range(steps):
            t = torch.full((x.shape[0],), index / steps, device=x.device, dtype=torch.float32)
            velocity = model(x, t=t, source_latent=source_latent, null_indicator=None)[-1]
            x = x + velocity / steps
        return x
    sigma = torch.linspace(1e-5, 1.0, steps + 1, device=x.device, dtype=torch.float32)
    times = torch.linspace(0.0, 1.0 - 1e-5, steps, device=x.device, dtype=torch.float32)
    for index, current_time in enumerate(times):
        t = current_time.expand(x.shape[0])
        null = torch.ones(x.shape[0], device=x.device, dtype=torch.bool)
        cond = torch.zeros(x.shape[0], device=x.device, dtype=torch.bool)
        conditional = model(x, t=t, source_latent=source_latent,
                            null_indicator=cond)[-1]
        unconditional = model(x, t=t, source_latent=source_latent,
                              null_indicator=null)[-1]
        velocity = unconditional + guidance_scale * (conditional - unconditional)
        x = x + velocity * (sigma[index + 1] - sigma[index])
    return x
